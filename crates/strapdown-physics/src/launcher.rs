//! A launcher, whose rail brings a fixed-wing aircraft up to flying speed.
//!
//! The aircraft lies on the rail at rest, for as long as a program needs to align its navigation and to arm. A call of
//! [`FlightDynamics::launch`](crate::FlightDynamics::launch) sets it off. The rail then moves it along, faster and
//! faster but without turning it, and lets go of it at its end. From there on it flies.
//!
//! # Equations
//!
//! The acceleration is the same all along the rail. With the length `L` of the rail and the speed `v` at its end:
//!
//! ```text
//! acceleration = v^2 / (2 L)
//! time on the rail = 2 L / v
//! ```
//!
//! The rail stands still on the Earth, and takes up all other forces. Neither the weight nor the motor nor the air
//! changes how the aircraft moves on it. The motor and the surfaces do follow their commands there.
//!
//! An IMU measures what a real one would: the reaction to gravity and the Earth's rate while the aircraft waits, and
//! the acceleration on top of that once it is on its way. The end of the rail can lie inside a step. The step then has
//! two parts, one on the rail and one in the air.
//!
//! The rail doesn't look at the [ground](crate::ground), so put it high enough above it. An aircraft that is below the
//! ground when the rail lets go of it is thrown out.
//!
//! # Examples
//!
//! A rail of 3 m that ends at 20 m/s, with 6.8 g:
//!
//! ```
//! use strapdown::uom::si::f64::{Angle, Length, Velocity};
//! use strapdown::uom::si::{angle, length, velocity};
//! use strapdown::{Geodetic, LatitudeLongitude, Micros, Vec3};
//! use strapdown_physics::{Aerosonde, Earth, Environment, FixedWingActuators, FlightDynamics, Launcher, Wind};
//!
//! let degrees = Angle::new::<angle::degree>;
//! let below = LatitudeLongitude { latitude: degrees(45.0), longitude: degrees(10.0) };
//! let launcher = Launcher {
//!     place: Geodetic::new(below, Length::new::<length::meter>(101.5))?,
//!     elevation: degrees(15.0),
//!     course: degrees(60.0),
//!     length: Length::new::<length::meter>(3.0),
//!     speed: Velocity::new::<velocity::meter_per_second>(20.0),
//! };
//! let calm = Environment { earth: Earth::wgs84(), wind: Wind::Calm, magnetic_field: Vec3::zeros() };
//! let full_throttle = FixedWingActuators { throttle: 1.0, ..FixedWingActuators::default() };
//! let motor_on = Aerosonde::settled(&full_throttle);
//!
//! let mut flight = FlightDynamics::on_launcher(Aerosonde::new()?, calm, launcher, motor_on, Micros(0))?;
//! // It waits for a second, with the motor on.
//! for _ in 0..1_000 {
//!     flight.step(&full_throttle, Micros(1_000))?;
//! }
//! assert_eq!(flight.state().velocity, Vec3::zeros());
//!
//! flight.launch()?;
//! for _ in 0..300 {
//!     flight.step(&full_throttle, Micros(1_000))?;
//! }
//! let speed = flight.state().velocity.norm();
//! assert!((speed - launcher.speed).abs().get::<velocity::meter_per_second>() < 1e-9);
//! # Ok::<(), strapdown::NavError>(())
//! ```

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::angle;
use strapdown::uom::si::f64::{Angle, Length, Time, Velocity};
use strapdown::{Ecef, Geodetic, LinearAcceleration, Micros, NavError, RollPitchHeading, Rot, Vec3};

use crate::{BodyState, Earth};

/// A straight rail that launches an aircraft. The [module](self) says what it does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Launcher {
    /// Where the aircraft's centre of mass is while it waits.
    pub place: Geodetic,
    /// How far the rail points up, from the horizontal. The aircraft's nose points along the rail, and its wings are
    /// level.
    pub elevation: Angle,
    /// Where the rail points, clockwise from true north.
    pub course: Angle,
    /// How far the aircraft moves on it.
    pub length: Length,
    /// How fast the aircraft is at its end, over the ground.
    pub speed: Velocity,
}

impl Launcher {
    fn check(&self) -> Result<(), NavError> {
        let steepest = Angle::new::<angle::degree>(90.0);
        let numbers = [
            (
                self.elevation.value,
                "launcher: elevation",
                self.elevation.abs() <= steepest,
            ),
            (self.course.value, "launcher: course", true),
            (self.length.value, "launcher: length", self.length.value > 0.0),
            (self.speed.value, "launcher: speed", self.speed.value > 0.0),
        ];
        for (number, what, is_possible) in numbers {
            if !number.is_finite() {
                return Err(NavError::NonFinite { what });
            }
            if !is_possible {
                return Err(NavError::Invalid { what });
            }
        }
        Ok(())
    }

    /// An aircraft that waits on the rail, and the rail.
    pub(crate) fn set_up(&self, earth: &Earth) -> Result<(BodyState, Rail), NavError> {
        self.check()?;
        if earth.is_local {
            return Err(NavError::Invalid {
                what: "launcher: it is on the Earth, but the environment isn't",
            });
        }
        let angles = RollPitchHeading {
            pitch: self.elevation,
            heading: self.course,
            ..RollPitchHeading::default()
        };
        let attitude = self.place.ned_to_ecef() * Rot::from_roll_pitch_heading(angles);
        let waiting = BodyState {
            position: self.place.to_ecef(),
            velocity: Vec3::zeros(),
            attitude,
            rate: attitude.inverse() * earth.rate_vector(),
        };
        let acceleration = self.speed * self.speed / (self.length * 2.0);
        let rail = Rail {
            acceleration: attitude * Vec3::from_si(Vector3::new(acceleration.value, 0.0, 0.0)),
            duration: self.length * 2.0 / self.speed,
            launched_at: None,
        };
        Ok((waiting, rail))
    }
}

/// The rail under an aircraft that hasn't left it yet.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Rail {
    /// From the launch on.
    acceleration: Vec3<Ecef, LinearAcceleration>,
    /// From the launch to its end.
    duration: Time,
    /// `None` while the aircraft waits.
    launched_at: Option<Micros>,
}

impl Rail {
    /// What holds a vehicle where it is until its launch, and then lets go of it at once.
    pub(crate) fn mooring() -> Self {
        Self {
            acceleration: Vec3::zeros(),
            duration: Time::default(),
            launched_at: None,
        }
    }

    /// Whether the aircraft still waits for its launch.
    pub(crate) const fn is_waiting(&self) -> bool {
        self.launched_at.is_none()
    }

    /// Launches the aircraft at `time`.
    pub(crate) const fn launch(&mut self, time: Micros) {
        self.launched_at = Some(time);
    }

    /// How the rail accelerates the aircraft.
    pub(crate) fn acceleration(&self) -> Vec3<Ecef, LinearAcceleration> {
        self.launched_at.map_or_else(Vec3::zeros, |_| self.acceleration)
    }

    /// How much of a step from `time` on, which lasts `step`, the aircraft spends on the rail.
    pub(crate) fn part_of_step(&self, time: Micros, step: Time) -> Time {
        let Some(on_its_way) = self.launched_at.and_then(|launched_at| time.since(launched_at)) else {
            return step;
        };
        (self.duration - on_its_way.as_time()).max(Time::default()).min(step)
    }
}
