//! A robot on flat ground that steers with its two driven wheels.
//!
//! Unlike the vehicles that [`FlightDynamics`](crate::FlightDynamics) moves, it has no forces: the wheels don't slip, and
//! the robot goes where they roll. That is enough to test navigation and control at the speeds of a small robot. A wheel
//! that slips can be had as the scale error of its [odometry](crate::OdometryErrors).

use strapdown::nalgebra::{Rotation2, Vector2, Vector3};
use strapdown::uom::si::angle::radian;
use strapdown::uom::si::angular_velocity::radian_per_second;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Time};
use strapdown::uom::si::length::meter;
use strapdown::uom::si::velocity::meter_per_second;
use strapdown::{
    Air, AngularRate, Body, DifferentialDrive, Geodetic, ImuIncrement, LinearVelocity, Ltp, MagneticField, Micros,
    NavError, Ned, PlanarPose, Plant, Position, RollPitchHeading, Rot, SensorEvent, SensorSource, TangentPlane, Vec3,
    WheelRates, earth_rate, gravity, standard_atmosphere,
};

use crate::{AirRelative, BodyState, SensorSuite, SimulatedPlant, Truth};

/// What a [`DifferentialRover`] is like, and how it lets time pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoverConfig {
    /// The ground.
    pub plane: TangentPlane,
    /// The wheels.
    pub drive: DifferentialDrive,
    /// The time constant with which the wheels reach a new speed. The larger it is, the more slowly the robot answers.
    pub wheel_lag: Time,
    /// The fastest that a wheel turns either way. A command beyond it is cut to it, **each wheel for itself**, so the
    /// robot then takes another curve than it was asked for.
    pub fastest_wheel: AngularVelocity,
    /// The length of a step of the motion.
    pub step: Micros,
    /// The time from one sample of the IMU to the next, a whole number of steps, or `None` if the robot has no IMU.
    pub imu_interval: Option<Micros>,
    /// The Earth's magnetic field, which is the same everywhere on the plane, or `None` if the robot has no
    /// magnetometer. It moves nothing.
    pub magnetic_field: Option<Vec3<Ned, MagneticField>>,
}

impl RoverConfig {
    /// A robot with these wheels, which reach a new speed in 0.1 s and turn at 20 rad/s at most. It has an IMU at 100 Hz,
    /// steps of 1 ms and no magnetic field.
    pub fn new(plane: TangentPlane, drive: DifferentialDrive) -> Self {
        Self {
            plane,
            drive,
            wheel_lag: Time::new::<strapdown::uom::si::time::second>(0.1),
            fastest_wheel: AngularVelocity::new::<radian_per_second>(20.0),
            step: Micros(1_000),
            imu_interval: Some(Micros(10_000)),
            magnetic_field: None,
        }
    }

    /// Checks that every setting can be used. The error names the one that can't.
    fn check(&self) -> Result<(), NavError> {
        let invalid = |what| Err(NavError::Invalid { what });
        for (number, what) in [
            (self.wheel_lag.value, "rover wheel lag"),
            (self.fastest_wheel.value, "rover fastest wheel"),
        ] {
            if !(number.is_finite() && number > 0.0) {
                return invalid(what);
            }
        }
        if self.step == Micros(0) {
            return invalid("rover step: zero");
        }
        if let Some(field) = self.magnetic_field
            && !field.si().iter().all(|number| number.is_finite())
        {
            return Err(NavError::NonFinite {
                what: "rover magnetic field",
            });
        }
        match self.imu_interval {
            Some(Micros(0)) => invalid("imu interval: zero"),
            Some(interval) if !interval.0.is_multiple_of(self.step.0) => {
                invalid("imu interval: not a whole number of rover steps")
            }
            _ => Ok(()),
        }
    }
}

/// How the robot moves at one time, in SI units.
#[derive(Clone, Copy, Debug)]
struct Motion {
    /// North and east of the plane's origin.
    place: Vector2<f64>,
    heading: f64,
    wheels: WheelRates,
}

/// A simulated robot that steers with its two driven wheels, with a [`SensorSuite`] on board.
///
/// It is a [`Plant`] that takes [`WheelRates`]. It starts at a standstill, and a command is held until the next one. The
/// sensors measure after every step, and once at the start. The point that its state describes is in the middle
/// between the wheels, on the ground.
///
/// Take the events as from a [`Simulator`](crate::Simulator): at least once per interval of the fastest sensor.
///
/// # Examples
///
/// A robot without an IMU drives a quarter of a circle, and its wheel encoders are all that it has:
///
/// ```
/// use strapdown::uom::si::f64::{AngularVelocity, Length, Velocity};
/// use strapdown::uom::si::{angle, angular_velocity, length, velocity};
/// use strapdown::{
///     DifferentialDrive, Geodetic, LatitudeLongitude, Micros, PlanarPose, Plant, SensorSample, SensorSource, SourceId,
///     TangentPlane,
/// };
/// use strapdown_physics::{
///     DifferentialRover, ImuErrors, OdometryErrors, RoverConfig, Seed, SensorErrors, SensorSuite,
/// };
///
/// let metres = Length::new::<length::meter>;
/// let place = LatitudeLongitude { latitude: Default::default(), longitude: Default::default() };
/// let plane = TangentPlane::new(Geodetic::new(place, metres(0.0))?);
/// let drive = DifferentialDrive::new(metres(0.033), metres(0.16))?;
///
/// let wheels = OdometryErrors {
///     source: SourceId(1),
///     forward: Some(Velocity::new::<velocity::meter_per_second>(0.01)),
///     right: Some(Velocity::new::<velocity::meter_per_second>(0.01)),
///     turn_rate: Some(AngularVelocity::new::<angular_velocity::radian_per_second>(0.05)),
///     speed_scale: 0.01,
///     turn_scale: 0.01,
///     interval: Micros(20_000),
///     first_at: Micros(0),
///     delay: Micros(0),
/// };
/// let errors = SensorErrors { odometry: [Some(wheels), None], ..SensorErrors::new(ImuErrors::perfect()) };
/// let sensors = SensorSuite::new(errors, Seed::single(1))?;
/// let config = RoverConfig { imu_interval: None, ..RoverConfig::new(plane, drive) };
/// let mut rover = DifferentialRover::new(config, sensors, Micros(0), PlanarPose::default())?;
///
/// let speed = Velocity::new::<velocity::meter_per_second>(0.2);
/// let turn_rate = AngularVelocity::new::<angular_velocity::degree_per_second>(45.0);
/// rover.command(&drive.wheel_rates(speed, turn_rate))?;
/// // The wheels lag by 0.1 s.
/// for step in 1..=105 {
///     rover.advance(Micros(step * 20_000))?;
///     while let Some(event) = rover.next()? {
///         assert!(matches!(event.sample, SensorSample::Odometry(_)));
///     }
/// }
/// assert!((rover.pose().heading.get::<angle::degree>() - 90.0).abs() < 0.1);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Debug)]
pub struct DifferentialRover {
    config: RoverConfig,
    sensors: SensorSuite,
    motion: Motion,
    /// What the wheels are told to do.
    command: WheelRates,
    time: Micros,
    /// What an ideal IMU has added up since its last sample.
    increment: ImuIncrement,
    /// The air at the origin of the plane.
    air: Air,
}

impl DifferentialRover {
    /// A robot that stands at `pose` at `time`. When this returns, the sensors that are due then have measured.
    ///
    /// # Errors
    ///
    /// - [`NavError::Invalid`] if the wheel lag, the speed of the fastest wheel, the step or the interval of the IMU
    ///   isn't more than zero, or that interval isn't a whole number of steps.
    /// - [`NavError::Invalid`] if `sensors` has a magnetometer and `config` has no magnetic field.
    /// - [`NavError::NonFinite`] if `pose` or the magnetic field holds a NaN or an infinity.
    /// - The errors of [`standard_atmosphere`], for the height of the plane.
    pub fn new(config: RoverConfig, sensors: SensorSuite, time: Micros, pose: PlanarPose) -> Result<Self, NavError> {
        config.check()?;
        if sensors.mag_bias().is_some() && config.magnetic_field.is_none() {
            return Err(NavError::Invalid {
                what: "rover magnetic field: a magnetometer needs one",
            });
        }
        let ground = Geodetic::from_ecef(&config.plane.to_ecef(&Vec3::zeros()))?;
        let mut rover = Self {
            config,
            sensors,
            motion: Motion {
                place: Vector2::new(pose.north.get::<meter>(), pose.east.get::<meter>()),
                heading: pose.heading.get::<radian>(),
                wheels: WheelRates::default(),
            },
            command: WheelRates::default(),
            time,
            increment: NOTHING,
            air: standard_atmosphere(ground.height())?,
        };
        rover.measure()?;
        Ok(rover)
    }

    /// Where the robot truly is. The heading counts whole turns.
    pub fn pose(&self) -> PlanarPose {
        PlanarPose {
            north: Length::new::<meter>(self.motion.place.x),
            east: Length::new::<meter>(self.motion.place.y),
            heading: Angle::new::<radian>(self.motion.heading),
        }
    }

    /// How fast the wheels truly turn.
    pub const fn wheel_rates(&self) -> WheelRates {
        self.motion.wheels
    }

    /// The sensors on board, which know their true biases.
    pub const fn sensors(&self) -> &SensorSuite {
        &self.sensors
    }

    /// The speed ahead in m/s and the turn rate in rad/s with the wheels at these rates.
    fn speeds(&self, wheels: WheelRates) -> (f64, f64) {
        let (forward, turn_rate) = self.config.drive.motion(wheels);
        (forward.get::<meter_per_second>(), turn_rate.get::<radian_per_second>())
    }

    /// The rates of the wheels one step after `self.motion.wheels`.
    fn next_wheels(&self) -> WheelRates {
        let passed = -libm::expm1(-(self.config.step.as_time() / self.config.wheel_lag).value);
        let fastest = self.config.fastest_wheel.value;
        let next = |now: AngularVelocity, asked: AngularVelocity| {
            let asked = AngularVelocity::new::<radian_per_second>(asked.value.clamp(-fastest, fastest));
            now + (asked - now) * passed
        };
        WheelRates {
            left: next(self.motion.wheels.left, self.command.left),
            right: next(self.motion.wheels.right, self.command.right),
        }
    }

    /// Rolls on by one step: along an arc, with the mean speed and the mean turn rate of the step.
    fn step(&mut self) -> Result<(), NavError> {
        if !(self.command.left.is_finite() && self.command.right.is_finite()) {
            return Err(NavError::NonFinite { what: "wheel rates" });
        }
        let end = self.time.0.checked_add(self.config.step.0).ok_or(NavError::Invalid {
            what: "rover time: the clock ends",
        })?;
        let seconds = self.config.step.as_seconds();
        let wheels = self.next_wheels();
        let (before, turning_before) = self.speeds(self.motion.wheels);
        let (after, turning_after) = self.speeds(wheels);
        let speed = f64::midpoint(before, after);
        let turn_rate = f64::midpoint(turning_before, turning_after);
        let turn = turn_rate * seconds;
        let halfway = self.motion.heading + turn / 2.0;
        self.add_increment(halfway, speed, (after - before) / seconds, turn_rate);
        // An arc is as long as its chord times half the angle over the sine of that.
        let half = turn / 2.0;
        let chord = if half.abs() < 1e-6 { 1.0 } else { libm::sin(half) / half };
        self.motion = Motion {
            place: self.motion.place + Rotation2::new(halfway) * Vector2::new(speed * seconds * chord, 0.0),
            heading: self.motion.heading + turn,
            wheels,
        };
        self.time = Micros(end);
        Ok(())
    }

    /// Adds what an ideal IMU feels in a step, from the motion halfway through it.
    fn add_increment(&mut self, heading: f64, speed: f64, acceleration: f64, turn_rate: f64) {
        let attitude = self.attitude(heading);
        let to_body = attitude.inverse();
        let velocity = attitude * Vec3::<Body, LinearVelocity>::from_si(Vector3::new(speed, 0.0, 0.0));
        let coriolis = *earth_rate().si() * 2.0;
        let outside = coriolis.cross(velocity.si()) - gravity(&self.position()).si();
        let own = Vector3::new(acceleration, speed * turn_rate, 0.0);
        let force = own + to_body.raw() * outside;
        let rate = self.rate(heading, turn_rate);
        let step = self.config.step;
        self.increment = ImuIncrement {
            angle: self.increment.angle + Vec3::from_si(rate.si() * step.as_seconds()),
            velocity: self.increment.velocity + Vec3::from_si(force * step.as_seconds()),
            interval: Micros(self.increment.interval.0.saturating_add(step.0)),
        };
    }

    fn attitude(&self, heading: f64) -> Rot<Body, strapdown::Ecef> {
        let level = Rot::<Body, Ltp>::from_roll_pitch_heading(RollPitchHeading {
            heading: Angle::new::<radian>(heading),
            ..RollPitchHeading::default()
        });
        self.config.plane.axes() * level
    }

    /// The turn rate relative to inertial space.
    fn rate(&self, heading: f64, turn_rate: f64) -> Vec3<Body, AngularRate> {
        self.attitude(heading).inverse() * earth_rate() + Vec3::from_si(Vector3::new(0.0, 0.0, turn_rate))
    }

    fn position(&self) -> Vec3<strapdown::Ecef, Position> {
        let place = self.motion.place;
        self.config
            .plane
            .to_ecef(&Vec3::from_si(Vector3::new(place.x, place.y, 0.0)))
    }

    /// Lets every sensor measure that is due and has not measured yet.
    fn measure(&mut self) -> Result<(), NavError> {
        let is_whole = |interval: Micros| self.increment.interval >= interval;
        let increment = self.config.imu_interval.is_some_and(is_whole).then_some(self.increment);
        let state = self.true_state();
        let truth = Truth {
            state,
            air: AirRelative {
                velocity: state.attitude.inverse() * state.velocity,
                air: self.air,
            },
            magnetic_field: self.config.magnetic_field.unwrap_or_else(Vec3::zeros),
            height_above_ground: Length::default(),
        };
        self.sensors.sample(self.time, &truth, increment)?;
        if increment.is_some() {
            self.increment = NOTHING;
        }
        Ok(())
    }
}

/// The increment over no time.
const NOTHING: ImuIncrement = ImuIncrement {
    angle: Vec3::from_si(Vector3::new(0.0, 0.0, 0.0)),
    velocity: Vec3::from_si(Vector3::new(0.0, 0.0, 0.0)),
    interval: Micros(0),
};

impl SensorSource for DifferentialRover {
    type Error = NavError;

    /// The next event that is available. This never fails.
    fn next(&mut self) -> Result<Option<SensorEvent>, NavError> {
        Ok(self.sensors.next())
    }
}

impl SimulatedPlant for DifferentialRover {
    fn time(&self) -> Micros {
        self.time
    }

    fn true_state(&self) -> BodyState {
        let (speed, turn_rate) = self.speeds(self.motion.wheels);
        let attitude = self.attitude(self.motion.heading);
        BodyState {
            position: self.position(),
            velocity: attitude * Vec3::<Body, LinearVelocity>::from_si(Vector3::new(speed, 0.0, 0.0)),
            attitude,
            rate: self.rate(self.motion.heading, turn_rate),
        }
    }
}

impl Plant for DifferentialRover {
    type Actuators = WheelRates;

    /// Tells the wheels how fast to turn from now on. This never fails: a command that isn't finite shows as an error of
    /// the next [`advance`](Plant::advance), and can be replaced then.
    fn command(&mut self, actuators: &WheelRates) -> Result<(), NavError> {
        self.command = *actuators;
        Ok(())
    }

    /// Drives until `until`, which has to be a whole number of steps from now.
    ///
    /// # Errors
    ///
    /// - [`NavError::TimeMismatch`] if `until` is in the past, and [`NavError::Invalid`] if it lies between two
    ///   steps. Nothing has changed then.
    /// - [`NavError::Invalid`] if there may not be room for the next events, because too many weren't taken. Take
    ///   those that are available, and call again.
    /// - [`NavError::NonFinite`] if the command isn't finite.
    fn advance(&mut self, until: Micros) -> Result<(), NavError> {
        let duration = until.since(self.time).ok_or(NavError::TimeMismatch {
            expected: self.time,
            found: until,
        })?;
        if !duration.0.is_multiple_of(self.config.step.0) {
            return Err(NavError::Invalid {
                what: "time to advance to: not a whole number of steps from now",
            });
        }
        // The last call may have failed because the sensors could not measure.
        self.measure()?;
        while self.time < until {
            self.step()?;
            self.measure()?;
        }
        Ok(())
    }
}
