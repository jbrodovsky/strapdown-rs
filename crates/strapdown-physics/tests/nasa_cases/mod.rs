//! What NASA's reference cases are made of, and the comparison with simulator 04.
//!
//! The numbers of the bodies and of the round Earth are those of NASA/TM-2015-218675, volume II, tables 1, 2,
//! 4, 5 and 73. `NASA.md` says where simulator 04 took a more exact number than the tables print.

use core::f64::consts::PI;
use core::fmt;

use strapdown::nalgebra::{Matrix3, SVector, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Area, Length, Mass, Velocity};
use strapdown::uom::si::{angle, angular_velocity, area, length, mass, velocity};
use strapdown::{
    AngularRate, Body, Ecef, Frame, Geodetic, LinearVelocity, Micros, NavError, Ned, Position, RollPitchHeading, Rot,
    Vec3, earth_rate,
};
use strapdown_physics::{
    Airframe, BodyState, Conditions, Earth, Environment, FlightDynamics, Loads, MassProperties, Wind,
};

/// The step of the simulator, which is the one that flights use. Steps of 10 ms are as good.
const STEP: Micros = Micros(1_000);

// NASA's units.

/// One foot, in metres.
const FOOT: f64 = 0.3048;
/// One slug, in kilograms. A pound-force makes it 1 ft/s faster every second.
const SLUG: f64 = 4.448_221_615_260_5 / FOOT;

pub(crate) fn feet(number: f64) -> Length {
    Length::new::<length::foot>(number)
}

/// A velocity along north, east and down.
pub(crate) fn feet_per_second(north: f64, east: f64, down: f64) -> Vec3<Ned, LinearVelocity> {
    Vec3::north_east_down::<velocity::foot_per_second>(north, east, down)
}

/// A rate about the forward, the right and the down axis.
pub(crate) fn degrees_per_second(forward: f64, right: f64, down: f64) -> Vec3<Body, AngularRate> {
    Vec3::forward_right_down::<angular_velocity::degree_per_second>(forward, right, down)
}

/// How fast the Earth turns, in degrees per second.
pub(crate) fn earths_turn() -> f64 {
    earth_rate().norm().get::<angular_velocity::degree_per_second>()
}

// What falls.

/// One of NASA's two bodies.
pub(crate) struct NasaBody {
    mass: MassProperties,
    /// The drag coefficient times the reference area.
    drag_area: Area,
    /// The damping torque about each axis, in N m, for a rate of 1 rad/s about it, an airspeed of 1 m/s and a
    /// density of 1 kg/m^3.
    damping: Vector3<f64>,
}

/// NASA's ball: 1 slug, half a foot across, with this drag coefficient.
pub(crate) fn ball(drag_coefficient: f64) -> NasaBody {
    NasaBody {
        mass: slugs(1.0, [3.6, 3.6, 3.6]),
        drag_area: Area::new::<area::square_foot>(PI / 16.0 * drag_coefficient),
        damping: Vector3::zeros(),
    }
}

/// NASA's brick: 8 in long, 4 in wide and without drag. Its damping coefficient is the same about each axis.
pub(crate) fn brick(damping_coefficient: f64) -> NasaBody {
    let (long, wide) = (8.0 / 12.0 * FOOT, 4.0 / 12.0 * FOOT);
    // The torque is density * speed^2 / 2 * area * reference length * coefficient * (rate * reference length /
    // (2 * speed)). The reference length is the width for roll and yaw and the length for pitch.
    let reference_squared = Vector3::new(wide * wide, long * long, wide * wide);
    NasaBody {
        mass: slugs(0.155_404_754, [0.001_894_220, 0.006_211_019, 0.007_194_665]),
        drag_area: Area::new::<area::square_foot>(0.0),
        damping: reference_squared * (long * wide * damping_coefficient / 4.0),
    }
}

/// A mass in slugs, with the moments of inertia in slug ft^2.
fn slugs(number: f64, moments: [f64; 3]) -> MassProperties {
    let inertia = Matrix3::from_diagonal(&moments.into()) * (SLUG * FOOT * FOOT);
    MassProperties::new(Mass::new::<mass::kilogram>(number * SLUG), inertia).unwrap()
}

impl Airframe<0> for NasaBody {
    type Actuators = ();

    fn mass(&self, _: &SVector<f64, 0>) -> Result<MassProperties, NavError> {
        Ok(self.mass)
    }

    fn state_rate(&self, _: &SVector<f64, 0>, (): &(), _: &Conditions) -> SVector<f64, 0> {
        SVector::zeros()
    }

    /// The drag, and the damping of the rate relative to inertial space, as simulator 04 has it.
    fn loads(&self, _: &SVector<f64, 0>, conditions: &Conditions) -> Loads {
        let Conditions { body, air, .. } = conditions;
        let velocity = air.velocity.si();
        let density_times_speed = air.air.density.value * velocity.norm();
        Loads {
            force: Vec3::from_si(velocity * (-0.5 * density_times_speed * self.drag_area.value)),
            torque: Vec3::from_si(self.damping.component_mul(body.rate.si()) * density_times_speed),
        }
    }
}

// The round Earth.

/// A round Earth that doesn't turn. Its surface is as large as that of the real one.
pub(crate) fn round_earth_at_rest() -> Earth {
    Earth {
        rate: AngularVelocity::new::<angular_velocity::radian_per_second>(0.0),
        gravity: |position| Vec3::from_si(inverse_square(position.si())),
        height: |position| Ok(position.norm() - Length::new::<length::meter>(6_371_007.180_9)),
        is_local: false,
    }
}

/// The same Earth, turning as fast as the real one.
pub(crate) fn round_earth() -> Earth {
    Earth {
        rate: earth_rate().norm(),
        gravity: |position| {
            let position = position.si();
            let from_axis = Vector3::new(position.x, position.y, 0.0);
            Vec3::from_si(inverse_square(position) + from_axis * earth_rate().si().norm_squared())
        },
        ..round_earth_at_rest()
    }
}

/// The pull of a round Earth, in m/s^2, at a position in metres.
fn inverse_square(position: &Vector3<f64>) -> Vector3<f64> {
    position * (-3.986_004_418e14 / position.norm().powi(3))
}

// A case.

/// What is dropped or thrown, where and how.
pub(crate) struct Case {
    pub(crate) body: NasaBody,
    pub(crate) earth: Earth,
    pub(crate) wind: Wind,
    /// Above the place where the equator crosses the prime meridian.
    pub(crate) height: Length,
    /// Relative to the ground.
    pub(crate) velocity: Vec3<Ned, LinearVelocity>,
    /// Where the nose points. The body is level.
    pub(crate) heading: Angle,
    /// Relative to inertial space.
    pub(crate) rate: Vec3<Body, AngularRate>,
}

impl Case {
    /// Simulates this case and compares it with NASA's case `number` at every second.
    pub(crate) fn check(self, number: u8) {
        let start = self.start();
        let earth = self.earth;
        let environment = Environment {
            earth,
            wind: self.wind,
            magnetic_field: Vec3::zeros(),
        };
        let mut flight = FlightDynamics::new(self.body, environment, start, SVector::zeros(), Micros(0));
        let mut largest = Differences::default();
        let mut misses = Vec::new();
        for (time, nasas) in simulator_04(number) {
            while flight.time() < time {
                flight.step(&(), STEP).unwrap();
            }
            let ours = Moment::of(flight.state(), &earth, time);
            let differences = Differences::between(&ours, &nasas);
            // The attitude has been far better than its limit. A tenth of that shows sooner if it gets worse.
            let tighter = Angle::new::<angle::degree>(0.0005);
            if !(differences.are_within_the_limits() && differences.attitude < tighter) {
                misses.push(format!("{} s: {differences}", time.as_seconds()));
            }
            largest = largest.or_larger(&differences);
        }
        println!("case {number}: {largest}");
        assert!(misses.is_empty(), "case {number} misses a limit at {misses:#?}");
    }

    fn start(&self) -> BodyState {
        // Up is along the first axis there, so the height grows by as much as the first coordinate.
        let somewhere = Vec3::earth_fixed::<length::meter>(6.4e6, 0.0, 0.0);
        let further_up = self.height - (self.earth.height)(&somewhere).unwrap();
        let position = somewhere + Vec3::earth_fixed::<length::meter>(further_up.value, 0.0, 0.0);
        let to_ecef = ned_to_ecef(&position);
        let angles = RollPitchHeading {
            heading: self.heading,
            ..RollPitchHeading::default()
        };
        BodyState {
            position,
            velocity: to_ecef * self.velocity,
            attitude: to_ecef * Rot::from_roll_pitch_heading(angles),
            rate: self.rate,
        }
    }
}

/// North, east and down on WGS84. The cases with a round Earth stay on its equator, where they are the same.
fn ned_to_ecef(position: &Vec3<Ecef, Position>) -> Rot<Ned, Ecef> {
    Geodetic::from_ecef(position).unwrap().ned_to_ecef()
}

// The comparison.

/// The axes of the Earth at the start. They don't turn with it.
struct Inertial;

impl Frame for Inertial {}

/// Where a body is at one moment and how it moves, as NASA's files have it.
struct Moment {
    height: Length,
    position: Vec3<Inertial, Position>,
    /// Relative to the ground.
    velocity: Vec3<Ned, LinearVelocity>,
    attitude: Rot<Body, Ned>,
}

impl Moment {
    /// The moment `time` after the start, with the body in the state `body`.
    fn of(body: &BodyState, earth: &Earth, time: Micros) -> Self {
        let turned = Vector3::z() * (earth.rate.value * time.as_seconds());
        let to_inertial = Rot::<Ecef, Inertial>::from_raw(UnitQuaternion::from_scaled_axis(turned));
        let to_ned = ned_to_ecef(&body.position).inverse();
        Self {
            height: (earth.height)(&body.position).unwrap(),
            position: to_inertial * body.position,
            velocity: to_ned * body.velocity,
            attitude: to_ned * body.attitude,
        }
    }
}

/// The columns of the files in `tests/fixtures/nasa`, with NASA's names.
const COLUMNS: &str = "time,altitudeMsl_ft,eiPosition_ft_X,eiPosition_ft_Y,eiPosition_ft_Z,\
                       feVelocity_ft_s_X,feVelocity_ft_s_Y,feVelocity_ft_s_Z,\
                       eulerAngle_deg_Yaw,eulerAngle_deg_Pitch,eulerAngle_deg_Roll";

/// What simulator 04 computed for a case, at every second from 0 to 30.
fn simulator_04(case: u8) -> Vec<(Micros, Moment)> {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/nasa");
    let file = std::fs::read_to_string(format!("{folder}/case_{case:02}.csv")).unwrap();
    let (columns, rows) = file.split_once('\n').unwrap();
    assert_eq!(columns, COLUMNS);
    let moments: Vec<_> = rows.lines().map(row).collect();
    let times: Vec<f64> = moments.iter().map(|(time, _)| time.as_seconds()).collect();
    let seconds: Vec<f64> = (0..=30).map(f64::from).collect();
    assert_eq!(times, seconds);
    moments
}

/// Reads one row of a file.
fn row(line: &str) -> (Micros, Moment) {
    let numbers: Vec<f64> = line.split(',').map(|number| number.parse().unwrap()).collect();
    assert!(numbers.iter().all(|number| number.is_finite()));
    let [time, height, x, y, z, north, east, down, yaw, pitch, roll] = numbers[..] else {
        panic!("{line} has {} columns", numbers.len());
    };
    let moment = Moment {
        height: feet(height),
        position: Vec3::from_si(Vector3::new(x, y, z) * FOOT),
        velocity: feet_per_second(north, east, down),
        attitude: Rot::from_roll_pitch_heading(RollPitchHeading {
            roll: Angle::new::<angle::degree>(roll),
            pitch: Angle::new::<angle::degree>(pitch),
            heading: Angle::new::<angle::degree>(yaw),
        }),
    };
    (Micros::from_seconds(time).unwrap(), moment)
}

/// How far two moments are apart.
#[derive(Default)]
struct Differences {
    height: Length,
    /// The distance between the two positions.
    position: Length,
    /// The length of the difference between the two velocities.
    velocity: Velocity,
    /// The angle of the rotation that takes one attitude to the other.
    attitude: Angle,
}

impl Differences {
    fn between(ours: &Moment, nasas: &Moment) -> Self {
        let rotation = nasas.attitude.inverse() * ours.attitude;
        Self {
            height: (ours.height - nasas.height).abs(),
            position: (ours.position - nasas.position).norm(),
            velocity: (ours.velocity - nasas.velocity).norm(),
            attitude: Angle::new::<angle::radian>(rotation.raw().angle()),
        }
    }

    /// The larger one of each difference.
    fn or_larger(&self, other: &Self) -> Self {
        Self {
            height: self.height.max(other.height),
            position: self.position.max(other.position),
            velocity: self.velocity.max(other.velocity),
            attitude: self.attitude.max(other.attitude),
        }
    }

    /// The limits are those of strapdown's design. NASA has none. A difference that isn't a number is outside.
    fn are_within_the_limits(&self) -> bool {
        self.height < feet(0.01)
            && self.position < feet(0.01)
            && self.velocity < Velocity::new::<velocity::foot_per_second>(0.001)
            && self.attitude < Angle::new::<angle::degree>(0.005)
    }
}

impl fmt::Display for Differences {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "height {:.1e} ft, position {:.1e} ft, velocity {:.1e} ft/s, attitude {:.1e} deg",
            self.height.get::<length::foot>(),
            self.position.get::<length::foot>(),
            self.velocity.get::<velocity::foot_per_second>(),
            self.attitude.get::<angle::degree>(),
        )
    }
}
