//! A small fixed-wing aircraft: the Aerosonde, with a wingspan of 2.9 m and an electric motor.
//!
//! [`Aerosonde`] is an [`Airframe`] with an elevator, ailerons, a rudder and a throttle, which are
//! [`FixedWingActuators`].
//!
//! # Equations
//!
//! They are those of Beard and McLain, *Small Unmanned Aircraft: Theory and Practice*, chapter 4, with the motor
//! and the propeller that the authors added [later](https://github.com/byu-magicc/mavsim_public). The lift, for
//! example, is
//!
//! ```text
//! density V^2 / 2 * wing area * (constant + slope * angle of attack + elevator's part * elevator
//!                                + damping * chord / (2 V) * pitch rate)
//! ```
//!
//! and so on for the drag, the side force and the three torques. `V^2 / (2 V)` is worked out as `V / 2`, so
//! nothing is divided by the airspeed, and at rest the air has no force. The propeller's thrust and torque are
//! quadratic in its turns per second and in the airspeed. It turns as fast as makes its torque equal to the
//! motor's. Seen from behind it turns to the right, so its torque rolls the aircraft to the left.
//!
//! The book's lift goes over to that of a flat plate at the stall, around 27 degrees. **Three things are not in the
//! book.** They hardly matter in normal flight:
//!
//! - Past the stall, the drag is that of a flat plate too, and the pitching torque follows the sine of the angle of
//!   attack instead of the angle. The book lets both grow with the angle, which gives nonsense for an aircraft that
//!   falls flat or tail first.
//! - The propeller feels the airspeed along its axis, where the book has the whole airspeed. Air from behind counts
//!   as still.
//! - With the throttle closed and little airspeed, friction holds the motor still. The book's equation turns it
//!   backwards.
//!
//! **In a stall, the elevator and the pitch rate still act as in normal flight.** Their lift and their pitching torque
//! have the same coefficients at every angle of attack. In a real stall both change, so don't rely on this aircraft
//! for how one recovers from a deep stall.
//!
//! The air that the propeller blows over the tail is left out, so the surfaces do nothing at rest. The
//! coefficients of the side are linear in the sideslip, and so good for small angles only.
//!
//! # On the ground
//!
//! It has no wheels, and starts from a [launcher](crate::launcher). On the ground it lies on its belly, which has a
//! point under the nose and one at the back, and leans on one wing tip by 8.5 degrees. The other points are the second
//! wing tip and the tail. Each sinks in by 5 mm when it carries its share of the weight.
//!
//! **These points are ours.** From nose to tail, they fit the
//! [published length](https://www.designation-systems.net/dusrm/app2/q-19.html) of the Aerosonde, 1.74 m, with the
//! centre of mass at a third of it. From tip to tip, they fit the wingspan below. No source says how far the belly is
//! below the wing tips. We took 22 cm, which gives the 8.5 degrees. With 15 to 30 cm, it would be 6 to 12 degrees.
//!
//! # Where the numbers come from
//!
//! **From tables E.1 and E.2 of the authors' draft of the book's second edition**, `uavbook.pdf` of 2 October 2025.
//! The README of [their repository](https://github.com/byu-magicc/mavsim_public) links it. The time constants and the
//! limits of the surfaces are not in it. The draft rounds the inertia, the size of the wing and the motor's constant,
//! so their further digits are from the authors'
//! [Python list](https://github.com/byu-magicc/mavsim_public/blob/main/mavsim_python/parameters/aerosonde_parameters.py).
//!
//! That list, their older
//! [Matlab list](https://github.com/byu-magicc/mavsim_public/blob/main/mavsim_matlab/parameters/aerosonde_parameters.m)
//! and that of [ROSflight](https://github.com/rosflight/rosflight/blob/main/rosflight_sim/params/aerosonde_dynamics.yaml),
//! from the same laboratory, agree with the draft on the numbers used here, but for rounding and these four:
//!
//! | | Draft, and here | Python | Matlab | ROSflight |
//! |---|---|---|---|---|
//! | Drag without lift, below the parabola | 0.043 | 0.043 | 0 | 0 |
//! | Side force from sideslip | -0.83 | -0.98 | -0.83 | -0.98 |
//! | Roll from yaw rate | 0.25 | 0.25 | 0.045 | 0.25 |
//! | Yaw from roll rate | -0.069 | 0.069 | -0.069 | 0.069 |
//!
//! The third decides what a bank does without control: with 0.25 it grows slowly, and with 0.045 it dies out.
//!
//! **The real aircraft is heavier.** By the same authors, it has 25 kg and cruises at 35 m/s. This one has 11 kg,
//! and its motor and battery end the level flight at 32 m/s.
//!
//! # How it flies
//!
//! | At 100 m above sea level | |
//! |---|---|
//! | Level flight | from 16 m/s, with the elevator all the way up, to 32.4 m/s, with full throttle |
//! | Level at 25 m/s | 3.1 degrees nose up, elevator at -7.8 degrees, throttle at 0.78 |
//! | Steepest climb at 25 m/s | 13.8 degrees |
//! | Throttle closed at 25 m/s | the propeller brakes with 22 N, twice the drag of all the rest |
//! | Swing of the nose at 25 m/s | 9.7 rad/s, dies out within a second |
//! | Bank without control at 25 m/s | doubles about every 11 s |
//!
//! The crate's tests find the attitude and the controls of any steady flight, in `tests/trim`.
//!
//! **Those trims are for a flat Earth that stands still, and drift off over the real one.** They leave out the local
//! gravity, the Coriolis force and the slow turning of the level plane. All three are small, but they start a bank,
//! and that grows. After a minute of level flight at 25 or 30 m/s without control, the height is up to 3 m off and the
//! bank up to 10 degrees, depending on the latitude and the course. After two minutes, they can be more than 200 m and
//! 50 degrees. A trim that includes all three stays within 1 mm for a minute.
//!
//! # Examples
//!
//! Ten seconds of level flight at 25 m/s, without control:
//!
//! ```
//! use strapdown::uom::si::f64::{Angle, Length};
//! use strapdown::uom::si::{angle, length, velocity};
//! use strapdown::{Geodetic, LatitudeLongitude, Micros, RollPitchHeading, Rot, Vec3, earth_rate};
//! use strapdown_physics::{Aerosonde, BodyState, Earth, Environment, FixedWingActuators, FlightDynamics, Wind};
//!
//! let degrees = Angle::new::<angle::degree>;
//! let below = LatitudeLongitude { latitude: degrees(45.0), longitude: degrees(10.0) };
//! let place = Geodetic::new(below, Length::new::<length::meter>(100.0))?;
//! let nose_up = RollPitchHeading { pitch: degrees(3.086), ..RollPitchHeading::default() };
//! let attitude = place.ned_to_ecef() * Rot::from_roll_pitch_heading(nose_up);
//! let start = BodyState {
//!     position: place.to_ecef(),
//!     velocity: place.ned_to_ecef() * Vec3::north_east_down::<velocity::meter_per_second>(25.0, 0.0, 0.0),
//!     attitude,
//!     rate: attitude.inverse() * earth_rate(),
//! };
//! let actuators = FixedWingActuators {
//!     elevator: degrees(-7.759),
//!     aileron: degrees(0.361),
//!     rudder: degrees(-0.057),
//!     throttle: 0.7807,
//! };
//! let calm = Environment { earth: Earth::wgs84(), wind: Wind::Calm, magnetic_field: Vec3::zeros() };
//!
//! let settled = Aerosonde::settled(&actuators);
//! let mut dynamics = FlightDynamics::new(Aerosonde::new()?, calm, start, settled, Micros(0));
//! for _ in 0..10_000 {
//!     dynamics.step(&actuators, Micros(1_000))?;
//! }
//! let height = Geodetic::from_ecef(&dynamics.state().position)?.height();
//! assert!((height.get::<length::meter>() - 100.0).abs() < 0.1);
//! # Ok::<(), strapdown::NavError>(())
//! ```

use core::f64::consts::{PI, TAU};

use strapdown::nalgebra::{Matrix3, SVector, Vector3, Vector4};
use strapdown::uom::si::f64::{Angle, Length, Mass, MassDensity};
use strapdown::uom::si::{length, mass};
use strapdown::{Body, LinearVelocity, NavError, Vec3};

use crate::limits::command_within;
use crate::{Airframe, Conditions, ContactPoint, Loads, MassProperties};

// The airframe.

/// In kg.
pub(crate) const MASS: f64 = 11.0;
/// About the forward, right and down axis, in kg m^2.
pub(crate) const INERTIA: [f64; 3] = [0.8244, 1.135, 1.759];
/// The product of inertia of the forward and the down axis, in kg m^2.
pub(crate) const INERTIA_FORWARD_DOWN: f64 = 0.1204;
/// In m^2.
const WING_AREA: f64 = 0.55;
/// In m.
pub(crate) const WING_SPAN: f64 = 2.8956;
/// Of the wing, front to back, in m.
const CHORD: f64 = 0.189_94;

/// Where it touches the ground, forward, right and down from the centre of mass, in m. With each point is the mass, in
/// kg, under whose weight it sinks in by 5 mm.
const CONTACT_POINTS: [([f64; 3], f64); 5] = [
    // The belly, which carries the aircraft: under the nose, and at the back of the fuselage.
    ([0.55, 0.0, 0.12], MASS / 2.0),
    ([-0.35, 0.0, 0.12], MASS / 2.0),
    // The tips of the wing.
    ([0.0, -WING_SPAN / 2.0, -0.1], 1.0),
    ([0.0, WING_SPAN / 2.0, -0.1], 1.0),
    // The tail.
    ([-1.19, 0.0, -0.1], 1.0),
];

// The coefficients of the air's forces and torques. They have no unit, and all angles are in rad.

/// What a force or a torque in the plane of symmetry depends on.
struct Longitudinal {
    constant: f64,
    angle_of_attack: f64,
    pitch_rate: f64,
    elevator: f64,
}

/// What a force or a torque to the side depends on.
struct Lateral {
    sideslip: f64,
    roll_rate: f64,
    yaw_rate: f64,
    aileron: f64,
    rudder: f64,
}

const LIFT: Longitudinal = Longitudinal {
    constant: 0.23,
    angle_of_attack: 5.61,
    pitch_rate: 7.95,
    elevator: 0.13,
};
/// The torque that pitches the nose up.
const PITCH: Longitudinal = Longitudinal {
    constant: 0.0135,
    angle_of_attack: -2.74,
    pitch_rate: -38.21,
    elevator: -0.99,
};
/// The force to the right.
const SIDE: Lateral = Lateral {
    sideslip: -0.83,
    roll_rate: 0.0,
    yaw_rate: 0.0,
    aileron: 0.075,
    rudder: 0.19,
};
/// The torque that rolls the aircraft to the right.
const ROLL: Lateral = Lateral {
    sideslip: -0.13,
    roll_rate: -0.51,
    yaw_rate: 0.25,
    aileron: 0.17,
    rudder: 0.0024,
};
/// The torque that yaws the nose to the right.
const YAW: Lateral = Lateral {
    sideslip: 0.073,
    roll_rate: -0.069,
    yaw_rate: -0.095,
    aileron: -0.011,
    rudder: -0.069,
};
/// The drag without lift.
const DRAG: f64 = 0.043;
/// The drag for each rad of the elevator, up or down.
const DRAG_OF_ELEVATOR: f64 = 0.0135;
/// Oswald's factor: how good the wing is at making lift with little drag. 1 is the best.
const WING_EFFICIENCY: f64 = 0.9;
/// The angle of attack in the middle of the stall, in rad.
const STALL_ANGLE: f64 = 0.47;
/// How sudden the stall is, per rad.
const STALL_SHARPNESS: f64 = 50.0;

// The motor and the propeller.

/// In m. That is 20 inches.
const PROPELLER_DIAMETER: f64 = 0.508;

/// A coefficient of the propeller. It depends on how far the propeller flies in one turn, in diameters.
struct Quadratic {
    constant: f64,
    linear: f64,
    square: f64,
}

const THRUST: Quadratic = Quadratic {
    constant: 0.093_57,
    linear: -0.060_44,
    square: -0.1079,
};
const PROPELLER_TORQUE: Quadratic = Quadratic {
    constant: 0.005_23,
    linear: 0.004_97,
    square: -0.016_64,
};
/// The torque of the motor for each ampere, in N m/A, which is also its voltage for each rad/s: 145 rpm/V.
const MOTOR_CONSTANT: f64 = 60.0 / (TAU * 145.0);
/// Of the motor, in ohm.
const RESISTANCE: f64 = 0.042;
/// The current that friction takes, in A.
const IDLE_CURRENT: f64 = 1.5;
/// Of a battery with 12 cells of 3.7 V, in V.
const BATTERY_VOLTAGE: f64 = 44.4;

// The actuators.

/// How far each surface goes to either side, in rad: 30 degrees.
///
/// That is our own choice, a sensible throw for a small servo. It sets the slowest level flight, 16 m/s: with more
/// elevator, the aircraft could fly slower before it stalls.
const SURFACE_LIMIT: f64 = PI / 6.0;
/// The time constants of the three surfaces and of the throttle, in s.
///
/// ROSflight gives the servos of this aircraft 0.02 s. That is as long as a servo that turns 60 degrees in 0.1 s
/// takes for 12 degrees.
///
/// No list has a value for the motor. 0.1 s is an estimate: a 20-inch propeller of 0.1 kg has an inertia of about
/// 0.002 kg m^2, so 45 A more than it needs, which are 3 N m, bring it from 80 to 105 turns per second in 0.1 s. The
/// 45 A are assumed too: that much, the speed controller is taken to allow.
pub(crate) const TIME_CONSTANTS: Vector4<f64> = Vector4::new(0.02, 0.02, 0.02, 0.1);

/// What the elevator, the ailerons, the rudder and the motor of a fixed-wing aircraft are told to do.
///
/// All zero is a straight glide with the motor off. A number past a limit has the effect of the limit.
///
/// # Examples
///
/// Into a climbing turn to the right:
///
/// ```
/// use strapdown::uom::si::angle;
/// use strapdown::uom::si::f64::Angle;
/// use strapdown_physics::FixedWingActuators;
///
/// let degrees = Angle::new::<angle::degree>;
/// let climbing_turn = FixedWingActuators {
///     elevator: degrees(-10.0),
///     aileron: degrees(5.0),
///     rudder: degrees(-1.0),
///     throttle: 0.9,
/// };
/// # assert!(climbing_turn != FixedWingActuators::default());
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FixedWingActuators {
    /// The elevator, at the back of the tailplane. **Positive is down, which pushes the nose down**, like a stick
    /// pushed forward. For a climb it is negative.
    pub elevator: Angle,
    /// The ailerons, at the back of the wings. **Positive rolls the aircraft to the right**, like a stick to the
    /// right: the left aileron goes down and the right one up, each by this angle.
    pub aileron: Angle,
    /// The rudder, at the back of the fin. **Positive is to the left, which yaws the nose to the left**, like the
    /// left pedal.
    pub rudder: Angle,
    /// How much of the battery's voltage the motor gets, from 0 to 1.
    pub throttle: f64,
}

/// A small fixed-wing aircraft. The [module](self) has its equations, the source of its numbers, how it flies and
/// an example.
///
/// Four numbers lag behind its [`FixedWingActuators`]: where the elevator, the aileron and the rudder are, in rad,
/// and the throttle that has got through to the motor. [`settled`](Self::settled) gives them for a start.
///
/// The motor's speed isn't one of them. This model leaves out the time that it takes to change: it follows at once from
/// the airspeed and the throttle that lags.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aerosonde {
    mass: MassProperties,
}

impl Aerosonde {
    /// The Aerosonde.
    ///
    /// # Errors
    ///
    /// None in practice: [`MassProperties::new`] checks the mass and the inertia, which are always the same here.
    pub fn new() -> Result<Self, NavError> {
        let mut inertia = Matrix3::from_diagonal(&INERTIA.into());
        inertia.m13 = -INERTIA_FORWARD_DOWN;
        inertia.m31 = -INERTIA_FORWARD_DOWN;
        Ok(Self {
            mass: MassProperties::new(Mass::new::<mass::kilogram>(MASS), inertia)?,
        })
    }

    /// Its states after `actuators` have been held for a while. A demand past a limit ends at the limit, and one that isn't
    /// finite is a NaN.
    pub fn settled(actuators: &FixedWingActuators) -> SVector<f64, 4> {
        let surface = |angle: Angle| command_within(angle.value, -SURFACE_LIMIT, SURFACE_LIMIT);
        Vector4::new(
            surface(actuators.elevator),
            surface(actuators.aileron),
            surface(actuators.rudder),
            command_within(actuators.throttle, 0.0, 1.0),
        )
    }
}

impl Airframe<4> for Aerosonde {
    type Actuators = FixedWingActuators;

    fn mass(&self, _states: &SVector<f64, 4>) -> Result<MassProperties, NavError> {
        Ok(self.mass)
    }

    fn state_rate(
        &self,
        states: &SVector<f64, 4>,
        actuators: &FixedWingActuators,
        _conditions: &Conditions,
    ) -> SVector<f64, 4> {
        (Self::settled(actuators) - states).component_div(&TIME_CONSTANTS)
    }

    fn loads(&self, states: &SVector<f64, 4>, conditions: &Conditions) -> Loads {
        let Conditions { body, air, .. } = conditions;
        let [elevator, aileron, rudder, throttle] = (*states).into();
        let [roll_rate, pitch_rate, yaw_rate] = (*body.rate.si()).into();
        let flow = Airflow::new(&air.velocity, air.air.density);
        let along = flow.longitudinal(pitch_rate, elevator);
        let across = flow.lateral_loads([roll_rate, yaw_rate], [aileron, rudder]);
        let propeller = Propeller::new(throttle, air.velocity.si().x, air.air.density);
        flow.sum(&along, &across, &propeller)
    }

    /// The two ends of the belly, the two tips of the wing and the tail.
    fn contact_points(&self) -> impl Iterator<Item = ContactPoint> {
        CONTACT_POINTS.into_iter().map(|([front, right, down], kilograms)| {
            let place = Vec3::forward_right_down::<length::meter>(front, right, down);
            let load = Mass::new::<mass::kilogram>(kilograms);
            ContactPoint::new(place, load, Length::new::<length::millimeter>(5.0))
        })
    }
}

/// How the air comes at the wing.
pub(crate) struct Airflow {
    /// From below, in rad. At rest, both angles are zero.
    pub(crate) angle_of_attack: f64,
    /// From the right, in rad.
    pub(crate) sideslip: f64,
    /// The force of a coefficient of 1, in N: the dynamic pressure times the area of the wing.
    force_scale: f64,
    /// The force of a coefficient of 1 for each m/s that a rate moves the wing through the air, in N s/m. It is
    /// `force_scale / (2 V)`.
    damping: f64,
}

/// The forces and the torque in the plane of symmetry, in N and N m.
pub(crate) struct LongitudinalLoads {
    lift: f64,
    drag: f64,
    pitch: f64,
}

/// The force to the right in N, and the torques that roll and yaw to the right, in N m.
pub(crate) struct LateralLoads {
    side: f64,
    roll: f64,
    yaw: f64,
}

impl Airflow {
    pub(crate) fn new(velocity: &Vec3<Body, LinearVelocity>, density: MassDensity) -> Self {
        let [forward, right, down] = (*velocity.si()).into();
        let airspeed = velocity.norm().value;
        let density = density.value;
        Self {
            angle_of_attack: libm::atan2(down, forward),
            sideslip: libm::atan2(right, libm::hypot(forward, down)),
            force_scale: density * airspeed * airspeed / 2.0 * WING_AREA,
            damping: density * airspeed / 4.0 * WING_AREA,
        }
    }

    /// Lift, drag and pitching torque.
    pub(crate) fn longitudinal(&self, pitch_rate: f64, elevator: f64) -> LongitudinalLoads {
        let angle = self.angle_of_attack;
        let (sine, cosine) = libm::sincos(angle);
        let stalled = stalled(angle);
        let blend = |attached: f64, plate: f64| (1.0 - stalled) * attached + stalled * plate;
        // How fast the pitch rate moves the wing's back edge down, in m/s.
        let turning = CHORD * pitch_rate;

        let attached_lift = LIFT.constant + LIFT.angle_of_attack * angle;
        let lift = blend(attached_lift, 2.0 * sine * sine.abs() * cosine);
        let aspect_ratio = WING_SPAN * WING_SPAN / WING_AREA;
        let induced_drag = attached_lift * attached_lift / (PI * WING_EFFICIENCY * aspect_ratio);
        let drag = DRAG + blend(induced_drag, 2.0 * sine * sine * sine.abs());
        let pitch = PITCH.constant + PITCH.angle_of_attack * blend(angle, sine);
        LongitudinalLoads {
            lift: self.force_scale * (lift + LIFT.elevator * elevator) + self.damping * LIFT.pitch_rate * turning,
            drag: self.force_scale * (drag + DRAG_OF_ELEVATOR * elevator.abs()),
            pitch: CHORD
                * (self.force_scale * (pitch + PITCH.elevator * elevator) + self.damping * PITCH.pitch_rate * turning),
        }
    }

    /// Side force, and the torques about the forward and the down axis.
    pub(crate) fn lateral_loads(&self, rates: [f64; 2], surfaces: [f64; 2]) -> LateralLoads {
        LateralLoads {
            side: self.lateral(&SIDE, rates, surfaces),
            roll: WING_SPAN * self.lateral(&ROLL, rates, surfaces),
            yaw: WING_SPAN * self.lateral(&YAW, rates, surfaces),
        }
    }

    /// All of these together, along the axes of the body.
    pub(crate) fn sum(&self, along: &LongitudinalLoads, across: &LateralLoads, propeller: &Propeller) -> Loads {
        // The lift is square to the air that comes at the aircraft from ahead and below, and the drag is along it.
        let (sine, cosine) = libm::sincos(self.angle_of_attack);
        let force = Vector3::new(
            propeller.thrust + along.lift * sine - along.drag * cosine,
            across.side,
            -along.lift * cosine - along.drag * sine,
        );
        let torque = Vector3::new(across.roll - propeller.torque, along.pitch, across.yaw);
        Loads {
            force: Vec3::from_si(force),
            torque: Vec3::from_si(torque),
        }
    }

    /// The force to the side that `row` stands for, in N. For a torque, it is the one that acts at the end of an
    /// arm as long as the span.
    fn lateral(&self, row: &Lateral, [roll_rate, yaw_rate]: [f64; 2], [aileron, rudder]: [f64; 2]) -> f64 {
        let steady = row.sideslip * self.sideslip + row.aileron * aileron + row.rudder * rudder;
        let turning = WING_SPAN * (row.roll_rate * roll_rate + row.yaw_rate * yaw_rate);
        self.force_scale * steady + self.damping * turning
    }
}

/// How much of the wing is stalled at an angle of attack in rad: 0 in normal flight, 1/2 at [`STALL_ANGLE`] to
/// either side, and 1 far past it.
pub(crate) fn stalled(angle_of_attack: f64) -> f64 {
    let above = libm::exp(-STALL_SHARPNESS * (angle_of_attack - STALL_ANGLE));
    let below = libm::exp(STALL_SHARPNESS * (angle_of_attack + STALL_ANGLE));
    (1.0 + above + below) / ((1.0 + above) * (1.0 + below))
}

/// What the propeller does.
pub(crate) struct Propeller {
    /// Forward, in N. It is negative if the aircraft flies faster than the propeller pulls.
    pub(crate) thrust: f64,
    /// What it takes to turn it, in N m. It is negative if the air turns it.
    pub(crate) torque: f64,
}

impl Propeller {
    /// The propeller at the speed where its torque is the motor's. It flies at `speed`, in m/s along its axis.
    ///
    /// The motor's torque falls linearly with its speed. The propeller's is quadratic, so this is the positive
    /// root of `square n^2 + linear n = torque_at_rest`, with `n` in turns per second.
    pub(crate) fn new(throttle: f64, speed: f64, density: MassDensity) -> Self {
        let density = density.value;
        // How many diameters it flies in a second. Air from behind counts as still.
        let advance = speed.max(0.0) / PROPELLER_DIAMETER;
        let force_scale = density * libm::pow(PROPELLER_DIAMETER, 4.0);
        let torque_scale = force_scale * PROPELLER_DIAMETER;

        let current_at_rest = BATTERY_VOLTAGE * throttle / RESISTANCE - IDLE_CURRENT;
        let torque_at_rest =
            MOTOR_CONSTANT * current_at_rest - torque_scale * PROPELLER_TORQUE.square * advance * advance;
        let linear =
            torque_scale * PROPELLER_TORQUE.linear * advance + TAU * MOTOR_CONSTANT * MOTOR_CONSTANT / RESISTANCE;
        let square = torque_scale * PROPELLER_TORQUE.constant;
        // Below zero, friction holds the motor still, where the book's equation would turn it backwards. This form of
        // the root isn't a difference of two numbers.
        let drive = torque_at_rest.max(0.0);
        let turns = 2.0 * drive / (linear + libm::sqrt(linear * linear + 4.0 * square * drive));

        let quadratic = |row: &Quadratic| {
            row.constant * turns * turns + row.linear * turns * advance + row.square * advance * advance
        };
        Self {
            thrust: force_scale * quadratic(&THRUST),
            torque: torque_scale * quadratic(&PROPELLER_TORQUE),
        }
    }

    /// The throttle that gives this thrust, in N, where the propeller stays in its place. Below zero counts as zero.
    pub(crate) fn throttle_at_rest(thrust: f64, density: MassDensity) -> f64 {
        let force_scale = density.value * libm::pow(PROPELLER_DIAMETER, 4.0);
        let square = thrust.max(0.0) / (force_scale * THRUST.constant);
        let turns = libm::sqrt(square);
        let torque = force_scale * PROPELLER_DIAMETER * PROPELLER_TORQUE.constant * square;
        let current = torque / MOTOR_CONSTANT + IDLE_CURRENT;
        (current * RESISTANCE + TAU * MOTOR_CONSTANT * turns) / BATTERY_VOLTAGE
    }
}
