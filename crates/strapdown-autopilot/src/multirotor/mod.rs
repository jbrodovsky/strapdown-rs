//! The multirotor with four rotors: from a point of a trajectory to the speeds of its motors.
//!
//! A multirotor can push only along its own up axis, so it moves by tilting. [`Multirotor`] gets from its command to
//! its motors in these steps, which are in this order in the file:
//!
//! 1. **Position error to force.** `regulate`'s [`TranslationController`] gives the force that takes the vehicle to
//!    the point and carries its weight. To it comes the force against a steady wind, which the vehicle learns.
//! 2. **Limits.** The force must be one that the vehicle can give without tilting too far.
//! 3. **Force to attitude.** `regulate`'s [`PointingFrame`] finds the attitude whose up axis is along the force and
//!    whose nose is along the wanted heading. The thrust is the part of the force along the up axis.
//! 4. **Torque to motors.** An attitude controller has made a torque of the attitude.
//!    [`weighted_least_squares`] shares it and the thrust out among the motors, and if they can't give both, yaw is
//!    given up first.
//!
//! The first three are [`Vehicle::attitude_and_thrust`], and the last is [`Vehicle::allocate`].
//!
//! # Motors
//!
//! The rotors are in an X, all equally far from the centre of mass, in the order that PX4 has for a quadrotor. The
//! drag of a rotor turns the vehicle the other way than the rotor turns:
//!
//! | Motor | Where it is | Its rotor turns, seen from above | It turns the vehicle |
//! |---|---|---|---|
//! | 0 | front right | counterclockwise | right |
//! | 1 | back left | counterclockwise | right |
//! | 2 | front left | clockwise | left |
//! | 3 | back right | clockwise | left |
//!
//! # Examples
//!
//! One round of control for a quadrotor of 2 kg that is 1 m south of its point. It must put its nose down to go
//! there, for which the motors at the back turn faster:
//!
//! ```
//! use strapdown_autopilot::regulate::geometric::{AttitudeController, AttitudeGains};
//! use strapdown_autopilot::strapdown::nalgebra::{Matrix3, Vector3};
//! use strapdown_autopilot::strapdown::uom::si::f64::{
//!     Angle, AngularVelocity, Force, Length, Mass, MassRate, Time, Velocity,
//! };
//! use strapdown_autopilot::strapdown::uom::si::{
//!     angle, angular_velocity, force, length, mass, mass_rate, time, torque, velocity,
//! };
//! use strapdown_autopilot::strapdown::{Micros, Rot, Vec3};
//! use strapdown_autopilot::{
//!     FlightState, Multirotor, MultirotorProperties, MultirotorResponse, TrajectoryPoint, Vehicle, torque_and_thrust,
//!     torque_limits,
//! };
//!
//! let properties = MultirotorProperties {
//!     mass: Mass::new::<mass::kilogram>(2.0),
//!     rotor_offset: Length::new::<length::meter>(0.174),
//!     max_rotor_speed: AngularVelocity::new::<angular_velocity::radian_per_second>(1000.0),
//!     max_rotor_thrust: Force::new::<force::newton>(8.55),
//!     torque_per_thrust: Length::new::<length::meter>(0.016),
//!     max_drag_per_airspeed: MassRate::new::<mass_rate::kilogram_per_second>(0.081),
//! };
//! let response = MultirotorResponse {
//!     position_time: Time::new::<time::second>(0.6),
//!     velocity_time: Time::new::<time::second>(0.2),
//!     wind_time: Time::new::<time::second>(2.0),
//!     approach_speed: Velocity::new::<velocity::meter_per_second>(3.0),
//! };
//! let mut vehicle = Multirotor::new(&properties, &response)?;
//! let limits = torque_limits(Vec3::forward_right_down::<torque::newton_meter>(2.5, 2.5, 0.23))?;
//! let inertia = Matrix3::from_diagonal(&Vector3::new(0.0217, 0.0217, 0.0400));
//! let mut law = AttitudeController::new(AttitudeGains { attitude: 3.0, rate: 0.5 }, inertia, limits)?;
//!
//! let command = TrajectoryPoint {
//!     position: Vec3::north_east_down::<length::meter>(1.0, 0.0, -100.0),
//!     velocity: Vec3::zeros(),
//!     acceleration: Vec3::zeros(),
//!     heading: Angle::new::<angle::degree>(0.0),
//! };
//! let now = FlightState {
//!     time: Micros(0),
//!     position: Vec3::north_east_down::<length::meter>(0.0, 0.0, -100.0),
//!     velocity: Vec3::zeros(),
//!     attitude: Rot::level_north(),
//!     rate: Vec3::zeros(),
//!     height: Length::new::<length::meter>(300.0),
//!     dynamic_pressure: None,
//! };
//! let elapsed = Time::new::<time::millisecond>(20.0);
//! let wanted = vehicle.attitude_and_thrust(&command, &now, elapsed)?;
//! assert!(wanted.attitude.roll_pitch_heading().pitch < Angle::new::<angle::degree>(-30.0));
//!
//! let demand = torque_and_thrust(&mut law, &wanted, &now, elapsed)?;
//! let [front_right, back_left, front_left, back_right] = vehicle.allocate(&demand, &now)?.actuators;
//! assert!(back_left > front_right && back_right > front_left);
//! # Ok::<(), strapdown_autopilot::ControlFault>(())
//! ```

pub mod manoeuvres;

pub use manoeuvres::{MultirotorCommand, MultirotorManoeuvres, MultirotorMemory, MultirotorPilot};

use orientate::vehicle::wrap_angle;
use regulate::allocation::{WlsConfig, weighted_least_squares};
use regulate::geometric::{
    AttitudeReference, PointingFrame, PositionGains, TranslationController, TranslationReference, TranslationState,
    VectorDerivatives,
};
use regulate::limits::Saturation;
use regulate::loops::Inhibit;
use regulate::pid::{Gains, Pid};
use regulate::{ControlError, Controller, OutputLimits};
use strapdown::nalgebra::{Matrix4, Vector3, Vector4};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Mass, MassRate, Time, Velocity};
use strapdown::uom::si::{angular_velocity, force, length, time, velocity};
use strapdown::{LinearAcceleration, LinearVelocity, Ltp, Position, Rot, Vec3};

use crate::vehicle::PART_OF_COURSE_RATE;
use crate::{
    Allocated, AttitudeThrust, ControlFault, FlightState, FromPath, PathPoint, PathSetpoint, TorqueThrust, Vehicle,
};

/// The acceleration of a falling body, in m/s^2. The real one differs by up to 0.3 % from place to place, and the
/// vehicle learns the difference together with the wind.
const GRAVITY: f64 = 9.806_65;

/// The least and the most thrust that the vehicle asks for, as parts of what all motors give together. What is left
/// on either side is for turning.
const LEAST_THRUST: f64 = 0.1;
const MOST_THRUST: f64 = 0.9;

/// The part of the most thrust that is kept for a push to the side, if one is needed. Upwards, that costs 5 % at most.
///
/// Without it, a vehicle that needs all its thrust to stop sinking has nothing left against the wind: an x500 that was
/// told to hold in a strong downdraft drifted 5 m. This is also the default of PX4 (`MPC_THR_XY_MARG`).
const KEPT_FOR_THE_SIDE: f64 = 0.3;

/// The largest tilt that the vehicle asks for, in degrees.
const MOST_TILT: f64 = 45.0;

/// How far the wanted heading may be from the present one, in degrees. One that is farther counts as one this far.
///
/// `regulate`'s attitude error, which both attitude controllers use, is that of the whole attitude at once. The
/// farther the heading is off, the less it pulls the vehicle level: 93 % at 30 degrees, half at 90, and nothing at
/// 180. So a vehicle that has to turn round, or that can't hold its heading, would fall over.
const MOST_TURN: f64 = 30.0;

/// The least position time, in velocity times. With this and the attitude controller of the tests, an x500 goes past
/// its point by 5 % of the way, and with two velocity times by 21 %. With the slowest attitude controller that
/// [`MultirotorResponse`] allows, it is more.
const LEAST_POSITION_TIME: f64 = 3.0;

/// The least wind time, in velocity times. An attitude controller that just fits lags by about one velocity time. Then
/// the vehicle swings for good with a wind time below 2.1, by Routh's criterion, and this is about twice that.
const LEAST_WIND_TIME: f64 = 4.5;

/// The largest force against the wind that the vehicle learns, along each axis, as a part of its weight. For PX4's
/// x500, it is the drag in a wind of 20 m/s.
const MOST_WIND_FORCE: f64 = 0.25;

/// The steepest path that the vehicle flies, up or down, in metres of height for each metre along the ground.
///
/// The vehicle takes its height from the closest point of its path. So if it is wrong about its place along the path,
/// its height is wrong by this many times as much. It should stay within 2 m RMS of its height. In simulation, an x500
/// whose fixes had errors of 1.5 m to the north and to the east was off by 1.7 m RMS with this slope, by 2.0 m with a
/// slope of 4, and by 4.2 m with one of 10.
const STEEPEST: f64 = 3.0;

/// How much it counts that the motors give the roll and pitch, the thrust, and the yaw that are asked for. Each is
/// in newtons of a motor's thrust, and the allocation squares them, so roll and pitch come about 1000 times before
/// the thrust, and that 1000 times before the yaw.
const TILT_PRIORITY: f64 = 1000.0;
const THRUST_PRIORITY: f64 = 30.0;
const YAW_PRIORITY: f64 = 1.0;

/// How much more it counts to give what is asked for than to do it with little thrust. The allocation always gives a
/// little less because of that. With this number it is under 0.01 % of the most, far less than what is
/// [`TOO_SMALL`].
const DEMAND_OVER_EFFORT: f64 = 1e4;

/// A missing torque or thrust below this part of the most that the motors can give is too small to matter, and
/// counts as none. The priorities above are weights, so when the motors can't give all of the yaw, a little of
/// everything else is missing too: up to 0.1 % of the most when the demand is twice the yaw torque that they have.
const TOO_SMALL: f64 = 0.01;

/// A point of a trajectory: where to be at this moment, and how to move there.
///
/// A vehicle that should stay in one place gets zeros for the velocity and the acceleration.
///
/// The point of a fast trajectory must move steadily, and not jump. On a circle of 2 m radius at 4 m/s, a simulated
/// x500 whose point jumped ahead by half a second stayed 1.8 m away from it for good.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrajectoryPoint {
    /// Where to be, on the tangent plane of [`FlightState::position`].
    ///
    /// The third number says how far **below the plane, and that is not a height**: the plane is flat and the Earth
    /// is round, so 10 km from the origin, a height above the ellipsoid and this number are 8 m apart. The vehicle
    /// follows the plane because position, velocity and acceleration are then one motion along the same axes.
    ///
    /// To go to a `height` above the ellipsoid, such as that of a path, go down by the difference to the present one:
    /// `now.position.z + (now.height - height)`. That the plane is flat makes no difference over so short a way.
    pub position: Vec3<Ltp, Position>,
    /// The velocity relative to the Earth.
    pub velocity: Vec3<Ltp, LinearVelocity>,
    /// The acceleration, without gravity: zero for a vehicle that hovers or flies straight on.
    pub acceleration: Vec3<Ltp, LinearAcceleration>,
    /// Where the nose points, clockwise from north.
    pub heading: Angle,
}

impl FromPath for TrajectoryPoint {
    /// The vehicle is at the closest point of the leg, moves along the leg from there and climbs with it. It turns with
    /// the course of the law, and has its nose along it.
    ///
    /// So the position control of the multirotor is what brings it to its leg and holds it there, and **the choice of
    /// the path law matters little**. In simulation, the RMS distances of all four from a line, an orbit and a corner
    /// differ by a few centimetres at most. Far from its leg, the vehicle comes back towards it at
    /// [`approach_speed`](MultirotorResponse::approach_speed), whatever the law says.
    ///
    /// The velocity isn't along the course of the law, because that of `PurePursuit` is the one that the vehicle has
    /// already. A motion across the leg would then be no error, and nothing would damp the pull of the closest point:
    /// an x500 swung across its leg by more than 1 m.
    fn from_path(setpoint: &PathSetpoint, now: &FlightState) -> Self {
        let PathPoint { north, east, height } = setpoint.closest;
        // From a height above the ellipsoid to a place below the plane, as the docs of `position` say.
        let down = now.position.si().z + (now.height - height).value;
        let speed = setpoint.speed.value;
        let along_the_leg = direction(setpoint.leg_course.value) * speed;
        let right_of_the_course = Vector3::z().cross(&direction(setpoint.course.value));
        Self {
            position: Vec3::north_east_down::<length::meter>(north.value, east.value, down),
            velocity: Vec3::from_si(along_the_leg - Vector3::z() * setpoint.climb_rate.value),
            acceleration: Vec3::from_si(right_of_the_course * speed * setpoint.course_rate.value),
            heading: setpoint.course,
        }
    }
}

/// What the control of a [`Multirotor`] knows about the vehicle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultirotorProperties {
    /// The mass of the whole vehicle.
    pub mass: Mass,
    /// How far each rotor is in front of or behind the centre of mass, and just as far to its right or left.
    pub rotor_offset: Length,
    /// The highest speed of a rotor.
    pub max_rotor_speed: AngularVelocity,
    /// The thrust of one rotor at the highest speed. At any other, it goes with the square of the speed.
    pub max_rotor_thrust: Force,
    /// The torque of a rotor about its axis, over its thrust.
    pub torque_per_thrust: Length,
    /// The drag of one rotor at the highest speed, over the speed of the air across it. The unit kg/s is N per m/s.
    ///
    /// Only [`Multirotor::max_airspeed`] needs it. In flight, the vehicle learns the force of the air.
    pub max_drag_per_airspeed: MassRate,
}

/// How quickly a [`Multirotor`] gets to where it should be.
///
/// The numbers depend on each other. [`Multirotor::new`] refuses those that break a bound given here.
///
/// It can't check the attitude controller, which has to be fast enough too, since the vehicle must tilt before it can
/// move. Otherwise the vehicle swings. For roll and for pitch:
///
/// ```text
/// attitude gain / inertia >= (2 / velocity_time)^2
/// ```
///
/// The attitude gain is the torque per angle, in N m/rad. For `regulate`'s `AttitudeController` it is
/// `AttitudeGains::attitude`. For a [`PidAttitude`](crate::PidAttitude) it is the proportional gain over the time
/// constant.
///
/// That is the least that it takes, and not always enough. With a `velocity_time` of 0.05 s, the motors of an x500 are
/// too slow for any attitude controller. With one of 0.5 s or more, a controller that just meets the bound is so weak
/// that wind can blow the vehicle far off its point, because the drag of the rotors acts above the centre of mass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultirotorResponse {
    /// An error of the position shrinks to about a third in this time.
    ///
    /// At least 3 times `velocity_time`. With less, the vehicle swings past its point.
    pub position_time: Time,
    /// An error of the velocity shrinks to about a third in this time.
    pub velocity_time: Time,
    /// The time over which the vehicle learns the force of a steady wind.
    ///
    /// At least 4.5 times `velocity_time`. With half of that, the vehicle can swing for good.
    pub wind_time: Time,
    /// How fast the vehicle closes in on a point that is far away. The velocity of the point itself comes on top.
    ///
    /// **This sets how long the vehicle takes to get back to a leg that it is far off.** The speed of the leg goes along
    /// the leg only. So with 3 m/s, an x500 needs about 11 s for 30 m, whatever the speed and the path law.
    ///
    /// At most `position_time` times the acceleration with which the vehicle can stop in every direction. Much faster
    /// than that, it goes past its point. That acceleration is the least of three:
    ///
    /// - to stop on the way down: 90 % of the thrust of all motors over the mass, minus gravity,
    /// - to stop on the way up: gravity, minus 10 % of that thrust over the mass,
    /// - to stop without too much tilt: gravity times the sine of 45 degrees.
    ///
    /// PX4's x500 has 5.6 m/s^2. With a position time of 0.6 s, that makes 3.3 m/s.
    pub approach_speed: Velocity,
}

/// The control of a multirotor with four rotors. The [module](self) has the steps, the order of the motors and an
/// example.
///
/// It holds its height first: where the thrust isn't enough for all, it gives up the way to the side. It never asks
/// for more than 45 degrees of tilt or a force that points down, so it stays upright on its way to a point below it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Multirotor {
    /// In kg.
    mass: f64,
    /// What all four motors give together, in N.
    max_thrust: f64,
    max_rotor_speed: AngularVelocity,
    /// The drag of all four rotors together at their highest speed, over the speed of the air, in kg/s.
    max_drag_per_airspeed: f64,
    approach_speed: Velocity,
    /// How far away a point may count as being, in m.
    farthest_way: f64,
    position_time: Time,
    translation: TranslationController<f64>,
    pointing: PointingFrame<f64>,
    /// What 1 N of each motor gives. The columns are the motors, and the rows roll, pitch and yaw in N m, and thrust.
    effect: Matrix4<f64>,
    /// The most that the motors can give of each row of `effect`.
    most_effect: Vector4<f64>,
    motor_limits: [OutputLimits<f64>; 4],
    priorities: WlsConfig<f64, 4, 4>,
    /// One for the force along each axis of the plane. They only integrate.
    against_wind: [Pid<f64>; 3],
    last_command: Option<TrajectoryPoint>,
    /// Whether the last force was more than the limits allow.
    force_is_limited: bool,
    /// Whether the motors gave less than was asked of them at any time since the last command.
    motors_are_limited: bool,
}

impl Multirotor {
    /// The control of a vehicle with these `properties`, which gets to where it should be as `response` says.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault::Setting`] that names the number that can't work:
    ///
    /// - one that is not finite or not more than zero,
    /// - a mass that the vehicle can't hold in the air with between 10 % and 90 % of the thrust of all motors,
    /// - one of the `response` beyond the bound in its documentation.
    pub fn new(properties: &MultirotorProperties, response: &MultirotorResponse) -> Result<Self, ControlFault> {
        check_that_all_are_positive(properties, response)?;
        check_that_it_can_fly(properties, response)?;
        let mass = properties.mass.value;
        let offset = properties.rotor_offset.value;
        let torque_per_thrust = properties.torque_per_thrust.value;
        let max_rotor_thrust = properties.max_rotor_thrust.value;
        let position_time = response.position_time.value;

        let velocity_gain = mass / response.velocity_time.value;
        let gains = PositionGains {
            position: velocity_gain / position_time,
            velocity: velocity_gain,
        };
        // The controller can limit each axis for itself only. Step 2 limits the whole force instead.
        let unlimited = [OutputLimits::symmetric(f64::MAX)?; 3];
        let against_wind = Pid::new(
            Gains::parallel(0.0, 1.0 / response.wind_time.value, 0.0)?,
            OutputLimits::symmetric(MOST_WIND_FORCE * mass * GRAVITY)?,
        );
        Ok(Self {
            mass,
            max_thrust: 4.0 * max_rotor_thrust,
            max_rotor_speed: properties.max_rotor_speed,
            max_drag_per_airspeed: 4.0 * properties.max_drag_per_airspeed.value,
            approach_speed: response.approach_speed,
            farthest_way: response.approach_speed.value * position_time,
            position_time: response.position_time,
            translation: TranslationController::new(gains, mass, Vector3::new(0.0, 0.0, GRAVITY), unlimited)?,
            pointing: PointingFrame::new(-Vector3::z(), Vector3::x())?,
            effect: effect_of_motors(offset, torque_per_thrust),
            // Two motors push one side up or turn the vehicle one way, and all four lift it.
            most_effect: Vector4::new(2.0 * offset, 2.0 * offset, 2.0 * torque_per_thrust, 4.0) * max_rotor_thrust,
            motor_limits: [OutputLimits::new(0.0, max_rotor_thrust)?; 4],
            priorities: WlsConfig {
                virtual_weights: Vector4::new(
                    TILT_PRIORITY / offset,
                    TILT_PRIORITY / offset,
                    YAW_PRIORITY / torque_per_thrust,
                    THRUST_PRIORITY,
                ),
                actuator_weights: Vector4::repeat(1.0),
                preferred: Vector4::zeros(),
                priority: DEMAND_OVER_EFFORT,
            },
            against_wind: [against_wind; 3],
            last_command: None,
            force_is_limited: false,
            motors_are_limited: false,
        })
    }

    /// The fastest that the vehicle flies through the air, in any direction. For PX4's x500, that is 20.1 m/s.
    ///
    /// There the drag of the rotors in a hover is a quarter of the weight, which is the largest force of the air that
    /// the vehicle learns to push against. Faster than that, it falls behind its point.
    pub fn max_airspeed(&self) -> Velocity {
        let weight = self.mass * GRAVITY;
        // The drag of a rotor goes with its speed, and its thrust with the square of that.
        let part_of_speed = libm::sqrt(weight / self.max_thrust);
        let drag_per_airspeed = self.max_drag_per_airspeed * part_of_speed;
        Velocity::new::<velocity::meter_per_second>(MOST_WIND_FORCE * weight / drag_per_airspeed)
    }

    /// The fastest that the vehicle climbs, and descends, along a path that it flies at this `speed` over the ground.
    /// For PX4's x500, that is 3 m/s, and less below 1 m/s.
    ///
    /// It is the [`approach_speed`](MultirotorResponse::approach_speed), at which the vehicle goes to an orbit at
    /// another height. Along a line, an x500 could climb a tenth faster, but one limit is easier to understand than
    /// two. And it is no more than three times `speed`: on a path that is almost upright, a small error of the place
    /// along it is a large one of the height.
    pub fn max_climb_rate(&self, speed: Velocity) -> Velocity {
        self.approach_speed.min(STEEPEST * speed)
    }

    /// The largest push to the side in N next to a push of `up`, within the limits of the tilt and of the thrust.
    fn most_sideways(&self, up: f64) -> f64 {
        let most = MOST_THRUST * self.max_thrust;
        let by_tilt = up * libm::tan(MOST_TILT.to_radians());
        let by_thrust = libm::sqrt(most * most - up * up);
        by_tilt.min(by_thrust)
    }
}

fn check_that_all_are_positive(
    properties: &MultirotorProperties,
    response: &MultirotorResponse,
) -> Result<(), ControlFault> {
    let MultirotorProperties {
        mass,
        rotor_offset,
        max_rotor_speed,
        max_rotor_thrust,
        torque_per_thrust,
        max_drag_per_airspeed,
    } = properties;
    let MultirotorResponse {
        position_time,
        velocity_time,
        wind_time,
        approach_speed,
    } = response;
    for (number, reason) in [
        (mass.value, "mass isn't a positive number"),
        (rotor_offset.value, "rotor_offset isn't a positive number"),
        (max_rotor_speed.value, "max_rotor_speed isn't a positive number"),
        (max_rotor_thrust.value, "max_rotor_thrust isn't a positive number"),
        (torque_per_thrust.value, "torque_per_thrust isn't a positive number"),
        (
            max_drag_per_airspeed.value,
            "max_drag_per_airspeed isn't a positive number",
        ),
        (position_time.value, "position_time isn't a positive number"),
        (velocity_time.value, "velocity_time isn't a positive number"),
        (wind_time.value, "wind_time isn't a positive number"),
        (approach_speed.value, "approach_speed isn't a positive number"),
    ] {
        if !number.is_finite() || number <= 0.0 {
            return Err(ControlFault::Setting(reason));
        }
    }
    Ok(())
}

/// Refuses a vehicle that can't hover, and a response that would make it miss its point or swing.
fn check_that_it_can_fly(properties: &MultirotorProperties, response: &MultirotorResponse) -> Result<(), ControlFault> {
    let spare_acceleration = spare_acceleration(properties);
    let [position_time, velocity_time] = [response.position_time, response.velocity_time].map(|time| time.value);
    let fastest_approach = spare_acceleration * position_time;

    let reason = if spare_acceleration <= 0.0 {
        "mass is too high or too low to hover with 10 % to 90 % of the thrust"
    } else if is_below(fastest_approach, response.approach_speed.value) {
        "approach_speed is too high to stop within position_time"
    } else if is_below(position_time, LEAST_POSITION_TIME * velocity_time) {
        "position_time is less than 3 times velocity_time"
    } else if is_below(response.wind_time.value, LEAST_WIND_TIME * velocity_time) {
        "wind_time is less than 4.5 times velocity_time"
    } else {
        return Ok(());
    };
    Err(ControlFault::Setting(reason))
}

/// How fast a hovering vehicle can get faster in any direction, in m/s^2.
///
/// In a hover, the force is the weight, straight up. From there, it may change by this much in any direction before it
/// comes to the most thrust, the least thrust or the most tilt.
fn spare_acceleration(properties: &MultirotorProperties) -> f64 {
    let most_acceleration = 4.0 * properties.max_rotor_thrust.value / properties.mass.value;
    (MOST_THRUST * most_acceleration - GRAVITY)
        .min(GRAVITY - LEAST_THRUST * most_acceleration)
        .min(GRAVITY * libm::sin(MOST_TILT.to_radians()))
}

/// Whether `number` is below `bound` by more than a rounding error: as an `f64`, 0.6 is below 3 * 0.2.
fn is_below(number: f64, bound: f64) -> bool {
    number < bound * (1.0 - 1e-9)
}

/// What 1 N of each motor does, in the order of the module's table. It rolls or pitches the vehicle by `tilt` and
/// turns it by `turn`, in N m.
fn effect_of_motors(tilt: f64, turn: f64) -> Matrix4<f64> {
    Matrix4::from_rows(&[
        // To the right, from the motors on the left.
        [-tilt, tilt, tilt, -tilt].into(),
        // Nose up, from the motors at the front.
        [tilt, -tilt, tilt, -tilt].into(),
        // To the right, from the rotors that turn counterclockwise.
        [turn, turn, -turn, -turn].into(),
        [1.0, 1.0, 1.0, 1.0].into(),
    ])
}

impl Vehicle for Multirotor {
    type Command = TrajectoryPoint;
    /// The speed of each motor, in the order of the [module](self)'s table.
    type Actuators = [AngularVelocity; 4];

    fn attitude_and_thrust(
        &mut self,
        command: &TrajectoryPoint,
        now: &FlightState,
        elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault> {
        let elapsed = elapsed.get::<time::second>();
        // On a copy, because a vehicle that fails must stay as it was.
        let mut next = *self;
        let wanted_force = next.force_towards(command, now, elapsed)?;
        let force = self.within_limits(&wanted_force);
        let wanted = self.attitude_along(&force, command, now, elapsed)?;
        let thrust = self.thrust_along(&force, now)?;
        next.force_is_limited = force != wanted_force;
        next.motors_are_limited = false;
        next.last_command = Some(*command);
        *self = next;
        Ok(AttitudeThrust {
            attitude: Rot::from_raw(wanted.attitude),
            rate: Vec3::from_si(wanted.angular_velocity),
            thrust: Force::new::<force::newton>(thrust),
        })
    }

    fn allocate(
        &mut self,
        demand: &TorqueThrust,
        _now: &FlightState,
    ) -> Result<Allocated<[AngularVelocity; 4]>, ControlFault> {
        let wanted = demand.torque.si().push(demand.thrust.get::<force::newton>());
        let thrusts = weighted_least_squares(&self.priorities, &self.effect, &wanted, &self.motor_limits)?;
        let missing = self.missing(&wanted, &thrusts);
        self.motors_are_limited |= missing != Vector4::zeros();
        Ok(Allocated {
            actuators: thrusts.map(|thrust| self.speed_for(thrust)).into(),
            missing_torque: Vec3::from_si(missing.xyz()),
        })
    }

    /// 80 % of what the vehicle can do while it moves at `speed` over the ground and holds its height. The tilt limits
    /// that, and for a heavy vehicle the thrust. Wind takes some of the tilt too. The `height` doesn't count, because
    /// [`MultirotorProperties`] have one thrust for all heights.
    ///
    /// For a speed of zero it is infinite, since a vehicle that stands still can set off in any direction.
    fn max_course_rate(&self, speed: Velocity, _height: Length) -> Result<AngularVelocity, ControlFault> {
        let push = PART_OF_COURSE_RATE * self.most_sideways(self.mass * GRAVITY);
        Ok(AngularVelocity::new::<angular_velocity::radian_per_second>(
            push / self.mass / speed.value,
        ))
    }
}

/// The steps between the command and the motors, in their order. Forces are in N along the axes of the plane, whose
/// third one points down.
impl Multirotor {
    /// Step 1: the force that takes the vehicle to its point and carries its weight against the wind.
    ///
    /// The controller adds a correction to the force that the command itself needs. A correction that lasts means that
    /// something pushes the vehicle, and the vehicle learns to push back.
    fn force_towards(
        &mut self,
        command: &TrajectoryPoint,
        now: &FlightState,
        elapsed: f64,
    ) -> Result<Vector3<f64>, ControlError> {
        let state = TranslationState {
            position: *now.position.si(),
            velocity: *now.velocity.si(),
        };
        // The controller asks for the speed that makes up the way in the position time. A point that is far away counts
        // as a closer one, so that this is never more than the approach speed.
        let way = (command.position.si() - state.position).cap_magnitude(self.farthest_way);
        let reference = TranslationReference {
            position: state.position + way,
            velocity: *command.velocity.si(),
            acceleration: *command.acceleration.si(),
        };
        let force = self.translation.update(&reference, &state, elapsed)?;
        let correction = force - self.force_for(command);
        Ok(force + self.force_against_wind(&correction, elapsed)?)
    }

    /// The force that a vehicle at its point needs to move as `command` says, without wind.
    fn force_for(&self, command: &TrajectoryPoint) -> Vector3<f64> {
        (command.acceleration.si() - Vector3::new(0.0, 0.0, GRAVITY)) * self.mass
    }

    /// The force that the vehicle has learned to need against the wind: an integral of the `correction`. It learns
    /// nothing while a limit is what keeps the vehicle from its point.
    fn force_against_wind(&mut self, correction: &Vector3<f64>, elapsed: f64) -> Result<Vector3<f64>, ControlError> {
        let hold = self.force_is_limited || self.motors_are_limited;
        let mut force = Vector3::zeros();
        for ((force, pid), correction) in force.iter_mut().zip(&mut self.against_wind).zip(correction) {
            if hold {
                // A `Pid` can be held in one direction only, so hold it in the one in which it would go.
                pid.inhibit(Saturation::from_commands(*correction, 0.0));
            }
            *force = pid.update(correction, &0.0, elapsed)?;
        }
        Ok(force)
    }

    /// Step 2: the closest force that the vehicle can give, with the upward part first but for
    /// [what is kept](KEPT_FOR_THE_SIDE) for the side.
    fn within_limits(&self, wanted: &Vector3<f64>) -> Vector3<f64> {
        let [least, most] = [LEAST_THRUST, MOST_THRUST].map(|part| part * self.max_thrust);
        let kept = wanted.xy().norm().min(KEPT_FOR_THE_SIDE * most);
        let up = (-wanted.z).clamp(least, libm::sqrt(most * most - kept * kept));
        let sideways = wanted.xy().cap_magnitude(self.most_sideways(up));
        sideways.push(-up)
    }

    /// Step 3: the attitude with the up axis along `force` and the nose along the heading, and how fast it turns.
    ///
    /// How fast it turns comes from the command alone: from the change of the force that it needs, and of its heading,
    /// since the last call. The change of `force` would be a little closer, but it has the noise of the velocity in
    /// it, divided by the short time between two calls: with 5 cm/s of noise at 50 Hz, the attitude controller would
    /// ask for nine times the torque.
    fn attitude_along(
        &self,
        force: &Vector3<f64>,
        command: &TrajectoryPoint,
        now: &FlightState,
        elapsed: f64,
    ) -> Result<AttitudeReference<f64>, ControlError> {
        let last = self.last_command.unwrap_or(*command);
        let (heading, is_within_reach) = heading_within_reach(command.heading, now);
        // A heading out of reach isn't the one that is turned to, so its change says nothing about how fast to turn.
        let turned_from = if is_within_reach { last.heading } else { command.heading };
        let [last_force, next_force] = [&last, command].map(|command| self.within_limits(&self.force_for(command)));
        self.pointing.reference(
            &VectorDerivatives {
                rate: (next_force - last_force) / elapsed,
                ..VectorDerivatives::constant(*force)
            },
            &VectorDerivatives {
                rate: (direction(command.heading.value) - direction(turned_from.value)) / elapsed,
                ..VectorDerivatives::constant(direction(heading))
            },
        )
    }

    /// Also step 3: the part of `force` along the up axis that the vehicle has now, and at least the least thrust. So
    /// a vehicle that still has to turn doesn't push itself the wrong way.
    fn thrust_along(&self, force: &Vector3<f64>, now: &FlightState) -> Result<f64, ControlError> {
        let up = now.attitude.raw() * -Vector3::z();
        let thrust = force.dot(&up);
        if thrust.is_finite() {
            Ok(thrust.max(LEAST_THRUST * self.max_thrust))
        } else {
            Err(ControlError::NonFinite)
        }
    }

    /// Step 4: what of the `wanted` torque and thrust the motors leave undone with these `thrusts`.
    fn missing(&self, wanted: &Vector4<f64>, thrusts: &Vector4<f64>) -> Vector4<f64> {
        let missing = wanted - self.effect * thrusts;
        missing.zip_map(&self.most_effect, |missing, most| {
            if missing.abs() < TOO_SMALL * most { 0.0 } else { missing }
        })
    }

    /// Also step 4: the speed at which one rotor has this `thrust`, which goes with the square of the speed.
    fn speed_for(&self, thrust: f64) -> AngularVelocity {
        self.max_rotor_speed * libm::sqrt(4.0 * thrust / self.max_thrust)
    }
}

/// The heading to turn to now on the way to the `wanted` one, in rad, and whether that is the wanted one itself.
fn heading_within_reach(wanted: Angle, now: &FlightState) -> (f64, bool) {
    // The heading that the vehicle has once it has rolled and pitched upright the shortest way. On its back, either
    // the nose or the right side points the other way, so neither shows it.
    let attitude = now.attitude.raw();
    let present = 2.0 * libm::atan2(attitude.k, attitude.w);
    let most = MOST_TURN.to_radians();
    let turn = wrap_angle(wanted.value - present);
    (present + turn.clamp(-most, most), turn.abs() <= most)
}

/// The level unit vector towards `heading`, in rad.
fn direction(heading: f64) -> Vector3<f64> {
    let (east, north) = libm::sincos(heading);
    Vector3::new(north, east, 0.0)
}

#[cfg(test)]
mod tests {
    use super::{GRAVITY, Multirotor, MultirotorProperties, MultirotorResponse, TrajectoryPoint};
    use crate::x500::{properties, response};
    use crate::{AttitudeThrust, ControlFault, FlightState, TorqueThrust, Vehicle};
    use regulate::ControlError;
    use std::format;
    use std::string::ToString;
    use strapdown::nalgebra::{Vector3, Vector4};
    use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Mass, Time, Velocity};
    use strapdown::uom::si::{acceleration, angle, angular_velocity, force, length, mass, time, torque, velocity};
    use strapdown::{Body, Ltp, Micros, RollPitchHeading, Rot, Vec3};

    /// The least and the most thrust of an x500, in N: 10 % and 90 % of four times 8.549 N.
    const LEAST: f64 = 3.4196;
    const MOST: f64 = 30.7764;

    fn vehicle() -> Multirotor {
        Multirotor::new(&properties(), &response()).unwrap()
    }

    /// The course turns with the push to the side, which is the weight times the tangent of the tilt. A path gets 80 %
    /// of that.
    #[test]
    fn the_tilt_limits_how_fast_the_course_turns() {
        let rate = |vehicle: &Multirotor, speed| {
            let speed = Velocity::new::<velocity::meter_per_second>(speed);
            let rate = vehicle.max_course_rate(speed, Length::default()).unwrap();
            rate.get::<angular_velocity::radian_per_second>()
        };
        for speed in [0.5, 5.0, 20.0] {
            assert!((rate(&vehicle(), speed) * speed - 0.8 * GRAVITY).abs() < 1e-12);
        }
        // With 90 % of the thrust, one of 3 kg can only push with 30.78 N in all, of which 29.42 N carry it.
        let heavy = MultirotorProperties {
            mass: Mass::new::<mass::kilogram>(3.0),
            ..properties()
        };
        let slow = MultirotorResponse {
            approach_speed: Velocity::new::<velocity::meter_per_second>(0.1),
            ..response()
        };
        let heavy = Multirotor::new(&heavy, &slow).unwrap();
        let sideways = (MOST * MOST - (3.0 * GRAVITY) * (3.0 * GRAVITY)).sqrt() / 3.0;
        assert!((rate(&heavy, 5.0) * 5.0 - 0.8 * sideways).abs() < 1e-12);
    }

    /// In a hover, the rotors of an x500 turn at 75.7 % of their highest speed and have a drag of 0.2443 N for each m/s
    /// of the air. A quarter of the weight is 4.903 N.
    #[test]
    fn its_fastest_airspeed_has_the_drag_that_it_can_learn() {
        let fastest = vehicle().max_airspeed().get::<velocity::meter_per_second>();
        assert!((fastest - 20.071).abs() < 1e-3, "{fastest}");
    }

    /// The approach speed of this one is 3 m/s. On a slow leg, three times the speed is less than that.
    #[test]
    fn it_climbs_as_fast_as_it_approaches_and_not_too_steeply() {
        for (speed, expected) in [(20.0, 3.0), (1.1, 3.0), (0.9, 2.7), (0.1, 0.3), (0.0, 0.0)] {
            let most = vehicle().max_climb_rate(Velocity::new::<velocity::meter_per_second>(speed));
            let most = most.get::<velocity::meter_per_second>();
            assert!((most - expected).abs() < 1e-12, "at {speed} m/s: {most}");
        }
    }

    fn seconds(number: f64) -> Time {
        Time::new::<time::second>(number)
    }

    /// Staying at a point this many metres from the origin.
    fn stay_at(north: f64, east: f64, down: f64) -> TrajectoryPoint {
        TrajectoryPoint {
            position: Vec3::north_east_down::<length::meter>(north, east, down),
            velocity: Vec3::zeros(),
            acceleration: Vec3::zeros(),
            heading: Angle::new::<angle::degree>(0.0),
        }
    }

    /// At rest at the origin.
    fn at_rest(attitude: Rot<Body, Ltp>) -> FlightState {
        FlightState {
            time: Micros(0),
            position: Vec3::zeros(),
            velocity: Vec3::zeros(),
            attitude,
            rate: Vec3::zeros(),
            height: Length::new::<length::meter>(100.0),
            dynamic_pressure: None,
        }
    }

    fn level() -> FlightState {
        at_rest(Rot::level_north())
    }

    /// What the vehicle wants after one call.
    fn wanted(vehicle: &mut Multirotor, command: &TrajectoryPoint, now: &FlightState) -> AttitudeThrust {
        vehicle.attitude_and_thrust(command, now, seconds(0.02)).unwrap()
    }

    /// The angle between the wanted up axis and the plane's, in degrees.
    fn tilt(wanted: &AttitudeThrust) -> f64 {
        let down = wanted.attitude.raw() * Vector3::z();
        down.angle(&Vector3::z()).to_degrees()
    }

    fn demand(roll: f64, pitch: f64, yaw: f64, thrust: f64) -> TorqueThrust {
        TorqueThrust {
            torque: Vec3::forward_right_down::<torque::newton_meter>(roll, pitch, yaw),
            thrust: Force::new::<force::newton>(thrust),
        }
    }

    /// The torque about each axis and the thrust that motors at these speeds give, worked out from the table in the
    /// module's documentation.
    fn given(speeds: [AngularVelocity; 4]) -> Vector4<f64> {
        let [front_right, back_left, front_left, back_right] =
            speeds.map(|speed| 8.549e-6 * speed.get::<angular_velocity::radian_per_second>().powi(2));
        Vector4::new(
            0.174 * (front_left + back_left - front_right - back_right),
            0.174 * (front_left + front_right - back_left - back_right),
            0.016 * (front_right + back_left - front_left - back_right),
            front_right + back_left + front_left + back_right,
        )
    }

    #[test]
    fn the_force_stays_within_thrust_and_tilt_with_the_upward_part_first() {
        // What is left to the side of 25 N upwards.
        let beside = (MOST * MOST - 25.0 * 25.0).sqrt();
        let cases = [
            ("enough of everything", [3.0, -4.0, -19.6], [3.0, -4.0, -19.6]),
            ("down", [0.0, 0.0, 100.0], [0.0, 0.0, -LEAST]),
            ("down and to the side", [100.0, 0.0, 100.0], [LEAST, 0.0, -LEAST]),
            ("too much tilt", [0.0, 50.0, -20.0], [0.0, 20.0, -20.0]),
            (
                "too much thrust",
                [20.0, 15.0, -25.0],
                [0.8 * beside, 0.6 * beside, -25.0],
            ),
            ("too much upwards alone", [0.0, 0.0, -100.0], [0.0, 0.0, -MOST]),
            (
                "too much upwards and little to the side",
                [0.0, 5.0, -100.0],
                [0.0, 5.0, -(MOST * MOST - 5.0 * 5.0).sqrt()],
            ),
            (
                "too much of both",
                [100.0, 0.0, -100.0],
                [0.3 * MOST, 0.0, -MOST * (1.0_f64 - 0.3 * 0.3).sqrt()],
            ),
        ];
        for (what, force, expected) in cases {
            let limited = vehicle().within_limits(&force.into());
            assert!(
                (limited - Vector3::from(expected)).amax() < 1e-9,
                "{what}: {limited:?} and not {expected:?}"
            );
        }
    }

    #[test]
    fn it_stays_upright_whatever_pulls_it_down() {
        let dive = TrajectoryPoint {
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(0.0, 0.0, 50.0),
            acceleration: Vec3::north_east_down::<acceleration::meter_per_second_squared>(0.0, 0.0, 30.0),
            ..stay_at(0.0, 0.0, 1000.0)
        };
        let wanted = wanted(&mut vehicle(), &dive, &level());
        assert!(tilt(&wanted) < 1e-6, "{} degrees", tilt(&wanted));
        assert!((wanted.thrust.get::<force::newton>() - LEAST).abs() < 1e-9);
    }

    #[test]
    fn it_does_not_push_itself_down_while_it_is_upside_down() {
        let upside_down = Rot::from_roll_pitch_heading(RollPitchHeading {
            roll: Angle::new::<angle::degree>(180.0),
            ..RollPitchHeading::default()
        });
        let wanted = wanted(&mut vehicle(), &stay_at(0.0, 0.0, -10.0), &at_rest(upside_down));
        assert!(tilt(&wanted) < 1e-6, "{} degrees", tilt(&wanted));
        assert!((wanted.thrust.get::<force::newton>() - LEAST).abs() < 1e-9);
    }

    #[test]
    fn a_heading_far_off_is_approached_the_short_way() {
        let heading = |present: f64, wanted_heading: f64| {
            let now = at_rest(Rot::from_roll_pitch_heading(RollPitchHeading {
                heading: Angle::new::<angle::degree>(present),
                ..RollPitchHeading::default()
            }));
            let command = TrajectoryPoint {
                heading: Angle::new::<angle::degree>(wanted_heading),
                ..stay_at(0.0, 0.0, 0.0)
            };
            let angles = wanted(&mut vehicle(), &command, &now).attitude.roll_pitch_heading();
            angles.heading.get::<angle::degree>()
        };
        for (present, wanted, expected) in [
            (10.0, 25.0, 25.0),
            (10.0, 100.0, 40.0),
            (170.0, -100.0, -160.0),
            (-170.0, 100.0, 160.0),
        ] {
            let found = heading(present, wanted);
            assert!((found - expected).abs() < 1e-9, "from {present} to {wanted}: {found}");
        }
    }

    #[test]
    fn only_a_heading_within_reach_says_how_fast_to_turn() {
        // How fast it wants to turn when the wanted heading jumps from 0 by this many degrees within 20 ms.
        let turn_rate = |degrees: f64| {
            let mut vehicle = vehicle();
            wanted(&mut vehicle, &stay_at(0.0, 0.0, 0.0), &level());
            let command = TrajectoryPoint {
                heading: Angle::new::<angle::degree>(degrees),
                ..stay_at(0.0, 0.0, 0.0)
            };
            let rate = wanted(&mut vehicle, &command, &level()).rate;
            rate.get::<angular_velocity::degree_per_second>().z
        };
        for degrees in [-1.0, 1.0] {
            let rate = turn_rate(degrees);
            assert!((rate / degrees - 50.0).abs() < 0.1, "{degrees} degrees: {rate}");
        }
        for degrees in [-179.0, -31.0, 31.0, 90.0, 180.0] {
            let rate = turn_rate(degrees);
            assert!(rate.abs() < 1e-9, "{degrees} degrees: {rate}");
        }
    }

    /// The tilt that a vehicle at its point wants after it has followed `command` for this many calls of 20 ms, with
    /// `prepare` before each. That tilt comes from what it has learned about the wind.
    fn learned_tilt(calls: usize, command: &TrajectoryPoint, prepare: impl Fn(&mut Multirotor)) -> f64 {
        let mut vehicle = vehicle();
        for _ in 0..calls {
            prepare(&mut vehicle);
            wanted(&mut vehicle, command, &level());
        }
        tilt(&wanted(&mut vehicle, &stay_at(0.0, 0.0, 0.0), &level()))
    }

    /// A point that moves away with 0.5 m/s. Against that, the controller of a vehicle that stays where it is adds
    /// 2 kg / 0.2 s * 0.5 m/s = 5 N, of which the vehicle learns 2.5 N in each second.
    fn moving_away() -> TrajectoryPoint {
        TrajectoryPoint {
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(0.5, 0.0, 0.0),
            ..stay_at(0.0, 0.0, 0.0)
        }
    }

    #[test]
    fn it_learns_the_wind_unless_a_limit_holds_it_back() {
        // 2.5 N to the side of 19.6 N.
        let free = learned_tilt(50, &moving_away(), |_| {});
        assert!((free - 7.3).abs() < 0.2, "{free} degrees");
        // More yaw torque than there is.
        let motors_at_their_limit = learned_tilt(50, &moving_away(), |vehicle| {
            vehicle.allocate(&demand(0.0, 0.0, 1.0, 19.6), &level()).unwrap();
        });
        assert!(motors_at_their_limit < 1e-6, "{motors_at_their_limit} degrees");
        // The motors are asked several times between two commands. One time at their limit is enough.
        let only_for_a_moment = learned_tilt(50, &moving_away(), |vehicle| {
            vehicle.allocate(&demand(0.0, 0.0, 1.0, 19.6), &level()).unwrap();
            vehicle.allocate(&demand(0.0, 0.0, 0.0, 19.6), &level()).unwrap();
        });
        assert!(only_for_a_moment < 1e-6, "{only_for_a_moment} degrees");
        // The 30 N for 3 m/s need more than 45 degrees. Only the first call doesn't know that yet: 3 m/s * 0.02 s.
        let too_far = learned_tilt(50, &stay_at(1000.0, 0.0, 0.0), |_| {});
        assert!((too_far - 0.9).abs() < 0.1, "{too_far} degrees");
    }

    /// The vehicle would learn 25 N in 10 s, and stops at a quarter of its weight: a tilt of atan(0.25) = 14.04
    /// degrees. It learns 0.05 N with each call, and stops at the last one that still fits: 0.14 degrees below that at
    /// most.
    #[test]
    fn it_learns_no_more_than_a_quarter_of_its_weight() {
        let tilt = learned_tilt(500, &moving_away(), |_| {});
        assert!((13.90..14.04).contains(&tilt), "{tilt} degrees");
    }

    /// The little that they leave undone to save effort must be under 0.01 % of the most that they can give. That is
    /// the least for yaw: 0.01 % of 0.274 N m.
    #[test]
    fn the_motors_give_what_is_asked_for() {
        for asked in [
            demand(0.0, 0.0, 0.0, 19.6),
            demand(0.5, 0.0, 0.0, 19.6),
            demand(0.0, 0.5, 0.0, 19.6),
            demand(0.0, 0.0, 0.1, 19.6),
            demand(-0.3, 0.4, -0.05, 27.7),
        ] {
            let allocated = vehicle().allocate(&asked, &level()).unwrap();
            let expected = asked.torque.si().push(asked.thrust.value);
            let found = given(allocated.actuators);
            assert!((found - expected).amax() < 2.7e-5, "{found:?} and not {expected:?}");
            assert_eq!(allocated.missing_torque, Vec3::zeros());
        }
    }

    /// Yaw needs 7.8 N more from two of the motors, and they have 3.6 N to spare.
    #[test]
    fn a_motor_at_its_limit_costs_yaw_and_nothing_else() {
        for direction in [1.0, -1.0] {
            let asked = demand(0.2, -0.3, 0.5 * direction, 19.6);
            let mut vehicle = vehicle();
            let allocated = vehicle.allocate(&asked, &level()).unwrap();
            let fastest = allocated
                .actuators
                .map(|speed| speed.get::<angular_velocity::radian_per_second>());
            assert!(fastest.iter().any(|speed| (speed - 1000.0).abs() < 1e-9), "{fastest:?}");
            assert!(
                fastest.iter().all(|speed| (0.0..=1000.0).contains(speed)),
                "{fastest:?}"
            );

            let left = asked.torque.si().push(19.6) - given(allocated.actuators);
            // Up to 0.1 % of the 2.97 N m and the 34.2 N that the motors can give.
            assert!(left.xy().amax() < 0.001 * 2.97, "{left:?}");
            assert!(left.w.abs() < 0.001 * 34.2, "{left:?}");
            let missing = allocated.missing_torque.si();
            assert_eq!((missing.x, missing.y), (0.0, 0.0));
            assert!((missing.z - left.z).abs() < 1e-9);
            assert!(missing.z * direction > 0.2, "{missing:?}");
        }
    }

    #[test]
    fn an_error_changes_nothing() {
        let mut vehicle = vehicle();
        let command = stay_at(1.0, 2.0, 3.0);
        wanted(&mut vehicle, &command, &level());
        vehicle.allocate(&demand(0.0, 0.0, 1.0, 19.6), &level()).unwrap();
        let before = vehicle;

        let nowhere = Rot::from_raw(strapdown::nalgebra::UnitQuaternion::new_unchecked(
            strapdown::nalgebra::Quaternion::new(f64::NAN, 0.0, 0.0, 0.0),
        ));
        let mut lost = level();
        lost.velocity = Vec3::from_si(Vector3::new(0.0, 0.0, f64::NAN));
        let no_heading = TrajectoryPoint {
            heading: Angle::new::<angle::degree>(f64::NAN),
            ..command
        };
        let not_finite = Err(ControlFault::Control(ControlError::NonFinite));
        let short = seconds(0.02);
        assert_eq!(vehicle.attitude_and_thrust(&command, &lost, short), not_finite);
        assert_eq!(vehicle.attitude_and_thrust(&no_heading, &level(), short), not_finite);
        assert_eq!(
            vehicle.attitude_and_thrust(&command, &at_rest(nowhere), short),
            not_finite
        );
        assert_eq!(
            vehicle.attitude_and_thrust(&command, &level(), seconds(0.0)),
            Err(ControlFault::Control(ControlError::InvalidParameter))
        );
        assert!(vehicle.allocate(&demand(0.0, f64::NAN, 0.0, 19.6), &level()).is_err());
        assert_eq!(vehicle, before);
    }

    #[test]
    fn a_command_that_no_vehicle_can_fly_does_not_spoil_the_next_one() {
        let mut vehicle = vehicle();
        let absurd = TrajectoryPoint {
            acceleration: Vec3::north_east_down::<acceleration::meter_per_second_squared>(1e155, 0.0, 0.0),
            ..stay_at(0.0, 0.0, 0.0)
        };
        assert!(vehicle.attitude_and_thrust(&absurd, &level(), seconds(0.02)).is_ok());
        let next = wanted(&mut vehicle, &stay_at(0.0, 0.0, 0.0), &level());
        assert!(tilt(&next) < 1e-6, "{} degrees", tilt(&next));
    }

    /// What `new` says about the x500 of these tests after `change` has put `number` into it.
    fn refusal(change: Change, number: f64) -> Option<ControlFault> {
        let (mut properties, mut response) = (properties(), response());
        change(&mut properties, &mut response, number);
        Multirotor::new(&properties, &response).err()
    }

    type Change = fn(&mut MultirotorProperties, &mut MultirotorResponse, f64);

    #[test]
    fn numbers_that_are_not_positive_are_refused_by_name() {
        let changes: [(&str, Change); 9] = [
            ("mass", |properties, _, number| properties.mass.value = number),
            ("rotor_offset", |properties, _, number| {
                properties.rotor_offset.value = number;
            }),
            ("max_rotor_speed", |properties, _, number| {
                properties.max_rotor_speed.value = number;
            }),
            ("max_rotor_thrust", |properties, _, number| {
                properties.max_rotor_thrust.value = number;
            }),
            ("torque_per_thrust", |properties, _, number| {
                properties.torque_per_thrust.value = number;
            }),
            ("position_time", |_, response, number| {
                response.position_time.value = number;
            }),
            ("velocity_time", |_, response, number| {
                response.velocity_time.value = number;
            }),
            ("wind_time", |_, response, number| response.wind_time.value = number),
            ("approach_speed", |_, response, number| {
                response.approach_speed.value = number;
            }),
        ];
        for (name, change) in changes {
            for number in [0.0, -1.0, f64::NAN, f64::INFINITY] {
                let refusal = refusal(change, number).unwrap().to_string();
                let expected = format!("setting: {name} isn't a positive number");
                assert_eq!(refusal, expected, "for {number}");
            }
        }
    }

    /// The x500 can hover with 34.2 N * 0.9 / 9.807 m/s^2 = 3.14 kg at most, and 34.2 N * 0.1 / 9.807 m/s^2 = 0.349 kg
    /// at least. With its 2 kg, it has 15.39 - 9.81 = 5.58 m/s^2 to spare, which stops 3.349 m/s in 0.6 s.
    #[test]
    fn settings_that_do_not_fit_together_are_refused_by_name() {
        let hover = "mass is too high or too low to hover with 10 % to 90 % of the thrust";
        let approach = "approach_speed is too high to stop within position_time";
        let position = "position_time is less than 3 times velocity_time";
        let wind = "wind_time is less than 4.5 times velocity_time";
        let with_mass: Change = |properties, response, number| {
            properties.mass.value = number;
            response.approach_speed.value = 1e-3;
        };
        let with_approach: Change = |_, response, number| response.approach_speed.value = number;
        let with_position: Change = |_, response, number| response.position_time.value = number;
        let with_velocity: Change = |_, response, number| response.velocity_time.value = number;
        let with_wind: Change = |_, response, number| response.wind_time.value = number;
        for (change, fits, does_not_fit, reason) in [
            (with_mass, 3.13, 3.15, hover),
            (with_mass, 0.35, 0.34, hover),
            (with_approach, 3.34, 3.36, approach),
            (with_position, 0.60, 0.53, approach),
            (with_velocity, 0.20, 0.21, position),
            (with_wind, 0.90, 0.89, wind),
        ] {
            assert_eq!(refusal(change, fits), None, "{fits}");
            assert_eq!(
                refusal(change, does_not_fit),
                Some(ControlFault::Setting(reason)),
                "{does_not_fit}"
            );
        }
    }

    /// The tightest of the three limits depends on the thrust. Thrust over mass is 25.0 m/s^2 with 1.37 kg, where the
    /// tilt is the limit: 9.81 * sin(45 degrees) = 6.93 m/s^2. It is 39.3 m/s^2 with 0.87 kg, and 10 % of that leaves
    /// 9.81 - 3.93 = 5.88 m/s^2 to stop a climb. The position time is 0.6 s.
    #[test]
    fn a_stronger_vehicle_must_stop_in_every_direction_too() {
        let with_mass_of_1_37_kg: Change = |properties, response, number| {
            properties.mass.value = 1.37;
            response.approach_speed.value = number;
        };
        let with_mass_of_0_87_kg: Change = |properties, response, number| {
            properties.mass.value = 0.87;
            response.approach_speed.value = number;
        };
        for (change, acceleration) in [(with_mass_of_1_37_kg, 6.93), (with_mass_of_0_87_kg, 5.88)] {
            assert_eq!(refusal(change, 0.6 * acceleration - 0.02), None, "{acceleration}");
            assert!(refusal(change, 0.6 * acceleration + 0.02).is_some(), "{acceleration}");
        }
    }
}
