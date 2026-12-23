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
//! use strapdown_autopilot::strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Mass, Time, Velocity};
//! use strapdown_autopilot::strapdown::uom::si::{
//!     angle, angular_velocity, force, length, mass, time, torque, velocity,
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
//!     attitude: Rot::identity(),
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
use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Mass, Time, Velocity};
use strapdown::uom::si::{force, time};
use strapdown::{LinearAcceleration, LinearVelocity, Ltp, Position, Rot, Vec3};

use crate::{Allocated, AttitudeThrust, ControlFault, FlightState, TorqueThrust, Vehicle};

/// The acceleration of a falling body, in m/s^2. The real one differs by up to 0.3 % from place to place, and the
/// vehicle learns the difference together with the wind.
const GRAVITY: f64 = 9.806_65;

/// The least and the most thrust that the vehicle asks for, as parts of what all motors give together. What is left
/// on either side is for turning.
const LEAST_THRUST: f64 = 0.1;
const MOST_THRUST: f64 = 0.9;

/// The largest tilt that the vehicle asks for, in degrees.
const MOST_TILT: f64 = 45.0;

/// How far the wanted heading may be from the present one, in degrees. One that is farther counts as one this far.
///
/// `regulate`'s attitude error, which both attitude controllers use, is that of the whole attitude at once. The
/// farther the heading is off, the less it pulls the vehicle level: 93 % at 30 degrees, half at 90, and nothing at
/// 180. So a vehicle that has to turn round, or that can't hold its heading, would fall over.
const MOST_TURN: f64 = 30.0;

/// The largest force against the wind that the vehicle learns, along each axis, as a part of its weight. For PX4's
/// x500, it is the drag in a wind of 20 m/s.
const MOST_WIND_FORCE: f64 = 0.25;

/// How much it counts that the motors give the roll and pitch, the thrust, and the yaw that are asked for. Each is
/// in newtons of a motor's thrust, and the allocation squares them, so roll and pitch come about 1000 times before
/// the thrust, and that 1000 times before the yaw.
const TILT_PRIORITY: f64 = 1000.0;
const THRUST_PRIORITY: f64 = 30.0;
const YAW_PRIORITY: f64 = 1.0;

/// How much more it counts to give what is asked for than to do it with little thrust.
const DEMAND_OVER_EFFORT: f64 = 1e4;

/// A missing torque or thrust below this part of the most that the motors can give is too small to matter, and
/// counts as none. The priorities above are weights, so when the motors can't give all of the yaw, a little of
/// everything else is missing too: up to 0.1 % of the most when the demand is twice the yaw torque that they have.
const TOO_SMALL: f64 = 0.01;

/// A point of a trajectory: where to be at this moment, and how to move there.
///
/// A vehicle that should stay in one place gets zeros for the velocity and the acceleration.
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
}

/// How quickly a [`Multirotor`] gets to where it should be.
///
/// The attitude controller has to be at least twice as fast as `velocity_time`, since the vehicle must tilt before it
/// can move. With one that is barely faster, the vehicle swings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultirotorResponse {
    /// An error of the position shrinks to about a third in this time. If it isn't at least three times
    /// `velocity_time`, the vehicle swings past the point.
    pub position_time: Time,
    /// An error of the velocity shrinks to about a third in this time.
    pub velocity_time: Time,
    /// The time over which the vehicle learns the force of a steady wind. Longer than `position_time`.
    pub wind_time: Time,
    /// How fast the vehicle closes in on a point that is far away. The velocity of the point itself comes on top.
    ///
    /// Without this limit, it would fall towards a point far below it for so long that it couldn't stop there.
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
    /// In s.
    position_time: f64,
    /// In m/s.
    approach_speed: f64,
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
    /// Whether the motors gave less than was last asked of them.
    motors_are_limited: bool,
}

/// `number`, if it is finite and more than zero.
fn positive(number: f64) -> Result<f64, ControlError> {
    if !number.is_finite() {
        Err(ControlError::NonFinite)
    } else if number > 0.0 {
        Ok(number)
    } else {
        Err(ControlError::InvalidParameter)
    }
}

impl Multirotor {
    /// The control of a vehicle with these `properties`, which gets to where it should be as `response` says.
    ///
    /// # Errors
    ///
    /// Returns [`ControlError::NonFinite`] if a number is a NaN or an infinity, and
    /// [`ControlError::InvalidParameter`] if one is not positive.
    pub fn new(properties: &MultirotorProperties, response: &MultirotorResponse) -> Result<Self, ControlError> {
        let mass = positive(properties.mass.value)?;
        let offset = positive(properties.rotor_offset.value)?;
        let torque_per_thrust = positive(properties.torque_per_thrust.value)?;
        let max_rotor_thrust = positive(properties.max_rotor_thrust.value)?;
        positive(properties.max_rotor_speed.value)?;
        let position_time = positive(response.position_time.value)?;
        let velocity_time = positive(response.velocity_time.value)?;
        let wind_time = positive(response.wind_time.value)?;
        let approach_speed = positive(response.approach_speed.value)?;

        let velocity_gain = mass / velocity_time;
        let gains = PositionGains {
            position: velocity_gain / position_time,
            velocity: velocity_gain,
        };
        // The controller can limit each axis for itself only. Step 2 limits the whole force instead.
        let unlimited = [OutputLimits::symmetric(f64::MAX)?; 3];
        let against_wind = Pid::new(
            Gains::parallel(0.0, velocity_gain / wind_time, 0.0)?,
            OutputLimits::symmetric(MOST_WIND_FORCE * mass * GRAVITY)?,
        );
        Ok(Self {
            mass,
            max_thrust: 4.0 * max_rotor_thrust,
            max_rotor_speed: properties.max_rotor_speed,
            position_time,
            approach_speed,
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
        self.motors_are_limited = missing != Vector4::zeros();
        Ok(Allocated {
            actuators: thrusts.map(|thrust| self.speed_for(thrust)).into(),
            missing: TorqueThrust {
                torque: Vec3::from_si(missing.xyz()),
                thrust: Force::new::<force::newton>(missing.w),
            },
        })
    }
}

/// The steps between the command and the motors, in their order. Forces are in N along the axes of the plane, whose
/// third one points down.
impl Multirotor {
    /// Step 1: the force that takes the vehicle to its point and carries its weight against the wind.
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
        // A point that is far away counts as one that is only so far as the approach speed takes it.
        let way = command.position.si() - state.position;
        let way = way.cap_magnitude(self.approach_speed * self.position_time);
        let reference = TranslationReference {
            position: state.position + way,
            velocity: *command.velocity.si(),
            acceleration: *command.acceleration.si(),
        };
        let force = self.translation.update(&reference, &state, elapsed)?;
        // The velocity with which it also makes up its way. The error against this one is zero only at the point: that
        // against the command's velocity is also zero for a vehicle that the wind holds still beside it.
        let wanted_velocity = reference.velocity + way / self.position_time;
        Ok(force + self.force_against_wind(&wanted_velocity, &state.velocity, elapsed)?)
    }

    /// The force that the vehicle has learned to need beyond that of the controller: an integral of the error of the
    /// velocity. It learns nothing while a limit is what keeps the vehicle from its velocity.
    fn force_against_wind(
        &mut self,
        wanted_velocity: &Vector3<f64>,
        velocity: &Vector3<f64>,
        elapsed: f64,
    ) -> Result<Vector3<f64>, ControlError> {
        let hold = self.force_is_limited || self.motors_are_limited;
        let mut force = Vector3::zeros();
        let axes = force.iter_mut().zip(&mut self.against_wind);
        for ((force, pid), (wanted, actual)) in axes.zip(wanted_velocity.iter().zip(velocity)) {
            if hold {
                // A `Pid` can be held in one direction only, so hold it in the one in which it would go.
                pid.inhibit(Saturation::from_commands(*wanted, *actual));
            }
            *force = pid.update(wanted, actual, elapsed)?;
        }
        Ok(force)
    }

    /// Step 2: the closest force that the vehicle can give, with the upward part first.
    fn within_limits(&self, wanted: &Vector3<f64>) -> Vector3<f64> {
        let [least, most] = [LEAST_THRUST, MOST_THRUST].map(|part| part * self.max_thrust);
        let up = (-wanted.z).clamp(least, most);
        let most_by_tilt = up * libm::tan(MOST_TILT.to_radians());
        let most_by_thrust = libm::sqrt(most * most - up * up);
        let sideways = wanted.xy().cap_magnitude(most_by_tilt.min(most_by_thrust));
        sideways.push(-up)
    }

    /// Step 3: the attitude with the up axis along `force` and the nose along the heading, and how fast it turns.
    ///
    /// How fast it turns comes from the change of the command since the last call. The change of `force` itself would
    /// be a little closer, but it has the noise of the velocity in it, divided by the short time between two calls:
    /// with 5 cm/s of noise at 50 Hz, the attitude controller would ask for ten times the torque.
    fn attitude_along(
        &self,
        force: &Vector3<f64>,
        command: &TrajectoryPoint,
        now: &FlightState,
        elapsed: f64,
    ) -> Result<AttitudeReference<f64>, ControlError> {
        let last = self.last_command.unwrap_or(*command);
        self.pointing.reference(
            &VectorDerivatives {
                rate: (command.acceleration - last.acceleration).si() * (self.mass / elapsed),
                ..VectorDerivatives::constant(*force)
            },
            &VectorDerivatives {
                rate: (direction(command.heading.value) - direction(last.heading.value)) / elapsed,
                ..VectorDerivatives::constant(direction(heading_within_reach(command.heading, now)))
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

/// The heading to turn to now on the way to the `wanted` one, in rad.
fn heading_within_reach(wanted: Angle, now: &FlightState) -> f64 {
    // Level, and at a right angle to the vehicle's right side. That is the heading as `PointingFrame` takes it, and
    // in a tilt it isn't quite where the nose points.
    let right = now.attitude.raw() * Vector3::y();
    let present = libm::atan2(-right.x, right.y);
    let most = MOST_TURN.to_radians();
    present + wrap_angle(wanted.value - present).clamp(-most, most)
}

/// The level unit vector towards `heading`, in rad.
fn direction(heading: f64) -> Vector3<f64> {
    let (east, north) = libm::sincos(heading);
    Vector3::new(north, east, 0.0)
}

#[cfg(test)]
mod tests {
    use super::{Multirotor, MultirotorProperties, MultirotorResponse, TrajectoryPoint};
    use crate::{AttitudeThrust, ControlFault, FlightState, TorqueThrust, Vehicle};
    use regulate::ControlError;
    use strapdown::nalgebra::{Vector3, Vector4};
    use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Mass, Time, Velocity};
    use strapdown::uom::si::{acceleration, angle, angular_velocity, force, length, mass, time, torque, velocity};
    use strapdown::{Body, Ltp, Micros, RollPitchHeading, Rot, Vec3};

    /// The least and the most thrust of an x500, in N: 10 % and 90 % of four times 8.549 N.
    const LEAST: f64 = 3.4196;
    const MOST: f64 = 30.7764;

    /// PX4's x500.
    fn properties() -> MultirotorProperties {
        MultirotorProperties {
            mass: Mass::new::<mass::kilogram>(2.0),
            rotor_offset: Length::new::<length::meter>(0.174),
            max_rotor_speed: AngularVelocity::new::<angular_velocity::radian_per_second>(1000.0),
            max_rotor_thrust: Force::new::<force::newton>(8.549),
            torque_per_thrust: Length::new::<length::meter>(0.016),
        }
    }

    fn response() -> MultirotorResponse {
        MultirotorResponse {
            position_time: seconds(0.6),
            velocity_time: seconds(0.2),
            wind_time: seconds(2.0),
            approach_speed: Velocity::new::<velocity::meter_per_second>(3.0),
        }
    }

    fn vehicle() -> Multirotor {
        Multirotor::new(&properties(), &response()).unwrap()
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
        at_rest(Rot::identity())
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
            ("too much upwards alone", [20.0, 0.0, -100.0], [0.0, 0.0, -MOST]),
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

    /// The tilt that the vehicle still wants when the point has come to it, after a second in which it was 1000 m
    /// away and `prepare` ran before every call. That tilt comes from what it has learned about the wind.
    fn learned_tilt(command: &TrajectoryPoint, prepare: impl Fn(&mut Multirotor)) -> f64 {
        let mut vehicle = vehicle();
        for _ in 0..50 {
            prepare(&mut vehicle);
            wanted(&mut vehicle, command, &level());
        }
        tilt(&wanted(&mut vehicle, &stay_at(0.0, 0.0, 0.0), &level()))
    }

    /// The integral has 2 kg / 0.2 s / 2 s = 5 N per metre. With 0.5 m/s missing for a second, it learns 2.5 N,
    /// which is a tilt of 7.3 degrees.
    #[test]
    fn it_learns_the_wind_unless_a_limit_holds_it_back() {
        let drift = TrajectoryPoint {
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(0.5, 0.0, 0.0),
            ..stay_at(0.0, 0.0, 0.0)
        };
        let free = learned_tilt(&drift, |_| {});
        assert!((free - 7.3).abs() < 0.2, "{free} degrees");
        // More yaw torque than there is.
        let motors_at_their_limit = learned_tilt(&drift, |vehicle| {
            vehicle.allocate(&demand(0.0, 0.0, 1.0, 19.6), &level()).unwrap();
        });
        assert!(motors_at_their_limit < 1e-6, "{motors_at_their_limit} degrees");
        // The 30 N for 3 m/s need more than 45 degrees. Only the first call doesn't know that yet: 3 m/s * 0.02 s.
        let too_far = learned_tilt(&stay_at(1000.0, 0.0, 0.0), |_| {});
        assert!((too_far - 0.9).abs() < 0.1, "{too_far} degrees");
    }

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
            assert!((found - expected).amax() < 1e-3, "{found:?} and not {expected:?}");
            assert_eq!(allocated.missing, demand(0.0, 0.0, 0.0, 0.0));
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
            let missing = allocated.missing;
            assert_eq!((missing.torque.si().x, missing.torque.si().y), (0.0, 0.0));
            assert_eq!(missing.thrust.value, 0.0);
            assert!((missing.torque.si().z - left.z).abs() < 1e-9);
            assert!(missing.torque.si().z * direction > 0.2, "{missing:?}");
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
    fn numbers_that_are_not_positive_are_refused() {
        let with = |change: fn(&mut MultirotorProperties, &mut MultirotorResponse, f64), number| {
            let (mut properties, mut response) = (properties(), response());
            change(&mut properties, &mut response, number);
            Multirotor::new(&properties, &response).err()
        };
        let changes: [fn(&mut MultirotorProperties, &mut MultirotorResponse, f64); 9] = [
            |properties, _, number| properties.mass.value = number,
            |properties, _, number| properties.rotor_offset.value = number,
            |properties, _, number| properties.max_rotor_speed.value = number,
            |properties, _, number| properties.max_rotor_thrust.value = number,
            |properties, _, number| properties.torque_per_thrust.value = number,
            |_, response, number| response.position_time.value = number,
            |_, response, number| response.velocity_time.value = number,
            |_, response, number| response.wind_time.value = number,
            |_, response, number| response.approach_speed.value = number,
        ];
        for change in changes {
            assert_eq!(with(change, 1.0), None);
            assert_eq!(with(change, 0.0), Some(ControlError::InvalidParameter));
            assert_eq!(with(change, -1.0), Some(ControlError::InvalidParameter));
            assert_eq!(with(change, f64::NAN), Some(ControlError::NonFinite));
            assert_eq!(with(change, f64::INFINITY), Some(ControlError::NonFinite));
        }
    }
}
