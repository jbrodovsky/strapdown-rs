//! What every class of vehicle does for the autopilot, and what it exchanges with the attitude controller.

use strapdown::uom::si::f64::{AngularVelocity, Force, Time, Velocity};
use strapdown::{AngularRate, Body, Ltp, Rot, TorqueVector, Vec3};

use crate::{ControlFault, FlightState};

/// How much of the course rate that a vehicle can fly a path gets. See [`Vehicle::max_course_rate`].
pub(crate) const PART_OF_COURSE_RATE: f64 = 0.8;

/// The attitude and thrust that a vehicle needs to follow its command.
///
/// Every class of vehicle can fly this, so the same attitude controllers work for all of them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttitudeThrust {
    /// The wanted attitude.
    ///
    /// A vehicle that has no heading of its own to want, such as a fixed-wing, puts in the heading that it has now.
    /// With any other, the controller would steer the heading with the rudder.
    pub attitude: Rot<Body, Ltp>,
    /// How fast the wanted attitude itself turns, along the body axes that the vehicle has when it is in that
    /// attitude.
    pub rate: Vec3<Body, AngularRate>,
    /// The force along the vehicle's own thrust axis, positive in the direction in which the vehicle pushes
    /// itself: up for a multirotor, forward for a fixed-wing.
    pub thrust: Force,
}

/// The torque and thrust that the actuators should give.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TorqueThrust {
    /// The torque about the centre of mass.
    pub torque: Vec3<Body, TorqueVector>,
    /// The force along the vehicle's own thrust axis, with the sign that [`AttitudeThrust::thrust`] has.
    pub thrust: Force,
}

/// Settings of the actuators, and the torque that they leave undone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Allocated<A> {
    /// The settings.
    pub actuators: A,
    /// The torque that was asked for, minus the one that the settings give.
    ///
    /// Each axis is zero unless an actuator at its limit, or the lack of one, keeps a part of the demand that matters
    /// from being met. Report a rest that is too small to matter as zero, on each axis for itself and whether or not
    /// an actuator is at its limit. An allocation that weighs one axis against another, or effort against the demand,
    /// always leaves such rests: when it gives up yaw, a little of roll and pitch is missing too. The attitude
    /// controller stops an integral for as long as anything is missing on its axis, so a rest that stays would stop it
    /// for good.
    ///
    /// Thrust that is missing isn't reported, because only the vehicle's own integrals depend on it.
    pub missing_torque: Vec3<Body, TorqueVector>,
}

/// A class of vehicle: how it follows a command, and which actuators it has.
///
/// The autopilot calls both functions in turn, with the attitude controller between them:
/// [`torque_and_thrust`](crate::torque_and_thrust) turns the result of the first into the argument of the
/// second. The torque that the second reports as missing then goes to
/// [`AttitudeLaw::hold_integrals`](crate::AttitudeLaw::hold_integrals).
///
/// # Examples
///
/// An airship with one propeller on each side, which can only turn to a heading and push. Its propellers are
/// taken to have no limit. An [`Autopilot`](crate::Autopilot) can fly it along legs, because its command can be made
/// [from a path](crate::FromPath):
///
/// ```
/// use strapdown_autopilot::strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Time, Velocity};
/// use strapdown_autopilot::strapdown::uom::si::{angular_velocity, force, length, torque};
/// use strapdown_autopilot::strapdown::{RollPitchHeading, Rot, Vec3};
/// use strapdown_autopilot::{
///     Allocated, AttitudeThrust, ControlFault, FlightState, FromPath, PathSetpoint, TorqueThrust, Vehicle,
/// };
///
/// struct Airship {
///     /// From the middle to each propeller.
///     arm: Length,
///     cruise_thrust: Force,
/// }
///
/// struct Heading(Angle);
///
/// impl FromPath for Heading {
///     fn from_path(setpoint: &PathSetpoint, _now: &FlightState) -> Self {
///         Self(setpoint.course)
///     }
/// }
///
/// #[derive(Clone, Copy)]
/// struct Propellers {
///     left: Force,
///     right: Force,
/// }
///
/// impl Vehicle for Airship {
///     type Command = Heading;
///     type Actuators = Propellers;
///
///     fn attitude_and_thrust(
///         &mut self,
///         command: &Heading,
///         _now: &FlightState,
///         _elapsed: Time,
///     ) -> Result<AttitudeThrust, ControlFault> {
///         let level = RollPitchHeading { heading: command.0, ..RollPitchHeading::default() };
///         Ok(AttitudeThrust {
///             attitude: Rot::from_roll_pitch_heading(level),
///             rate: Vec3::zeros(),
///             thrust: self.cruise_thrust,
///         })
///     }
///
///     fn allocate(
///         &mut self,
///         demand: &TorqueThrust,
///         _now: &FlightState,
///     ) -> Result<Allocated<Propellers>, ControlFault> {
///         let [roll, pitch, yaw] = demand.torque.get::<torque::newton_meter>().into();
///         let difference = Force::new::<force::newton>(yaw / self.arm.get::<length::meter>());
///         Ok(Allocated {
///             // More push on the left turns it to the right.
///             actuators: Propellers {
///                 left: (demand.thrust + difference) / 2.0,
///                 right: (demand.thrust - difference) / 2.0,
///             },
///             // No actuator turns it about the other two axes, so all of that is missing.
///             missing_torque: Vec3::forward_right_down::<torque::newton_meter>(roll, pitch, 0.0),
///         })
///     }
///
///     fn max_course_rate(&self, _speed: Velocity) -> AngularVelocity {
///         AngularVelocity::new::<angular_velocity::degree_per_second>(10.0)
///     }
/// }
/// ```
pub trait Vehicle {
    /// What this class of vehicle can follow.
    type Command;
    /// The settings of its actuators.
    type Actuators: Copy;

    /// The attitude and thrust with which the vehicle follows `command`. `elapsed` is the time since the last
    /// call.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault`] if the command or the state cannot be used. The vehicle is then as it was before
    /// the call.
    fn attitude_and_thrust(
        &mut self,
        command: &Self::Command,
        now: &FlightState,
        elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault>;

    /// The settings of the actuators that come closest to `demand`.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault`] if the demand or the state cannot be used. The vehicle is then as it was before
    /// the call.
    fn allocate(
        &mut self,
        demand: &TorqueThrust,
        now: &FlightState,
    ) -> Result<Allocated<Self::Actuators>, ControlFault>;

    /// How fast a path may turn the vehicle's course while it flies at `speed`, in still air. The speed is the one of
    /// its legs: over the ground for a multirotor, and through the air for a fixed-wing.
    ///
    /// This should be about 20 % less than what the vehicle can do. The rest is what brings it back to its leg, and
    /// [`PathFollower::start`](crate::PathFollower::start) says what happens without it. At a speed of zero or less,
    /// the answer doesn't matter: no leg is flown like that.
    fn max_course_rate(&self, speed: Velocity) -> AngularVelocity;

    /// Says whether the vehicle can use the [`dynamic_pressure`](FlightState::dynamic_pressure) of this state. The
    /// answer goes into [`Status::airspeed`](crate::Status::airspeed) and changes nothing else.
    ///
    /// A vehicle that flies by its airspeed says here when it has to do without. Any other keeps this default, which is
    /// always content.
    ///
    /// # Errors
    ///
    /// - [`ControlFault::AirspeedMissing`] without a reading.
    /// - [`ControlFault::AirspeedNotBelieved`] with one that the vehicle ignores.
    fn check_airspeed(&self, _now: &FlightState) -> Result<(), ControlFault> {
        Ok(())
    }
}
