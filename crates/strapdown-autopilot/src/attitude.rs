//! Attitude control: from a wanted attitude to a torque.
//!
//! These two controllers can be swapped for each other, and for any other [`AttitudeLaw`]:
//!
//! | Controller | Needs | A steady torque, as of a weight that is off centre |
//! |---|---|---|
//! | [`AttitudeController`](regulate::geometric::AttitudeController) | the inertia | leaves it tilted |
//! | [`PidAttitude`] | gains for each axis | is cancelled, over time |
//!
//! Both turn the shortest way to the wanted attitude. From exactly half a turn off, no way is the shortest, and
//! they can hang there.

use regulate::geometric::{AttitudeReference, AttitudeState, attitude_error};
use regulate::pid::{Gains, Pid};
use regulate::{ControlError, Controller, OutputLimits};
use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::time;
use strapdown::{Body, TorqueVector, Vec3};

use crate::{AttitudeThrust, ControlFault, FlightState, TorqueThrust};

/// Any `regulate` controller from an attitude to a torque.
///
/// This is a short name for the bound below. A [`Controller`] with these four types has it already, so there is
/// nothing to implement. The controller works in SI units: [`torque_and_thrust`] calls it with values that have
/// their units in the type.
pub trait AttitudeLaw:
    Controller<Scalar = f64, Setpoint = AttitudeReference<f64>, Measurement = AttitudeState<f64>, Output = Vector3<f64>>
{
}

impl<C> AttitudeLaw for C where
    C: Controller<
            Scalar = f64,
            Setpoint = AttitudeReference<f64>,
            Measurement = AttitudeState<f64>,
            Output = Vector3<f64>,
        >
{
}

/// The torque with which `law` brings the vehicle from where it is `now` to the `wanted` attitude, together
/// with the wanted thrust. `elapsed` is the time since the last call.
///
/// # Errors
///
/// Returns a [`ControlFault::Control`] if `law` refuses its input: a number that is not finite, or a time that
/// is not positive.
pub fn torque_and_thrust(
    law: &mut impl AttitudeLaw,
    wanted: &AttitudeThrust,
    now: &FlightState,
    elapsed: Time,
) -> Result<TorqueThrust, ControlFault> {
    let setpoint = AttitudeReference {
        attitude: *wanted.attitude.raw(),
        angular_velocity: *wanted.rate.si(),
        angular_acceleration: Vector3::zeros(),
    };
    let measurement = AttitudeState {
        attitude: *now.attitude.raw(),
        angular_velocity: *now.rate.si(),
    };
    let torque = law.update(&setpoint, &measurement, elapsed.get::<time::second>())?;
    Ok(TorqueThrust {
        torque: Vec3::from_si(torque),
        thrust: wanted.thrust,
    })
}

/// The limits that the controllers of `regulate` take, for a torque of up to `max_torque` about each body axis,
/// either way.
///
/// # Errors
///
/// Returns [`ControlError::NonFinite`] if a component is a NaN or an infinity, and
/// [`ControlError::InvalidParameter`] if one is not positive.
pub fn torque_limits(max_torque: Vec3<Body, TorqueVector>) -> Result<[OutputLimits<f64>; 3], ControlError> {
    let max = max_torque.si();
    Ok([
        OutputLimits::symmetric(max.x)?,
        OutputLimits::symmetric(max.y)?,
        OutputLimits::symmetric(max.z)?,
    ])
}

/// Attitude control with three of `regulate`'s [`Pid`] controllers, one for the rate about each body axis.
///
/// The attitude error says how fast the vehicle should turn back, and the controllers make the torques that give
/// it that rate. The error is that of [`attitude_error`]: the sine of the angle that is left, so it is largest at
/// 90 degrees and gets smaller again beyond.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PidAttitude {
    time_constant: Time,
    rate: [Pid<f64>; 3],
}

impl PidAttitude {
    /// The controller that asks for a rate of the attitude error divided by `time_constant`, so that a small error
    /// shrinks to about a third in that time.
    ///
    /// `gains` are those from a rate to a torque about the forward, right and down axis: proportional in
    /// N m per rad/s, integral in N m per rad and derivative in N m per rad/s^2. The torque about each axis goes
    /// up to `max_torque`, either way.
    ///
    /// # Errors
    ///
    /// Returns [`ControlError::NonFinite`] if the time constant or a torque is a NaN or an infinity, and
    /// [`ControlError::InvalidParameter`] if one is not positive.
    pub fn new(
        time_constant: Time,
        gains: [Gains<f64>; 3],
        max_torque: Vec3<Body, TorqueVector>,
    ) -> Result<Self, ControlError> {
        let seconds = time_constant.get::<time::second>();
        if !seconds.is_finite() {
            return Err(ControlError::NonFinite);
        }
        if seconds <= 0.0 {
            return Err(ControlError::InvalidParameter);
        }
        let ([roll, pitch, yaw], [max_roll, max_pitch, max_yaw]) = (gains, torque_limits(max_torque)?);
        Ok(Self {
            time_constant,
            rate: [
                Pid::new(roll, max_roll),
                Pid::new(pitch, max_pitch),
                Pid::new(yaw, max_yaw),
            ],
        })
    }
}

impl Controller for PidAttitude {
    type Scalar = f64;
    type Setpoint = AttitudeReference<f64>;
    type Measurement = AttitudeState<f64>;
    type Output = Vector3<f64>;

    /// The angular acceleration of the setpoint is not used.
    fn update(
        &mut self,
        setpoint: &AttitudeReference<f64>,
        measurement: &AttitudeState<f64>,
        time_step: f64,
    ) -> Result<Vector3<f64>, ControlError> {
        let error = attitude_error(&setpoint.attitude, &measurement.attitude);
        // The setpoint's rate is along the setpoint's own axes, and the vehicle turns about others.
        let setpoint_rate = measurement.attitude.inverse() * (setpoint.attitude * setpoint.angular_velocity);
        let wanted = setpoint_rate - error / self.time_constant.get::<time::second>();
        let actual = measurement.angular_velocity;
        // On a copy, because a controller that fails must stay as it was.
        let mut next = *self;
        let [roll, pitch, yaw] = &mut next.rate;
        let torque = Vector3::new(
            roll.update(&wanted.x, &actual.x, time_step)?,
            pitch.update(&wanted.y, &actual.y, time_step)?,
            yaw.update(&wanted.z, &actual.z, time_step)?,
        );
        *self = next;
        Ok(torque)
    }

    fn reset(&mut self) {
        self.rate.iter_mut().for_each(Controller::reset);
    }
}

#[cfg(test)]
mod tests {
    use super::{PidAttitude, torque_and_thrust, torque_limits};
    use crate::{AttitudeThrust, ControlFault, FlightState};
    use regulate::geometric::{AttitudeController, AttitudeGains, AttitudeReference, AttitudeState};
    use regulate::pid::Gains;
    use regulate::{ControlError, Controller};
    use strapdown::nalgebra::{Matrix3, UnitQuaternion, Vector3};
    use strapdown::uom::si::f64::{Force, Length, Time};
    use strapdown::uom::si::{force, length, time, torque};
    use strapdown::{Body, Micros, Rot, TorqueVector, Vec3};

    fn seconds(number: f64) -> Time {
        Time::new::<time::second>(number)
    }

    fn newton_meters(roll: f64, pitch: f64, yaw: f64) -> Vec3<Body, TorqueVector> {
        Vec3::forward_right_down::<torque::newton_meter>(roll, pitch, yaw)
    }

    fn pid(proportional: f64, integral: f64) -> PidAttitude {
        let gains = Gains::parallel(proportional, integral, 0.0).unwrap();
        PidAttitude::new(seconds(0.5), [gains; 3], newton_meters(100.0, 100.0, 100.0)).unwrap()
    }

    fn level() -> AttitudeReference<f64> {
        AttitudeReference::constant(UnitQuaternion::identity())
    }

    /// At rest in an attitude that is off level about all three axes.
    fn tilted() -> AttitudeState<f64> {
        AttitudeState {
            attitude: UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3),
            angular_velocity: Vector3::zeros(),
        }
    }

    /// The two laws differ by the integral and by terms that are zero at rest.
    #[test]
    fn at_rest_and_without_an_integral_it_is_the_geometric_law() {
        let gains = AttitudeGains {
            // The proportional gain of 0.7, over the time constant of 0.5 s.
            attitude: 1.4,
            rate: 0.7,
        };
        let limits = torque_limits(newton_meters(100.0, 100.0, 100.0)).unwrap();
        let mut geometric = AttitudeController::new(gains, Matrix3::identity(), limits).unwrap();
        for (roll, pitch, heading) in [(0.0, 0.0, 1.6), (0.5, -0.4, 2.5), (-1.0, 0.8, -2.0)] {
            let state = AttitudeState {
                attitude: UnitQuaternion::from_euler_angles(roll, pitch, heading),
                angular_velocity: Vector3::zeros(),
            };
            let setpoint = AttitudeReference {
                angular_velocity: Vector3::new(0.2, -0.3, 0.4),
                ..level()
            };
            let expected = geometric.update(&setpoint, &state, 0.01).unwrap();
            let torque = pid(0.7, 0.0).update(&setpoint, &state, 0.01).unwrap();
            assert!((torque - expected).amax() < 1e-14, "{torque:?} and not {expected:?}");
        }
    }

    #[test]
    fn each_axis_has_its_own_gains_and_limit() {
        let gains = [1.0, 2.0, 3.0].map(|gain| Gains::parallel(gain, 0.0, 0.0).unwrap());
        let mut law = PidAttitude::new(seconds(1.0), gains, newton_meters(10.0, 10.0, 0.5)).unwrap();
        let turning = AttitudeState {
            attitude: UnitQuaternion::identity(),
            angular_velocity: Vector3::new(1.0, 1.0, 1.0),
        };
        let torque = law.update(&level(), &turning, 0.01).unwrap();
        assert_eq!(torque, Vector3::new(-1.0, -2.0, -0.5));
    }

    #[test]
    fn an_error_changes_nothing() {
        let mut law = pid(1.0, 1.0);
        law.update(&level(), &tilted(), 0.01).unwrap();
        let before = law;
        // Roll and pitch can be used. The yaw rate cannot, and it comes last.
        let mut bad = tilted();
        bad.angular_velocity.z = f64::NAN;
        assert_eq!(law.update(&level(), &bad, 0.01), Err(ControlError::NonFinite));
        assert_eq!(
            law.update(&level(), &tilted(), 0.0),
            Err(ControlError::InvalidParameter)
        );
        assert_eq!(law, before);
    }

    #[test]
    fn a_reset_forgets_the_integral() {
        let mut law = pid(1.0, 1.0);
        law.update(&level(), &tilted(), 0.01).unwrap();
        assert_ne!(law, pid(1.0, 1.0));
        law.reset();
        assert_eq!(law, pid(1.0, 1.0));
    }

    #[test]
    fn times_and_torques_that_are_not_positive_are_refused() {
        let gains = [Gains::parallel(1.0, 0.0, 0.0).unwrap(); 3];
        let new = |time, max_yaw| PidAttitude::new(seconds(time), gains, newton_meters(1.0, 1.0, max_yaw)).err();
        assert_eq!(new(0.5, 1.0), None);
        for bad in [f64::NAN, f64::INFINITY] {
            assert_eq!(new(bad, 1.0), Some(ControlError::NonFinite));
            assert_eq!(new(0.5, bad), Some(ControlError::NonFinite));
        }
        for bad in [0.0, -1.0] {
            assert_eq!(new(bad, 1.0), Some(ControlError::InvalidParameter));
            assert_eq!(new(0.5, bad), Some(ControlError::InvalidParameter));
        }
    }

    #[test]
    fn a_law_that_fails_is_a_control_fault() {
        let wanted = AttitudeThrust {
            attitude: Rot::identity(),
            rate: Vec3::zeros(),
            thrust: Force::new::<force::newton>(20.0),
        };
        let now = FlightState {
            time: Micros(0),
            position: Vec3::zeros(),
            velocity: Vec3::zeros(),
            attitude: Rot::identity(),
            rate: Vec3::from_si(Vector3::new(f64::NAN, 0.0, 0.0)),
            height: Length::new::<length::meter>(0.0),
            dynamic_pressure: None,
        };
        let failed = torque_and_thrust(&mut pid(1.0, 0.0), &wanted, &now, seconds(0.01));
        assert_eq!(failed, Err(ControlFault::Control(ControlError::NonFinite)));
    }
}
