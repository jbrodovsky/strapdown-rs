//! PX4's x500, a quadrotor of 2 kg: the numbers that a [`Multirotor`](crate::Multirotor) flies it with.
//!
//! They fit the simulated x500 of `strapdown-physics`, `Multirotor::x500`. The tests of this crate fly with them, and
//! so does `strapdown fly`. For another vehicle, each function says how its numbers were found.

use core::f64::consts::FRAC_PI_3;

use orientate::vehicle::path::{IntegralLineOfSight, LineOfSight, PurePursuit, VectorField};
use regulate::geometric::{AttitudeController, AttitudeGains};
use regulate::pid::{Gains, Pid};
use strapdown::nalgebra::{Matrix3, Vector3};
use strapdown::uom::si::f64::{AngularVelocity, Force, Length, Mass, MassRate, Time, Velocity};
use strapdown::uom::si::{angular_velocity, force, length, mass, mass_rate, time, torque, velocity};
use strapdown::{Body, TorqueVector, Vec3};

use crate::{
    ControlFault, MultirotorManoeuvres, MultirotorProperties, MultirotorResponse, PathLaws, PidAttitude, torque_limits,
};

/// How much torque each radian of an attitude error asks for, in N m/rad, and each rad/s of a wrong rate.
///
/// With the inertia of 0.0217 kg m^2, these gains turn the vehicle at `sqrt(3 / 0.0217)` = 11.8 rad/s, well damped. That
/// is more than twice the 5 rad/s of the `velocity_time` in [`response`].
const ATTITUDE_GAIN: f64 = 3.0;
const RATE_GAIN: f64 = 0.5;

/// What the control knows about the vehicle.
pub fn properties() -> MultirotorProperties {
    MultirotorProperties {
        mass: Mass::new::<mass::kilogram>(2.0),
        rotor_offset: Length::new::<length::meter>(0.174),
        max_rotor_speed: AngularVelocity::new::<angular_velocity::radian_per_second>(1000.0),
        max_rotor_thrust: Force::new::<force::newton>(8.549),
        torque_per_thrust: Length::new::<length::meter>(0.016),
        max_drag_per_airspeed: MassRate::new::<mass_rate::kilogram_per_second>(0.080_642_8),
    }
}

/// How quickly the vehicle gets to where it should be.
pub fn response() -> MultirotorResponse {
    let seconds = Time::new::<time::second>;
    MultirotorResponse {
        position_time: seconds(0.6),
        velocity_time: seconds(0.2),
        wind_time: seconds(2.0),
        approach_speed: Velocity::new::<velocity::meter_per_second>(3.0),
    }
}

/// How the vehicle takes off, flies along lines and lands.
///
/// PX4's numbers are the defaults of its release 1.15, or those of its simulated x500. The [`response`] sets how fast
/// the vehicle can stop, and the default [`HealthLimits`](strapdown::HealthLimits) how well it knows where it is.
pub fn manoeuvres() -> MultirotorManoeuvres {
    let meters = Length::new::<length::meter>;
    let seconds = Time::new::<time::second>;
    let meters_per_second = Velocity::new::<velocity::meter_per_second>;
    MultirotorManoeuvres {
        // The slowest speed that PX4 gives a motor that is armed. All four together lift 4 % of the weight.
        idle_speed: AngularVelocity::new::<angular_velocity::radian_per_second>(150.0),
        // In this time it is some 20 cm up, and its feet are clear of the ground.
        lift_off_time: seconds(0.25),
        // PX4's speed for a take-off, and half of the approach speed.
        climb_speed: meters_per_second(1.5),
        // PX4's speed for missions.
        line_speed: meters_per_second(5.0),
        // It slows down to the approach speed of 3 m/s in the first two metres, and stops in the others.
        braking_distance: meters(4.0),
        // A fix can move the known position by a metre, so a closer limit would take long to meet.
        arrival_distance: meters(1.0),
        // The velocity is trusted up to a deviation of 0.5 m/s.
        arrival_speed: meters_per_second(0.5),
        // PX4's speed down in a mission.
        descent_speed: meters_per_second(1.5),
        // One metre to slow down, and two for the height of the start, which is known no better than that.
        landing_height: meters(3.0),
        // Half of what the design allows at the first contact. The rest is for gusts.
        landing_speed: meters_per_second(0.5),
        // A tenth of the approach speed. When the known position jumps, this asks for no more than 9 degrees of tilt.
        landing_side_speed: meters_per_second(0.3),
        // Half of the landing speed, and what PX4 calls no motion up or down.
        least_sink_rate: meters_per_second(0.25),
        // Just above the least thrust that keeps it level, which is 17 % of the weight. It falls with 0.8 g.
        let_go_thrust: 0.2,
        // In the air it falls 1 m in this time. PX4 takes a second in all, and the design wants less.
        touchdown_time: seconds(0.5),
    }
}

/// The speed of each rotor in a hover: `1000 rad/s * sqrt(2 kg * 9.80665 m/s^2 / (4 * 8.549 N))`.
pub fn hover_speed() -> AngularVelocity {
    AngularVelocity::new::<angular_velocity::radian_per_second>(757.0)
}

/// The torque that the motors have to spare in a hover.
///
/// Each of the four gives 4.90 N of its 8.55 N then, so all can change by 3.65 N either way. That acts on an arm of
/// 0.174 m for roll and pitch, and through a drag of 0.016 N m per newton for yaw.
pub fn spare_torque() -> Vec3<Body, TorqueVector> {
    Vec3::forward_right_down::<torque::newton_meter>(2.5, 2.5, 0.23)
}

/// The inertia about the forward, right and down axes, in kg m^2.
pub fn inertia_kg_m2() -> Matrix3<f64> {
    Matrix3::from_diagonal(&Vector3::new(0.0217, 0.0217, 0.0400))
}

/// The geometric attitude controller.
///
/// # Errors
///
/// None in practice: the numbers pass the checks of [`AttitudeController::new`].
pub fn geometric() -> Result<AttitudeController<f64>, ControlFault> {
    let gains = AttitudeGains {
        attitude: ATTITUDE_GAIN,
        rate: RATE_GAIN,
    };
    let limits = torque_limits(spare_torque())?;
    Ok(AttitudeController::new(gains, inertia_kg_m2(), limits)?)
}

/// The attitude controller of three PIDs. It has the gains of [`geometric`], and an integral.
///
/// # Errors
///
/// None in practice: the numbers pass the checks of [`PidAttitude::new`].
pub fn pid() -> Result<PidAttitude, ControlFault> {
    let gains = Gains::parallel(RATE_GAIN, 0.5, 0.0)?;
    let axes = torque_limits(spare_torque())?.map(|limit| Pid::new(gains, limit));
    let time_constant = Time::new::<time::second>(RATE_GAIN / ATTITUDE_GAIN);
    Ok(PidAttitude::new(time_constant, axes)?)
}

/// The path laws for legs that are flown at `speed` over the ground.
///
/// They aim as far ahead as the vehicle gets in 1.25 s, and pure pursuit in 3 s: its aim must be farther than the vehicle
/// is ever off its leg.
///
/// # Errors
///
/// Returns a [`ControlFault::Guidance`] if `speed` isn't positive or isn't finite.
pub fn path_laws(speed: Velocity) -> Result<PathLaws, ControlFault> {
    let speed = speed.get::<velocity::meter_per_second>();
    let lookahead = 1.25 * speed;
    Ok(PathLaws {
        line_of_sight: LineOfSight::new(lookahead)?,
        integral_line_of_sight: IntegralLineOfSight::new(lookahead, 0.15 * speed)?,
        vector_field: VectorField::new(FRAC_PI_3, 1.0 / lookahead)?,
        pure_pursuit: PurePursuit::new(3.0 * speed)?,
    })
}
