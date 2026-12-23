//! The Aerosonde, an aircraft of 11 kg with a wingspan of 2.9 m: the numbers that a [`FixedWing`](crate::FixedWing)
//! flies it with.
//!
//! They fit the simulated `Aerosonde` of `strapdown-physics`. The tests of this crate fly with them, and so does
//! `strapdown fly`. For another aircraft, each function says how its numbers were found.

use orientate::vehicle::path::{IntegralLineOfSight, LineOfSight, PurePursuit, VectorField};
use regulate::geometric::{AttitudeController, AttitudeGains};
use regulate::pid::{Gains, Pid};
use strapdown::nalgebra::Matrix3;
use strapdown::uom::si::f64::{Angle, Force, Mass, Time, Velocity};
use strapdown::uom::si::{angle, force, mass, time, torque, velocity};
use strapdown::{Body, TorqueVector, Vec3};

use crate::{
    ControlFault, FixedWingActuators, FixedWingProperties, FixedWingResponse, LevelFlight, PathLaws, PidAttitude,
    torque_limits,
};

/// How much torque each radian of an attitude error asks for, in N m/rad, and each rad/s of a wrong rate.
///
/// These gains use the whole elevator for an error of 0.2 rad, or 11 degrees.
const ATTITUDE_GAIN: f64 = 100.0;
const RATE_GAIN: f64 = 10.0;

/// What the control knows about the aircraft, from the trims and the coefficients of its airframe.
///
/// With 0.55 m^2 of wing, 1 rad of a surface with a coefficient of 1 has a force of 382.8 Pa * 0.55 m^2 = 210.5 N at
/// 25 m/s. The surfaces go to 0.5236 rad. The elevator acts on a chord of 0.18994 m, and the others on a span of
/// 2.8956 m:
///
/// ```text
/// elevator   210.5 * 0.5236 * 0.18994 * -0.99                 = -20.7 N m
/// ailerons   210.5 * 0.5236 * 2.8956 * 0.17, and * -0.011     =  54.3 and -3.5 N m
/// rudder     210.5 * 0.5236 * 2.8956 * -0.069, and * 0.0024   = -22.0 and 0.8 N m
/// ```
///
/// The steepest climb at 25 m/s is 13.8 degrees, so the thrust is 107.9 N * sin(13.8 degrees) / (1 - 0.7807^2) = 66 N.
pub fn properties() -> FixedWingProperties {
    FixedWingProperties {
        mass: Mass::new::<mass::kilogram>(11.0),
        stall_speed: meters_per_second(17.5),
        cruise: LevelFlight {
            airspeed: meters_per_second(25.0),
            pitch: degrees(3.09),
            elevator: degrees(-7.76),
            throttle: 0.781,
        },
        fast: LevelFlight {
            airspeed: meters_per_second(30.0),
            pitch: degrees(1.38),
            elevator: degrees(-3.03),
            throttle: 0.928,
        },
        static_thrust: Force::new::<force::newton>(66.0),
        surface_limit: degrees(30.0),
        aileron_torque: newton_meters(54.3, 0.0, -3.5),
        elevator_torque: newton_meters(0.0, -20.7, 0.0),
        rudder_torque: newton_meters(0.8, 0.0, -22.0),
    }
}

/// How quickly the aircraft gets to where it should be.
pub fn response() -> FixedWingResponse {
    FixedWingResponse {
        course_time: seconds(2.0),
        height_time: seconds(4.0),
        airspeed_time: seconds(3.0),
        learning_time: seconds(6.0),
    }
}

/// What the actuators do in the `cruise` of [`properties`]. The ailerons and the rudder hold against the torque of the
/// propeller.
pub fn cruise_actuators() -> FixedWingActuators {
    let cruise = properties().cruise;
    FixedWingActuators {
        elevator: cruise.elevator,
        aileron: degrees(0.36),
        rudder: degrees(-0.06),
        throttle: cruise.throttle,
    }
}

/// About what the surfaces can give at 25 m/s.
pub fn surface_torque() -> Vec3<Body, TorqueVector> {
    newton_meters(54.0, 20.0, 22.0)
}

/// The inertia about the forward, right and down axes, in kg m^2.
pub const fn inertia_kg_m2() -> Matrix3<f64> {
    let forward_down = -0.1204;
    Matrix3::new(0.8244, 0.0, forward_down, 0.0, 1.135, 0.0, forward_down, 0.0, 1.759)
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
    let limits = torque_limits(surface_torque())?;
    Ok(AttitudeController::new(gains, inertia_kg_m2(), limits)?)
}

/// The attitude controller of three PIDs. It has the gains of [`geometric`], and an integral.
///
/// In a turn, the integral of the yaw axis builds up against the fin, which turns the nose into the air that comes from
/// the side. If it is weaker than the fin, it takes long to go back, and the aircraft slips sideways until then. The
/// fin has 0.073 * 210.5 N * 2.8956 m = 45 N m for each rad.
///
/// # Errors
///
/// None in practice: the numbers pass the checks of [`PidAttitude::new`].
pub fn pid() -> Result<PidAttitude, ControlFault> {
    let [roll, pitch, yaw] = torque_limits(surface_torque())?;
    let roll_and_pitch = Gains::parallel(RATE_GAIN, 10.0, 0.0)?;
    let against_the_fin = Gains::parallel(RATE_GAIN, 45.0, 0.0)?;
    let axes = [
        Pid::new(roll_and_pitch, roll),
        Pid::new(roll_and_pitch, pitch),
        Pid::new(against_the_fin, yaw),
    ];
    Ok(PidAttitude::new(seconds(RATE_GAIN / ATTITUDE_GAIN), axes)?)
}

/// The path laws for legs that are flown at `airspeed`.
///
/// They aim as far ahead as the aircraft gets in 4 s, which is twice the `course_time` of [`response`]. Near the leg, the
/// vector field steers like the line of sight: 2 / pi * 45 degrees * 2 / lookahead = 1 rad / lookahead.
///
/// # Errors
///
/// Returns a [`ControlFault::Guidance`] if `airspeed` isn't positive or isn't finite.
pub fn path_laws(airspeed: Velocity) -> Result<PathLaws, ControlFault> {
    let airspeed = airspeed.get::<velocity::meter_per_second>();
    let lookahead = 4.0 * airspeed;
    Ok(PathLaws {
        line_of_sight: LineOfSight::new(lookahead)?,
        integral_line_of_sight: IntegralLineOfSight::new(lookahead, 0.15 * airspeed)?,
        vector_field: VectorField::new(45.0_f64.to_radians(), 2.0 / lookahead)?,
        pure_pursuit: PurePursuit::new(lookahead)?,
    })
}

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn seconds(number: f64) -> Time {
    Time::new::<time::second>(number)
}

fn meters_per_second(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

fn newton_meters(roll: f64, pitch: f64, yaw: f64) -> Vec3<Body, TorqueVector> {
    Vec3::forward_right_down::<torque::newton_meter>(roll, pitch, yaw)
}
