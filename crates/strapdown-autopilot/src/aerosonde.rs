//! The Aerosonde, an aircraft of 11 kg with a wingspan of 2.9 m: the numbers that a [`FixedWing`](crate::FixedWing)
//! flies it with.
//!
//! They fit the simulated `Aerosonde` of `strapdown-physics`. The tests of this crate fly with them, and so does
//! `strapdown fly`. For another aircraft, each function says how its numbers were found.

use orientate::vehicle::path::{IntegralLineOfSight, LineOfSight, PurePursuit, VectorField};
use regulate::geometric::{AttitudeController, AttitudeGains};
use regulate::pid::{Gains, Pid};
use strapdown::nalgebra::Matrix3;
use strapdown::uom::si::f64::{Angle, Force, Length, Mass, Time, Velocity};
use strapdown::uom::si::{angle, force, length, mass, time, torque, velocity};
use strapdown::{Body, TorqueVector, Vec3};

use crate::{
    ControlFault, FixedWingActuators, FixedWingProcedures, FixedWingProperties, FixedWingResponse, LandingProcedure,
    LevelFlight, PathLaws, PidAttitude, torque_limits,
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
        // Without it, a landing in moderate gusts ended up to 270 m from its place.
        climb_gain: 2.0,
    }
}

/// How it takes off, circles and lands. The comments say why each number is what it is.
///
/// All of them were tried on simulated flights in wind of up to a quarter of the airspeed, with moderate gusts.
pub fn procedures() -> FixedWingProcedures {
    FixedWingProcedures {
        airspeed: meters_per_second(25.0),
        launch_speed: meters_per_second(12.0),
        turning_height: meters(20.0),
        circle_radius: meters(200.0),
        room_to_circle: 4.0,
        on_the_circle: meters(2.0),
        along_the_circle: degrees(5.0),
        landing: landing(),
    }
}

fn landing() -> LandingProcedure {
    LandingProcedure {
        least_wind: meters_per_second(3.0),
        circle_height: meters(50.0),
        roll_out: degrees(10.0),
        line_up_error: meters(10.0),
        slope_length: meters(500.0),
        airspeed: meters_per_second(26.0),
        float: meters(30.0),
        touchdown_sink_rate: meters_per_second(0.4),
        flare_time: seconds(1.3),
        latest_flare: meters(2.0),
        settling_time: seconds(0.5),
        standstill_speed: meters_per_second(1.0),
        longest_slide: seconds(20.0),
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

/// The attitude controller of three PIDs. It has the gains of [`geometric`], and an integral for roll and pitch.
///
/// **The yaw axis has no integral, because the fin already turns the nose into the air that comes from the side.** An
/// integral would hold the nose where it is, against the fin. After each gust, the aircraft would then slip sideways
/// for some seconds: with a gain of 45 N m/rad, as strong as the fin, it got twice as far off a line in moderate gusts.
///
/// Leaving it out has a price in still air: the aircraft was 1.36 m off an orbit of 120 m (RMS), instead of 0.77 m. In
/// a steady wind of a quarter of its airspeed, it was 1.4 m off either way.
///
/// # Errors
///
/// None in practice: the numbers pass the checks of [`PidAttitude::new`].
pub fn pid() -> Result<PidAttitude, ControlFault> {
    let [roll, pitch, yaw] = torque_limits(surface_torque())?;
    let with_integral = Gains::parallel(RATE_GAIN, 10.0, 0.0)?;
    let without_integral = Gains::parallel(RATE_GAIN, 0.0, 0.0)?;
    let axes = [
        Pid::new(with_integral, roll),
        Pid::new(with_integral, pitch),
        Pid::new(without_integral, yaw),
    ];
    Ok(PidAttitude::new(seconds(RATE_GAIN / ATTITUDE_GAIN), axes)?)
}

/// The path laws for legs that are flown at `airspeed`.
///
/// They aim as far ahead as the aircraft gets in 3 s, which is 1.5 times the `course_time` of [`response`]. The farther
/// ahead they aim, the less they steer against what pushes the aircraft off its leg: with 4 s, it was a quarter to a
/// half farther off an orbit in moderate gusts. Near the leg, the vector field steers like the line of sight:
/// 2 / pi * 45 degrees * 2 / lookahead = 1 rad / lookahead.
///
/// The gain of the integral line of sight is half the airspeed. With less, it takes longer to get back to the leg after
/// a corner.
///
/// # Errors
///
/// Returns a [`ControlFault::Guidance`] if `airspeed` isn't positive or isn't finite.
pub fn path_laws(airspeed: Velocity) -> Result<PathLaws, ControlFault> {
    let airspeed = airspeed.get::<velocity::meter_per_second>();
    let lookahead = 3.0 * airspeed;
    Ok(PathLaws {
        line_of_sight: LineOfSight::new(lookahead)?,
        // After a corner, the integral is wrong, and the aircraft flies beside the leg until it has gone back. With
        // this gain, that is as quick as it can be without a swing across the leg: the damping ratio is
        // sqrt(airspeed / gain) / 2 = 0.71. From half a minute after a corner on, the aircraft was 1 m off its leg
        // (RMS), but 4 m with a gain of 0.15 times the airspeed.
        integral_line_of_sight: IntegralLineOfSight::new(lookahead, 0.5 * airspeed)?,
        vector_field: VectorField::new(45.0_f64.to_radians(), 2.0 / lookahead)?,
        pure_pursuit: PurePursuit::new(lookahead)?,
    })
}

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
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

#[cfg(test)]
mod tests {
    use super::pid;
    use regulate::Controller;
    use regulate::geometric::{AttitudeReference, AttitudeState};
    use strapdown::nalgebra::{UnitQuaternion, Vector3};

    /// The aircraft is held 0.1 rad off about all axes for half a second. The controller asks for 0.1 rad in 0.1 s, or
    /// 1 rad/s. In that time, an integral with a gain of 10 N m/rad adds 10 * 1 * 0.5 = 5 N m.
    #[test]
    fn its_pid_learns_a_torque_about_the_roll_and_pitch_axes_but_leaves_the_yaw_axis_to_the_fin() {
        let mut law = pid().unwrap();
        let level = AttitudeReference::constant(UnitQuaternion::identity());
        let off = AttitudeState {
            attitude: UnitQuaternion::from_scaled_axis(Vector3::from_element(-0.1)),
            angular_velocity: Vector3::zeros(),
        };
        let first = law.update(&level, &off, 0.01).unwrap();
        let mut last = first;
        for _ in 0..50 {
            last = law.update(&level, &off, 0.01).unwrap();
        }
        let learned = last - first;
        assert!(
            (learned.x - 5.0).abs() < 0.1 && (learned.y - 5.0).abs() < 0.1,
            "{learned}"
        );
        assert!(first.z > 0.5 && learned.z.abs() < 1e-12, "{first} {learned}");
    }
}
