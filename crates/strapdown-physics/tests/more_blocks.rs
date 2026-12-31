//! Blocks of a state that a filter has beside the usual ones, each checked against a simulated flight.
//!
//! In each flight the sensors are wrong by one thing and nothing else: no noise, no bias. The filter has states for that
//! one thing, and has to find what was put in.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{Matrix3, Vector3};
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Ratio, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, ratio, velocity};
use strapdown::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, BlockSigmas, Body, CalibrationSigmas, Covariance, Ecef, Estimator,
    FixVelocity, Geodetic, GnssFix, GyroBiasWalk, GyroNoise, Ins, InsConfig, InsNoise, LastingGnssError,
    LatitudeLongitude, MagBiasWalk, Micros, NavState, OdometrySample, Position, Reading, RollPitchHeading, SensorEvent,
    SensorSample, SourceId, StartBiases, StartSigmas, StartState, Vec3, WindWalk, blocks,
};
use strapdown_physics::{LocalMotion, PrescribedMotion, RollPitchHeadingRate, Trajectory, Weave};

/// Both biases of the IMU, and of its calibration the scale errors of the gyroscope alone.
const WITH_GYRO_SCALE: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::GYRO_SCALE;
type State = NavState<f64, 3, 18, WITH_GYRO_SCALE>;

const IMU_INTERVAL: Micros = Micros(10_000);
const FIX_INTERVAL: u64 = 200_000;
const TWO_MINUTES: u64 = 120_000_000;

/// The scale errors that the gyroscope of the flight has, along forward, right and down.
fn put_in() -> Vector3<f64> {
    Vector3::new(0.010, -0.008, 0.012)
}

/// A vehicle that flies a level circle to the right and rolls over and over, like a rolling missile in a turn.
///
/// It turns about all three of its axes for the whole flight, which a filter needs to tell the scale errors of a gyroscope
/// from each other: the roll is about forward, and the turn of the heading is about right and down in turns as the vehicle
/// rolls. The turn of the velocity shows the filter its heading.
#[derive(Clone, Copy, Debug)]
struct RollingCircle;

impl RollingCircle {
    /// In m/s.
    const SPEED: f64 = 10.0;
    /// In rad/s.
    const HEADING_RATE: f64 = 0.2;
    /// In rad/s.
    const ROLL_RATE: f64 = 0.3;
    /// How fast the nose of a [`SwingingCircle`] swings, in rad/s.
    const SWING_RATE: f64 = 0.37;
}

impl RollingCircle {
    /// The motion at `time`, with a nose that swings by `swing` radians to both sides of the direction of travel.
    fn swinging(time: Time, swing: f64) -> LocalMotion {
        let along = Self::HEADING_RATE * time.value;
        let radius = Self::SPEED / Self::HEADING_RATE;
        let (sin, cos) = along.sin_cos();
        let (sin_swing, cos_swing) = (Self::SWING_RATE * time.value).sin_cos();
        LocalMotion {
            position: Vec3::north_east_down::<length::meter>(radius * sin, radius * (1.0 - cos), 0.0),
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(Self::SPEED * cos, Self::SPEED * sin, 0.0),
            acceleration: Vec3::north_east_down::<acceleration::meter_per_second_squared>(
                -Self::SPEED * Self::HEADING_RATE * sin,
                Self::SPEED * Self::HEADING_RATE * cos,
                0.0,
            ),
            attitude: RollPitchHeading {
                roll: Angle::new::<angle::radian>(Self::ROLL_RATE * time.value),
                heading: Angle::new::<angle::radian>(along + swing * sin_swing),
                ..RollPitchHeading::default()
            },
            attitude_rate: RollPitchHeadingRate {
                roll: AngularVelocity::new::<angular_velocity::radian_per_second>(Self::ROLL_RATE),
                heading: AngularVelocity::new::<angular_velocity::radian_per_second>(
                    Self::HEADING_RATE + swing * Self::SWING_RATE * cos_swing,
                ),
                ..RollPitchHeadingRate::default()
            },
        }
    }
}

impl Trajectory for RollingCircle {
    fn at(&self, time: Time) -> LocalMotion {
        Self::swinging(time, 0.0)
    }
}

/// The [`RollingCircle`] with a nose that swings half a radian to both sides of the direction of travel.
///
/// On the plain circle, an antenna that is farther ahead than the filter thinks looks like a vehicle that is a little
/// farther along the circle with a slightly different heading, and nothing tells the two apart. The swing does.
#[derive(Clone, Copy, Debug)]
struct SwingingCircle;

impl Trajectory for SwingingCircle {
    fn at(&self, time: Time) -> LocalMotion {
        RollingCircle::swinging(time, 0.5)
    }
}

fn origin() -> Geodetic {
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    Geodetic::new(below, Length::new::<length::meter>(100.0)).unwrap()
}

/// A filter that is told of an IMU with little noise, and of an antenna at the IMU.
fn config() -> InsConfig {
    InsConfig {
        lasting_gnss_error: LastingGnssError::NONE,
        ..InsConfig::new(InsNoise {
            accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(1e-3),
            gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-4),
            accel_bias: AccelBiasWalk::from_si(0.0),
            gyro_bias: GyroBiasWalk::from_si(0.0),
            baro_bias: BaroBiasWalk::from_si(0.0),
            mag_bias: MagBiasWalk::from_si(0.0),
            wind: WindWalk::from_si(0.0),
            blocks: strapdown::BlockNoise::DEFAULT,
        })
    }
}

/// The start of the filter: the truth, with what it may be off by.
fn start<M: Trajectory>(motion: &PrescribedMotion<M>) -> StartState {
    let truth = motion.truth(Micros(0));
    StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(1.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.1),
            tilt: Angle::new::<angle::degree>(0.5),
            heading: Angle::new::<angle::degree>(1.0),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.01),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-4),
            baro_bias: Length::new::<length::meter>(1.0),
            mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
        },
    }
}

/// Where an antenna at `lever_arm` is at `time`.
fn antenna<M: Trajectory>(
    motion: &PrescribedMotion<M>,
    time: Micros,
    lever_arm: Vec3<Body, Position>,
) -> Vec3<Ecef, Position> {
    let truth = motion.truth(time);
    truth.position + truth.attitude * lever_arm
}

/// A fix without errors, of the position and the velocity at `time` of an antenna at `lever_arm`.
fn fix_at<M: Trajectory>(motion: &PrescribedMotion<M>, time: Micros, lever_arm: Vec3<Body, Position>) -> SensorEvent {
    // The velocity is how the antenna moves in two milliseconds, so that it owes nothing to the model that is checked.
    let (before, after) = (
        Micros(time.0.saturating_sub(1_000)),
        Micros(time.0.saturating_add(1_000)),
    );
    let moved = antenna(motion, after, lever_arm) - antenna(motion, before, lever_arm);
    let fix = GnssFix {
        position: antenna(motion, time, lever_arm),
        position_covariance: Covariance::from_standard_deviations::<length::meter>([0.5, 0.5, 0.5]),
        has_height: true,
        velocity: FixVelocity::Full {
            velocity: Vec3::from_si(moved.si() / 2e-3),
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.05, 0.05, 0.05]),
        },
    };
    SensorEvent {
        measured_at: time,
        available_at: time,
        sample: SensorSample::Gnss(fix),
    }
}

/// A fix without errors, of the position and the velocity at `time`.
fn fix<M: Trajectory>(motion: &PrescribedMotion<M>, time: Micros) -> SensorEvent {
    let truth = motion.truth(time);
    let fix = GnssFix {
        position: truth.position,
        position_covariance: Covariance::from_standard_deviations::<length::meter>([0.5, 0.5, 0.5]),
        has_height: true,
        velocity: FixVelocity::Full {
            velocity: truth.velocity,
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.05, 0.05, 0.05]),
        },
    };
    SensorEvent {
        measured_at: time,
        available_at: time,
        sample: SensorSample::Gnss(fix),
    }
}

#[test]
fn a_filter_with_the_scale_errors_of_the_gyroscope_alone_finds_them() {
    let motion = PrescribedMotion::new(origin(), RollingCircle);
    let start = start(&motion);
    let mean: State = start.mean_with_blocks();
    let sigmas = CalibrationSigmas {
        gyro_scale: Ratio::new::<ratio::percent>(2.0),
        ..CalibrationSigmas::default()
    };
    let covariance = start
        .covariance_with_blocks::<f64, 18, WITH_GYRO_SCALE>(&sigmas.into())
        .unwrap();
    let filter = Ekf::new(mean, Dense::new(covariance).unwrap()).unwrap();
    let mut ins = Ins::new(filter, start.time, config()).unwrap();
    for time in (0..=TWO_MINUTES).step_by(10_000).skip(1).map(Micros) {
        let mut increment = motion.increment(time.since(IMU_INTERVAL).unwrap(), time);
        increment.angle = increment.angle + Vec3::from_si(put_in().component_mul(increment.angle.si()));
        let imu = SensorEvent {
            measured_at: time,
            available_at: time,
            sample: SensorSample::Imu(increment),
        };
        ins.handle(&imu, &mut |_| {}).unwrap();
        if time.0.is_multiple_of(FIX_INTERVAL) {
            ins.handle(&fix(&motion, time), &mut |_| {}).unwrap();
        }
    }
    let found = ins.state().imu_calibration().unwrap();
    let covariance = ins.covariance();
    let deviations = Vector3::from_fn(|axis, _| covariance[(15 + axis, 15 + axis)].sqrt());
    assert_eq!(found.accel, Matrix3::zeros());
    assert_eq!(found.gyro, Matrix3::from_diagonal(&found.gyro.diagonal()));
    for axis in 0..3 {
        let (error, deviation) = (found.gyro[(axis, axis)] - put_in()[axis], deviations[axis]);
        // The filter began with 2 %, and what was put in is about 1 %.
        assert!(deviation < 2.5e-3, "axis {axis}: still unsure by {deviation}");
        assert!(
            error.abs() < 3.0 * deviation,
            "axis {axis}: off by {error} with a deviation of {deviation}"
        );
        assert!(error.abs() < 5e-4, "axis {axis}: off by {error}");
    }
}

/// Both biases of the IMU, and the error of the lever arm of the GNSS antenna.
const WITH_LEVER_ARM: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::GNSS_LEVER_ARM;

/// The settings say that the antenna is half a metre ahead of the IMU. It is 0.8 m ahead, 0.3 m to the left and half a
/// metre above, and the filter has to find the difference.
#[test]
fn a_filter_with_states_for_the_lever_arm_finds_where_the_antenna_is() {
    let stated = Vec3::forward_right_down::<length::meter>(0.5, 0.0, 0.0);
    let put_in = Vector3::new(0.3, -0.3, -0.5);
    let motion = PrescribedMotion::new(origin(), SwingingCircle);
    let start = start(&motion);
    let mean: NavState<f64, 3, 18, WITH_LEVER_ARM> = start.mean_with_blocks();
    let sigmas = BlockSigmas {
        gnss_lever_arm: Length::new::<length::meter>(0.5),
        ..BlockSigmas::default()
    };
    let covariance = start
        .covariance_with_blocks::<f64, 18, WITH_LEVER_ARM>(&sigmas)
        .unwrap();
    let config = InsConfig {
        gnss_lever_arm: stated,
        ..config()
    };
    let filter = Ekf::new(mean, Dense::new(covariance).unwrap()).unwrap();
    let mut ins = Ins::new(filter, start.time, config).unwrap();
    for time in (0..=TWO_MINUTES).step_by(10_000).skip(1).map(Micros) {
        let imu = SensorEvent {
            measured_at: time,
            available_at: time,
            sample: SensorSample::Imu(motion.increment(time.since(IMU_INTERVAL).unwrap(), time)),
        };
        ins.handle(&imu, &mut |_| {}).unwrap();
        if time.0.is_multiple_of(FIX_INTERVAL) {
            let truly = stated + Vec3::from_si(put_in);
            ins.handle(&fix_at(&motion, time, truly), &mut |_| {}).unwrap();
        }
    }
    let found = *ins.state().gnss_lever_arm().unwrap().si();
    let covariance = ins.covariance();
    let deviations = Vector3::from_fn(|axis, _| covariance[(15 + axis, 15 + axis)].sqrt());
    for axis in 0..3 {
        let (error, deviation) = (found[axis] - put_in[axis], deviations[axis]);
        // The filter began with half a metre.
        assert!(deviation < 0.05, "axis {axis}: still unsure by {deviation} m");
        assert!(
            error.abs() < 3.0 * deviation,
            "axis {axis}: off by {error} m with a deviation of {deviation} m"
        );
        assert!(error.abs() < 0.01, "axis {axis}: off by {error} m");
    }
}

/// The bias of the gyroscope, and the scale error of an odometer.
const WITH_ODOMETER: u32 = blocks::GYRO_BIAS | blocks::ODOMETER_SCALE;

/// The odometer reads 3 % too much, forward and to the right, and has no other error.
#[test]
fn a_filter_with_a_state_for_the_scale_of_an_odometer_finds_it() {
    const PUT_IN: f64 = 0.03;
    let motion = PrescribedMotion::new(origin(), SwingingCircle);
    let start = start(&motion);
    let mean: NavState<f64, 1, 13, WITH_ODOMETER> = start.mean_with_blocks();
    let covariance = start
        .covariance_with_blocks::<f64, 13, WITH_ODOMETER>(&BlockSigmas::default())
        .unwrap();
    let filter = Ekf::new(mean, Dense::new(covariance).unwrap()).unwrap();
    let mut ins = Ins::new(filter, start.time, config()).unwrap();
    for time in (0..=TWO_MINUTES).step_by(10_000).skip(1).map(Micros) {
        let at = |sample| SensorEvent {
            measured_at: time,
            available_at: time,
            sample,
        };
        let increment = motion.increment(time.since(IMU_INTERVAL).unwrap(), time);
        ins.handle(&at(SensorSample::Imu(increment)), &mut |_| {}).unwrap();
        if time.0.is_multiple_of(FIX_INTERVAL) {
            ins.handle(&fix(&motion, time), &mut |_| {}).unwrap();
            let truth = motion.truth(time);
            let along_the_body = *(truth.attitude.inverse() * truth.velocity).si() * (1.0 + PUT_IN);
            let reading = |speed| Reading {
                value: Velocity::new::<velocity::meter_per_second>(speed),
                sigma: Velocity::new::<velocity::meter_per_second>(0.05),
            };
            let odometry = SensorSample::Odometry(OdometrySample {
                source: SourceId(1),
                forward: Some(reading(along_the_body.x)),
                right: Some(reading(along_the_body.y)),
                turn_rate: None,
            });
            ins.handle(&at(odometry), &mut |_| {}).unwrap();
        }
    }
    let error = ins.state().odometer_scale().unwrap() - PUT_IN;
    let deviation = ins.covariance()[(12, 12)].sqrt();
    // The filter began with 2 %.
    assert!(deviation < 1e-3, "still unsure by {deviation}");
    assert!(
        error.abs() < 3.0 * deviation,
        "off by {error} with a deviation of {deviation}"
    );
}

/// Both biases of the IMU, and the delay of the GNSS receiver.
const WITH_DELAY: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::GNSS_DELAY;

/// Flies a weave with a receiver whose fixes are older by `delay` than their stamps say, and gives what the filter makes of
/// the delay, its deviation, and how far the position is off, all in seconds and metres.
fn with_a_late_receiver(delay: Micros) -> (f64, f64, f64) {
    let motion = PrescribedMotion::new(origin(), Weave::default());
    let start = start(&motion);
    let mean: NavState<f64, 1, 16, WITH_DELAY> = start.mean_with_blocks();
    let covariance = start
        .covariance_with_blocks::<f64, 16, WITH_DELAY>(&BlockSigmas::default())
        .unwrap();
    let filter = Ekf::new(mean, Dense::new(covariance).unwrap()).unwrap();
    let mut ins = Ins::new(filter, start.time, config()).unwrap();
    for time in (0..=TWO_MINUTES).step_by(10_000).skip(1).map(Micros) {
        let imu = SensorEvent {
            measured_at: time,
            available_at: time,
            sample: SensorSample::Imu(motion.increment(time.since(IMU_INTERVAL).unwrap(), time)),
        };
        ins.handle(&imu, &mut |_| {}).unwrap();
        if time.0.is_multiple_of(FIX_INTERVAL) {
            let old = fix(&motion, time.since(delay).unwrap());
            let stamped = SensorEvent {
                measured_at: time,
                available_at: time,
                ..old
            };
            ins.handle(&stamped, &mut |_| {}).unwrap();
        }
    }
    let off = ins.state().position - motion.truth(Micros(TWO_MINUTES)).position;
    let deviation = ins.covariance()[(15, 15)].sqrt();
    (ins.state().gnss_delay().unwrap().value, deviation, off.si().norm())
}

/// At 10 m/s, a delay of 80 ms puts each fix 0.8 m behind.
#[test]
fn a_filter_with_a_state_for_the_delay_of_the_receiver_finds_it() {
    for delay in [0.0, 0.08] {
        let micros = if delay > 0.0 { Micros(80_000) } else { Micros(0) };
        let (found, deviation, off) = with_a_late_receiver(micros);
        println!("{delay} s: found {found:.4} s with a deviation of {deviation:.4} s, the position is {off:.3} m off");
        // The filter began with 0.05 s.
        assert!(deviation < 0.005, "still unsure by {deviation} s");
        assert!((found - delay).abs() < 0.002, "found {found} s for {delay} s");
        assert!(off < 0.05, "{off} m off");
    }
}
