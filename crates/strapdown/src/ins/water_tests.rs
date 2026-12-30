//! How an [`Ins`] deals with the speed of a boat through the water.

use std::vec;

use estimate::covariance::Dense;
use estimate::gaussian::Ekf;
use uom::si::acceleration::meter_per_second_squared;
use uom::si::angle::radian;
use uom::si::f64::{Acceleration, Velocity};
use uom::si::velocity;

use super::tests::{STEP, Unreliable, config, event, handle_all, imu, rest, start, summary, try_handle};
use super::{Ins, InsConfig};
use crate::{
    BlockSigmas, Geodetic, ImuIncrement, MeasurementKind, NavError, NavState, Outcome, Reading, SensorEvent,
    SensorSample, SourceId, Vec3, WaterSpeedSample, blocks,
};

const LOG: SourceId = SourceId(3);
const WATER_SPEED: MeasurementKind = MeasurementKind::WaterSpeed(LOG);
const LIST: u32 = blocks::GYRO_BIAS | blocks::WATER_CURRENT;
type Afloat = NavState<f64, 2, 14, LIST>;

/// What the log of a boat reads: these speeds through the water, in m/s and with 0.02 m/s of noise.
fn log(at: u64, forward: Option<f64>, right: Option<f64>) -> SensorEvent {
    let reading = |speed| Reading {
        value: Velocity::new::<velocity::meter_per_second>(speed),
        sigma: Velocity::new::<velocity::meter_per_second>(0.02),
    };
    let sample = WaterSpeedSample {
        source: LOG,
        forward: forward.map(reading),
        right: right.map(reading),
    };
    event(at, SensorSample::WaterSpeed(sample))
}

fn afloat() -> Ins<Ekf<Afloat>, f64, 2, 14> {
    afloat_with(config())
}

fn afloat_with(config: InsConfig) -> Ins<Ekf<Afloat>, f64, 2, 14> {
    let covariance = start()
        .covariance_with_blocks::<f64, 14, LIST>(&BlockSigmas::default())
        .unwrap();
    let filter = Ekf::new(start().mean_with_blocks(), Dense::new(covariance).unwrap()).unwrap();
    Ins::new(filter, start().time, config).unwrap()
}

#[test]
fn it_needs_states_for_the_current() {
    let mut ins = Unreliable::ins(&[]);
    handle_all(&mut ins, &[imu(10_000)]);
    let before = (ins.state(), ins.covariance());
    let reports = handle_all(&mut ins, &[log(10_000, Some(0.3), None)]);
    assert_eq!(summary(&reports), [(10_000, WATER_SPEED, Outcome::Unused)]);
    assert_eq!((ins.state(), ins.covariance()), before);
}

#[test]
fn a_boat_that_moves_through_the_water_and_not_over_the_ground_has_a_current_against_it() {
    let mut ins = afloat();
    let reports = handle_all(&mut ins, &[imu(10_000), log(10_000, Some(0.4), Some(-0.2))]);
    assert_eq!(summary(&reports), [(10_000, WATER_SPEED, Outcome::Accepted); 2]);
    let state = ins.state();
    let to_ecef = Geodetic::from_ecef(&state.position).unwrap().ned_to_ecef();
    let current = to_ecef * state.water_current().unwrap();
    let through_the_water = *(state.attitude.inverse() * (state.velocity - current)).si();
    // The current explains most of it, because it is known least.
    let over_the_ground = *(state.attitude.inverse() * state.velocity).si();
    assert!((through_the_water.x - 0.4).abs() < 0.02 && (through_the_water.y + 0.2).abs() < 0.02);
    assert!(over_the_ground.xy().norm() < 0.1, "{over_the_ground:?}");
}

#[test]
fn a_sample_without_a_speed_or_with_a_bad_one_is_refused() {
    let mut ins = afloat();
    handle_all(&mut ins, &[imu(10_000)]);
    let before = ins.state();
    let (_, nothing) = try_handle(&mut ins, &log(10_000, None, None));
    assert!(matches!(nothing, Err(NavError::Invalid { .. })), "{nothing:?}");
    let (_, broken) = try_handle(&mut ins, &log(10_000, Some(0.1), Some(f64::NAN)));
    assert!(matches!(broken, Err(NavError::NonFinite { .. })), "{broken:?}");
    assert_eq!(ins.state(), before);
}

#[test]
fn a_current_that_nothing_measures_fades() {
    let current = Vec3::north_east_down::<velocity::meter_per_second>(1.0, -2.0, 0.0);
    let mut noise = config().noise;
    noise.blocks.water_current.time_constant = uom::si::f64::Time::new::<uom::si::time::second>(10.0);
    let motion = crate::Motion::corrected(None, &super::tests::rest(crate::Micros(10_000)));
    let state = estimate::model::GaussianProcess::transition(
        &noise,
        &Afloat::with_water_current(start().mean_with_blocks(), current),
        &motion,
    );
    let left = *state.water_current().unwrap().si() - *current.si() * libm::exp(-0.001);
    assert!(left.amax() < 1e-12, "{left:?}");
}

/// How far a boat at rest is tilted off after a minute in which its log is the only aid, in degrees, and how often it
/// levelled itself. Its gyroscope is 3 mrad/s off about the axis ahead, of which the filter isn't told.
fn tilt_with_a_log_alone(config: InsConfig) -> (f64, usize) {
    let mut ins = afloat_with(config);
    let rolling = ImuIncrement {
        angle: rest(STEP).angle + Vec3::forward_right_down::<radian>(3e-3 * STEP.as_seconds(), 0.0, 0.0),
        ..rest(STEP)
    };
    let mut reports = vec![];
    for now in (0..=60_000_000).step_by(10_000).skip(1) {
        let mut events = vec![event(now, SensorSample::Imu(rolling))];
        if now.is_multiple_of(100_000) {
            events.push(log(now, Some(0.0), None));
        }
        reports.extend(handle_all(&mut ins, &events));
    }
    let of_gravity = reports.iter().filter(|report| report.kind == MeasurementKind::Gravity);
    let levelled = of_gravity.count();
    let turn = start().attitude.inverse() * ins.state().attitude;
    (turn.raw().angle().to_degrees(), levelled)
}

/// A log shows how fast the water goes by, and the current may be anything.
#[test]
fn a_log_does_not_keep_a_boat_from_levelling() {
    let (drifted, _) = tilt_with_a_log_alone(config());
    let (tilt, levelled) = tilt_with_a_log_alone(InsConfig {
        unaided_acceleration: Some(Acceleration::new::<meter_per_second_squared>(0.3)),
        ..config()
    });
    assert_eq!(levelled, 59);
    assert!(tilt < 0.2 * drifted, "{tilt} instead of {drifted} degrees");
}
