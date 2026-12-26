//! What an [`Ins`](super::Ins) makes of a vehicle that stands still.

use std::vec::Vec;

use estimate::FilterError;
use estimate::covariance::Dense;
use estimate::gaussian::Ekf;
use nalgebra::{Matrix3, UnitQuaternion};
use uom::si::acceleration::meter_per_second_squared;
use uom::si::angle::radian;
use uom::si::angular_velocity::radian_per_second;
use uom::si::f64::Velocity;
use uom::si::velocity::{self, meter_per_second};

use super::rest::{ImuMeans, RestModel, increment_at_rest};
use super::tests::{EkfIns, STEP, Unreliable, config, event, gap, gnss, handle_all, imu, ins_with, rest, start};
use super::{GateConfig, Ins, InsConfig};
use crate::process::assert_jacobian_matches;
use crate::standstill::ImuSum;
use crate::{
    AccelNoise, BiasSigmas, Body, Ecef, Estimator, GyroNoise, ImuCalibration, ImuIncrement, InsNoise, LinearVelocity,
    MeasurementKind, MeasurementReport, Micros, Motion, Movement, NavError, NavState, NavState15, NavState33, Outcome,
    Rot, SensorEvent, SensorSample, StartState, Vec3, mechanize,
};

const SECOND: u64 = 1_000_000;

/// The config of an INS that makes use of a standstill, by the noise of an IMU that is quieter at rest than on the way.
fn watchful() -> InsConfig {
    let sigmas = start().sigmas;
    let biases = BiasSigmas {
        accel: sigmas.accel_bias,
        gyro: sigmas.gyro_bias,
        baro: sigmas.baro_bias,
        mag: sigmas.mag_bias,
    };
    let at_rest = InsNoise {
        accel: AccelNoise::from_si(0.005),
        gyro: GyroNoise::from_si(2e-4),
        ..config().noise
    };
    InsConfig {
        standstill: Some(Movement::limits(&at_rest, &biases)),
        ..config()
    }
}

/// The IMU samples of a vehicle at rest from `from` to `until`.
fn resting(from: u64, until: u64) -> Vec<SensorEvent> {
    (from..=until).step_by(10_000).skip(1).map(imu).collect()
}

/// The IMU samples of a vehicle that is pushed forward with `acceleration` in m/s^2 from `from` to `until`.
fn pushed(from: u64, until: u64, acceleration: f64) -> Vec<SensorEvent> {
    let push = Vec3::forward_right_down::<meter_per_second>(acceleration * STEP.as_seconds(), 0.0, 0.0);
    let sample = ImuIncrement {
        velocity: rest(STEP).velocity + push,
        ..rest(STEP)
    };
    let ends = (from..=until).step_by(10_000).skip(1);
    ends.map(|end| event(end, SensorSample::Imu(sample))).collect()
}

/// When each kind was fused.
fn times(reports: &[MeasurementReport], kind: MeasurementKind) -> Vec<u64> {
    let of_kind = reports.iter().filter(|report| report.kind == kind);
    of_kind
        .inspect(|report| assert_eq!(report.outcome, Outcome::Accepted))
        .map(|report| report.measured_at.0)
        .collect()
}

fn speed(ins: &impl Estimator) -> f64 {
    ins.solution().velocity.norm().get::<meter_per_second>()
}

/// An INS whose start is `velocity` off along the Earth-fixed axes, and `sigma` uncertain, both in m/s.
fn starting_with(velocity: Vec3<Ecef, LinearVelocity>, sigma: f64) -> EkfIns {
    let mut start: StartState = start();
    start.velocity = velocity;
    start.sigmas.velocity = Velocity::new::<meter_per_second>(sigma);
    let covariance = Dense::new(start.covariance().unwrap()).unwrap();
    Ins::new(Ekf::new(start.mean(), covariance).unwrap(), start.time, watchful()).unwrap()
}

/// Without the velocity, what the IMU reads isn't that of a vehicle at rest either. And the state isn't held, so that the
/// push isn't lost.
#[test]
fn nothing_is_learnt_from_a_standstill_that_the_gate_rejects() {
    // This gate lets hardly anything through.
    let gate = GateConfig {
        probability: 1e-9,
        ..GateConfig::default()
    };
    let config = InsConfig {
        gate: Some(gate),
        ..watchful()
    };
    let mut ins = ins_with(config);
    let reports = handle_all(&mut ins, &pushed(0, 5 * SECOND, 0.02));
    assert!(
        reports.iter().all(|report| report.outcome != Outcome::Accepted),
        "{reports:?}"
    );
    assert!((speed(&ins) - 0.1).abs() < 0.002, "{} m/s", speed(&ins));
}

/// The gate of a filter in `f32` can say no to what was believable by a hair in `f64`. Here a looser belief plays that part.
#[test]
fn the_state_is_not_held_if_the_filter_refuses_the_standstill() {
    let mut ins = ins_with(watchful());
    let mut stricter = watchful();
    stricter.gate = Some(GateConfig {
        probability: 1e-9,
        ..GateConfig::default()
    });
    ins.history = ins_with(stricter).history;
    let reports = handle_all(&mut ins, &pushed(0, 5 * SECOND, 0.02));
    let of_kind = |kind, outcome| {
        let mut reports = reports.iter().filter(|report| report.kind == kind).peekable();
        reports.peek().is_some() && reports.all(|report| report.outcome == outcome)
    };
    assert!(
        of_kind(MeasurementKind::StandingStill, Outcome::Rejected),
        "{reports:?}"
    );
    assert!((speed(&ins) - 0.1).abs() < 0.002, "{} m/s", speed(&ins));
}

/// Neither while the state is held nor when what was withheld is released.
#[test]
fn the_rate_of_turn_is_always_that_of_the_newest_sample() {
    let mut ins = starting_with(Vec3::zeros(), 0.2);
    let turn = ImuIncrement {
        angle: Vec3::forward_right_down::<radian>(0.0, 0.0, 2e-3),
        ..rest(STEP)
    };
    let turning = (3 * SECOND..4 * SECOND).step_by(10_000).skip(1);
    let turning = turning.map(|end| event(end, SensorSample::Imu(turn)));
    for event in resting(0, 3 * SECOND).into_iter().chain(turning) {
        let SensorSample::Imu(sample) = event.sample else {
            panic!("{event:?}")
        };
        handle_all(&mut ins, &[event]);
        assert_eq!(ins.gyro_rate(), sample.angle / sample.interval.as_time());
    }
    // 99 samples of 2 mrad.
    let turned = (ins.solution().attitude.inverse() * start().attitude).raw().angle();
    assert!((turned - 0.198).abs() < 2e-3, "{turned} rad");
}

/// If the IMU data stop in the block in which it sets off, the filter gets what was withheld all the same.
#[test]
fn nothing_is_lost_in_a_gap_either() {
    let mut ins = starting_with(Vec3::zeros(), 0.2);
    handle_all(&mut ins, &resting(0, 3 * SECOND));
    let until = 3 * SECOND + 100_000;
    handle_all(&mut ins, &pushed(3 * SECOND, until, 2.0));
    assert!(speed(&ins) < 0.01, "{} m/s", speed(&ins));
    handle_all(&mut ins, &[gap(until, until + 20_000)]);
    assert!((speed(&ins) - 0.2).abs() < 0.01, "{} m/s", speed(&ins));
    handle_all(&mut ins, &pushed(until + 20_000, until + 100_000, 2.0));
    assert!((speed(&ins) - 0.4).abs() < 0.02, "{} m/s", speed(&ins));
}

/// Then the filter isn't at the end of the sample, and nothing can be said about a standstill there.
#[test]
fn a_failed_prediction_starts_the_search_afresh() {
    let mut ins = Ins::new(Unreliable::new(super::tests::ekf(), &[]), start().time, watchful()).unwrap();
    handle_all(&mut ins, &resting(0, 3 * SECOND - 10_000));
    handle_all(&mut ins, &[gnss(3 * SECOND - 5_000)]);
    let error = FilterError::NotPositiveDefinite;
    ins.history.filter_mut().prediction_errors.push_back(Some(error));
    let mut reports = Vec::new();
    let result = ins.handle(&imu(3 * SECOND), &mut |report| reports.push(report));
    assert_eq!(result, Err(NavError::Filter(error)));
    assert!(
        reports
            .iter()
            .all(|report| report.kind != MeasurementKind::StandingStill)
    );
    let shorter = event(3 * SECOND, SensorSample::Imu(rest(Micros(5_000))));
    handle_all(&mut ins, &[shorter]);
    let reports = handle_all(&mut ins, &resting(3 * SECOND, 6 * SECOND));
    let first = times(&reports, MeasurementKind::StandingStill)[0];
    assert!((5 * SECOND - 10_000..=5 * SECOND + 200_000).contains(&first), "{first}");
}

/// A motor that idles can make the IMU noisier at rest than the filter is told.
#[test]
fn the_filter_never_trusts_the_means_more_than_at_rest() {
    let config = watchful();
    let mut block = ImuSum::zero();
    block.add(&rest(Micros(200_000)));
    let quiet = InsNoise {
        accel: AccelNoise::from_si(0.0),
        gyro: GyroNoise::from_si(0.0),
        ..config.noise
    };
    let limits = config.standstill.unwrap();
    let means = ImuMeans::of(&block, &limits, &quiet);
    assert_eq!(means.by_filter, means.at_rest);
    let means = ImuMeans::of(&block, &limits, &config.noise);
    assert!(means.by_filter[0] > means.at_rest[0] && means.by_filter[1] > means.at_rest[1]);
}

#[test]
fn the_jacobian_matches_differences() {
    let model = RestModel::<f64>::new([1e-4, 1e-2]);
    assert_jacobian_matches::<_, 6>("IMU at rest", &model);
}

#[test]
fn a_standstill_is_not_used_unless_the_config_asks() {
    assert_eq!(config().standstill, None);
    assert_eq!(handle_all(&mut ins_with(config()), &resting(0, 5 * SECOND)), []);
}

#[test]
fn invalid_standstill_limits_are_refused() {
    let mut config = watchful();
    let limits = config.standstill.as_mut().unwrap();
    limits.gyro_mean *= -1.0;
    let refused = Ins::<_, f64, 0, 15>::new(super::tests::ekf(), Micros(0), config);
    let what = "standstill gyroscope mean";
    assert_eq!(refused.err(), Some(NavError::Invalid { what }));
}

/// The first 2 s have been integrated when they turn out to have been a standstill. Later blocks are measured.
#[test]
fn a_vehicle_that_stands_has_no_velocity_and_shows_its_biases() {
    let mut ins = starting_with(Vec3::earth_fixed::<velocity::meter_per_second>(0.2, -0.1, 0.1), 0.2);
    let before = ins.covariance();
    let reports = handle_all(&mut ins, &resting(0, 4 * SECOND));
    let every_block = |from: u64| (from..=4 * SECOND).step_by(200_000).collect::<Vec<_>>();
    assert_eq!(times(&reports, MeasurementKind::StandingStill), every_block(2_000_000));
    assert_eq!(times(&reports, MeasurementKind::ImuAtRest), every_block(2_200_000));
    assert!(speed(&ins) < 0.02, "{} m/s", speed(&ins));
    let ratio = |state: usize| (ins.covariance()[(state, state)] / before[(state, state)]).sqrt();
    assert!((12..15).all(|gyro_bias| ratio(gyro_bias) < 0.8), "{}", ratio(12));
}

/// The state is held, so that the noise of the IMU moves nothing until the end of the block.
#[test]
fn noise_does_not_move_a_vehicle_that_is_held() {
    let mut ins = starting_with(Vec3::zeros(), 0.2);
    handle_all(&mut ins, &resting(0, 3 * SECOND));
    let before = (ins.solution().position, ins.solution().velocity);
    handle_all(&mut ins, &pushed(3 * SECOND, 3 * SECOND + 100_000, 0.02));
    let moved = (ins.solution().velocity - before.1).norm().get::<meter_per_second>();
    assert!(moved < 1e-6, "{moved:e} m/s");
}

/// What the IMU measured in the block in which the vehicle sets off was withheld, and comes when that shows.
#[test]
fn nothing_is_lost_when_the_vehicle_sets_off() {
    for setting_off in [3 * SECOND, 3 * SECOND + 70_000, 3 * SECOND + 190_000] {
        let mut ins = starting_with(Vec3::zeros(), 0.2);
        handle_all(&mut ins, &resting(0, setting_off));
        let reports = handle_all(&mut ins, &pushed(setting_off, setting_off + SECOND, 2.0));
        // Only one block can end in which the push hardly shows.
        assert!(
            times(&reports, MeasurementKind::StandingStill).len() <= 1,
            "{reports:?}"
        );
        assert!(
            (speed(&ins) - 2.0).abs() < 0.05,
            "{} m/s from {setting_off}",
            speed(&ins)
        );
    }
}

/// An IMU can't tell a steady speed from none. The filter can.
#[test]
fn a_known_speed_is_no_standstill() {
    let velocity = Vec3::earth_fixed::<velocity::meter_per_second>(6.0, 0.0, 8.0);
    let mut ins = starting_with(velocity, 0.5);
    let reports = handle_all(&mut ins, &resting(0, 5 * SECOND));
    assert_eq!(reports, []);
    assert!(speed(&ins) > 9.0);
}

/// If the speed isn't known, a vehicle that brakes evenly still leans the wrong way for one that stands.
#[test]
fn even_braking_is_no_standstill() {
    let mut ins = starting_with(Vec3::zeros(), 50.0);
    // First it learns its tilt, or that could be what the accelerometers show.
    handle_all(&mut ins, &resting(0, 1_800_000));
    let reports = handle_all(&mut ins, &pushed(1_800_000, 9 * SECOND, -1.0));
    assert_eq!(reports, []);
}

#[test]
fn after_a_gap_it_takes_two_seconds_again() {
    let mut ins = starting_with(Vec3::zeros(), 0.2);
    handle_all(&mut ins, &resting(0, 3 * SECOND));
    let mut events = Vec::from([gap(3 * SECOND, 3 * SECOND + 100_000)]);
    events.extend(resting(3 * SECOND + 100_000, 6 * SECOND));
    let reports = handle_all(&mut ins, &events);
    let first = |kind| times(&reports, kind).first().copied();
    assert_eq!(first(MeasurementKind::StandingStill), Some(5_100_000));
    assert_eq!(first(MeasurementKind::ImuAtRest), Some(5_300_000));
}

/// An INS that goes back or stays behind for late measurements does the same with a standstill.
#[test]
fn late_measurements_change_nothing_about_it() {
    let events = resting(0, 4 * SECOND);
    let mut on_time = starting_with(Vec3::zeros(), 0.2);
    let expected = handle_all(&mut on_time, &events);
    let kinds = |reports: &[MeasurementReport]| {
        let line = |report: &MeasurementReport| (report.measured_at, report.kind, report.outcome);
        reports.iter().map(line).collect::<Vec<_>>()
    };
    let mut rollback = starting_with(Vec3::zeros(), 0.2).with_rollback::<24>();
    let mut delayed = starting_with(Vec3::zeros(), 0.2)
        .with_delayed_horizon::<12, 4>()
        .unwrap();
    // The delayed filter hasn't come to the last block, and gives no report on it.
    let blocks: [(&mut dyn Estimator, usize); 2] = [(&mut rollback, 0), (&mut delayed, 1)];
    for (ins, missing) in blocks {
        let mut reports = Vec::new();
        for event in &events {
            ins.handle(event, &mut |report| reports.push(report)).unwrap();
        }
        ins.finish(&mut |report| reports.push(report)).unwrap();
        assert_eq!(kinds(&reports), kinds(&expected[..expected.len() - 2 * missing]));
        let difference = ins.solution().velocity - on_time.solution().velocity;
        assert!(difference.norm().get::<meter_per_second>() < 1e-3, "{difference:?}");
    }
}

#[test]
fn a_single_precision_filter_stands_too() {
    let covariance = Dense::new(start().covariance().unwrap()).unwrap();
    let filter: Ekf<NavState15<f32>> = Ekf::new(start().mean(), covariance).unwrap();
    let mut ins = Ins::new(filter, start().time, watchful()).unwrap();
    let reports = handle_all(&mut ins, &resting(0, 60 * SECOND));
    assert_eq!(times(&reports, MeasurementKind::StandingStill).len(), 291);
    assert!(speed(&ins) < 0.01, "{} m/s", speed(&ins));
}

/// A state at rest whose IMU has the scale errors and the misalignment of a cheap one.
fn miscalibrated_at_rest() -> NavState33<f64> {
    let calibration = ImuCalibration {
        accel: Matrix3::new(5e-3, -4e-3, 3e-3, 2e-3, -6e-3, 4e-3, -3e-3, 5e-3, 6e-3),
        gyro: Matrix3::new(-6e-3, 3e-3, 4e-3, -5e-3, 5e-3, 2e-3, 4e-3, -3e-3, 6e-3),
    };
    let start = start();
    let tilt = Rot::<Body, Body>::from_raw(UnitQuaternion::from_euler_angles(0.2, -0.3, 0.0));
    NavState::new(start.position, Vec3::zeros(), start.attitude * tilt)
        .with_biases(
            Vec3::forward_right_down::<meter_per_second_squared>(0.03, -0.02, 0.05),
            Vec3::forward_right_down::<radian_per_second>(1e-3, 2e-3, -1e-3),
        )
        .with_imu_calibration(&calibration)
}

/// The filter takes the biases and the calibration out of what it is given, so they have to be in what it is given while the
/// state is held.
#[test]
fn a_held_state_with_a_calibration_stays_at_rest() {
    let start = miscalibrated_at_rest();
    let mut state = start;
    for _ in 0..1_000 {
        state = mechanize(
            &state,
            &Motion::corrected(None, &increment_at_rest(&state, &rest(STEP))),
        );
    }
    let speed = state.velocity.norm().get::<meter_per_second>();
    let turned = (state.attitude.inverse() * start.attitude).raw().angle();
    // Without the calibration, it is 0.7 m/s after these 10 s.
    assert!(speed < 1e-3 && turned < 1e-6, "{speed} m/s and {turned} rad");
}
