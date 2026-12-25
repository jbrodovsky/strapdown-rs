//! What an [`Ins`](super::Ins) makes of a vehicle that stands still.

use std::vec::Vec;

use estimate::consistency::chi_squared_quantile;
use estimate::covariance::Dense;
use estimate::gaussian::Ekf;
use uom::si::f64::Velocity;
use uom::si::velocity::{self, meter_per_second};

use super::rest::{BELIEVABLE_OF_SIX, BELIEVABLE_OF_THREE, RestModel};
use super::tests::{EkfIns, STEP, config, event, gap, handle_all, imu, ins_with, rest, start};
use super::{GateConfig, Ins, InsConfig};
use crate::process::assert_jacobian_matches;
use crate::{
    AccelNoise, BiasSigmas, Ecef, Estimator, GyroNoise, ImuIncrement, InsNoise, LinearVelocity, MeasurementKind,
    MeasurementReport, Micros, Movement, NavError, NavState15, Outcome, SensorEvent, SensorSample, StartState, Vec3,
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

#[test]
fn the_limits_are_those_of_the_default_gate() {
    let probability = GateConfig::default().probability;
    for (limit, numbers) in [(BELIEVABLE_OF_THREE, 3), (BELIEVABLE_OF_SIX, 6)] {
        let quantile = chi_squared_quantile(probability, numbers).unwrap();
        assert!((limit / quantile - 1.0).abs() < 1e-6, "{limit} is not {quantile}");
    }
}

/// Without the velocity, what the IMU reads isn't that of a vehicle at rest either.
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
    let (rejected, unused): (Vec<&MeasurementReport>, Vec<&MeasurementReport>) = reports
        .iter()
        .partition(|report| report.kind == MeasurementKind::StandingStill);
    assert!(!rejected.is_empty() && !unused.is_empty());
    assert!(rejected.iter().all(|report| report.outcome == Outcome::Rejected));
    assert!(unused.iter().all(|report| report.outcome == Outcome::Unused));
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
fn limits_that_are_none_are_refused() {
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
