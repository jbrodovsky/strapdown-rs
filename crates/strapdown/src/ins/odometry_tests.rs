//! How an [`Ins`] deals with odometry.

use std::vec::Vec;

use estimate::covariance::Dense;
use estimate::gaussian::{Ekf, Ukf};
use uom::si::f64::{AngularVelocity, Velocity};
use uom::si::{angular_velocity, velocity};

use super::Ins;
use super::tests::{Unreliable, config, event, gnss, handle_all, imu, start, summary, try_handle};
use crate::{
    InsFilter, MeasurementKind, NavError, NavState15, OdometrySample, Outcome, Reading, SensorEvent, SensorSample,
    SourceId,
};

const WHEELS: SourceId = SourceId(7);
const ODOMETRY: MeasurementKind = MeasurementKind::Odometry(WHEELS);

fn speed(meters_per_second: f64, sigma: f64) -> Reading<Velocity> {
    Reading {
        value: Velocity::new::<velocity::meter_per_second>(meters_per_second),
        sigma: Velocity::new::<velocity::meter_per_second>(sigma),
    }
}

fn turn_rate() -> Reading<AngularVelocity> {
    Reading {
        value: AngularVelocity::new::<angular_velocity::radian_per_second>(0.1),
        sigma: AngularVelocity::new::<angular_velocity::radian_per_second>(0.01),
    }
}

/// Wheels that measured these speeds, in m/s and with 0.01 m/s of noise, and a turn rate.
fn wheels(at: u64, forward: Option<f64>, right: Option<f64>) -> SensorEvent {
    let sample = OdometrySample {
        source: WHEELS,
        forward: forward.map(|forward| speed(forward, 0.01)),
        right: right.map(|right| speed(right, 0.01)),
        turn_rate: Some(turn_rate()),
    };
    event(at, SensorSample::Odometry(sample))
}

/// The velocity along the body's axes that an INS has after one sample of wheels that move ahead with 0.3 m/s and not
/// sideways.
fn after_one_sample<F: InsFilter<f64, 0, 15>>(filter: F) -> [f64; 3] {
    let mut ins: Ins<F, f64, 0, 15> = Ins::new(filter, start().time, config()).unwrap();
    let reports = handle_all(&mut ins, &[imu(10_000), wheels(10_000, Some(0.3), Some(0.0))]);
    assert_eq!(summary(&reports), [(10_000, ODOMETRY, Outcome::Accepted); 2]);
    let state = ins.state();
    (*(state.attitude.inverse() * state.velocity).si()).into()
}

#[test]
fn each_speed_corrects_the_velocity_along_its_axis() {
    let covariance = || Dense::new(start().covariance().unwrap()).unwrap();
    let mean: NavState15<f64> = start().mean();
    for [forward, right, _] in [
        after_one_sample(Ekf::new(mean, covariance()).unwrap()),
        after_one_sample(Ukf::new(mean, covariance()).unwrap()),
    ] {
        assert!((forward - 0.3).abs() < 0.01, "{forward}");
        assert!(right.abs() < 0.01, "{right}");
    }
}

#[test]
fn a_speed_that_was_not_measured_changes_nothing_along_its_axis() {
    let mut ins = Unreliable::ins(&[]);
    handle_all(&mut ins, &[imu(10_000)]);
    let along_the_body = |ins: &Ins<Unreliable, f64, 0, 15>| {
        let state = ins.state();
        *(state.attitude.inverse() * state.velocity).si()
    };
    let before = along_the_body(&ins);
    let reports = handle_all(&mut ins, &[wheels(10_000, Some(0.3), None)]);
    assert_eq!(summary(&reports), [(10_000, ODOMETRY, Outcome::Accepted)]);
    assert_eq!(reports[0].degrees_of_freedom, 1);
    let after = along_the_body(&ins);
    assert!(
        (after.x - 0.3).abs() < 0.01 && (after.y - before.y).abs() < 1e-3,
        "{after:?}"
    );
}

#[test]
fn a_turn_rate_alone_is_unused() {
    let mut ins = Unreliable::ins(&[]);
    handle_all(&mut ins, &[imu(10_000)]);
    let before = (ins.state(), ins.covariance());
    let reports = handle_all(&mut ins, &[wheels(10_000, None, None)]);
    assert_eq!(summary(&reports), [(10_000, ODOMETRY, Outcome::Unused)]);
    assert_eq!((ins.state(), ins.covariance()), before);
}

#[test]
fn a_sample_is_fused_at_its_own_time() {
    let mut ins = Unreliable::ins(&[]);
    let waiting = [imu(10_000), wheels(14_000, Some(0.0), Some(0.0)), gnss(16_000)];
    assert_eq!(handle_all(&mut ins, &waiting), []);
    let reports = handle_all(&mut ins, &[imu(20_000)]);
    let kinds: Vec<_> = reports
        .iter()
        .map(|report| (report.measured_at.0, report.kind))
        .collect();
    let [position, velocity] = [MeasurementKind::GnssPosition, MeasurementKind::GnssVelocity];
    let fused = [
        (14_000, ODOMETRY),
        (14_000, ODOMETRY),
        (16_000, position),
        (16_000, velocity),
    ];
    assert_eq!(kinds, fused);
    let late = handle_all(&mut ins, &[wheels(9_000, Some(0.0), None)]);
    assert_eq!(summary(&late), [(9_000, ODOMETRY, Outcome::Unused)]);
}

#[test]
fn an_absurd_speed_is_rejected() {
    let mut ins = Unreliable::ins(&[]);
    let reports = handle_all(&mut ins, &[imu(10_000), wheels(10_000, Some(90.0), Some(0.0))]);
    let outcomes = [
        (10_000, ODOMETRY, Outcome::Rejected),
        (10_000, ODOMETRY, Outcome::Accepted),
    ];
    assert_eq!(summary(&reports), outcomes);
    assert!(ins.state().velocity.norm() < speed(1.0, 1.0).value);
}

#[test]
fn numbers_that_cannot_be_used_are_refused() {
    let mut ins = Unreliable::ins(&[]);
    handle_all(&mut ins, &[imu(10_000)]);
    let before = ins.state();
    let (_, result) = try_handle(&mut ins, &wheels(10_000, Some(f64::NAN), None));
    assert!(matches!(result, Err(NavError::NonFinite { .. })), "{result:?}");
    let without_noise = OdometrySample {
        source: WHEELS,
        forward: Some(speed(0.0, 0.0)),
        right: None,
        turn_rate: None,
    };
    let (_, result) = try_handle(&mut ins, &event(10_000, SensorSample::Odometry(without_noise)));
    assert!(matches!(result, Err(NavError::Invalid { .. })), "{result:?}");
    assert_eq!(ins.state(), before);
}
