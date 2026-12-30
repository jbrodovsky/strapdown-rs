use std::vec::Vec;

use nalgebra::Matrix3;
use uom::si::acceleration::meter_per_second_squared;
use uom::si::angular_velocity::radian_per_second;
use uom::si::f64::Pressure;
use uom::si::length;

use super::*;
use crate::{BaroSample, LatitudeLongitude, MeasurementKind, Outcome, Rot, SpareImuSample, StateBlock};

const STEP: Micros = Micros(4_000);
/// The NIS of a reading that the estimator of one IMU doesn't fit.
const MISFIT: f64 = 9.0;

/// An estimator that stays where it is, and whose measurements have a NIS given by the test.
#[derive(Clone, Debug)]
struct Scripted {
    solution: NavSolution,
    nis: f64,
}

impl Estimator for Scripted {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        match event.sample {
            SensorSample::Imu(sample) => {
                let start = event.measured_at.since(sample.interval);
                if start != Some(self.solution.time) {
                    return Err(NavError::TimeMismatch {
                        expected: self.solution.time,
                        found: start.unwrap_or_default(),
                    });
                }
                self.solution.time = event.measured_at;
            }
            SensorSample::ImuGap { until } => self.solution.time = until,
            _ => report(MeasurementReport {
                measured_at: event.measured_at,
                kind: MeasurementKind::BaroHeight,
                nis: Some(self.nis),
                degrees_of_freedom: 1,
                outcome: Outcome::Accepted,
            }),
        }
        Ok(())
    }

    fn solution(&self) -> NavSolution {
        self.solution
    }
}

/// An estimator that is `east` metres off.
fn scripted(east: f64) -> Scripted {
    let place = Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(45.0),
            longitude: Angle::new::<angle::degree>(10.0),
        },
        Length::default(),
    )
    .unwrap();
    let off = Vec3::north_east_down::<length::meter>(0.0, east, 0.0);
    Scripted {
        solution: NavSolution {
            time: Micros(0),
            position: place.to_ecef() + place.ned_to_ecef() * off,
            velocity: Vec3::zeros(),
            attitude: place.ned_to_ecef() * Rot::level_north(),
            accel_bias: Vec3::zeros(),
            gyro_bias: Vec3::zeros(),
            position_covariance: Covariance::from_si(Matrix3::identity()),
            velocity_covariance: Covariance::from_si(Matrix3::identity()),
            attitude_covariance: Covariance::from_si(Matrix3::identity()),
        },
        nis: 0.0,
    }
}

/// Three IMUs, whose estimators are 0, 1 and 2 m off to the east.
fn three() -> RedundantIns<Scripted, 2> {
    let spares = [scripted(1.0), scripted(2.0)];
    RedundantIns::new(scripted(0.0), spares, RedundancyConfig::default()).unwrap()
}

fn two() -> RedundantIns<Scripted, 1> {
    RedundantIns::new(scripted(0.0), [scripted(1.0)], RedundancyConfig::default()).unwrap()
}

/// A sample of a vehicle at rest whose gyroscope is off by `turn_rate`, in rad/s about its x axis.
fn sample(imu: u8, end: Micros, turn_rate: f64) -> SensorEvent {
    let time = STEP.as_time();
    let rate = Vec3::imu_axes::<radian_per_second>(turn_rate, 0.0, 0.0);
    let force = Vec3::imu_axes::<meter_per_second_squared>(0.0, 0.0, -9.81);
    let increment = ImuIncrement {
        angle: rate * time,
        velocity: force * time,
        interval: STEP,
    };
    let sample = if imu == 0 {
        SensorSample::Imu(increment)
    } else {
        SensorSample::SpareImu(SpareImuSample {
            imu: ImuId(imu),
            increment,
        })
    };
    SensorEvent {
        measured_at: end,
        available_at: end,
        sample,
    }
}

/// Runs steps `from` to `to`. `turn_rate` gives what the gyroscope of an IMU is off, or `None` if the IMU sends nothing.
fn run<const SPARES: usize>(
    ins: &mut RedundantIns<Scripted, SPARES>,
    steps: core::ops::Range<u64>,
    turn_rate: impl Fn(u8) -> Option<f64>,
) {
    for step in steps {
        let end = Micros(STEP.0.saturating_mul(step.saturating_add(1)));
        for imu in 0..=u8::try_from(SPARES).unwrap() {
            if let Some(rate) = turn_rate(imu) {
                ins.handle(&sample(imu, end, rate), &mut |_| {}).unwrap();
            }
        }
        let _ = ins.advance(end);
    }
}

/// A measurement that isn't of an IMU.
fn reading(at: Micros) -> SensorEvent {
    SensorEvent {
        measured_at: at,
        available_at: at,
        sample: SensorSample::Baro(BaroSample {
            pressure: Pressure::default(),
            sigma: Pressure::default(),
        }),
    }
}

/// How far `solution` is to the east of the first estimator, in metres.
fn east(solution: &NavSolution) -> f64 {
    let start = scripted(0.0).solution.position;
    let to_ned = Geodetic::from_ecef(&start).unwrap().ned_to_ecef().inverse();
    (to_ned * (solution.position - start)).get::<length::meter>().y
}

#[test]
fn healthy_imus_never_switch() {
    let mut ins = three();
    run(&mut ins, 0..1_000, |_| Some(0.0));
    assert_eq!((ins.selected(), ins.switches(), ins.working()), (ImuId::FIRST, 0, 3));
}

#[test]
fn another_takes_over_from_a_silent_imu() {
    let mut ins = three();
    run(&mut ins, 0..100, |_| Some(0.0));
    let is_there = |imu| (imu != 0).then_some(0.0);
    // 20 ms are five steps.
    run(&mut ins, 100..105, is_there);
    assert_eq!(ins.selected(), ImuId::FIRST);
    run(&mut ins, 105..106, is_there);
    assert_ne!(ins.selected(), ImuId::FIRST);
    assert_eq!(ins.trouble(ImuId::FIRST), Some(ImuTrouble::Silent));
    assert_eq!((ins.switches(), ins.working()), (1, 2));
}

#[test]
fn another_takes_over_from_an_imu_that_disagrees() {
    let mut ins = three();
    run(&mut ins, 0..100, |_| Some(0.0));
    // 3 degrees take 52 ms at 1 rad/s.
    run(&mut ins, 100..112, |imu| Some(if imu == 0 { 1.0 } else { 0.0 }));
    assert_eq!(ins.selected(), ImuId::FIRST);
    run(&mut ins, 112..115, |imu| Some(if imu == 0 { 1.0 } else { 0.0 }));
    assert_ne!(ins.selected(), ImuId::FIRST);
    assert_eq!(ins.trouble(ImuId::FIRST), Some(ImuTrouble::Disagrees));
}

#[test]
fn a_spare_imu_that_disagrees_changes_nothing() {
    let mut ins = three();
    run(&mut ins, 0..200, |imu| Some(if imu == 2 { 1.0 } else { 0.0 }));
    assert_eq!(ins.trouble(ImuId(2)), Some(ImuTrouble::Disagrees));
    assert_eq!((ins.selected(), ins.switches()), (ImuId::FIRST, 0));
}

/// The trouble with the last of three healthy IMUs in a roll. It is mounted a quarter turn around, and `to_body` turns its
/// samples.
fn trouble_in_a_roll(to_body: Rot<Body, Body>) -> Option<ImuTrouble> {
    let quarter_turn = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), core::f64::consts::FRAC_PI_2);
    let to_its_axes = Rot::<Body, Body>::from_raw(quarter_turn.inverse());
    let mut ins = three();
    for step in 1..=250 {
        let end = Micros(STEP.0.saturating_mul(step));
        for imu in 0..=2 {
            let mut event = sample(imu, end, 0.5);
            if let SensorSample::SpareImu(spare) = &mut event.sample
                && spare.imu == ImuId(2)
            {
                spare.increment.angle = to_body * (to_its_axes * spare.increment.angle);
                spare.increment.velocity = to_body * (to_its_axes * spare.increment.velocity);
            }
            ins.handle(&event, &mut |_| {}).unwrap();
        }
    }
    ins.trouble(ImuId(2))
}

#[test]
fn the_samples_of_an_imu_have_to_be_along_the_axes_of_the_body() {
    let quarter_turn = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), core::f64::consts::FRAC_PI_2);
    assert_eq!(trouble_in_a_roll(Rot::from_raw(quarter_turn)), None);
    let as_it_is = Rot::from_raw(UnitQuaternion::identity());
    assert_eq!(trouble_in_a_roll(as_it_is), Some(ImuTrouble::Disagrees));
}

#[test]
fn an_imu_is_believed_again_after_its_probation() {
    let mut ins = three();
    run(&mut ins, 0..100, |imu| (imu != 0).then_some(0.0));
    // It's silent until the sample of step 100, and 10 s are 2500 steps.
    run(&mut ins, 100..2_500, |_| Some(0.0));
    assert_eq!(ins.working(), 2);
    run(&mut ins, 2_500..2_700, |_| Some(0.0));
    assert_eq!(ins.working(), 3);
    assert_eq!(ins.switches(), 1, "it doesn't switch back without a reason");
}

#[test]
fn two_imus_that_disagree_are_told_apart_by_the_measurements() {
    let mut ins = two();
    run(&mut ins, 0..100, |imu| Some(if imu == 0 { 1.0 } else { 0.0 }));
    assert_eq!((ins.selected(), ins.working()), (ImuId::FIRST, 2));
    ins.first.estimator.nis = MISFIT;
    ins.handle(&reading(Micros(400_000)), &mut |_| {}).unwrap();
    assert_eq!(ins.selected(), ImuId(1));
}

#[test]
fn a_far_worse_fit_is_a_reason_to_switch() {
    let mut ins = three();
    ins.first.estimator.nis = MISFIT;
    run(&mut ins, 0..1, |_| Some(0.0));
    // Each adds 4.5, and it takes 20.
    for _ in 0..4 {
        ins.handle(&reading(STEP), &mut |_| {}).unwrap();
    }
    assert_eq!(ins.selected(), ImuId::FIRST);
    ins.handle(&reading(STEP), &mut |_| {}).unwrap();
    assert_ne!(ins.selected(), ImuId::FIRST);
}

#[test]
fn a_single_wrong_measurement_is_no_reason() {
    let mut ins = three();
    ins.first.estimator.nis = f64::NAN;
    ins.handle(&reading(Micros(0)), &mut |_| {}).unwrap();
    assert_eq!(ins.switches(), 0);
}

#[test]
fn the_solution_does_not_jump_on_a_switch() {
    let mut ins = three();
    run(&mut ins, 0..100, |_| Some(0.0));
    let is_there = |imu| (imu == 2).then_some(0.0);
    let mut last = ins.solution();
    for step in 100..2_600 {
        run(&mut ins, step..step + 1, is_there);
        let now = ins.solution();
        assert!(now.time >= last.time);
        assert!(
            (east(&now) - east(&last)).abs() < 0.01,
            "{} m",
            east(&now) - east(&last)
        );
        last = now;
    }
    assert_eq!(ins.selected(), ImuId(2));
    assert!((east(&last) - 2.0).abs() < 1e-3, "{} m", east(&last));
}

#[test]
fn the_covariance_includes_what_is_left_of_the_difference() {
    let mut ins = three();
    run(&mut ins, 0..100, |_| Some(0.0));
    run(&mut ins, 100..106, |imu| (imu == 2).then_some(0.0));
    let covariance = ins.solution().position_covariance;
    let east_variance = covariance.si()[(1, 1)];
    assert!((east_variance - 5.0).abs() < 0.1, "{east_variance} m^2");
}

#[test]
fn only_the_selected_estimator_reports() {
    let mut ins = three();
    let mut reports = Vec::new();
    ins.handle(&reading(Micros(0)), &mut |report| reports.push(report))
        .unwrap();
    assert_eq!(reports.len(), 1);
}

#[test]
fn a_hole_in_the_samples_is_bridged() {
    let mut ins = three();
    run(&mut ins, 0..100, |_| Some(0.0));
    run(&mut ins, 100..103, |imu| (imu != 0).then_some(0.0));
    run(&mut ins, 103..200, |_| Some(0.0));
    assert_eq!(ins.estimator(ImuId::FIRST).unwrap().solution().time, Micros(800_000));
    assert_eq!((ins.switches(), ins.working()), (0, 3));
}

#[test]
fn without_any_imu_there_is_no_motion() {
    let mut ins = three();
    run(&mut ins, 0..100, |_| Some(0.0));
    let error = ins.advance(Micros(500_000)).unwrap_err();
    assert!(matches!(error, NavError::NoMotion { .. }), "{error}");
}

#[test]
fn one_that_sends_again_is_better_than_nothing() {
    let mut ins = three();
    run(&mut ins, 0..100, |_| Some(0.0));
    run(&mut ins, 100..200, |_| None);
    assert_eq!(ins.working(), 0);
    run(&mut ins, 200..202, |imu| (imu == 1).then_some(0.0));
    assert_eq!((ins.selected(), ins.trouble(ImuId(1))), (ImuId(1), None));
}

#[test]
fn an_unknown_imu_is_refused() {
    let mut ins = three();
    for imu in [3, 200] {
        assert!(ins.handle(&sample(imu, STEP, 0.0), &mut |_| {}).is_err());
    }
    assert!(ins.trouble(ImuId(3)).is_none() && ins.estimator(ImuId(3)).is_none());
}

#[test]
fn bad_settings_are_refused() {
    let usual = RedundancyConfig::default();
    let bad = [
        RedundancyConfig {
            angle_limit: Angle::default(),
            ..usual
        },
        RedundancyConfig {
            velocity_limit: Velocity::new::<velocity::meter_per_second>(f64::NAN),
            ..usual
        },
        RedundancyConfig {
            memory: Micros(0),
            ..usual
        },
    ];
    for config in bad {
        assert!(RedundantIns::new(scripted(0.0), [scripted(0.0)], config).is_err());
    }
}

#[test]
fn the_starts_may_be_one_sample_apart() {
    let config = RedundancyConfig::default();
    let starting_at = |time: Micros| {
        let mut one = scripted(0.0);
        one.solution.time = time;
        one
    };
    let ins = RedundantIns::new(starting_at(STEP), [starting_at(Micros(0))], config).unwrap();
    assert_eq!(ins.solution().time, STEP);
    let later = Micros(config.longest_silence.0 + 1);
    for (first, spare) in [(later, Micros(0)), (Micros(0), later)] {
        let refused = RedundantIns::new(starting_at(first), [starting_at(spare)], config);
        assert_eq!(
            refused.err(),
            Some(NavError::TimeMismatch {
                expected: later,
                found: Micros(0)
            })
        );
    }
}

#[test]
fn the_rate_is_that_of_the_selected_imu() {
    let mut ins = three();
    run(&mut ins, 0..1, |_| Some(0.5));
    let rate = ins.rate().unwrap().si().x;
    assert!((rate - 0.5).abs() < 1e-3, "{rate} rad/s");
    assert!(ins.goes_by_imu());
}

#[test]
fn the_median_goes_by_component() {
    let vectors = [[1.0, 5.0, 2.0], [2.0, 4.0, 2.0], [9.0, 0.0, 2.0]].map(Vector3::from);
    assert_eq!(median(&vectors.into_iter(), 3), Vector3::new(2.0, 4.0, 2.0));
    assert_eq!(median(&vectors.into_iter().take(2), 2), Vector3::new(1.5, 4.5, 2.0));
    assert_eq!(median(&vectors.into_iter().take(0), 0), Vector3::zeros());
}

#[test]
fn each_imu_has_the_states_of_its_filter() {
    let layout = NavState15::<f64>::layout();
    let ins = three();
    assert_eq!(ins.states(layout).count(), 3 * 15);
    let (imu, state) = ins.states(layout).nth(15 + 12).unwrap();
    assert_eq!((imu, state.index, state.block), (ImuId(1), 12, StateBlock::GyroBias));
}
