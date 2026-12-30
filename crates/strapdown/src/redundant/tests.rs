use std::vec::Vec;

use nalgebra::Matrix3;
use uom::si::acceleration::meter_per_second_squared;
use uom::si::angular_velocity::radian_per_second;
use uom::si::f64::Pressure;
use uom::si::length;

use super::*;
use crate::{
    BaroSample, FixVelocity, GnssFix, LatitudeLongitude, MeasurementKind, Outcome, Rot, SpareImuSample, StateBlock,
};

const STEP: Micros = Micros(4_000);
/// The NIS of a reading that the estimator of one IMU doesn't fit.
const MISFIT: f64 = 9.0;

/// An estimator that stays where it is, and whose measurements have a NIS given by the test.
#[derive(Clone, Debug)]
struct Scripted {
    solution: NavSolution,
    nis: f64,
    /// Its own time when it got each measurement that isn't of an IMU, and the time of that measurement.
    heard: Vec<(Micros, Micros)>,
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
            _ => {
                self.heard.push((self.solution.time, event.measured_at));
                report(MeasurementReport {
                    measured_at: event.measured_at,
                    kind: MeasurementKind::BaroHeight,
                    nis: Some(self.nis),
                    degrees_of_freedom: 1,
                    outcome: Outcome::Accepted,
                });
            }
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
        heard: Vec::new(),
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

/// Three IMUs, of which the second estimator runs one step behind and the third one two.
fn three_that_spread() -> RedundantIns<Scripted, 2> {
    let config = RedundancyConfig {
        spread_fixes: true,
        ..RedundancyConfig::default()
    };
    RedundantIns::new(scripted(0.0), [scripted(1.0), scripted(2.0)], config).unwrap()
}

fn fix(at: Micros) -> SensorEvent {
    SensorEvent {
        measured_at: at,
        available_at: at,
        sample: SensorSample::Gnss(GnssFix {
            position: scripted(0.0).solution.position,
            position_covariance: Covariance::from_si(Matrix3::identity()),
            has_height: true,
            velocity: FixVelocity::None,
        }),
    }
}

/// What each estimator has heard so far.
fn heard<const SPARES: usize>(ins: &RedundantIns<Scripted, SPARES>) -> Vec<Vec<(Micros, Micros)>> {
    ins.lanes().map(|(_, lane)| lane.estimator.heard.clone()).collect()
}

/// The end of the step with this number, of which the first is 1.
const fn end_of(step: u64) -> Micros {
    Micros(STEP.0.saturating_mul(step))
}

/// A second of samples, with a fix at 5 Hz and a reading at 25 Hz.
fn fly_a_second(ins: &mut RedundantIns<Scripted, 2>) {
    for step in 0..250_u64 {
        let next = step.saturating_add(1);
        run(ins, step..next, |_| Some(0.0));
        if step.is_multiple_of(50) {
            ins.handle(&fix(end_of(next)), &mut |_| {}).unwrap();
        }
        if step.is_multiple_of(10) {
            ins.handle(&reading(end_of(next)), &mut |_| {}).unwrap();
        }
    }
    ins.finish(&mut |_| {}).unwrap();
}

/// The number of the step that each estimator has taken in last.
fn steps_taken_in(ins: &RedundantIns<Scripted, 2>) -> Vec<u64> {
    let times = ins.lanes().map(|(_, lane)| lane.estimator.solution.time.0);
    times.map(|time| time.checked_div(STEP.0).unwrap()).collect()
}

#[test]
fn a_fix_is_taken_in_by_one_estimator_in_each_step() {
    let mut ins = three_that_spread();
    run(&mut ins, 0..1, |_| Some(0.0));
    ins.handle(&fix(STEP), &mut |_| {}).unwrap();
    let counts = |ins: &RedundantIns<Scripted, 2>| heard(ins).iter().map(Vec::len).collect::<Vec<_>>();
    assert_eq!(counts(&ins), [1, 0, 0]);
    run(&mut ins, 1..2, |_| Some(0.0));
    assert_eq!(counts(&ins), [1, 0, 0]);
    run(&mut ins, 2..3, |_| Some(0.0));
    assert_eq!(counts(&ins), [1, 1, 0]);
    run(&mut ins, 3..4, |_| Some(0.0));
    assert_eq!(counts(&ins), [1, 1, 1]);
    // Each got it before the samples that came after it.
    assert_eq!(heard(&ins), [[(STEP, STEP)], [(STEP, STEP)], [(STEP, STEP)]]);
    assert_eq!(steps_taken_in(&ins), [4, 3, 2]);
}

/// A loop may read its receiver before its IMUs. The samples of the turn in which the fix came then come after it.
#[test]
fn a_fix_that_comes_before_the_samples_of_its_turn_is_spread_too() {
    let mut ins = three_that_spread();
    run(&mut ins, 0..5, |_| Some(0.0));
    ins.handle(&fix(end_of(5)), &mut |_| {}).unwrap();
    let counts = |ins: &RedundantIns<Scripted, 2>| heard(ins).iter().map(Vec::len).collect::<Vec<_>>();
    run(&mut ins, 5..6, |_| Some(0.0));
    assert_eq!(counts(&ins), [1, 0, 0]);
    run(&mut ins, 6..7, |_| Some(0.0));
    assert_eq!(counts(&ins), [1, 1, 0]);
    run(&mut ins, 7..8, |_| Some(0.0));
    assert_eq!(counts(&ins), [1, 1, 1]);
}

#[test]
fn two_estimators_never_take_in_a_fix_in_the_same_turn() {
    let turns_with_the_fix = |fix_first: bool| {
        let mut ins = two();
        ins.config.spread_fixes = true;
        run(&mut ins, 0..5, |_| Some(0.0));
        if fix_first {
            ins.handle(&fix(end_of(5)), &mut |_| {}).unwrap();
        }
        let mut turns = Vec::new();
        for step in 5..9_u64 {
            let before: Vec<usize> = heard(&ins).iter().map(Vec::len).collect();
            run(&mut ins, step..step.saturating_add(1), |_| Some(0.0));
            if !fix_first && step == 5 {
                ins.handle(&fix(end_of(6)), &mut |_| {}).unwrap();
            }
            let after: Vec<usize> = heard(&ins).iter().map(Vec::len).collect();
            turns.push(
                after
                    .iter()
                    .zip(&before)
                    .filter(|(after, before)| after > before)
                    .count(),
            );
        }
        turns
    };
    // With the fix first, the selected one took it in before these turns.
    assert_eq!(turns_with_the_fix(true), [0, 1, 0, 0]);
    assert_eq!(turns_with_the_fix(false), [1, 0, 1, 0]);
}

#[test]
fn without_the_setting_all_take_in_a_fix_at_once() {
    let mut ins = three();
    run(&mut ins, 0..1, |_| Some(0.0));
    ins.handle(&fix(STEP), &mut |_| {}).unwrap();
    assert_eq!(heard(&ins), [[(STEP, STEP)], [(STEP, STEP)], [(STEP, STEP)]]);
}

#[test]
fn each_estimator_gets_the_same_events_in_the_same_order_as_without_spreading() {
    let (mut spread, mut at_once) = (three_that_spread(), three());
    fly_a_second(&mut spread);
    fly_a_second(&mut at_once);
    assert_eq!(heard(&spread), heard(&at_once));
    assert_eq!(heard(&spread)[2].len(), 30);
    for imu in 0..3 {
        let end = |ins: &RedundantIns<Scripted, 2>| ins.estimator(ImuId(imu)).unwrap().solution().time;
        assert_eq!(end(&spread), end(&at_once));
    }
}

#[test]
fn what_comes_after_a_fix_waits_behind_it() {
    let mut ins = three_that_spread();
    run(&mut ins, 0..1, |_| Some(0.0));
    ins.handle(&fix(STEP), &mut |_| {}).unwrap();
    ins.handle(&reading(STEP), &mut |_| {}).unwrap();
    assert_eq!(heard(&ins)[0].len(), 2);
    assert_eq!(heard(&ins)[1].len(), 0);
    run(&mut ins, 1..4, |_| Some(0.0));
    assert_eq!(heard(&ins)[2], [(STEP, STEP), (STEP, STEP)]);
}

#[test]
fn an_estimator_that_takes_over_catches_up() {
    let mut ins = three_that_spread();
    run(&mut ins, 0..10, |_| Some(0.0));
    ins.handle(&fix(end_of(10)), &mut |_| {}).unwrap();
    assert_eq!(ins.estimator(ImuId(1)).unwrap().solution().time, end_of(9));
    // The first IMU says nothing more, while the fix still waits for the other two estimators.
    run(&mut ins, 10..20, |imu| (imu != 0).then_some(0.0));
    assert_eq!((ins.selected(), ins.trouble(ImuId(2))), (ImuId(1), None));
    assert_eq!(ins.solution().time, end_of(20));
    assert_eq!(steps_taken_in(&ins), [10, 20, 18]);
    let at_the_fix = (end_of(10), end_of(10));
    assert_eq!(heard(&ins)[1..], [[at_the_fix], [at_the_fix]]);
}

#[test]
fn the_solution_is_carried_on_until_then() {
    let mut ins = three_that_spread();
    run(&mut ins, 0..10, |_| Some(0.0));
    // The third estimator is two samples behind when it has to take over.
    ins.switch_to(ImuId(2));
    assert_eq!(ins.estimator(ImuId(2)).unwrap().solution().time, end_of(8));
    assert_eq!(ins.solution().time, end_of(10));
}

#[test]
fn an_estimator_that_waits_is_not_silent() {
    let config = RedundancyConfig {
        spread_fixes: true,
        longest_silence: STEP,
        ..RedundancyConfig::default()
    };
    let mut ins = RedundantIns::new(scripted(0.0), [scripted(1.0), scripted(2.0)], config).unwrap();
    run(&mut ins, 0..1, |_| Some(0.0));
    ins.handle(&fix(STEP), &mut |_| {}).unwrap();
    run(&mut ins, 1..4, |_| Some(0.0));
    assert_eq!(ins.working(), 3);
}

#[test]
fn the_fit_is_compared_where_both_have_the_fix() {
    let mut ins = two();
    ins.config.spread_fixes = true;
    run(&mut ins, 0..100, |imu| Some(if imu == 0 { 1.0 } else { 0.0 }));
    // The two contradict each other, so a little is enough to switch. The fix fits the second one just as badly.
    ins.first.estimator.nis = MISFIT;
    ins.spares[0].estimator.nis = MISFIT;
    ins.handle(&fix(Micros(400_000)), &mut |_| {}).unwrap();
    assert_eq!(ins.selected(), ImuId::FIRST);
    run(&mut ins, 100..102, |imu| Some(if imu == 0 { 1.0 } else { 0.0 }));
    assert_eq!((ins.selected(), heard(&ins)[1].len()), (ImuId::FIRST, 1));
}

#[test]
fn with_more_events_than_there_is_room_for_the_oldest_stop_waiting() {
    let mut ins = three_that_spread();
    run(&mut ins, 0..1, |_| Some(0.0));
    ins.handle(&fix(STEP), &mut |_| {}).unwrap();
    // With its sample and the fix, that is all that an estimator has room for.
    for _ in 0..6 {
        ins.handle(&reading(STEP), &mut |_| {}).unwrap();
    }
    let counts = |ins: &RedundantIns<Scripted, 2>| heard(ins).iter().map(Vec::len).collect::<Vec<_>>();
    assert_eq!(counts(&ins), [7, 0, 0]);
    // The next one takes the place of the sample, and the one after it that of the fix.
    ins.handle(&reading(STEP), &mut |_| {}).unwrap();
    assert_eq!(counts(&ins), [8, 0, 0]);
    assert_eq!(steps_taken_in(&ins), [1, 1, 1]);
    ins.handle(&reading(STEP), &mut |_| {}).unwrap();
    assert_eq!(counts(&ins), [9, 1, 1]);
}

#[test]
fn the_end_takes_in_what_still_waits() {
    let mut ins = three_that_spread();
    run(&mut ins, 0..1, |_| Some(0.0));
    ins.handle(&fix(STEP), &mut |_| {}).unwrap();
    ins.finish(&mut |_| {}).unwrap();
    assert_eq!(heard(&ins).iter().map(Vec::len).collect::<Vec<_>>(), [1, 1, 1]);
}

#[test]
fn the_events_that_wait_take_little_room() {
    // The guide says 1.8 kB for each estimator.
    assert_eq!(size_of::<Held>(), 1816);
}

#[test]
fn the_estimators_can_stay_where_they_are() {
    let (mut first, mut second, mut third) = (scripted(0.0), scripted(1.0), scripted(2.0));
    let mut ins = RedundantIns::new(&mut first, [&mut second, &mut third], RedundancyConfig::default()).unwrap();
    assert!(ins.goes_by_imu());
    run_borrowed(&mut ins, 3);
    ins.handle(&reading(end_of(3)), &mut |_| {}).unwrap();
    assert_eq!(ins.solution().time, end_of(3));
    ins.finish(&mut |_| {}).unwrap();
    for estimator in [&first, &second, &third] {
        assert_eq!((estimator.solution.time, estimator.heard.len()), (end_of(3), 1));
    }
}

/// Gives each of three borrowed estimators the samples of this many steps.
fn run_borrowed(ins: &mut RedundantIns<&mut Scripted, 2>, steps: u64) {
    for step in 1..=steps {
        for imu in 0..3 {
            ins.handle(&sample(imu, end_of(step), 0.0), &mut |_| {}).unwrap();
        }
        ins.advance(end_of(step)).unwrap();
    }
}
