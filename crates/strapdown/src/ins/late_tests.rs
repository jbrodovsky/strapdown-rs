//! What an [`Ins`](super::Ins) makes of measurements that come late.

use std::boxed::Box;
use std::vec;
use std::vec::Vec;

use estimate::FilterError;
use estimate::manifold::Manifold;
use uom::si::f64::Length;

use super::tests::{
    EkfIns, Matrix15, State, Unreliable, both, config, event, fix, gap, gnss, handle_all, imu, ins_with, moving,
    summary, try_handle,
};
use super::{Ins, InsConfig, LastingGnssError};
use crate::{Estimator, MeasurementReport, Micros, NavError, Outcome, SensorEvent, SensorSample};

/// The IMU data of `intervals` times 10 ms, in a turn.
fn turning(intervals: core::ops::RangeInclusive<u64>) -> Vec<SensorEvent> {
    let turning = |interval: u64| event(interval.saturating_mul(10_000), SensorSample::Imu(moving(0)));
    intervals.map(turning).collect()
}

/// The reports that `ins` held back.
fn finish(ins: &mut impl Estimator) -> Vec<MeasurementReport> {
    let mut reports = Vec::new();
    ins.finish(&mut |report| reports.push(report)).unwrap();
    reports
}

/// Gives `ins` a fix from the middle of an IMU interval once it has the first `samples`, and then those up to the 20th.
fn with_a_fix_after(ins: &mut impl Estimator, samples: usize) -> Vec<MeasurementReport> {
    let mut events = turning(1..=20);
    events.insert(samples, gnss(44_000));
    let mut reports = handle_all(ins, &events);
    reports.extend(finish(ins));
    reports
}

/// An INS on time after the first `samples`, with the fix that [`with_a_fix_after`] gives.
fn on_time(samples: usize) -> EkfIns {
    let mut ins = ins_with(config());
    let mut events = turning(1..=20);
    events.truncate(samples);
    events.insert(4, gnss(44_000));
    handle_all(&mut ins, &events);
    ins
}

/// Checks that two states and covariances differ by no more than comes from cutting the steps elsewhere: after a fix that
/// is on time, the rest of the IMU sample is joined with the next one.
fn assert_close(one: (&State, &Matrix15), other: (&State, &Matrix15)) {
    let state = one.0.boxminus(other.0).amax();
    let covariance = (one.1 - other.1).amax();
    assert!(state < 1e-5 && covariance < 1e-6, "{state:e} and {covariance:e}");
}

#[test]
fn a_rollback_makes_the_same_of_a_fix_however_late_it_is() {
    let on_time = on_time(20);
    let [first, second] = [6, 15].map(|samples| {
        let mut ins = ins_with(config()).with_rollback::<24>();
        let reports = with_a_fix_after(&mut ins, samples);
        assert_eq!(summary(&reports), both(44_000, Outcome::Accepted), "{samples}");
        ins
    });
    // Every bit is the same.
    assert_eq!(first.solution(), second.solution());
    assert_eq!(first.covariance(), second.covariance());
    assert_close(
        (&first.state(), &first.covariance()),
        (&on_time.state(), &on_time.covariance()),
    );
}

/// The delayed filter stops short of the present, where it is what the other one was.
#[test]
fn a_delayed_filter_is_the_one_on_time_some_steps_ago() {
    let mut ins = ins_with(config()).with_delayed_horizon::<12, 4>().unwrap();
    let reports = with_a_fix_after(&mut ins, 10);
    assert_eq!(summary(&reports), both(44_000, Outcome::Accepted));
    assert_eq!(ins.solution().time, Micros(200_000));
    assert_eq!(ins.filter_time(), Micros(80_000));
    let on_time = on_time(8);
    assert_close(
        (&ins.state(), &ins.covariance()),
        (&on_time.state(), &on_time.covariance()),
    );
}

/// When a fix from 44 ms is reported that comes after 50 ms.
fn reported_at(mut ins: impl Estimator) -> Option<Micros> {
    handle_all(&mut ins, &turning(1..=5));
    assert_eq!(handle_all(&mut ins, &[gnss(44_000)]), []);
    turning(6..=40)
        .into_iter()
        .find(|event| !handle_all(&mut ins, &[*event]).is_empty())
        .map(|event| event.measured_at)
}

#[test]
fn a_report_comes_when_nothing_can_change_it_any_more() {
    for reported_at in [
        reported_at(ins_with(config()).with_rollback::<8>()),
        reported_at(ins_with(config()).with_delayed_horizon::<8, 4>().unwrap()),
    ] {
        let reported_at = reported_at.unwrap();
        assert!(
            (Micros(100_000)..=Micros(140_000)).contains(&reported_at),
            "{reported_at:?}"
        );
    }
}

/// Checks that a fix from before all that is stored changes nothing and is reported at once.
fn assert_too_late(mut ins: impl Estimator + Clone) {
    handle_all(&mut ins, &turning(1..=30));
    let before = ins.solution();
    let reports = handle_all(&mut ins, &[gnss(44_000)]);
    assert_eq!(summary(&reports), both(44_000, Outcome::Unused));
    assert_eq!(ins.solution(), before);
    assert_eq!(finish(&mut ins), []);
}

#[test]
fn a_fix_that_is_too_late_is_unused() {
    assert_too_late(ins_with(config()));
    assert_too_late(ins_with(config()).with_rollback::<10>());
    assert_too_late(ins_with(config()).with_delayed_horizon::<10, 4>().unwrap());
}

#[test]
fn a_fix_without_a_place_to_wait_is_unused() {
    let mut ins = ins_with(config()).with_delayed_horizon::<20, 2>().unwrap();
    handle_all(&mut ins, &turning(1..=10));
    assert_eq!(handle_all(&mut ins, &[gnss(44_000), gnss(54_000)]), []);
    let reports = handle_all(&mut ins, &[gnss(64_000)]);
    assert_eq!(summary(&reports), both(64_000, Outcome::Unused));
    let reports = handle_all(&mut ins, &turning(11..=40));
    let accepted = [44_000, 54_000].map(|at| both(at, Outcome::Accepted));
    assert_eq!(summary(&reports), accepted.concat());
}

/// A fix that is wrong is rejected at its own time, and a good one that comes later but is older is still fused.
#[test]
fn late_fixes_pass_the_gate_in_the_order_of_their_times() {
    let far_off = |at| event(at, SensorSample::Gnss(fix(500.0)));
    let expected = [both(44_000, Outcome::Accepted), both(54_000, Outcome::Rejected)].concat();
    let events = [turning(1..=10), vec![far_off(54_000), gnss(44_000)], turning(11..=30)].concat();
    let check = |mut ins: Box<dyn Estimator>| {
        let mut reports = Vec::new();
        for event in &events {
            ins.handle(event, &mut |report| reports.push(report)).unwrap();
        }
        ins.finish(&mut |report| reports.push(report)).unwrap();
        assert_eq!(summary(&reports), expected);
    };
    check(Box::new(ins_with(config()).with_rollback::<16>()));
    check(Box::new(ins_with(config()).with_delayed_horizon::<16, 4>().unwrap()));
}

/// A fix from inside a gap that is bridged by now is as good as one that waited there.
#[test]
fn a_fix_from_inside_a_gap_can_come_after_it() {
    let before = [turning(1..=5), vec![gap(50_000, 150_000)]].concat();
    let after = turning(16..=20);
    let on_time = [before.clone(), vec![gnss(94_000)], after.clone()].concat();
    let late = [before, after, vec![gnss(94_000)]].concat();
    let [on_time, late] = [on_time, late].map(|events| {
        let mut ins = ins_with(config()).with_rollback::<24>();
        let mut reports = handle_all(&mut ins, &events);
        reports.extend(finish(&mut ins));
        assert_eq!(summary(&reports), both(94_000, Outcome::Accepted));
        ins
    });
    let error = (on_time.solution().position - late.solution().position).si().norm();
    // The bridge splits its steps at a fix that waits, and a rollback splits them afterwards.
    assert!(error < 1e-3, "{error:e}");
}

/// The error comes with the report. The step that made the verdict final is done all the same.
#[test]
fn a_filter_that_refuses_a_late_fix_says_so_once() {
    let failure = [None, Some(FilterError::NonFinite), None];
    let mut ins = Unreliable::ins(&failure).with_delayed_horizon::<8, 4>().unwrap();
    handle_all(&mut ins, &(1..=6).map(|end| imu(end * 10_000)).collect::<Vec<_>>());
    handle_all(&mut ins, &[gnss(40_000)]);
    let mut failures = Vec::new();
    for end in 7..=30 {
        let (reports, result) = try_handle(&mut ins, &imu(end * 10_000));
        assert_eq!(ins.solution().time, Micros(end * 10_000));
        if !reports.is_empty() || result.is_err() {
            failures.push((summary(&reports), result));
        }
    }
    let [position, velocity] = both(40_000, Outcome::Accepted);
    let unused = (velocity.0, velocity.1, Outcome::Unused);
    let error = Err(NavError::from(FilterError::NonFinite));
    assert_eq!(failures, [(vec![position, unused], error)]);
}

/// An error whose report is still held back at the end isn't lost.
#[test]
fn finishing_returns_the_error_of_a_measurement() {
    // A rollback fuses a measurement more than once, and this one fails every time.
    let failures = [Some(FilterError::NonFinite); 8];
    let mut ins = Unreliable::ins(&failures).with_rollback::<8>();
    assert_eq!(handle_all(&mut ins, &[imu(10_000), gnss(10_000), imu(20_000)]), []);
    let mut reports = Vec::new();
    let result = ins.finish(&mut |report| reports.push(report));
    assert_eq!(result, Err(NavError::Filter(FilterError::NonFinite)));
    assert_eq!(summary(&reports), both(10_000, Outcome::Unused));
    assert_eq!(ins.finish(&mut |report| reports.push(report)), Ok(()));
    assert_eq!(reports.len(), 2);
}

/// The step that makes the error of a measurement final can itself fail.
#[test]
fn the_error_of_an_older_measurement_comes_before_that_of_the_step() {
    let (older, newer) = (FilterError::NonFinite, FilterError::Degenerate);
    let mut unreliable = Unreliable::ins(&[Some(older)]);
    // The delayed filter goes from 0 to 10 ms, fuses the fix, and then fails to go on to 20 ms.
    unreliable
        .history
        .filter_mut()
        .prediction_errors
        .extend([None, Some(newer)]);
    let mut ins = unreliable.with_delayed_horizon::<2, 4>().unwrap();
    handle_all(&mut ins, &[imu(10_000), gnss(10_000), imu(20_000)]);
    let (_, fused) = try_handle(&mut ins, &imu(30_000));
    assert_eq!(fused, Err(NavError::Filter(older)));
    let (_, stepped) = try_handle(&mut ins, &imu(40_000));
    assert_eq!(stepped, Err(NavError::Filter(newer)));
}

/// Joining IMU samples and storing steps get along.
#[test]
fn a_late_fix_can_be_from_the_middle_of_joined_samples() {
    let config = InsConfig {
        filter_interval: Micros(30_000),
        ..config()
    };
    let make = || -> EkfIns { Ins::new(super::tests::ekf(), Micros(0), config).unwrap() };
    let mut on_time = make();
    let before = turning(1..=4);
    handle_all(&mut on_time, &[before, vec![gnss(44_000)], turning(5..=20)].concat());
    let mut late = make().with_rollback::<8>();
    handle_all(
        &mut late,
        &[turning(1..=8), vec![gnss(44_000)], turning(9..=20)].concat(),
    );
    assert_eq!(summary(&finish(&mut late)), both(44_000, Outcome::Accepted));
    let error = (on_time.solution().position - late.solution().position).si().norm();
    assert!(error < 1e-3, "{error:e}");
}

/// An INS that takes the lasting errors from the receiver.
fn as_stated() -> EkfIns {
    ins_with(InsConfig {
        lasting_gnss_error: LastingGnssError::AsStated,
        ..config()
    })
}

/// Checks that a fix that the gate rejects leaves the lasting error as it was, to the last bit.
fn assert_a_rejected_fix_states_nothing(mut ins: impl Estimator) {
    for end in (10_000..=20_000_000).step_by(10_000) {
        handle_all(&mut ins, &[imu(end)]);
        if end % 1_000_000 == 0 && end < 20_000_000 {
            handle_all(&mut ins, &[gnss(end)]);
        }
    }
    let before = ins.lasting_position_error();
    assert!(before.iter().all(|deviation| deviation.value > 0.5), "{before:?}");
    let far_off = event(20_000_000, SensorSample::Gnss(fix(500.0)));
    let mut reports = handle_all(&mut ins, &[far_off]);
    let samples: Vec<_> = (20_010_000..=20_400_000).step_by(10_000).map(imu).collect();
    reports.extend(handle_all(&mut ins, &samples));
    reports.extend(finish(&mut ins));
    let position = reports.first().map(|report| report.outcome);
    assert_eq!(position, Some(Outcome::Rejected));
    assert_eq!(ins.lasting_position_error(), before);
}

#[test]
fn a_rejected_fix_leaves_the_lasting_error_alone() {
    assert_a_rejected_fix_states_nothing(as_stated());
    assert_a_rejected_fix_states_nothing(as_stated().with_rollback::<24>());
    assert_a_rejected_fix_states_nothing(as_stated().with_delayed_horizon::<24, 4>().unwrap());
}

/// Checks that a fix from 44 ms says nothing of the lasting error before the filter fuses it.
fn assert_a_waiting_fix_states_nothing(mut ins: impl Estimator, given_after: usize) {
    let nothing = [Length::default(); 3];
    let mut events = turning(1..=30);
    let rest = events.split_off(given_after);
    handle_all(&mut ins, &events);
    handle_all(&mut ins, &[gnss(44_000)]);
    assert_eq!(ins.lasting_position_error(), nothing);
    handle_all(&mut ins, &rest);
    assert_ne!(ins.lasting_position_error(), nothing);
}

#[test]
fn a_waiting_fix_leaves_the_lasting_error_alone() {
    assert_a_waiting_fix_states_nothing(as_stated(), 4);
    assert_a_waiting_fix_states_nothing(as_stated().with_rollback::<24>(), 4);
    assert_a_waiting_fix_states_nothing(as_stated().with_delayed_horizon::<12, 4>().unwrap(), 10);
}

/// A rollback goes back with the lasting error too, so that a fix counts by what the filter knew at its time.
#[test]
fn a_late_fix_states_the_same_lasting_error_as_one_on_time() {
    let [early, late] = [4, 15].map(|samples| {
        let mut ins = as_stated().with_rollback::<24>();
        handle_all(&mut ins, &[gnss(0)]);
        with_a_fix_after(&mut ins, samples);
        ins.lasting_position_error()
    });
    for (one, other) in early.iter().zip(&late) {
        assert!((one.value - other.value).abs() < 1e-5, "{early:?} {late:?}");
    }
}
