//! How an [`Ins`](super::Ins) gets across a gap in the IMU data.

use std::vec;
use std::vec::Vec;

use estimate::FilterError;
use estimate::manifold::Manifold;
use nalgebra::Matrix3;
use uom::si::length;

use super::tests::{
    EkfIns, STEP, Unreliable, assert_refused, both, config, event, fix, gap, gnss, handle_all, imu, ins_with, mismatch,
    moving, snapshot, summary, try_handle,
};
use super::{Ins, InsConfig};
use crate::{Covariance, Estimator, FixVelocity, GnssFix, Micros, NavError, Outcome, SensorEvent, SensorSample};

/// The same motion over the 10 ms up to `end`, whatever that is.
fn turning(end: u64) -> SensorEvent {
    event(end, SensorSample::Imu(moving(0)))
}

/// An INS after 10 ms of [`turning`].
fn after_a_sample() -> EkfIns {
    let mut ins = ins_with(config());
    handle_all(&mut ins, &[turning(10_000)]);
    ins
}

/// The largest difference between the states of two INSs, in SI units.
fn difference(one: &EkfIns, other: &EkfIns) -> f64 {
    assert_eq!(one.filter_time(), other.filter_time());
    one.state().boxminus(&other.state()).amax()
}

/// If the motion stays the same, a gap changes nothing but the uncertainty.
#[test]
fn a_gap_is_filled_with_the_motion_around_it() {
    let with_every_sample = |ins: &EkfIns, start: u64| {
        let mut ins = ins.clone();
        let ends = (1..=11).map(|index| start + index * STEP.0);
        handle_all(&mut ins, &ends.map(turning).collect::<Vec<_>>());
        ins
    };
    // Also if the data begin with a gap. Then the sample after it stands for the one before it too.
    for start in [10_000, 0] {
        let ins = if start == 0 {
            ins_with(config())
        } else {
            after_a_sample()
        };
        let with_every_sample = with_every_sample(&ins, start);
        let mut bridged = ins;
        handle_all(&mut bridged, &[gap(start, start + 100_000), turning(start + 110_000)]);

        assert!(difference(&bridged, &with_every_sample) < 1e-7);
        for state in 0..9 {
            let [bridged, sure] = [&bridged, &with_every_sample].map(|ins| ins.covariance()[(state, state)]);
            assert!(bridged > sure, "state {state}: {bridged:e} and {sure:e}");
        }
    }
}

/// A fix that is so bad that it says nothing.
fn useless_fix(at: u64) -> SensorEvent {
    let fix = GnssFix {
        position_covariance: Covariance::from_standard_deviations::<length::kilometer>([1e6; 3]),
        velocity: FixVelocity::None,
        ..fix(0.0)
    };
    event(at, SensorSample::Gnss(fix))
}

/// A measurement splits the gap. The doubt about the motion in the two parts must be that about the whole.
#[test]
fn the_parts_of_a_gap_add_up_to_the_whole() {
    let across = |fixes: &[SensorEvent]| {
        let mut ins = after_a_sample();
        handle_all(&mut ins, &[gap(10_000, 110_000)]);
        handle_all(&mut ins, fixes);
        handle_all(&mut ins, &[event(120_000, SensorSample::Imu(moving(3)))]);
        ins
    };
    let whole = across(&[]);
    for places in [&[60_000][..], &[13_000], &[17_000, 60_000, 104_000]] {
        let fixes: Vec<_> = places.iter().copied().map(useless_fix).collect();
        let parts = across(&fixes);
        // A split sample takes the position 0.02 mm elsewhere, as it does outside a gap.
        assert!(difference(&parts, &whole) < 1e-4);
        for block in [0, 3, 6] {
            let [parts, whole]: [Matrix3<f64>; 2] =
                [&parts, &whole].map(|ins| ins.covariance().fixed_view::<3, 3>(block, block).into());
            let error = (parts - whole).amax() / whole.amax();
            assert!(error < 1e-3, "block {block}, split at {places:?}: {error:e}");
        }
    }
}

/// The filter may be behind the newest sample when a gap begins. That motion was measured, and so no doubt about the gap
/// belongs to it.
#[test]
fn what_was_measured_before_a_gap_is_not_doubted() {
    let across = |before_the_gap: &[SensorEvent]| {
        let mut ins = ins_with(InsConfig {
            filter_interval: Micros(20_000),
            ..config()
        });
        handle_all(&mut ins, before_the_gap);
        handle_all(&mut ins, &[gap(10_000, 110_000), turning(120_000)]);
        ins
    };
    // The fix takes the filter to the beginning of the gap, and says nothing else.
    let [behind, up_to_date] = [&[turning(10_000)][..], &[turning(10_000), useless_fix(10_000)]].map(across);
    assert!((behind.covariance() - up_to_date.covariance()).amax() < 1e-12);
}

/// The vehicle turns before the gaps and not after them. So this shows too that a gap that grows still knows the sample
/// before it.
#[test]
fn a_gap_after_a_gap_is_one_long_gap() {
    let across = |gaps: &[SensorEvent]| {
        let mut ins = after_a_sample();
        handle_all(&mut ins, gaps);
        handle_all(&mut ins, &[imu(120_000)]);
        snapshot(&ins)
    };
    assert_eq!(
        across(&[gap(10_000, 40_000), gap(40_000, 110_000)]),
        across(&[gap(10_000, 110_000)])
    );
}

#[test]
fn fixes_in_a_gap_wait_for_the_sample_after_it() {
    let mut ins = ins_with(config());
    // One is before the gap opens and one after, one is at its very end, and one is later than that.
    let events = [
        imu(10_000),
        gnss(400_000),
        gap(10_000, 500_000),
        gnss(507_000),
        gnss(500_000),
        gnss(200_000),
    ];
    assert_eq!(handle_all(&mut ins, &events), []);
    // Until then, the solution stays where the gap begins.
    assert_eq!(ins.solution().time, Micros(10_000));

    let reports = handle_all(&mut ins, &[imu(510_000)]);
    let times = [200_000, 400_000, 500_000, 507_000];
    let expected: Vec<_> = times.iter().flat_map(|at| both(*at, Outcome::Accepted)).collect();
    assert_eq!(summary(&reports), expected);
    assert_eq!(ins.solution().time, Micros(510_000));
}

#[test]
fn a_gap_follows_on_from_what_came_before() {
    let mut ins = ins_with(config());
    handle_all(&mut ins, &[imu(10_000)]);
    for until in [10_000, 5_000] {
        let error = NavError::Invalid { what: "imu gap" };
        assert_refused(&mut ins, &gap(10_000, until), error);
    }
    assert_refused(&mut ins, &gap(20_000, 90_000), mismatch(10_000, 20_000));
    assert_refused(&mut ins, &gap(5_000, 90_000), mismatch(10_000, 5_000));
    handle_all(&mut ins, &[gap(10_000, 1_000_000)]);
    // While a gap is open, what comes next must start at its end.
    assert_refused(&mut ins, &gap(500_000, 2_000_000), mismatch(1_000_000, 500_000));
    assert_refused(&mut ins, &imu(20_000), mismatch(1_010_000, 20_000));
    handle_all(&mut ins, &[gap(1_000_000, 2_000_000), imu(2_010_000)]);
    assert_eq!(ins.solution().time, Micros(2_010_000));
}

/// A prediction can fail at a fix in the gap, at the end of a made-up sample or at the end of the gap. The error is
/// returned, and what is missing is tried again: at once if the gap goes on, or else with the next sample.
#[test]
fn a_failed_prediction_in_a_gap_is_tried_again() {
    let error = FilterError::NotPositiveDefinite;
    // How many predictions succeed before how many fail, where the gap ends, what becomes of the fix, and how far the
    // filter gets.
    let cases = [
        ([5, 1], 110_000, Outcome::Unused, 60_000),
        ([6, 1], 110_000, Outcome::Accepted, 120_000),
        ([9, 2], 110_000, Outcome::Accepted, 100_000),
        // The last sample is too short for a prediction of its own.
        ([9, 1], 104_000, Outcome::Accepted, 100_000),
    ];
    for ([succeed, fail], gap_end, fix_is, reached) in cases {
        let predictions = [vec![None; succeed], vec![Some(error); fail]].concat();
        let resume = event(gap_end + STEP.0, SensorSample::Imu(moving(3)));
        let [mut ins, mut without_failure] = [(); 2].map(|()| {
            let mut ins = Unreliable::ins(&[]);
            handle_all(&mut ins, &[turning(10_000), gap(10_000, gap_end), useless_fix(65_000)]);
            ins
        });
        ins.history.filter_mut().prediction_errors.extend(&predictions);

        let (reports, result) = try_handle(&mut ins, &resume);
        assert_eq!(result, Err(NavError::Filter(error)), "{predictions:?}");
        let outcomes: Vec<_> = reports.iter().map(|report| report.outcome).collect();
        assert_eq!(outcomes, [fix_is], "{predictions:?}");
        assert_eq!(ins.filter_time(), Micros(reached), "{predictions:?}");

        // Then the filter doubts the gap as much as if nothing had failed. It isn't quite the same, because the attitude
        // with which it takes gravity off the specific force is the one that it goes on from.
        if ins.filter_time() < resume.measured_at {
            handle_all(&mut ins, &[resume]);
        }
        handle_all(&mut without_failure, &[resume]);
        assert_eq!(ins.filter_time(), without_failure.filter_time());
        let [doubt, expected] = [&ins, &without_failure].map(Ins::covariance);
        for state in 0..9 {
            let (doubt, expected) = (doubt[(state, state)], expected[(state, state)]);
            assert!(
                (doubt / expected - 1.0).abs() < 0.05,
                "{predictions:?}, state {state}: {doubt:e} and {expected:e}"
            );
        }
    }
}

/// However long the gap is, so that the filter is done with it before the next sample comes.
#[test]
fn a_gap_costs_at_most_ten_predictions_and_one_for_each_measurement() {
    let hour = 3_600_000_000;
    let fixes = [3, 1_000_000_000, 1_000_000_007, 3_599_999_999].map(useless_fix);
    for (fixes, most) in [(&fixes[..0], 10), (&fixes, 14)] {
        let mut ins = Unreliable::ins(&[]);
        handle_all(&mut ins, &[gap(0, hour)]);
        handle_all(&mut ins, fixes);
        // The filter takes one from here for each prediction.
        ins.history.filter_mut().prediction_errors.extend([None; 100]);
        handle_all(&mut ins, &[event(hour + STEP.0, SensorSample::Imu(moving(0)))]);
        assert_eq!(ins.filter_time(), Micros(hour + STEP.0));
        // One more is that of the sample after the gap.
        assert_eq!(100 - ins.history.filter_mut().prediction_errors.len(), most + 1);
    }
}
