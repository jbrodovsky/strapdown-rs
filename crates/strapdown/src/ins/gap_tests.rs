//! How an [`Ins`](super::Ins) gets across a gap in the IMU data.

use std::vec::Vec;

use estimate::FilterError;
use estimate::manifold::Manifold;
use nalgebra::Matrix3;
use uom::si::length;

use super::InsConfig;
use super::tests::{
    EkfIns, STEP, Unreliable, assert_refused, both, config, event, fix, gap, gnss, handle_all, imu, ins_with, mismatch,
    moving, rest, snapshot, summary, try_handle,
};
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
    let with_every_sample = |ins: &EkfIns, from: u64| {
        let mut ins = ins.clone();
        let ends = (from..=120_000).step_by(10_000);
        handle_all(&mut ins, &ends.map(turning).collect::<Vec<_>>());
        ins
    };
    // Also if the data begin with a gap. Then the sample after it stands for the one before it too.
    for (ins, start) in [(after_a_sample(), 10_000), (ins_with(config()), 0)] {
        let with_every_sample = with_every_sample(&ins, start + STEP.0);
        let mut bridged = ins;
        handle_all(&mut bridged, &[gap(start, 110_000), turning(120_000)]);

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

#[test]
fn a_gap_after_a_gap_is_one_long_gap() {
    let across = |gaps: &[SensorEvent]| {
        let mut ins = after_a_sample();
        handle_all(&mut ins, gaps);
        handle_all(&mut ins, &[turning(120_000)]);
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

/// A prediction can fail at a fix in the gap or at the end of the gap. There it is tried a second time at once.
#[test]
fn a_failed_prediction_in_a_gap_is_tried_again() {
    let error = FilterError::NotPositiveDefinite;
    let after_the_gap = [40_000, 50_000].map(|end| event(end, SensorSample::Imu(rest(STEP))));
    let [resume, next] = after_the_gap;
    // What the predictions return, what becomes of the fix, how far the solution gets, and what has to come then.
    let cases = [
        (&[Some(error)][..], Outcome::Unused, 15_000, resume),
        (&[None, Some(error)], Outcome::Accepted, 40_000, next),
        (&[None, Some(error), Some(error)], Outcome::Accepted, 30_000, resume),
    ];
    for (predictions, fix_is, reached, then) in cases {
        let mut ins = Unreliable::ins(&[]);
        handle_all(&mut ins, &[imu(10_000), gap(10_000, 30_000), gnss(15_000)]);
        ins.filter.prediction_errors.extend(predictions);

        let (reports, result) = try_handle(&mut ins, &resume);
        assert_eq!(result, Err(NavError::Filter(error)), "{predictions:?}");
        assert_eq!(summary(&reports), both(15_000, fix_is));
        assert_eq!(ins.solution().time, Micros(reached), "{predictions:?}");
        handle_all(&mut ins, &[then]);
        assert_eq!(ins.filter_time(), then.measured_at);
    }
}
