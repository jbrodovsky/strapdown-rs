//! What the filter has been through in the last while, so that it can go back for a measurement that comes late.
//!
//! The filter is stored now and then, and all that it was given is stored in between. A late measurement takes it back
//! to the last time before it, and from there everything is repeated, with the late one in its place. So the result is
//! nearly the same as if it had come on time: the noise of the IMU since then, a gap in its data and biases that have
//! become known later all count as they should. Only the motion within a step counts as even when a measurement cuts it.
//!
//! **The filter itself goes through the stored steps, too,** by the same function and with the same stops. A step can
//! only grow until the filter has gone into it. So a repetition without a new measurement gets to the very same filter,
//! to the last bit, and can neither lose motion nor count it twice.

use estimate::FilterError;
use uom::si::f64::Length;

use super::gated::GatedFilter;
use super::list::List;
use super::waiting::{Aid, Stamped};
use crate::ins::GateDecision;
use crate::{AccelNoise, AngularRate, Body, GyroNoise, Micros, Motion, NavError, Vec3};

/// How late a measurement may be.
pub(super) const LATEST: Micros = Micros(500_000);
/// The least time from one stored filter to the next.
const BETWEEN_SNAPSHOTS: Micros = Micros(50_000);
/// Enough for [`LATEST`], one from before that, and one to spare.
const SNAPSHOTS: usize = 12;
/// Enough for [`LATEST`] and [`BETWEEN_SNAPSHOTS`]: the filter ends one at each of its steps, and at each measurement
/// that is on time.
const STEPS: usize = 256;
/// Enough for 450 measurements per second.
const STOPS: usize = 256;

/// The noise of a step, which is larger in a gap. How the biases change is always the same, so the filter knows that.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ImuNoise {
    pub(super) accel: AccelNoise,
    pub(super) gyro: GyroNoise,
}

/// The motion over a while, with what the filter has to know of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Step {
    pub(super) start: Micros,
    pub(super) end: Micros,
    pub(super) motion: Motion,
    pub(super) noise: ImuNoise,
    /// What the gyroscope read in the newest sample, with its bias.
    pub(super) gyro: Vec3<Body, AngularRate>,
}

impl Step {
    /// This step and the `next` one, which starts at its end, as one. The noise has to be the same.
    pub(super) fn then(&self, next: &Self) -> Self {
        Self {
            start: self.start,
            end: next.end,
            motion: self.motion.then(&next.motion),
            ..*next
        }
    }

    /// The parts before and after `time`, with the same turn rate and force all along. A part without a length is
    /// `None`.
    pub(super) fn split(&self, time: Micros) -> (Option<Self>, Option<Self>) {
        if time <= self.start {
            return (None, Some(*self));
        }
        if time >= self.end {
            return (Some(*self), None);
        }
        let seconds = |from: Micros, to: Micros| to.since(from).unwrap_or_default().as_seconds();
        let (first, second) = self
            .motion
            .split(seconds(self.start, time) / seconds(self.start, self.end));
        let first = Self {
            end: time,
            motion: first,
            ..*self
        };
        let second = Self {
            start: time,
            motion: second,
            ..*self
        };
        (Some(first), Some(second))
    }
}

/// The filter as it was when it got to a time, before it was given the measurements of that time.
#[derive(Clone, Debug)]
struct Snapshot {
    time: Micros,
    filter: GatedFilter,
}

/// A time at which the filter has stopped inside or after a step, for a measurement.
#[derive(Clone, Copy, Debug)]
struct Stop {
    time: Micros,
    /// `None` if the measurement showed nothing.
    aid: Option<Aid>,
}

/// The last [`LATEST`], or less if there were more measurements than fit.
#[derive(Clone, Debug)]
pub(super) struct History {
    snapshots: List<Snapshot, SNAPSHOTS>,
    /// All the motion since the first snapshot, without holes. Without a snapshot, the last motion, for the next one.
    steps: List<Step, STEPS>,
    /// Where the filter was given something since the first snapshot, in the order of the stamps.
    stops: List<Stop, STOPS>,
}

/// The filter after a repetition, and what was decided on the measurement that it was for.
pub(super) type Repeated = (GatedFilter, Result<Option<GateDecision>, NavError>);

impl History {
    /// The history of a filter that starts at `time`.
    pub(super) fn new(time: Micros, filter: &GatedFilter) -> Self {
        let mut history = Self {
            snapshots: List::default(),
            steps: List::default(),
            stops: List::default(),
        };
        history.arrive(time, filter);
        history
    }

    /// Whether the last snapshot is long enough before `time`, and all the motion since then is known.
    fn is_due(&self, time: Micros) -> bool {
        let newest = self.snapshots.last();
        let age = newest.and_then(|newest| time.since(newest.time));
        let is_covered = self.steps.get(0).is_none_or(|first| first.start <= time);
        is_covered && age.is_none_or(|age| age >= BETWEEN_SNAPSHOTS)
    }

    /// Notes that the filter has got to `time`, before the measurements of that time, and stores it if that is due.
    fn arrive(&mut self, time: Micros, filter: &GatedFilter) {
        if !self.is_due(time) {
            return;
        }
        let is_too_old = |time_then: Micros| time.since(time_then).is_some_and(|age| age >= LATEST);
        while self.snapshots.get(1).is_some_and(|next| is_too_old(next.time)) || self.snapshots.is_full() {
            self.forget_oldest();
        }
        self.snapshots.push(Snapshot {
            time,
            filter: filter.clone(),
        });
    }

    /// Adds what moved the vehicle on, while the filter is at `filter_time`. A step that the filter has gone into stays
    /// as it is.
    pub(super) fn add_step(&mut self, step: &Step, filter_time: Micros) {
        if let Some(last) = self.steps.last_mut()
            && last.noise == step.noise
            && last.start >= filter_time
        {
            *last = last.then(step);
            return;
        }
        while self.steps.is_full() {
            if self.snapshots.get(0).is_some() {
                self.forget_oldest();
            } else {
                self.steps.remove_first(1);
            }
        }
        self.steps.push(*step);
    }

    /// Takes the filter from `filter_time` to a later time. If that fails, it stays where it could still get to.
    ///
    /// # Errors
    ///
    /// Returns the error of a prediction.
    pub(super) fn follow(
        &mut self,
        filter: &mut GatedFilter,
        filter_time: &mut Micros,
        to: Micros,
    ) -> Result<(), FilterError> {
        if *filter_time < to {
            go_on(filter, &self.steps, filter_time, to)?;
            self.arrive(to, filter);
        }
        Ok(())
    }

    /// The motion from `time` on, in one part for each step.
    pub(super) fn motion_since(&self, time: Micros) -> impl Iterator<Item = Motion> {
        parts(&self.steps, time, Micros(u64::MAX)).map(|step| step.motion)
    }

    /// Notes that the filter has stopped at `time` in its turn. It was given `aid`, or `None` if that showed nothing.
    pub(super) fn stop(&mut self, time: Micros, aid: Option<Aid>) {
        self.insert(Stop { time, aid });
    }

    /// Adds a stop in its place, behind those of the same time, and says where that is. `None` if it is from before
    /// everything that is stored.
    fn insert(&mut self, stop: Stop) -> Option<usize> {
        while self.stops.is_full() {
            self.forget_oldest();
        }
        self.snapshot_before(stop.time)?;
        let place = self.stops.count_first(|other| other.time <= stop.time);
        self.stops.insert(place, stop);
        Some(place)
    }

    /// Which snapshot is the last one that no measurement from `time` has gone into.
    fn snapshot_before(&self, time: Micros) -> Option<usize> {
        self.snapshots
            .count_first(|snapshot| snapshot.time <= time)
            .checked_sub(1)
    }

    /// How many snapshots there are.
    #[cfg(test)]
    pub(super) fn snapshots(&self) -> usize {
        self.snapshots.len()
    }

    /// Forgets the first snapshot and what only that one needs. If it was the last one, the motion stays: the filter
    /// may be behind it, and the next snapshot is from where the filter is.
    fn forget_oldest(&mut self) {
        self.snapshots.remove_first(1);
        let first = self.snapshots.get(0).map(|first| first.time);
        let steps = first.map_or(0, |first| self.steps.count_first(|step| step.end <= first));
        let stops = self
            .stops
            .count_first(|stop| first.is_none_or(|first| stop.time < first));
        self.steps.remove_first(steps);
        self.stops.remove_first(stops);
    }

    /// The filter at its time `now`, if it had been given `late` in its turn. `None` if that is from before everything
    /// that is stored.
    ///
    /// # Errors
    ///
    /// Returns the error of a prediction. The history then goes on without the measurement.
    pub(super) fn repeat_with(
        &mut self,
        late: &Stamped,
        now: Micros,
        floor: Option<Length>,
    ) -> Option<Result<Repeated, NavError>> {
        let place = self.insert(Stop {
            time: late.measured_at,
            aid: Some(late.aid),
        })?;
        let first = self.snapshot_before(late.measured_at)?;
        let repeated = self.repeat(first, place, now, floor);
        match &repeated {
            Ok((_, Ok(Some(_)))) => {}
            // The filter has stopped there all the same.
            Ok(_) => {
                if let Some(stop) = self.stops.get_mut(place) {
                    stop.aid = None;
                }
            }
            // Those after it may know of the measurement already.
            Err(_) => {
                self.stops.remove(place);
                self.snapshots.truncate(first.saturating_add(1));
            }
        }
        Some(repeated.map_err(NavError::from))
    }

    /// Repeats everything from the snapshot `first` until `now`, and brings the later snapshots up to date. The
    /// decision is that on the measurement `place`.
    pub(super) fn repeat(
        &mut self,
        first: usize,
        place: usize,
        now: Micros,
        floor: Option<Length>,
    ) -> Result<Repeated, FilterError> {
        let mut snapshots = self.snapshots.iter_mut().skip(first);
        let Some(start) = snapshots.next() else {
            return Err(FilterError::OutsideHorizon);
        };
        let (mut time, mut filter) = (start.time, start.filter.clone());
        let mut snapshots = snapshots.peekable();
        let known = self.stops.count_first(|stop| stop.time < time);
        let mut stops = self.stops.iter().enumerate().skip(known).peekable();
        let mut decision = Ok(None);
        loop {
            while let Some((index, stop)) = stops.next_if(|(_, stop)| stop.time <= time) {
                let Some(aid) = &stop.aid else { continue };
                // The others have been reported.
                let decided = filter.fuse(aid, floor);
                if index == place {
                    decision = decided;
                }
            }
            if time >= now {
                return Ok((filter, decision));
            }
            let stop = stops.peek().map_or(now, |(_, stop)| stop.time);
            let snapshot = snapshots.peek().map_or(now, |snapshot| snapshot.time);
            let next = now.min(stop).min(snapshot);
            go_on(&mut filter, &self.steps, &mut time, next)?;
            if let Some(snapshot) = snapshots.next_if(|snapshot| snapshot.time <= time) {
                snapshot.filter = filter.clone();
            }
        }
    }
}

/// Takes the filter from `time` to a later one, and `time` with it. Each step, or the part of it before a stop, is one
/// prediction.
///
/// # Errors
///
/// Returns the error of a prediction, or [`FilterError::OutsideHorizon`] if a step is missing.
fn go_on(
    filter: &mut GatedFilter,
    steps: &List<Step, STEPS>,
    time: &mut Micros,
    to: Micros,
) -> Result<(), FilterError> {
    for part in parts(steps, *time, to) {
        if part.start != *time {
            break;
        }
        filter.predict(&part)?;
        *time = part.end;
    }
    if *time == to {
        Ok(())
    } else {
        Err(FilterError::OutsideHorizon)
    }
}

/// The steps from one time to a later one, of which the first and the last may be cut.
fn parts(steps: &List<Step, STEPS>, from: Micros, to: Micros) -> impl Iterator<Item = Step> {
    let passed = steps.count_first(|step| step.end <= from);
    let steps = steps.iter().skip(passed).take_while(move |step| step.start < to);
    steps.filter_map(move |step| step.split(from).1?.split(to).0)
}
