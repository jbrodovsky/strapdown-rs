//! What the filter has been through in the last while, so that it can go back for a measurement that comes late.
//!
//! The filter is stored now and then, and all that it was given is stored in between. A late measurement takes it back
//! to the last time before it, and from there everything is repeated, with the late one in its place. So the result is
//! the same as if it had come on time: the noise of the IMU since then, a gap in its data and biases that have become
//! known later all count as they should.

use estimate::FilterError;
use uom::si::f64::Length;

use super::gated::GatedFilter;
use super::list::List;
use super::waiting::Stamped;
use crate::ins::GateDecision;
use crate::{AngularRate, Body, InsNoise, Micros, Motion, NavError, Vec3};

/// How late a measurement may be.
const LATEST: Micros = Micros(500_000);
/// The least time from one stored filter to the next.
const BETWEEN_SNAPSHOTS: Micros = Micros(50_000);
/// Enough for [`LATEST`], one from before that, and one to spare.
const SNAPSHOTS: usize = 12;
/// The least length of a stored step, unless the noise changes. The filter itself can go in shorter ones.
const SHORTEST_STEP: Micros = Micros(10_000);
/// Enough for [`LATEST`] and [`BETWEEN_SNAPSHOTS`], and some more for gaps.
const STEPS: usize = 64;
/// Enough for 450 measurements per second.
const AIDS: usize = 256;

/// The motion over a while, with what the filter has to know of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Step {
    pub(super) start: Micros,
    pub(super) end: Micros,
    pub(super) motion: Motion,
    pub(super) noise: InsNoise,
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

/// The last [`LATEST`], or less if there were more measurements than fit.
#[derive(Clone, Debug)]
pub(super) struct History {
    snapshots: List<Snapshot, SNAPSHOTS>,
    /// All the motion since the first snapshot, without holes. Without a snapshot, the last motion, for the next one.
    steps: List<Step, STEPS>,
    /// All that was fused or rejected since the first snapshot, in the order of the stamps.
    aids: List<Stamped, AIDS>,
}

/// What a repetition leads to.
pub(super) struct Repeated {
    /// The filter now.
    pub(super) filter: GatedFilter,
    /// What was decided on the measurement that it was for.
    pub(super) decision: Result<Option<GateDecision>, NavError>,
    /// The filter now, but before the measurements of now, if a snapshot is due.
    arrived: Option<GatedFilter>,
}

impl History {
    /// The history of a filter that starts at `time`.
    pub(super) fn new(time: Micros, filter: &GatedFilter) -> Self {
        let mut history = Self {
            snapshots: List::default(),
            steps: List::default(),
            aids: List::default(),
        };
        history.arrive(time, filter);
        history
    }

    /// Whether the last snapshot is long enough before `time`, and all the motion since then is known.
    fn is_due(&mut self, time: Micros) -> bool {
        let newest = self.snapshots.last_mut();
        let age = newest.and_then(|newest| time.since(newest.time));
        let is_covered = self.steps.get(0).is_none_or(|first| first.start <= time);
        is_covered && age.is_none_or(|age| age >= BETWEEN_SNAPSHOTS)
    }

    /// Notes that the filter has got to `time`, and stores it if that is due.
    pub(super) fn arrive(&mut self, time: Micros, filter: &GatedFilter) {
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

    /// Adds what moved the vehicle on.
    pub(super) fn add_step(&mut self, step: &Step) {
        let length = |step: &Step| step.end.since(step.start).unwrap_or_default();
        if let Some(last) = self.steps.last_mut()
            && last.noise == step.noise
            && length(last) < SHORTEST_STEP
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

    /// Adds a measurement that the filter was given in its turn.
    pub(super) fn add_aid(&mut self, aid: &Stamped) {
        self.insert(aid);
    }

    /// Adds a measurement in its place, behind those with the same stamp, and says where that is. `None` if it is from
    /// before everything that is stored.
    fn insert(&mut self, aid: &Stamped) -> Option<usize> {
        while self.aids.is_full() {
            self.forget_oldest();
        }
        self.snapshot_before(aid.measured_at)?;
        let place = self.aids.count_first(|other| other.measured_at <= aid.measured_at);
        self.aids.insert(place, *aid);
        Some(place)
    }

    /// Which snapshot is the last one that no measurement from `time` has gone into.
    fn snapshot_before(&self, time: Micros) -> Option<usize> {
        self.snapshots
            .count_first(|snapshot| snapshot.time <= time)
            .checked_sub(1)
    }

    /// Forgets the first snapshot and what only that one needs. If it was the last one, the motion stays: the filter
    /// may be behind it, and the next snapshot is from where the filter is.
    fn forget_oldest(&mut self) {
        self.snapshots.remove_first(1);
        let first = self.snapshots.get(0).map(|first| first.time);
        let steps = first.map_or(0, |first| self.steps.count_first(|step| step.end <= first));
        let aids = self
            .aids
            .count_first(|aid| first.is_none_or(|first| aid.measured_at < first));
        self.steps.remove_first(steps);
        self.aids.remove_first(aids);
    }

    /// The filter at the time `now`, if it had been given `late` in its turn. `None` if that is too old.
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
        if now.since(late.measured_at)? > LATEST {
            return None;
        }
        let place = self.insert(late)?;
        let first = self.snapshot_before(late.measured_at)?;
        let mut repeated = self.repeat(first, place, now, floor);
        let decision = repeated.as_ref().map(|repeated| &repeated.decision);
        if !matches!(decision, Ok(Ok(Some(_)))) {
            self.aids.remove(place);
        }
        match &mut repeated {
            // The filter has got to now by this alone, if late measurements come so often that it never has to step.
            Ok(repeated) => {
                if let Some(arrived) = repeated.arrived.take() {
                    self.arrive(now, &arrived);
                }
            }
            // Those after it may know of the measurement already.
            Err(_) => self.snapshots.truncate(first.saturating_add(1)),
        }
        Some(repeated.map_err(NavError::from))
    }

    /// Repeats everything from the snapshot `first` until `now`, and brings the later snapshots up to date. The
    /// decision is that on the measurement `place`.
    fn repeat(
        &mut self,
        first: usize,
        place: usize,
        now: Micros,
        floor: Option<Length>,
    ) -> Result<Repeated, FilterError> {
        let is_due = self.is_due(now);
        let mut snapshots = self.snapshots.iter_mut().skip(first);
        let Some(start) = snapshots.next() else {
            return Err(FilterError::OutsideHorizon);
        };
        let (mut time, mut filter) = (start.time, start.filter.clone());
        let mut snapshots = snapshots.peekable();
        let known = self.aids.count_first(|aid| aid.measured_at < time);
        let mut aids = self.aids.iter().enumerate().skip(known).peekable();
        let (mut decision, mut arrived) = (Ok(None), None);
        loop {
            while let Some((index, aid)) = aids.next_if(|(_, aid)| aid.measured_at <= time) {
                // The others have been reported.
                let decided = filter.fuse(&aid.aid, floor);
                if index == place {
                    decision = decided;
                }
            }
            if time >= now {
                return Ok(Repeated {
                    filter,
                    decision,
                    arrived,
                });
            }
            let aid = aids.peek().map_or(now, |(_, aid)| aid.measured_at);
            let snapshot = snapshots.peek().map_or(now, |snapshot| snapshot.time);
            let next = now.min(aid).min(snapshot);
            go_on(&mut filter, &self.steps, time, next)?;
            time = next;
            if let Some(snapshot) = snapshots.next_if(|snapshot| snapshot.time <= time) {
                snapshot.filter = filter.clone();
            }
            if is_due && time >= now {
                arrived = Some(filter.clone());
            }
        }
    }
}

/// Takes the filter from one time to a later one.
fn go_on(filter: &mut GatedFilter, steps: &List<Step, STEPS>, from: Micros, to: Micros) -> Result<(), FilterError> {
    let passed = steps.count_first(|step| step.end <= from);
    for step in steps.iter().skip(passed).take_while(|step| step.start < to) {
        let (_, rest) = step.split(from);
        let (part, _) = rest.map_or((None, None), |rest| rest.split(to));
        if let Some(part) = part {
            filter.predict(&part)?;
        }
    }
    Ok(())
}
