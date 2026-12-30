//! The events that wait for an estimator that runs a step or two behind, so that not all estimators fuse a fix in the
//! same step.

use crate::{Micros, SensorEvent, SensorSample};

/// How many events can wait for one estimator: two samples of its IMU, and what else comes within two steps.
const ROOM: usize = 8;

/// The events that wait for one estimator: a ring, so that taking one out moves none of the others.
#[derive(Clone, Debug)]
pub(super) struct Held {
    events: [Option<SensorEvent>; ROOM],
    /// Where the oldest one is.
    oldest: usize,
    /// How many wait.
    count: usize,
    /// How many of them are IMU samples.
    samples: usize,
}

impl Held {
    pub(super) const fn new() -> Self {
        Self {
            events: [None; ROOM],
            oldest: 0,
            count: 0,
            samples: 0,
        }
    }

    /// Keeps `event` behind the others. Gives it back if there is no room.
    pub(super) fn push(&mut self, event: SensorEvent) -> Result<(), SensorEvent> {
        if self.count >= ROOM {
            return Err(event);
        }
        let free = self.oldest.wrapping_add(self.count).checked_rem(ROOM).unwrap_or(0);
        let Some(slot) = self.events.get_mut(free) else {
            return Err(event);
        };
        *slot = Some(event);
        self.count = self.count.saturating_add(1);
        self.samples = self.samples.saturating_add(usize::from(is_sample(&event)));
        Ok(())
    }

    /// Takes the oldest one out.
    pub(super) fn pop(&mut self) -> Option<SensorEvent> {
        let event = self.events.get_mut(self.oldest)?.take()?;
        self.oldest = self.oldest.wrapping_add(1).checked_rem(ROOM).unwrap_or(0);
        self.count = self.count.saturating_sub(1);
        self.samples = self.samples.saturating_sub(usize::from(is_sample(&event)));
        Some(event)
    }

    /// Whether nothing waits.
    pub(super) const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Whether the oldest one is of another sensor than the IMU.
    pub(super) fn starts_with_a_measurement(&self) -> bool {
        matches!(self.events.get(self.oldest), Some(Some(event)) if !is_sample(event))
    }

    /// How many IMU samples are among them.
    pub(super) const fn samples(&self) -> usize {
        self.samples
    }
}

const fn is_sample(event: &SensorEvent) -> bool {
    matches!(event.sample, SensorSample::Imu(_))
}

/// How many past costs are kept: an estimator can be three samples behind while a measurement waits, and IMUs that
/// aren't in step need one more.
const PAST: usize = 5;

/// What fitting the measurements has cost an estimator, after each of its last samples. Two estimators that aren't at
/// the same time are compared at the time of the one that is behind.
#[derive(Clone, Copy, Debug)]
pub(super) struct PastCosts([(Micros, f64); PAST]);

impl PastCosts {
    pub(super) const fn new(time: Micros) -> Self {
        Self([(time, 0.0); PAST])
    }

    /// Notes the cost of an estimator that has data until `time`.
    pub(super) fn note(&mut self, time: Micros, cost: f64) {
        if self.0.first().is_some_and(|newest| newest.0 != time) {
            self.0.rotate_right(1);
        }
        if let Some(newest) = self.0.first_mut() {
            *newest = (time, cost);
        }
    }

    /// The cost when the estimator had data until `time`, or the oldest one that is known.
    pub(super) fn at(&self, time: Micros) -> f64 {
        let known = self.0.iter().find(|(noted, _)| *noted <= time);
        known.or_else(|| self.0.last()).map_or(0.0, |(_, cost)| *cost)
    }
}
