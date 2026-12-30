//! The events that wait for an estimator that runs a step or two behind, so that not all estimators fuse a fix in the
//! same step.

use crate::{Micros, SensorEvent, SensorSample};

/// How many events can wait for one estimator: two samples of its IMU, and what else comes within two steps.
const ROOM: usize = 8;

/// The events that wait for one estimator, oldest first.
#[derive(Clone, Debug)]
pub(super) struct Held {
    events: [Option<SensorEvent>; ROOM],
}

impl Held {
    pub(super) const fn new() -> Self {
        Self { events: [None; ROOM] }
    }

    /// Keeps `event` behind the others. Gives it back if there is no room.
    pub(super) fn push(&mut self, event: SensorEvent) -> Result<(), SensorEvent> {
        let free = self.events.iter_mut().find(|slot| slot.is_none());
        free.map(|slot| *slot = Some(event)).ok_or(event)
    }

    /// Takes the oldest one out.
    pub(super) fn pop(&mut self) -> Option<SensorEvent> {
        let oldest = self.events.first_mut()?.take();
        self.events.rotate_left(1);
        oldest
    }

    /// Whether the oldest one is of another sensor than the IMU.
    pub(super) const fn starts_with_a_measurement(&self) -> bool {
        matches!(self.events.first(), Some(Some(event)) if !is_sample(event))
    }

    /// How many IMU samples are among them.
    pub(super) fn samples(&self) -> usize {
        self.events.iter().flatten().filter(|event| is_sample(event)).count()
    }
}

const fn is_sample(event: &SensorEvent) -> bool {
    matches!(event.sample, SensorSample::Imu(_))
}

/// What fitting the measurements has cost an estimator, after each of its last samples. Two estimators that aren't at
/// the same time are compared at the time of the one that is behind.
#[derive(Clone, Copy, Debug)]
pub(super) struct PastCosts([(Micros, f64); 3]);

impl PastCosts {
    pub(super) const fn new(time: Micros) -> Self {
        Self([(time, 0.0); 3])
    }

    /// Notes the cost of an estimator that has data until `time`.
    pub(super) const fn note(&mut self, time: Micros, cost: f64) {
        let [newest, before, oldest] = &mut self.0;
        if newest.0.0 != time.0 {
            *oldest = *before;
            *before = *newest;
        }
        *newest = (time, cost);
    }

    /// The cost when the estimator had data until `time`, or the oldest one that is known.
    pub(super) fn at(&self, time: Micros) -> f64 {
        let [.., oldest] = self.0;
        let known = self.0.iter().find(|(noted, _)| *noted <= time);
        known.map_or(oldest.1, |(_, cost)| *cost)
    }
}
