//! Measurements that wait for the IMU data that cover them.

use crate::{
    BaroSample, HeadingFix, MeasurementKind, MeasurementReport, Micros, PositionFix, RangeSample, VelocityFix,
};

/// What a [`LocalNavigator`](super::LocalNavigator) can fuse.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Aid {
    Position(PositionFix),
    Velocity(VelocityFix),
    Heading(HeadingFix),
    Baro(BaroSample),
    Range(RangeSample),
}

impl Aid {
    /// What it is in a report, and how many numbers it has.
    const fn kind(&self) -> (MeasurementKind, u8) {
        match self {
            Self::Position(fix) => (MeasurementKind::Position(fix.source), 3),
            Self::Velocity(fix) => (MeasurementKind::Velocity(fix.source), 3),
            Self::Heading(fix) => (MeasurementKind::Heading(fix.source), 1),
            Self::Baro(_) => (MeasurementKind::BaroHeight, 1),
            Self::Range(_) => (MeasurementKind::Range, 1),
        }
    }
}

/// A measurement and the time at which it was valid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Stamped {
    pub(super) measured_at: Micros,
    pub(super) aid: Aid,
}

impl Stamped {
    /// The report that nothing was done with it.
    pub(super) const fn unused(&self) -> MeasurementReport {
        let (kind, degrees_of_freedom) = self.aid.kind();
        MeasurementReport::unused(self.measured_at, kind, degrees_of_freedom)
    }
}

/// How many measurements can wait.
const SLOTS: usize = 16;

/// Measurements from later than the newest IMU sample.
///
/// When there are too many, the one with the latest stamp goes, not the oldest. The oldest is the next to be fused, while
/// one stamped far ahead by mistake is never the oldest: a few of those would keep out all good ones.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Waiting {
    /// In the order in which they came, with the free slots at the end.
    slots: [Option<Stamped>; SLOTS],
}

impl Waiting {
    /// Adds a measurement. If that is one too many, the latest is returned instead.
    pub(super) fn insert(&mut self, stamped: Stamped) -> Option<Stamped> {
        if let Some(free) = self.slots.iter_mut().find(|slot| slot.is_none()) {
            *free = Some(stamped);
            return None;
        }
        let latest = self.waiting().max_by_key(|(_, other)| other.measured_at);
        let Some((index, _)) = latest.filter(|(_, other)| other.measured_at > stamped.measured_at) else {
            return Some(stamped);
        };
        let dropped = self.remove(index);
        if let Some(free) = self.slots.last_mut() {
            *free = Some(stamped);
        }
        dropped
    }

    /// Removes and returns the oldest measurement, if it is no later than `time`. Of several with the same stamp, it is
    /// the one that came first.
    pub(super) fn take_oldest_until(&mut self, time: Micros) -> Option<Stamped> {
        let (oldest, stamped) = self.waiting().min_by_key(|(_, stamped)| stamped.measured_at)?;
        if stamped.measured_at > time {
            return None;
        }
        self.remove(oldest)
    }

    fn waiting(&self) -> impl Iterator<Item = (usize, &Stamped)> {
        let slots = self.slots.iter().enumerate();
        slots.filter_map(|(index, slot)| Some((index, slot.as_ref()?)))
    }

    /// Empties a slot and moves the ones after it up.
    fn remove(&mut self, index: usize) -> Option<Stamped> {
        let from_there = self.slots.get_mut(index..)?;
        from_there.rotate_left(1);
        from_there.last_mut()?.take()
    }
}
