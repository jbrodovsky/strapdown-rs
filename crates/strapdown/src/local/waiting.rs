//! Measurements that wait for the IMU data that cover them.

use super::list::List;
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
    fn kind(&self) -> (MeasurementKind, u8) {
        match self {
            Self::Position(fix) => (
                MeasurementKind::Position(fix.source),
                if fix.has_height() { 3 } else { 2 },
            ),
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
    pub(super) fn unused(&self) -> MeasurementReport {
        let (kind, degrees_of_freedom) = self.aid.kind();
        MeasurementReport::unused(self.measured_at, kind, degrees_of_freedom)
    }
}

/// How many measurements can wait.
const PLACES: usize = 16;

/// Measurements from later than the newest IMU sample, in the order of their stamps.
///
/// When there are too many, the one with the latest stamp goes, not the oldest. The oldest is the next to be fused,
/// while one stamped far ahead by mistake is never the oldest: a few of those would keep out all good ones.
#[derive(Clone, Debug, Default)]
pub(super) struct Waiting(List<Stamped, PLACES>);

impl Waiting {
    /// Adds a measurement, behind those with the same stamp. If that is one too many, the latest is returned instead.
    pub(super) fn insert(&mut self, stamped: Stamped) -> Option<Stamped> {
        let place = self.0.count_first(|other| other.measured_at <= stamped.measured_at);
        if place == PLACES {
            return Some(stamped);
        }
        let dropped = self.0.remove(PLACES - 1);
        self.0.insert(place, stamped);
        dropped
    }

    /// Removes and returns the oldest measurement, if it is no later than `time`. Of several with the same stamp, it is
    /// the one that came first.
    pub(super) fn take_oldest_until(&mut self, time: Micros) -> Option<Stamped> {
        let oldest = self.0.get(0)?;
        (oldest.measured_at <= time).then(|| self.0.remove(0)).flatten()
    }
}
