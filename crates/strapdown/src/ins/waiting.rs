//! GNSS fixes that wait for the IMU data that cover them.

use core::mem;

use super::gates::Decision;
use crate::{FixVelocity, GnssFix, MeasurementKind, MeasurementReport, Micros, Outcome};

/// A fix and the time at which it was valid.
#[derive(Clone, Copy, Debug)]
pub(super) struct StampedFix {
    pub(super) measured_at: Micros,
    pub(super) fix: GnssFix,
}

impl StampedFix {
    /// Reports each measurement that the fix carries: with the decision on it, or as unused if there
    /// is none.
    pub(super) fn report(
        &self,
        position: Option<Decision>,
        velocity: Option<Decision>,
        report: &mut dyn FnMut(MeasurementReport),
    ) {
        let mut send = |kind, degrees_of_freedom, decision: Option<Decision>| {
            report(MeasurementReport {
                measured_at: self.measured_at,
                kind,
                nis: decision.map(|decision| decision.nis),
                degrees_of_freedom,
                outcome: decision.map_or(Outcome::Unused, |decision| decision.outcome),
            });
        };
        send(MeasurementKind::GnssPosition, 3, position);
        match self.fix.velocity {
            FixVelocity::None => {}
            FixVelocity::Ground { .. } => send(MeasurementKind::GnssVelocity, 2, velocity),
            FixVelocity::Full { .. } => send(MeasurementKind::GnssVelocity, 3, velocity),
        }
    }
}

/// Fixes from later than the current time, until there are IMU data that cover them.
///
/// When there are too many, the one with the latest stamp goes, not the oldest. The oldest is the
/// next to be fused, while a fix stamped far ahead by mistake is never the oldest: a few of those
/// would fill every slot and keep out all good fixes.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct WaitingFixes {
    slots: [Option<StampedFix>; 4],
}

impl WaitingFixes {
    /// Adds a fix. If all slots are full, the latest of the five fixes is returned instead of kept.
    pub(super) fn insert(&mut self, stamped: StampedFix) -> Option<StampedFix> {
        if let Some(free) = self.slots.iter_mut().find(|slot| slot.is_none()) {
            *free = Some(stamped);
            return None;
        }
        let latest = self.slots.iter_mut().flatten().max_by_key(|fix| fix.measured_at);
        let dropped = latest
            .filter(|latest| latest.measured_at > stamped.measured_at)
            .map_or(stamped, |latest| mem::replace(latest, stamped));
        Some(dropped)
    }

    /// Removes and returns the oldest fix, if it is no later than `time`.
    pub(super) fn take_oldest_until(&mut self, time: Micros) -> Option<StampedFix> {
        let stamp = |slot: &Option<StampedFix>| slot.as_ref().map(|stamped| stamped.measured_at);
        self.slots
            .iter_mut()
            .filter(|slot| stamp(slot).is_some_and(|measured_at| measured_at <= time))
            .min_by_key(|slot| stamp(slot))?
            .take()
    }
}
