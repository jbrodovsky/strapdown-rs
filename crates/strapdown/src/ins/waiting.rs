//! GNSS fixes that wait for the IMU data that cover them.

use crate::{FixVelocity, GnssFix, MeasurementKind, MeasurementReport, Micros, Outcome};

/// A fix and the time at which it was valid.
#[derive(Clone, Copy, Debug)]
pub(super) struct StampedFix {
    pub(super) measured_at: Micros,
    pub(super) fix: GnssFix,
}

impl StampedFix {
    /// Reports each measurement that the fix carries: as accepted if it has a NIS, and as unused
    /// if it has none.
    pub(super) fn report(
        &self,
        position_nis: Option<f64>,
        velocity_nis: Option<f64>,
        report: &mut dyn FnMut(MeasurementReport),
    ) {
        let mut send = |kind, degrees_of_freedom, nis: Option<f64>| {
            report(MeasurementReport {
                measured_at: self.measured_at,
                kind,
                nis,
                degrees_of_freedom,
                outcome: nis.map_or(Outcome::Unused, |_| Outcome::Accepted),
            });
        };
        send(MeasurementKind::GnssPosition, 3, position_nis);
        match self.fix.velocity {
            FixVelocity::None => {}
            FixVelocity::Ground { .. } => send(MeasurementKind::GnssVelocity, 2, velocity_nis),
            FixVelocity::Full { .. } => send(MeasurementKind::GnssVelocity, 3, velocity_nis),
        }
    }
}

/// Fixes from later than the current time, until there are IMU data that cover them.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct WaitingFixes {
    slots: [Option<StampedFix>; 4],
}

impl WaitingFixes {
    /// Adds a fix. If all slots are full, the oldest of the five fixes is returned instead of kept.
    pub(super) fn insert(&mut self, stamped: StampedFix) -> Option<StampedFix> {
        if let Some(free) = self.slots.iter_mut().find(|slot| slot.is_none()) {
            *free = Some(stamped);
            return None;
        }
        self.oldest_until(stamped.measured_at)
            .map_or(Some(stamped), |oldest| oldest.replace(stamped))
    }

    /// Removes and returns the oldest fix, if it is no later than `time`.
    pub(super) fn take_oldest_until(&mut self, time: Micros) -> Option<StampedFix> {
        self.oldest_until(time)?.take()
    }

    /// The slot of the oldest fix, if that is no later than `time`.
    fn oldest_until(&mut self, time: Micros) -> Option<&mut Option<StampedFix>> {
        let stamp = |slot: &Option<StampedFix>| slot.as_ref().map(|stamped| stamped.measured_at);
        self.slots
            .iter_mut()
            .filter(|slot| stamp(slot).is_some_and(|measured_at| measured_at <= time))
            .min_by_key(|slot| stamp(slot))
    }
}
