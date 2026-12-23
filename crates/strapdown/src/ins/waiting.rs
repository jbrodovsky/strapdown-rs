//! Measurements that wait for the IMU data that cover them.

use core::mem;

use super::gates::Decision;
use crate::error::check_more_than_zero;
use crate::gnss::is_finite;
use crate::{
    BaroSample, FixVelocity, GnssFix, MagSample, MeasurementKind, MeasurementReport, Micros, NavError, Outcome,
    pressure_height,
};

/// What a sensor other than the IMU measured.
#[derive(Clone, Copy, Debug)]
pub(super) enum Measurement {
    Gnss(GnssFix),
    Baro(BaroSample),
    Mag(MagSample),
}

impl Measurement {
    /// Checks that the numbers can be used. The error names the bad one.
    pub(super) fn check(&self) -> Result<(), NavError> {
        match self {
            Self::Gnss(fix) => fix.check(),
            Self::Baro(sample) => {
                pressure_height(sample.pressure)?;
                check_more_than_zero(sample.sigma.value, "barometer sigma")
            }
            Self::Mag(sample) => {
                if !is_finite(sample.field.si()) {
                    return Err(NavError::NonFinite {
                        what: "magnetometer field",
                    });
                }
                check_more_than_zero(sample.sigma.value, "magnetometer sigma")
            }
        }
    }

    /// The parts that are fused by themselves, in that order, each with its degrees of freedom.
    const fn parts(&self) -> [Option<(MeasurementKind, u8)>; 2] {
        match self {
            Self::Gnss(fix) => {
                let velocity = match fix.velocity {
                    FixVelocity::None => None,
                    FixVelocity::Ground { .. } => Some((MeasurementKind::GnssVelocity, 2)),
                    FixVelocity::Full { .. } => Some((MeasurementKind::GnssVelocity, 3)),
                };
                [Some((MeasurementKind::GnssPosition, 3)), velocity]
            }
            Self::Baro(_) => [Some((MeasurementKind::BaroHeight, 1)), None],
            Self::Mag(_) => [Some((MeasurementKind::MagHeading, 1)), None],
        }
    }
}

/// What was decided on each part of a [`Measurement`], or `None` for a part that was not used.
pub(super) type Decisions = [Option<Decision>; 2];

/// A measurement and the time at which it was valid.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stamped {
    pub(super) measured_at: Micros,
    pub(super) measurement: Measurement,
}

impl Stamped {
    /// Reports each part of the measurement: with the decision on it, or as unused if there is none.
    pub(super) fn report(&self, decisions: Decisions, report: &mut dyn FnMut(MeasurementReport)) {
        for (part, decision) in self.measurement.parts().into_iter().zip(decisions) {
            let Some((kind, degrees_of_freedom)) = part else {
                continue;
            };
            report(MeasurementReport {
                measured_at: self.measured_at,
                kind,
                nis: decision.map(|decision| decision.nis),
                degrees_of_freedom,
                outcome: decision.map_or(Outcome::Unused, |decision| decision.outcome),
            });
        }
    }

    /// Reports each part of the measurement as unused.
    pub(super) fn report_unused(&self, report: &mut dyn FnMut(MeasurementReport)) {
        self.report([None; 2], report);
    }

    /// Whether `other` is from the same sensor.
    fn has_the_sensor_of(&self, other: &Self) -> bool {
        mem::discriminant(&self.measurement) == mem::discriminant(&other.measurement)
    }
}

/// How many measurements of one sensor can wait.
const PER_SENSOR: usize = 4;

/// Measurements from later than the current time, until there are IMU data that cover them: up to
/// [`PER_SENSOR`] of each sensor, so that a fast one leaves room for the others.
///
/// When a sensor has too many, the one with the latest stamp goes, not the oldest. The oldest is the
/// next to be fused, while one stamped far ahead by mistake is never the oldest: a few of those
/// would fill every slot and keep out all good ones.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Waiting {
    /// In the order in which they came, with the free slots at the end. There are enough for all three sensors, and
    /// one for a measurement that is one too many.
    slots: [Option<Stamped>; 3 * PER_SENSOR + 1],
}

impl Waiting {
    /// Adds a measurement. If its sensor now has five, the latest of them is removed and returned.
    pub(super) fn insert(&mut self, stamped: Stamped) -> Option<Stamped> {
        let Some(free) = self.slots.iter_mut().find(|slot| slot.is_none()) else {
            return Some(stamped);
        };
        *free = Some(stamped);
        let of_its_sensor = || self.waiting().filter(|(_, other)| other.has_the_sensor_of(&stamped));
        if of_its_sensor().count() <= PER_SENSOR {
            return None;
        }
        let (latest, _) = of_its_sensor().max_by_key(|(_, other)| other.measured_at)?;
        self.remove(latest)
    }

    /// Removes and returns the oldest measurement, if it is no later than `time`. Of several with the same stamp, it
    /// is the one that came first.
    pub(super) fn take_oldest_until(&mut self, time: Micros) -> Option<Stamped> {
        let (oldest, stamped) = self.waiting().min_by_key(|(_, stamped)| stamped.measured_at)?;
        if stamped.measured_at > time {
            return None;
        }
        self.remove(oldest)
    }

    /// The measurements in the order in which they came, each with the index of its slot.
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
