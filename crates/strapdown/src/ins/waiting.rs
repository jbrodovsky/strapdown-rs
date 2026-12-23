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
    /// Enough for all three sensors.
    slots: [Option<Stamped>; 3 * PER_SENSOR],
}

impl Waiting {
    /// Adds a measurement. If its sensor has no slot left, the latest of its five measurements is returned
    /// instead of kept.
    pub(super) fn insert(&mut self, stamped: Stamped) -> Option<Stamped> {
        let of_its_sensor = |other: &&mut Stamped| other.has_the_sensor_of(&stamped);
        if self.slots.iter_mut().flatten().filter(of_its_sensor).count() < PER_SENSOR
            && let Some(free) = self.slots.iter_mut().find(|slot| slot.is_none())
        {
            *free = Some(stamped);
            return None;
        }
        let latest = self
            .slots
            .iter_mut()
            .flatten()
            .filter(of_its_sensor)
            .max_by_key(|other| other.measured_at);
        let dropped = latest
            .filter(|latest| latest.measured_at > stamped.measured_at)
            .map_or(stamped, |latest| mem::replace(latest, stamped));
        Some(dropped)
    }

    /// Removes and returns the oldest measurement, if it is no later than `time`.
    pub(super) fn take_oldest_until(&mut self, time: Micros) -> Option<Stamped> {
        let stamp = |slot: &Option<Stamped>| slot.as_ref().map(|stamped| stamped.measured_at);
        self.slots
            .iter_mut()
            .filter(|slot| stamp(slot).is_some_and(|measured_at| measured_at <= time))
            .min_by_key(|slot| stamp(slot))?
            .take()
    }
}
