//! Measurements that wait for the IMU data that cover them.

use core::mem;

use super::gates::Decision;
use super::level::MeanForce;
use super::rest::Standing;
use crate::{
    AirspeedSample, BaroSample, FixVelocity, GnssFix, MagSample, MeasurementKind, MeasurementReport, Micros, NavError,
    Outcome, PositionFix, VelocityFix,
};

/// What a sensor other than the IMU measured. `X` is what this library doesn't know.
#[derive(Clone, Copy, Debug)]
pub(super) enum Measurement<X> {
    Gnss(GnssFix),
    Baro(BaroSample),
    Mag(MagSample),
    Airspeed {
        sample: AirspeedSample,
        /// Whether the filter is also to use that the vehicle doesn't slip sideways.
        slips: bool,
    },
    Position(PositionFix),
    Velocity(VelocityFix),
    Standing(Standing),
    /// It comes from the INS itself, as `Standing` does.
    Gravity(MeanForce),
    Custom {
        measurement: X,
        kind: MeasurementKind,
        degrees_of_freedom: u8,
    },
}

impl<X> Measurement<X> {
    /// Checks that the numbers can be used. The error names the bad one. Those of a custom measurement have been
    /// checked before.
    pub(super) fn check(&self) -> Result<(), NavError> {
        match self {
            Self::Gnss(fix) => fix.check(),
            Self::Baro(sample) => sample.check(),
            Self::Mag(sample) => sample.check(),
            Self::Airspeed { sample, .. } => sample.check(),
            Self::Position(fix) => fix.check(),
            Self::Velocity(fix) => fix.check(),
            Self::Standing(_) | Self::Gravity(_) | Self::Custom { .. } => Ok(()),
        }
    }

    /// Whether it shows the velocity of the vehicle, if only by where it is from one time to the next.
    pub(super) const fn shows_velocity(&self) -> bool {
        match self {
            Self::Gnss(_) | Self::Position(_) | Self::Velocity(_) | Self::Airspeed { .. } | Self::Standing(_) => true,
            Self::Baro(_) | Self::Mag(_) | Self::Gravity(_) => false,
            Self::Custom { kind, .. } => matches!(kind, MeasurementKind::Position(_) | MeasurementKind::Velocity(_)),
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
                let position = if fix.has_height { 3 } else { 2 };
                [Some((MeasurementKind::GnssPosition, position)), velocity]
            }
            Self::Baro(_) => [Some((MeasurementKind::BaroHeight, 1)), None],
            Self::Mag(_) => [Some((MeasurementKind::MagHeading, 1)), None],
            Self::Airspeed { slips, .. } => {
                let sideslip = if *slips {
                    Some((MeasurementKind::Sideslip, 1))
                } else {
                    None
                };
                [Some((MeasurementKind::Airspeed, 1)), sideslip]
            }
            Self::Position(fix) => [Some((MeasurementKind::Position(fix.source), 3)), None],
            Self::Velocity(fix) => [Some((MeasurementKind::Velocity(fix.source), 3)), None],
            Self::Gravity(_) => [Some((MeasurementKind::Gravity, 3)), None],
            Self::Standing(standing) => {
                let at_rest = if standing.are_news {
                    Some((MeasurementKind::ImuAtRest, 6))
                } else {
                    None
                };
                [Some((MeasurementKind::StandingStill, 3)), at_rest]
            }
            Self::Custom {
                kind,
                degrees_of_freedom,
                ..
            } => [Some((*kind, *degrees_of_freedom)), None],
        }
    }
}

/// What was decided on each part of a [`Measurement`], or `None` for a part that was not used.
pub(super) type Decisions = [Option<Decision>; 2];

/// A measurement and the time at which it was valid.
#[derive(Clone, Copy, Debug)]
pub struct Stamped<X> {
    pub(super) measured_at: Micros,
    pub(super) measurement: Measurement<X>,
}

impl<X> Stamped<X> {
    /// The report on each part of the measurement: with the decision on it, or as unused if there is none.
    pub(super) fn reports(&self, decisions: Decisions) -> [Option<MeasurementReport>; 2] {
        let [first, second] = self.measurement.parts();
        let [on_first, on_second] = decisions;
        [(first, on_first), (second, on_second)].map(|(part, decision)| {
            let (kind, degrees_of_freedom) = part?;
            Some(MeasurementReport {
                measured_at: self.measured_at,
                kind,
                nis: decision.map(|decision| decision.nis),
                degrees_of_freedom,
                outcome: decision.map_or(Outcome::Unused, |decision| decision.outcome),
            })
        })
    }

    /// Reports each part of the measurement as unused.
    pub(super) fn report_unused(&self, report: &mut dyn FnMut(MeasurementReport)) {
        self.reports([None; 2]).into_iter().flatten().for_each(report);
    }

    /// Whether `other` is from the same sensor. All position fixes count as one, and so do all velocity fixes
    /// and all custom measurements.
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
#[derive(Clone, Copy, Debug)]
pub(super) struct Waiting<X> {
    /// In the order in which they came, with the free slots at the end. There are enough for all six sensors, and
    /// one for a measurement that is one too many.
    slots: [Option<Stamped<X>>; 7 * PER_SENSOR + 1],
}

impl<X> Default for Waiting<X> {
    fn default() -> Self {
        Self {
            slots: [const { None }; 7 * PER_SENSOR + 1],
        }
    }
}

impl<X: Copy> Waiting<X> {
    /// Adds a measurement. If its sensor now has five, the latest of them is removed and returned.
    pub(super) fn insert(&mut self, stamped: Stamped<X>) -> Option<Stamped<X>> {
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
    pub(super) fn take_oldest_until(&mut self, time: Micros) -> Option<Stamped<X>> {
        let (oldest, stamped) = self.waiting().min_by_key(|(_, stamped)| stamped.measured_at)?;
        if stamped.measured_at > time {
            return None;
        }
        self.remove(oldest)
    }

    /// The measurements in the order in which they came, each with the index of its slot.
    fn waiting(&self) -> impl Iterator<Item = (usize, &Stamped<X>)> {
        let slots = self.slots.iter().enumerate();
        slots.filter_map(|(index, slot)| Some((index, slot.as_ref()?)))
    }

    /// Empties a slot and moves the ones after it up.
    fn remove(&mut self, index: usize) -> Option<Stamped<X>> {
        let from_there = self.slots.get_mut(index..)?;
        from_there.rotate_left(1);
        from_there.last_mut()?.take()
    }
}
