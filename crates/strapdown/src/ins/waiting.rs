//! Measurements that wait for the IMU data that cover them.

use core::mem;

use uom::si::f64::Velocity;

use super::gates::Decision;
use super::level::MeanForce;
use super::rest::Standing;
use crate::{
    AirspeedSample, BaroSample, FixVelocity, GnssFix, MagSample, MeasurementKind, MeasurementReport, Micros, NavError,
    OdometrySample, Outcome, PositionFix, Reading, VelocityFix, WaterSpeedSample,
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
    /// Its speeds are fused, each by itself, and its turn rate isn't.
    Odometry(OdometrySample),
    WaterSpeed(WaterSpeedSample),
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
            Self::Odometry(sample) => sample.check(),
            Self::WaterSpeed(sample) => sample.check(),
            Self::Standing(_) | Self::Gravity(_) | Self::Custom { .. } => Ok(()),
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
            Self::Odometry(sample) => speeds(MeasurementKind::Odometry(sample.source), sample.forward, sample.right),
            Self::WaterSpeed(sample) => {
                speeds(MeasurementKind::WaterSpeed(sample.source), sample.forward, sample.right)
            }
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

/// The parts of a measurement of these two speeds, for those that were measured.
const fn speeds(
    kind: MeasurementKind,
    forward: Option<Reading<Velocity>>,
    right: Option<Reading<Velocity>>,
) -> [Option<(MeasurementKind, u8)>; 2] {
    let forward = if forward.is_some() { Some((kind, 1)) } else { None };
    let right = if right.is_some() { Some((kind, 1)) } else { None };
    [forward, right]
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
}

impl<X> Measurement<X> {
    /// The row of [`Waiting`] for the sensor of this measurement. All position fixes count as one sensor, and so do all
    /// velocity fixes together with the odometry and the speeds through the water, and all custom measurements. What the INS makes itself never waits, and has no row.
    const fn row(&self) -> Option<usize> {
        match self {
            Self::Gnss(_) => Some(0),
            Self::Baro(_) => Some(1),
            Self::Mag(_) => Some(2),
            Self::Airspeed { .. } => Some(3),
            Self::Position(_) => Some(4),
            Self::Velocity(_) | Self::Odometry(_) | Self::WaterSpeed(_) => Some(5),
            Self::Custom { .. } => Some(6),
            Self::Standing(_) | Self::Gravity(_) => None,
        }
    }
}

/// The sensors whose measurements can wait: as many as [`Measurement::row`] has rows.
const SENSORS: usize = 7;

/// A measurement that waits, and the how-manieth it was to come.
#[derive(Clone, Copy, Debug)]
struct Arrived<X> {
    stamped: Stamped<X>,
    arrival: u64,
}

impl<X> Arrived<X> {
    /// Orders by the stamp, and those with the same stamp as they came.
    const fn order(&self) -> (Micros, u64) {
        (self.stamped.measured_at, self.arrival)
    }
}

/// Measurements from later than the current time, until there are IMU data that cover them: up to `AHEAD` of each
/// sensor, so that a fast one leaves room for the others.
///
/// When a sensor has too many, the one with the latest stamp goes, not the oldest. The oldest is the
/// next to be fused, while one stamped far ahead by mistake is never the oldest: a few of those
/// would fill every slot and keep out all good ones.
#[derive(Clone, Copy, Debug)]
pub(super) struct Waiting<X, const AHEAD: usize> {
    /// A row for each sensor, in no order.
    slots: [[Option<Arrived<X>>; AHEAD]; SENSORS],
    /// How many measurements have come to wait.
    arrivals: u64,
}

impl<X, const AHEAD: usize> Default for Waiting<X, AHEAD> {
    fn default() -> Self {
        Self {
            slots: [const { [const { None }; AHEAD] }; SENSORS],
            arrivals: 0,
        }
    }
}

impl<X: Copy, const AHEAD: usize> Waiting<X, AHEAD> {
    /// Adds a measurement. If its sensor then has one too many, the latest of them is removed and returned: of two
    /// with the same stamp, the one that came last.
    pub(super) fn insert(&mut self, stamped: Stamped<X>) -> Option<Stamped<X>> {
        let Some(row) = stamped.measurement.row().and_then(|row| self.slots.get_mut(row)) else {
            return Some(stamped);
        };
        let arrived = Arrived {
            stamped,
            arrival: self.arrivals,
        };
        self.arrivals = self.arrivals.wrapping_add(1);
        if let Some(free) = row.iter_mut().find(|slot| slot.is_none()) {
            *free = Some(arrived);
            return None;
        }
        let latest = row.iter_mut().flatten().max_by_key(|other| other.order());
        match latest {
            Some(latest) if latest.order() > arrived.order() => Some(mem::replace(latest, arrived).stamped),
            _ => Some(stamped),
        }
    }

    /// Removes and returns the oldest measurement, if it is no later than `time`. Of several with the same stamp, it
    /// is the one that came first.
    pub(super) fn take_oldest_until(&mut self, time: Micros) -> Option<Stamped<X>> {
        let waiting = self.slots.iter_mut().flatten();
        let oldest = waiting
            .filter(|slot| slot.is_some())
            .min_by_key(|slot| slot.as_ref().map(Arrived::order))?;
        if oldest.as_ref()?.stamped.measured_at > time {
            return None;
        }
        oldest.take().map(|arrived| arrived.stamped)
    }

    /// The same measurements with room for `OTHER` of each sensor, as if they had come there in the same order. What
    /// has no room there is reported as unused.
    pub(super) fn with_room<const OTHER: usize>(
        mut self,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Waiting<X, OTHER> {
        let mut other = Waiting::default();
        while let Some(stamped) = self.take_first_to_come() {
            if let Some(dropped) = other.insert(stamped) {
                dropped.report_unused(report);
            }
        }
        other
    }

    /// Removes and returns the measurement that came first.
    fn take_first_to_come(&mut self) -> Option<Stamped<X>> {
        let waiting = self.slots.iter_mut().flatten();
        let first = waiting
            .filter(|slot| slot.is_some())
            .min_by_key(|slot| slot.as_ref().map(|arrived| arrived.arrival))?;
        first.take().map(|arrived| arrived.stamped)
    }
}
