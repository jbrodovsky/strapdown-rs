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

/// A measurement of one sensor that waits, and the how-manieth of all it was to come.
#[derive(Clone, Copy, Debug)]
struct Arrived<S> {
    measured_at: Micros,
    arrival: u64,
    sample: S,
}

/// Which of the measurements that wait is the first.
#[derive(Clone, Copy, Debug)]
enum First {
    /// The one with the oldest stamp, and of those with the same stamp the one that came first.
    Measured,
    /// The one that came first, whatever its stamp.
    Come,
}

impl First {
    /// What the first measurement has the least of.
    const fn order<S>(self, arrived: &Arrived<S>) -> (Micros, u64) {
        match self {
            Self::Measured => (arrived.measured_at, arrived.arrival),
            Self::Come => (Micros(0), arrived.arrival),
        }
    }
}

/// Up to `AHEAD` measurements of one sensor, in no order.
#[derive(Clone, Copy, Debug)]
struct Row<S, const AHEAD: usize>([Option<Arrived<S>>; AHEAD]);

impl<S, const AHEAD: usize> Row<S, AHEAD> {
    const EMPTY: Self = Self([const { None }; AHEAD]);

    /// Adds a measurement. If there is one too many then, the latest of them is removed and returned.
    fn insert(&mut self, arrived: Arrived<S>) -> Option<Arrived<S>> {
        if let Some(free) = self.0.iter_mut().find(|slot| slot.is_none()) {
            *free = Some(arrived);
            return None;
        }
        let latest = self
            .0
            .iter_mut()
            .flatten()
            .max_by_key(|other| First::Measured.order(other));
        match latest {
            Some(latest) if First::Measured.order(latest) > First::Measured.order(&arrived) => {
                Some(mem::replace(latest, arrived))
            }
            _ => Some(arrived),
        }
    }

    /// The order of the `first` measurement.
    fn order_of(&self, first: First) -> Option<(Micros, u64)> {
        self.0.iter().flatten().map(|arrived| first.order(arrived)).min()
    }

    /// Removes and returns the measurement with this arrival.
    fn take(&mut self, arrival: u64) -> Option<Arrived<S>> {
        let is_it = |slot: &&mut Option<Arrived<S>>| slot.as_ref().is_some_and(|arrived| arrived.arrival == arrival);
        self.0.iter_mut().find(is_it)?.take()
    }
}

/// A measurement that takes much memory: a position or a velocity with its covariance.
#[derive(Clone, Copy, Debug)]
enum Large {
    Gnss(GnssFix),
    Position(PositionFix),
    Velocity(VelocityFix),
    Odometry(OdometrySample),
    WaterSpeed(WaterSpeedSample),
}

/// A measurement that takes little memory.
#[derive(Clone, Copy, Debug)]
enum Small {
    Baro(BaroSample),
    Mag(MagSample),
    Airspeed { sample: AirspeedSample, slips: bool },
}

/// A custom measurement with what the INS asked it before.
#[derive(Clone, Copy, Debug)]
struct Custom<X> {
    measurement: X,
    kind: MeasurementKind,
    degrees_of_freedom: u8,
}

/// A measurement by the size of its slot, with the row for its sensor.
enum BySize<X> {
    Large(usize, Large),
    Small(usize, Small),
    Custom(Custom<X>),
}

impl<X> Measurement<X> {
    /// This by its size, or `None` for what the INS makes itself, which never waits.
    fn by_size(self) -> Option<BySize<X>> {
        Some(match self {
            Self::Gnss(fix) => BySize::Large(0, Large::Gnss(fix)),
            Self::Position(fix) => BySize::Large(1, Large::Position(fix)),
            Self::Velocity(fix) => BySize::Large(2, Large::Velocity(fix)),
            Self::Odometry(sample) => BySize::Large(2, Large::Odometry(sample)),
            Self::WaterSpeed(sample) => BySize::Large(2, Large::WaterSpeed(sample)),
            Self::Baro(sample) => BySize::Small(0, Small::Baro(sample)),
            Self::Mag(sample) => BySize::Small(1, Small::Mag(sample)),
            Self::Airspeed { sample, slips } => BySize::Small(2, Small::Airspeed { sample, slips }),
            Self::Custom {
                measurement,
                kind,
                degrees_of_freedom,
            } => BySize::Custom(Custom {
                measurement,
                kind,
                degrees_of_freedom,
            }),
            Self::Standing(_) | Self::Gravity(_) => return None,
        })
    }
}

impl<X> From<Large> for Measurement<X> {
    fn from(measured: Large) -> Self {
        match measured {
            Large::Gnss(fix) => Self::Gnss(fix),
            Large::Position(fix) => Self::Position(fix),
            Large::Velocity(fix) => Self::Velocity(fix),
            Large::Odometry(sample) => Self::Odometry(sample),
            Large::WaterSpeed(sample) => Self::WaterSpeed(sample),
        }
    }
}

impl<X> From<Small> for Measurement<X> {
    fn from(measured: Small) -> Self {
        match measured {
            Small::Baro(sample) => Self::Baro(sample),
            Small::Mag(sample) => Self::Mag(sample),
            Small::Airspeed { sample, slips } => Self::Airspeed { sample, slips },
        }
    }
}

impl<X> From<Custom<X>> for Measurement<X> {
    fn from(custom: Custom<X>) -> Self {
        Self::Custom {
            measurement: custom.measurement,
            kind: custom.kind,
            degrees_of_freedom: custom.degrees_of_freedom,
        }
    }
}

impl<X, S: Into<Measurement<X>>> From<Arrived<S>> for Stamped<X> {
    fn from(arrived: Arrived<S>) -> Self {
        Self {
            measured_at: arrived.measured_at,
            measurement: arrived.sample.into(),
        }
    }
}

/// Measurements from later than the current time, until there are IMU data that cover them: up to `AHEAD` of each
/// sensor, so that a fast one leaves room for the others.
///
/// All position fixes count as one sensor, and so do all velocity fixes together with the odometry and the speeds through
/// the water, and all custom measurements. Large measurements and small ones have slots of their own size, because a
/// pressure in the slot of a fix would waste most of it.
///
/// When a sensor has too many, the one with the latest stamp goes, not the oldest. The oldest is the
/// next to be fused, while one stamped far ahead by mistake is never the oldest: a few of those
/// would fill every slot and keep out all good ones.
#[derive(Clone, Copy, Debug)]
pub(super) struct Waiting<X, const AHEAD: usize> {
    /// Fixes of the GNSS receiver, positions, and what measures a velocity.
    large: [Row<Large, AHEAD>; 3],
    /// Of the barometer, the magnetometer and the airspeed sensor.
    small: [Row<Small, AHEAD>; 3],
    custom: Row<Custom<X>, AHEAD>,
    /// How many measurements have come to wait.
    arrivals: u64,
}

impl<X, const AHEAD: usize> Default for Waiting<X, AHEAD> {
    fn default() -> Self {
        Self {
            large: [Row::EMPTY; 3],
            small: [Row::EMPTY; 3],
            custom: Row::EMPTY,
            arrivals: 0,
        }
    }
}

impl<X: Copy, const AHEAD: usize> Waiting<X, AHEAD> {
    /// Adds a measurement. If its sensor then has one too many, the latest of them is removed and returned: of two
    /// with the same stamp, the one that came last. What the INS makes itself never waits, and is returned.
    pub(super) fn insert(&mut self, stamped: Stamped<X>) -> Option<Stamped<X>> {
        let (measured_at, arrival) = (stamped.measured_at, self.arrivals);
        let Some(measured) = stamped.measurement.by_size() else {
            return Some(stamped);
        };
        self.arrivals = self.arrivals.wrapping_add(1);
        match measured {
            BySize::Large(row, sample) => insert_into(
                &mut self.large,
                row,
                Arrived {
                    measured_at,
                    arrival,
                    sample,
                },
            ),
            BySize::Small(row, sample) => insert_into(
                &mut self.small,
                row,
                Arrived {
                    measured_at,
                    arrival,
                    sample,
                },
            ),
            BySize::Custom(sample) => self
                .custom
                .insert(Arrived {
                    measured_at,
                    arrival,
                    sample,
                })
                .map(Stamped::from),
        }
    }

    /// Removes and returns the oldest measurement, if it is no later than `time`. Of several with the same stamp, it
    /// is the one that came first.
    pub(super) fn take_oldest_until(&mut self, time: Micros) -> Option<Stamped<X>> {
        let (measured_at, arrival) = self.order_of(First::Measured)?;
        if measured_at > time {
            return None;
        }
        self.take(arrival)
    }

    /// The same measurements with room for `OTHER` of each sensor, as if they had come there in the same order. What
    /// has no room there is reported as unused.
    pub(super) fn with_room<const OTHER: usize>(
        mut self,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Waiting<X, OTHER> {
        let mut other = Waiting::default();
        while let Some((_, arrival)) = self.order_of(First::Come) {
            let Some(stamped) = self.take(arrival) else { break };
            if let Some(dropped) = other.insert(stamped) {
                dropped.report_unused(report);
            }
        }
        other
    }

    /// The order of the `first` measurement of all sensors.
    fn order_of(&self, first: First) -> Option<(Micros, u64)> {
        let large = self.large.iter().filter_map(|row| row.order_of(first));
        let small = self.small.iter().filter_map(|row| row.order_of(first));
        large.chain(small).chain(self.custom.order_of(first)).min()
    }

    /// Removes and returns the measurement with this arrival, which no other has.
    fn take(&mut self, arrival: u64) -> Option<Stamped<X>> {
        if let Some(large) = self.large.iter_mut().find_map(|row| row.take(arrival)) {
            return Some(large.into());
        }
        if let Some(small) = self.small.iter_mut().find_map(|row| row.take(arrival)) {
            return Some(small.into());
        }
        self.custom.take(arrival).map(Stamped::from)
    }
}

/// Adds a measurement to the row of its sensor, and returns what has no room there any more.
fn insert_into<X, S: Into<Measurement<X>>, const AHEAD: usize>(
    rows: &mut [Row<S, AHEAD>; 3],
    row: usize,
    arrived: Arrived<S>,
) -> Option<Stamped<X>> {
    let dropped = match rows.get_mut(row) {
        Some(row) => row.insert(arrived),
        None => Some(arrived),
    };
    dropped.map(Stamped::from)
}
