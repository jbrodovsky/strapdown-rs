//! One navigation filter for each aiding sensor, whose solutions are joined into one, and a sensor that has gone wrong
//! left out.

mod share;

use estimate::covariance::{Covariance as _, Dense};
use estimate::exclusion::{FaultDetector, Verdict};
use estimate::filter::{Filter, Update};
use estimate::gaussian::{Ekf, Gaussian};
use estimate::model::LinearMeasurement;
use nalgebra::{Const, Matrix3, Quaternion, SMatrix, SVector, UnitQuaternion, Vector3};

use crate::error::check_more_than_zero;
use crate::{
    Covariance, Ecef, Estimator, Geodetic, MeasurementReport, Micros, NavError, NavSolution, Ned, Quantity, Rot,
    SensorEvent, SensorSample, SourceId, Vec3,
};
use share::sample_shared_among;

/// How far the position, the velocity and the attitude of two solutions are apart along north, east and down, in SI units.
type Apart = SVector<f64, 9>;
/// What one estimator says of that.
type Belief = Gaussian<Apart, Dense<f64, Const<9>>>;

/// The rate at which a fault of the size that the detector is said to find would be missed. Only that size depends on it.
const MISSED_DETECTION_RATE: f64 = 1e-3;

/// A sensor of a vehicle, other than its IMUs. The samples of each are for one of the estimators of a [`FederatedIns`],
/// or for all.
///
/// The enum is `#[non_exhaustive]`, as [`SensorSample`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Sensor {
    /// The receiver of the [`GnssFix`](crate::GnssFix)es.
    ///
    /// These don't say which receiver they are from. Give those of further receivers as a
    /// [`PositionFix`](crate::PositionFix) and a [`VelocityFix`](crate::VelocityFix) with a source of their own.
    Gnss,
    /// The barometer.
    Baro,
    /// The magnetometer.
    Mag,
    /// The airspeed sensor.
    Airspeed,
    /// The range finder.
    Range,
    /// The source of a [`PositionFix`](crate::PositionFix).
    Position(SourceId),
    /// The source of a [`VelocityFix`](crate::VelocityFix).
    Velocity(SourceId),
    /// The source of an [`OdometrySample`](crate::OdometrySample).
    Odometry(SourceId),
    /// The source of a [`WaterSpeedSample`](crate::WaterSpeedSample).
    WaterSpeed(SourceId),
    /// The source of a [`HeadingFix`](crate::HeadingFix).
    Heading(SourceId),
    /// The source of a [`CustomSample`](crate::CustomSample).
    Custom(SourceId),
}

impl Sensor {
    /// The sensor that a sample is from, or `None` if it is from an IMU.
    pub const fn of(sample: &SensorSample) -> Option<Self> {
        match sample {
            SensorSample::Imu(_) | SensorSample::SpareImu(_) | SensorSample::ImuGap { .. } => None,
            SensorSample::Gnss(_) => Some(Self::Gnss),
            SensorSample::Baro(_) => Some(Self::Baro),
            SensorSample::Mag(_) => Some(Self::Mag),
            SensorSample::Airspeed(_) => Some(Self::Airspeed),
            SensorSample::Range(_) => Some(Self::Range),
            SensorSample::Position(fix) => Some(Self::Position(fix.source)),
            SensorSample::Velocity(fix) => Some(Self::Velocity(fix.source)),
            SensorSample::Odometry(sample) => Some(Self::Odometry(sample.source)),
            SensorSample::WaterSpeed(sample) => Some(Self::WaterSpeed(sample.source)),
            SensorSample::Heading(fix) => Some(Self::Heading(fix.source)),
            SensorSample::Custom(sample) => Some(Self::Custom(sample.source())),
        }
    }
}

/// Which estimators of a [`FederatedIns`] a [`Sensor`] is for.
///
/// Two of them can't be named. Both would then count the same data, and the shared solution would count them twice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeardBy {
    /// The one with this number, from 0 on. **A sensor that may go wrong belongs here**: only then can it be left out.
    Local(usize),
    /// All of them, each of which gets the samples with a variance that is as many times as large as there are
    /// estimators. So together they count once. A fault of this sensor is in all of them, and isn't found.
    All,
    /// None. The samples change nothing, and there is no report on them.
    Nobody,
}

/// The settings of a [`FederatedIns`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FederationConfig {
    /// How often a comparison finds a fault although all estimators are as good as they say, from 0 to 1 and neither of these. The default is 1e-6:
    /// at one comparison a second, once in 12 days.
    pub false_alarm_rate: f64,
    /// The time from one comparison to the next. The default is 1 s.
    pub check_interval: Micros,
    /// How long an estimator that was left out has to agree with the others before it takes part again. The default is
    /// 10 s.
    pub probation: Micros,
}

impl Default for FederationConfig {
    fn default() -> Self {
        Self {
            false_alarm_rate: 1e-6,
            check_interval: Micros(1_000_000),
            probation: Micros(10_000_000),
        }
    }
}

/// Navigates with a filter for each aiding sensor, and joins their solutions into one: a federated filter.
///
/// Each of the local estimators is a whole one, usually an [`Ins`](crate::Ins). It gets the data of the IMU, and those of
/// its own sensors. The [solution](Estimator::solution) weighs each by how certain it is. In a single filter, a sensor that goes wrong
/// slowly takes the solution with it, and all its measurements fit. Here it takes its own estimator only,
/// which can then be told from the others.
///
/// # What all have in common
///
/// The local estimators share an IMU and a start. If each were told how good these really are, the joint solution would count
/// them as often as there are estimators, and be too sure of itself. So each of `n` estimators is told that their
/// variances are `n` times as large. This is up to whoever makes them:
/// [`StartSigmas::shared_among`](crate::StartSigmas::shared_among), [`InsConfig::shared_among`](crate::InsConfig::shared_among) and
/// [`CalibrationSigmas::shared_among`](crate::CalibrationSigmas::shared_among) do it.
///
/// Nothing goes back from the joint solution to the local ones, so that a fault stays where it is. It makes the solution
/// somewhat less certain than that of a single filter with the same sensors.
///
/// # Which sensor is for which estimator
///
/// `A` says it: a function from a [`Sensor`] to [`HeardBy`]. No sensor can be for two of them, which would count it twice.
/// One that all need, such as a barometer, can be for all. Give each estimator something that shows its
/// position, or it is soon so uncertain that it adds nothing.
///
/// **Errors that sensors have in common aren't known here**, such as those of the ionosphere in two GNSS receivers. The joint
/// solution takes them to be independent. So it is too sure of itself then, and such an error isn't found.
///
/// # A sensor that goes wrong
///
/// Once per [`check_interval`](FederationConfig::check_interval), the positions, velocities and attitudes of the estimators are
/// compared with how uncertain they say they are, by [`FaultDetector`]. If they are too far apart, and all but one agree, that one is
/// [left out](Self::takes_part). This takes three. If it isn't clear which one is wrong, as with two, all
/// stay, and the solution [states](Self::is_split) how far they are apart as well.
///
/// The [`false_alarm_rate`](FederationConfig::false_alarm_rate) is that of one comparison, and holds if each estimator's errors are as it says.
/// What all have in common makes their differences smaller than they say, so there are fewer false alarms: 0.1 % instead of
/// 5 % in simulated flights with three GNSS receivers.
///
/// In these flights, three filters together were as close to the truth as a single one with all three receivers, and as honest about it.
/// When one receiver drifted off by 7 cm/s, far below the noise of its fixes, it was left out within 30 s. The joint solution
/// was at most 0.8 m off, and the single filter up to 2.5 m.
///
/// An estimator that was left out goes on with its sensors, and takes part again once it has agreed with the others for a
/// [while](FederationConfig::probation). The solution jumps when that changes.
///
/// # When none is left
///
/// If each estimator has been left out, because it was wrong or because it failed on data of the IMU, **there is no solution:
/// all numbers of it are NaN**, and [`takes_part`](Self::takes_part) says `false` for each. The estimators still have finite solutions, but nothing
/// says that one of them is right. Two that agree with each other for the [while](FederationConfig::probation) take part again.
/// One alone doesn't, as there is nothing to compare it with.
///
/// # Cost
///
/// Each of them costs as much as if it were alone. [`solution`](Estimator::solution) also inverts a matrix of nine by nine for
/// each, so don't call it more often than needed.
///
/// # Examples
///
/// Three GNSS receivers, of which any may go wrong, and a barometer:
///
/// ```
/// use strapdown::{Estimator, FederatedIns, FederationConfig, HeardBy, NavError, Sensor};
///
/// fn heard_by(sensor: Sensor) -> HeardBy {
///     match sensor {
///         Sensor::Gnss => HeardBy::Local(0),
///         Sensor::Position(source) | Sensor::Velocity(source) => HeardBy::Local(usize::from(source.0)),
///         Sensor::Baro => HeardBy::All,
///         _ => HeardBy::Nobody,
///     }
/// }
///
/// /// `local` makes an INS from what it is told of the start and of the IMU, both shared among 3.
/// fn navigation<I: Estimator>(local: impl Fn() -> I) -> Result<impl Estimator, NavError> {
///     FederatedIns::new([local(), local(), local()], heard_by, FederationConfig::default())
/// }
/// ```
#[derive(Clone, Debug)]
pub struct FederatedIns<I, A, const LOCALS: usize> {
    locals: [Local<I>; LOCALS],
    heard_by: A,
    config: FederationConfig,
    detector: FaultDetector<Apart, LOCALS>,
    /// The end of the newest IMU data.
    now: Micros,
    next_check: Micros,
    is_split: bool,
}

/// An estimator, and whether it is believed.
#[derive(Clone, Debug)]
struct Local<I> {
    estimator: I,
    /// Since when it has been left out. `None` if it takes part.
    left_out_since: Option<Micros>,
    /// Whether it failed on the newest data of an IMU where another didn't. What it says is then of an earlier time.
    has_failed: bool,
    /// When it last contradicted the others.
    wrong_at: Micros,
}

impl<I> Local<I> {
    const fn takes_part(&self) -> bool {
        self.left_out_since.is_none()
    }

    fn leave_out(&mut self, now: Micros) {
        self.left_out_since.get_or_insert(now);
        self.wrong_at = now;
    }
}

/// The solution of one estimator, and what each says of how far it is from that.
struct Beliefs<const LOCALS: usize> {
    reference: NavSolution,
    to_ecef: Rot<Ned, Ecef>,
    of_each: [Option<Belief>; LOCALS],
}

impl<const LOCALS: usize> Beliefs<LOCALS> {
    /// Those of the estimators for which `wanted` holds.
    fn chosen(&self, wanted: impl Fn(usize) -> bool) -> [Option<&Belief>; LOCALS] {
        let mut chosen = self.of_each.each_ref().map(Option::as_ref);
        for (index, belief) in chosen.iter_mut().enumerate() {
            if !wanted(index) {
                *belief = None;
            }
        }
        chosen
    }
}

impl<I: Estimator, A: Fn(Sensor) -> HeardBy, const LOCALS: usize> FederatedIns<I, A, LOCALS> {
    /// Navigates with these estimators, which start at the same time. `heard_by` says which sensor is for which. All of
    /// them take part at first.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if there is no estimator or there are more than 255, or if a setting can't be used, and
    /// [`NavError::Filter`] for a [false-alarm rate](FederationConfig::false_alarm_rate) that is none.
    pub fn new(locals: [I; LOCALS], heard_by: A, config: FederationConfig) -> Result<Self, NavError> {
        if LOCALS == 0 || u8::try_from(LOCALS).is_err() {
            return Err(NavError::Invalid {
                what: "number of estimators in a federated ins",
            });
        }
        check_more_than_zero(config.check_interval.as_seconds(), "check interval of a federated ins")?;
        Ok(Self {
            locals: locals.map(|estimator| Local {
                estimator,
                left_out_since: None,
                has_failed: false,
                wrong_at: Micros(0),
            }),
            heard_by,
            config,
            detector: FaultDetector::new(config.false_alarm_rate, MISSED_DETECTION_RATE)?,
            now: Micros(0),
            next_check: config.check_interval,
            is_split: false,
        })
    }

    /// Whether the estimator with this number is part of the solution. `false` if there is none.
    pub fn takes_part(&self, local: usize) -> bool {
        self.locals.get(local).is_some_and(Local::takes_part)
    }

    /// Since when the estimator with this number has been left out of the solution. `None` if it [takes part](Self::takes_part), or if
    /// there is none.
    ///
    /// It is the time of the comparison, or of the data of an IMU, that showed the fault. The sensor went wrong before that.
    pub fn left_out_since(&self, local: usize) -> Option<Micros> {
        self.locals.get(local).and_then(|local| local.left_out_since)
    }

    /// Whether no estimator takes part, so that there is no solution.
    fn is_nobody_left(&self) -> bool {
        self.locals.iter().all(|local| !local.takes_part())
    }

    /// Whether the estimators that take part contradicted each other in the last comparison, and it isn't known which one is
    /// wrong. The covariances of the solution then also hold how far they are apart.
    pub const fn is_split(&self) -> bool {
        self.is_split
    }

    /// The estimator with this number, or `None` if there is none.
    pub fn estimator(&self, local: usize) -> Option<&I> {
        self.locals.get(local).map(|local| &local.estimator)
    }

    /// Gives data of an IMU to each. One that fails where another doesn't is left out.
    fn give_motion(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let outcomes = self
            .locals
            .each_mut()
            .map(|local| local.estimator.handle(event, report));
        if let (Some(error), false) = (first_error(&outcomes), outcomes.iter().any(Result::is_ok)) {
            return Err(error);
        }
        for (local, outcome) in self.locals.iter_mut().zip(&outcomes) {
            local.has_failed = outcome.is_err();
            if local.has_failed {
                local.leave_out(event.measured_at);
            }
        }
        Ok(())
    }

    /// Gives a sample of a sensor to whom it is for.
    fn give_measurement(
        &mut self,
        sensor: Sensor,
        event: &SensorEvent,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        match (self.heard_by)(sensor) {
            HeardBy::Nobody => Ok(()),
            HeardBy::Local(index) => {
                let missing = NavError::Invalid {
                    what: "number of an estimator of a federated ins",
                };
                self.locals
                    .get_mut(index)
                    .ok_or(missing)?
                    .estimator
                    .handle(event, report)
            }
            HeardBy::All if LOCALS > 1 && matches!(sensor, Sensor::Custom(_)) => Err(NavError::Invalid {
                what: "a custom measurement can only be routed to one local estimator",
            }),
            HeardBy::All => {
                let sample = sample_shared_among(&event.sample, u8::try_from(LOCALS).unwrap_or(u8::MAX));
                self.for_each(|estimator| estimator.handle(&SensorEvent { sample, ..*event }, report))
            }
        }
    }

    /// Each estimator does `act`, also after one has failed. Returns the first error.
    fn for_each(&mut self, mut act: impl FnMut(&mut I) -> Result<(), NavError>) -> Result<(), NavError> {
        let outcomes = self.locals.each_mut().map(|local| act(&mut local.estimator));
        first_error(&outcomes).map_or(Ok(()), Err)
    }

    /// Compares the estimators, leaves out one that is wrong, and lets one take part again that has been good for long
    /// enough.
    fn compare(&mut self, now: Micros) -> Result<(), NavError> {
        let Some(beliefs) = self.beliefs() else {
            return Ok(());
        };
        for (local, belief) in self.locals.iter_mut().zip(&beliefs.of_each) {
            if belief.is_none() {
                local.leave_out(now);
            }
        }
        let verdict = self.verdict(&beliefs, None)?;
        if let Verdict::Excluded(wrong) = verdict
            && let Some(local) = self.locals.get_mut(wrong)
        {
            local.leave_out(now);
        }
        self.is_split = verdict == Verdict::Unidentified;
        for candidate in 0..LOCALS {
            self.reconsider(candidate, &beliefs, now)?;
        }
        Ok(())
    }

    /// Whether the estimators that take part agree, and `candidate` with them. If none takes part, a candidate is compared
    /// with all others.
    fn verdict(&self, beliefs: &Beliefs<LOCALS>, candidate: Option<usize>) -> Result<Verdict, NavError> {
        let with_all = candidate.is_some() && self.is_nobody_left();
        let chosen = beliefs.chosen(|index| with_all || self.takes_part(index) || candidate == Some(index));
        if chosen.iter().all(Option::is_none) {
            return Ok(Verdict::Unchecked);
        }
        Ok(self.detector.check(&chosen)?.verdict())
    }

    /// Compares one that was left out with the others.
    fn reconsider(&mut self, candidate: usize, beliefs: &Beliefs<LOCALS>, now: Micros) -> Result<(), NavError> {
        if self.takes_part(candidate) {
            return Ok(());
        }
        let is_there = beliefs.of_each.get(candidate).is_some_and(Option::is_some);
        let agrees = is_there
            && match self.verdict(beliefs, Some(candidate))? {
                Verdict::NoFault => true,
                // Of those that were all left out, the others agree.
                Verdict::Excluded(wrong) => self.is_nobody_left() && wrong != candidate,
                _ => false,
            };
        if let Some(local) = self.locals.get_mut(candidate) {
            if !agrees {
                local.wrong_at = now;
            }
            let good_for = now.since(local.wrong_at).unwrap_or_default();
            if agrees && good_for >= self.config.probation {
                local.left_out_since = None;
            }
        }
        Ok(())
    }

    /// What each estimator says that hasn't failed, or `None` if none has a finite solution.
    fn beliefs(&self) -> Option<Beliefs<LOCALS>> {
        let solutions = self.locals.each_ref().map(|local| local.estimator.solution());
        let place = |solution: &NavSolution| Geodetic::from_ecef(&solution.position).ok();
        let (reference, place) = solutions
            .iter()
            .find_map(|solution| place(solution).map(|place| (*solution, place)))?;
        let to_ecef = place.ned_to_ecef();
        let mut of_each = [const { None }; LOCALS];
        for ((belief, local), solution) in of_each.iter_mut().zip(&self.locals).zip(&solutions) {
            if local.has_failed {
                continue;
            }
            let apart = apart(solution, &reference, to_ecef.inverse());
            *belief = Dense::new(local.estimator.joint_covariance())
                .and_then(|covariance| Gaussian::new(apart, covariance))
                .ok();
        }
        Some(Beliefs {
            reference,
            to_ecef,
            of_each,
        })
    }

    /// The solution of the estimators that take part, with its joint covariance, or `None` if none does or none has one.
    fn joined(&self) -> Option<(NavSolution, SMatrix<f64, 9, 9>)> {
        let beliefs = self.beliefs()?;
        let chosen = beliefs.chosen(|index| self.takes_part(index));
        let fused = fuse(chosen.iter().copied().flatten())?;
        let mut covariance = fused.covariance().dense();
        if self.is_split {
            covariance += spread(chosen.iter().copied().flatten(), fused.mean());
        }
        let moved = moved(&beliefs.reference, beliefs.to_ecef, fused.mean(), &covariance);
        Some((self.with_shared_biases(&moved, &chosen), covariance))
    }

    /// `solution` with the biases that the `chosen` ones have found on average, where one counts the more the better it
    /// knows its attitude.
    fn with_shared_biases(&self, solution: &NavSolution, chosen: &[Option<&Belief>; LOCALS]) -> NavSolution {
        let mut shared = NavSolution {
            accel_bias: Vec3::zeros(),
            gyro_bias: Vec3::zeros(),
            ..*solution
        };
        let mut total = 0.0;
        for (local, belief) in self.locals.iter().zip(chosen) {
            let Some(belief) = belief else { continue };
            let own = local.estimator.solution();
            let weight = 1.0 / belief.covariance().dense().fixed_view::<3, 3>(6, 6).trace();
            shared.accel_bias = shared.accel_bias + own.accel_bias * weight;
            shared.gyro_bias = shared.gyro_bias + own.gyro_bias * weight;
            total += weight;
        }
        shared.accel_bias = shared.accel_bias / total;
        shared.gyro_bias = shared.gyro_bias / total;
        shared
    }
}

impl<I: Estimator, A: Fn(Sensor) -> HeardBy, const LOCALS: usize> Estimator for FederatedIns<I, A, LOCALS> {
    /// Gives the data of an IMU to each estimator, and a sample of another sensor to whom it is for. `report` gets the reports
    /// of all of them, so several on a sample that is for [all](HeardBy::All).
    ///
    /// # Errors
    ///
    /// For the data of an IMU, returns the first error if each estimator fails. If only some do, these are left out. For
    /// another sample, returns the first error, or [`NavError::Invalid`] if it is for an estimator that isn't there.
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        if let Some(sensor) = Sensor::of(&event.sample) {
            return self.give_measurement(sensor, event, report);
        }
        self.give_motion(event, report)?;
        if !matches!(event.sample, SensorSample::Imu(_)) {
            return Ok(());
        }
        self.now = event.measured_at;
        if self.now < self.next_check {
            return Ok(());
        }
        self.next_check = Micros(self.now.0.saturating_add(self.config.check_interval.0));
        self.compare(self.now)
    }

    /// The solution of all estimators that take part. The biases are an average. **All of it is NaN if
    /// [none takes part](FederatedIns#when-none-is-left)**, or none of them has a solution.
    fn solution(&self) -> NavSolution {
        self.joined().map_or_else(|| lost(self.now), |(solution, _)| solution)
    }

    fn joint_covariance(&self) -> SMatrix<f64, 9, 9> {
        self.joined()
            .map_or_else(|| SMatrix::repeat(f64::NAN), |(_, covariance)| covariance)
    }

    fn finish(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.for_each(|estimator| estimator.finish(report))
    }
}

/// The solution of no estimator.
fn lost(time: Micros) -> NavSolution {
    let nothing = Vector3::repeat(f64::NAN);
    let unknown = Matrix3::repeat(f64::NAN);
    NavSolution {
        time,
        position: Vec3::from_si(nothing),
        velocity: Vec3::from_si(nothing),
        attitude: Rot::from_raw(UnitQuaternion::new_unchecked(Quaternion::from(nothing.push(f64::NAN)))),
        accel_bias: Vec3::from_si(nothing),
        gyro_bias: Vec3::from_si(nothing),
        position_covariance: Covariance::from_si(unknown),
        velocity_covariance: Covariance::from_si(unknown),
        attitude_covariance: Covariance::from_si(unknown),
    }
}

fn first_error(outcomes: &[Result<(), NavError>]) -> Option<NavError> {
    outcomes.iter().find_map(|outcome| outcome.err())
}

/// How far `solution` is from `reference`.
fn apart(solution: &NavSolution, reference: &NavSolution, to_ned: Rot<Ecef, Ned>) -> Apart {
    let position = to_ned * (solution.position - reference.position);
    let velocity = to_ned * (solution.velocity - reference.velocity);
    let turn = solution.attitude.raw() * reference.attitude.raw().inverse();
    let mut apart = Apart::zeros();
    apart.fixed_rows_mut::<3>(0).copy_from(position.si());
    apart.fixed_rows_mut::<3>(3).copy_from(velocity.si());
    apart
        .fixed_rows_mut::<3>(6)
        .copy_from(&(to_ned.raw() * turn.scaled_axis()));
    apart
}

/// `reference`, moved by this much, and with this covariance.
fn moved(reference: &NavSolution, to_ecef: Rot<Ned, Ecef>, by: &Apart, covariance: &SMatrix<f64, 9, 9>) -> NavSolution {
    let part = |start: usize| -> Vector3<f64> { by.fixed_rows::<3>(start).into_owned() };
    let turn = UnitQuaternion::from_scaled_axis(to_ecef.raw() * part(6));
    NavSolution {
        position: reference.position + to_ecef * Vec3::from_si(part(0)),
        velocity: reference.velocity + to_ecef * Vec3::from_si(part(3)),
        attitude: Rot::from_raw(turn * reference.attitude.raw()),
        position_covariance: block(covariance, 0),
        velocity_covariance: block(covariance, 3),
        attitude_covariance: block(covariance, 6),
        ..*reference
    }
}

fn block<Q: Quantity>(covariance: &SMatrix<f64, 9, 9>, start: usize) -> Covariance<Ned, Q> {
    Covariance::from_si(covariance.fixed_view::<3, 3>(start, start).into_owned())
}

/// What independent `beliefs` say together: each takes the next one for a measurement of the same.
fn fuse<'a>(mut beliefs: impl Iterator<Item = &'a Belief>) -> Option<Belief> {
    let first = beliefs.next()?;
    let mut filter = Ekf::new(*first.mean(), first.covariance().clone()).ok()?;
    for belief in beliefs {
        let model = LinearMeasurement::new(SMatrix::identity(), belief.covariance().dense()).ok()?;
        filter.update(&model, belief.mean()).ok()?;
    }
    Some(filter.belief().clone())
}

/// The mean square of how far the `beliefs` are from their `mean`.
fn spread<'a>(beliefs: impl Iterator<Item = &'a Belief>, mean: &Apart) -> SMatrix<f64, 9, 9> {
    let (sum, count) = beliefs.fold((SMatrix::zeros(), 0.0), |(sum, count), belief| {
        let off = belief.mean() - mean;
        (sum + off * off.transpose(), count + 1.0)
    });
    sum / count
}

#[cfg(test)]
mod tests;
