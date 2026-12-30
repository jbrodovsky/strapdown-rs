//! Which parts of a navigation solution can be trusted.
//!
//! An [`Estimator`](crate::Estimator) always gives a solution, however wrong it is. A [`NavHealth`] takes in the
//! solutions and the [`MeasurementReport`]s of any estimator, and says of each [`NavQuantity`] whether it can be trusted.
//! If it can't, the [`Doubt`] says why.
//!
//! # A doubt has to last
//!
//! **A [`NavHealth`] answers for the moment, and doesn't remember what it said before.** Whoever acts on a doubt has to
//! wait until it has lasted for some seconds, or it acts for nothing. In simulation, with limits of 1.5 m for position and
//! height, and an estimator that adds no [lasting errors](crate::LastingGnssError):
//!
//! | Flights | How often the answer changed | Shortest answer |
//! |---|---|---|
//! | 40 hovers of 10 minutes, nothing wrong | one doubt about the position and two about the height in all | 1 s |
//! | A hover of 4 minutes with a fix every 5 s | for the position, up to 91 times in one flight | 0.4 s |
//! | A gentle weave of 7 minutes with 20 uT on board | for the position up to 30 times in one flight, for the height 50 | 0.05 s |
//!
//! The first are good fixes that were rejected by chance. That is one false doubt in about two hours.
//!
//! # The heading without a magnetometer
//!
//! Fixes show the heading too, if the vehicle accelerates: a filter whose heading is off expects the change of the
//! velocity in the wrong direction. A fix counts for that if the velocity along the ground is more than 2 m/s from its
//! mean over the last 10 s or so. If the filter and the receiver disagree, so that a fix is
//! [rejected or forced](Outcome), it doesn't count, and that mean begins anew.
//!
//! In simulation, a hover of ten minutes left the heading 43 degrees off (RMS). One push to 3, 5 or 10 m/s within 4 s
//! then showed it in half of the flights, and there it was 2 to 5 degrees off, 12 in the worst. In the others, fixes
//! were rejected, and the heading was still 15 to 21 degrees off after 20 s, 62 in the worst. So it is right to doubt it
//! until the vehicle accelerates again.
//!
//! **Accelerate briskly to find a heading that is lost.** The filter follows a slow push without rejecting anything. After
//! one to 10 m/s within 20 s, the heading was trusted in 99 of 100 flights, and in 19 of them while it was more than 15
//! degrees off, for up to 69 s and by 40 in the worst.
//!
//! # Fixes that aren't from GNSS
//!
//! A [`PositionFix`](crate::PositionFix), or any other report of [`MeasurementKind::Position`], shows what the position
//! of a GNSS fix shows, and one of [`MeasurementKind::Velocity`] what its velocity shows, from the first one that is
//! fused on. So a vehicle that has lost GNSS can still trust its position. All sources of a position are judged as one,
//! and all of a velocity: if half of their last ten measurements were rejected, none of them counts. A position
//! [without a height](crate::PositionFix::has_height) is judged apart from those that have one, and doesn't show one.
//! But a [`PlanarNavigator`](crate::PlanarNavigator) takes the height of the ground for granted, and states a variance of
//! exactly zero for it. With such a solution, a position shows the height even if it has none, as nothing else is left to
//! measure.
//!
//! Positions don't show the heading, because many are too coarse for that. A [`MeasurementKind::Heading`] does, and
//! [`MeasurementKind::Odometry`] shows the velocity. A [`MeasurementKind::Range`] shows the height. A vehicle that
//! [stands still](MeasurementKind::StandingStill) shows its velocity too, as a fix does. A [`MeasurementKind::Custom`]
//! shows nothing here.
//!
//! # What it can't see
//!
//! **A magnetic field that comes on board in a hover.** The magnetometer goes on being fused, so the heading counts as
//! measured, and the stated deviation doesn't grow. In 100 simulated hovers, 5 uT across the Earth's field left the
//! heading 15 degrees off (RMS), and 22 in the worst, with 2.6 stated. Nothing in the solution shows it. In the reports,
//! the [NIS](MeasurementReport::nis) of the headings changes, but other things change it as much. This is the largest
//! mean over a second in any of 100 flights:
//!
//! | In the hover | Largest NIS |
//! |---|---|
//! | Nothing | 0.05 |
//! | 5 uT that come at once | 1.4 |
//! | 5 uT that build up over a minute | 0.3 |
//! | A turn at 20 degrees per second, with a magnetometer that is calibrated to 1 uT | 0.2 |
//! | The same, calibrated to 3 uT | 1.2 |
//!
//! A filter that [allows for 5 uT](crate::InsConfig::unmodeled_magnetic_field) expects a NIS of 1, so none of these is
//! too large. A limit would have to know how quiet the magnetometer of a vehicle usually is, so there is none here.
//!
//! Once the vehicle accelerates, the velocities of GNSS put the heading right, and they do show that it was wrong: when
//! it dashed off after such a hover, at least one of the first ten was rejected in 72 of 100 flights with 5 uT, in all
//! with 10 uT, and in one without a field. But the heading stays trusted meanwhile, although it was up to 34 degrees
//! off with 10 uT. So look at how the first dash goes before you rely on the heading.
//!
//! **A receiver that is slowly led astray in a hover without a magnetometer.** If its velocity and its position go off
//! together by 0.25 to 0.5 m/s^2, the filter follows without rejecting much, and takes it for a movement of the vehicle.
//! With 0.3 m/s^2 up to 5 m/s, the heading was trusted in 96 of 99 simulated flights although the vehicle never moved,
//! and in 67 of them while it was more than 15 degrees off. Errors that come faster are noticed: with jumps of 2.5 to
//! 10 m/s, or 3 m/s that built up at 0.5 to 2 m/s^2, it was trusted in none.

use core::fmt;

use nalgebra::Vector2;
use uom::si::angle::{degree, radian};
use uom::si::f64::{Angle, Length, Velocity};
use uom::si::length::meter;
use uom::si::velocity::meter_per_second;

use crate::error::check_more_than_zero;
use crate::gnss::is_finite;
use crate::{Geodetic, MeasurementKind, MeasurementReport, Micros, NavError, NavSolution, Outcome};

/// The lowest ten bits, one for each of the last ten measurements of a kind.
const LAST_TEN: u16 = 0x3ff;
/// How many of the last ten may look wrong. The [default gate](crate::GateConfig) takes one good measurement in 1,000
/// for a wrong one, so five of ten good ones happen once in 4e12 times.
const MOST_WRONG: u32 = 4;
/// How old a solution may be, so that its estimator still counts as running.
const STOPPED: Micros = Micros(500_000);
/// Over which time a velocity becomes the usual one, in seconds. An error of the heading hardly changes meanwhile.
const USUAL_TIME: f64 = 10.0;
/// By how much the velocity along the ground has to differ from the usual one for fixes to show the heading, in m/s. A
/// receiver that is good to 0.1 m/s then shows it to 4 degrees.
const SHOWS_HEADING: f64 = 2.0;

/// A part of a [`NavSolution`] that can be trusted by itself.
///
/// | Quantity | Its deviation is the RMS of | Shown by |
/// |---|---|---|
/// | [`Position`](Self::Position) | the distance along the ground | the positions of fixes, also [others](self#fixes-that-arent-from-gnss) |
/// | [`Height`](Self::Height) | the height | the positions of fixes [that have one](crate::GnssFix::has_height), the barometer, a range finder |
/// | [`Velocity`](Self::Velocity) | the speed, in all directions | the velocities and positions of fixes |
/// | [`Tilt`](Self::Tilt) | the angle between down and where the solution has it | the velocities and positions of fixes |
/// | [`Heading`](Self::Heading) | the heading | the magnetometer, and fixes [while the vehicle accelerates](self#the-heading-without-a-magnetometer) |
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavQuantity {
    /// The position along the ground.
    Position,
    /// The height.
    Height,
    /// The velocity.
    Velocity,
    /// Roll and pitch: where down is.
    Tilt,
    /// The heading.
    Heading,
}

impl NavQuantity {
    /// The kinds of measurement that show it, beside those that [aren't from GNSS](Self::is_shown_by_other). Fixes also show the heading, but only while the vehicle accelerates.
    const fn shown_by(self) -> &'static [MeasurementKind] {
        match self {
            Self::Position => &[MeasurementKind::GnssPosition],
            Self::Height => &[MeasurementKind::GnssPosition, MeasurementKind::BaroHeight],
            Self::Velocity | Self::Tilt => &[MeasurementKind::GnssVelocity, MeasurementKind::GnssPosition],
            Self::Heading => &[MeasurementKind::MagHeading],
        }
    }

    /// Whether a fix that isn't from GNSS shows it.
    const fn is_shown_by_other(self, kind: MeasurementKind) -> bool {
        match kind {
            MeasurementKind::Position(_) => !matches!(self, Self::Heading),
            MeasurementKind::Velocity(_) | MeasurementKind::StandingStill => {
                matches!(self, Self::Velocity | Self::Tilt)
            }
            MeasurementKind::Odometry(_) => matches!(self, Self::Velocity),
            MeasurementKind::Heading(_) => matches!(self, Self::Heading),
            MeasurementKind::Range => matches!(self, Self::Height),
            _ => false,
        }
    }
}

/// Why a [`NavQuantity`] can't be trusted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Doubt {
    /// The estimator has stopped: its solution is more than half a second old. It gets no IMU data any more, or
    /// [refuses](crate::Ins) them after a gap that nobody announced.
    Stopped {
        /// The time of its last solution.
        since: Micros,
    },
    /// More than 4 of the last 10 measurements of a kind that shows it looked wrong, and no other kind makes up for it.
    /// Either the sensor is wrong or the filter is.
    Rejected,
    /// Nothing that shows it was fused for too long.
    NotMeasured {
        /// When the last one was measured that was, or when the estimator started.
        since: Micros,
    },
    /// The deviation that the solution states is over its limit.
    TooUncertain,
}

/// From when on a [`NavHealth`] doubts a quantity.
///
/// The defaults are for an ordinary receiver, good to 1.5 m along north and east and to 3 m in height, and an estimator that
/// adds [its lasting errors](crate::LastingGnssError). **A vehicle that has to stay within less needs lower limits, and a
/// better receiver.**
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HealthLimits {
    /// The largest deviation of the position. The default is 3 m: about 95 % of all errors are within two deviations, so
    /// within 6 m. With an ordinary receiver, the deviation is about 2.2 m. The receivers of 20 recorded flights were within
    /// this limit for at least 99 % of the time in 15 of them.
    pub position: Length,
    /// The largest deviation of the height. The default is 5 m. With an ordinary receiver it is about 3.1 m, also with a
    /// barometer.
    pub height: Length,
    /// The largest deviation of the velocity. The default is 0.5 m/s. A controller that flies 1 m/s for each metre that it
    /// is off holds its position to 0.5 m with that.
    pub velocity: Velocity,
    /// The largest deviation of the tilt. The default is 2 degrees, which push a multirotor aside with 0.34 m/s^2.
    pub tilt: Angle,
    /// The largest deviation of the heading. The default is 15 degrees. A heading that is off turns every correction of
    /// the position by as much, which takes it away from the phase margin of the controller. That is about 60 degrees,
    /// so three deviations leave some.
    pub heading: Angle,
    /// For how long position, height and velocity are good without a measurement. The default is 10 s, which are ten
    /// fixes of a slow receiver.
    pub silence: Micros,
    /// For how long tilt and heading are. The default is 60 s. A small gyroscope whose bias is known to 0.02 degrees per
    /// second, as after an [`Alignment`](crate::Alignment), loses 1.2 degrees meanwhile.
    pub attitude_silence: Micros,
}

impl Default for HealthLimits {
    fn default() -> Self {
        Self {
            position: Length::new::<meter>(3.0),
            height: Length::new::<meter>(5.0),
            velocity: Velocity::new::<meter_per_second>(0.5),
            tilt: Angle::new::<degree>(2.0),
            heading: Angle::new::<degree>(15.0),
            silence: Micros(10_000_000),
            attitude_silence: Micros(60_000_000),
        }
    }
}

impl HealthLimits {
    /// Checks that every limit can be used, as [`NavHealth::new`] does.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a limit isn't a number above zero, and says which.
    pub fn check(&self) -> Result<(), NavError> {
        let named = [
            (self.position.value, "position limit"),
            (self.height.value, "height limit"),
            (self.velocity.value, "velocity limit"),
            (self.tilt.value, "tilt limit"),
            (self.heading.value, "heading limit"),
            (self.silence.as_seconds(), "silence"),
            (self.attitude_silence.as_seconds(), "attitude silence"),
        ];
        named
            .into_iter()
            .try_for_each(|(limit, what)| check_more_than_zero(limit, what))
    }

    const fn silence_of(&self, quantity: NavQuantity) -> Micros {
        match quantity {
            NavQuantity::Position | NavQuantity::Height | NavQuantity::Velocity => self.silence,
            NavQuantity::Tilt | NavQuantity::Heading => self.attitude_silence,
        }
    }
}

/// Says which parts of a navigation solution can be trusted. The [module](self) says what it can't see.
///
/// Make one when the estimator starts. Give it every report, and the solution after every event or at least after every
/// fix and ten times a second. Then [`check`](Self::check) what is needed. The answer holds for the moment: [wait until a
/// doubt has lasted](self#a-doubt-has-to-last) before you act on it.
///
/// In simulation with an ordinary receiver, the position was doubted 8 s after GNSS was lost and the velocity after 9, and
/// both were back with the first fix. Whoever can make do
/// with less, such as a failsafe, needs a second `NavHealth` with other limits.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::{angle, length, velocity};
/// use strapdown::{
///     Covariance, Doubt, Geodetic, HealthLimits, MeasurementKind, MeasurementReport, Micros, NavError, NavHealth,
///     NavQuantity, NavSolution, Outcome, Rot, Vec3,
/// };
///
/// // Any estimator gives these.
/// let position = Vec3::earth_fixed::<length::meter>(6_378_137.0, 0.0, 0.0);
/// let solution = NavSolution {
///     time: Micros(0),
///     position,
///     velocity: Vec3::zeros(),
///     attitude: Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north(),
///     accel_bias: Vec3::zeros(),
///     gyro_bias: Vec3::zeros(),
///     position_covariance: Covariance::from_standard_deviations::<length::meter>([0.5, 0.5, 6.0]),
///     velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
///     attitude_covariance: Covariance::from_standard_deviations::<angle::degree>([0.2, 0.2, 3.0]),
/// };
/// let mut health = NavHealth::new(HealthLimits::default(), &solution)?;
/// assert_eq!(health.check(NavQuantity::Position, solution.time), Ok(()));
/// assert_eq!(health.check(NavQuantity::Height, solution.time), Err(Doubt::TooUncertain));
///
/// // After this fix, GNSS is lost, but the estimator goes on.
/// health.add_report(&MeasurementReport {
///     measured_at: Micros(1_000_000),
///     kind: MeasurementKind::GnssPosition,
///     nis: Some(2.5),
///     degrees_of_freedom: 3,
///     outcome: Outcome::Accepted,
/// });
/// let time = Micros(11_000_000);
/// health.add_solution(&NavSolution { time, ..solution });
/// assert_eq!(health.check(NavQuantity::Position, time), Ok(()));
/// let time = Micros(12_000_000);
/// health.add_solution(&NavSolution { time, ..solution });
/// let doubt = health.check(NavQuantity::Position, time).unwrap_err();
/// assert_eq!(doubt, Doubt::NotMeasured { since: Micros(1_000_000) });
/// assert_eq!(format!("the {} {doubt}", NavQuantity::Position), "the position wasn't measured since 1.0 s");
///
/// // It gets no IMU data any more.
/// let doubt = health.check(NavQuantity::Position, Micros(13_000_000)).unwrap_err();
/// assert_eq!(doubt, Doubt::Stopped { since: time });
/// assert_eq!(format!("the {} {doubt}", NavQuantity::Position), "the position is from 12.0 s, when the estimator stopped");
/// # Ok::<(), NavError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct NavHealth {
    limits: HealthLimits,
    /// The time of the newest solution.
    solved: Micros,
    deviations: Deviations,
    records: [Record; 4],
    /// Of the positions of fixes without a height, from the first that was fused on.
    places: Option<Record>,
    /// Of all positions that aren't from GNSS, from the first that was fused on.
    other_positions: Option<Record>,
    /// The same for those without a height.
    other_places: Option<Record>,
    /// The same for the velocities.
    other_velocities: Option<Record>,
    /// The same for odometry.
    odometry: Option<Record>,
    /// The same for the headings that aren't from a magnetometer.
    other_headings: Option<Record>,
    /// The same for a range finder.
    ranges: Option<Record>,
    motion: Motion,
}

impl NavHealth {
    /// Judges an estimator that starts with `solution`. All that it needs counts as measured then, as an
    /// [`Alignment`](crate::Alignment) does.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a limit isn't a number above zero, and says which.
    pub fn new(limits: HealthLimits, solution: &NavSolution) -> Result<Self, NavError> {
        limits.check()?;
        let kinds = [
            MeasurementKind::GnssPosition,
            MeasurementKind::GnssVelocity,
            MeasurementKind::BaroHeight,
            MeasurementKind::MagHeading,
        ];
        Ok(Self {
            limits,
            solved: solution.time,
            deviations: Deviations::of(solution),
            records: kinds.map(|kind| Record {
                kind,
                fused: solution.time,
                wrong: 0,
            }),
            places: None,
            other_positions: None,
            other_places: None,
            other_velocities: None,
            odometry: None,
            other_headings: None,
            ranges: None,
            motion: Motion::default(),
        })
    }

    /// Takes in what became of a measurement.
    pub fn add_report(&mut self, report: &MeasurementReport) {
        let is_place = is_without_height(report);
        self.records
            .iter_mut()
            .filter(|record| record.kind == report.kind && !is_place)
            .for_each(|record| record.add(report));
        match report.kind {
            MeasurementKind::GnssPosition if is_place => Record::add_to(&mut self.places, report),
            MeasurementKind::Position(_) if is_place => Record::add_to(&mut self.other_places, report),
            MeasurementKind::Position(_) => Record::add_to(&mut self.other_positions, report),
            MeasurementKind::Velocity(_) | MeasurementKind::StandingStill => {
                Record::add_to(&mut self.other_velocities, report);
            }
            MeasurementKind::Odometry(_) => Record::add_to(&mut self.odometry, report),
            MeasurementKind::Heading(_) => Record::add_to(&mut self.other_headings, report),
            MeasurementKind::Range => Record::add_to(&mut self.ranges, report),
            _ => {}
        }
        self.motion.add_report(report);
    }

    /// Takes in a solution. It replaces the one before.
    pub fn add_solution(&mut self, solution: &NavSolution) {
        self.solved = solution.time;
        self.deviations = Deviations::of(solution);
        let velocity = velocity_along_ground(solution).filter(|_| self.is_certain(NavQuantity::Velocity));
        self.motion.add_velocity(velocity);
    }

    /// Whether `quantity` can be trusted at the time `now`, on the clock of the events.
    ///
    /// # Errors
    ///
    /// Returns the [`Doubt`] if it can't. If there are several, the one that explains the others comes first: that the
    /// estimator has [stopped](Doubt::Stopped), that measurements are [rejected](Doubt::Rejected) or
    /// [missing](Doubt::NotMeasured), and then the deviation.
    pub fn check(&self, quantity: NavQuantity, now: Micros) -> Result<(), Doubt> {
        if now.since(self.solved).is_some_and(|age| age > STOPPED) {
            return Err(Doubt::Stopped { since: self.solved });
        }
        self.check_measured(quantity, now)?;
        if self.is_certain(quantity) {
            Ok(())
        } else {
            Err(Doubt::TooUncertain)
        }
    }

    /// Checks that something that shows `quantity` was fused not long ago, and isn't usually rejected.
    fn check_measured(&self, quantity: NavQuantity, now: Micros) -> Result<(), Doubt> {
        let records = || {
            let known = self.records.iter();
            let shows_places = quantity != NavQuantity::Height || self.deviations.is_height_given();
            let other_places = self.other_places.iter().filter(move |_| shows_places);
            let other_positions = self.other_positions.iter().chain(other_places);
            let fixes = other_positions.chain(&self.other_velocities);
            let others = fixes
                .chain(&self.odometry)
                .chain(&self.other_headings)
                .chain(&self.ranges);
            known
                .chain(self.places.iter().filter(|_| quantity != NavQuantity::Height))
                .filter(|record| quantity.shown_by().contains(&record.kind))
                .chain(others.filter(|record| quantity.is_shown_by_other(record.kind)))
        };
        let by_motion = self.motion.heading_shown.filter(|_| quantity == NavQuantity::Heading);
        let believed = records().filter(|record| !record.is_rejected());
        let last = believed.map(|record| record.fused).chain(by_motion).max();
        let longest = self.limits.silence_of(quantity);
        match last {
            // There is no silence before the last measurement.
            Some(last) if now.since(last).is_none_or(|silence| silence <= longest) => Ok(()),
            Some(since) if !records().any(Record::is_rejected) => Err(Doubt::NotMeasured { since }),
            _ => Err(Doubt::Rejected),
        }
    }

    /// Whether the solution states a deviation within the limit. A NaN never is.
    fn is_certain(&self, quantity: NavQuantity) -> bool {
        let (limits, deviations) = (&self.limits, &self.deviations);
        match quantity {
            NavQuantity::Position => deviations.position <= limits.position,
            NavQuantity::Height => deviations.height <= limits.height,
            NavQuantity::Velocity => deviations.velocity <= limits.velocity,
            NavQuantity::Tilt => deviations.tilt <= limits.tilt,
            NavQuantity::Heading => deviations.heading <= limits.heading,
        }
    }
}

/// How far a solution says that it is off (RMS).
#[derive(Clone, Copy, Debug)]
struct Deviations {
    position: Length,
    height: Length,
    velocity: Velocity,
    tilt: Angle,
    heading: Angle,
}

impl Deviations {
    /// Whether the height is taken for granted, as on flat ground, and so needs nothing that measures it.
    fn is_height_given(&self) -> bool {
        self.height == Length::default()
    }

    /// They are all NaN if a number of the solution is.
    fn of(solution: &NavSolution) -> Self {
        let (position, velocity) = (solution.position_covariance.si(), solution.velocity_covariance.si());
        let attitude = solution.attitude_covariance.si();
        let is_usable = is_finite(solution.position.si())
            && is_finite(solution.velocity.si())
            && is_finite(&solution.attitude.raw().coords);
        let root = |variance: f64| if is_usable { libm::sqrt(variance) } else { f64::NAN };
        Self {
            position: Length::new::<meter>(root(position.m11 + position.m22)),
            height: Length::new::<meter>(root(position.m33)),
            velocity: Velocity::new::<meter_per_second>(root(velocity.trace())),
            tilt: Angle::new::<radian>(root(attitude.m11 + attitude.m22)),
            heading: Angle::new::<radian>(root(attitude.m33)),
        }
    }
}

/// What became of the measurements of one kind.
#[derive(Clone, Copy, Debug)]
struct Record {
    kind: MeasurementKind,
    /// When the last one was measured that was fused.
    fused: Micros,
    /// Which of the last ones looked wrong, one bit each. The newest is the lowest.
    wrong: u16,
}

impl Record {
    /// Adds `report` to a record that begins with the first measurement that is fused.
    fn add_to(record: &mut Option<Self>, report: &MeasurementReport) {
        let is_fused = matches!(report.outcome, Outcome::Accepted | Outcome::Forced);
        if record.is_none() && is_fused {
            *record = Some(Self {
                kind: report.kind,
                fused: report.measured_at,
                wrong: 0,
            });
        }
        if let Some(record) = record {
            record.add(report);
        }
    }

    fn add(&mut self, report: &MeasurementReport) {
        let looked_wrong = match report.outcome {
            Outcome::Accepted => false,
            Outcome::Forced | Outcome::Rejected => true,
            Outcome::Unused => return,
        };
        self.wrong = ((self.wrong << 1) | u16::from(looked_wrong)) & LAST_TEN;
        if report.outcome != Outcome::Rejected {
            self.fused = self.fused.max(report.measured_at);
        }
    }

    const fn is_rejected(&self) -> bool {
        self.wrong.count_ones() > MOST_WRONG
    }
}

/// Whether fixes show the heading, because the vehicle accelerates along the ground.
#[derive(Clone, Copy, Debug, Default)]
struct Motion {
    /// When the newest fix was measured, if it fitted and the velocity after it hasn't been looked at yet.
    fix: Option<Micros>,
    /// The mean velocity over about the last [`USUAL_TIME`] along north and east, in m/s, and the time of the last fix
    /// in it. It begins anew after a fix that didn't fit.
    usual: Option<(Micros, Vector2<f64>)>,
    /// When the last fix was measured that showed the heading.
    heading_shown: Option<Micros>,
}

impl Motion {
    /// A fix that is rejected, or forced past the gate, says that the filter and the receiver disagree. One of them is
    /// wrong, and it may be the heading. So it doesn't count, and neither does the jump of the velocity that it causes,
    /// perhaps only with the fix after it. The usual velocity has to be found anew.
    ///
    /// A receiver's velocity comes after its position, so that it can take back what the position has shown.
    fn add_report(&mut self, report: &MeasurementReport) {
        if NavQuantity::Velocity.shown_by().contains(&report.kind) {
            match report.outcome {
                Outcome::Accepted => self.fix = Some(report.measured_at),
                Outcome::Forced | Outcome::Rejected => (self.fix, self.usual) = (None, None),
                Outcome::Unused => {}
            }
        }
    }

    /// Looks at the velocity after a new fix. `None` if it isn't known well enough. Between fixes, the velocity shows
    /// nothing, because the filter has worked it out with its heading.
    fn add_velocity(&mut self, velocity: Option<Vector2<f64>>) {
        let Some(fix) = self.fix.take() else { return };
        self.usual = velocity.map(|velocity| {
            let (last, usual) = self.usual.unwrap_or((fix, velocity));
            let seconds = fix.since(last).unwrap_or_default().as_seconds();
            let usual = usual + (velocity - usual) * (seconds / (seconds + USUAL_TIME));
            if (velocity - usual).norm() > SHOWS_HEADING {
                self.heading_shown = self.heading_shown.max(Some(fix));
            }
            (fix, usual)
        });
    }
}

/// Whether `report` is on a position without a height, [from GNSS](crate::GnssFix::has_height) or [from another
/// source](crate::PositionFix::has_height).
const fn is_without_height(report: &MeasurementReport) -> bool {
    matches!(
        report.kind,
        MeasurementKind::GnssPosition | MeasurementKind::Position(_)
    ) && report.degrees_of_freedom == 2
}

/// Along north and east, in m/s. `None` if the solution has no place on the Earth.
fn velocity_along_ground(solution: &NavSolution) -> Option<Vector2<f64>> {
    let place = Geodetic::from_ecef(&solution.position).ok()?;
    let velocity = place.ned_to_ecef().inverse() * solution.velocity;
    Some(velocity.si().xy())
}

impl fmt::Display for NavQuantity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Position => "position",
            Self::Height => "height",
            Self::Velocity => "velocity",
            Self::Tilt => "tilt",
            Self::Heading => "heading",
        })
    }
}

/// Goes on after "the heading", or whichever quantity it is about.
impl fmt::Display for Doubt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stopped { since } => write!(f, "is from {:.1} s, when the estimator stopped", since.as_seconds()),
            Self::Rejected => write!(f, "doesn't fit to most of the last measurements"),
            Self::NotMeasured { since } => write!(f, "wasn't measured since {:.1} s", since.as_seconds()),
            Self::TooUncertain => write!(f, "is too uncertain"),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::string::ToString;
    use std::vec::Vec;

    use nalgebra::Matrix3;
    use uom::si::f64::{Angle, Length, Velocity};
    use uom::si::{angle, length, velocity};

    use super::{Doubt, HealthLimits, NavHealth, NavQuantity};
    use crate::{
        Covariance, Geodetic, LatitudeLongitude, MeasurementKind, MeasurementReport, Micros, NavError, NavSolution,
        Outcome, Rot, SourceId, Vec3,
    };

    use MeasurementKind::{BaroHeight, GnssPosition, GnssVelocity, MagHeading};
    use NavQuantity::{Heading, Height, Position, Tilt};
    use Outcome::{Accepted, Forced, Rejected, Unused};

    const ALL: [NavQuantity; 5] = [Position, Height, NavQuantity::Velocity, Tilt, Heading];
    const KINDS: [MeasurementKind; 4] = [GnssPosition, GnssVelocity, BaroHeight, MagHeading];
    /// When the estimator starts.
    const START: Micros = Micros(100_000_000);

    /// `number` seconds after the start.
    fn after(number: u32) -> Micros {
        Micros(
            START
                .0
                .saturating_add(Micros::from_seconds(f64::from(number)).unwrap().0),
        )
    }

    fn place() -> Geodetic {
        Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(45.0),
                longitude: Angle::new::<angle::degree>(10.0),
            },
            Length::new::<length::meter>(100.0),
        )
        .unwrap()
    }

    /// A solution with deviations of 0.5 m, 0.1 m/s, and 0.2 degrees of tilt and 3 of heading, for a vehicle that flies
    /// with these speeds in m/s to the north and to the east.
    fn flying(time: Micros, north: f64, east: f64) -> NavSolution {
        let to_ecef = place().ned_to_ecef();
        NavSolution {
            time,
            position: place().to_ecef(),
            velocity: to_ecef * Vec3::north_east_down::<velocity::meter_per_second>(north, east, 0.0),
            attitude: to_ecef * Rot::level_north(),
            accel_bias: Vec3::zeros(),
            gyro_bias: Vec3::zeros(),
            position_covariance: Covariance::from_standard_deviations::<length::meter>([0.5; 3]),
            velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
            attitude_covariance: Covariance::from_standard_deviations::<angle::degree>([0.2, 0.2, 3.0]),
        }
    }

    fn hovering() -> NavSolution {
        flying(START, 0.0, 0.0)
    }

    fn health() -> NavHealth {
        NavHealth::new(HealthLimits::default(), &hovering()).unwrap()
    }

    fn report(kind: MeasurementKind, measured_at: Micros, outcome: Outcome) -> MeasurementReport {
        MeasurementReport {
            measured_at,
            kind,
            nis: Some(1.0),
            degrees_of_freedom: 1,
            outcome,
        }
    }

    /// The quantities that `health` doubts at `now`, with the reasons, if the estimator goes on until then and has a good
    /// solution.
    fn doubts_in_a_hover(health: &NavHealth, now: Micros) -> Vec<(NavQuantity, Doubt)> {
        let mut health = *health;
        health.add_solution(&flying(now, 0.0, 0.0));
        doubts(&health, now)
    }

    /// The quantities that `health` doubts at `now`, with the reasons.
    fn doubts(health: &NavHealth, now: Micros) -> Vec<(NavQuantity, Doubt)> {
        ALL.into_iter()
            .filter_map(|quantity| health.check(quantity, now).err().map(|doubt| (quantity, doubt)))
            .collect()
    }

    #[test]
    fn a_good_start_is_trusted_for_a_while() {
        assert_eq!(doubts(&health(), START), []);
        assert_eq!(doubts_in_a_hover(&health(), after(10)), []);
    }

    /// Without IMU data, no estimator goes on, whatever the other sensors measure.
    #[test]
    fn a_solution_that_has_stopped_is_trusted_in_nothing() {
        let mut health = health();
        for kind in KINDS {
            go_on(&mut health, kind, START, 20, Accepted);
        }
        let half_a_second = Micros(500_000);
        let later = Micros(START.0.saturating_add(half_a_second.0));
        assert_eq!(doubts(&health, later), []);
        let stopped = ALL.map(|quantity| (quantity, Doubt::Stopped { since: START }));
        assert_eq!(doubts(&health, Micros(later.0.saturating_add(1))), stopped);
        // It is the reason for all others, so it comes first.
        assert_eq!(doubts(&health, after(100)), stopped);
        health.add_solution(&flying(after(2), 0.0, 0.0));
        assert_eq!(doubts(&health, after(2)), []);
    }

    /// Three different numbers show that the right parts of each covariance count.
    #[test]
    fn a_quantity_is_doubted_from_its_limit_on() {
        let with = |position, velocity, attitude| {
            let solution = NavSolution {
                position_covariance: Covariance::from_standard_deviations::<length::meter>(position),
                velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>(velocity),
                attitude_covariance: Covariance::from_standard_deviations::<angle::degree>(attitude),
                ..hovering()
            };
            let mut health = health();
            health.add_solution(&solution);
            doubts(&health, START)
        };
        // Along two axes together, 1.8 and 2.4 m are 3 m, and 1.2 and 1.6 degrees are 2.
        let just_under = with([1.79, 2.4, 4.99], [0.1, 0.3, 0.38], [1.19, 1.6, 14.9]);
        assert_eq!(just_under, []);
        let good = ([0.5; 3], [0.1; 3], [0.2, 0.2, 3.0]);
        let doubted = |quantity| [(quantity, Doubt::TooUncertain)];
        assert_eq!(with([1.81, 2.4, 4.99], good.1, good.2), doubted(Position));
        assert_eq!(with([1.79, 2.4, 5.01], good.1, good.2), doubted(Height));
        assert_eq!(with(good.0, [0.1, 0.3, 0.39], good.2), doubted(NavQuantity::Velocity));
        assert_eq!(with(good.0, good.1, [1.21, 1.6, 14.9]), doubted(Tilt));
        assert_eq!(with(good.0, good.1, [1.19, 1.6, 15.1]), doubted(Heading));
    }

    #[test]
    fn a_solution_that_is_no_number_is_not_trusted() {
        let all: Vec<_> = ALL.map(|quantity| (quantity, Doubt::TooUncertain)).into();
        let after_solution = |solution: &NavSolution| {
            let mut health = health();
            health.add_solution(solution);
            let doubted = doubts(&health, START);
            // It comes back with the next good one.
            health.add_solution(&hovering());
            assert_eq!(doubts(&health, START), []);
            doubted
        };
        let not_a_number = NavSolution {
            position_covariance: Covariance::from_si(Matrix3::from_element(f64::NAN)),
            velocity_covariance: Covariance::from_si(Matrix3::from_element(f64::NAN)),
            attitude_covariance: Covariance::from_si(Matrix3::from_element(f64::NAN)),
            ..hovering()
        };
        assert_eq!(after_solution(&not_a_number), all);
        let velocity = Vec3::from_si(nalgebra::Vector3::new(f64::NAN, 0.0, 0.0));
        assert_eq!(after_solution(&NavSolution { velocity, ..hovering() }), all);
        let position = Vec3::from_si(nalgebra::Vector3::new(f64::INFINITY, 0.0, 0.0));
        assert_eq!(after_solution(&NavSolution { position, ..hovering() }), all);
    }

    /// The quantities that are still trusted after two minutes in which only `kinds` came.
    fn trusted_with(kinds: &[MeasurementKind]) -> Vec<NavQuantity> {
        let mut health = health();
        for second in 1..=120 {
            for kind in kinds {
                health.add_report(&report(*kind, after(second), Accepted));
            }
            health.add_solution(&flying(after(second), 0.0, 0.0));
        }
        ALL.into_iter()
            .filter(|quantity| match health.check(*quantity, after(120)) {
                Ok(()) => true,
                Err(doubt) => {
                    assert_eq!(doubt, Doubt::NotMeasured { since: START });
                    false
                }
            })
            .collect()
    }

    #[test]
    fn each_sensor_shows_its_quantities() {
        let velocity = NavQuantity::Velocity;
        assert_eq!(trusted_with(&KINDS), ALL);
        assert_eq!(trusted_with(&[]), []);
        assert_eq!(trusted_with(&[GnssPosition]), [Position, Height, velocity, Tilt]);
        assert_eq!(trusted_with(&[GnssVelocity]), [velocity, Tilt]);
        assert_eq!(trusted_with(&[BaroHeight]), [Height]);
        assert_eq!(trusted_with(&[MagHeading]), [Heading]);
    }

    #[test]
    fn a_fix_without_a_height_shows_all_but_the_height() {
        let mut health = health();
        for tenth in 1..=100 {
            health.add_report(&MeasurementReport {
                degrees_of_freedom: 2,
                ..report(GnssPosition, after(tenth), Accepted)
            });
        }
        let doubted: Vec<_> = doubts_in_a_hover(&health, after(100))
            .into_iter()
            .map(|(quantity, _)| quantity)
            .collect();
        assert_eq!(doubted, [Height, Heading]);
    }

    const MAP: MeasurementKind = MeasurementKind::Position(SourceId(1));

    #[test]
    fn another_fix_without_a_height_does_not_show_one_either() {
        let doubted = |degrees_of_freedom: u8| {
            let mut health = health();
            for tenth in 1..=100 {
                health.add_report(&MeasurementReport {
                    degrees_of_freedom,
                    ..report(MAP, after(tenth), Accepted)
                });
            }
            let doubts = doubts_in_a_hover(&health, after(100));
            doubts.into_iter().map(|(quantity, _)| quantity).collect::<Vec<_>>()
        };
        assert_eq!(doubted(3), [Heading]);
        assert_eq!(doubted(2), [Height, Heading]);
    }

    #[test]
    fn other_fixes_show_what_those_of_gnss_do_but_no_heading() {
        assert_eq!(trusted_with(&[MAP]), [Position, Height, NavQuantity::Velocity, Tilt]);
        let velocity = MeasurementKind::Velocity(SourceId(1));
        assert_eq!(trusted_with(&[velocity]), [NavQuantity::Velocity, Tilt]);
        assert_eq!(trusted_with(&[MeasurementKind::Custom(SourceId(1))]), []);
    }

    #[test]
    fn sensors_on_the_ground_show_the_velocity_and_the_heading() {
        let (wheels, tag) = (
            MeasurementKind::Odometry(SourceId(1)),
            MeasurementKind::Heading(SourceId(2)),
        );
        assert_eq!(trusted_with(&[wheels]), [NavQuantity::Velocity]);
        assert_eq!(trusted_with(&[tag]), [Heading]);
        assert_eq!(
            trusted_with(&[MeasurementKind::StandingStill]),
            [NavQuantity::Velocity, Tilt]
        );
        assert_eq!(trusted_with(&[MeasurementKind::ImuAtRest]), []);
        assert_eq!(trusted_with(&[MeasurementKind::Range]), [Height]);
        assert_eq!(trusted_with(&[MAP, wheels, tag]), ALL);
    }

    /// GNSS is jammed, and something else still finds the position.
    #[test]
    fn another_position_makes_up_for_fixes_that_are_rejected() {
        let mut health = health();
        go_on(&mut health, GnssPosition, START, 10, Rejected);
        // One that was never fused proves nothing.
        go_on(&mut health, MAP, START, 1, Rejected);
        let doubted = Err(Doubt::Rejected);
        let position = |health: &NavHealth| health.check(Position, START);
        assert_eq!(position(&health), doubted);
        go_on(&mut health, MAP, START, 10, Accepted);
        assert_eq!(position(&health), Ok(()));
        go_on(&mut health, MAP, START, 5, Rejected);
        assert_eq!(position(&health), doubted);
    }

    #[test]
    fn silence_is_noticed() {
        let mut health = health();
        for kind in KINDS {
            health.add_report(&report(kind, after(5), Accepted));
        }
        let doubt = Doubt::NotMeasured { since: after(5) };
        assert_eq!(doubts_in_a_hover(&health, after(15)), []);
        let short = [Position, Height, NavQuantity::Velocity].map(|quantity| (quantity, doubt));
        assert_eq!(doubts_in_a_hover(&health, after(16)), short);
        assert_eq!(doubts_in_a_hover(&health, after(65)), short);
        assert_eq!(
            doubts_in_a_hover(&health, after(66)),
            ALL.map(|quantity| (quantity, doubt))
        );
        // One measurement of each is enough to come back.
        for kind in KINDS {
            health.add_report(&report(kind, after(66), Accepted));
        }
        assert_eq!(doubts_in_a_hover(&health, after(66)), []);
    }

    /// Reports `count` measurements of `kind`, 10 a second, from `from` on.
    fn go_on(health: &mut NavHealth, kind: MeasurementKind, from: Micros, count: usize, outcome: Outcome) {
        let times = (from.0..).step_by(100_000).map(Micros);
        for time in times.take(count) {
            health.add_report(&report(kind, time, outcome));
        }
    }

    #[test]
    fn a_quantity_is_doubted_when_half_of_the_last_ten_look_wrong() {
        for outcome in [Rejected, Forced] {
            let mut health = health();
            go_on(&mut health, MagHeading, START, 20, Accepted);
            go_on(&mut health, MagHeading, after(2), 4, outcome);
            assert_eq!(doubts_in_a_hover(&health, after(3)), []);
            go_on(&mut health, MagHeading, after(3), 1, outcome);
            assert_eq!(doubts_in_a_hover(&health, after(3)), [(Heading, Doubt::Rejected)]);
            // Five good ones later, the five are still among the last ten.
            go_on(&mut health, MagHeading, after(4), 5, Accepted);
            assert_eq!(doubts_in_a_hover(&health, after(4)), [(Heading, Doubt::Rejected)]);
            go_on(&mut health, MagHeading, after(5), 1, Accepted);
            assert_eq!(doubts_in_a_hover(&health, after(5)), []);
        }
    }

    #[test]
    fn a_quantity_that_two_sensors_show_needs_only_one() {
        let mut health = health();
        go_on(&mut health, BaroHeight, START, 10, Rejected);
        assert_eq!(doubts_in_a_hover(&health, after(1)), []);
        go_on(&mut health, GnssPosition, START, 10, Rejected);
        let rejected = |quantity| (quantity, Doubt::Rejected);
        assert_eq!(
            doubts_in_a_hover(&health, after(1)),
            [rejected(Position), rejected(Height)]
        );
        go_on(&mut health, GnssVelocity, START, 10, Rejected);
        let all_of_gnss = [Position, Height, NavQuantity::Velocity, Tilt].map(rejected);
        assert_eq!(doubts_in_a_hover(&health, after(1)), all_of_gnss);
        go_on(&mut health, BaroHeight, after(1), 10, Accepted);
        let without_height = [Position, NavQuantity::Velocity, Tilt].map(rejected);
        assert_eq!(doubts_in_a_hover(&health, after(2)), without_height);
    }

    /// A sample that came too late says nothing of the solution, neither good nor bad.
    #[test]
    fn a_measurement_that_was_not_used_changes_nothing() {
        let mut health = health();
        for kind in KINDS {
            go_on(&mut health, kind, after(60), 10, Unused);
        }
        assert_eq!(doubts_in_a_hover(&health, after(10)), []);
        assert_eq!(
            doubts_in_a_hover(&health, after(61)),
            ALL.map(|quantity| (quantity, Doubt::NotMeasured { since: START }))
        );
    }

    #[test]
    fn a_rejected_measurement_does_not_end_the_silence() {
        let mut health = health();
        health.add_report(&report(GnssPosition, after(11), Rejected));
        health.add_report(&report(BaroHeight, after(11), Rejected));
        health.add_solution(&flying(after(11), 0.0, 0.0));
        let doubt = Doubt::NotMeasured { since: START };
        assert_eq!(health.check(Position, after(11)), Err(doubt));
        assert_eq!(health.check(Height, after(11)), Err(doubt));
    }

    /// The doubt about the heading after two minutes with a fix each second and no magnetometer. For each second, `flight`
    /// gives the speeds to the north and to the east and what became of the velocity of the fix.
    fn heading_after(flight: impl Fn(f64) -> ([f64; 2], Outcome)) -> Result<(), Doubt> {
        let mut health = health();
        for second in 1..=120 {
            let ([north, east], outcome) = flight(f64::from(second));
            health.add_report(&report(GnssPosition, after(second), Accepted));
            health.add_report(&report(GnssVelocity, after(second), outcome));
            health.add_solution(&flying(after(second), north, east));
        }
        health.check(Heading, after(120))
    }

    const NOTHING_SHOWS_IT: Result<(), Doubt> = Err(Doubt::NotMeasured { since: START });

    #[test]
    fn fixes_show_the_heading_while_the_vehicle_accelerates() {
        // Turns of 10 m/s, and one push forward.
        let circles = |second: f64| [(second / 5.0).sin() * 10.0, (second / 5.0).cos() * 10.0];
        let push = |second: f64| [(second - 100.0).clamp(0.0, 3.0), 0.0];
        assert_eq!(heading_after(|second| (circles(second), Accepted)), Ok(()));
        assert_eq!(heading_after(|second| (push(second), Accepted)), Ok(()));
        // A hover in gusts, straight flight, and one that gets faster by 6 m/s in a minute.
        let gusts = |second: f64| ([second.sin(), 0.0], Accepted);
        assert_eq!(heading_after(gusts), NOTHING_SHOWS_IT);
        assert_eq!(heading_after(|_| ([20.0, 10.0], Accepted)), NOTHING_SHOWS_IT);
        assert_eq!(
            heading_after(|second| ([second / 10.0, 0.0], Accepted)),
            NOTHING_SHOWS_IT
        );
        // The velocities don't fit to the heading, or nobody knows how the vehicle moved.
        assert_eq!(heading_after(|second| (circles(second), Rejected)), NOTHING_SHOWS_IT);
        assert_eq!(heading_after(|second| (circles(second), Forced)), NOTHING_SHOWS_IT);
    }

    /// The vehicle hovers, and its receiver is 5 m/s off for 10 s. When that begins and when it ends, the gate first
    /// rejects the fixes, and then lets one through or gives in. Or it gives in to the first that it wouldn't let through.
    #[test]
    fn a_movement_that_only_the_receiver_sees_shows_no_heading() {
        for (at_first, then) in [(Rejected, Accepted), (Rejected, Forced), (Accepted, Forced)] {
            let flight = |second: f64| {
                let since_a_change = (second - 100.0) % 10.0;
                let outcome = match since_a_change {
                    0.0..3.0 => at_first,
                    3.0..4.0 => then,
                    _ => Accepted,
                };
                let speed = if (103.0..113.0).contains(&second) { 5.0 } else { 0.0 };
                ([speed, 0.0], if second < 100.0 { Accepted } else { outcome })
            };
            assert_eq!(heading_after(flight), NOTHING_SHOWS_IT, "{at_first:?}, {then:?}");
        }
    }

    #[test]
    fn the_heading_that_fixes_showed_is_good_for_a_minute() {
        let mut health = health();
        for second in 1..=200 {
            health.add_report(&report(GnssVelocity, after(second), Accepted));
            health.add_solution(&flying(after(second), if second < 50 { 0.0 } else { 5.0 }, 0.0));
        }
        // It took a few seconds for 5 m/s to become the usual speed.
        let last = (50..=200)
            .filter(|second| health.check(Heading, after(*second)).is_ok())
            .max();
        assert!((110..125).contains(&last.unwrap()), "{last:?}");
        let Err(Doubt::NotMeasured { since }) = health.check(Heading, after(200)) else {
            panic!("the heading is still trusted");
        };
        assert!(since > after(50), "{since:?}");
    }

    /// Without fixes, the filter may be wrong about how the vehicle moves.
    #[test]
    fn a_solution_that_accelerates_without_fixes_shows_no_heading() {
        let mut health = health();
        health.add_report(&report(GnssVelocity, after(1), Accepted));
        for second in 1..=70 {
            health.add_solution(&flying(after(second), f64::from(second), 0.0));
        }
        assert_eq!(
            health.check(Heading, after(70)),
            Err(Doubt::NotMeasured { since: START })
        );
    }

    /// After an outage, the first fix can move the velocity by metres per second. The vehicle didn't accelerate.
    #[test]
    fn a_correction_shows_no_heading() {
        let mut health = health();
        for second in 1..=100 {
            health.add_report(&report(GnssPosition, after(second), Accepted));
            // Every tenth second, the velocity is known again for five.
            let known = second % 10 < 5;
            health.add_solution(&NavSolution {
                velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>(
                    [if known { 0.1 } else { 1.0 }; 3],
                ),
                ..flying(after(second), if known { 0.0 } else { 8.0 }, 0.0)
            });
        }
        assert_eq!(
            health.check(Heading, after(100)),
            Err(Doubt::NotMeasured { since: START })
        );
    }

    #[test]
    fn times_that_go_backwards_do_no_harm() {
        let mut health = health();
        assert_eq!(doubts_in_a_hover(&health, Micros(0)), []);
        for kind in KINDS {
            health.add_report(&report(kind, after(50), Accepted));
            health.add_report(&report(kind, after(1), Accepted));
        }
        health.add_solution(&flying(after(50), 0.0, 0.0));
        health.add_solution(&flying(after(1), 0.0, 0.0));
        assert_eq!(doubts_in_a_hover(&health, after(60)), []);
        assert_eq!(doubts_in_a_hover(&health, after(20)), []);
    }

    #[test]
    fn a_limit_that_cannot_be_used_is_refused_by_name() {
        let error = |limits| NavHealth::new(limits, &hovering()).unwrap_err();
        let good = HealthLimits::default();
        let invalid = |what| NavError::Invalid { what };
        let position = Length::new::<length::meter>(0.0);
        assert_eq!(error(HealthLimits { position, ..good }), invalid("position limit"));
        let height = Length::new::<length::meter>(-1.0);
        assert_eq!(error(HealthLimits { height, ..good }), invalid("height limit"));
        let velocity = Velocity::new::<velocity::meter_per_second>(f64::NAN);
        let what = "velocity limit";
        assert_eq!(error(HealthLimits { velocity, ..good }), NavError::NonFinite { what });
        let tilt = Angle::new::<angle::degree>(0.0);
        assert_eq!(error(HealthLimits { tilt, ..good }), invalid("tilt limit"));
        let heading = Angle::new::<angle::degree>(0.0);
        assert_eq!(error(HealthLimits { heading, ..good }), invalid("heading limit"));
        let silence = Micros(0);
        assert_eq!(error(HealthLimits { silence, ..good }), invalid("silence"));
        let attitude_silence = Micros(0);
        assert_eq!(
            error(HealthLimits {
                attitude_silence,
                ..good
            }),
            invalid("attitude silence")
        );
    }

    #[test]
    fn a_doubt_prints_as_a_sentence_about_its_quantity() {
        let print = |quantity: NavQuantity, doubt: Doubt| std::format!("the {quantity} {doubt}");
        assert_eq!(print(Tilt, Doubt::TooUncertain), "the tilt is too uncertain");
        assert_eq!(
            print(Heading, Doubt::Rejected),
            "the heading doesn't fit to most of the last measurements"
        );
        let since = Micros(12_500_000);
        assert_eq!(
            print(Position, Doubt::NotMeasured { since }),
            "the position wasn't measured since 12.5 s"
        );
        assert_eq!(NavQuantity::Velocity.to_string(), "velocity");
        assert_eq!(Height.to_string(), "height");
    }
}
