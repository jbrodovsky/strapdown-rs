//! Several estimators side by side, for a start whose heading isn't known.

use core::f64::consts::{PI, TAU};

use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use uom::si::angle;
use uom::si::f64::{Angle, Length};

use crate::ins::with_deviations;
use crate::{
    AngularRate, Body, Covariance, Ecef, Estimator, Geodetic, MeasurementReport, Micros, NavError, NavSolution, Ned,
    Quantity, Rot, SensorEvent, StartState, Vec3,
};

/// The most that one measurement adds to a cost. It is less than half of [`MARGIN`], so that one wrong fix, with its
/// position and its velocity, can't end an estimator.
const COST_LIMIT: f64 = 5.0;
/// How much worse than the best an estimator may fit before it is dropped. The measurements are then `exp(12)`, or
/// 160 000, times as likely with the best one.
const MARGIN: f64 = 12.0;
/// The square of the distance, in standard deviations, below which two solutions are the same one.
const SAME: f64 = 1.0;

/// Finds the heading of a vehicle that starts without knowing it, by trying several at once.
///
/// A receiver measures no heading. A filter finds it from how the velocity changes when the vehicle speeds up, brakes
/// or turns, but only if the heading that it starts with is roughly right. From one that is 100 degrees off, it can
/// grow sure of a wrong heading within seconds, and blame a bias of the gyroscope for what doesn't fit. It can then
/// stay lost for minutes.
///
/// So this runs `OTHERS + 1` estimators, by default eight, whose headings at the start are spread evenly over the
/// full circle. Each is told a standard deviation of half the step between two: 22.5 degrees for eight. One of them is then
/// close enough. The [solution](Self::solution) is that of the one that [fits best](#which-one-fits-best).
///
/// The search ends by itself, and with one estimator left this costs what that one does. A start whose heading is
/// already known to within the deviation above needs no search, and **gets a single estimator with the start as it is**.
///
/// # Which one fits best
///
/// An estimator's cost is half the sum of the [NIS](MeasurementReport::nis) of its measurements, of which one adds at
/// most 5. The heading that the start states counts as a measurement too, so its deviation has to be honest. An
/// estimator is dropped once its cost is 12 more than the lowest, or once its solution is within a standard deviation
/// of the best one's in position, velocity and attitude. It is also dropped if it fails where another does not.
///
/// # What to expect
///
/// - **Until the vehicle speeds up, brakes or turns, nothing tells the headings apart**, so all of them keep running.
///   In 200 simulated drives with a phone and a fix every 5 s, the search took 22 s in the median and 59 s at most. On a processor with little time to spare, reckon with
///   `OTHERS + 1` times the work of one estimator, and with its memory for good.
/// - **The solution jumps** when another estimator takes the lead. Don't fly on it while the search
///   [is on](Self::is_searching). It says so itself: the uncertainty that it states then covers the other headings too.
/// - A [magnetometer](crate::MagModel) or an [`Alignment`](crate::Alignment) with one gives a heading before the start.
///   That is better than a search.
///
/// # Examples
///
/// ```
/// use strapdown::estimate::covariance::Dense;
/// use strapdown::estimate::gaussian::Ekf;
/// use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
/// use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
/// use strapdown::{
///     AccelBiasWalk, AccelNoise, BaroBiasWalk, Estimator, Geodetic, GyroBiasWalk, GyroNoise, HeadingSearch, Ins,
///     InsConfig, InsNoise, LatitudeLongitude, MagBiasWalk, WindWalk, Micros, NavState15, Rot, StartBiases, StartSigmas,
///     StartState, Vec3,
/// };
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(45.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let start = StartState {
///     time: Micros(0),
///     position: place.to_ecef(),
///     velocity: Vec3::zeros(),
///     attitude: place.ned_to_ecef() * Rot::level_north(),
///     biases: StartBiases::default(),
///     sigmas: StartSigmas {
///         position: Length::new::<length::meter>(2.0),
///         velocity: Velocity::new::<velocity::meter_per_second>(0.2),
///         tilt: Angle::new::<angle::degree>(1.0),
///         // The heading above is a guess.
///         heading: Angle::new::<angle::degree>(180.0),
///         accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
///         gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
///         baro_bias: Length::default(),
///         mag_bias: MagneticFluxDensity::default(),
///     },
/// };
/// let config = InsConfig::new(InsNoise {
///     accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(1e-3),
///     gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-4),
///     accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
///     gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
///     baro_bias: BaroBiasWalk::from_si(0.0),
///     mag_bias: MagBiasWalk::from_si(0.0),
///     wind: WindWalk::LIGHT_TURBULENCE,
///     blocks: strapdown::BlockNoise::DEFAULT,
/// });
///
/// // Called once for each heading.
/// let search: HeadingSearch<_> = HeadingSearch::new(&start, |start| {
///     let filter: Ekf<NavState15<f64>> = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
///     Ins::new(filter, start.time, config)
/// })?;
/// // From here on it takes events and gives solutions as any other `Estimator` does.
/// assert!(search.is_searching());
/// assert_eq!(search.running(), 8);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Debug)]
pub struct HeadingSearch<I, const OTHERS: usize = 7> {
    /// The one that fits best.
    best: Candidate<I>,
    others: [Option<Candidate<I>>; OTHERS],
}

/// One of the estimators, and how badly it fits.
#[derive(Clone, Debug)]
struct Candidate<I> {
    estimator: I,
    /// Half the sum of the NIS, less what the best one had after the last event.
    cost: f64,
    /// Whether the last thing that it was to do failed.
    has_failed: bool,
}

impl<I: Estimator, const OTHERS: usize> HeadingSearch<I, OTHERS> {
    /// A search from `start`. `make` is called with the start of each estimator, and that of the stated heading comes
    /// first.
    ///
    /// # Errors
    ///
    /// Returns the first error of `make`, and [`NavError::NearEarthCentre`] if `start` has no heading because it is
    /// within 50 km of the Earth's centre.
    pub fn new(start: &StartState, mut make: impl FnMut(&StartState) -> Result<I, NavError>) -> Result<Self, NavError> {
        let stated = start.sigmas.heading.get::<angle::radian>();
        let step = TAU / (OTHERS as f64 + 1.0);
        let is_known = stated.is_nan() || stated <= step / 2.0;
        if is_known {
            return Ok(Self::without_search(make(start)?));
        }
        let mut start = *start;
        start.sigmas.heading = Angle::new::<angle::radian>(step / 2.0);
        let mut search = Self::without_search(make(&start)?);
        for (index, other) in search.others.iter_mut().enumerate() {
            let turn = (index as f64 + 1.0) * step;
            // The shorter way round.
            let off = if turn > PI { turn - TAU } else { turn };
            let deviations = off / stated;
            let estimator = make(&turned(&start, off)?)?;
            *other = Some(Candidate::new(estimator, 0.5 * deviations * deviations));
        }
        Ok(search)
    }

    /// `estimator` alone, for a heading that is known. It has the same type as a search, so that a program can choose
    /// between the two while it runs.
    pub const fn without_search(estimator: I) -> Self {
        Self {
            best: Candidate::new(estimator, 0.0),
            others: [const { None }; OTHERS],
        }
    }

    /// The estimator that fits best, which gives the [solution](Self::solution).
    pub const fn best(&self) -> &I {
        &self.best.estimator
    }

    /// Whether more than one estimator is still running.
    pub fn is_searching(&self) -> bool {
        self.others.iter().any(Option::is_some)
    }

    /// How many estimators are running.
    pub fn running(&self) -> usize {
        self.others.iter().flatten().count().saturating_add(1)
    }

    /// Does the same with each estimator, and then compares them again. [`handle`](Estimator::handle) is this with an
    /// event.
    ///
    /// It is for what an [`Estimator`] can't be given, such as a [measurement of one's
    /// own](crate::Ins::handle_custom). `act` has to pass on the reports, because the comparison goes by them. Those of
    /// the best estimator also go to `report`.
    ///
    /// # Errors
    ///
    /// Returns the error of `act` for the best estimator if it fails for all of them. Otherwise, those for which it
    /// failed are dropped.
    pub fn for_each(
        &mut self,
        report: &mut dyn FnMut(MeasurementReport),
        mut act: impl FnMut(&mut I, &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError>,
    ) -> Result<(), NavError> {
        if !self.is_searching() {
            return act(&mut self.best.estimator, report);
        }
        let mut has_measured = false;
        let outcome = self.best.act(&mut act, &mut |one| {
            has_measured = true;
            report(one);
        });
        for other in self.others.iter_mut().flatten() {
            // Its error is of no use: another one's success ends it, and the best one's error stands for all.
            let _ = other.act(&mut act, &mut |_| has_measured = true);
        }
        let is_left = self.drop_failed();
        if has_measured || outcome.is_err() {
            self.compare();
        }
        if is_left { Ok(()) } else { outcome }
    }

    /// Drops all that have failed, unless every one has. Says whether one is left that hasn't.
    fn drop_failed(&mut self) -> bool {
        if self.best.has_failed {
            let mut others = self.others.iter_mut().flatten();
            let Some(other) = others.find(|other| !other.has_failed) else {
                return false;
            };
            core::mem::swap(&mut self.best, other);
        }
        for slot in &mut self.others {
            if slot.as_ref().is_some_and(|other| other.has_failed) {
                *slot = None;
            }
        }
        true
    }

    /// How likely the measurements are with `other`, relative to the best one.
    fn likelihood(&self, other: &Candidate<I>) -> f64 {
        libm::exp(self.best.cost - other.cost)
    }

    /// Puts the estimator with the lowest cost first, and drops those that are far worse or have come to the same
    /// solution.
    fn compare(&mut self) {
        for other in self.others.iter_mut().flatten() {
            if other.cost < self.best.cost {
                core::mem::swap(&mut self.best, other);
            }
        }
        let lowest = self.best.cost;
        self.best.cost = 0.0;
        let solution = self.best.estimator.solution();
        // All were given the same fixes, so an error of the receiver that lasts is no difference between them.
        let shared = self.best.estimator.lasting_position_error();
        let apart = NavSolution {
            position_covariance: with_deviations(&solution.position_covariance, shared, -1.0),
            ..solution
        };
        for slot in &mut self.others {
            let Some(other) = slot else { continue };
            other.cost -= lowest;
            let is_same = Difference::between(&apart, &other.estimator.solution())
                .is_some_and(|difference| difference.is_small(&apart));
            if other.cost > MARGIN || is_same {
                *slot = None;
            }
        }
    }
}

impl<I> Candidate<I> {
    const fn new(estimator: I, cost: f64) -> Self {
        Self {
            estimator,
            cost,
            has_failed: false,
        }
    }

    /// Does `act` with the estimator, adds what it reports to the cost, and notes whether it failed.
    fn act(
        &mut self,
        act: &mut impl FnMut(&mut I, &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError>,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let Self {
            estimator,
            cost,
            has_failed,
        } = self;
        let outcome = act(estimator, &mut |one| {
            if let Some(nis) = one.nis {
                // A NaN costs the most as well.
                *cost += (0.5 * nis).min(COST_LIMIT);
            }
            report(one);
        });
        *has_failed = outcome.is_err();
        outcome
    }
}

impl<I: Estimator, const OTHERS: usize> Estimator for HeadingSearch<I, OTHERS> {
    /// Gives the event to each estimator that is still running. `report` gets the reports of the best one.
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.for_each(report, |estimator, report| estimator.handle(event, report))
    }

    /// The solution of the estimator that fits best. While the search is on, its covariances are of all that are still
    /// running, each as likely as it fits: how uncertain they are themselves, and how far they are from the best one.
    fn solution(&self) -> NavSolution {
        let best = self.best.estimator.solution();
        if !self.is_searching() {
            return best;
        }
        let mut spread = Spread::of(&best);
        for other in self.others.iter().flatten() {
            spread.add(&best, &other.estimator.solution(), self.likelihood(other));
        }
        NavSolution {
            position_covariance: spread.mean(&spread.position),
            velocity_covariance: spread.mean(&spread.velocity),
            attitude_covariance: spread.mean(&spread.attitude),
            ..best
        }
    }

    fn advance(&mut self, now: Micros) -> Result<(), NavError> {
        self.for_each(&mut |_| {}, |estimator, _| estimator.advance(now))
    }

    fn finish(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.for_each(report, Estimator::finish)
    }

    fn lasting_position_error(&self) -> [Length; 3] {
        self.best.estimator.lasting_position_error()
    }

    fn rate(&self) -> Option<Vec3<Body, AngularRate>> {
        self.best.estimator.rate()
    }

    fn goes_by_imu(&self) -> bool {
        self.best.estimator.goes_by_imu()
    }
}

/// `start` with a heading that is larger by `angle`, in radians.
fn turned(start: &StartState, angle: f64) -> Result<StartState, NavError> {
    let to_ecef = Geodetic::from_ecef(&start.position)?.ned_to_ecef();
    let about_down = to_ecef.raw() * Vector3::new(0.0, 0.0, angle);
    let turn = UnitQuaternion::from_scaled_axis(about_down);
    Ok(StartState {
        attitude: Rot::from_raw(turn * start.attitude.raw()),
        ..*start
    })
}

/// How far one solution is from another, along north, east and down and in SI units.
struct Difference {
    /// The axes of the best solution.
    to_ned: Rot<Ecef, Ned>,
    position: Vector3<f64>,
    velocity: Vector3<f64>,
    attitude: Vector3<f64>,
}

impl Difference {
    /// From `best` to `other`, or `None` if `best` has no latitude.
    fn between(best: &NavSolution, other: &NavSolution) -> Option<Self> {
        let to_ned = Geodetic::from_ecef(&best.position).ok()?.ned_to_ecef().inverse();
        let turn = other.attitude.raw() * best.attitude.raw().inverse();
        Some(Self {
            to_ned,
            position: *(to_ned * (other.position - best.position)).si(),
            velocity: *(to_ned * (other.velocity - best.velocity)).si(),
            attitude: to_ned.raw() * turn.scaled_axis(),
        })
    }

    /// Whether each part is less than a standard deviation of `best`.
    fn is_small(&self, best: &NavSolution) -> bool {
        is_within(&self.position, best.position_covariance.si())
            && is_within(&self.velocity, best.velocity_covariance.si())
            && is_within(&self.attitude, best.attitude_covariance.si())
    }
}

/// Whether `difference` is less than a standard deviation by `covariance`. One that has no inverse says no.
fn is_within(difference: &Vector3<f64>, covariance: &Matrix3<f64>) -> bool {
    covariance
        .cholesky()
        .is_some_and(|factor| difference.dot(&factor.solve(difference)) < SAME)
}

/// The mean square of the errors of the best solution if any of several can be the right one. Along the axes of the best
/// one, in the squares of the SI units, and not yet divided by the weight.
struct Spread {
    position: Matrix3<f64>,
    velocity: Matrix3<f64>,
    attitude: Matrix3<f64>,
    weight: f64,
}

impl Spread {
    /// With the best solution alone, at a weight of 1.
    const fn of(best: &NavSolution) -> Self {
        Self {
            position: *best.position_covariance.si(),
            velocity: *best.velocity_covariance.si(),
            attitude: *best.attitude_covariance.si(),
            weight: 1.0,
        }
    }

    /// Counts `other` with `weight`. Leaves it out if one of the two has no latitude.
    fn add(&mut self, best: &NavSolution, other: &NavSolution, weight: f64) {
        let Some(difference) = Difference::between(best, other) else {
            return;
        };
        let Ok(place) = Geodetic::from_ecef(&other.position) else {
            return;
        };
        let turn = difference.to_ned * place.ned_to_ecef();
        self.position += about(&(turn * other.position_covariance), &difference.position) * weight;
        self.velocity += about(&(turn * other.velocity_covariance), &difference.velocity) * weight;
        self.attitude += about(&(turn * other.attitude_covariance), &difference.attitude) * weight;
        self.weight += weight;
    }

    /// One of the three, as the covariance that it is.
    fn mean<Q: Quantity>(&self, sum: &Matrix3<f64>) -> Covariance<Ned, Q> {
        Covariance::from_si(sum / self.weight)
    }
}

/// The mean square about a point that is `difference` from the mean, in the square of the SI unit.
fn about<Q: Quantity>(covariance: &Covariance<Ned, Q>, difference: &Vector3<f64>) -> Matrix3<f64> {
    covariance.si() + difference * difference.transpose()
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use uom::si::f64::{Acceleration, AngularVelocity, MagneticFluxDensity, Velocity};
    use uom::si::length;

    use super::*;
    use crate::{Covariance, LatitudeLongitude, MeasurementKind, Outcome, StartBiases, StartSigmas};

    /// An estimator that stays at its start, and whose measurements have the NIS that a test gives it.
    #[derive(Clone, Debug)]
    struct Scripted {
        start: StartState,
        /// Degrees from the stated heading.
        off: f64,
        /// Of the position, along each axis and in square metres.
        variance: f64,
        /// The part of the variance that stands for errors of the receiver that last.
        lasting: f64,
    }

    impl Estimator for Scripted {
        fn handle(&mut self, _: &SensorEvent, _: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
            Ok(())
        }

        fn lasting_position_error(&self) -> [Length; 3] {
            [Length::new::<length::meter>(self.lasting.sqrt()); 3]
        }

        fn solution(&self) -> NavSolution {
            let sigmas = self.start.sigmas;
            NavSolution {
                time: self.start.time,
                position: self.start.position,
                velocity: self.start.velocity,
                attitude: self.start.attitude,
                accel_bias: Vec3::zeros(),
                gyro_bias: Vec3::zeros(),
                position_covariance: Covariance::from_si(Matrix3::identity() * self.variance),
                velocity_covariance: Covariance::from_si(Matrix3::identity()),
                attitude_covariance: Covariance::from_si(
                    Matrix3::identity() * sigmas.heading.get::<angle::radian>().powi(2),
                ),
            }
        }
    }

    fn start(heading_sigma: f64) -> StartState {
        let place = Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(45.0),
                longitude: Angle::new::<angle::degree>(10.0),
            },
            Length::default(),
        )
        .unwrap();
        StartState {
            time: Micros(0),
            position: place.to_ecef(),
            velocity: Vec3::zeros(),
            attitude: place.ned_to_ecef() * Rot::level_north(),
            biases: StartBiases::default(),
            sigmas: StartSigmas {
                position: Length::default(),
                velocity: Velocity::default(),
                tilt: Angle::default(),
                heading: Angle::new::<angle::degree>(heading_sigma),
                accel_bias: Acceleration::default(),
                gyro_bias: AngularVelocity::default(),
                baro_bias: Length::default(),
                mag_bias: MagneticFluxDensity::default(),
            },
        }
    }

    fn heading(start: &StartState) -> f64 {
        let to_ned = Geodetic::from_ecef(&start.position).unwrap().ned_to_ecef().inverse();
        (to_ned * start.attitude)
            .roll_pitch_heading()
            .heading
            .get::<angle::degree>()
    }

    fn search(heading_sigma: f64) -> HeadingSearch<Scripted> {
        HeadingSearch::new(&start(heading_sigma), |start| {
            Ok(Scripted {
                start: *start,
                off: heading(start),
                variance: 1.0,
                lasting: 0.0,
            })
        })
        .unwrap()
    }

    /// Gives each estimator a measurement with the NIS that `nis` says for its heading.
    fn measure(search: &mut HeadingSearch<Scripted>, nis: impl Fn(f64) -> f64) -> Vec<MeasurementReport> {
        let mut reports = Vec::new();
        search
            .for_each(&mut |report| reports.push(report), |one, report| {
                report(report_with(nis(one.off)));
                Ok(())
            })
            .unwrap();
        reports
    }

    fn report_with(nis: f64) -> MeasurementReport {
        MeasurementReport {
            measured_at: Micros(0),
            kind: MeasurementKind::BaroHeight,
            nis: Some(nis),
            degrees_of_freedom: 1,
            outcome: Outcome::Accepted,
        }
    }

    /// To the nearest degree.
    fn whole(degrees: f64) -> i32 {
        std::format!("{degrees:.0}").parse().unwrap()
    }

    fn headings(search: &HeadingSearch<Scripted>) -> Vec<i32> {
        let others = search.others.iter().flatten();
        let mut all: Vec<i32> = core::iter::once(&search.best)
            .chain(others)
            .map(|one| whole(one.estimator.off))
            .collect();
        all.sort_unstable();
        all
    }

    #[test]
    fn a_heading_that_is_not_known_is_tried_all_around() {
        let search = search(180.0);
        assert!(search.is_searching());
        assert_eq!(search.running(), 8);
        let mut all = headings(&search);
        // South is 180 or -180, by rounding.
        for heading in &mut all {
            *heading = heading.rem_euclid(360);
        }
        all.sort_unstable();
        assert_eq!(all, [0, 45, 90, 135, 180, 225, 270, 315]);
        let sigma = search.best().start.sigmas.heading.get::<angle::degree>();
        assert!((sigma - 22.5).abs() < 1e-12);
        assert_eq!(whole(search.best().off), 0);
    }

    #[test]
    fn a_heading_that_is_known_gets_one_estimator_with_the_start_as_it_is() {
        for sigma in [0.0, 3.0, 22.5] {
            let search = search(sigma);
            assert!(!search.is_searching());
            assert_eq!(search.best().start, start(sigma));
        }
        assert!(search(22.6).is_searching());
    }

    /// 180 degrees are 6 standard deviations of 30 degrees, and 135 are 4.5.
    #[test]
    fn a_heading_far_from_the_stated_one_is_dropped_at_the_first_measurement() {
        let mut search = search(30.0);
        let _ = measure(&mut search, |_| 1.0);
        assert_eq!(headings(&search), [-135, -90, -45, 0, 45, 90, 135]);
    }

    #[test]
    fn the_one_that_fits_leads_and_is_the_last() {
        let mut search = search(180.0);
        // 90 degrees fits. The others are off by up to twice the limit.
        let misfit = |off: f64| 10.0 * (1.0 - (off - 90.0).to_radians().cos());
        let reports = measure(&mut search, misfit);
        // The report is of the one that led before.
        assert_eq!(reports.len(), 1);
        assert_eq!(whole(search.best().off), 90);
        for _ in 0..10 {
            let _ = measure(&mut search, misfit);
        }
        assert!(!search.is_searching());
        assert_eq!(measure(&mut search, misfit), [report_with(misfit(search.best().off))]);
    }

    #[test]
    fn one_wrong_fix_ends_no_estimator() {
        let mut search = search(180.0);
        // A position and a velocity that only one heading fits, and a NIS that is no number.
        for wild in [1e9, f64::NAN] {
            let _ = measure(&mut search, |off| if whole(off) == 45 { 0.0 } else { wild });
        }
        assert_eq!(search.running(), 8);
    }

    #[test]
    fn estimators_that_agree_become_one() {
        let mut search = search(180.0);
        search
            .for_each(&mut |_| {}, |one, report| {
                one.start.attitude = start(0.0).attitude;
                report(report_with(1.0));
                Ok(())
            })
            .unwrap();
        assert_eq!(search.running(), 1);
    }

    /// Each is 3 m from the next, and all state 10 m. If that is an error of the fixes, which they share, they differ.
    #[test]
    fn a_lasting_error_of_the_fixes_does_not_make_estimators_agree() {
        let running = |lasting| {
            let mut search = search(180.0);
            let place = search.best().start.position;
            search
                .for_each(&mut |_| {}, |one, report| {
                    one.start.attitude = start(0.0).attitude;
                    one.start.position = place + Vec3::earth_fixed::<length::meter>(one.off / 15.0, 0.0, 0.0);
                    (one.variance, one.lasting) = (1.0 + 100.0, lasting);
                    report(report_with(1.0));
                    Ok(())
                })
                .unwrap();
            search.running()
        };
        assert_eq!(running(100.0), 8);
        assert!(running(0.0) < 8);
    }

    #[test]
    fn one_that_fails_is_dropped_and_a_failure_of_all_is_returned() {
        let failure = NavError::Invalid { what: "test" };
        let mut search = search(180.0);
        let fail_if = |fails: fn(i32) -> bool| {
            move |one: &mut Scripted, _: &mut dyn FnMut(MeasurementReport)| {
                if fails(whole(one.off)) { Err(failure) } else { Ok(()) }
            }
        };
        assert_eq!(search.for_each(&mut |_| {}, fail_if(|_| true)), Err(failure));
        assert_eq!(search.running(), 8);
        // The best one fails, and another takes its place.
        assert_eq!(
            search.for_each(&mut |_| {}, fail_if(|off| off == 0 || off == 90)),
            Ok(())
        );
        assert_eq!(search.running(), 6);
        assert!(!headings(&search).contains(&0) && !headings(&search).contains(&90));
    }

    /// The first estimator and the one after it fail, once they have reported a fit that no other one has. If one of them
    /// stayed, it would lead.
    #[test]
    fn all_that_fail_are_dropped_whichever_of_them_comes_first() {
        let mut search = search(180.0);
        let outcome = search.for_each(&mut |_| {}, |one, report| {
            let has_failed = [0, 45].contains(&whole(one.off));
            report(report_with(if has_failed { 0.0 } else { 4.0 }));
            if has_failed {
                Err(NavError::Invalid { what: "test" })
            } else {
                Ok(())
            }
        });
        assert_eq!(outcome, Ok(()));
        assert_eq!(search.running(), 6);
        assert!(!headings(&search).contains(&0) && !headings(&search).contains(&45));
    }

    /// Only the stated heading and one other are left, at the same place and equally likely.
    #[test]
    fn the_solution_counts_how_uncertain_the_others_are_themselves() {
        let mut search = search(180.0);
        for slot in search.others.iter_mut().skip(1) {
            *slot = None;
        }
        let other = search.others[0].as_mut().unwrap();
        other.cost = 0.0;
        other.estimator.variance = 100.0;
        let variance = search.solution().position_covariance.si().m11;
        assert!((variance - 50.5).abs() < 1e-9, "{variance}");
    }

    /// 57 degrees are the radian that the start states. The eight are a coarse picture of that.
    #[test]
    fn the_solution_is_as_uncertain_as_the_headings_that_are_left() {
        let sigma =
            |search: &HeadingSearch<Scripted>| search.solution().attitude_covariance.si().m33.sqrt().to_degrees();
        let mut search = search(57.3);
        assert!((sigma(&search) - 57.3).abs() < 6.0, "{}", sigma(&search));
        for _ in 0..10 {
            let _ = measure(&mut search, |off| if whole(off) == 45 { 0.0 } else { 10.0 });
        }
        assert!((sigma(&search) - 22.5).abs() < 1e-9, "{}", sigma(&search));
    }

    #[test]
    fn an_error_of_a_start_is_returned() {
        let refused = NavError::Invalid { what: "test" };
        let result: Result<HeadingSearch<Scripted>, _> =
            HeadingSearch::new(&start(180.0), |_| Err(NavError::Invalid { what: "test" }));
        assert_eq!(result.err(), Some(refused));
    }
}
