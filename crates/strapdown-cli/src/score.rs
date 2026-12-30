//! How far an estimator is from fixes that it was not given.
//!
//! [`score_withheld`] keeps back some of a recording's fixes by a schedule ([`Withhold`]), and
//! compares the estimator's track with them. **The withheld fixes are the same receiver's as those
//! that are used, so the result measures agreement with GNSS, not the distance from the truth.** An
//! error that lasts longer than the fixes are withheld, such as that of reflected signals, is in both.

use std::path::Path;

use strapdown::uom::si::f64::Length;
use strapdown::uom::si::length;
use strapdown::{
    Body, Ecef, Estimator, Geodetic, GnssFix, MeasurementKind, MeasurementReport, Micros, NavError, NavSolution,
    Position, SensorEvent, SensorSample, SensorSource, StartState, Vec3,
};

use crate::config::EstimatorConfig;
use crate::log::{LogReader, Segment};
use crate::replay::{AnyScheme, NisTotal, ReplayError, Running, Tally, refuse_local, root_cause};

/// How near the beginning of a [`Withhold::KeepEvery`] schedule, in microseconds, the first fix is
/// given although a period has not passed.
const AT_THE_BEGINNING: u64 = 500_000;

/// How much short of a period, in microseconds, the time between two fixes of a
/// [`Withhold::KeepEvery`] schedule may be: a receiver's fixes come some milliseconds early or late.
const EARLY: u64 = 100_000;

/// Which fixes an estimator is not given.
///
/// The schedule begins with the run, or in [`score_estimator`] when the settling time ends. A
/// [`Withholding`] applies it to the fixes of one run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Withhold {
    /// It gets every fix.
    None,
    /// It gets the first fix that comes at least this long after the last one it got.
    ///
    /// - A fix that is up to 0.1 s early still counts, so that a receiver's jitter does not lengthen
    ///   the time between fixes.
    /// - The beginning of the schedule counts as a fix given, except that the first fix is also given
    ///   if it comes within half a second of it.
    /// - From a receiver with one fix a second, that is 1 in 5 for 5 s, whatever fraction of a second
    ///   its fixes come at.
    /// - A receiver slower than the period gets every fix, save a first one that comes before the
    ///   period has passed.
    KeepEvery(Micros),
    /// It gets every fix for some time, then none for some time, and so on.
    Outage {
        /// How long it gets the fixes. The end of this time is part of the outage.
        on: Micros,
        /// How long it gets none.
        off: Micros,
    },
}

/// [`Withhold`] applied to the fixes of one run, in the order that they come.
///
/// # Examples
///
/// ```
/// use strapdown::Micros;
/// use strapdown_cli::score::{Withhold, Withholding};
///
/// let mut schedule = Withholding::new(Withhold::KeepEvery(Micros(5_000_000)));
/// let kept: Vec<u64> = (0..12).filter(|second| schedule.keeps(Micros(second * 1_000_000))).collect();
/// assert_eq!(kept, [0, 5, 10]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Withholding {
    withhold: Withhold,
    /// When the last fix was given, after the schedule began, if one was.
    last_given: Option<Micros>,
}

impl Withholding {
    /// A schedule that begins now.
    pub const fn new(withhold: Withhold) -> Self {
        Self {
            withhold,
            last_given: None,
        }
    }

    /// Whether the estimator gets the fix that was measured `since_beginning` after the schedule
    /// began.
    ///
    /// Ask about the fixes in the order of time. Asking again about the last fix that was given gets
    /// the same answer, and a time before it gets `false`.
    pub const fn keeps(&mut self, since_beginning: Micros) -> bool {
        match self.withhold {
            Withhold::None => true,
            Withhold::KeepEvery(period) => {
                let wait = period.0.saturating_sub(EARLY);
                let given = match self.last_given {
                    None => since_beginning.0 < AT_THE_BEGINNING || since_beginning.0 >= wait,
                    Some(last) => since_beginning.0 == last.0 || since_beginning.0 >= last.0.saturating_add(wait),
                };
                if given {
                    self.last_given = Some(since_beginning);
                }
                given
            }
            Withhold::Outage { on, off } => match since_beginning.0.checked_rem(on.0.saturating_add(off.0)) {
                Some(into_period) => into_period < on.0,
                // Nothing is withheld in a period of no length.
                None => true,
            },
        }
    }
}

/// Where a vehicle was during one run, from which its position at any time between is found.
///
/// A track must not cross from one run to the next: make a new one for each.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
/// use strapdown::{Covariance, FixVelocity, Geodetic, GnssFix, LatitudeLongitude, Micros, Vec3};
/// use strapdown_cli::score::{Track, horizontal_errors};
///
/// let start = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(45.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let place = |east: f64| {
///     start.to_ecef() + start.ned_to_ecef() * Vec3::north_east_down::<length::meter>(0.0, east, 0.0)
/// };
/// let mut track = Track::default();
/// track.push(Micros(0), place(0.0));
/// track.push(Micros(1_000_000), place(20.0));
///
/// // Half way in time, the vehicle was at 10 m. This fix says 13 m.
/// let fix = GnssFix {
///     position: place(13.0),
///     position_covariance: Covariance::from_standard_deviations::<length::meter>([4.0, 4.0, 6.0]),
///     has_height: true,
///     velocity: FixVelocity::None,
/// };
/// let errors = horizontal_errors(&track, &[(Micros(500_000), fix)]);
/// assert!((errors.max.get::<length::meter>() - 3.0).abs() < 1e-6);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct Track {
    /// In the order of time.
    points: Vec<(Micros, Vec3<Ecef, Position>)>,
}

impl Track {
    /// Adds where the vehicle was at `time`. A point from before the newest one is left out.
    pub fn push(&mut self, time: Micros, position: Vec3<Ecef, Position>) {
        if self.points.last().is_none_or(|(newest, _)| time >= *newest) {
            self.points.push((time, position));
        }
    }

    /// Where the vehicle was at `time`, on a straight line between the points around it. `None`
    /// before the first point and after the last.
    fn at(&self, time: Micros) -> Option<Vec3<Ecef, Position>> {
        let next = self.points.partition_point(|(point, _)| *point < time);
        let (later, there) = *self.points.get(next)?;
        if later == time {
            return Some(there);
        }
        let (earlier, here) = *self.points.get(next.checked_sub(1)?)?;
        let fraction = time.since(earlier)?.as_seconds() / later.since(earlier)?.as_seconds();
        Some(here + (there - here) * fraction)
    }
}

/// Distances, in a few numbers. All but the count are NaN if there are none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorSummary {
    /// How many distances there are.
    pub count: usize,
    /// The root of their mean square.
    pub rms: Length,
    /// The one in the middle, or the mean of the two there.
    pub median: Length,
    /// The 95th percentile, on a straight line between the two distances around it.
    pub p95: Length,
    /// The largest.
    pub max: Length,
}

impl ErrorSummary {
    /// The summary of `distances`, for example those that [`horizontal_distances`] gives for each run
    /// of a log.
    pub fn new(distances: Vec<Length>) -> Self {
        let mut distances: Vec<f64> = distances
            .into_iter()
            .map(|distance| distance.get::<length::meter>())
            .collect();
        distances.sort_by(f64::total_cmp);
        let squares: f64 = distances.iter().map(|distance| distance * distance).sum();
        let metres = Length::new::<length::meter>;
        Self {
            count: distances.len(),
            rms: metres((squares / distances.len() as f64).sqrt()),
            median: metres(percentile(&distances, 50)),
            p95: metres(percentile(&distances, 95)),
            max: metres(percentile(&distances, 100)),
        }
    }
}

/// The value that `percent` of the way through `sorted` lies, or NaN if that is empty.
fn percentile(sorted: &[f64], percent: usize) -> f64 {
    let hundredths = sorted.len().saturating_sub(1).saturating_mul(percent);
    let (index, rest) = (hundredths / 100, hundredths % 100);
    let below = sorted.get(index).copied().unwrap_or(f64::NAN);
    let above = sorted.get(index.saturating_add(1)).copied().unwrap_or(below);
    below + (above - below) * (rest as f64 / 100.0)
}

/// How far `track` is from each of `fixes` at the time of the fix, in the plane of north and east
/// there.
///
/// Some fixes have no distance, so there may be fewer distances than fixes: one from before the track's
/// first point or after its last one, and one within 50 km of the Earth's centre, where no direction is
/// north (`NavError::NearEarthCentre`).
pub fn horizontal_distances(track: &Track, fixes: &[(Micros, GnssFix)]) -> Vec<Length> {
    let distance = |(time, fix): &(Micros, GnssFix)| {
        let to_ned = Geodetic::from_ecef(&fix.position).ok()?.ned_to_ecef().inverse();
        let off = to_ned * (track.at(*time)? - fix.position);
        let off = off.get::<length::meter>();
        Some(Length::new::<length::meter>(off.x.hypot(off.y)))
    };
    fixes.iter().filter_map(distance).collect()
}

/// The summary of the [`horizontal_distances`] of `track` from `fixes`. Its count says how many of the
/// fixes lie within the track.
pub fn horizontal_errors(track: &Track, fixes: &[(Micros, GnssFix)]) -> ErrorSummary {
    ErrorSummary::new(horizontal_distances(track, fixes))
}

/// How an estimator did without some of the fixes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WithheldScore {
    /// The horizontal errors at the withheld fixes. Those outside the track of their run are not
    /// counted.
    pub errors: ErrorSummary,
    /// The normalised innovation squared (NIS) **per degree of freedom** of the positions that the
    /// estimator did get, also of those that it rejected, or NaN if it got none. The NIS of a
    /// [`MeasurementReport`] is not divided in this way.
    pub position_nis_per_degree_of_freedom: f64,
}

/// Replays `log` through the estimator that `config` asks for without the fixes that `withhold` keeps
/// back, and compares the track with those.
///
/// Each run starts a new estimator, a new schedule and a new track. The track is that of the GNSS
/// antenna, which is what the fixes measure. It is held in memory for one run at a time.
///
/// Between two solutions, which are one IMU interval apart, the track is a straight line. So a withheld
/// fix that is followed by a used one in the same interval is compared with a point that already knows
/// of that later fix.
///
/// [`score_estimator`] does the same for an estimator that no config names, and for one that uses a magnetometer: an
/// [`AnyScheme`] needs the date of the log for that, which this function doesn't have.
///
/// # Errors
///
/// Returns a [`ReplayError`] if a setting cannot be used, if the log cannot be read, is damaged, is nowhere on the Earth or
/// has no start state, or if the estimator fails.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown::Micros;
/// use strapdown::uom::si::length;
/// use strapdown_cli::config::{EstimatorConfig, EstimatorKind};
/// use strapdown_cli::replay::ReplayError;
/// use strapdown_cli::score::{Withhold, score_withheld};
///
/// let ekf = EstimatorConfig::new(EstimatorKind::Ekf);
/// let score = score_withheld(&ekf, Path::new("drive.mcap"), Withhold::KeepEvery(Micros(5_000_000)))?;
/// let rms = score.errors.rms.get::<length::meter>();
/// println!("{rms:.1} m RMS over {} fixes", score.errors.count);
/// # Ok::<(), ReplayError>(())
/// ```
pub fn score_withheld(config: &EstimatorConfig, log: &Path, withhold: Withhold) -> Result<WithheldScore, ReplayError> {
    config.check_named()?;
    refuse_local(log)?;
    score_estimator(config.name(), log, withhold, Micros(0), config.lever_arm(), |start| {
        Ok(Box::new(AnyScheme::new(config, start, None)?))
    })
}

/// Does what [`score_withheld`] does for any estimator: `new_estimator` makes one at the start state of
/// each run.
///
/// Errors call the estimator `name`. `lever_arm` leads from the point that it navigates to the GNSS
/// antenna, along the axes of the log's IMU data.
///
/// An estimator may need time to find its attitude. During the first `settling` of each run it gets
/// every fix, and nothing counts. After that `withhold` begins, as if the run started there, and
/// everything counts. [`score_withheld`] gives an estimator no such time.
///
/// # Errors
///
/// Returns a [`ReplayError`] if the log cannot be read, is damaged or has no start state, or if the
/// estimator cannot be made or fails.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown::estimate::covariance::Dense;
/// use strapdown::estimate::gaussian::Ekf;
/// use strapdown::uom::si::{acceleration, angular_velocity};
/// use strapdown::{
///     AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, Ins, InsConfig, InsNoise, MagBiasWalk, WindWalk,
///     Micros, NavState15, StartState, Vec3,
/// };
/// use strapdown_cli::replay::ReplayError;
/// use strapdown_cli::score::{Withhold, score_estimator};
///
/// // An EKF without the covariance reset, which a config cannot ask for.
/// let noise = InsNoise {
///     accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.05),
///     gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-3),
///     accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
///     gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-5),
///     baro_bias: BaroBiasWalk::from_si(0.0),
///     mag_bias: MagBiasWalk::from_si(0.0),
///     wind: WindWalk::LIGHT_TURBULENCE,
///     blocks: strapdown::BlockNoise::DEFAULT,
/// };
/// let log = Path::new("drive.mcap");
/// let score = score_estimator("ekf, no reset", log, Withhold::None, Micros(0), Vec3::zeros(), |start| {
///     let mean: NavState15<f64> = start.mean();
///     let filter = Ekf::new(mean, Dense::new(start.covariance()?)?)?;
///     Ok(Box::new(Ins::new(filter, start.time, InsConfig::new(noise))?))
/// })?;
/// println!("position NIS: {:.2} per degree of freedom", score.position_nis_per_degree_of_freedom);
/// # Ok::<(), ReplayError>(())
/// ```
pub fn score_estimator(
    name: &str,
    log: &Path,
    withhold: Withhold,
    settling: Micros,
    lever_arm: Vec3<Body, Position>,
    new_estimator: impl FnMut(&StartState) -> Result<Box<dyn Estimator>, NavError>,
) -> Result<WithheldScore, ReplayError> {
    let mut reader = LogReader::open(log)?;
    let mut tally = Tally::default();
    let method = Method {
        withhold,
        settling,
        lever_arm,
    };
    let compared = score_runs(name, &mut reader, method, &mut tally, new_estimator)
        .map_err(|error| root_cause(error, &mut reader))?;
    if tally.is_empty() {
        return Err(ReplayError::NoRun { path: log.to_owned() });
    }
    Ok(WithheldScore {
        errors: ErrorSummary::new(compared.distances),
        position_nis_per_degree_of_freedom: compared.position_nis.per_degree(),
    })
}

/// The time of `solution`, and where the antenna at the end of `lever_arm` is then.
pub(crate) fn antenna(solution: &NavSolution, lever_arm: Vec3<Body, Position>) -> (Micros, Vec3<Ecef, Position>) {
    (solution.time, solution.position + solution.attitude * lever_arm)
}

/// How an estimator is compared with the fixes.
#[derive(Clone, Copy)]
struct Method {
    withhold: Withhold,
    /// How long at the beginning of each run the estimator gets every fix and nothing counts.
    settling: Micros,
    /// From the point that the estimator navigates to the antenna.
    lever_arm: Vec3<Body, Position>,
}

impl Method {
    /// The antenna's place in `solution`, with its time.
    fn antenna(&self, solution: &NavSolution) -> (Micros, Vec3<Ecef, Position>) {
        antenna(solution, self.lever_arm)
    }

    /// Whether what was measured at `time` counts in a run that began at `start`. A time before that
    /// is taken for the start itself.
    fn counts(&self, time: Micros, start: Micros) -> bool {
        time.since(start).unwrap_or(Micros(0)) >= self.settling
    }

    /// The fix in `event`, if it has one that is withheld in a run that began at `start`. One from
    /// before the start is not, nor is one from the settling time.
    fn fix_kept_back(&self, schedule: &mut Withholding, event: &SensorEvent, start: Micros) -> Option<GnssFix> {
        let SensorSample::Gnss(fix) = event.sample else {
            return None;
        };
        let since_settled = event.measured_at.since(start)?.since(self.settling)?;
        (!schedule.keeps(since_settled)).then_some(fix)
    }
}

/// What the runs of a log add up to, of what counts in them.
#[derive(Default)]
struct Compared {
    /// The horizontal distances at the withheld fixes.
    distances: Vec<Length>,
    /// The NIS of the positions that the estimator got.
    position_nis: NisTotal,
}

/// Compares the estimators that `new_estimator` makes with the fixes in every run of `log`.
fn score_runs(
    name: &str,
    log: &mut LogReader,
    method: Method,
    tally: &mut Tally,
    mut new_estimator: impl FnMut(&StartState) -> Result<Box<dyn Estimator>, NavError>,
) -> Result<Compared, ReplayError> {
    let mut compared = Compared::default();
    while let Some((start, mut events)) = log.next_segment()? {
        let estimator = Running::start(name, &start, tally, &mut new_estimator)?;
        score_run(estimator, &start, &mut events, method, &mut compared)?;
    }
    Ok(compared)
}

/// Gives `estimator` the `events` of one run but for the fixes that are withheld, and adds how it did
/// to `compared`.
fn score_run(
    mut estimator: Running<'_>,
    start: &StartState,
    events: &mut Segment<'_>,
    method: Method,
    compared: &mut Compared,
) -> Result<(), ReplayError> {
    let mut track = Track::default();
    let mut withheld = Vec::new();
    let (time, position) = method.antenna(&estimator.solution());
    track.push(time, position);
    let mut schedule = Withholding::new(method.withhold);
    let mut count = |report: MeasurementReport| {
        // A report may come long after its fix, so it is the time of the fix that counts.
        if report.kind == MeasurementKind::GnssPosition && method.counts(report.measured_at, start.time) {
            compared.position_nis.add(&report);
        }
    };
    while let Some(event) = events.next()? {
        if let Some(fix) = method.fix_kept_back(&mut schedule, &event, start.time) {
            withheld.push((event.measured_at, fix));
            continue;
        }
        estimator.handle(&event, &mut count)?;
        let (time, position) = method.antenna(&estimator.solution());
        track.push(time, position);
    }
    estimator.end(&mut count)?;
    compared.distances.extend(horizontal_distances(&track, &withheld));
    Ok(())
}
