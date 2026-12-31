//! The analyses of a scenario, for a run that is in a log: of a vehicle that something commands, or a real one.

use std::path::Path;
use std::sync::Arc;

use strapdown::uom::si::f64::Time;
use strapdown::uom::si::time;
use strapdown::{Geodetic, Micros, SensorSample, SensorSource, StartState, Vec3};
use strapdown_physics::SensorErrors;

use super::budget::Budgeting;
use super::observability::{Doing, MOST_STEPS, PartOfTheWay, STEP_S, Speed, Watched, parts_of_the_way};
use super::perfect::{Listener, setting, with_a_large_stack};
use super::{BudgetReport, ObservabilityReport, SimulationError};
use crate::config::{Date, EstimatorConfig};
use crate::log::{FlightTruth, LogItem, LogReader};
use crate::magnetic_field::earth_magnetic_field;
use crate::replay::{ReplayError, failed, refuse_local};
use crate::scenario::{TrueErrors, beyond_a_covariance, pascals_per_meter};

/// Slower than this a vehicle stands, in m/s. A real one never does quite.
const STANDS: f64 = 0.3;
/// If its heading turns faster than this, it is turning, in degrees per second.
const TURNS: f64 = 2.0;
/// If its speed changes by more than this, it is speeding up or braking, in m/s^2.
const CHANGES_SPEED: f64 = 0.3;

/// Says which states of each of the `estimators` the measurements in `log` show, how well, and which part of the way does it.
///
/// It is what [`observability`](super::observability) says of a scenario, and also works for a vehicle that something commands. The estimators
/// begin at the start that is in the log, and get what it has of that run; a log of several runs is read up to the second one. Times are those of the
/// log. The estimators linearize about what they estimate themselves, so the noise in a log makes a small difference.
///
/// What the vehicle does is from its true motion, which only the log of a simulation has. Any other log is a single part, called `moving`.
///
/// # Errors
///
/// Returns a [`SimulationError`] if there is no estimator, if one isn't an EKF, or if it can't be used or fails, and if the log can't be read, has no
/// run or is of a vehicle that is nowhere on the Earth.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown_cli::config::{EstimatorConfig, EstimatorKind};
/// use strapdown_cli::simulation::observability_of_log;
///
/// let estimator = EstimatorConfig::new(EstimatorKind::Ekf);
/// println!("{}", observability_of_log(Path::new("drive.mcap"), None, &[estimator])?[0]);
/// # Ok::<(), strapdown_cli::simulation::SimulationError>(())
/// ```
pub fn observability_of_log(
    log: &Path,
    date: Option<Date>,
    estimators: &[EstimatorConfig],
) -> Result<Vec<ObservabilityReport>, SimulationError> {
    check(log, estimators)?;
    with_a_large_stack(|| {
        let run = RecordedRun::read(log)?;
        let duration = run.end.as_seconds() - run.start.time.as_seconds();
        let times = run.times(Time::new::<time::second>((duration / MOST_STEPS).max(STEP_S)));
        let mut watched = Vec::new();
        for config in estimators {
            watched.push(Watched::new(config, &run.start, date).map_err(|cause| setting(config, cause))?);
        }
        play(log, &times, estimators, &mut watched)?;
        let parts = run.parts_of_the_way(&times);
        let report = |estimator: Watched| estimator.report(&times, &parts);
        Ok(watched.into_iter().filter_map(report).collect())
    })
}

/// Says how large the errors of each of the `estimators` are on the way in `log`, what the estimator says of that, and how much each source of
/// error adds.
///
/// It is what [`error_budget`](super::error_budget) says of a scenario, and also works for a vehicle that something commands. The `log` should be
/// of a run with sensors that have no errors or small ones, because only the way and the times of the measurements count. Which errors the sensors have
/// is in `errors`: those of the first IMU, of the receiver, of the barometer and of the magnetometer. The noise of all others is as large as each of
/// their measurements states. The start is as far off as the one in the log says.
///
/// There is a [moment](super::BudgetAt) each `interval` from the start on, and one at the end. Times are those of the log.
///
/// # Errors
///
/// Those of [`observability_of_log`], and a [`SimulationError`] if there are several receivers or if the interval isn't more than zero.
pub fn error_budget_of_log(
    log: &Path,
    date: Option<Date>,
    estimators: &[EstimatorConfig],
    errors: &SensorErrors,
    interval: Time,
) -> Result<Vec<BudgetReport>, SimulationError> {
    check(log, estimators)?;
    let unusable = |what| Err(SimulationError::Sensors { what });
    if errors.more_gnss.iter().any(Option::is_some) {
        return unusable("sensors.gnss.receivers: this analysis works with one receiver");
    }
    if !(interval.value.is_finite() && interval.value > 0.0) {
        return unusable("the interval between the moments of a budget has to be more than zero");
    }
    with_a_large_stack(|| {
        let run = RecordedRun::read(log)?;
        let times = run.times(interval);
        let truth = Arc::new(run.true_errors(errors, date)?);
        let mut budgeting = Vec::new();
        for config in estimators {
            let estimator = Budgeting::new(config, &run.start, date, &truth);
            budgeting.push(estimator.map_err(|cause| setting(config, cause))?);
        }
        play(log, &times, estimators, &mut budgeting)?;
        let left_out = beyond_a_covariance(errors);
        let report = |estimator: Budgeting| estimator.report(left_out.clone());
        Ok(budgeting.into_iter().map(report).collect())
    })
}

/// Refuses what no analysis can use.
fn check(log: &Path, estimators: &[EstimatorConfig]) -> Result<(), SimulationError> {
    if estimators.is_empty() {
        return Err(SimulationError::NoEstimator);
    }
    Ok(refuse_local(log)?)
}

/// What there is to know of the first run in a log before its events are played.
struct RecordedRun {
    start: StartState,
    /// When the last interval of its IMU ended.
    end: Micros,
    /// How the vehicle truly moved, if the log says.
    truth: Vec<FlightTruth>,
}

impl RecordedRun {
    fn read(log: &Path) -> Result<Self, SimulationError> {
        let mut run: Option<Self> = None;
        for record in LogReader::open(log)? {
            match (record?.item, &mut run) {
                (LogItem::Start(start), None) => {
                    run = Some(Self {
                        start,
                        end: start.time,
                        truth: Vec::new(),
                    });
                }
                (LogItem::Start(_), Some(_)) => break,
                (LogItem::Event(event), Some(run)) if matches!(event.sample, SensorSample::Imu(_)) => {
                    run.end = run.end.max(event.measured_at);
                }
                (LogItem::Truth(truth), Some(run)) => run.truth.push(truth),
                _ => {}
            }
        }
        run.ok_or_else(|| SimulationError::Estimator(ReplayError::NoRun { path: log.to_owned() }))
    }

    /// Every `interval` from the start on, and the end.
    fn times(&self, interval: Time) -> Vec<Micros> {
        let step = Micros::from_seconds(interval.get::<time::second>()).unwrap_or(self.end);
        let mut times: Vec<_> = (1_u64..)
            .map_while(|index| self.start.time.0.checked_add(step.0.checked_mul(index)?))
            .map(Micros)
            .take_while(|time| *time < self.end)
            .collect();
        times.push(self.end);
        times
    }

    fn true_errors(&self, errors: &SensorErrors, date: Option<Date>) -> Result<TrueErrors, SimulationError> {
        let position = &self.start.position;
        let numbers = || {
            let height = Geodetic::from_ecef(position)?.height();
            let field = date.map_or_else(|| Ok(Vec3::zeros()), |date| earth_magnetic_field(position, date))?;
            Ok(TrueErrors::new(errors, pascals_per_meter(height)?, field))
        };
        numbers().map_err(|cause| SimulationError::Estimator(failed("the start of the log", self.start.time, cause)))
    }

    /// The parts of the way, each with the number of the `times` at its end.
    fn parts_of_the_way(&self, times: &[Micros]) -> Vec<(PartOfTheWay, usize)> {
        if self.truth.is_empty() {
            let whole = PartOfTheWay {
                from_s: self.start.time.as_seconds(),
                to_s: self.end.as_seconds(),
                doing: "moving".to_owned(),
            };
            return vec![(whole, times.len())];
        }
        parts_of_the_way(self.start.time, times, |from, to| self.doing(from, to))
    }

    /// What the vehicle has done from one time to the other, taken together: a real one is never quite steady.
    fn doing(&self, from: Micros, to: Micros) -> Doing {
        let (Some(first), Some(last)) = (self.truth_at(from), self.truth_at(to)) else {
            return Doing::Standing;
        };
        let seconds = last.time.as_seconds() - first.time.as_seconds();
        if seconds <= 0.0 {
            return Doing::Standing;
        }
        let speeds = [first, last].map(|truth| truth.state.velocity.norm().value);
        let [before, after] = speeds;
        let turn = heading_change(first, last).to_degrees() / seconds;
        let turns = turn.abs() > TURNS;
        if before.max(after) < STANDS && !turns {
            return Doing::Standing;
        }
        let change = (after - before) / seconds;
        let speed = if change > CHANGES_SPEED {
            Speed::Rises
        } else if change < -CHANGES_SPEED {
            Speed::Falls
        } else {
            Speed::Stays
        };
        Doing::Moving { turns, speed }
    }

    /// The last true state up to `time`, or the first one.
    fn truth_at(&self, time: Micros) -> Option<&FlightTruth> {
        let index = self.truth.partition_point(|truth| truth.time <= time);
        self.truth.get(index.saturating_sub(1))
    }
}

/// By how much the vehicle has turned about its vertical axis, in radians, at most half a turn.
fn heading_change(first: &FlightTruth, last: &FlightTruth) -> f64 {
    let turned = first.state.attitude.inverse() * last.state.attitude;
    turned.raw().euler_angles().2
}

/// Plays the first run in `log` to all `listeners`, one for each of the `estimators`. They note each of the `times`, which are in their order.
fn play<L: Listener>(
    log: &Path,
    times: &[Micros],
    estimators: &[EstimatorConfig],
    listeners: &mut [L],
) -> Result<(), SimulationError> {
    let mut reader = LogReader::open(log)?;
    let Some((_, mut events)) = reader.next_segment()? else {
        return Ok(());
    };
    let mut times = times.iter().copied().peekable();
    let mut now = Micros(0);
    while let Some(event) = events.next()? {
        // Whatever else is measured at the end of an interval of the IMU may come after it, so a time is over when the next interval is.
        if matches!(event.sample, SensorSample::Imu(_)) {
            while let Some(time) = times.next_if(|time| *time <= now) {
                note(time, estimators, listeners)?;
            }
            now = event.measured_at;
        }
        for (listener, config) in listeners.iter_mut().zip(estimators) {
            let fails = |cause| failed(config.name(), event.measured_at, cause);
            listener.hear(&event).map_err(fails)?;
        }
    }
    times.try_for_each(|time| note(time, estimators, listeners))
}

fn note<L: Listener>(time: Micros, estimators: &[EstimatorConfig], listeners: &mut [L]) -> Result<(), SimulationError> {
    for (listener, config) in listeners.iter_mut().zip(estimators) {
        listener
            .note(time)
            .map_err(|cause| failed(config.name(), time, cause))?;
    }
    Ok(())
}
