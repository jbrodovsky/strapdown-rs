//! Simulations: many runs of a [scenario](crate::scenario), each with a seed of its own.
//!
//! One run says little about a filter. A thousand say how often it fails, how far off it is on a bad day, and whether it is
//! as wrong as it says. [`simulate`] makes the runs of a scenario whose vehicle needs no commands, and [`simulate_with`]
//! those of one that your program commands. Both give a [`Batch`], which prints as tables.
//!
//! The seed of a run settles all that is random in it: the noise and the biases of the sensors, the gusts, and how far off
//! the start is. So **a run can be made again from its seed**, by [`repeat`] or [`repeat_with`], which also write its log. The
//! number of threads changes nothing but the time that it takes.
//!
//! # Commands
//!
//! No autopilot is built in. A program gives [`simulate_with`] a vehicle and a function that commands it. The function gets
//! each sensor event after the estimators have, and the first estimator of the scenario, and returns the command that
//! holds from then on, or `None` for no change. This one drives a robot in a circle:
//!
//! ```
//! use std::num::NonZeroUsize;
//!
//! use strapdown::uom::si::angular_velocity::radian_per_second;
//! use strapdown::uom::si::f64::{AngularVelocity, Length};
//! use strapdown::uom::si::length::meter;
//! use strapdown::{DifferentialDrive, Estimator, Micros, PlanarPose, SensorEvent, TangentPlane, WheelRates};
//! use strapdown_cli::scenario::Scenario;
//! use strapdown_cli::simulation::simulate_with;
//! use strapdown_physics::{DifferentialRover, RoverConfig};
//!
//! let scenario = Scenario::from_toml(
//!     r#"
//!     runs = { count = 4, duration_s = 5.0 }
//!     vehicle = { kind = "own" }
//!     sensors = { imu = "icm42688p", gnss = {} }
//!     estimator = [{ kind = "ekf", imu = "icm42688p" }]
//!     "#,
//! )?;
//! let plane = TangentPlane::new(scenario.origin()?);
//! let drive = DifferentialDrive::new(Length::new::<meter>(0.05), Length::new::<meter>(0.3))?;
//! let batch = simulate_with(&scenario, NonZeroUsize::MIN, |seed| {
//!     let config = RoverConfig { imu_interval: Some(scenario.imu_interval()?), ..RoverConfig::new(plane, drive) };
//!     let rover = DifferentialRover::new(config, scenario.sensor_suite(seed)?, Micros(0), PlanarPose::default())?;
//!     let rates = [8.0, 10.0].map(AngularVelocity::new::<radian_per_second>);
//!     let circle = move |_: &SensorEvent, _: &dyn Estimator| Some(WheelRates { left: rates[0], right: rates[1] });
//!     Ok((rover, circle))
//! })?;
//! assert!(batch.runs.iter().all(|run| run.results[0].is_ok()));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod budget;
mod consistency;
mod errors;
pub(crate) mod faults;
mod flight;
mod motion;
mod nis;
mod observability;
mod percentiles;
mod perfect;
mod recorded;
mod report;
mod run_log;
mod summary;
mod sweep;

use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::{panic, thread};

use strapdown::{Estimator, Micros, NavError, SensorEvent};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedPlant};

use crate::files::{FileError, Unfinished};
use crate::log::{LogError, LogWriter};
use crate::replay::ReplayError;
use crate::scenario::LegsPath;
use crate::scenario::physics::{still, weave};
use crate::scenario::{Scenario, Vehicle};

pub use budget::{BudgetAt, BudgetReport, Parts, SourceShare, error_budget};
pub use consistency::{Consistency, Finding, MeanNees, MeanNis, Subject};
pub use errors::{ErrorOverRun, ErrorSizes, Nees, RunErrors};
pub use nis::SensorNis;
pub use observability::{Mixture, ObservabilityReport, ObservedState, PartOfTheWay, observability};
pub use percentiles::{ErrorsAt, Percentiles};
pub use recorded::{error_budget_of_log, observability_of_log};
pub use report::BatchReport;
pub use sweep::{Sweep, SweepError, SweepPoint, sweep_budget};

use flight::Plan;
use motion::{Carried, Motion};
use run_log::RunLog;

/// Why a simulation could not be made. What goes wrong within a run is a [`Failure`] instead.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SimulationError {
    /// The scenario names no estimator.
    #[error("there is no estimator to simulate: a scenario needs at least one `[[estimator]]`")]
    NoEstimator,
    /// An estimator of the scenario can't be used.
    #[error(transparent)]
    Estimator(#[from] ReplayError),
    /// A number of `[runs]` can't be used.
    #[error("runs.{what}")]
    Runs {
        /// Which one, and why.
        what: &'static str,
    },
    /// A fault can't be used.
    #[error("fault {number}: {what}")]
    Fault {
        /// Its place among the faults, counted from 1.
        number: usize,
        /// What is wrong with it.
        what: &'static str,
    },
    /// The scenario has weather, but its vehicle can't feel any.
    #[error("weather: it has no use with this vehicle, whose motion is prescribed")]
    WeatherWithoutUse,
    /// Something has to command the vehicle.
    #[error("vehicle: something has to command this one, so it needs a program of yours: see `simulate_with`")]
    NeedsCommands,
    /// The vehicle, its sensors or an estimator could not be made for a run.
    #[error("the run with seed {seed} can't start: {cause}")]
    Start {
        /// The seed of the run.
        seed: u64,
        /// What was wrong.
        cause: NavError,
    },
    /// The sensors have errors that an analysis can't work with.
    #[error("{what}")]
    Sensors {
        /// Which ones.
        what: &'static str,
    },
    /// Something went wrong with the file of a log.
    #[error(transparent)]
    File(#[from] FileError),
    /// The log of a run could not be written.
    #[error(transparent)]
    Log(#[from] LogError),
}

/// What ended a run for an estimator before its time: an error of its own, or one of the vehicle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Failure {
    /// When it happened.
    pub time: Micros,
    /// What it was.
    pub cause: NavError,
}

/// How an estimator did in a run.
#[derive(Clone, Debug, PartialEq)]
pub struct RunResult {
    /// How far off it was.
    pub errors: RunErrors,
    /// The squares of its errors by the uncertainties that it stated, at each of the moments of the [`Batch`].
    pub nees: Vec<Nees>,
    /// How large its errors were at each of these moments.
    pub sizes: Vec<ErrorSizes>,
    /// How well the measurements of each sensor agreed with it, from [`scored_from_s`](crate::scenario::Runs::scored_from_s) on.
    pub nis: Vec<SensorNis>,
}

/// One run of a scenario.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    /// The seed that it can be made again from.
    pub seed: u64,
    /// How each estimator did, in the order of the scenario.
    pub results: Vec<Result<RunResult, Failure>>,
}

/// The runs of a scenario, in the order of their seeds. [`Display`](std::fmt::Display) prints how they went.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    /// The names of the estimators.
    pub estimators: Vec<String>,
    /// How long each run was.
    pub duration: Micros,
    /// When in each run the estimators were asked how wrong they may be.
    pub moments: Vec<Micros>,
    /// The runs.
    pub runs: Vec<Run>,
}

/// Makes every run of `scenario`, on so many `threads`. Its vehicle must need no commands.
///
/// # Errors
///
/// Returns a [`SimulationError`] if the scenario can't be used, or if something has to command its vehicle.
///
/// # Examples
///
/// How a filter coasts through 20 s without fixes:
///
/// ```
/// use std::num::NonZeroUsize;
///
/// use strapdown_cli::scenario::Scenario;
/// use strapdown_cli::simulation::simulate;
///
/// let scenario = Scenario::from_toml(
///     r#"
///     runs = { count = 8, duration_s = 40.0 }
///     vehicle = { kind = "weave" }
///     sensors = { imu = "bmi088", gnss = {} }
///     fault = [{ kind = "outage", sensor = "gnss", from_s = 20.0 }]
///     estimator = [{ kind = "ekf", imu = "bmi088" }]
///     "#,
/// )?;
/// let threads = std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
/// let batch = simulate(&scenario, threads)?;
/// println!("{batch}");
/// # assert_eq!(batch.runs.len(), 8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn simulate(scenario: &Scenario, threads: NonZeroUsize) -> Result<Batch, SimulationError> {
    let motion = motion(scenario, scenario.runs.first_seed)?;
    simulate_with(scenario, threads, |seed| carried(scenario, motion.clone(), seed))
}

/// Makes every run of `scenario` with the vehicles and the commanders that `new_vehicle` makes, on so many `threads`.
///
/// `new_vehicle` gets the seed of each run. It should take the sensors from [`Scenario::sensor_suite`] and the weather from
/// [`Scenario::environment`], or the whole vehicle from [`Scenario::x500`]. The start of a run is the time and the state of
/// the vehicle that it returns. The commander must depend on nothing but the seed and what it is given, or the runs can't be
/// made again.
///
/// # Errors
///
/// Returns a [`SimulationError`] if the scenario can't be used, or if `new_vehicle` fails.
pub fn simulate_with<P, C>(
    scenario: &Scenario,
    threads: NonZeroUsize,
    new_vehicle: impl Fn(Seed) -> Result<(P, C), NavError> + Sync,
) -> Result<Batch, SimulationError>
where
    P: SimulatedPlant<Error = NavError>,
    C: FnMut(&SensorEvent, &dyn Estimator) -> Option<P::Actuators>,
{
    let plan = Plan::new(scenario, scenario.runs.first_seed)?;
    let seeds = scenario.runs.seeds().ok_or(SimulationError::Runs {
        what: "first_seed: the seeds of all the runs must be below 2^64",
    })?;
    let first = *seeds.start();
    let runs = first_error_or_all(scenario.runs.count, threads, |index| {
        let seed = first.saturating_add(u64::from(index));
        plan.fly(seed, new_vehicle(Seed::single(seed)), None)
    })?;
    Ok(plan.batch(runs))
}

/// Makes the run of `scenario` with this `seed` again, and writes it to `log` if there is one, replacing any file there. The
/// `Batch` holds only this run.
///
/// The [log](crate::log) has the start, the events after the faults, the solutions every 0.1 s and the reports of the
/// estimators, and the truth. Its airspeed is relative to the mean wind, without gusts. It can be replayed.
///
/// # Errors
///
/// The same as [`simulate`], and a [`SimulationError`] if the log can't be written. An older log stays as it was then.
pub fn repeat(scenario: &Scenario, seed: u64, log: Option<&Path>) -> Result<Batch, SimulationError> {
    let motion = motion(scenario, seed)?;
    repeat_with(scenario, seed, log, |seed| carried(scenario, motion, seed))
}

/// Does what [`repeat`] does for a run of [`simulate_with`], which must have had the same `new_vehicle`.
///
/// # Errors
///
/// The same as [`simulate_with`], and a [`SimulationError`] if the log can't be written.
pub fn repeat_with<P, C>(
    scenario: &Scenario,
    seed: u64,
    log: Option<&Path>,
    new_vehicle: impl FnOnce(Seed) -> Result<(P, C), NavError>,
) -> Result<Batch, SimulationError>
where
    P: SimulatedPlant<Error = NavError>,
    C: FnMut(&SensorEvent, &dyn Estimator) -> Option<P::Actuators>,
{
    let plan = Plan::new(scenario, seed)?;
    let vehicle = new_vehicle(Seed::single(seed));
    let Some(path) = log else {
        return Ok(plan.batch(vec![plan.fly(seed, vehicle, None)?]));
    };
    let (unfinished, file) = Unfinished::create(path)?;
    let mut log = RunLog::new(LogWriter::start(unfinished.path(), file)?, scenario);
    let run = plan.fly(seed, vehicle, Some(&mut log))?;
    log.finish()?;
    unfinished.put_in_place()?;
    Ok(plan.batch(vec![run]))
}

/// The motion of the vehicle, if it is prescribed. `seed` is that of the first run.
fn motion(scenario: &Scenario, seed: u64) -> Result<Motion, SimulationError> {
    let no_start = |cause| SimulationError::Start { seed, cause };
    let motion = match &scenario.vehicle {
        Vehicle::Still { heading_deg } => Motion::Still(still(*heading_deg)),
        Vehicle::Weave {
            speed_m_s,
            acceleration_m_s2,
            period_s,
            roll_rate_rad_s,
            roll_frequency_hz,
        } => {
            let numbers = [
                *speed_m_s,
                *acceleration_m_s2,
                *period_s,
                *roll_rate_rad_s,
                *roll_frequency_hz,
            ];
            Motion::Weave(weave(numbers).map_err(no_start)?)
        }
        Vehicle::Legs {
            speed_m_s,
            heading_deg,
            banks,
            legs,
        } => Motion::Legs(LegsPath::new(*speed_m_s, *heading_deg, *banks, legs).map_err(no_start)?),
        Vehicle::X500 { .. } | Vehicle::Own {} => return Err(SimulationError::NeedsCommands),
    };
    if scenario.weather.is_some() {
        return Err(SimulationError::WeatherWithoutUse);
    }
    Ok(motion)
}

/// What commands a vehicle that needs no commands.
type Nobody = fn(&SensorEvent, &dyn Estimator) -> Option<()>;

/// The vehicle that moves by `motion`, with the sensors of the run with this `seed`.
fn carried(scenario: &Scenario, motion: Motion, seed: Seed) -> Result<(Carried<Motion>, Nobody), NavError> {
    let vehicle = Carried::new(
        PrescribedMotion::new(scenario.origin()?, motion),
        scenario.sensor_suite(seed)?,
        scenario.magnetic_field()?,
        scenario.imu_interval()?,
    )?;
    Ok((vehicle, |_, _| None))
}

/// What `work` gives for each number below `count`, in their order, whichever of the `threads` did it. If it fails, gives the
/// error of the lowest number for which it does, and soon stops working on higher ones.
fn first_error_or_all<T: Send, E: Send>(
    count: u32,
    threads: NonZeroUsize,
    work: impl Fn(u32) -> Result<T, E> + Sync,
) -> Result<Vec<T>, E> {
    let next = AtomicU32::new(0);
    let end = AtomicU32::new(count);
    let worker = || {
        let mut done = Vec::new();
        // The counter goes past `count` by one per thread at most.
        loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            if index >= end.load(Ordering::Relaxed) {
                break done;
            }
            let result = work(index);
            if result.is_err() {
                end.fetch_min(index, Ordering::Relaxed);
            }
            done.push((index, result));
        }
    };
    let helpers = threads
        .get()
        .min(usize::try_from(count).unwrap_or(usize::MAX))
        .saturating_sub(1);
    let mut done = thread::scope(|scope| {
        // If the system has no more threads to give, those that it gave do the work.
        let start = |_| thread::Builder::new().spawn_scoped(scope, worker).ok();
        let started: Vec<_> = (0..helpers).map_while(start).collect();
        let mut done = worker();
        for helper in started {
            done.extend(helper.join().unwrap_or_else(|cause| panic::resume_unwind(cause)));
        }
        done
    });
    done.sort_unstable_by_key(|(index, _)| *index);
    done.into_iter().map(|(_, result)| result).collect()
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::first_error_or_all;

    #[test]
    fn the_lowest_error_is_given_and_ends_the_work() {
        for threads in [1, 4, 100].map(|threads| NonZeroUsize::new(threads).unwrap()) {
            let calls = AtomicU32::new(0);
            let work = |index| {
                calls.fetch_add(1, Ordering::Relaxed);
                if index % 7 == 5 { Err(index) } else { Ok(index) }
            };
            assert_eq!(first_error_or_all(1_000_000, threads, work), Err(5));
            assert!(calls.into_inner() < 100_000);
            let all = first_error_or_all(5, threads, |index| if index < 5 { Ok(index) } else { Err(()) });
            assert_eq!(all, Ok(vec![0, 1, 2, 3, 4]));
        }
    }
}
