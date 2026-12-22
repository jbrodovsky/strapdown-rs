//! Replays: a log run through any number of configured estimators.
//!
//! [`run`] gives every sensor event of a log to every estimator of a
//! [`ReplayConfig`]. Each run of the log starts new estimators from its start
//! state. In the output folder it writes:
//!
//! - `replay.mcap`, a [log](crate::log) of the start states and events that the estimators were
//!   given, with their solutions and reports. **It contains the positions of the recording.** It can
//!   be replayed again.
//! - `track.svg`, a plot of the ground tracks and fixes in metres north and east of the first start.
//!   It has no latitude or longitude, but shows the shape of the route.
//!
//! Damage to a log may show only at its end (see [a damaged log](crate::log#a-damaged-log)). So both
//! files have temporary names, `<name>.partial` or `<name>.partial-1` and so on, until the whole log
//! has been read without an error. A replay that fails removes them, and leaves the output of an
//! older one as it was. A folder that it made stays, empty. A replay that is killed leaves the
//! temporary files behind.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::{
    Estimator, FixVelocity, Ins, MeasurementKind, MeasurementReport, Micros, NavError, NavSolution, NavState15,
    Outcome, SensorEvent, SensorSample, SensorSource, StartState,
};

use crate::config::{EstimatorConfig, EstimatorKind, ReplayConfig, Source};
use crate::log::{LogError, LogItem, LogReader, LogWriter, Segment};
use crate::plot::GroundTrack;
use crate::unfinished::{Unfinished, UnfinishedError};

/// Why a replay failed. Every message names the file or the estimator that it is about.
#[derive(Debug, thiserror::Error)]
pub enum ReplayError {
    /// A file or folder could not be read, made, written or renamed.
    #[error("{}: {cause}", path.display())]
    Io {
        /// The file or folder.
        path: PathBuf,
        /// What the operating system said.
        cause: std::io::Error,
    },
    /// The config file is not TOML, lacks a key, or has a key or a part that is not known.
    // The text of a TOML error ends in a line break.
    #[error("{}: {}", path.display(), cause.to_string().trim_end())]
    Config {
        /// The config file.
        path: PathBuf,
        /// Where it is wrong, and how.
        cause: toml::de::Error,
    },
    /// The config names no estimator.
    #[error("{}: there is no estimator to replay it with: the config needs at least one `[[estimator]]`", log.display())]
    NoEstimator {
        /// The log that was to be replayed.
        log: PathBuf,
    },
    /// The name of an estimator is empty or blank.
    #[error("estimator {number} of the config has an empty name")]
    EmptyName {
        /// Its place among the estimators, counted from 1.
        number: usize,
    },
    /// Two estimators have the same name, which may be that of their kind.
    #[error("two estimators are called `{name}`: give each its own `name`")]
    DuplicateName {
        /// The name.
        name: String,
    },
    /// A setting of an estimator cannot be used.
    #[error("estimator `{name}`: {cause}")]
    Setting {
        /// The estimator.
        name: String,
        /// Which setting, and why.
        cause: NavError,
    },
    /// The interval between solutions cannot be used.
    #[error(
        "{}: a `solution_interval_s` of {seconds} cannot be used: it must be zero or more seconds",
        folder.display()
    )]
    SolutionInterval {
        /// The output folder.
        folder: PathBuf,
        /// The interval that was asked for.
        seconds: f64,
    },
    /// The output would be written over the log that is replayed.
    #[error(
        "{}: this is {}, the log that the replay reads, so it may not be written",
        output.display(),
        log.display()
    )]
    OutputIsInput {
        /// The file that would be written.
        output: PathBuf,
        /// The log.
        log: PathBuf,
    },
    /// There is a folder where a file of the output belongs.
    #[error("{}: this is a folder, but the replay writes a file there", path.display())]
    NotAFile {
        /// The folder.
        path: PathBuf,
    },
    /// Every name that an unfinished file could have is taken.
    #[error(
        "{}: this file and {others} more like it exist; remove those that replays left when they were killed",
        path.display()
    )]
    NoFreeName {
        /// The first of the names.
        path: PathBuf,
        /// How many others were tried.
        others: u32,
    },
    /// The log has no start state, and so nothing to replay.
    #[error("{}: the log has no start state, so there is nothing to replay", path.display())]
    NoRun {
        /// The log.
        path: PathBuf,
    },
    /// An estimator could not start, or could not use an event.
    #[error("estimator `{name}`, at {:.6} s: {cause}", time.as_seconds())]
    Estimator {
        /// The estimator.
        name: String,
        /// The time of the start or of the event.
        time: Micros,
        /// What was wrong.
        cause: NavError,
    },
    /// The log could not be read, or the new one could not be written.
    #[error(transparent)]
    Log(#[from] LogError),
}

impl From<UnfinishedError> for ReplayError {
    fn from(error: UnfinishedError) -> Self {
        match error {
            UnfinishedError::Io { path, cause } => Self::Io { path, cause },
            UnfinishedError::NoFreeName { path, others } => Self::NoFreeName { path, others },
        }
    }
}

/// Makes a [`ReplayError::Io`] about `path`.
fn io_error(path: &Path) -> impl FnOnce(std::io::Error) -> ReplayError {
    let path = path.to_owned();
    move |cause| ReplayError::Io { path, cause }
}

/// An INS whose filter was chosen when the program ran, by an [`EstimatorConfig`].
///
/// Both filters have the covariance reset on, which matters after a gap in the IMU data.
///
/// # Examples
///
/// ```
/// use strapdown::{Estimator, Geodetic, Micros, Rot, StartSigmas, StartState, Vec3};
/// use strapdown_cli::config::{EstimatorConfig, EstimatorKind};
/// use strapdown_cli::replay::AnyIns;
///
/// let place = Geodetic::from_degrees(45.0, -75.0, 100.0);
/// let start = StartState {
///     time: Micros(0),
///     position: place.to_ecef(),
///     velocity: Vec3::zeros(),
///     // Level, and heading north.
///     attitude: Rot::from_raw(*place.ned_to_ecef().raw()),
///     sigmas: StartSigmas {
///         position: 2.0,
///         velocity: 0.2,
///         tilt: 0.02,
///         heading: 0.05,
///         accel_bias: 0.03,
///         gyro_bias: 1e-3,
///     },
/// };
/// let ins = AnyIns::new(&EstimatorConfig::new(EstimatorKind::Ukf), &start)?;
/// assert_eq!(ins.solution().position, start.position);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Debug)]
pub enum AnyIns {
    /// With an extended Kalman filter.
    Ekf {
        /// The INS.
        ins: Ins<Ekf<NavState15<f64>>, f64, 0, 15>,
        /// What the standard deviations of the fixes are multiplied by.
        gnss_scale: f64,
    },
    /// With an unscented Kalman filter.
    Ukf {
        /// The INS.
        ins: Ins<Ukf<NavState15<f64>>, f64, 0, 15>,
        /// What the standard deviations of the fixes are multiplied by.
        gnss_scale: f64,
    },
}

impl AnyIns {
    /// The INS that `config` asks for, at `start`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] or [`NavError::NonFinite`] if a setting cannot be used, and
    /// [`NavError::Filter`] if the filter refuses the start state or its uncertainty.
    pub fn new(config: &EstimatorConfig, start: &StartState) -> Result<Self, NavError> {
        config.check()?;
        let gnss_scale = config.gnss_scale;
        let ins_config = config.ins_config();
        let mean: NavState15<f64> = start.mean();
        let covariance = Dense::new(start.covariance([]))?;
        Ok(match config.kind {
            EstimatorKind::Ekf => {
                let filter = Ekf::new(mean, covariance)?.with_covariance_reset(true);
                let ins = Ins::new(filter, start.time, ins_config)?;
                Self::Ekf { ins, gnss_scale }
            }
            EstimatorKind::Ukf => {
                let filter = Ukf::new(mean, covariance)?.with_covariance_reset(true);
                let ins = Ins::new(filter, start.time, ins_config)?;
                Self::Ukf { ins, gnss_scale }
            }
        })
    }
}

impl Estimator for AnyIns {
    /// Takes in one event, as [`Ins`] does. The covariances of a fix are first multiplied by the
    /// square of the scale.
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        match self {
            Self::Ekf { ins, gnss_scale } => ins.handle(&with_scaled_fix(event, *gnss_scale), report),
            Self::Ukf { ins, gnss_scale } => ins.handle(&with_scaled_fix(event, *gnss_scale), report),
        }
    }

    fn solution(&self) -> NavSolution {
        match self {
            Self::Ekf { ins, .. } => ins.solution(),
            Self::Ukf { ins, .. } => ins.solution(),
        }
    }
}

/// `event`, with the standard deviations multiplied by `scale` if it is a fix. A scale of 1 changes
/// no bit.
fn with_scaled_fix(event: &SensorEvent, scale: f64) -> SensorEvent {
    let mut event = *event;
    if let SensorSample::Gnss(fix) = &mut event.sample {
        let factor = scale * scale;
        fix.position_covariance *= factor;
        match &mut fix.velocity {
            FixVelocity::None => {}
            FixVelocity::Ground { covariance, .. } => *covariance *= factor,
            FixVelocity::Full { covariance, .. } => *covariance *= factor,
        }
    }
    event
}

/// How one estimator did over a whole log.
///
/// A fix is one measurement of the position and, if it has a velocity, one of that.
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    /// What the config calls the estimator.
    pub name: String,
    /// How many runs the log has. Each started a new estimator.
    pub segments: usize,
    /// How many measurements were fused, including any that looked wrong and were forced.
    pub accepted: usize,
    /// How many measurements a gate kept out.
    pub rejected: usize,
    /// How many measurements were not fused for another reason, including those that were still
    /// waiting for IMU data when their run ended. The log has no report of the latter.
    pub unused: usize,
    /// The normalised innovation squared (NIS) of the positions per degree of freedom: the sum of the
    /// NIS over the sum of the degrees of freedom. It averages 1 if the uncertainty that the filter
    /// states is right, and is NaN if there is no NIS.
    pub position_nis: f64,
    /// The same for the velocities.
    pub velocity_nis: f64,
}

/// `summaries` as a table for a terminal, with a dash for a NIS that there is not.
pub fn summary_table(summaries: &[Summary]) -> String {
    let headings = [
        "estimator",
        "segments",
        "accepted",
        "rejected",
        "unused",
        "position NIS/DOF",
        "velocity NIS/DOF",
    ];
    let nis = |value: f64| {
        if value.is_nan() {
            "-".to_owned()
        } else {
            format!("{value:.3}")
        }
    };
    let mut rows = vec![headings.map(str::to_owned)];
    rows.extend(summaries.iter().map(|summary| {
        [
            summary.name.clone(),
            summary.segments.to_string(),
            summary.accepted.to_string(),
            summary.rejected.to_string(),
            summary.unused.to_string(),
            nis(summary.position_nis),
            nis(summary.velocity_nis),
        ]
    }));
    let name_width = rows.iter().map(|[name, ..]| name.chars().count()).max().unwrap_or(0);
    let mut table = String::new();
    for [name, numbers @ ..] in &rows {
        write!(table, "{name:<name_width$}").ok();
        for (number, heading) in numbers.iter().zip(headings.iter().skip(1)) {
            write!(table, "  {number:>width$}", width = heading.len()).ok();
        }
        table.push('\n');
    }
    table
}

/// The NIS of some measurements, and their degrees of freedom.
#[derive(Clone, Copy, Debug, Default)]
struct NisTotal {
    nis: f64,
    degrees_of_freedom: f64,
}

impl NisTotal {
    fn per_degree(self) -> f64 {
        self.nis / self.degrees_of_freedom
    }
}

/// What has become of the measurements that one estimator was given, over all runs so far.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Tally {
    segments: usize,
    accepted: usize,
    rejected: usize,
    unused: usize,
    /// Given to the estimator of the present run, and not reported yet.
    waiting: usize,
    position: NisTotal,
    velocity: NisTotal,
}

impl Tally {
    /// Counts the measurements in `event`, which the estimator is about to get.
    const fn give(&mut self, event: &SensorEvent) {
        if let SensorSample::Gnss(fix) = &event.sample {
            let measurements = match fix.velocity {
                FixVelocity::None => 1,
                FixVelocity::Ground { .. } | FixVelocity::Full { .. } => 2,
            };
            self.waiting = self.waiting.saturating_add(measurements);
        }
    }

    fn add(&mut self, report: &MeasurementReport) {
        self.waiting = self.waiting.saturating_sub(1);
        let count = match report.outcome {
            Outcome::Accepted | Outcome::Forced => &mut self.accepted,
            Outcome::Rejected => &mut self.rejected,
            Outcome::Unused => &mut self.unused,
        };
        *count = count.saturating_add(1);
        if let Some(nis) = report.nis {
            let total = match report.kind {
                MeasurementKind::GnssPosition => &mut self.position,
                MeasurementKind::GnssVelocity => &mut self.velocity,
            };
            total.nis += nis;
            total.degrees_of_freedom += f64::from(report.degrees_of_freedom);
        }
    }

    /// Ends the present run: what is still waiting will never be fused.
    const fn end_run(&mut self) {
        self.segments = self.segments.saturating_add(1);
        self.unused = self.unused.saturating_add(self.waiting);
        self.waiting = 0;
    }

    /// Whether no run has ended yet.
    pub(crate) const fn is_empty(&self) -> bool {
        self.segments == 0
    }

    /// The NIS of the positions per degree of freedom, or NaN if there is none.
    pub(crate) fn position_nis(&self) -> f64 {
        self.position.per_degree()
    }

    fn summary(&self, name: &str) -> Summary {
        Summary {
            name: name.to_owned(),
            segments: self.segments,
            accepted: self.accepted,
            rejected: self.rejected,
            unused: self.unused,
            position_nis: self.position_nis(),
            velocity_nis: self.velocity.per_degree(),
        }
    }
}

/// One estimator during one run of a log.
#[derive(Debug)]
pub(crate) struct Running<'a> {
    config: &'a EstimatorConfig,
    ins: AnyIns,
    tally: &'a mut Tally,
}

impl<'a> Running<'a> {
    /// Starts the estimator that `config` asks for at `start`, and counts in `tally`.
    pub(crate) fn start(
        config: &'a EstimatorConfig,
        start: &StartState,
        tally: &'a mut Tally,
    ) -> Result<Self, ReplayError> {
        let ins = AnyIns::new(config, start).map_err(|cause| failed(config, start.time, cause))?;
        Ok(Self { config, ins, tally })
    }

    /// Gives `event` to the estimator, and its reports to `report`.
    pub(crate) fn handle(
        &mut self,
        event: &SensorEvent,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), ReplayError> {
        self.tally.give(event);
        let tally = &mut *self.tally;
        let mut count_and_report = |measurement: MeasurementReport| {
            tally.add(&measurement);
            report(measurement);
        };
        self.ins
            .handle(event, &mut count_and_report)
            .map_err(|cause| failed(self.config, event.measured_at, cause))
    }

    pub(crate) fn solution(&self) -> NavSolution {
        self.ins.solution()
    }

    /// Ends the run.
    pub(crate) const fn end(self) {
        self.tally.end_run();
    }
}

fn failed(config: &EstimatorConfig, time: Micros, cause: NavError) -> ReplayError {
    ReplayError::Estimator {
        name: config.name().to_owned(),
        time,
        cause,
    }
}

/// The error to report for `error`, which ended a replay of `log`.
///
/// An estimator that fails may have stumbled over a hole that damage left in the log, which the log
/// itself reports only at its end. So the rest of it is read first.
pub(crate) fn root_cause(error: ReplayError, log: &mut LogReader) -> ReplayError {
    if matches!(error, ReplayError::Estimator { .. }) {
        log.find_map(Result::err).map_or(error, ReplayError::Log)
    } else {
        error
    }
}

/// Runs the log that `config` names through its estimators, and writes the results to its output
/// folder. See the [module](self) for what these are.
///
/// Events are read one at a time, and the plot keeps a bounded number of points. So the memory needed
/// hardly grows with the length of the log: only the index of the log that is written does, which is
/// under 1% of its size.
///
/// # Errors
///
/// Returns a [`ReplayError`], and leaves no output, if:
///
/// - `config` names no estimator, two with the same name, or a setting that cannot be used;
/// - the log cannot be read, is damaged or has no start state;
/// - the output would be written over the log, or cannot be written;
/// - an estimator fails.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown_cli::config::ReplayConfig;
/// use strapdown_cli::replay::{ReplayError, run, summary_table};
///
/// let config = ReplayConfig::read(Path::new("examples/replay.toml"))?;
/// print!("{}", summary_table(&run(&config)?));
/// # Ok::<(), ReplayError>(())
/// ```
pub fn run(config: &ReplayConfig) -> Result<Vec<Summary>, ReplayError> {
    config.check_estimators()?;
    let solution_interval = config.output.solution_interval()?;
    let Source::Recording { path } = &config.source;
    let mut log = LogReader::open(path)?;
    let files = OutputFiles::create(&config.output.folder, path)?;
    let mut recorder = Recorder {
        log: LogWriter::start(files.log.path(), files.log_file)?,
        plot: GroundTrack::new(config.estimator.iter().map(EstimatorConfig::name)),
        solution_interval,
    };
    let mut tallies = vec![Tally::default(); config.estimator.len()];
    replay_runs(&config.estimator, &mut log, &mut tallies, &mut recorder)
        .map_err(|error| root_cause(error, &mut log))?;
    if tallies.iter().all(Tally::is_empty) {
        return Err(ReplayError::NoRun { path: path.clone() });
    }

    let Recorder { log, plot, .. } = recorder;
    log.finish()?;
    let mut plot_file = files.plot_file;
    plot_file
        .write_all(plot.svg().as_bytes())
        .map_err(io_error(files.plot.path()))?;
    drop(plot_file);
    // Neither has the name of a folder, so the second is as good as sure to follow the first.
    files.log.put_in_place()?;
    files.plot.put_in_place()?;
    let names = config.estimator.iter().map(EstimatorConfig::name);
    Ok(names.zip(&tallies).map(|(name, tally)| tally.summary(name)).collect())
}

/// The files of a replay, while they have temporary names.
struct OutputFiles {
    // The open files come first, so that they are closed before an unfinished one is removed.
    log_file: File,
    plot_file: File,
    log: Unfinished,
    plot: Unfinished,
}

impl OutputFiles {
    /// Makes both files in `folder`, and the folder if it does not exist. Nothing is made if either
    /// would take the place of `input` or of a folder.
    fn create(folder: &Path, input: &Path) -> Result<Self, ReplayError> {
        let outputs = ["replay.mcap", "track.svg"].map(|name| folder.join(name));
        let real_input = input.canonicalize().map_err(io_error(input))?;
        for output in &outputs {
            // An output that does not exist is not the input, which does.
            if output.canonicalize().is_ok_and(|real| real == real_input) {
                return Err(ReplayError::OutputIsInput {
                    output: output.clone(),
                    log: input.to_owned(),
                });
            }
            if output.is_dir() {
                return Err(ReplayError::NotAFile { path: output.clone() });
            }
        }
        fs::create_dir_all(folder).map_err(io_error(folder))?;
        let [log, plot] = &outputs;
        let (log, log_file) = Unfinished::create(log)?;
        let (plot, plot_file) = Unfinished::create(plot)?;
        Ok(Self {
            log_file,
            plot_file,
            log,
            plot,
        })
    }
}

/// Where the results of a replay are collected.
struct Recorder {
    log: LogWriter,
    plot: GroundTrack,
    /// The least time between two solutions in the log.
    solution_interval: Micros,
}

/// An estimator during a run, with what the log has of it.
struct Recorded<'a> {
    /// Its place among the estimators of the config.
    index: usize,
    running: Running<'a>,
    /// The last solution in the log.
    written: Option<NavSolution>,
}

/// Replays every run of `log` through new estimators.
fn replay_runs(
    estimators: &[EstimatorConfig],
    log: &mut LogReader,
    tallies: &mut [Tally],
    recorder: &mut Recorder,
) -> Result<(), ReplayError> {
    while let Some((start, mut events)) = log.next_segment()? {
        let mut recorded = Vec::new();
        for (index, (config, tally)) in estimators.iter().zip(&mut *tallies).enumerate() {
            recorded.push(Recorded {
                index,
                running: Running::start(config, &start, tally)?,
                written: None,
            });
        }
        replay_run(&start, &mut events, recorded, recorder)?;
    }
    Ok(())
}

/// Gives the `events` of one run to `estimators`, which are at `start`.
fn replay_run(
    start: &StartState,
    events: &mut Segment<'_>,
    mut estimators: Vec<Recorded<'_>>,
    recorder: &mut Recorder,
) -> Result<(), ReplayError> {
    recorder.log.write(&LogItem::Start(*start))?;
    recorder.plot.start_run(&start.position);
    while let Some(event) = events.next()? {
        recorder.log.write(&LogItem::Event(event))?;
        if let SensorSample::Gnss(fix) = &event.sample {
            recorder.plot.add_fix(event.measured_at, &fix.position);
        }
        for estimator in &mut estimators {
            estimator.handle(&event, recorder)?;
        }
    }
    for estimator in estimators {
        estimator.end(recorder)?;
    }
    Ok(())
}

impl Recorded<'_> {
    /// Gives `event` to the estimator, and records its reports and, after an IMU event, its solution.
    fn handle(&mut self, event: &SensorEvent, recorder: &mut Recorder) -> Result<(), ReplayError> {
        let mut reports = Vec::new();
        self.running.handle(event, &mut |report| reports.push(report))?;
        for report in reports {
            let name = self.running.config.name().to_owned();
            recorder.log.write(&LogItem::Report { name, report })?;
        }
        if !matches!(event.sample, SensorSample::Imu(_)) {
            return Ok(());
        }
        let solution = self.running.solution();
        recorder
            .plot
            .add_solution(self.index, solution.time, &solution.position);
        let since_written = self.written.and_then(|written| solution.time.since(written.time));
        if since_written.is_none_or(|elapsed| elapsed >= recorder.solution_interval) {
            self.write(&solution, recorder)?;
        }
        Ok(())
    }

    /// Ends the run, and writes its last solution if the log does not have it.
    fn end(mut self, recorder: &mut Recorder) -> Result<(), ReplayError> {
        let solution = self.running.solution();
        if self.written != Some(solution) {
            self.write(&solution, recorder)?;
        }
        self.running.end();
        Ok(())
    }

    fn write(&mut self, solution: &NavSolution, recorder: &mut Recorder) -> Result<(), ReplayError> {
        let solution = *solution;
        self.written = Some(solution);
        let name = self.running.config.name().to_owned();
        recorder.log.write(&LogItem::Solution { name, solution })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use strapdown::{MeasurementKind, MeasurementReport, Micros, Outcome};

    use super::Tally;

    /// Counts one report of each of `outcomes`.
    fn counted(outcomes: &[Outcome]) -> (usize, usize, usize) {
        let mut tally = Tally::default();
        for outcome in outcomes {
            tally.add(&MeasurementReport {
                measured_at: Micros(0),
                kind: MeasurementKind::GnssPosition,
                nis: None,
                degrees_of_freedom: 3,
                outcome: *outcome,
            });
        }
        (tally.accepted, tally.rejected, tally.unused)
    }

    #[test]
    fn each_outcome_has_its_count() {
        assert_eq!(counted(&[Outcome::Accepted]), (1, 0, 0));
        // It looked wrong, but it was fused.
        assert_eq!(counted(&[Outcome::Forced]), (1, 0, 0));
        assert_eq!(counted(&[Outcome::Rejected]), (0, 1, 0));
        assert_eq!(counted(&[Outcome::Unused]), (0, 0, 1));
        let every = [Outcome::Accepted, Outcome::Forced, Outcome::Rejected, Outcome::Unused];
        assert_eq!(counted(&every), (2, 1, 1));
    }
}
