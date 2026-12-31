//! The `strapdown` command-line tool.

use std::error::Error;
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::{fs, thread};

use clap::error::ErrorKind;
use clap::{Args, CommandFactory, Parser, Subcommand, ValueEnum};
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::time;
use strapdown::{StateLayout, blocks};
use strapdown_cli::config::{EstimatorConfig, ReplayConfig, Source};
use strapdown_cli::files::write_json;
use strapdown_cli::import::{self, ImportError, ImportSummary, SensorLoggerOptions, Stamps, TableOptions};
use strapdown_cli::log::repair;
use strapdown_cli::noise::points::PointsUnit;
use strapdown_cli::noise::report::{CurveReport, ImuReport, PointsReport};
use strapdown_cli::noise::{self, ImuAllan};
use strapdown_cli::parts::{Parts, PartsReport};
use strapdown_cli::replay::{Summary, run, summary_table};
use strapdown_cli::scenario::Scenario;
use strapdown_cli::setup::{REPLAY_TEMPLATE, SetupError, write_new};
use strapdown_cli::simulation::{
    Batch, BatchReport, BudgetReport, ObservabilityReport, error_budget, observability, observability_of_log, repeat,
    simulate, sweep_budget,
};
use strapdown_cli::states::{self, FilterReport};

/// Inertial navigation from recorded IMU and GNSS data.
#[derive(Debug, Parser)]
#[command(name = "strapdown", version, arg_required_else_help = true)]
struct Arguments {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Turn a recording into a log of sensor events.
    ///
    /// The recording is only read. The log appears once it is complete: a failed import leaves an
    /// older one as it was.
    Import(ImportArguments),
    /// Run a log through the estimators that a config file names, and print how they did.
    ///
    /// The config also names a folder. Once the replay is complete, it holds replay.mcap, a log with
    /// the events, solutions and reports, and track.svg, a plot in metres from the start. replay.mcap
    /// contains the positions of the recording. A failed replay leaves older ones as they were.
    Replay {
        /// The TOML config file. Paths in it are relative to the folder in which this command runs.
        config: PathBuf,
    },
    /// Find the noise of an IMU, from a recording in which it lay still.
    ///
    /// Prints the white noise, the bias instability and the random walk of the bias of each axis, and the lines for a
    /// config file. They come from the longest stretch without a gap. A number that the recording is too short to show
    /// is printed as a limit.
    Noise(NoiseArguments),
    /// Make a whole log of one that was cut short, because the computer lost its power or the program was killed.
    ///
    /// The old log stays as it is. If it was only cut short, all but the last moment is kept. If it is damaged in the middle
    /// too, that is an error, or more can be missing without a word: the new log has only what could still be read.
    Repair {
        /// The log that was cut short.
        log: PathBuf,
        /// The log to write, replacing any file there.
        #[arg(short, long, value_name = "FILE.mcap")]
        output: PathBuf,
    },
    /// Make many simulated runs of a scenario, and print how large the errors were and whether the estimators knew.
    ///
    /// Each run has a seed, which settles all that is random in it. So any run can be made again, and the number of
    /// threads doesn't change the results.
    Simulate(SimulateArguments),
    /// Say how large the errors of a simulated scenario will be, and which source causes how much of them.
    ///
    /// It takes a scenario for `simulate`, and one run without errors in place of many with them. Beside the error that each
    /// estimator really makes is what it says itself, which differs if the config tells it wrong numbers or it lacks states.
    Budget(BudgetArguments),
    /// Say which states of the estimators a simulated scenario or a log shows, how well, and which part of the way does it.
    ///
    /// A scale error of the accelerometer can't be found in level, steady flight, and the heading can't be found without an acceleration or
    /// a magnetometer. This takes a scenario for `simulate`, or the config of a replay, and lists every state, with what is left of its uncertainty, and the
    /// states that the measurements can't tell apart.
    Observe(ObserveArguments),
    /// List the sensors that a config can name, with their rates, ranges and noise, and where the numbers are from.
    ///
    /// A dash stands for a number that the datasheet or the file of the part doesn't state.
    Parts {
        /// Also list the parts in this TOML file, which a config can name with `parts = "FILE.toml"`.
        #[arg(value_name = "FILE.toml")]
        file: Option<PathBuf>,
        /// Also write the list to this file, replacing any file there.
        #[arg(long, value_name = "FILE.json")]
        json: Option<PathBuf>,
    },
    /// List the states of the filters that a config asks for, and which of them each measurement shows.
    ///
    /// The states are in the order of the filter's covariance. A state that no measurement shows directly is only found through
    /// others: a gyroscope's bias shows in how the velocity goes wrong.
    States {
        /// A config for `replay`, or a scenario for `simulate`.
        #[arg(value_name = "CONFIG.toml", required_unless_present = "navigator")]
        config: Option<PathBuf>,
        /// Describe this navigator of the library instead, which no config can ask for.
        #[arg(long, conflicts_with = "config")]
        navigator: Option<OtherNavigator>,
        /// Describe a filter with these blocks of states and the settings of the config, in place of the states that the
        /// config names: one that a program builds with the library. `none` is position, velocity and attitude alone, and
        /// changes nothing beside other blocks.
        #[arg(long, value_name = "BLOCK,...", value_delimiter = ',', conflicts_with = "navigator")]
        blocks: Option<Vec<Block>>,
        /// Also write the list to this file, replacing any file there.
        #[arg(long, value_name = "FILE.json")]
        json: Option<PathBuf>,
    },
    /// Print a config file for `replay`, with every option and what it does.
    ///
    /// What a replay needs is filled in. The rest is commented out, with its default. Name your log in it, and it works.
    Setup {
        /// Write it to this new file instead. A file that is there already is never replaced.
        #[arg(short, long, value_name = "FILE.toml")]
        output: Option<PathBuf>,
    },
}

/// The navigators that need no place on the Earth.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum OtherNavigator {
    /// For a room or a map, with an IMU.
    Local,
    /// For flat ground, with or without an IMU.
    Planar,
}

/// The blocks of states that a filter of the library can have besides position, velocity and attitude.
#[derive(Clone, Copy, Debug, ValueEnum)]
#[value(rename_all = "snake_case")]
enum Block {
    /// No block.
    None,
    /// The bias of the accelerometer.
    AccelBias,
    /// The bias of the gyroscope.
    GyroBias,
    /// The bias of a barometer.
    BaroBias,
    /// The bias of a magnetometer.
    MagBias,
    /// The wind.
    Wind,
    /// The scale errors and the misalignment of the IMU: all four parts below, so not together with one of them.
    ImuCalibration,
    /// The scale errors of the accelerometer.
    AccelScale,
    /// The misalignment of the accelerometer.
    AccelMisalignment,
    /// The scale errors of the gyroscope.
    GyroScale,
    /// The misalignment of the gyroscope.
    GyroMisalignment,
    /// The error of the lever arm to the GNSS antenna.
    GnssLeverArm,
    /// The error of the GNSS receiver that lasts from fix to fix.
    GnssError,
    /// The scale error of an odometer.
    OdometerScale,
    /// The current of the water.
    WaterCurrent,
    /// The delay of the GNSS receiver.
    GnssDelay,
}

impl Block {
    /// Its constant in the library.
    const fn bit(self) -> u32 {
        match self {
            Self::None => blocks::NONE,
            Self::AccelBias => blocks::ACCEL_BIAS,
            Self::GyroBias => blocks::GYRO_BIAS,
            Self::BaroBias => blocks::BARO_BIAS,
            Self::MagBias => blocks::MAG_BIAS,
            Self::Wind => blocks::WIND,
            Self::ImuCalibration => blocks::IMU_CALIBRATION,
            Self::AccelScale => blocks::ACCEL_SCALE,
            Self::AccelMisalignment => blocks::ACCEL_MISALIGNMENT,
            Self::GyroScale => blocks::GYRO_SCALE,
            Self::GyroMisalignment => blocks::GYRO_MISALIGNMENT,
            Self::GnssLeverArm => blocks::GNSS_LEVER_ARM,
            Self::GnssError => blocks::GNSS_ERROR,
            Self::OdometerScale => blocks::ODOMETER_SCALE,
            Self::WaterCurrent => blocks::WATER_CURRENT,
            Self::GnssDelay => blocks::GNSS_DELAY,
        }
    }
}

/// The units that points of a plot can have.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum UnitOfPoints {
    /// Of a gyroscope.
    #[value(name = "deg/h")]
    DegreesPerHour,
    /// Of a gyroscope.
    #[value(name = "deg/s")]
    DegreesPerSecond,
    /// Of a gyroscope.
    #[value(name = "rad/s")]
    RadiansPerSecond,
    /// Of an accelerometer: millionths of standard gravity.
    #[value(name = "ug")]
    MicroG,
    /// Of an accelerometer: thousandths of standard gravity.
    #[value(name = "mg")]
    MilliG,
    /// Of an accelerometer.
    #[value(name = "m/s^2")]
    MetersPerSecondSquared,
}

impl From<UnitOfPoints> for PointsUnit {
    fn from(unit: UnitOfPoints) -> Self {
        match unit {
            UnitOfPoints::DegreesPerHour => Self::DegreesPerHour,
            UnitOfPoints::DegreesPerSecond => Self::DegreesPerSecond,
            UnitOfPoints::RadiansPerSecond => Self::RadiansPerSecond,
            UnitOfPoints::MicroG => Self::MicroG,
            UnitOfPoints::MilliG => Self::MilliG,
            UnitOfPoints::MetersPerSecondSquared => Self::MetersPerSecondSquared,
        }
    }
}

#[derive(Debug, Args)]
struct NoiseArguments {
    /// The recording: a folder of the Sensor Logger app, which needs no GNSS fix, or a log.
    #[arg(required_unless_present = "points")]
    recording: Option<PathBuf>,
    /// Take the curve from this CSV file instead: points that you read off the plot in a datasheet.
    ///
    /// It has the columns `time_s`, for the averaging time, and `deviation`, for the Allan deviation in any unit. A column
    /// `uncertainty` can say how well each could be read, as a share of it [default: 0.1].
    #[arg(long, value_name = "FILE.csv", conflicts_with = "recording")]
    points: Option<PathBuf>,
    /// The unit of the deviations of the points. With it, the lines for a config and for a parts file are printed too.
    #[arg(long, value_name = "UNIT")]
    unit: Option<UnitOfPoints>,
    /// Also write the Allan deviation and what was found in it to this file, replacing any file there.
    #[arg(long, value_name = "FILE.json")]
    json: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct SimulateArguments {
    /// The TOML file of the scenario.
    scenario: PathBuf,
    /// On how many threads [default: one for each core].
    #[arg(long)]
    threads: Option<NonZeroUsize>,
    /// Make only the run with this seed.
    #[arg(long, conflicts_with = "threads")]
    seed: Option<u64>,
    /// Write that run to a log, replacing any file there.
    #[arg(long, value_name = "FILE.mcap", requires = "seed")]
    log: Option<PathBuf>,
    /// Also write what the tables say to this file, replacing any file there.
    #[arg(long, value_name = "FILE.json")]
    json: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct ObserveArguments {
    /// The TOML file of a scenario, or that of a replay for what the log of a real drive or flight shows.
    #[arg(value_name = "SCENARIO")]
    file: PathBuf,
    /// Also write the numbers over time to this file, replacing any file there.
    #[arg(long, value_name = "FILE.json")]
    json: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct BudgetArguments {
    /// The TOML file of the scenario.
    scenario: PathBuf,
    /// Do it for each of these values of one number, and print the errors at the end of the run. A key in `estimator` is that of every
    /// estimator.
    #[arg(long, value_name = "SECTION.KEY=NUMBER,...", value_parser = values_of_a_key)]
    sweep: Option<(String, Vec<f64>)>,
    /// Also write the shares at every moment to this file, replacing any file there.
    #[arg(long, value_name = "FILE.json")]
    json: Option<PathBuf>,
}

/// The key and the numbers in a text such as `estimator.imu_noise_scale=1,2,5`.
fn values_of_a_key(text: &str) -> Result<(String, Vec<f64>), String> {
    let (key, numbers) = text
        .split_once('=')
        .ok_or("it needs a key and numbers, as in estimator.imu_noise_scale=1,2,5")?;
    let number = |text: &str| match text.trim().parse::<f64>() {
        Ok(number) if number.is_finite() => Ok(number),
        _ => Err(format!("`{text}` is not a number")),
    };
    let numbers = numbers.split(',').map(number).collect::<Result<_, _>>()?;
    Ok((key.trim().to_owned(), numbers))
}

#[derive(Debug, Args)]
struct ImportArguments {
    /// What the recording is from.
    #[arg(long, value_enum)]
    from: Origin,
    /// The recording: for sensor-logger, the folder of its CSV files; for table, the CSV file.
    recording: PathBuf,
    /// The log to write, replacing any file there. It must be outside the recording.
    #[arg(short, long, value_name = "FILE.mcap")]
    output: PathBuf,
    /// For table only, and needed there: which end of its interval each row's stamp is at.
    ///
    /// The file does not say. The tables that came with v1 are stamped at the start of their rows,
    /// and so are those that the memsnav package made before 2026-12-22. Those that it made since are
    /// stamped at the end.
    #[arg(long, value_enum, required_if_eq("from", "table"))]
    stamps: Option<RowStamps>,
    /// How long after its stamp each fix was measured (in a table, its row's stamp), at most 10
    /// either way. Negative if it was measured before its stamp [default: 0].
    #[arg(long, value_name = "SECONDS", allow_negative_numbers = true)]
    fix_offset_s: Option<f64>,
}

/// Where a recording is from.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum Origin {
    /// The Sensor Logger phone app.
    SensorLogger,
    /// A recording resampled into one CSV table, as version 1 replayed it. It must come from an
    /// Android phone: an iPhone's orientation would be read wrongly.
    Table,
}

/// Where a row's stamp is in the interval that the row covers.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum RowStamps {
    /// A row covers from its stamp to the next row's.
    Start,
    /// A row covers from the previous row's stamp to its own.
    End,
}

impl From<RowStamps> for Stamps {
    fn from(stamps: RowStamps) -> Self {
        match stamps {
            RowStamps::Start => Self::Start,
            RowStamps::End => Self::End,
        }
    }
}

/// Exits with clap's message about `arguments` that do not go together.
fn refuse(kind: ErrorKind, message: &str) -> ! {
    Arguments::command().error(kind, message).exit()
}

fn import_recording(arguments: &ImportArguments) -> Result<ImportSummary, ImportError> {
    let recording = &arguments.recording;
    let output = &arguments.output;
    let fix_offset = Time::new::<time::second>(arguments.fix_offset_s.unwrap_or(0.0));
    match arguments.from {
        Origin::SensorLogger => {
            if arguments.stamps.is_some() {
                refuse(
                    ErrorKind::ArgumentConflict,
                    "--stamps is for --from table, not for --from sensor-logger",
                );
            }
            let options = SensorLoggerOptions { fix_offset };
            import::to_file(recording, output, |out| import::sensor_logger(recording, options, out))
        }
        Origin::Table => {
            // Clap has made sure that it is there.
            let Some(stamps) = arguments.stamps else {
                refuse(ErrorKind::MissingRequiredArgument, "--from table needs --stamps");
            };
            let options = TableOptions {
                stamps: stamps.into(),
                fix_offset,
            };
            import::to_file(recording, output, |out| import::table(recording, options, out))
        }
    }
}

fn simulate_scenario(scenario: &Scenario, arguments: &SimulateArguments) -> Result<Batch, Box<dyn Error>> {
    if let Some(seed) = arguments.seed {
        return Ok(repeat(scenario, seed, arguments.log.as_deref())?);
    }
    Ok(simulate(scenario, arguments.threads.unwrap_or_else(cores))?)
}

/// What the measurements of a scenario show.
fn observe(arguments: &ObserveArguments) -> Result<Done, Box<dyn Error>> {
    let (reports, warnings) = if is_replay(&arguments.file) {
        let ReplayConfig { source, estimator, .. } = ReplayConfig::read(&arguments.file)?;
        let Source::Recording { path, date, .. } = source;
        (observability_of_log(&path, date, &estimator)?, Vec::new())
    } else {
        let scenario = Scenario::read(&arguments.file)?;
        (observability(&scenario)?, scenario.gaps())
    };
    let json = arguments.json.as_deref();
    json.map_or(Ok(()), |json| write_json(json, &reports))?;
    let tables: Vec<_> = reports.iter().map(ObservabilityReport::to_string).collect();
    Ok(Done {
        results: tables.join("\n"),
        warnings,
    })
}

/// Whether the file at `path` is the config of a replay and not a scenario: only that has a `[source]`. What can't be read is no replay.
fn is_replay(path: &Path) -> bool {
    let text = fs::read_to_string(path).unwrap_or_default();
    let file: Option<toml::Table> = text.parse().ok();
    file.is_some_and(|file| file.contains_key("source"))
}

fn cores() -> NonZeroUsize {
    thread::available_parallelism().unwrap_or(NonZeroUsize::MIN)
}

/// The error budgets that `arguments` ask for.
fn budget(arguments: &BudgetArguments) -> Result<Done, Box<dyn Error>> {
    let scenario = Scenario::read(&arguments.scenario)?;
    let json = arguments.json.as_deref();
    let (results, reports) = if let Some((key, numbers)) = &arguments.sweep {
        let mut sweep = sweep_budget(&arguments.scenario, key, numbers, cores())?;
        json.map_or(Ok(()), |json| write_json(json, &sweep))?;
        (sweep.to_string(), sweep.points.pop().map(|point| point.estimators))
    } else {
        let reports = error_budget(&scenario)?;
        json.map_or(Ok(()), |json| write_json(json, &reports))?;
        let tables: Vec<_> = reports.iter().map(BudgetReport::to_string).collect();
        (tables.join("\n"), Some(reports))
    };
    // It is the same for every estimator.
    let left_out = reports.and_then(|reports| reports.into_iter().next());
    let left_out = left_out.map_or_default(|report| report.left_out);
    Ok(Done {
        results,
        warnings: scenario.gaps().into_iter().chain(left_out).collect(),
    })
}

/// Writes the template to `output`, and returns what to print.
fn set_up(output: Option<&Path>) -> Result<String, SetupError> {
    let Some(path) = output else {
        return Ok(REPLAY_TEMPLATE.to_owned());
    };
    write_new(path, REPLAY_TEMPLATE)?;
    let path = path.display();
    Ok(format!(
        "wrote {path}. Name your log in it, then run: strapdown replay {path}\n"
    ))
}

/// What to print once a command is done.
struct Done {
    /// For the standard output.
    results: String,
    /// For the standard error, a line each.
    warnings: Vec<String>,
}

/// Does what `command` says.
fn execute(command: &Command) -> Result<Done, Box<dyn Error>> {
    Ok(match command {
        Command::Import(arguments) => Done {
            results: format!("{}\n", import_recording(arguments)?),
            warnings: Vec::new(),
        },
        Command::Simulate(arguments) => {
            let scenario = Scenario::read(&arguments.scenario)?;
            let batch = simulate_scenario(&scenario, arguments)?;
            let json = arguments.json.as_deref();
            json.map_or(Ok(()), |json| write_json(json, &BatchReport::from(&batch)))?;
            Done {
                results: batch.to_string(),
                warnings: scenario.gaps(),
            }
        }
        Command::Budget(arguments) => budget(arguments)?,
        Command::Observe(arguments) => observe(arguments)?,
        Command::Replay { config } => {
            let config = ReplayConfig::read(config)?;
            let summaries = run(&config)?;
            // The warnings are about recordings, and would say little about errors that were asked for.
            let recorded = summaries.iter().filter(|_| config.corrupt.is_none());
            let mut warnings: Vec<_> = recorded.filter_map(Summary::warning).collect();
            warnings.extend(summaries.first().and_then(|summary| not_aligned(&config, summary)));
            warnings.extend(config.estimator.iter().flat_map(EstimatorConfig::gaps));
            Done {
                results: summary_table(&summaries),
                warnings,
            }
        }
        Command::Repair { log, output } => Done {
            results: format!("{}\n", repair(log, output)?),
            warnings: Vec::new(),
        },
        Command::Setup { output } => Done {
            results: set_up(output.as_deref())?,
            warnings: Vec::new(),
        },
        Command::Noise(arguments) => find_noise(arguments)?,
        Command::Parts { file, json } => list_parts(file.as_deref(), json.as_deref())?,
        Command::States {
            config,
            navigator,
            blocks,
            json,
        } => list_states(config.as_deref(), *navigator, blocks.as_deref(), json.as_deref())?,
    })
}

/// Lists the parts that are built in, and those of `file`.
fn list_parts(file: Option<&Path>, json: Option<&Path>) -> Result<Done, Box<dyn Error>> {
    let mut parts = Parts::built_in()?;
    if let Some(file) = file {
        parts.append(Parts::read(file)?);
    }
    json.map_or(Ok(()), |json| write_json(json, &PartsReport::from(&parts)))?;
    Ok(Done {
        results: parts.to_string(),
        warnings: Vec::new(),
    })
}

/// Lists the states of the filters in `config`, or of `navigator`.
fn list_states(
    config: Option<&Path>,
    navigator: Option<OtherNavigator>,
    blocks: Option<&[Block]>,
    json: Option<&Path>,
) -> Result<Done, Box<dyn Error>> {
    let list = blocks.map(|blocks| blocks.iter().fold(blocks::NONE, |list, block| list | block.bit()));
    let layout = match list {
        Some(list) => Some(StateLayout::of_blocks(list).ok_or("these blocks don't go together in one filter")?),
        None => None,
    };
    let filters = match (navigator, config) {
        (Some(OtherNavigator::Local), _) => vec![FilterReport::local()],
        (Some(OtherNavigator::Planar), _) => vec![FilterReport::planar()?],
        (None, Some(config)) => states::read(config, layout.as_ref())?,
        // Clap has made sure that one of them is there.
        (None, None) => refuse(ErrorKind::MissingRequiredArgument, "a config or --navigator is needed"),
    };
    json.map_or(Ok(()), |json| write_json(json, &filters))?;
    let tables: Vec<_> = filters.iter().map(FilterReport::to_string).collect();
    let has_mag = |filter: &FilterReport| {
        filter
            .measurements
            .iter()
            .any(|measurement| measurement.name == "mag_heading")
    };
    let unchecked = "a magnetometer needs a `date` in the config, which wasn't checked here";
    let needs_a_day = config.is_some() && navigator.is_none() && filters.iter().any(has_mag);
    Ok(Done {
        results: tables.join("\n"),
        warnings: needs_a_day.then(|| unchecked.to_owned()).into_iter().collect(),
    })
}

/// Finds the noise in a recording or in the points of a plot.
fn find_noise(arguments: &NoiseArguments) -> Result<Done, Box<dyn Error>> {
    let json = arguments.json.as_deref();
    if let Some(file) = &arguments.points {
        let curve = noise::points::read(file)?;
        let unit = arguments.unit.map(PointsUnit::from);
        let report = PointsReport {
            unit: unit.map(PointsUnit::name),
            curve: CurveReport::from(&curve),
        };
        json.map_or(Ok(()), |json| write_json(json, &report))?;
        let settings = unit.map(|unit| format!("\n{}", curve.settings(unit)));
        return Ok(Done {
            results: curve.to_string() + &settings.unwrap_or_default(),
            warnings: Vec::new(),
        });
    }
    // `requires = "points"` doesn't do this: clap drops a requirement that conflicts with an argument that is there.
    if arguments.unit.is_some() {
        refuse(
            ErrorKind::ArgumentConflict,
            "--unit is for the points of --points: a recording has its units",
        );
    }
    // Clap has made sure that it is there.
    let Some(recording) = &arguments.recording else {
        refuse(ErrorKind::MissingRequiredArgument, "a recording or --points is needed");
    };
    let allan = ImuAllan::of(&noise::read(recording)?, recording)?;
    json.map_or(Ok(()), |json| write_json(json, &ImuReport::from(&allan)))?;
    let noise = allan.noise();
    Ok(Done {
        results: noise.to_string(),
        warnings: noise.warning().into_iter().collect(),
    })
}

/// What to say if `config` asked for starts at rest, and some runs had none.
fn not_aligned(config: &ReplayConfig, summary: &Summary) -> Option<String> {
    let Source::Recording { align, .. } = config.source;
    let (runs, aligned) = (summary.segments, summary.aligned);
    (align && aligned < runs).then(|| {
        format!(
            "{} of {runs} runs start as the log says, because they don't begin with some 12 s at rest in which every \
             sensor that is needed was heard",
            runs.saturating_sub(aligned)
        )
    })
}

/// Prints `text` to `stream`. That nobody reads a pipe any more, as after `| head`, is no error.
fn print_to(mut stream: impl Write, text: &str) -> io::Result<()> {
    match write!(stream, "{text}").and_then(|()| stream.flush()) {
        Err(cause) if cause.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        printed => printed,
    }
}

fn main() -> ExitCode {
    let done = execute(&Arguments::parse().command).and_then(|Done { results, warnings }| {
        print_to(io::stdout().lock(), &results)
            .and_then(|()| {
                let mut lines = warnings.iter().map(|warning| format!("warning: {warning}\n"));
                lines.try_for_each(|line| print_to(io::stderr().lock(), &line))
            })
            .map_err(|cause| format!("the results are in place, but could not be printed: {cause}").into())
    });
    let Err(error) = done else {
        return ExitCode::SUCCESS;
    };
    // If this can't be printed either, the exit code still says it.
    print_to(io::stderr().lock(), &format!("error: {error}\n")).ok();
    ExitCode::FAILURE
}
