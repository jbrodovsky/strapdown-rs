//! The `strapdown` command-line tool.

use std::error::Error;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::error::ErrorKind;
use clap::{Args, CommandFactory, Parser, Subcommand, ValueEnum};
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::time;
use strapdown_cli::config::{FlightConfig, ItemConfig, MissionConfig, ReplayConfig, RouteConfig, Source};
use strapdown_cli::fly::{self, FlightError};
use strapdown_cli::import::{self, ImportError, ImportSummary, SensorLoggerOptions, Stamps, TableOptions};
use strapdown_cli::plan::{plan_mission, write_mission};
use strapdown_cli::replay::{Summary, run, summary_table};

/// Inertial navigation from recorded IMU and GNSS data, flights in a simulator, and routes for them.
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
    /// Fly a multirotor or a fixed-wing in a simulator, as a config file says, and print how it went.
    ///
    /// The config names legs to fly in the air, or a mission file from `plan` to fly from the ground to the ground.
    ///
    /// The config also names a folder. Once the flight is over, it holds flight.mcap, a log with what the estimator was
    /// given, its solutions and reports, the truth and the actuators, and two plots, track.svg and height-airspeed.svg.
    /// The log can be replayed. A flight that ends badly leaves older ones as they were, and its log is
    /// failed-flight.mcap. It also prints how it went until then.
    Fly {
        /// The TOML config file. Paths in it are relative to the folder in which this command runs.
        config: PathBuf,
    },
    /// Plan a mission to a goal and back, around fences and hills, and write it to a file.
    ///
    /// The route file names the vehicle, the goal, the hills and the fences. If there is no way, the error says what is
    /// in it. The mission file appears once it is complete: a failed plan leaves an older one as it was.
    Plan {
        /// The TOML route file.
        route: PathBuf,
        /// The mission file to write, replacing any file there.
        #[arg(short, long, value_name = "FILE.toml")]
        output: PathBuf,
    },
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
        Command::Replay { config } => {
            let config = ReplayConfig::read(config)?;
            let summaries = run(&config)?;
            let mut warnings: Vec<_> = summaries.iter().filter_map(Summary::warning).collect();
            warnings.extend(summaries.first().and_then(|summary| not_aligned(&config, summary)));
            Done {
                results: summary_table(&summaries),
                warnings,
            }
        }
        Command::Fly { config } => Done {
            results: fly_as(config)?,
            warnings: Vec::new(),
        },
        Command::Plan { route, output } => {
            let mission = plan_mission(&RouteConfig::read(route)?)?;
            write_mission(&mission, output)?;
            Done {
                results: format!("{}: {}\n", output.display(), describe(&mission)),
                warnings: Vec::new(),
            }
        }
    })
}

/// The way to the goal of `mission` in a few words.
fn describe(mission: &MissionConfig) -> String {
    let places = mission.item.iter().filter_map(|item| match *item {
        ItemConfig::Waypoint { north_m, east_m, .. } => Some([north_m, east_m]),
        _ => None,
    });
    let mut last = [0.0; 2];
    let mut length = 0.0;
    let mut count = 0_u32;
    for [north, east] in places {
        length += libm::hypot(north - last[0], east - last[1]);
        last = [north, east];
        count = count.saturating_add(1);
    }
    let waypoints = if count == 1 { "waypoint" } else { "waypoints" };
    format!("{count} {waypoints}, {:.2} km to the goal", length / 1e3)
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

/// Flies as the config file at `config` says. If that takes long, it says so first. Returns the summary, or prints how
/// it went so far if the flight ends badly.
fn fly_as(config: &Path) -> Result<String, Box<dyn Error>> {
    let config = FlightConfig::read(config)?;
    if let Some(warning) = fly::warning(&config)? {
        print_to(io::stderr().lock(), &format!("warning: {warning}\n"))?;
    }
    let flown = fly::run(&config);
    if let Err(FlightError::EndedBadly { summary, .. }) = &flown {
        // If this can't be printed, the error still says why the flight ended.
        print_to(io::stdout().lock(), &format!("{summary}\n")).ok();
    }
    Ok(format!("{}\n", flown?))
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
