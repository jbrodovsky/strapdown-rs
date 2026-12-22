//! The `strapdown` command-line tool.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::error::ErrorKind;
use clap::{Args, CommandFactory, Parser, Subcommand, ValueEnum};
use strapdown_cli::import::{self, ImportError, ImportSummary, Stamps, TableOptions};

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
    /// The file does not say. The tables that came with v1 are stamped at the start of their rows.
    /// Those that the memsnav package made since 2026-12-22 are stamped at the end.
    #[arg(long, value_enum, required_if_eq("from", "table"))]
    stamps: Option<RowStamps>,
    /// For table only: how long after its row's stamp each fix was measured [default: 0].
    #[arg(long, value_name = "SECONDS", allow_negative_numbers = true)]
    fix_offset: Option<f64>,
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

/// How to read the recording if it is a table, and `None` if it is a Sensor Logger folder. Exits
/// with clap's message if an option of tables is given for a folder.
fn table_options(arguments: &ImportArguments) -> Option<TableOptions> {
    match (arguments.from, arguments.stamps, arguments.fix_offset) {
        // Clap has made sure that a table has its stamps.
        (Origin::Table, Some(stamps), fix_offset) => Some(TableOptions {
            stamps: stamps.into(),
            fix_offset: fix_offset.unwrap_or(0.0),
        }),
        (Origin::SensorLogger, None, None) | (Origin::Table, None, _) => None,
        (Origin::SensorLogger, ..) => Arguments::command()
            .error(
                ErrorKind::ArgumentConflict,
                "--stamps and --fix-offset are for --from table, not for --from sensor-logger",
            )
            .exit(),
    }
}

fn import_recording(arguments: &ImportArguments) -> Result<ImportSummary, ImportError> {
    let recording = &arguments.recording;
    let options = table_options(arguments);
    import::to_file(recording, &arguments.output, |out| match options {
        Some(options) => import::table(recording, options, out),
        None => import::sensor_logger(recording, out),
    })
}

fn main() -> ExitCode {
    let Command::Import(arguments) = Arguments::parse().command;
    match import_recording(&arguments) {
        Ok(summary) => {
            println!("{summary}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
