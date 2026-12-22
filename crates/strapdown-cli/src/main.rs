//! The `strapdown` command-line tool.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};
use strapdown_cli::import::{self, ImportError, ImportSummary};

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
    /// The recording: for sensor-logger, the folder of its CSV files.
    recording: PathBuf,
    /// The log to write, replacing any file there. It must be outside the recording.
    #[arg(short, long, value_name = "FILE.mcap")]
    output: PathBuf,
}

/// Where a recording is from.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum Origin {
    /// The Sensor Logger phone app.
    SensorLogger,
}

fn import_recording(arguments: &ImportArguments) -> Result<ImportSummary, ImportError> {
    let recording = &arguments.recording;
    import::to_file(recording, &arguments.output, |out| match arguments.from {
        Origin::SensorLogger => import::sensor_logger(recording, out),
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
