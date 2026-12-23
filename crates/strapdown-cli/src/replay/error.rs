//! What can go wrong in a replay.

use std::path::PathBuf;

use strapdown::uom::si::f64::Time;
use strapdown::uom::si::time;
use strapdown::{Micros, NavError};

use crate::files::FileError;
use crate::log::LogError;

/// Why a replay failed. Every message names the file or the estimator that it is about.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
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
    /// The config names no estimator, or none was given.
    #[error("{}: there is no estimator to replay it with: a config needs at least one `[[estimator]]`", log.display())]
    NoEstimator {
        /// The log that was to be replayed.
        log: PathBuf,
    },
    /// The name of an estimator is empty or blank.
    #[error("estimator {number} has an empty name")]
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
        "{}: a `solution_interval_s` of {} cannot be used: it must be zero or more seconds",
        folder.display(),
        interval.get::<time::second>()
    )]
    SolutionInterval {
        /// The output folder.
        folder: PathBuf,
        /// The interval that was asked for.
        interval: Time,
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

impl From<FileError> for ReplayError {
    fn from(error: FileError) -> Self {
        match error {
            FileError::Io { path, cause } => Self::Io { path, cause },
            FileError::NoFreeName { path, others } => Self::NoFreeName { path, others },
        }
    }
}
