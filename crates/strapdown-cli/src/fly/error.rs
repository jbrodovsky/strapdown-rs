//! What can go wrong with a flight.

use std::fmt::Display;
use std::path::PathBuf;

use strapdown::uom::si::f64::Time;
use strapdown::uom::si::time;
use strapdown::{Micros, NavError};
use strapdown_autopilot::ControlFault;

use crate::config::ConfigError;
use crate::files::FileError;
use crate::log::LogError;

/// Why there is no flight, or why it ended badly.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum FlightError {
    /// The config file cannot be used.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// A setting of the config cannot be used. Nothing has flown.
    #[error("{section}: {problem}")]
    Setting {
        /// The section of the config, as it is written there. That of a leg has its number too, counted from 1.
        section: String,
        /// Which key, and why.
        problem: String,
    },
    /// A file or folder of the output could not be made, written or renamed.
    #[error("{}: {cause}", path.display())]
    Io {
        /// The file or folder.
        path: PathBuf,
        /// What the operating system said.
        cause: std::io::Error,
    },
    /// There is a folder where a file of the output belongs.
    #[error("{}: this is a folder, but the flight writes a file there", path.display())]
    NotAFile {
        /// The folder.
        path: PathBuf,
    },
    /// Every name that an unfinished file could have is taken.
    #[error(
        "{}: this file and {others} more like it exist; remove those that flights left when they were killed",
        path.display()
    )]
    NoFreeName {
        /// The first of the names.
        path: PathBuf,
        /// How many others were tried.
        others: u32,
    },
    /// The log could not be written.
    #[error(transparent)]
    Log(#[from] LogError),
    /// The flight has not come to the end of its last leg. Its log is there all the same, under another name.
    #[error("leg {leg}, at {:.3} s: {cause}. The log up to there is {}", time.as_seconds(), log.display())]
    EndedBadly {
        /// The leg that the vehicle was on, counted from 1.
        leg: usize,
        /// When the flight ended.
        time: Micros,
        /// Why it ended.
        cause: BadEnd,
        /// The log.
        log: PathBuf,
    },
}

/// Why a flight ended before the end of its last leg.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BadEnd {
    /// The legs have taken far longer than their lengths and speeds say.
    #[error("the vehicle hasn't come to the end of its legs in {:.0} s, and they should take {:.0} s",
        limit.get::<time::second>(), expected.get::<time::second>())]
    TooLate {
        /// How long the legs take at their speeds.
        expected: Time,
        /// How long the flight could take.
        limit: Time,
    },
    /// The autopilot has bridged a hole in the IMU data. The simulator makes none, and a replay of the log would not give
    /// what the autopilot's estimator gave.
    #[error("the autopilot had no IMU data for {} us, which the simulator doesn't do: this is a bug", missing.0)]
    WithoutImuData {
        /// How long the hole is.
        missing: Micros,
    },
    /// The simulated world came to an end, as when the vehicle leaves the atmosphere.
    #[error("the simulation failed: {0}")]
    Simulation(#[from] NavError),
    /// The autopilot refused a leg.
    #[error("the autopilot refused the leg: {0}")]
    Leg(ControlFault),
    /// Something can't be written to the log, such as a number that is not finite.
    #[error("the log refused what happened: {0}")]
    Log(#[from] LogError),
}

impl From<FileError> for FlightError {
    fn from(error: FileError) -> Self {
        match error {
            FileError::Io { path, cause } => Self::Io { path, cause },
            FileError::NotAFile { path } => Self::NotAFile { path },
            FileError::NoFreeName { path, others } => Self::NoFreeName { path, others },
        }
    }
}

/// A section of a config, for the errors about its keys.
#[derive(Clone, Debug)]
pub(super) struct Section(String);

impl Section {
    /// The section that is written like `name` in a config file, with its brackets.
    pub(super) fn new(name: &str) -> Self {
        Self(name.to_owned())
    }

    /// The leg with this number, counted from 1.
    pub(super) fn leg(number: usize) -> Self {
        Self(format!("`[[leg]]` number {number}"))
    }

    /// An error about this section.
    pub(super) fn refuse(&self, problem: impl Display) -> FlightError {
        FlightError::Setting {
            section: self.0.clone(),
            problem: problem.to_string(),
        }
    }

    /// `number`, if it is finite.
    pub(super) fn finite(&self, key: &str, number: f64) -> Result<f64, FlightError> {
        if number.is_finite() {
            Ok(number)
        } else {
            Err(self.refuse(format!("{key}: it must be finite")))
        }
    }

    /// `number`, if it is finite and zero or more.
    pub(super) fn zero_or_more(&self, key: &str, number: f64) -> Result<f64, FlightError> {
        if number.is_finite() && number >= 0.0 {
            Ok(number)
        } else {
            Err(self.refuse(format!("{key}: it must be finite and zero or more")))
        }
    }

    /// `number`, if it is finite and more than zero.
    pub(super) fn more_than_zero(&self, key: &str, number: f64) -> Result<f64, FlightError> {
        if number.is_finite() && number > 0.0 {
            Ok(number)
        } else {
            Err(self.refuse(format!("{key}: it must be finite and more than zero")))
        }
    }

    /// `numbers`, if each is finite and more than zero.
    pub(super) fn all_more_than_zero(&self, key: &str, numbers: [f64; 3]) -> Result<[f64; 3], FlightError> {
        for number in numbers {
            self.more_than_zero(key, number)?;
        }
        Ok(numbers)
    }
}
