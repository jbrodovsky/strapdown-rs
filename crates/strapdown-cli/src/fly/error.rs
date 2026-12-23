//! What can go wrong with a flight.

use std::fmt::{self, Display};
use std::ops::RangeInclusive;
use std::path::PathBuf;

use strapdown::uom::si::f64::{Length, Time, Velocity};
use strapdown::uom::si::{length, time, velocity};
use strapdown::{Micros, NavError};
use strapdown_autopilot::{ControlFault, Failure};
use strapdown_msgs::{FrameError, TooLong, message};

use super::summary::FlightSummary;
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
    /// Something went wrong with a file or a folder.
    #[error(transparent)]
    File(#[from] FileError),
    /// The log could not be written.
    #[error(transparent)]
    Log(#[from] LogError),
    /// The flight has not come to the end of its last leg or its mission.
    #[error("{part}, at {:.3} s: {cause}. {}", time.as_seconds(), what_is_left(log))]
    EndedBadly {
        /// How far the vehicle had come.
        part: FlightPart,
        /// When the flight ended.
        time: Micros,
        /// Why it ended.
        cause: BadEnd,
        /// How it went until then.
        summary: Box<FlightSummary>,
        /// The log up to there, which has another name than that of a flight that ended well. Or else why it couldn't
        /// be kept.
        log: Result<PathBuf, Box<Self>>,
    },
}

/// How far a flight was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlightPart {
    /// The vehicle was on this leg, counted from 1.
    Leg(usize),
    /// It stood on the ground before its mission.
    OnTheGround,
    /// It flew this item of its mission, counted from 1.
    Item(usize),
}

impl Display for FlightPart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Leg(number) => write!(f, "leg {number}"),
            Self::OnTheGround => write!(f, "on the ground"),
            Self::Item(number) => write!(f, "item {number} of the mission"),
        }
    }
}

/// What a message says about the log of a flight that ended badly.
fn what_is_left(log: &Result<PathBuf, Box<FlightError>>) -> String {
    match log {
        Ok(path) => format!("The log up to there is {}", path.display()),
        Err(error) => format!("The log up to there is lost: {error}"),
    }
}

/// Why a flight ended before the end of its last leg or its mission.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BadEnd {
    /// The legs or the mission have taken far longer than their lengths and speeds say.
    #[error("the vehicle hasn't come to the end of its way in {:.0} s, and that should take {:.0} s",
        limit.get::<time::second>(), expected.get::<time::second>())]
    TooLate {
        /// How long the legs take at their speeds.
        expected: Time,
        /// How long the flight could take.
        limit: Time,
    },
    /// The autopilot has bridged a hole in the IMU data, so a replay of the log would not give what the autopilot's
    /// estimator gave. The simulator loses no data, but the estimator refuses them if it can't compute with them.
    #[error("the estimator had no IMU data for {} us. The simulator loses none, so it refused them: \
        the summary says why it failed", missing.0)]
    WithoutImuData {
        /// How long the hole is.
        missing: Micros,
    },
    /// The simulated world came to an end, as when the vehicle leaves the atmosphere.
    #[error("the simulation failed: {0}")]
    Simulation(#[from] NavError),
    /// The vehicle can't be armed for its mission.
    #[error("the vehicle doesn't get ready: {}", why_not(reasons.as_ref()))]
    NotReady {
        /// What keeps it from that.
        reasons: Option<message::NotReady>,
    },
    /// The vehicle doesn't take the mission.
    #[error("the vehicle refused the mission: {0}")]
    MissionRefused(message::MissionRefusal),
    /// The vehicle said that it was ready, but refused to be armed.
    #[error("the vehicle refused to be armed: {0}")]
    NotArmed(message::Refusal),
    /// The vehicle gave up its take-off, because it couldn't trust its navigation any more.
    #[error("the vehicle gave up its take-off, because it couldn't trust its navigation")]
    GaveUp,
    /// The vehicle flew into the ground when it was neither landing nor coming down.
    #[error("the vehicle hit the ground at {:.1} m/s", speed.get::<velocity::meter_per_second>())]
    HitTheGround {
        /// How fast it was, in any direction.
        speed: Velocity,
    },
    /// A part of the autopilot has failed for so long that the commander switched the vehicle off.
    #[error("the vehicle was switched off, because a part had failed since {:.3} s: {}",
        .0.since.as_seconds(), .0.fault)]
    PartFailed(Failure),
    /// A message between the two computers couldn't be read.
    #[error("the serial line failed: {0}")]
    Line(#[from] FrameError),
    /// A message between the two computers is too long.
    #[error("the serial line failed: {0}")]
    TooLong(#[from] TooLong),
    /// The autopilot refused a leg.
    #[error("the autopilot refused the leg: {0}")]
    Leg(ControlFault),
    /// Something can't be written to the log, such as a number that is not finite.
    #[error("the log refused what happened: {0}")]
    Log(#[from] LogError),
}

fn why_not(reasons: Option<&message::NotReady>) -> String {
    reasons.map_or_else(|| "it didn't say why".to_owned(), ToString::to_string)
}

/// The heights at which a flight can be, in metres above the ellipsoid. They leave 100 m to the ends of the standard
/// atmosphere, since a vehicle doesn't hold its height exactly.
const HEIGHTS: RangeInclusive<f64> = -900.0..=19_900.0;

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

    /// `number`, if it is in `range`.
    pub(super) fn within(&self, key: &str, number: f64, range: &RangeInclusive<f64>) -> Result<f64, FlightError> {
        if range.contains(&number) {
            Ok(number)
        } else {
            Err(self.refuse(format!("{key}: it must be from {} to {}", range.start(), range.end())))
        }
    }

    /// The `height_m` of this section, if there is air at it.
    pub(super) fn height(&self, height_m: f64) -> Result<Length, FlightError> {
        let height = self.within("height_m", height_m, &HEIGHTS)?;
        Ok(Length::new::<length::meter>(height))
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
