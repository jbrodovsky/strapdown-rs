//! What can go wrong when flying with JSBSim.

use std::io;
use std::process::ExitStatus;
use std::time::Duration;

use strapdown::{Micros, NavError};

/// Why JSBSim could not be started, commanded or advanced.
///
/// After an error from [`Plant::advance`](strapdown::Plant::advance) JSBSim may be anywhere within the
/// step, so the run is over: start another.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum JsbSimError {
    /// A setting or a command is finite but cannot be used.
    #[error("invalid {what}")]
    Invalid {
        /// What cannot be used.
        what: &'static str,
    },
    /// A setting, a command or a reported state holds a NaN or an infinity.
    #[error("{what} is not finite")]
    NonFinite {
        /// What is not finite.
        what: &'static str,
    },
    /// A command is not for the present time, or a time to advance to has passed or is not a whole number
    /// of physics steps away.
    #[error("the time {} us does not fit the simulator, which is at {} us", found.0, now.0)]
    Time {
        /// The simulator's time.
        now: Micros,
        /// The time that was given.
        found: Micros,
    },
    /// The operating system refused something.
    #[error("cannot {action}: {cause}")]
    Io {
        /// What was tried.
        action: &'static str,
        /// What the operating system said.
        cause: io::Error,
    },
    /// The program could not be run at all, most likely because JSBSim is not installed.
    #[error("cannot run `{program}`: {cause}; is JSBSim installed? `pip install jsbsim` provides it")]
    NotRun {
        /// The program.
        program: String,
        /// What the operating system said.
        cause: io::Error,
    },
    /// JSBSim ended by itself.
    #[error("JSBSim ended with {status}; its last output was:\n{output}")]
    Ended {
        /// How it ended.
        status: ExitStatus,
        /// The last lines that it printed.
        output: String,
    },
    /// JSBSim did not answer in time.
    #[error("JSBSim did not answer within {waited:?}; its last output was:\n{output}")]
    NoAnswer {
        /// How long it was given.
        waited: Duration,
        /// The last lines that it printed.
        output: String,
    },
    /// JSBSim refused a command. The aircraft may lack one of the four controls.
    #[error("JSBSim refused a command: {reply}")]
    Refused {
        /// What it said.
        reply: String,
    },
    /// JSBSim sent something that is not a state.
    #[error("cannot read the state in `{line}`")]
    Unreadable {
        /// What it sent.
        line: String,
    },
    /// JSBSim is not at the time it was sent to, so the two are no longer in lockstep.
    #[error("JSBSim is at {found} s and not at {expected} s")]
    OutOfStep {
        /// The time it should be at, in seconds on JSBSim's clock.
        expected: f64,
        /// The time it is at, in seconds on JSBSim's clock.
        found: f64,
    },
    /// A reported position has no latitude.
    #[error(transparent)]
    Navigation(#[from] NavError),
}

impl JsbSimError {
    /// Wraps what the operating system said about `action`, for `map_err`.
    pub(crate) fn io(action: &'static str) -> impl FnOnce(io::Error) -> Self {
        move |cause| Self::Io { action, cause }
    }
}
