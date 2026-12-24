//! The parts of the `strapdown` command-line tool: its log format, its importers, its replay and its simulator.
//!
//! A log is an [MCAP](https://mcap.dev) file that holds a recording's start states and sensor
//! events, and the solutions and reports of a replay. See [`log`]. An importer turns a recording
//! into one. See [`import`]. A replay runs a log through the estimators that a [`config`] names.
//! See [`mod@replay`], and [`score`] for how far an estimator is from the fixes that it wasn't given.
//! A flight is simulated from start to end, with an autopilot of the parts that a config names. See [`mod@fly`].
//! A mission around forbidden areas and hills is planned for one of its vehicles, and can be flown like that. See
//! [`plan`].

pub mod config;
pub mod files;
pub mod fly;
pub mod import;
pub mod log;
pub mod magnetic_field;
mod outcomes;
pub mod plan;
pub mod plot;
pub mod replay;
pub mod score;
pub mod table;

pub use files::FileError;
pub use outcomes::OutcomeCounts;

/// The README, so that its examples are compiled with the documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
