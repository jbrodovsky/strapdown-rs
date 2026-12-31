//! The parts of the `strapdown` command-line tool: its log format, its importers and its replay.
//!
//! A log is an [MCAP](https://mcap.dev) file that holds a recording's start states and sensor
//! events, and the solutions and reports of a replay. See [`log`]. An importer turns a recording
//! into one. See [`import`]. A replay runs a log through the estimators that a [`config`] names.
//! See [`mod@replay`], and [`score`] for how far an estimator is from the fixes that it wasn't given.
//! A [`simulation`] makes many runs of a [`scenario`] instead, whose truth is known.
//! [`parts`] are the sensors that a config can name, and files that describe others.
//! [`states`] lists what the filters of a config estimate, and what each measurement shows of it.
//! [`noise`] finds the noise of an IMU that lies still, and [`setup`] writes a new config file.

pub mod allan;
pub mod config;
pub mod files;
pub mod import;
pub mod log;
pub mod magnetic_field;
pub mod noise;
mod outcomes;
pub mod parts;
pub mod plot;
pub mod replay;
pub mod scenario;
pub mod score;
pub mod settings;
pub mod setup;
pub mod simulation;
pub mod states;
pub mod table;

pub use files::FileError;
pub use outcomes::OutcomeCounts;

/// The README, so that its examples are compiled with the documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
