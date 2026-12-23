//! The parts of the `strapdown` command-line tool: its log format, its importers and its replay.
//!
//! A log is an [MCAP](https://mcap.dev) file that holds a recording's start states and sensor
//! events, and the solutions and reports of a replay. See [`log`]. An importer turns a recording
//! into one. See [`import`]. A replay runs a log through the estimators that a [`config`] names.
//! See [`mod@replay`], and [`score`] for how far an estimator is from the fixes that it wasn't given.

pub mod config;
mod files;
pub mod import;
pub mod log;
pub mod magnetic_field;
mod plot;
pub mod replay;
pub mod score;

/// The README, so that its examples are compiled with the documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
