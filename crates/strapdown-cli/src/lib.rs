//! The parts of the `strapdown` command-line tool: so far its log format and its importers.
//!
//! A log is an [MCAP](https://mcap.dev) file that holds a recording's start states and sensor
//! events, and the solutions and reports of a replay. See [`log`]. An importer turns a recording
//! into one. See [`import`].

pub mod import;
pub mod log;
