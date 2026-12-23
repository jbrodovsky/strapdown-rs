//! Whole missions of a simulated x500, from standing on the grass, disarmed, to standing there again.
//!
//! The air is that of the design's demo: a wind of 6.25 m/s with moderate gusts. Unlike the x500 of
//! `strapdown-physics`, this one also feels the gusts that go up and down.
//!
//! Every flight is made twice. The first time, the vehicle knows its true state, and if that fails, its logic is wrong.
//! The second time, it knows what an EKF makes of its sensors. If only that fails, the navigation isn't good enough for
//! the logic.

mod failsafes;
mod landings;
mod missions;
mod requests;
mod standing;
mod trip;

pub(crate) use trip::{BOTH, Knowledge, Landing, Moment, RangeFinder, Trip, up, waypoint};

pub(crate) use crate::flight::for_seeds;

/// Every test flies these many seeds of the gusts and of the noise of the sensors.
const SEEDS: u64 = 20;
