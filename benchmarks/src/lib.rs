//! Comparisons of strapdown v2 with other implementations. This crate is not published.
//!
//! [`v1`] compares it with its predecessor. [`contenders`] are other published filters, and
//! [`harness`] scores them and strapdown on the same data.
//!
//! [`mod@reference`] scores them against a track that is known better than by the fixes, and [`forecast`] by how well they know
//! the next fix.
//!
//! The published comparison goes like this. [`recordings`] says which recordings are for what, and keeps
//! those to score closed until they are asked for. [`tune`] chooses the noise of each filter by the same
//! search. [`comparison`] runs them all and counts who did better, [`simulation`] does so where the truth is
//! known, and [`page`] writes the tables.

pub mod comparison;
pub mod contenders;
pub mod degradation;
pub mod forecast;
pub mod harness;
pub mod page;
pub mod recordings;
pub mod reference;
pub mod route;
pub mod simulation;
pub mod tune;
pub mod v1;
