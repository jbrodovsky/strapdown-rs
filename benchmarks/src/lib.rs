//! Comparisons of strapdown v2 with other implementations. This crate is not published.
//!
//! [`v1`] compares it with its predecessor. [`contenders`] are other published filters, and
//! [`harness`] scores them and strapdown on the same data.
//! [`recordings`] says which recordings are for what, and keeps those to score closed until they are asked
//! for.

pub mod contenders;
pub mod harness;
pub mod recordings;
pub mod v1;
