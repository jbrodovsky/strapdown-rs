//! Flies aircraft of [JSBSim](https://github.com/JSBSim-Team/jsbsim) as a plant for strapdown.
//!
//! [`JsbSim`] implements [`Plant`](strapdown::Plant): it takes [`Controls`], advances to a given time
//! and gives out the samples of an IMU. [`Config`] says which [`Aircraft`] to fly and where it starts.
//!
//! JSBSim is under the LGPL and is not part of this crate, nor linked to it. It is a program that you
//! install, and this crate starts it and talks to it over sockets. The [README](https://github.com/jbrodovsky/strapdown-rs/tree/v2/crates/strapdown-jsbsim)
//! says how to install it.
//!
//! Units are SI, and the type of every vector names its frame. JSBSim's feet stay inside the crate.

mod config;
mod controls;
mod error;
mod folder;
mod link;
mod plant;
mod state;

pub use config::{Aircraft, Config, ConfigBuilder, Start};
pub use controls::Controls;
pub use error::JsbSimError;
pub use plant::JsbSim;

/// The README, so that its examples are compiled with the documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
