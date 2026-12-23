//! From a navigation solution towards actuator settings, with parts that can be swapped.
//!
//! One round of control goes through three parts:
//!
//! 1. A [`Vehicle`] turns its command into a wanted attitude and thrust ([`AttitudeThrust`]).
//! 2. An attitude controller turns that into a torque ([`TorqueThrust`]). It is any [`AttitudeLaw`], and
//!    [`torque_and_thrust`] calls it. The [`attitude`] module says which there are.
//! 3. The [`Vehicle`] turns the torque and thrust into settings of its actuators ([`Allocated`]). What these
//!    could not give goes back to the attitude controller, with [`AttitudeLaw::hold`].
//!
//! All three work on a [`FlightState`], which comes from a `strapdown` navigation solution. A part that fails
//! returns a [`ControlFault`].
//!
//! Two classes of vehicle are in here, the [`Multirotor`] and the [`FixedWing`]. Path following is not in here yet.
//!
//! [`strapdown`], [`regulate`] and [`orientate`] appear in the public API, so all three are re-exported: use
//! these re-exports to get matching versions. The general control and guidance laws are theirs. What depends
//! on the kind of vehicle is here.

#![no_std]

#[cfg(test)]
extern crate std;

pub mod attitude;
pub mod fault;
pub mod fixed_wing;
pub mod multirotor;
pub mod state;
pub mod vehicle;

pub use attitude::{AttitudeLaw, PidAttitude, torque_and_thrust, torque_limits};
pub use fault::ControlFault;
pub use fixed_wing::{
    CourseSpeedHeight, FixedWing, FixedWingActuators, FixedWingProperties, FixedWingResponse, LevelFlight,
};
pub use multirotor::{Multirotor, MultirotorProperties, MultirotorResponse, TrajectoryPoint};
pub use orientate;
pub use regulate;
pub use state::FlightState;
pub use strapdown;
pub use vehicle::{Allocated, AttitudeThrust, TorqueThrust, Vehicle};

/// The README, so that its examples are compiled with the documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
