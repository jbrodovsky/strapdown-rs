//! From sensor events to actuator settings, with parts that can be swapped.
//!
//! An [`Autopilot`] puts them all together: an estimator from [`strapdown`], a path follower, an attitude controller
//! and a vehicle. Its [`step`](Autopilot::step) is called with every IMU sample. The [`autopilot`] module says what
//! it does, also when a part fails.
//!
//! The parts can be used without it, too. One round of control goes through three of them:
//!
//! 1. A [`Vehicle`] turns its command into a wanted attitude and thrust ([`AttitudeThrust`]).
//! 2. An attitude controller turns that into a torque ([`TorqueThrust`]). It is any [`AttitudeLaw`], and
//!    [`torque_and_thrust`] calls it. The [`attitude`] module says which there are.
//! 3. The [`Vehicle`] turns the torque and thrust into settings of its actuators ([`Allocated`]). What these
//!    could not give goes back to the attitude controller, with [`AttitudeLaw::hold`].
//!
//! The command can come from a [`PathFollower`]. It follows a line or an orbit with any [`CourseLaw`], and the
//! [`path`] module says which there are.
//!
//! All of them work on a [`FlightState`], which comes from a `strapdown` navigation solution. A part that fails
//! returns a [`ControlFault`], and the autopilot's [`Status`] says which one that is, and since when.
//!
//! Two classes of vehicle are in here, the [`Multirotor`] and the [`FixedWing`]. For one of each, the [`x500`] and the
//! [`aerosonde`], there are settings of every part.
//!
//! [`strapdown`], [`regulate`] and [`orientate`] appear in the public API, so all three are re-exported: use
//! these re-exports to get matching versions. The general control and guidance laws are theirs. What depends
//! on the kind of vehicle is here.

#![no_std]

#[cfg(test)]
extern crate std;

pub mod aerosonde;
pub mod attitude;
pub mod autopilot;
pub mod fault;
pub mod fixed_wing;
pub mod multirotor;
pub mod path;
pub mod state;
pub mod vehicle;
pub mod x500;

pub use attitude::{AttitudeLaw, PidAttitude, torque_and_thrust, torque_limits};
pub use autopilot::{Autopilot, AutopilotConfig, Failure, Output, Status};
pub use fault::ControlFault;
pub use fixed_wing::{
    CourseSpeedHeight, FixedWing, FixedWingActuators, FixedWingProperties, FixedWingResponse, LevelFlight,
};
pub use multirotor::{Multirotor, MultirotorProperties, MultirotorResponse, TrajectoryPoint};
pub use orientate;
pub use path::{CourseLaw, FromPath, Leg, LegDistance, PathFollower, PathLaws, PathPoint, PathSetpoint, Turn};
pub use regulate;
pub use state::FlightState;
pub use strapdown;
pub use vehicle::{Allocated, AttitudeThrust, TorqueThrust, Vehicle};

/// The README, so that its examples are compiled with the documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
