//! From sensor events to actuator settings, with parts that can be swapped.
//!
//! A [`Commander`] takes a vehicle through a whole [`Mission`], from disarmed on the ground to disarmed on the ground.
//! The [`commander`] module shows its layers, from what a person asks for down to the actuators. The lowest one is an
//! [`Autopilot`], which can also be used alone: it follows one leg or holds one command.
//!
//! An [`Autopilot`] puts these parts together: an estimator from [`strapdown`], a path follower, an attitude controller
//! and a vehicle. Its [`step`](Autopilot::step) is called with every IMU sample. The [`autopilot`] module says what
//! it does, also when a part fails.
//!
//! The parts can be used without it, too. One round of control goes through three of them:
//!
//! 1. A [`Vehicle`] turns its command into a wanted attitude and thrust ([`AttitudeThrust`]).
//! 2. An attitude controller turns that into a torque ([`TorqueThrust`]). It is any [`AttitudeLaw`], and
//!    [`torque_and_thrust`] calls it. The [`attitude`] module says which there are.
//! 3. The [`Vehicle`] turns the torque and thrust into settings of its actuators ([`Allocated`]). The torque that
//!    these could not give goes back to the attitude controller, with [`AttitudeLaw::hold_integrals`].
//!
//! The command can come from a [`PathFollower`]. It follows a line or an orbit with any [`CourseLaw`], and the
//! [`path`] module says which there are.
//!
//! A [`Geofence`] says where a vehicle may be, and how far a straight leg stays from the border of that area.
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
//!
//! # Parts of one's own
//!
//! No part knows which others it works with, so each can be swapped alone:
//!
//! | Part | What to implement | Example |
//! |---|---|---|
//! | Estimator | [`Estimator`](strapdown::Estimator), or only [a part of it](strapdown::Estimator#an-estimator-of-ones-own) | `tests/closed_loop/own_estimators.rs` |
//! | Path law | `orientate`'s [`Guidance`](orientate::Guidance) | at [`CourseLaw`] |
//! | Attitude law | `regulate`'s [`Controller`](regulate::Controller), and [`AttitudeLaw`] | at [`AttitudeLaw`] |
//! | Vehicle | [`Vehicle`], and [`FromPath`] for its command | at [`Vehicle`] |
//! | Vehicle for whole missions | [`Manoeuvres`] as well | at [`Manoeuvres`] |
//!
//! The settings do depend on each other. The attitude law must be fast enough for the vehicle, as
//! [`MultirotorResponse`] says, and [`aerosonde::path_laws`] says what its path laws need.

#![no_std]

#[cfg(test)]
extern crate std;

pub mod aerosonde;
pub mod arming;
pub mod attitude;
pub mod autopilot;
pub mod commander;
pub mod doubts;
pub mod failsafe;
pub mod fault;
pub mod fences;
pub mod fixed_wing;
mod flight;
pub mod geofence;
mod ground_watch;
mod height_watch;
pub mod manoeuvre;
pub mod mission;
pub mod mode;
pub mod multirotor;
pub mod path;
pub mod route;
pub mod state;
#[cfg(test)]
mod testing;
pub mod vehicle;
pub mod x500;

pub use arming::{NotReady, Obstacle};
pub use attitude::{AttitudeLaw, PidAttitude, torque_and_thrust, torque_limits};
pub use autopilot::{Autopilot, AutopilotConfig, Failure, Output, Status};
pub use commander::{Commander, CommanderConfig, CommanderOutput, CommanderStatus, Disarmed};
pub use doubts::{Doubted, Doubts, LASTING_DOUBT};
pub use failsafe::{Failsafe, LASTING_FAILURE, lost_limits};
pub use fault::ControlFault;
pub use fences::{Fences, MOST_FENCES};
pub use fixed_wing::{
    CourseSpeedHeight, FixedWing, FixedWingActuators, FixedWingCommand, FixedWingMemory, FixedWingPilot,
    FixedWingProcedures, FixedWingProperties, FixedWingResponse, LandingProcedure, LevelFlight,
};
pub use flight::Armed;
pub use geofence::{Geofence, GeofenceError, MOST_CORNERS, Place};
pub use manoeuvre::{Instruction, Manoeuvre, Manoeuvres, Progress, Situation};
pub use mission::{MOST_ITEMS, Mission, MissionError, MissionItem};
pub use mode::{Mode, Refusal, Request};
pub use multirotor::{
    Multirotor, MultirotorCommand, MultirotorManoeuvres, MultirotorMemory, MultirotorPilot, MultirotorProperties,
    MultirotorResponse, TrajectoryPoint,
};
pub use orientate;
pub use path::{CourseLaw, FromPath, Leg, LegDistance, PathFollower, PathLaws, PathPoint, PathSetpoint, Turn};
pub use regulate;
pub use route::Stage;
pub use state::FlightState;
pub use strapdown;
pub use vehicle::{Allocated, AttitudeThrust, TorqueThrust, Vehicle};

/// The README, so that its examples are compiled with the documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
