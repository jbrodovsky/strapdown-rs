//! Simulated rooms for ground robots.
//!
//! A [`FloorPlan`] has the walls of a building, from a file or from a map that another tool saved. A [`Scene`] is what is
//! around a robot now: it says how far something is in a direction, and whether the robot touches anything. A [`Person`] walks
//! through it, and a [`Scenario`] is a file that says who does. A [`Lidar`]
//! looks at it from a robot that moves.
//!
//! [`MotionCapture`] and a [`TagCamera`] show where the robot is without GNSS, for as long as they see something.
//!
//! The world is flat: everything is as seen from above, and as high as the lidar. That is enough to test mapping and
//! driving, and thousands of times faster than a 3D engine.
//!
//! This is for a simulation on a desktop computer. Unlike the crates that fly, it allocates and reads files. The robot in the
//! room is any that has a [`PlanarPose`](strapdown::PlanarPose), such as a
//! [`DifferentialRover`](strapdown_physics::DifferentialRover).

mod error;
mod fixes;
mod geometry;
mod lidar;
mod map_image;
mod people;
mod plan;
mod scenario;
mod scene;

pub use error::WorldError;
pub use fixes::motion_capture::{Hiding, MotionCapture, MotionCaptureConfig};
pub use fixes::tags::{Tag, TagCamera, TagCameraConfig};
pub use geometry::Wall;
pub use lidar::{Lidar, LidarConfig, Scan};
pub use people::Person;
pub use plan::FloorPlan;
pub use scenario::Scenario;
pub use scene::{Footprint, Scene};

/// The README, so that its examples are compiled with the documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
