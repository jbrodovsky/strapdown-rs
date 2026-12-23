//! Exactly known motion and simulated sensors, for testing inertial navigation.
//!
//! A [`Trajectory`] gives position and attitude on a local tangent plane, with their
//! derivatives, at any time. [`PrescribedMotion`] places it on the Earth and returns the true
//! navigation state and the increments a perfect IMU would report. [`SimulatedSensors`] adds the
//! errors of an IMU and a GNSS receiver ([`ImuErrors`], [`GnssErrors`]) and produces the sensor
//! events that an estimator takes, from a seed.
//!
//! [`SensorSuite`] is for a vehicle that a simulator flies. It has the same IMU and receiver, and a
//! barometer, a magnetometer, an airspeed sensor and a range finder ([`SensorErrors`]). They measure
//! the [`Truth`] that the simulator gives them, and all but the IMU can report late.
//!
//! [`BodyState`] and [`AirRelative`] are for bodies that move by the forces on them. Nothing here
//! simulates one yet.
//!
//! # Examples
//!
//! ```
//! use strapdown::uom::si::f64::{Angle, Length};
//! use strapdown::uom::si::angle;
//! use strapdown::uom::si::length;
//! use strapdown::{Geodetic, Micros, Motion, mechanize};
//! use strapdown_physics::{PrescribedMotion, Weave};
//!
//! let start = Geodetic::new(
//!     Angle::new::<angle::degree>(45.0),
//!     Angle::new::<angle::degree>(10.0),
//!     Length::new::<length::meter>(100.0),
//! )?;
//! let flight = PrescribedMotion::new(start, Weave::default());
//! let step = Micros(10_000);
//! let sample = flight.increment(Micros(0), step);
//! let state = mechanize(&flight.truth(Micros(0)), &Motion::corrected(None, &sample));
//! let error = state.position - flight.truth(step).position;
//! assert!(error.norm().get::<length::meter>() < 1e-3);
//! # Ok::<(), strapdown::NavError>(())
//! ```

#![no_std]

#[cfg(test)]
extern crate std;

pub mod body;
pub mod sensors;
pub mod trajectory;

pub use body::{AirRelative, BodyState};
pub use sensors::{
    AirspeedErrors, BaroErrors, GnssErrors, ImuErrors, MagErrors, RangeErrors, ReadingErrors, SensorErrors,
    SensorSuite, SimulatedSensors, Truth,
};
pub use trajectory::{LocalMotion, PrescribedMotion, RollPitchHeadingRate, Stationary, Trajectory, Weave};

/// The README, so that its examples are compiled with the documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
