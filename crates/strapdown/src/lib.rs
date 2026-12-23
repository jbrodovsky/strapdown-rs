//! Inertial navigation in the Earth-centred, Earth-fixed frame.
//!
//! This is strapdown v2, which is in development. So far it has time ([`Micros`]), vectors and
//! rotations that carry their frame in the type ([`Vec3`], [`Rot`]), the WGS84 Earth model
//! ([`Geodetic`], [`gravity`]), the local tangent plane ([`TangentPlane`]) and the error type
//! ([`NavError`]).
//!
//! [`estimate`] and [`nalgebra`] appear in the public API, so both are re-exported: use these
//! re-exports to get matching versions.

#![no_std]

#[cfg(test)]
extern crate std;

pub mod earth;
pub mod error;
pub mod frames;
pub mod time;

pub use earth::{Geodetic, earth_rate, gravity, gravity_gradient};
pub use error::NavError;
pub use estimate;
pub use frames::{Body, Ecef, Frame, Ltp, Ned, Rot, TangentPlane, Vec3};
pub use nalgebra;
pub use time::Micros;
