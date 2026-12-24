//! Where a simulated body is, and how it moves through the air.
//!
//! These are the true values that the simulator computes and that its sensors measure.

use strapdown::{Air, AngularRate, Body, Ecef, LinearVelocity, Position, Rot, Vec3};

/// The state of a rigid body.
///
/// Unlike a [`NavState`](strapdown::NavState), it has a rate and no sensor biases.
///
/// # Examples
///
/// The rate is relative to inertial space, so a body that stands on the Earth turns with it:
///
/// ```
/// use strapdown::uom::si::{angular_velocity, length};
/// use strapdown::{Geodetic, Rot, Vec3, earth_rate};
/// use strapdown_physics::BodyState;
///
/// let position = Vec3::earth_fixed::<length::meter>(6_378_137.0, 0.0, 0.0);
/// let attitude = Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north();
/// let standing = BodyState {
///     position,
///     velocity: Vec3::zeros(),
///     attitude,
///     rate: attitude.inverse() * earth_rate(),
/// };
/// assert_eq!(standing.rate.norm().get::<angular_velocity::radian_per_second>(), 7.292_115e-5);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyState {
    /// The position of the centre of mass.
    pub position: Vec3<Ecef, Position>,
    /// The velocity of the centre of mass relative to the Earth.
    pub velocity: Vec3<Ecef, LinearVelocity>,
    /// The rotation from the body axes to the Earth-fixed axes.
    pub attitude: Rot<Body, Ecef>,
    /// The angular rate relative to inertial space, as an ideal gyroscope measures it.
    pub rate: Vec3<Body, AngularRate>,
}

/// How a body moves through the air around it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirRelative {
    /// The velocity of the body relative to the air: that relative to the Earth, minus the wind. Its forward
    /// component is positive if the air comes from ahead.
    pub velocity: Vec3<Body, LinearVelocity>,
    /// The air at the body.
    pub air: Air,
}
