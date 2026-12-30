//! Where a simulated body is, and how it moves through the air, over the ground and on the water.
//!
//! These are the true values that the simulator computes and that its sensors measure.

use strapdown::uom::si::f64::{Length, MassDensity};
use strapdown::{Air, AngularRate, Body, Ecef, LinearAcceleration, LinearVelocity, Ned, Position, Rot, Vec3};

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

/// Where a body is above the [`Ground`](crate::Ground).
///
/// How fast it moves over the ground is in its [`BodyState`], whose velocity is relative to the Earth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundRelative {
    /// The height of the centre of mass above the ground, square to it.
    pub height: Length,
    /// The rotation from the body axes to north, east and down, where down is square to the ground. Where the ground
    /// [slopes](crate::Incline), these axes lean with it.
    pub attitude: Rot<Body, Ned>,
    /// The angular rate relative to the ground. It is zero for a vehicle that stands still.
    pub rate: Vec3<Body, AngularRate>,
    /// The ground's coefficient of friction.
    pub friction: f64,
}

/// Where a body is above the surface of the [`Water`](crate::Water), and how it moves relative to it.
///
/// The surface is the one straight below or above the centre of mass, with its waves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterRelative {
    /// The height of the centre of mass above the surface, square to it. It is negative below.
    pub height: Length,
    /// The velocity relative to the water at the surface: that relative to the Earth, minus the current and what the waves
    /// add.
    pub velocity: Vec3<Body, LinearVelocity>,
    /// The angular rate relative to the Earth. It is zero for a vehicle that lies still.
    pub rate: Vec3<Body, AngularRate>,
    /// Gravity as a cork on the water feels it: minus the acceleration of the water. It is square to the surface.
    pub pull: Vec3<Body, LinearAcceleration>,
    /// The mass of a cubic metre of the water.
    pub density: MassDensity,
}

/// Everything around a vehicle that can act on it, at one time.
///
/// An [`Airframe`](crate::Airframe) works out its forces from this.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Conditions {
    /// Where the vehicle is and how it moves.
    pub body: BodyState,
    /// The air at the vehicle and how it moves through it.
    pub air: AirRelative,
    /// The ground below it. `None` if there is none.
    pub ground: Option<GroundRelative>,
    /// The water that it is in or above. `None` if there is none.
    pub water: Option<WaterRelative>,
}
