//! What the mechanization has to know of the world around the vehicle: how the axes turn and how things fall.

use nalgebra::Matrix3;

use crate::earth::gravity_gradient;
use crate::{AngularRate, Ecef, LinearAcceleration, Position, Vec3, earth_rate, gravity};

/// Where the vehicle moves. [`mechanize`](crate::mechanize) is written once for all of them.
pub(crate) trait Surroundings {
    /// How the axes of the position turn against inertial space.
    fn rate() -> Vec3<Ecef, AngularRate>;

    /// The acceleration of a free fall, in the axes of the position.
    fn gravity(position: &Vec3<Ecef, Position>) -> Vec3<Ecef, LinearAcceleration>;

    /// How gravity changes with the position, in 1/s^2.
    fn gravity_gradient(position: &Vec3<Ecef, Position>) -> Matrix3<f64>;
}

/// The Earth of WGS 84, which turns.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OnEarth;

impl Surroundings for OnEarth {
    fn rate() -> Vec3<Ecef, AngularRate> {
        earth_rate()
    }

    fn gravity(position: &Vec3<Ecef, Position>) -> Vec3<Ecef, LinearAcceleration> {
        gravity(position)
    }

    fn gravity_gradient(position: &Vec3<Ecef, Position>) -> Matrix3<f64> {
        gravity_gradient(position)
    }
}
