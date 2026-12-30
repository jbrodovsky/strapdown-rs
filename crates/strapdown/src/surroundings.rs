//! What the mechanization has to know of the world around the vehicle: how the axes turn and how things fall.

use nalgebra::{Matrix3, Vector3};
use uom::si::acceleration;
use uom::si::f64::Acceleration;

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

/// A [local plane](crate::TangentPlane::local) that is nowhere on the Earth. It doesn't turn, and gravity is standard
/// gravity everywhere, along down.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OnLocalPlane;

impl Surroundings for OnLocalPlane {
    fn rate() -> Vec3<Ecef, AngularRate> {
        Vec3::zeros()
    }

    fn gravity(_: &Vec3<Ecef, Position>) -> Vec3<Ecef, LinearAcceleration> {
        let down = Acceleration::new::<acceleration::standard_gravity>(1.0);
        Vec3::from_si(Vector3::new(0.0, 0.0, down.value))
    }

    fn gravity_gradient(_: &Vec3<Ecef, Position>) -> Matrix3<f64> {
        Matrix3::zeros()
    }
}
