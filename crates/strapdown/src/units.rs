//! Units that `uom` doesn't have.
//!
//! They go wherever one of `uom`'s own units of the same quantity goes. As with those, import the module and
//! write `units::degree_per_hour`.
//!
//! # Examples
//!
//! The bias instability of a gyroscope, as its datasheet has it:
//!
//! ```
//! use strapdown::units;
//! use strapdown::uom::si::angular_velocity;
//! use strapdown::uom::si::f64::AngularVelocity;
//!
//! let instability = AngularVelocity::new::<units::degree_per_hour>(1.8);
//! assert!((instability.get::<angular_velocity::degree_per_second>() - 5e-4).abs() < 1e-15);
//! ```
//!
//! It is a unit of an angular rate:
//!
//! ```
//! use strapdown::{AngularRate, Body, Vec3, units};
//!
//! let bias = Vec3::<Body, AngularRate>::forward_right_down::<units::degree_per_hour>(1.8, 0.0, 0.0);
//! ```
//!
//! And of nothing else:
//!
//! ```compile_fail,E0277
//! use strapdown::{Body, RotationVector, Vec3, units};
//!
//! let bias = Vec3::<Body, RotationVector>::forward_right_down::<units::degree_per_hour>(1.8, 0.0, 0.0);
//! ```

unit! {
    system: uom::si;
    quantity: uom::si::angular_velocity;

    /// Degrees per hour, in which datasheets give the bias of a gyroscope. The Earth turns by about 15.
    @degree_per_hour: 1.745_329_251_994_329_5_E-2 / 3600.0; "°/h", "degree per hour", "degrees per hour";
}

#[cfg(test)]
mod tests {
    use uom::si::angular_velocity;
    use uom::si::f64::AngularVelocity;

    use super::degree_per_hour;
    use crate::{AngularRate, Body, GyroBiasWalk, GyroNoise, Vec3, earth_rate};

    /// One degree per hour, in rad/s.
    const DEGREE_PER_HOUR: f64 = core::f64::consts::PI / 180.0 / 3600.0;

    fn assert_near(found: f64, expected: f64, relative: f64) {
        assert!(
            (found / expected - 1.0).abs() < relative,
            "{found:e} is not {expected:e}"
        );
    }

    #[test]
    fn the_earth_turns_by_15_degrees_per_hour() {
        let rate = AngularVelocity::new::<degree_per_hour>(15.041_067);
        assert_near(rate.get::<angular_velocity::radian_per_second>(), 7.292_115e-5, 5e-7);
        assert_near(earth_rate().get::<degree_per_hour>().z, 15.041_067, 5e-7);
    }

    #[test]
    fn the_coefficient_has_the_bits_of_to_radians() {
        let one = AngularVelocity::new::<degree_per_hour>(1.0).value;
        assert_eq!(one.to_bits(), (1.0_f64.to_radians() / 3600.0).to_bits());
    }

    #[test]
    fn a_vector_and_the_noise_types_take_degrees_per_hour() {
        let rate = Vec3::<Body, AngularRate>::forward_right_down::<degree_per_hour>(1.8, -3600.0, 0.0);
        assert_near(rate.si().x, 1.8 * DEGREE_PER_HOUR, 1e-15);
        assert_near(rate.si().y, -1.0_f64.to_radians(), 1e-15);
        let noise = GyroNoise::per_root_hertz::<degree_per_hour>(1.8);
        assert_near(noise.si(), 1.8 * DEGREE_PER_HOUR, 1e-15);
        let walk = GyroBiasWalk::per_root_hour::<degree_per_hour>(1.8);
        assert_near(walk.si(), 1.8 * DEGREE_PER_HOUR / 60.0, 1e-15);
    }
}
