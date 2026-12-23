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
//! The noise density of an accelerometer, which datasheets give in ug per root hertz:
//!
//! ```
//! use strapdown::{AccelNoise, units};
//!
//! let density = AccelNoise::per_root_hertz::<units::micro_standard_gravity>(175.0);
//! assert!((density.si() - 1.716e-3).abs() < 1e-6);
//! ```
//!
//! A degree per hour is a unit of an angular rate:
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

pub use self::acceleration::{micro_standard_gravity, milli_standard_gravity};
pub use self::angular_velocity::degree_per_hour;

// Each quantity has a module, because `unit!` imports names that can be imported only once in a module. The
// coefficients are literals without a type, because it makes the unit for every number type that `uom` is built
// with.

mod angular_velocity {
    unit! {
        system: uom::si;
        quantity: uom::si::angular_velocity;

        /// Degrees per hour, in which datasheets give the bias of a gyroscope. The Earth turns by about 15.
        @degree_per_hour: 1.745_329_251_994_329_5_E-2 / 3600.0; "°/h", "degree per hour", "degrees per hour";
    }
}

mod acceleration {
    unit! {
        system: uom::si;
        quantity: uom::si::acceleration;

        /// Thousandths of the standard gravity, which datasheets write as mg. They give the bias of an
        /// accelerometer in it.
        @milli_standard_gravity: 9.806_65_E-3; "mg₀", "thousandth of standard gravity",
            "thousandths of standard gravity";
        /// Millionths of the standard gravity, which datasheets write as ug or µg. They give the noise density
        /// of an accelerometer in it, per root hertz.
        @micro_standard_gravity: 9.806_65_E-6; "µg₀", "millionth of standard gravity",
            "millionths of standard gravity";
    }
}

#[cfg(test)]
mod tests {
    use uom::si::f64::{Acceleration, AngularVelocity};
    use uom::si::{acceleration, angular_velocity};

    use super::{degree_per_hour, micro_standard_gravity, milli_standard_gravity};
    use crate::{AccelNoise, AngularRate, Body, GyroBiasWalk, GyroNoise, Vec3, earth_rate};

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
    fn a_thousand_milli_g_and_a_million_micro_g_are_one_g() {
        for one in [
            Acceleration::new::<milli_standard_gravity>(1e3),
            Acceleration::new::<micro_standard_gravity>(1e6),
        ] {
            assert_near(one.get::<acceleration::meter_per_second_squared>(), 9.806_65, 1e-15);
        }
        let bias = Vec3::forward_right_down::<milli_standard_gravity>(20.0, 0.0, 0.0);
        assert_near(bias.si().x, 0.196_133, 1e-15);
        let noise = AccelNoise::per_root_hertz::<micro_standard_gravity>(175.0);
        assert_near(noise.si(), 175e-6 * 9.806_65, 1e-15);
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
