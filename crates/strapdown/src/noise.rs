//! How noisy an inertial sensor is, in the units of its datasheet.
//!
//! White noise and random walks grow with the root of time, so their units hold the root of a hertz, a
//! second or an hour. `uom` can't express that. Each has a type of its own instead, whose constructors name
//! both parts of the unit:
//!
//! | Type | Line of a datasheet | Typical unit | Constructor |
//! |---|---|---|---|
//! | [`AccelNoise`] | noise density | ug per root hertz | [`per_root_hertz`](AccelNoise::per_root_hertz) |
//! | | velocity random walk | m/s per root hour | [`per_root_hour`](AccelNoise::per_root_hour) |
//! | [`GyroNoise`] | noise density | deg/s per root hertz | [`per_root_hertz`](GyroNoise::per_root_hertz) |
//! | | angular random walk | deg per root hour | [`per_root_hour`](GyroNoise::per_root_hour) |
//! | [`AccelBiasWalk`] | acceleration random walk | m/s^2 per root second | [`per_root_second`](AccelBiasWalk::per_root_second) |
//! | [`GyroBiasWalk`] | rate random walk | deg/s per root second | [`per_root_second`](GyroBiasWalk::per_root_second) |
//!
//! **A bias instability is none of these.** It is an acceleration or a rate, in ug or in deg/h, without the
//! root of anything. Many datasheets have it and no line for the random walk of the bias, but the one can't
//! be converted into the other.
//!
//! A root hour is 60 root seconds, since an hour is 3600 s. So `per_root_hour` divides by 60.
//!
//! Any number can be made into one of these. [`Ins::new`](crate::Ins::new) refuses those that are negative or
//! not finite.

use crate::quantity::{AngularRate, LinearAcceleration, LinearVelocity, RotationVector, UnitOf};

/// The root of a hertz in SI units.
const ROOT_HERTZ: f64 = 1.0;
/// The root of a second in SI units.
const ROOT_SECOND: f64 = 1.0;
/// The root of an hour in SI units: that of 3600 s.
const ROOT_HOUR: f64 = 60.0;

/// Declares the types: the name of each, with its constructors. Each constructor has the quantity whose units
/// it takes and the root that this is divided by.
macro_rules! densities {
    ($(
        $(#[$doc:meta])*
        $name:ident { $($(#[$constructor_doc:meta])* $constructor:ident: $quantity:ident / $root:ident,)* }
    )*) => {$(
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
        pub struct $name(f64);

        impl $name {
            $(
                $(#[$constructor_doc])*
                pub fn $constructor<U: UnitOf<$quantity>>(number: f64) -> Self {
                    Self(U::to_si(number) / $root)
                }
            )*

            /// `number` in SI units, for constants and maths. The other constructors name the unit.
            pub const fn from_si(number: f64) -> Self {
                Self(number)
            }

            /// The number in SI units, for the maths.
            pub const fn si(self) -> f64 {
                self.0
            }

            /// `factor` times this.
            #[must_use]
            pub const fn times(self, factor: f64) -> Self {
                Self(self.0 * factor)
            }
        }
    )*};
}

densities! {
    /// The white noise of an accelerometer. The SI unit is m/s^2 per root hertz, which is m/s per root second.
    ///
    /// The noise adds up in the velocity: after `t` seconds, the error there has a standard deviation of this
    /// number times the root of `t`. A datasheet has it as the noise density of the accelerometer or as its
    /// velocity random walk.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::AccelNoise;
    /// use strapdown::uom::si::{acceleration, velocity};
    ///
    /// // The noise density of the BMI088: 175 ug per root hertz.
    /// let density = AccelNoise::per_root_hertz::<acceleration::standard_gravity>(175e-6);
    /// assert_eq!(density.si(), 175e-6 * 9.806_65);
    /// // A velocity random walk of 0.06 m/s per root hour.
    /// let walk = AccelNoise::per_root_hour::<velocity::meter_per_second>(0.06);
    /// assert_eq!(walk.si(), 1e-3);
    /// ```
    AccelNoise {
        /// A noise density: `number` of the acceleration `U` per root hertz.
        per_root_hertz: LinearAcceleration / ROOT_HERTZ,
        /// A velocity random walk: `number` of the velocity `U` per root hour, which is divided by 60 to be per
        /// root second.
        per_root_hour: LinearVelocity / ROOT_HOUR,
    }

    /// The white noise of a gyroscope. The SI unit is rad/s per root hertz, which is rad per root second.
    ///
    /// The noise adds up in the attitude: after `t` seconds, the error there has a standard deviation of this
    /// number times the root of `t`. A datasheet has it as the noise density of the gyroscope or as its angular
    /// random walk.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::GyroNoise;
    /// use strapdown::uom::si::{angle, angular_velocity};
    ///
    /// // The noise density of the BMI088: 0.014 deg/s per root hertz.
    /// let density: GyroNoise = GyroNoise::per_root_hertz::<angular_velocity::degree_per_second>(0.014);
    /// assert_eq!(density.si(), 0.014_f64.to_radians());
    /// // An angular random walk of 0.3 deg per root hour.
    /// let walk = GyroNoise::per_root_hour::<angle::degree>(0.3);
    /// assert_eq!(walk.si(), 0.3_f64.to_radians() / 60.0);
    /// ```
    ///
    /// A rate is no density:
    ///
    /// ```compile_fail,E0308
    /// use strapdown::GyroNoise;
    /// use strapdown::uom::si::angular_velocity;
    /// use strapdown::uom::si::f64::AngularVelocity;
    ///
    /// let density: GyroNoise = AngularVelocity::new::<angular_velocity::degree_per_second>(0.014);
    /// ```
    ///
    /// And an angular random walk is an angle per root hour, not a rate:
    ///
    /// ```compile_fail,E0277
    /// use strapdown::GyroNoise;
    /// use strapdown::uom::si::angular_velocity;
    ///
    /// let walk = GyroNoise::per_root_hour::<angular_velocity::degree_per_second>(0.3);
    /// ```
    GyroNoise {
        /// A noise density: `number` of the rate `U` per root hertz.
        per_root_hertz: AngularRate / ROOT_HERTZ,
        /// An angular random walk: `number` of the angle `U` per root hour, which is divided by 60 to be per root
        /// second.
        per_root_hour: RotationVector / ROOT_HOUR,
    }

    /// The random walk of an accelerometer's bias. The SI unit is m/s^2 per root second.
    ///
    /// After `t` seconds, the bias has changed by a standard deviation of this number times the root of `t`. The
    /// few datasheets that have it call it the acceleration random walk. It is not the bias instability, which
    /// has the unit of an acceleration.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::AccelBiasWalk;
    /// use strapdown::uom::si::acceleration;
    ///
    /// let per_second = AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3);
    /// let per_hour = AccelBiasWalk::per_root_hour::<acceleration::meter_per_second_squared>(0.06);
    /// assert_eq!(per_second, per_hour);
    /// ```
    AccelBiasWalk {
        /// `number` of the acceleration `U` per root second.
        per_root_second: LinearAcceleration / ROOT_SECOND,
        /// `number` of the acceleration `U` per root hour, which is divided by 60 to be per root second.
        per_root_hour: LinearAcceleration / ROOT_HOUR,
    }

    /// The random walk of a gyroscope's bias. The SI unit is rad/s per root second.
    ///
    /// After `t` seconds, the bias has changed by a standard deviation of this number times the root of `t`. The
    /// few datasheets that have it call it the rate random walk. It is not the bias instability, which has the
    /// unit of a rate.
    ///
    /// # Examples
    ///
    /// A rate random walk is often in deg/h per root hour. The division by 60 only takes care of the root hour,
    /// and `uom` has no degree per hour, so the 3600 seconds of the other hour have to be written:
    ///
    /// ```
    /// use strapdown::GyroBiasWalk;
    /// use strapdown::uom::si::angular_velocity;
    ///
    /// // 1.8 deg/h per root hour.
    /// let walk = GyroBiasWalk::per_root_hour::<angular_velocity::degree_per_second>(1.8 / 3600.0);
    /// assert!((walk.si() - 1.45e-7).abs() < 1e-9);
    /// ```
    GyroBiasWalk {
        /// `number` of the rate `U` per root second.
        per_root_second: AngularRate / ROOT_SECOND,
        /// `number` of the rate `U` per root hour, which is divided by 60 to be per root second.
        per_root_hour: AngularRate / ROOT_HOUR,
    }
}

#[cfg(test)]
mod tests {
    use uom::si::{acceleration, angle, angular_velocity, velocity};

    use super::{AccelBiasWalk, AccelNoise, GyroBiasWalk, GyroNoise};

    /// Asserts that two numbers have the same bits.
    fn assert_same(found: f64, expected: f64) {
        assert_eq!(found.to_bits(), expected.to_bits(), "{found:e} is not {expected:e}");
    }

    #[test]
    fn a_noise_density_is_given_per_root_hertz() {
        let gyro = GyroNoise::per_root_hertz::<angular_velocity::degree_per_second>(0.014);
        assert_same(gyro.si(), 0.014_f64.to_radians());
        let accel = AccelNoise::per_root_hertz::<acceleration::standard_gravity>(175e-6);
        assert_same(accel.si(), 175e-6 * 9.806_65);
    }

    #[test]
    fn a_random_walk_is_given_per_root_hour() {
        let gyro = GyroNoise::per_root_hour::<angle::degree>(0.3);
        assert_same(gyro.si(), 0.3_f64.to_radians() / 60.0);
        let accel = AccelNoise::per_root_hour::<velocity::meter_per_second>(0.06);
        assert_same(accel.si(), 1e-3);
    }

    #[test]
    fn a_bias_walk_is_given_per_root_second_or_per_root_hour() {
        let accel = AccelBiasWalk::per_root_second::<acceleration::standard_gravity>(3e-6);
        assert_same(accel.si(), 3e-6 * 9.806_65);
        let accel = AccelBiasWalk::per_root_hour::<acceleration::meter_per_second_squared>(0.06);
        assert_same(accel.si(), 1e-3);
        let gyro = GyroBiasWalk::per_root_second::<angular_velocity::degree_per_second>(0.001);
        assert_same(gyro.si(), 0.001_f64.to_radians());
        let gyro = GyroBiasWalk::per_root_hour::<angular_velocity::degree_per_second>(0.3);
        assert_same(gyro.si(), 0.3_f64.to_radians() / 60.0);
    }

    #[test]
    fn si_units_change_no_bit() {
        for number in [0.0, -0.0, 0.05, 1e-3, 0.12, 3.2e-5, f64::MAX, f64::MIN_POSITIVE, 5e-324] {
            let accel = AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(number);
            assert_same(accel.si(), number);
            let gyro = GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(number);
            assert_same(gyro.si(), number);
            let accel = AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(number);
            assert_same(accel.si(), number);
            let gyro = GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(number);
            assert_same(gyro.si(), number);
        }
    }

    #[test]
    fn a_density_times_a_factor_is_the_product_of_the_numbers() {
        for number in [0.05, 1e-3, 175e-6 * 9.806_65, 0.014_f64.to_radians()] {
            for factor in [5.0, 0.7, 1.0 / 3.0] {
                assert_same(AccelNoise::from_si(number).times(factor).si(), number * factor);
                assert_same(GyroNoise::from_si(number).times(factor).si(), number * factor);
                assert_same(AccelBiasWalk::from_si(number).times(factor).si(), number * factor);
                assert_same(GyroBiasWalk::from_si(number).times(factor).si(), number * factor);
            }
        }
    }
}
