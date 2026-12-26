//! How noisy an inertial sensor is, and how fast the bias of a sensor changes, in the units of a datasheet.
//!
//! The integral of white noise, and a random walk, grow with the root of time, so their units hold the root
//! of a hertz, a second or an hour. `uom` can't express that. Each has a type of its own instead, whose
//! constructors name both parts of the unit:
//!
//! | Type | Line of a datasheet | Typical unit | Constructor |
//! |---|---|---|---|
//! | [`AccelNoise`] | noise density | ug per root hertz | [`per_root_hertz`](AccelNoise::per_root_hertz) |
//! | | velocity random walk | m/s per root hour | [`per_root_hour`](AccelNoise::per_root_hour) |
//! | [`GyroNoise`] | noise density | deg/s per root hertz | [`per_root_hertz`](GyroNoise::per_root_hertz) |
//! | | noise density | deg/h per root hertz | [`per_root_hertz`](GyroNoise::per_root_hertz) |
//! | | angular random walk | deg per root hour | [`per_root_hour`](GyroNoise::per_root_hour) |
//! | [`AccelBiasWalk`] | acceleration random walk | m/s^2 per root second | [`per_root_second`](AccelBiasWalk::per_root_second) |
//! | [`GyroBiasWalk`] | rate random walk | deg/s per root second | [`per_root_second`](GyroBiasWalk::per_root_second) |
//! | | rate random walk | deg/h per root hour | [`per_root_hour`](GyroBiasWalk::per_root_hour) |
//! | [`BaroBiasWalk`] | none (the weather) | m per root hour | [`per_root_hour`](BaroBiasWalk::per_root_hour) |
//! | [`MagBiasWalk`] | none (the vehicle) | uT per root hour | [`per_root_hour`](MagBiasWalk::per_root_hour) |
//! | [`WindWalk`] | none (the weather) | m/s per root second | [`per_root_second`](WindWalk::per_root_second) |
//!
//! `uom` has no ug, mg or degree per hour. [`units`](crate::units) has them: `micro_standard_gravity`,
//! `milli_standard_gravity` and `degree_per_hour`.
//!
//! **A bias instability is none of these.** It is an acceleration or a rate, in ug or in deg/h, without the
//! root of anything. Many datasheets have it and no line for the random walk of the bias, but the one can't
//! be converted into the other.
//!
//! A root hour is 60 root seconds, since an hour is 3600 s. So `per_root_hour` divides by 60.
//!
//! # A density and a random walk of the same sensor
//!
//! `per_root_hertz` takes the number as it stands, so that the integral of the noise grows with the number
//! times the root of `t`. But the datasheets of MEMS sensors usually give a one-sided density, which counts
//! only positive frequencies. The integral of that noise grows with the number times the root of `t / 2`. A
//! density of this kind therefore overstates the random walk by the root of 2, which makes a filter a little
//! too careful rather than too sure of itself.
//!
//! **If a datasheet has both lines, take the random walk.** It needs no such assumption.
//!
//! # Checks
//!
//! Any number can be made into one of these. [`Ins::new`](crate::Ins::new) refuses those that are negative or
//! not finite.

use core::ops::Mul;

use uom::si::f64::{Time, Velocity};

use crate::quantity::{
    AngularRate, LinearAcceleration, LinearVelocity, MagneticField, Position, RotationVector, UnitOf,
};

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
        }

        impl Mul<f64> for $name {
            type Output = Self;

            fn mul(self, factor: f64) -> Self {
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
    /// use strapdown::uom::si::velocity;
    /// use strapdown::{AccelNoise, units};
    ///
    /// // The noise density of the BMI088: 175 ug per root hertz.
    /// let density = AccelNoise::per_root_hertz::<units::micro_standard_gravity>(175.0);
    /// assert!((density.si() - 1.716e-3).abs() < 1e-6);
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
    /// A rate random walk is often in deg/h per root hour. The unit takes care of the one hour, and the
    /// constructor of the other:
    ///
    /// ```
    /// use strapdown::uom::si::angular_velocity;
    /// use strapdown::{GyroBiasWalk, units};
    ///
    /// let per_hour = GyroBiasWalk::per_root_hour::<units::degree_per_hour>(1.8);
    /// let per_second = GyroBiasWalk::per_root_second::<angular_velocity::degree_per_second>(1.8 / 3600.0 / 60.0);
    /// assert!((per_hour.si() / per_second.si() - 1.0).abs() < 1e-15);
    /// ```
    GyroBiasWalk {
        /// `number` of the rate `U` per root second.
        per_root_second: AngularRate / ROOT_SECOND,
        /// `number` of the rate `U` per root hour, which is divided by 60 to be per root second.
        per_root_hour: AngularRate / ROOT_HOUR,
    }

    /// The random walk of a barometer's bias, as a height. The SI unit is m per root second.
    ///
    /// After `t` seconds, the bias has changed by a standard deviation of this number times the root of `t`.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::BaroBiasWalk;
    /// use strapdown::uom::si::length;
    ///
    /// // As much as the weather may do.
    /// let per_hour = BaroBiasWalk::per_root_hour::<length::meter>(6.0);
    /// assert_eq!(per_hour, BaroBiasWalk::per_root_second::<length::centimeter>(10.0));
    /// ```
    BaroBiasWalk {
        /// `number` of the length `U` per root second.
        per_root_second: Position / ROOT_SECOND,
        /// `number` of the length `U` per root hour, which is divided by 60 to be per root second.
        per_root_hour: Position / ROOT_HOUR,
    }

    /// The random walk of a magnetometer's bias. The SI unit is T per root second.
    ///
    /// After `t` seconds, the bias has changed by a standard deviation of this number times the root of `t`.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::MagBiasWalk;
    /// use strapdown::uom::si::magnetic_flux_density;
    ///
    /// let per_hour = MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(6.0);
    /// assert!((per_hour.si() - 1e-7).abs() < 1e-20);
    /// // Nothing on board changes its field.
    /// let constant = MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.0);
    /// assert_eq!(constant.si(), 0.0);
    /// ```
    ///
    /// A length per root hour is the walk of a barometer's bias:
    ///
    /// ```compile_fail,E0277
    /// use strapdown::MagBiasWalk;
    /// use strapdown::uom::si::length;
    ///
    /// let walk = MagBiasWalk::per_root_hour::<length::meter>(6.0);
    /// ```
    MagBiasWalk {
        /// `number` of the flux density `U` per root second.
        per_root_second: MagneticField / ROOT_SECOND,
        /// `number` of the flux density `U` per root hour, which is divided by 60 to be per root second.
        per_root_hour: MagneticField / ROOT_HOUR,
    }

    /// The random walk of the wind along north and along east. The SI unit is m/s per root second.
    ///
    /// After `t` seconds, the wind has changed by a standard deviation of this number times the root of `t`. For a vehicle
    /// that flies, that is also because it comes to where the wind is another.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::WindWalk;
    /// use strapdown::uom::si::f64::{Time, Velocity};
    /// use strapdown::uom::si::{time, velocity};
    ///
    /// let walk = WindWalk::per_root_second::<velocity::meter_per_second>(0.4);
    /// assert_eq!(walk, WindWalk::LIGHT_TURBULENCE);
    /// // Gusts of 1 m/s, each of which lasts for 12.5 s.
    /// let gusts = WindWalk::of_gusts(
    ///     Velocity::new::<velocity::meter_per_second>(1.0),
    ///     Time::new::<time::second>(12.5),
    /// );
    /// assert!((gusts.si() - walk.si()).abs() < 1e-12);
    /// ```
    WindWalk {
        /// `number` of the velocity `U` per root second.
        per_root_second: LinearVelocity / ROOT_SECOND,
        /// `number` of the velocity `U` per root hour, which is divided by 60 to be per root second.
        per_root_hour: LinearVelocity / ROOT_HOUR,
    }
}

impl WindWalk {
    /// 0.4 m/s per root second. It is the walk of gusts of 1 m/s that last for 12.5 s, about what the Dryden model has for a
    /// light turbulence and an aircraft that flies with 15 to 20 m/s, 50 m above the ground.
    pub const LIGHT_TURBULENCE: Self = Self(0.4);

    /// The walk of gusts with the standard deviation `gust` and the time constant `lasting`. Over a time much shorter than
    /// that, they change the wind as much as this walk does. Over a longer time the walk goes on, and the gusts don't.
    pub fn of_gusts(gust: Velocity, lasting: Time) -> Self {
        Self(gust.value * libm::sqrt(2.0 / lasting.value))
    }
}

#[cfg(test)]
mod tests {
    use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};

    use super::{AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, MagBiasWalk};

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
        let baro = BaroBiasWalk::per_root_second::<length::meter>(0.1);
        assert_same(baro.si(), 0.1);
        let baro = BaroBiasWalk::per_root_hour::<length::meter>(6.0);
        assert_same(baro.si(), 0.1);
        let mag = MagBiasWalk::per_root_second::<magnetic_flux_density::tesla>(3e-8);
        assert_same(mag.si(), 3e-8);
        let mag = MagBiasWalk::per_root_hour::<magnetic_flux_density::tesla>(6e-6);
        assert_same(mag.si(), 6e-6 / 60.0);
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
                assert_same((AccelNoise::from_si(number) * factor).si(), number * factor);
                assert_same((GyroNoise::from_si(number) * factor).si(), number * factor);
                assert_same((AccelBiasWalk::from_si(number) * factor).si(), number * factor);
                assert_same((GyroBiasWalk::from_si(number) * factor).si(), number * factor);
            }
        }
    }
}
