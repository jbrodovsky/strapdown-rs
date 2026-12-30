//! What a [`Vec3`] measures, and in which units it is written down.
//!
//! A [`Vec3`] has one of eight quantities in its type. Its numbers go in and out in any unit that `uom`
//! or [`units`](crate::units) has for that quantity:
//!
//! | Quantity | SI unit | Units | Also for |
//! |---|---|---|---|
//! | [`Position`] | m | [`uom::si::length`] | a displacement, a lever arm |
//! | [`LinearVelocity`] | m/s | [`uom::si::velocity`] | a change of velocity |
//! | [`LinearAcceleration`] | m/s^2 | [`uom::si::acceleration`] | a specific force, an accelerometer's bias |
//! | [`RotationVector`] | rad | [`uom::si::angle`] | an IMU's angle increment |
//! | [`AngularRate`] | rad/s | [`uom::si::angular_velocity`] | a gyroscope's bias |
//! | [`ForceVector`] | N | [`uom::si::force`] | a thrust, a weight |
//! | [`TorqueVector`] | N m | [`uom::si::torque`] | a moment |
//! | [`MagneticField`] | T | [`uom::si::magnetic_flux_density`] | what a magnetometer reads |
//!
//! Vectors of one quantity add and subtract. These products of two quantities have a name:
//!
//! | With a time | Cross products |
//! |---|---|
//! | `LinearVelocity * Time = Position` | `AngularRate` x `Position` = `LinearVelocity` |
//! | `LinearAcceleration * Time = LinearVelocity` | `AngularRate` x `LinearVelocity` = `LinearAcceleration` |
//! | `AngularRate * Time = RotationVector` | `RotationVector` x `RotationVector` = `RotationVector` |
//! | and each as a division by `Time` | `RotationVector` x `LinearVelocity` = `LinearVelocity`, and the other way round |
//! | | `Position` x `ForceVector` = `TorqueVector` |
//!
//! For any other product, take the numbers with [`Vec3::si`] and name the result with [`Vec3::from_si`].
//!
//! [`uom::si::length`]: https://docs.rs/uom/0.38.0/uom/si/length/index.html
//! [`uom::si::velocity`]: https://docs.rs/uom/0.38.0/uom/si/velocity/index.html
//! [`uom::si::acceleration`]: https://docs.rs/uom/0.38.0/uom/si/acceleration/index.html
//! [`uom::si::angle`]: https://docs.rs/uom/0.38.0/uom/si/angle/index.html
//! [`uom::si::angular_velocity`]: https://docs.rs/uom/0.38.0/uom/si/angular_velocity/index.html
//! [`uom::si::force`]: https://docs.rs/uom/0.38.0/uom/si/force/index.html
//! [`uom::si::torque`]: https://docs.rs/uom/0.38.0/uom/si/torque/index.html
//! [`uom::si::magnetic_flux_density`]: https://docs.rs/uom/0.38.0/uom/si/magnetic_flux_density/index.html

use core::marker::PhantomData;
use core::ops::{Div, Mul};

use uom::Conversion;
use uom::si::f64::Time;
use uom::si::{acceleration, angle, angular_velocity, force, length, magnetic_flux_density, torque, velocity};

use crate::{Frame, Vec3};

/// What a [`Vec3`] measures. The [module](self) lists the quantities, their units and their products.
///
/// Single numbers have `uom`'s own quantities. Vectors have these markers instead, because the compiler
/// can name them: where it says `Position`, it would write `uom`'s length as a list of exponents.
pub trait Quantity: sealed::Quantity + 'static {
    /// The dimension that one component has in `uom`.
    type Dimension: uom::si::Dimension + ?Sized;
}

/// A single number that measures the same as the components of a [`Vec3`] of `Q`: a `uom` length for a
/// [`Position`], for example.
///
/// [`Vec3::norm`] gives one. `get` reads it in any unit, as in `norm().get::<length::meter>()`.
pub type Scalar<Q> = uom::si::Quantity<<Q as Quantity>::Dimension, uom::si::SI<f64>, f64>;

/// `number`, which is in the SI unit of `Q`, with its quantity.
pub(crate) const fn scalar_from_si<Q: Quantity>(number: f64) -> Scalar<Q> {
    Scalar::<Q> {
        dimension: PhantomData,
        units: PhantomData,
        value: number,
    }
}

/// A unit of the quantity `Q`: any that `uom` or [`units`](crate::units) has for it.
///
/// It is the `U` of [`Vec3::get`] and of the constructors of a [`Vec3`], which give and take its numbers in
/// that unit: `Vec3::earth_fixed::<length::meter>(1.0, 2.0, 3.0)`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a unit of `{Q}`",
    label = "this unit measures something else",
    note = "the documentation of `strapdown::quantity` lists where the units of each quantity are"
)]
pub trait UnitOf<Q: Quantity>: sealed::UnitOf<Q> {
    /// `number` of this unit, in the SI unit.
    fn to_si(number: f64) -> f64;
    /// `number` of the SI unit, in this one.
    fn from_si(number: f64) -> f64;
}

/// A quantity whose vectors have a cross product with those of `R`, which is [`Vec3::cross`].
///
/// Only the products that navigation and the motion of a vehicle use have a name. The [module](self) lists them.
#[diagnostic::on_unimplemented(
    message = "the cross product of `{Self}` and `{R}` has no name in this library",
    note = "take the numbers with `Vec3::si` and name the result with `Vec3::from_si`"
)]
pub trait Cross<R: Quantity>: Quantity {
    /// What the product measures.
    type Output: Quantity;
}

/// What keeps the traits above from being implemented elsewhere.
mod sealed {
    pub trait Quantity {
        /// The SI unit, for `{:?}`.
        const SI_UNIT: &'static str;
        /// The unit of a variance.
        const SI_UNIT_SQUARED: &'static str;
    }
    pub trait UnitOf<Q> {}
}

/// Declares the quantities: the name of each, with the module of `uom` that has its units, the type of a
/// single number there, the SI unit and the square of that.
macro_rules! quantities {
    ($($(#[$doc:meta])* $name:ident: $module:ident::$scalar:ident, $unit:literal, $squared:literal;)*) => {$(
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
        pub struct $name;

        impl sealed::Quantity for $name {
            const SI_UNIT: &'static str = $unit;
            const SI_UNIT_SQUARED: &'static str = $squared;
        }

        impl Quantity for $name {
            type Dimension = $module::Dimension;
        }

        impl<U: $module::Unit + Conversion<f64, T = f64>> sealed::UnitOf<$name> for U {}

        impl<U: $module::Unit + Conversion<f64, T = f64>> UnitOf<$name> for U {
            fn to_si(number: f64) -> f64 {
                uom::si::f64::$scalar::new::<U>(number).value
            }

            fn from_si(number: f64) -> f64 {
                scalar_from_si::<$name>(number).get::<U>()
            }
        }
    )*};
}

/// Declares what a rate adds up to over time: `rate * Time = change`, and so `change / Time = rate`.
macro_rules! rates {
    ($($rate:ident * Time = $change:ident,)*) => {$(
        impl<F: Frame> Mul<Time> for Vec3<F, $rate> {
            type Output = Vec3<F, $change>;

            fn mul(self, duration: Time) -> Self::Output {
                Vec3::from_si(self.si() * duration.value)
            }
        }

        impl<F: Frame> Div<Time> for Vec3<F, $change> {
            type Output = Vec3<F, $rate>;

            fn div(self, duration: Time) -> Self::Output {
                Vec3::from_si(self.si() / duration.value)
            }
        }
    )*};
}

/// Declares cross products: `left x right = product`.
macro_rules! cross_products {
    ($($left:ident x $right:ident = $product:ident,)*) => {$(
        impl Cross<$right> for $left {
            type Output = $product;
        }
    )*};
}

quantities! {
    /// A position, or the displacement from one point to another, such as a lever arm. The SI unit is the metre.
    Position: length::Length, "m", "m^2";
    /// A velocity, or a change of one. The SI unit is m/s.
    LinearVelocity: velocity::Velocity, "m/s", "(m/s)^2";
    /// An acceleration, a specific force or an accelerometer's bias. The SI unit is m/s^2.
    LinearAcceleration: acceleration::Acceleration, "m/s^2", "(m/s^2)^2";
    /// A rotation vector: its direction is the axis, and its length the angle. The SI unit is the radian.
    RotationVector: angle::Angle, "rad", "rad^2";
    /// An angular rate or a gyroscope's bias. The SI unit is rad/s.
    AngularRate: angular_velocity::AngularVelocity, "rad/s", "(rad/s)^2";
    /// A force. The SI unit is the newton.
    ForceVector: force::Force, "N", "N^2";
    /// A torque: its direction is the axis that it turns a body about. The SI unit is the newton metre.
    ///
    /// # Examples
    ///
    /// A force that acts beside a point has a torque about it:
    ///
    /// ```
    /// use strapdown::uom::si::{force, length, torque};
    /// use strapdown::{Body, ForceVector, Position, TorqueVector, Vec3};
    ///
    /// // A weight on the nose turns it down: the pitch, about the right axis, is positive upwards.
    /// let nose = Vec3::<Body, Position>::forward_right_down::<length::centimeter>(50.0, 0.0, 0.0);
    /// let weight = Vec3::<Body, ForceVector>::forward_right_down::<force::newton>(0.0, 0.0, 10.0);
    /// let torque: Vec3<Body, TorqueVector> = nose.cross(weight);
    /// assert_eq!(torque, Vec3::forward_right_down::<torque::newton_meter>(0.0, -5.0, 0.0));
    /// ```
    ///
    /// An energy has the same dimension, but its units are not units of a torque:
    ///
    /// ```compile_fail,E0277
    /// use strapdown::uom::si::energy;
    /// use strapdown::{Body, TorqueVector, Vec3};
    ///
    /// let torque = Vec3::<Body, TorqueVector>::forward_right_down::<energy::joule>(0.0, -5.0, 0.0);
    /// ```
    TorqueVector: torque::Torque, "N m", "(N m)^2";
    /// A magnetic field, as a flux density. The SI unit is the tesla. The Earth's field has about
    /// 20 to 70 uT at the surface.
    MagneticField: magnetic_flux_density::MagneticFluxDensity, "T", "T^2";
}

rates! {
    LinearVelocity * Time = Position,
    LinearAcceleration * Time = LinearVelocity,
    AngularRate * Time = RotationVector,
}

cross_products! {
    AngularRate x Position = LinearVelocity,
    AngularRate x LinearVelocity = LinearAcceleration,
    // How much a small rotation changes a vector.
    RotationVector x RotationVector = RotationVector,
    RotationVector x LinearVelocity = LinearVelocity,
    LinearVelocity x RotationVector = LinearVelocity,
    // The torque of a force that acts at a lever arm.
    Position x ForceVector = TorqueVector,
}

#[cfg(test)]
mod tests {
    use nalgebra::Vector3;
    use rand_chacha::ChaCha12Rng;
    use rand_chacha::rand_core::{Rng, SeedableRng};
    use uom::si::f64::Time;
    use uom::si::{
        acceleration, angle, angular_velocity, force, length, magnetic_flux_density, time, torque, velocity,
    };

    use super::{
        AngularRate, Cross, ForceVector, LinearAcceleration, LinearVelocity, MagneticField, Position, Quantity,
        RotationVector, TorqueVector, UnitOf,
    };
    use crate::{Body, Vec3};

    /// Numbers of every size and sign, and now and then a NaN: any 64 bits are one.
    fn random_numbers(seed: u64) -> impl Iterator<Item = f64> {
        let mut random = ChaCha12Rng::seed_from_u64(seed);
        core::iter::repeat_with(move || f64::from_bits(random.next_u64()))
    }

    /// Vectors with components between -10 and 10.
    fn random_vectors(seed: u64) -> impl Iterator<Item = Vector3<f64>> {
        let mut random = ChaCha12Rng::seed_from_u64(seed);
        let mut component = move || (f64::from(random.next_u32()) / f64::from(u32::MAX) - 0.5) * 20.0;
        core::iter::repeat_with(move || Vector3::from_fn(|_, _| component()))
    }

    fn bits(vector: &Vector3<f64>) -> [u64; 3] {
        [vector.x.to_bits(), vector.y.to_bits(), vector.z.to_bits()]
    }

    #[test]
    fn a_vector_is_given_and_read_in_any_unit() {
        let arm = Vec3::<Body, Position>::forward_right_down::<length::centimeter>(50.0, -25.0, -100.0);
        assert_eq!(arm.get::<length::meter>(), Vector3::new(0.5, -0.25, -1.0));
        assert_eq!(arm.get::<length::millimeter>(), Vector3::new(500.0, -250.0, -1000.0));
        let speed = Vec3::<Body, LinearVelocity>::forward_right_down::<velocity::kilometer_per_hour>(36.0, 0.0, -72.0);
        assert!((speed.get::<velocity::meter_per_second>() - Vector3::new(10.0, 0.0, -20.0)).norm() < 1e-14);
    }

    #[test]
    fn degrees_have_the_bits_of_to_radians() {
        for x in random_numbers(1).filter(|x| !x.is_nan()).take(10_000) {
            let turn = Vec3::<Body, RotationVector>::forward_right_down::<angle::degree>(x, -x, 0.0);
            assert_eq!(turn.si().x.to_bits(), x.to_radians().to_bits(), "{x:e}");
            assert_eq!(turn.si().y.to_bits(), (-x).to_radians().to_bits(), "{x:e}");
        }
    }

    /// Asserts that every component of `found` has the bits of `expected`. A NaN only has to be one: arithmetic may
    /// give it other bits, and does so without optimisation.
    fn assert_same(found: &Vector3<f64>, expected: f64) {
        if expected.is_nan() {
            assert!(found.iter().all(|component| component.is_nan()), "{found:?}");
        } else {
            assert_eq!(bits(found), [expected.to_bits(); 3], "{expected:e}");
        }
    }

    /// The SI unit `U` leaves every number as it is, on the way in and on the way out.
    fn check_si_unit<Q: Quantity, U: UnitOf<Q>>() {
        let special = [
            0.0,
            -0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE,
            5e-324,
        ];
        for x in special.into_iter().chain(random_numbers(2).take(10_000)) {
            let vector = Vec3::<Body, Q>::forward_right_down::<U>(x, x, x);
            assert_same(vector.si(), x);
            assert_same(&vector.get::<U>(), x);
        }
    }

    #[test]
    fn si_units_change_no_bit() {
        check_si_unit::<Position, length::meter>();
        check_si_unit::<LinearVelocity, velocity::meter_per_second>();
        check_si_unit::<LinearAcceleration, acceleration::meter_per_second_squared>();
        check_si_unit::<RotationVector, angle::radian>();
        check_si_unit::<AngularRate, angular_velocity::radian_per_second>();
        check_si_unit::<ForceVector, force::newton>();
        check_si_unit::<TorqueVector, torque::newton_meter>();
        check_si_unit::<MagneticField, magnetic_flux_density::tesla>();
    }

    #[test]
    fn a_rate_over_a_time_is_a_change() {
        let duration = Time::new::<time::second>(2.0);
        for numbers in random_vectors(3).take(100) {
            let rate = Vec3::<Body, AngularRate>::from_si(numbers);
            let turn: Vec3<Body, RotationVector> = rate * duration;
            assert_eq!(turn.si(), &(numbers * 2.0));
            assert_eq!(turn / duration, rate);
            let velocity = Vec3::<Body, LinearVelocity>::from_si(numbers);
            let displacement: Vec3<Body, Position> = velocity * duration;
            assert_eq!(displacement.si(), &(numbers * 2.0));
            assert_eq!(displacement / duration, velocity);
            let acceleration = Vec3::<Body, LinearAcceleration>::from_si(numbers);
            let change: Vec3<Body, LinearVelocity> = acceleration * duration;
            assert_eq!(change.si(), &(numbers * 2.0));
            assert_eq!(change / duration, acceleration);
        }
    }

    /// `L` x `R` is a `Product`, with the bits that nalgebra gives.
    fn check_cross<L: Cross<R, Output = Product>, R: Quantity, Product: Quantity>() {
        for (left, right) in random_vectors(4).zip(random_vectors(5)).take(100) {
            let product: Vec3<Body, Product> = Vec3::<Body, L>::from_si(left).cross(Vec3::<Body, R>::from_si(right));
            assert_eq!(bits(product.si()), bits(&left.cross(&right)));
        }
    }

    #[test]
    fn cross_products_are_those_of_nalgebra() {
        check_cross::<AngularRate, Position, LinearVelocity>();
        check_cross::<AngularRate, LinearVelocity, LinearAcceleration>();
        check_cross::<RotationVector, RotationVector, RotationVector>();
        check_cross::<RotationVector, LinearVelocity, LinearVelocity>();
        check_cross::<LinearVelocity, RotationVector, LinearVelocity>();
        check_cross::<Position, ForceVector, TorqueVector>();
    }
}
