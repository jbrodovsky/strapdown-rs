//! Covariances that carry their frame and what they measure in the type.

use core::fmt;
use core::marker::PhantomData;
use core::ops::Mul;

use nalgebra::SMatrix;

use crate::{Frame, Quantity, Rot, UnitOf};

/// The covariance of the first `D` components of a [`Vec3`](crate::Vec3) of the quantity `Q` along the axes of
/// the frame `F`.
///
/// `D` is 3 unless it is given, and at least 1. With 2 and [`Ned`](crate::Ned), the components are north and east.
///
/// Any numbers can be made into one of these. [`Ins`](crate::Ins) checks the covariances of each fix that it
/// gets.
///
/// # Examples
///
/// Standard deviations have a unit:
///
/// ```
/// use strapdown::uom::si::length;
/// use strapdown::{Covariance, Ned, Position};
///
/// let covariance: Covariance<Ned, Position> =
///     Covariance::<Ned, _>::from_standard_deviations::<length::centimeter>([50.0, 50.0, 100.0]);
/// // In m^2.
/// assert_eq!(covariance.si()[(0, 0)], 0.25);
/// ```
///
/// They are read in any unit too, here to say how good a heading is:
///
/// ```
/// use strapdown::uom::si::angle;
/// use strapdown::{Covariance, Ned, RotationVector};
///
/// let attitude = Covariance::<Ned, RotationVector>::from_standard_deviations::<angle::radian>([0.01, 0.01, 0.05]);
/// let [_, _, heading] = attitude.standard_deviations::<angle::degree>();
/// assert_eq!(format!("{heading:.1} degrees"), "2.9 degrees");
/// ```
///
/// [`new`](Self::new) takes a whole matrix, in the square of a unit.
///
/// Along north, east and down is not along the Earth-fixed axes:
///
/// ```compile_fail,E0308
/// use strapdown::uom::si::length;
/// use strapdown::{Covariance, Ecef, Ned, Position};
///
/// let covariance: Covariance<Ecef, Position> =
///     Covariance::<Ned, _>::from_standard_deviations::<length::centimeter>([50.0, 50.0, 100.0]);
/// ```
///
/// A [`Rot`] takes it there, as it does with a vector:
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
/// use strapdown::{Covariance, Ecef, Geodetic, LatitudeLongitude, Ned, Position};
///
/// // On the equator at longitude zero, up is along the first Earth-fixed axis.
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(0.0),
///         longitude: Angle::new::<angle::degree>(0.0),
///     },
///     Length::new::<length::meter>(0.0),
/// )?;
/// let along_ned = Covariance::<Ned, Position>::from_standard_deviations::<length::meter>([1.0, 1.0, 3.0]);
/// let along_ecef: Covariance<Ecef, Position> = place.ned_to_ecef() * along_ned;
/// assert!((along_ecef.si()[(0, 0)] - 9.0).abs() < 1e-12);
/// # Ok::<(), strapdown::NavError>(())
/// ```
///
/// Two components are fine, but a vector has no fourth one:
///
/// ```
/// use strapdown::uom::si::length;
/// use strapdown::{Covariance, Ned, Position};
///
/// let covariance = Covariance::<Ned, Position, 2>::from_standard_deviations::<length::meter>([1.0; 2]);
/// ```
///
/// ```compile_fail,E0080
/// use strapdown::uom::si::length;
/// use strapdown::{Covariance, Ned, Position};
///
/// let covariance = Covariance::<Ned, Position, 4>::from_standard_deviations::<length::meter>([1.0; 4]);
/// ```
pub struct Covariance<F: Frame, Q: Quantity, const D: usize = 3> {
    /// In the square of the SI unit of `Q`.
    matrix: SMatrix<f64, D, D>,
    marker: PhantomData<(F, Q)>,
}

impl<F: Frame, Q: Quantity, const D: usize> Covariance<F, Q, D> {
    /// Fails the build if a vector has no `D` components. Every covariance is made by `from_si`, which names
    /// this constant.
    const COMPONENTS_FIT: () = assert!(D >= 1 && D <= 3, "a Covariance is of 1, 2 or 3 components of a Vec3");

    /// The covariance with these variances and covariances, in the square of the unit `U`: with metres, `matrix`
    /// is in m^2. Its rows and its columns are along the axes of `F`, in their order.
    ///
    /// This is for components that depend on each other. Nothing checks that `matrix` is a covariance: that it is
    /// symmetric and positive definite.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::nalgebra::Matrix2;
    /// use strapdown::uom::si::velocity;
    /// use strapdown::{Covariance, LinearVelocity, Ned};
    ///
    /// // In (km/h)^2. The errors to the north and to the east go together.
    /// let reported = Matrix2::new(3.24, 1.62, 1.62, 3.24);
    /// let covariance = Covariance::<Ned, LinearVelocity, 2>::new::<velocity::kilometer_per_hour>(reported);
    /// // In (m/s)^2.
    /// assert!((covariance.si()[(0, 0)] - 0.25).abs() < 1e-12);
    /// ```
    pub fn new<U: UnitOf<Q>>(matrix: SMatrix<f64, D, D>) -> Self {
        // Once for each of the two components that an element is of.
        Self::from_si(matrix.map(|element| U::to_si(U::to_si(element))))
    }

    /// The covariance of components that have the standard deviations `deviations`, in the unit `U`, and are
    /// independent of each other.
    ///
    /// A negative deviation gives a negative variance, so that the mistake can still be found: an
    /// [`Ins`](crate::Ins) refuses a fix that has one. Some receivers give an accuracy of -1 to a value that
    /// they don't have.
    pub fn from_standard_deviations<U: UnitOf<Q>>(deviations: [f64; D]) -> Self {
        let variances = deviations.map(|deviation| {
            let deviation = U::to_si(deviation);
            deviation * deviation.abs()
        });
        Self::from_si(SMatrix::from_diagonal(&variances.into()))
    }

    /// The standard deviation of each component, in the unit `U`: the root of its variance. NaN for a negative
    /// variance.
    ///
    /// They leave out how the components depend on each other.
    pub fn standard_deviations<U: UnitOf<Q>>(&self) -> [f64; D] {
        let variances: [f64; D] = self.matrix.diagonal().into();
        variances.map(|variance| U::from_si(libm::sqrt(variance)))
    }

    /// Declares that `matrix` is a covariance along the axes of `F`, in the square of the SI unit of `Q`.
    /// Nothing checks that it is, or that it can be one: that it is symmetric and positive definite.
    ///
    /// This is for constants and for matrix arithmetic. [`new`](Self::new) and
    /// [`from_standard_deviations`](Self::from_standard_deviations) name the unit.
    pub const fn from_si(matrix: SMatrix<f64, D, D>) -> Self {
        let () = Self::COMPONENTS_FIT;
        Self {
            matrix,
            marker: PhantomData,
        }
    }

    /// The covariance in the square of the SI unit of `Q`, without its frame and its quantity.
    pub const fn si(&self) -> &SMatrix<f64, D, D> {
        &self.matrix
    }
}

// The trait impls below are written out because deriving them would require them of `F` and `Q` too.

impl<F: Frame, Q: Quantity, const D: usize> Clone for Covariance<F, Q, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: Frame, Q: Quantity, const D: usize> Copy for Covariance<F, Q, D> {}

impl<F: Frame, Q: Quantity, const D: usize> fmt::Debug for Covariance<F, Q, D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Covariance(")?;
        self.matrix.fmt(f)?;
        write!(f, " {})", Q::SI_UNIT_SQUARED)
    }
}

impl<F: Frame, Q: Quantity, const D: usize> PartialEq for Covariance<F, Q, D> {
    fn eq(&self, other: &Self) -> bool {
        self.matrix == other.matrix
    }
}

impl<Source: Frame, Target: Frame, Q: Quantity> Mul<Covariance<Source, Q>> for Rot<Source, Target> {
    type Output = Covariance<Target, Q>;

    /// The same covariance along the axes of `Target`.
    fn mul(self, covariance: Covariance<Source, Q>) -> Covariance<Target, Q> {
        let rotation = self.raw().to_rotation_matrix().into_inner();
        // From left to right: the other order would round differently.
        Covariance::from_si(rotation * covariance.matrix * rotation.transpose())
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use nalgebra::{Matrix2, Matrix3, UnitQuaternion, Vector3};
    use rand_chacha::ChaCha12Rng;
    use rand_chacha::rand_core::{Rng, SeedableRng};
    use std::format;
    use uom::si::{angle, length, velocity};

    use crate::{Covariance, Ecef, LinearVelocity, Ned, Position, Rot, RotationVector};

    /// Rotations and correlated covariances, with variances between about 0.1 and 300.
    fn random_turns(seed: u64) -> impl Iterator<Item = (Rot<Ned, Ecef>, Matrix3<f64>)> {
        let mut random = ChaCha12Rng::seed_from_u64(seed);
        let mut number = move || (f64::from(random.next_u32()) / f64::from(u32::MAX) - 0.5) * 20.0;
        core::iter::repeat_with(move || {
            let turn = UnitQuaternion::from_scaled_axis(Vector3::from_fn(|_, _| number()));
            let factor = Matrix3::from_fn(|_, _| number());
            (Rot::from_raw(turn), factor * factor.transpose())
        })
    }

    fn bits(matrix: &Matrix3<f64>) -> [u64; 9] {
        core::array::from_fn(|index| matrix[index].to_bits())
    }

    #[test]
    fn deviations_become_variances_along_the_diagonal() {
        let position = Covariance::<Ned, Position>::from_standard_deviations::<length::centimeter>([50.0, 50.0, 100.0]);
        assert_eq!(position.si(), &Matrix3::from_diagonal(&Vector3::new(0.25, 0.25, 1.0)));
        // Two components are those along north and east.
        let ground =
            Covariance::<Ned, LinearVelocity, 2>::from_standard_deviations::<velocity::meter_per_second>([0.5, 2.0]);
        assert_eq!(ground.si(), &Matrix2::new(0.25, 0.0, 0.0, 4.0));
    }

    #[test]
    fn a_whole_matrix_is_in_the_square_of_the_unit() {
        let matrix = Matrix3::new(1.0, 2.0, 3.0, 2.0, 5.0, 6.0, 3.0, 6.0, 9.0);
        let covariance = Covariance::<Ned, Position>::new::<length::kilometer>(matrix);
        assert_eq!(covariance.si(), &(matrix * 1e6));
        // The SI unit changes no bit.
        let (_, matrix) = random_turns(3).next().unwrap();
        let covariance = Covariance::<Ned, Position>::new::<length::meter>(matrix);
        assert_eq!(bits(covariance.si()), bits(&matrix));
    }

    #[test]
    fn what_is_printed_says_its_unit() {
        let ground = Covariance::<Ned, LinearVelocity, 2>::from_si(Matrix2::new(0.25, 0.0, 0.0, 4.0));
        assert_eq!(format!("{ground:?}"), "Covariance([[0.25, 0.0], [0.0, 4.0]] (m/s)^2)");
    }

    /// Squared, it would look like a good one.
    #[test]
    fn a_negative_deviation_gives_a_negative_variance() {
        let covariance = Covariance::<Ned, Position>::from_standard_deviations::<length::meter>([-1.0, 2.0, -3.0]);
        assert_eq!(covariance.si(), &Matrix3::from_diagonal(&Vector3::new(-1.0, 4.0, -9.0)));
    }

    #[test]
    fn deviations_are_read_as_they_were_given() {
        let given = [50.0, 0.0, 123.4];
        let covariance = Covariance::<Ned, Position>::from_standard_deviations::<length::centimeter>(given);
        let read = covariance.standard_deviations::<length::centimeter>();
        for (read, given) in read.into_iter().zip(given) {
            assert!((read - given).abs() <= 1e-12 * given, "{read} is not {given}");
        }
        // Tilt, tilt and heading.
        let attitude = Covariance::<Ned, RotationVector>::from_standard_deviations::<angle::radian>([0.1, 0.1, PI]);
        let [_, _, heading] = attitude.standard_deviations::<angle::degree>();
        assert!((heading - 180.0).abs() < 1e-12, "{heading}");
    }

    #[test]
    fn a_variance_that_none_can_be_has_no_deviation() {
        let matrix = Matrix2::new(-4.0, 1.0, 1.0, 9.0);
        let covariance = Covariance::<Ned, LinearVelocity, 2>::from_si(matrix);
        let [north, east] = covariance.standard_deviations::<velocity::meter_per_second>();
        assert!(north.is_nan(), "{north}");
        assert_eq!(east, 3.0);
    }

    #[test]
    fn turning_multiplies_from_left_to_right() {
        let mut order_matters = false;
        for (turn, matrix) in random_turns(1).take(1000) {
            let turned: Covariance<Ecef, Position> = turn * Covariance::<Ned, Position>::from_si(matrix);
            let rotation = turn.raw().to_rotation_matrix().into_inner();
            let expected = rotation * matrix * rotation.transpose();
            assert_eq!(bits(turned.si()), bits(&expected));
            order_matters |= bits(&expected) != bits(&(rotation * (matrix * rotation.transpose())));
        }
        assert!(
            order_matters,
            "the other order gives the same bits, so this test shows nothing"
        );
    }

    #[test]
    fn turning_there_and_back_changes_nothing() {
        for (turn, matrix) in random_turns(2).take(1000) {
            let covariance = Covariance::<Ned, Position>::from_si(matrix);
            let back = turn.inverse() * (turn * covariance);
            let error = (back.si() - matrix).amax() / matrix.amax();
            assert!(error < 1e-12, "{error:e}");
        }
    }
}
