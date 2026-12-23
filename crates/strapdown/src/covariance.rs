//! Covariances that carry their frame and what they measure in the type.

use core::fmt;
use core::marker::PhantomData;
use core::ops::Mul;

use nalgebra::SMatrix;

use crate::{Frame, Quantity, Rot, UnitOf};

/// The covariance of the first `D` components of a [`Vec3`](crate::Vec3) of the quantity `Q` along the axes of
/// the frame `F`.
///
/// `D` is 3 unless it is given. With 2 and [`Ned`](crate::Ned), the components are north and east.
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
/// use strapdown::{Covariance, Ecef, Geodetic, Ned, Position};
///
/// // On the equator at longitude zero, up is along the first Earth-fixed axis.
/// let place = Geodetic::new(
///     Angle::new::<angle::degree>(0.0),
///     Angle::new::<angle::degree>(0.0),
///     Length::new::<length::meter>(0.0),
/// )?;
/// let along_ned = Covariance::<Ned, Position>::from_standard_deviations::<length::meter>([1.0, 1.0, 3.0]);
/// let along_ecef: Covariance<Ecef, Position> = place.ned_to_ecef() * along_ned;
/// assert!((along_ecef.si()[(0, 0)] - 9.0).abs() < 1e-12);
/// # Ok::<(), strapdown::NavError>(())
/// ```
pub struct Covariance<F: Frame, Q: Quantity, const D: usize = 3> {
    /// In the square of the SI unit of `Q`.
    matrix: SMatrix<f64, D, D>,
    marker: PhantomData<(F, Q)>,
}

impl<F: Frame, Q: Quantity, const D: usize> Covariance<F, Q, D> {
    /// The covariance of components that have the standard deviations `deviations`, in the unit `U`, and are
    /// independent of each other.
    pub fn from_standard_deviations<U: UnitOf<Q>>(deviations: [f64; D]) -> Self {
        let variances = deviations.map(|deviation| {
            let deviation = U::to_si(deviation);
            deviation * deviation
        });
        Self::from_si(SMatrix::from_diagonal(&variances.into()))
    }

    /// Declares that `matrix` is a covariance along the axes of `F`, in the square of the SI unit of `Q`.
    /// Nothing checks that it is, or that it can be one: that it is symmetric and positive definite.
    ///
    /// This is for constants, for matrix arithmetic and for components that depend on each other.
    /// [`from_standard_deviations`](Self::from_standard_deviations) names the unit.
    pub const fn from_si(matrix: SMatrix<f64, D, D>) -> Self {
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
        f.debug_tuple("Covariance").field(&self.matrix).finish()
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
    use nalgebra::{Matrix2, Matrix3, UnitQuaternion, Vector3};
    use rand_chacha::ChaCha12Rng;
    use rand_chacha::rand_core::{Rng, SeedableRng};
    use uom::si::{length, velocity};

    use crate::{Covariance, Ecef, LinearVelocity, Ned, Position, Rot};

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
