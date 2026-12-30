//! A full-state EKF: a filter on the state itself, with the attitude as roll, pitch and heading.
//!
//! The filters of `estimate` estimate an error and correct the state with it: the error of the attitude is a small
//! rotation, which is put onto the attitude as a rotation. That is the error-state form. The other textbook form keeps
//! the attitude as three angles among the other numbers of the state, and adds a correction to all of them alike.
//! [`FullStateEkf`] is that form, so that both can run on the same scenario.
//!
//! # What differs
//!
//! Predictions are the same, to the bit: how a covariance moves along doesn't depend on the coordinates it is written
//! in. An update differs in two places:
//!
//! - The correction of the attitude is added to roll, pitch and heading. For a small correction that is the same
//!   rotation. For a large one it is another, and the larger the further the nose is from level.
//! - The angles have no meaning with the nose straight up or down. Near there a small rotation is a large change of
//!   roll and heading, the linearization fails, and within 0.06° of it an update is refused with
//!   [`FilterError::Degenerate`].
//!
//! It also has no reset of the covariance after a correction, as a textbook filter of this form has none, where
//! [`Ekf::with_covariance_reset`](estimate::gaussian::KalmanFilter::with_covariance_reset) gives the error-state form
//! one. After a correction of 20° that is the larger part of what differs in level flight: an error-state filter
//! without the reset is then as slow as this one, and only what this one loses more with the nose up is the form's.
//!
//! So the error-state form is the right one for a vehicle that may point anywhere, and the default. The full-state form
//! is there to compare with, and for those who have to match a filter of that form.
//!
//! # How it is built
//!
//! The belief is kept as the other filters keep it, with the covariance of the error state, so that an
//! [`Ins`](crate::Ins) reads it the same way. An update changes it to the covariance of the angles, by the Jacobian
//! of roll, pitch and heading by a small rotation (Groves (2.58), for a rotation along north, east and down), updates
//! the full state, and changes it back at the new angles. North, east and down are those of the place before the
//! update.

use estimate::FilterError;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, InflateObserved, Predict, Update};
use estimate::gaussian::{Gaussian, GaussianReport, KalmanFilter};
use estimate::manifold::{Manifold, Tangent};
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, LinearizeProcess};
use nalgebra::allocator::Allocator;
use nalgebra::{Const, DefaultAllocator, Matrix3, RealField, SMatrix, Vector3};
use uom::si::angle::radian;
use uom::si::f64::Angle;

use crate::state::{narrow, wide};
use crate::{Body, Ecef, Geodetic, NavState, Ned, RollPitchHeading, Rot};

/// The first of the three rows and columns of the attitude in the error state.
const ATTITUDE: usize = 6;

/// The cosine of the pitch below which the angles are taken to have no meaning: within 0.06° of straight up or down.
const VERTICAL: f64 = 1e-3;

/// The filter that does all but the updates.
type Inner<T, const E: usize, const N: usize> = KalmanFilter<NavState<T, E, N>, Dense<T, Const<N>>>;

/// An extended Kalman filter on the full state of an INS, with the attitude as roll, pitch and heading.
///
/// It runs an [`Ins`](crate::Ins) as [`Ekf`](estimate::gaussian::Ekf) does. The [module](self) says what differs.
///
/// # Examples
///
/// ```
/// use strapdown::estimate::covariance::Dense;
/// use strapdown::estimate::filter::Filter;
/// use strapdown::full_state::FullStateEkf;
/// use strapdown::nalgebra::SMatrix;
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
/// use strapdown::{Geodetic, LatitudeLongitude, NavState15, Rot, Vec3};
///
/// # fn main() -> Result<(), Box<dyn core::error::Error>> {
/// let below = LatitudeLongitude {
///     latitude: Angle::new::<angle::degree>(45.0),
///     longitude: Angle::new::<angle::degree>(10.0),
/// };
/// let place = Geodetic::new(below, Length::new::<length::meter>(100.0))?;
/// let state = NavState15::<f64>::new(place.to_ecef(), Vec3::zeros(), place.ned_to_ecef() * Rot::level_north());
/// let filter = FullStateEkf::new(state, Dense::new(SMatrix::identity())?)?;
/// assert_eq!(filter.belief().mean(), &state);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct FullStateEkf<T: RealField + Copy, const E: usize, const N: usize> {
    inner: Inner<T, E, N>,
}

impl<T: RealField + Copy, const E: usize, const N: usize> FullStateEkf<T, E, N> {
    /// A filter that believes `mean` with this `covariance` of the error state: of a small rotation along the axes of
    /// the Earth where the angles would be.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::NonFinite`] if `mean` has a number that isn't finite.
    pub fn new(mean: NavState<T, E, N>, covariance: Dense<T, Const<N>>) -> Result<Self, FilterError> {
        Ok(Self {
            inner: believing(mean, covariance)?,
        })
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> Filter for FullStateEkf<T, E, N> {
    type State = NavState<T, E, N>;
    type Belief = Gaussian<NavState<T, E, N>, Dense<T, Const<N>>>;

    fn belief(&self) -> &Self::Belief {
        self.inner.belief()
    }
}

impl<T: RealField + Copy, P, const E: usize, const N: usize> Predict<P> for FullStateEkf<T, E, N>
where
    P: LinearizeProcess<NavState<T, E, N>>,
{
    /// The same as the error-state filter predicts: the covariance of the angles moves along as that of the error does.
    fn predict(&mut self, model: &P, input: &P::Input) -> Result<(), FilterError> {
        self.inner.predict(model, input)
    }
}

impl<T: RealField + Copy, H, const E: usize, const N: usize> Update<H> for FullStateEkf<T, E, N>
where
    H: GaussianMeasurement<NavState<T, E, N>> + LinearizeMeasurement<NavState<T, E, N>>,
    DefaultAllocator: Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, Const<N>>
        + Allocator<Const<N>, <H::Z as Manifold>::Dim>,
{
    type Report = GaussianReport<T, <H::Z as Manifold>::Dim>;

    /// The update of an EKF, on the position, the velocity, the three angles and the rest of the state.
    fn update(&mut self, model: &H, measurement: &H::Z) -> Result<Self::Report, FilterError> {
        let prior = *self.inner.belief().mean();
        let angles = Angles::of(&prior)?;
        let observation_jacobian = model.observation_jacobian(&prior)? * widened(&angles.turn_by_angles());
        let measurement_noise = model.measurement_noise(&prior);
        let innovation = measurement.boxminus(&model.observe(&prior));
        let mut covariance = self.inner.belief().covariance().clone();
        change_coordinates(&mut covariance, &angles.angles_by_turn())?;
        let gain = Covariance::<T, Const<N>>::gain(&covariance, &observation_jacobian, &measurement_noise)?;
        let report = GaussianReport::new(&gain, innovation)?;
        let correction: Tangent<NavState<T, E, N>> = gain.kalman_gain() * report.innovation();
        let after = angles.plus(&correction)?;
        let posterior = after.put_onto(&prior, &correction);
        Covariance::<T, Const<N>>::update(&mut covariance, &gain, &observation_jacobian, &measurement_noise)?;
        change_coordinates(&mut covariance, &after.turn_by_angles())?;
        self.inner = believing(posterior, covariance)?;
        Ok(report)
    }
}

impl<T: RealField + Copy, H, const E: usize, const N: usize> InflateObserved<H> for FullStateEkf<T, E, N>
where
    H: GaussianMeasurement<NavState<T, E, N>> + LinearizeMeasurement<NavState<T, E, N>>,
    DefaultAllocator: Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, Const<N>>
        + Allocator<Const<N>, <H::Z as Manifold>::Dim>,
{
    /// As the error-state filter does it: what was measured doesn't depend on the coordinates of the state.
    fn inflate_observed(&mut self, model: &H, factor: T) -> Result<(), FilterError> {
        self.inner.inflate_observed(model, factor)
    }
}

/// Roll, pitch and heading of a state, and the axes they are measured from.
#[derive(Clone, Copy, Debug)]
struct Angles {
    /// From the axes of the Earth to north, east and down at the place of the state.
    to_ned: Rot<Ecef, Ned>,
    /// Roll, pitch and heading, in rad.
    angles: Vector3<f64>,
}

impl Angles {
    /// The angles of `state`.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::NonFinite`] if the state has no place on the Earth, and [`FilterError::Degenerate`] if its
    /// nose points straight up or down.
    fn of<T: RealField + Copy, const E: usize, const N: usize>(state: &NavState<T, E, N>) -> Result<Self, FilterError> {
        let place = Geodetic::from_ecef(&state.position).map_err(|_| FilterError::NonFinite)?;
        let to_ned = place.ned_to_ecef().inverse();
        let RollPitchHeading { roll, pitch, heading } = (to_ned * state.attitude).roll_pitch_heading();
        Self {
            to_ned,
            angles: Vector3::new(roll.value, pitch.value, heading.value),
        }
        .checked()
    }

    /// These angles, unless the nose points straight up or down.
    fn checked(self) -> Result<Self, FilterError> {
        if libm::cos(self.angles.y).abs() < VERTICAL {
            return Err(FilterError::Degenerate);
        }
        Ok(self)
    }

    /// These angles with the part of `correction` for them added.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::Degenerate`] if the nose then points straight up or down.
    fn plus<T: RealField + Copy, const N: usize>(&self, correction: &SMatrix<T, N, 1>) -> Result<Self, FilterError> {
        let change: Vector3<f64> = correction.fixed_rows::<3>(ATTITUDE).into_owned().map(wide);
        Self {
            to_ned: self.to_ned,
            angles: self.angles + change,
        }
        .checked()
    }

    /// `prior` with these angles, and with the rest of `correction` added to the rest of it.
    fn put_onto<T: RealField + Copy, const E: usize, const N: usize>(
        &self,
        prior: &NavState<T, E, N>,
        correction: &SMatrix<T, N, 1>,
    ) -> NavState<T, E, N> {
        let mut rest = *correction;
        rest.fixed_rows_mut::<3>(ATTITUDE).fill(T::zero());
        let angle = Angle::new::<radian>;
        let attitude = Rot::<Body, Ned>::from_roll_pitch_heading(RollPitchHeading {
            roll: angle(self.angles.x),
            pitch: angle(self.angles.y),
            heading: angle(self.angles.z),
        });
        let mut posterior = prior.boxplus(&rest);
        posterior.attitude = self.to_ned.inverse() * attitude;
        posterior
    }

    /// How a small rotation along north, east and down changes if roll, pitch and heading change a little. Groves
    /// (2.58) gives it for a rotation along the body's axes; this is the same for the other side.
    fn ned_turn_by_angles(&self) -> Matrix3<f64> {
        let (sin_pitch, cos_pitch) = libm::sincos(self.angles.y);
        let (sin_heading, cos_heading) = libm::sincos(self.angles.z);
        Matrix3::new(
            cos_heading * cos_pitch,
            -sin_heading,
            0.0,
            sin_heading * cos_pitch,
            cos_heading,
            0.0,
            -sin_pitch,
            0.0,
            1.0,
        )
    }

    /// How a small rotation along the axes of the Earth, as the error state has it, changes with the angles.
    fn turn_by_angles(&self) -> Matrix3<f64> {
        self.to_ned.raw().to_rotation_matrix().matrix().transpose() * self.ned_turn_by_angles()
    }

    /// How the angles change with a small rotation along the axes of the Earth: the inverse of
    /// [`turn_by_angles`](Self::turn_by_angles), written out.
    fn angles_by_turn(&self) -> Matrix3<f64> {
        let (sin_pitch, cos_pitch) = libm::sincos(self.angles.y);
        let (sin_heading, cos_heading) = libm::sincos(self.angles.z);
        let by_ned_turn = Matrix3::new(
            cos_heading / cos_pitch,
            sin_heading / cos_pitch,
            0.0,
            -sin_heading,
            cos_heading,
            0.0,
            cos_heading * sin_pitch / cos_pitch,
            sin_heading * sin_pitch / cos_pitch,
            1.0,
        );
        by_ned_turn * self.to_ned.raw().to_rotation_matrix().matrix()
    }
}

/// The filter inside that believes `mean` with `covariance`.
fn believing<T: RealField + Copy, const E: usize, const N: usize>(
    mean: NavState<T, E, N>,
    covariance: Dense<T, Const<N>>,
) -> Result<Inner<T, E, N>, FilterError> {
    KalmanFilter::new(mean, covariance)
}

/// Writes `covariance` in other coordinates of the attitude, which change by `jacobian` with the ones it is in.
fn change_coordinates<T: RealField + Copy, const N: usize>(
    covariance: &mut Dense<T, Const<N>>,
    jacobian: &Matrix3<f64>,
) -> Result<(), FilterError> {
    Covariance::<T, Const<N>>::propagate(covariance, &widened(jacobian), &SMatrix::<T, N, N>::zeros())
}

/// The identity of the whole state with `of_attitude` where the attitude is.
fn widened<T: RealField + Copy, const N: usize>(of_attitude: &Matrix3<f64>) -> SMatrix<T, N, N> {
    let mut whole = SMatrix::<T, N, N>::identity();
    whole
        .fixed_view_mut::<3, 3>(ATTITUDE, ATTITUDE)
        .copy_from(&of_attitude.map(narrow));
    whole
}

#[cfg(test)]
mod tests;
