//! GNSS fixes, and what a filter predicts each part of one to be.
//!
//! A fix is of the receiver's antenna, which sits at a lever arm from the point the navigation
//! state describes. Each part of a fix has its own `estimate` measurement model, so that its
//! normalised innovation squared has as many degrees of freedom as the part has numbers:
//! [`PositionModel`] three, [`VelocityModel`] three and [`GroundVelocityModel`] two. Phones
//! report speed and bearing but no vertical speed, and so give only the last kind of velocity.
//!
//! The models' Jacobians are with respect to the error state of [`NavState`].

use core::marker::PhantomData;

use estimate::FilterError;
use estimate::manifold::{Manifold, Tangent};
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Const, Matrix2, Matrix3, RealField, SMatrix, Vector2, Vector3};

use crate::process::attitude_matrix;
use crate::state::{narrow, wide};
use crate::{AngularRate, Body, Ecef, Geodetic, LinearVelocity, NavError, NavState, Position, Vec3, earth_rate};

/// What a GNSS receiver reports at one time.
///
/// Its covariances must be symmetric, within rounding, and positive definite. An
/// [`Ins`](crate::Ins) refuses a fix with any other.
///
/// A covariance that was calculated in `f32` can be further from symmetric than rounding in `f64`
/// allows. Average it with its transpose first.
///
/// # Examples
///
/// ```
/// use strapdown::nalgebra::Matrix3;
///
/// // From a receiver that calculates in `f32`, whose two halves differ a little.
/// let reported = Matrix3::<f32>::new(4.0, 1.000_01, 0.0, 1.0, 4.0, 0.0, 0.0, 0.0, 9.0).cast::<f64>();
/// let matrix = (reported + reported.transpose()) / 2.0;
/// assert!(matrix == matrix.transpose());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GnssFix {
    /// The antenna's position.
    pub position: Vec3<Ecef, Position>,
    /// The covariance of the position, in m^2, along north, east and down at the fix.
    pub position_covariance: Matrix3<f64>,
    /// The antenna's velocity, if the receiver reports one.
    pub velocity: FixVelocity,
}

impl GnssFix {
    /// Checks that the fix has finite numbers, covariances that can be one, and a latitude.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        let (velocity_finite, velocity_possible) = match &self.velocity {
            FixVelocity::None => (true, true),
            FixVelocity::Ground { north_east, covariance } => (
                is_finite(north_east) && is_finite(covariance),
                is_covariance(covariance),
            ),
            FixVelocity::Full { velocity, covariance } => (
                is_finite(velocity.si()) && is_finite(covariance),
                is_covariance(covariance),
            ),
        };
        if !(velocity_finite && is_finite(self.position.si()) && is_finite(&self.position_covariance)) {
            return Err(NavError::NonFinite { what: "gnss" });
        }
        if !(velocity_possible && is_covariance(&self.position_covariance)) {
            return Err(NavError::Invalid {
                what: "gnss covariance",
            });
        }
        Geodetic::from_ecef(&self.position).map(|_| ())
    }
}

/// The velocity part of a [`GnssFix`]: the antenna's velocity relative to the Earth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FixVelocity {
    /// The receiver reports no velocity.
    None,
    /// Speed over the ground only, as from a speed and a bearing.
    Ground {
        /// The velocity to the north and to the east, in m/s.
        north_east: Vector2<f64>,
        /// The covariance of the velocity, in (m/s)^2, along north and east.
        covariance: Matrix2<f64>,
    },
    /// All three components.
    Full {
        /// The velocity.
        velocity: Vec3<Ecef, LinearVelocity>,
        /// The covariance of the velocity, in (m/s)^2, along north, east and down at the fix.
        covariance: Matrix3<f64>,
    },
}

/// A measured position: what [`PositionModel`] predicts.
///
/// The position stays in `f64` and the error is in the filter's scalar type `T`, so that an
/// `f32` filter subtracts the large coordinates before it rounds.
///
/// # Examples
///
/// ```
/// use strapdown::estimate::manifold::Manifold;
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
/// use strapdown::{EcefPoint, Geodetic, Vec3};
///
/// let place = Geodetic::new(
///     Angle::new::<angle::degree>(40.0),
///     Angle::new::<angle::degree>(-75.0),
///     Length::new::<length::meter>(100.0),
/// )?;
/// let here = place.to_ecef();
/// let first: EcefPoint<f32> = EcefPoint::new(here);
/// let second = EcefPoint::new(here + Vec3::new::<length::meter>(0.001, 0.0, 0.0));
/// assert!((second.boxminus(&first).x - 0.001).abs() < 1e-6);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EcefPoint<T: RealField + Copy> {
    /// The position.
    pub position: Vec3<Ecef, Position>,
    scalar: PhantomData<T>,
}

impl<T: RealField + Copy> EcefPoint<T> {
    /// The measurement that the position is `position`.
    pub const fn new(position: Vec3<Ecef, Position>) -> Self {
        Self {
            position,
            scalar: PhantomData,
        }
    }
}

impl<T: RealField + Copy> Manifold for EcefPoint<T> {
    type Scalar = T;
    type Dim = Const<3>;

    fn boxplus(&self, delta: &Tangent<Self>) -> Self {
        Self::new(self.position + Vec3::from_si(delta.map(wide)))
    }

    fn boxminus(&self, base: &Self) -> Tangent<Self> {
        (self.position - base.position).si().map(narrow)
    }
}

/// Predicts the position of a fix: that of the antenna.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositionModel<T: RealField + Copy> {
    /// From the point the state describes to the antenna, along the body axes.
    lever_arm: Vec3<Body, Position>,
    /// The covariance of the measured position, in m^2, along the Earth-fixed axes.
    noise: Matrix3<T>,
}

impl<T: RealField + Copy> PositionModel<T> {
    /// The model of the position of `fix`, from an antenna at `lever_arm`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if the fix's position holds a NaN or an infinity, and
    /// [`NavError::NearEarthCentre`] if it is within 50 km of the Earth's centre.
    pub fn new(fix: &GnssFix, lever_arm: Vec3<Body, Position>) -> Result<Self, NavError> {
        Ok(Self {
            lever_arm,
            noise: ned_covariance_in_ecef(&fix.position, &fix.position_covariance)?.map(narrow),
        })
    }
}

/// Predicts all three components of the antenna's velocity, along the Earth-fixed axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VelocityModel<T: RealField + Copy> {
    /// From the point the state describes to the antenna, along the body axes.
    lever_arm: Vec3<Body, Position>,
    /// What the gyroscope reads at the fix: relative to inertial space, with its bias.
    rate: Vec3<Body, AngularRate>,
    /// The covariance of the measured velocity, in (m/s)^2, along the Earth-fixed axes.
    noise: Matrix3<T>,
}

impl<T: RealField + Copy> VelocityModel<T> {
    /// The model of a [`FixVelocity::Full`] velocity with `covariance`, measured at
    /// `fix_position` by an antenna at `lever_arm` while the gyroscope reads `rate`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if `fix_position` holds a NaN or an infinity, and
    /// [`NavError::NearEarthCentre`] if it is within 50 km of the Earth's centre.
    pub fn new(
        fix_position: &Vec3<Ecef, Position>,
        covariance: &Matrix3<f64>,
        lever_arm: Vec3<Body, Position>,
        rate: Vec3<Body, AngularRate>,
    ) -> Result<Self, NavError> {
        Ok(Self {
            lever_arm,
            rate,
            noise: ned_covariance_in_ecef(fix_position, covariance)?.map(narrow),
        })
    }
}

/// Predicts the antenna's velocity to the north and to the east.
///
/// The axes are those at the antenna's predicted position. If that has no latitude, being within
/// 50 km of the Earth's centre or not finite, the prediction is NaN and the Jacobian is an error,
/// so the filter refuses the update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundVelocityModel<T: RealField + Copy> {
    /// From the point the state describes to the antenna, along the body axes.
    lever_arm: Vec3<Body, Position>,
    /// What the gyroscope reads at the fix: relative to inertial space, with its bias.
    rate: Vec3<Body, AngularRate>,
    /// The covariance of the measured velocity, in (m/s)^2, along north and east.
    noise: Matrix2<T>,
}

impl<T: RealField + Copy> GroundVelocityModel<T> {
    /// The model of a [`FixVelocity::Ground`] velocity with `covariance`, measured by an
    /// antenna at `lever_arm` while the gyroscope reads `rate`.
    pub fn new(covariance: &Matrix2<f64>, lever_arm: Vec3<Body, Position>, rate: Vec3<Body, AngularRate>) -> Self {
        Self {
            lever_arm,
            rate,
            noise: covariance.map(narrow),
        }
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> MeasurementModel<NavState<T, E, N>> for PositionModel<T> {
    type Z = EcefPoint<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize> GaussianMeasurement<NavState<T, E, N>> for PositionModel<T> {
    fn observe(&self, state: &NavState<T, E, N>) -> EcefPoint<T> {
        EcefPoint::new(antenna_position(state, self.lever_arm))
    }

    fn measurement_noise(&self, _: &NavState<T, E, N>) -> Matrix3<T> {
        self.noise
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> LinearizeMeasurement<NavState<T, E, N>> for PositionModel<T> {
    fn observation_jacobian(&self, state: &NavState<T, E, N>) -> Result<SMatrix<T, 3, N>, FilterError> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        let arm = state.attitude * self.lever_arm;
        let mut jacobian = SMatrix::<f64, 3, N>::zeros();
        jacobian.fixed_view_mut::<3, 3>(0, 0).fill_with_identity();
        jacobian
            .fixed_view_mut::<3, 3>(0, 6)
            .copy_from(&-arm.si().cross_matrix());
        Ok(jacobian.map(narrow))
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> MeasurementModel<NavState<T, E, N>> for VelocityModel<T> {
    type Z = Vector3<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize> GaussianMeasurement<NavState<T, E, N>> for VelocityModel<T> {
    fn observe(&self, state: &NavState<T, E, N>) -> Vector3<T> {
        antenna_velocity(state, self.lever_arm, self.rate).si().map(narrow)
    }

    fn measurement_noise(&self, _: &NavState<T, E, N>) -> Matrix3<T> {
        self.noise
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> LinearizeMeasurement<NavState<T, E, N>> for VelocityModel<T> {
    fn observation_jacobian(&self, state: &NavState<T, E, N>) -> Result<SMatrix<T, 3, N>, FilterError> {
        Ok(velocity_jacobian(state, self.lever_arm, self.rate).map(narrow))
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> MeasurementModel<NavState<T, E, N>>
    for GroundVelocityModel<T>
{
    type Z = Vector2<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize> GaussianMeasurement<NavState<T, E, N>>
    for GroundVelocityModel<T>
{
    fn observe(&self, state: &NavState<T, E, N>) -> Vector2<T> {
        north_east_rows(state, self.lever_arm).map_or_else(
            || Vector2::repeat(narrow(f64::NAN)),
            |rows| (rows * antenna_velocity(state, self.lever_arm, self.rate).si()).map(narrow),
        )
    }

    fn measurement_noise(&self, _: &NavState<T, E, N>) -> Matrix2<T> {
        self.noise
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> LinearizeMeasurement<NavState<T, E, N>>
    for GroundVelocityModel<T>
{
    fn observation_jacobian(&self, state: &NavState<T, E, N>) -> Result<SMatrix<T, 2, N>, FilterError> {
        // The dependence of the axes on position is left out. Moving north turns them by 1/R, about
        // 1 part in 6 million per metre. Moving east turns them by about tan(latitude)/R, which is
        // no more than that up to 45 degrees but grows without limit towards the poles.
        let rows = north_east_rows(state, self.lever_arm).ok_or(FilterError::NonFinite)?;
        Ok((rows * velocity_jacobian(state, self.lever_arm, self.rate)).map(narrow))
    }
}

/// `covariance`, given along north, east and down at `position`, along the Earth-fixed axes.
pub(crate) fn ned_covariance_in_ecef(
    position: &Vec3<Ecef, Position>,
    covariance: &Matrix3<f64>,
) -> Result<Matrix3<f64>, NavError> {
    let axes = Geodetic::from_ecef(position)?.ned_to_ecef();
    let rotation = axes.raw().to_rotation_matrix().into_inner();
    Ok(rotation * covariance * rotation.transpose())
}

/// The position of an antenna at `lever_arm`.
fn antenna_position<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    lever_arm: Vec3<Body, Position>,
) -> Vec3<Ecef, Position> {
    state.position + state.attitude * lever_arm
}

/// The velocity relative to the Earth of an antenna at `lever_arm`, while the gyroscope reads
/// `rate`. It is the velocity of the vehicle's reference point plus the cross product of the vehicle's
/// rate of turn relative to the Earth and the lever arm.
fn antenna_velocity<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    lever_arm: Vec3<Body, Position>,
    rate: Vec3<Body, AngularRate>,
) -> Vec3<Ecef, LinearVelocity> {
    // The gyroscope measures the turn relative to inertial space, which includes the Earth's.
    let turn_over_earth = body_rate(state, rate) - state.attitude.inverse() * earth_rate();
    state.velocity + state.attitude * turn_over_earth.cross(lever_arm)
}

/// The rate of turn relative to inertial space: `rate` with the gyroscope bias taken out.
fn body_rate<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    rate: Vec3<Body, AngularRate>,
) -> Vec3<Body, AngularRate> {
    rate - Vec3::from_si(state.gyro_bias.map(wide))
}

/// The derivative of [`antenna_velocity`] with respect to the error state.
fn velocity_jacobian<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    lever_arm: Vec3<Body, Position>,
    rate: Vec3<Body, AngularRate>,
) -> SMatrix<f64, 3, N> {
    let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
    let attitude = attitude_matrix(state);
    let arm = attitude * lever_arm.si();
    let swing = attitude * body_rate(state, rate).cross(lever_arm).si();
    let turn = earth_rate().si().cross_matrix() * arm.cross_matrix() - swing.cross_matrix();
    let mut jacobian = SMatrix::<f64, 3, N>::zeros();
    jacobian.fixed_view_mut::<3, 3>(0, 3).fill_with_identity();
    jacobian.fixed_view_mut::<3, 3>(0, 6).copy_from(&turn);
    jacobian
        .fixed_view_mut::<3, 3>(0, 12)
        .copy_from(&(attitude * lever_arm.si().cross_matrix()));
    jacobian
}

/// The matrix that takes an Earth-fixed velocity to its components north and east at the
/// antenna, or `None` if the antenna's position has no latitude.
fn north_east_rows<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    lever_arm: Vec3<Body, Position>,
) -> Option<SMatrix<f64, 2, 3>> {
    let antenna = Geodetic::from_ecef(&antenna_position(state, lever_arm)).ok()?;
    let to_ned = antenna.ned_to_ecef().inverse();
    let rotation = to_ned.raw().to_rotation_matrix().into_inner();
    Some(rotation.fixed_rows::<2>(0).into_owned())
}

/// Whether `matrix` holds no NaN and no infinity.
pub(crate) fn is_finite<const R: usize, const C: usize>(matrix: &SMatrix<f64, R, C>) -> bool {
    matrix.iter().all(|value| value.is_finite())
}

/// How far the two halves of a covariance may differ, as a correlation. Rounding to single precision
/// makes a tenth of that.
const LARGEST_ASYMMETRY: f64 = 1e-6;

/// Whether `matrix` can be a covariance: symmetric but for rounding, and positive definite.
fn is_covariance<const R: usize>(matrix: &SMatrix<f64, R, R>) -> bool {
    let variances = matrix.diagonal();
    let scales = variances * variances.transpose();
    let differences = matrix - matrix.transpose();
    let symmetric = differences
        .iter()
        .zip(&scales)
        .all(|(difference, scale)| difference * difference <= LARGEST_ASYMMETRY * LARGEST_ASYMMETRY * scale);
    symmetric && matrix.cholesky().is_some()
}

#[cfg(test)]
mod tests {
    use estimate::manifold::{Manifold, axioms};
    use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
    use nalgebra::{Matrix2, Matrix3, SMatrix, SVector, Vector2, Vector3};
    use uom::si::f64::{Angle, Length};
    use uom::si::{angle, angular_velocity, length, velocity};

    use super::{EcefPoint, FixVelocity, GnssFix, GroundVelocityModel, PositionModel, VelocityModel};
    use crate::process::sample_state;
    use crate::{
        AngularRate, Body, Geodetic, NavError, NavState, NavState15, NavState16, Position, Rot, Vec3, earth_rate,
    };

    fn place(latitude_degrees: f64, longitude_degrees: f64, height_meters: f64) -> Geodetic {
        Geodetic::new(
            Angle::new::<angle::degree>(latitude_degrees),
            Angle::new::<angle::degree>(longitude_degrees),
            Length::new::<length::meter>(height_meters),
        )
        .unwrap()
    }

    const LEVER_ARM: Vec3<Body, Position> = Vec3::from_si(Vector3::new(0.4, -0.2, -0.9));
    const RATE: Vec3<Body, AngularRate> = Vec3::from_si(Vector3::new(0.5, -1.0, 0.7));

    /// A fix at latitude and longitude zero, where north is +z, east is +y and down is -x, with
    /// a different variance along each of north, east and down.
    fn fix_at_origin() -> GnssFix {
        GnssFix {
            position: place(0.0, 0.0, 0.0).to_ecef(),
            position_covariance: Matrix3::from_diagonal(&Vector3::new(1.0, 4.0, 9.0)),
            velocity: FixVelocity::None,
        }
    }

    /// The measurement Jacobian by central differences through `boxplus` and `boxminus`.
    fn differences<M, const R: usize>(model: &M) -> SMatrix<f64, R, 16>
    where
        M: GaussianMeasurement<NavState16<f64>>,
        M::Z: Manifold<Scalar = f64, Dim = nalgebra::Const<R>>,
    {
        let mut jacobian = SMatrix::<f64, R, 16>::zeros();
        for (index, mut column) in jacobian.column_iter_mut().enumerate() {
            let size = match index {
                0..3 => 10.0,
                3..6 => 0.01,
                _ => 1e-4,
            };
            let mut step = SVector::<f64, 16>::zeros();
            step[index] = size;
            let forward = model.observe(&sample_state().boxplus(&step));
            let backward = model.observe(&sample_state().boxplus(&-step));
            column.copy_from(&(forward.boxminus(&backward) / (2.0 * size)));
        }
        jacobian
    }

    fn assert_jacobian_matches<M, const R: usize>(name: &str, model: &M)
    where
        M: LinearizeMeasurement<NavState16<f64>>,
        M::Z: Manifold<Scalar = f64, Dim = nalgebra::Const<R>>,
    {
        let analytic = model.observation_jacobian(&sample_state()).unwrap();
        let error = (analytic - differences::<M, R>(model)).amax();
        assert!(error < 1e-5, "{name}: largest difference {error:e}");
    }

    #[test]
    fn measurement_jacobians_match_differences() {
        let position: PositionModel<f64> = PositionModel::new(&fix_at_origin(), LEVER_ARM).unwrap();
        assert_jacobian_matches("position", &position);
        let velocity: VelocityModel<f64> =
            VelocityModel::new(&fix_at_origin().position, &Matrix3::identity(), LEVER_ARM, RATE).unwrap();
        assert_jacobian_matches("velocity", &velocity);
        // This one's largest difference, 7e-6, is close to the limit. The Jacobian leaves out how the
        // axes depend on position, on purpose, and what that misses grows with speed: a faster
        // sample state would exceed the limit without a bug.
        let ground: GroundVelocityModel<f64> = GroundVelocityModel::new(&Matrix2::identity(), LEVER_ARM, RATE);
        assert_jacobian_matches("ground velocity", &ground);
    }

    /// A level vehicle heading north at latitude and longitude zero, moving at 1 m/s north,
    /// 2 m/s east and 3 m/s down.
    fn level_northbound() -> NavState15<f64> {
        let origin = place(0.0, 0.0, 0.0);
        NavState {
            position: origin.to_ecef(),
            velocity: Vec3::new::<velocity::meter_per_second>(-3.0, 2.0, 1.0),
            attitude: Rot::from_raw(*origin.ned_to_ecef().raw()),
            accel_bias: Vector3::zeros(),
            gyro_bias: Vector3::new(0.0, 0.0, 0.5),
            extra: SVector::zeros(),
        }
    }

    #[test]
    fn predictions_are_at_the_antenna() {
        let state = level_northbound();
        // An antenna 2 m ahead: 2 m north of the vehicle.
        let ahead = Vec3::new::<length::meter>(2.0, 0.0, 0.0);
        let position: PositionModel<f64> = PositionModel::new(&fix_at_origin(), ahead).unwrap();
        let expected = state.position + Vec3::new::<length::meter>(0.0, 0.0, 2.0);
        assert!(
            (position.observe(&state).position - expected)
                .norm()
                .get::<length::meter>()
                < 1e-8
        );
        // The gyroscope reads a turn to the right of 1.5 rad/s, of which 0.5 is bias, so the
        // antenna moves 2 m/s further east. The Earth's own rate is not a turn over the ground,
        // and is taken out: at the equator it is about the north axis, so it does not act on an
        // antenna to the north.
        let rate = Vec3::new::<angular_velocity::radian_per_second>(0.0, 0.0, 1.5);
        let velocity: VelocityModel<f64> =
            VelocityModel::new(&fix_at_origin().position, &Matrix3::identity(), ahead, rate).unwrap();
        assert!((velocity.observe(&state) - Vector3::new(-3.0, 4.0, 1.0)).norm() < 1e-9);
        let ground: GroundVelocityModel<f64> = GroundVelocityModel::new(&Matrix2::identity(), ahead, rate);
        // The axes at the antenna are 3e-7 rad from those at the vehicle, which turns up to 1e-6
        // m/s of the velocity downwards into north.
        assert!((ground.observe(&state) - Vector2::new(1.0, 4.0)).norm() < 2e-6);
    }

    #[test]
    fn the_earth_rate_is_taken_out_of_the_gyroscope_reading() {
        let state = NavState {
            velocity: Vec3::zeros(),
            gyro_bias: Vector3::zeros(),
            ..level_northbound()
        };
        // A gyroscope that reads only the Earth's rate: the vehicle is not turning over the
        // ground, so the antenna does not move.
        let rate = state.attitude.inverse() * earth_rate();
        let model: VelocityModel<f64> = VelocityModel::new(
            &fix_at_origin().position,
            &Matrix3::identity(),
            Vec3::new::<length::meter>(0.0, 1000.0, 0.0),
            rate,
        )
        .unwrap();
        assert!(model.observe(&state).norm() < 1e-12);
    }

    #[test]
    fn receiver_covariances_are_turned_into_the_earth_fixed_axes() {
        // At longitude 90 degrees east on the equator, north is +z, east is -x and down is -y.
        // Unlike at longitude zero, turning the covariance the wrong way round gives another
        // answer here: diag(9, 1, 4).
        let fix = GnssFix {
            position: place(0.0, 90.0, 0.0).to_ecef(),
            ..fix_at_origin()
        };
        let expected = Matrix3::from_diagonal(&Vector3::new(4.0, 9.0, 1.0));
        let state = level_northbound();
        let position: PositionModel<f64> = PositionModel::new(&fix, LEVER_ARM).unwrap();
        assert!((position.measurement_noise(&state) - expected).amax() < 1e-12);
        let velocity: VelocityModel<f64> =
            VelocityModel::new(&fix.position, &fix.position_covariance, LEVER_ARM, RATE).unwrap();
        assert!((velocity.measurement_noise(&state) - expected).amax() < 1e-12);
        let covariance = Matrix2::new(1.0, 0.5, 0.5, 4.0);
        let ground: GroundVelocityModel<f64> = GroundVelocityModel::new(&covariance, LEVER_ARM, RATE);
        assert_eq!(ground.measurement_noise(&state), covariance);
    }

    #[test]
    fn a_fix_without_a_latitude_is_refused() {
        let centre = GnssFix {
            position: Vec3::zeros(),
            ..fix_at_origin()
        };
        assert_eq!(
            PositionModel::<f64>::new(&centre, LEVER_ARM),
            Err(NavError::NearEarthCentre)
        );
        let lost = Vec3::new::<length::meter>(f64::NAN, 0.0, 0.0);
        assert_eq!(
            VelocityModel::<f64>::new(&lost, &Matrix3::identity(), LEVER_ARM, RATE),
            Err(NavError::NonFinite { what: "position" })
        );
    }

    #[test]
    fn a_ground_velocity_cannot_be_predicted_at_the_earths_centre() {
        let state = NavState {
            position: Vec3::zeros(),
            ..level_northbound()
        };
        let model: GroundVelocityModel<f64> = GroundVelocityModel::new(&Matrix2::identity(), Vec3::zeros(), RATE);
        assert!(model.observe(&state).iter().all(|value| value.is_nan()));
        assert_eq!(
            model.observation_jacobian(&state),
            Err(estimate::FilterError::NonFinite)
        );
    }

    #[test]
    fn f32_position_measurement_keeps_millimetres() {
        let start = place(45.0, -75.0, 100.0).to_ecef();
        let base: EcefPoint<f32> = EcefPoint::new(start);
        let moved: EcefPoint<f32> = EcefPoint::new(start + Vec3::new::<length::meter>(0.001, 0.0, 0.0));
        let innovation = moved.boxminus(&base);
        let error = (innovation.map(f64::from) - Vector3::new(0.001, 0.0, 0.0)).amax();
        assert!(error < 1e-6, "lost {error:e} m");
    }

    #[test]
    fn measured_positions_satisfy_the_manifold_axioms() {
        let base: EcefPoint<f64> = EcefPoint::new(place(45.0, -75.0, 100.0).to_ecef());
        let target = EcefPoint::new(base.position + Vec3::new::<length::meter>(10.0, -20.0, 30.0));
        axioms::check(&base, &target, &Vector3::new(0.1, 0.2, -0.3), 1e-8).unwrap();
    }

    #[test]
    fn each_model_measures_what_its_type_says() {
        fn check<M: MeasurementModel<NavState15<f32>, Z = Z>, Z>() {}
        check::<PositionModel<f32>, EcefPoint<f32>>();
        check::<VelocityModel<f32>, Vector3<f32>>();
        check::<GroundVelocityModel<f32>, Vector2<f32>>();
    }
}
