//! How fast the vehicle moves along one of its own axes, over the ground or through the water: what wheels, visual odometry
//! or the log of a boat measure.

use estimate::FilterError;
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Matrix1, RealField, SMatrix, Vector1, Vector3};
use uom::si::f64::Velocity;

use crate::error::check_more_than_zero;
use crate::process::attitude_matrix;
use crate::state::{Groups, narrow};
use crate::{Geodetic, NavError, NavState};

/// Predicts how fast the vehicle moves over the ground along one of its own axes, in m/s: forward or to the right.
///
/// The speed is that of the point that the state describes. An [`Ins`](crate::Ins) and a
/// [`LocalNavigator`](crate::LocalNavigator) make one of these for each speed of an [`OdometrySample`](crate::OdometrySample).
///
/// A state with the [scale error of the odometer](NavState::odometer_scale) has the speed that much larger. A speed
/// [through the water](Self::through_the_water) has the [current](NavState::water_current) taken off instead.
///
/// # Examples
///
/// A vehicle whose wheels can't slide sideways moves 0 m/s to the right, and that corrects a velocity that says
/// otherwise:
///
/// ```
/// use strapdown::estimate::covariance::Dense;
/// use strapdown::estimate::filter::{Filter, Update};
/// use strapdown::estimate::gaussian::Ekf;
/// use strapdown::nalgebra::{SMatrix, Vector1};
/// use strapdown::uom::si::f64::{Angle, Length, Velocity};
/// use strapdown::uom::si::{angle, length, velocity};
/// use strapdown::{BodySpeedModel, Geodetic, LatitudeLongitude, NavState9, Rot, Vec3};
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(45.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// // It points north, and the filter takes it to move north with 5 m/s and east with 1 m/s.
/// let to_ecef = place.ned_to_ecef();
/// let velocity = to_ecef * Vec3::north_east_down::<velocity::meter_per_second>(5.0, 1.0, 0.0);
/// let state: NavState9<f64> = NavState9::new(place.to_ecef(), velocity, to_ecef * Rot::level_north());
/// let covariance = SMatrix::<f64, 9, 9>::from_diagonal_element(1e-6).map_with_location(|row, column, small| {
///     if row == column && (3..6).contains(&row) { 1.0 } else if row == column { small } else { 0.0 }
/// });
/// let mut filter = Ekf::new(state, Dense::new(covariance)?)?;
///
/// let model = BodySpeedModel::to_the_right(Velocity::new::<velocity::meter_per_second>(0.01))?;
/// filter.update(&model, &Vector1::new(0.0))?;
///
/// let state = filter.belief().mean();
/// let along_the_body = (state.attitude.inverse() * state.velocity).get::<velocity::meter_per_second>();
/// assert!((along_the_body.x - 5.0).abs() < 1e-3 && along_the_body.y.abs() < 1e-3);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BodySpeedModel<T: RealField + Copy> {
    /// Which of the body's axes: 0 is forward and 1 is to the right.
    axis: usize,
    /// Whether the speed is that through the water, and not that over the ground.
    through_the_water: bool,
    /// The variance of the measured speed, in (m/s)^2.
    noise: T,
}

impl<T: RealField + Copy> BodySpeedModel<T> {
    /// The model of a speed along the body's forward axis, with this standard deviation.
    ///
    /// # Errors
    ///
    /// [`NavError::Invalid`] if `sigma` is not more than zero, and [`NavError::NonFinite`] if it is not finite.
    pub fn forward(sigma: Velocity) -> Result<Self, NavError> {
        Self::along(0, sigma)
    }

    /// The model of a speed along the body's right axis, with this standard deviation.
    ///
    /// # Errors
    ///
    /// [`NavError::Invalid`] if `sigma` is not more than zero, and [`NavError::NonFinite`] if it is not finite.
    pub fn to_the_right(sigma: Velocity) -> Result<Self, NavError> {
        Self::along(1, sigma)
    }

    /// The same for a speed through the water. A state without the [current](NavState::water_current) has none, and then the
    /// water stands still over the ground. If the state has it and its position has no latitude, being within 50 km of the
    /// Earth's centre or not finite, the Jacobian is an error, so the filter refuses the update.
    #[must_use]
    pub const fn through_the_water(self) -> Self {
        Self {
            through_the_water: true,
            ..self
        }
    }

    fn along(axis: usize, sigma: Velocity) -> Result<Self, NavError> {
        check_more_than_zero(sigma.value, "odometry sigma")?;
        Ok(Self {
            axis,
            through_the_water: false,
            noise: narrow(sigma.value * sigma.value),
        })
    }

    fn seen<const E: usize, const N: usize, const B: u32>(&self, state: &NavState<T, E, N, B>) -> Option<Seen> {
        if self.through_the_water {
            Seen::through_the_water(state)
        } else {
            Some(Seen::over_the_ground(state))
        }
    }

    /// The axis of the body along the Earth-fixed axes.
    fn axis_of<const E: usize, const N: usize, const B: u32>(&self, state: &NavState<T, E, N, B>) -> Vector3<f64> {
        attitude_matrix(state).column(self.axis).into_owned()
    }
}

/// How the vehicle moves against what a sensor looks at, along the Earth-fixed axes, and what the sensor makes of it.
struct Seen {
    velocity: Vector3<f64>,
    /// The factor by which the sensor reads too much.
    scale: f64,
}

impl Seen {
    fn over_the_ground<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        state: &NavState<T, E, N, B>,
    ) -> Self {
        Self {
            velocity: *state.velocity.si(),
            scale: 1.0 + state.odometer_scale().unwrap_or(0.0),
        }
    }

    /// `None` where the current has no direction, because there is no north.
    fn through_the_water<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        state: &NavState<T, E, N, B>,
    ) -> Option<Self> {
        let velocity = match state.water_current() {
            Some(current) => state.velocity - Geodetic::from_ecef(&state.position).ok()?.ned_to_ecef() * current,
            None => state.velocity,
        };
        Some(Self {
            velocity: *velocity.si(),
            scale: 1.0,
        })
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> MeasurementModel<NavState<T, E, N, B>>
    for BodySpeedModel<T>
{
    type Z = Vector1<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> GaussianMeasurement<NavState<T, E, N, B>>
    for BodySpeedModel<T>
{
    fn observe(&self, state: &NavState<T, E, N, B>) -> Vector1<T> {
        let speed = |seen: Seen| seen.scale * self.axis_of(state).dot(&seen.velocity);
        Vector1::new(narrow(self.seen(state).map_or(f64::NAN, speed)))
    }

    fn measurement_noise(&self, _: &NavState<T, E, N, B>) -> Matrix1<T> {
        Matrix1::new(self.noise)
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> LinearizeMeasurement<NavState<T, E, N, B>>
    for BodySpeedModel<T>
{
    fn observation_jacobian(&self, state: &NavState<T, E, N, B>) -> Result<SMatrix<T, 1, N>, FilterError> {
        let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
        let axis = self.axis_of(state);
        let seen = self.seen(state).ok_or(FilterError::NonFinite)?;
        // An error `psi` of the attitude turns `axis` into `axis + psi x axis`.
        let by_attitude = axis.cross(&seen.velocity) * seen.scale;
        let mut jacobian = SMatrix::<f64, 1, N>::zeros();
        jacobian
            .fixed_view_mut::<1, 3>(0, 3)
            .copy_from(&(axis * seen.scale).transpose());
        jacobian
            .fixed_view_mut::<1, 3>(0, 6)
            .copy_from(&by_attitude.transpose());
        let groups = Groups::chosen::<N, B>();
        if let Some(start) = groups.odometer_scale.filter(|_| !self.through_the_water) {
            jacobian.fixed_view_mut::<1, 1>(0, start).fill(axis.dot(&seen.velocity));
        }
        if let Some(start) = groups.water_current.filter(|_| self.through_the_water) {
            // Its change with the position is left out, as that of the wind is.
            let place = Geodetic::from_ecef(&state.position).map_err(|_| FilterError::NonFinite)?;
            let by_current = place.ned_to_ecef().raw().inverse() * -axis;
            jacobian
                .fixed_view_mut::<1, 2>(0, start)
                .copy_from(&by_current.xy().transpose());
        }
        Ok(jacobian.map(narrow))
    }
}

#[cfg(test)]
mod tests {
    use estimate::model::GaussianMeasurement;
    use uom::si::f64::Velocity;
    use uom::si::velocity;

    use super::BodySpeedModel;
    use crate::process::{assert_jacobian_matches, sample_state};
    use crate::{Geodetic, NavError, NavState, Vec3, blocks};

    fn meters_per_second(number: f64) -> Velocity {
        Velocity::new::<velocity::meter_per_second>(number)
    }

    #[test]
    fn the_jacobians_match_differences() {
        assert_jacobian_matches!("forward", &BodySpeedModel::forward(meters_per_second(0.1)).unwrap());
        assert_jacobian_matches!("right", &BodySpeedModel::to_the_right(meters_per_second(0.1)).unwrap());
        for model in [BodySpeedModel::forward, BodySpeedModel::to_the_right] {
            let model = model(meters_per_second(0.1)).unwrap().through_the_water();
            assert_jacobian_matches!("through the water", &model);
        }
    }

    #[test]
    fn each_measures_along_its_axis() {
        let mut state = sample_state();
        state.velocity = state.attitude * Vec3::forward_right_down::<velocity::meter_per_second>(4.0, -0.5, 2.0);
        let forward = BodySpeedModel::<f64>::forward(meters_per_second(0.1)).unwrap();
        let right = BodySpeedModel::<f64>::to_the_right(meters_per_second(0.2)).unwrap();
        assert!((forward.observe(&state).x - 4.0).abs() < 1e-9);
        assert!((right.observe(&state).x + 0.5).abs() < 1e-9);
        assert!((right.measurement_noise(&state).x - 0.04).abs() < 1e-12);
    }

    #[test]
    fn an_odometer_with_a_scale_error_reads_that_much_more() {
        type State = NavState<f64, 1, 10, { blocks::ODOMETER_SCALE }>;
        let sample = sample_state();
        let state = State::new(sample.position, sample.velocity, sample.attitude);
        let model = BodySpeedModel::<f64>::forward(meters_per_second(0.1)).unwrap();
        let (exact, off) = (
            model.observe(&state).x,
            model.observe(&state.with_odometer_scale(0.05)).x,
        );
        assert!((off - 1.05 * exact).abs() < 1e-12 && exact.abs() > 1.0);
    }

    #[test]
    fn a_speed_through_the_water_leaves_out_the_current_and_the_scale_of_wheels() {
        type State = NavState<f64, 3, 12, { blocks::ODOMETER_SCALE | blocks::WATER_CURRENT }>;
        let sample = sample_state();
        let to_ecef = Geodetic::from_ecef(&sample.position).unwrap().ned_to_ecef();
        let current = Vec3::north_east_down::<velocity::meter_per_second>(1.2, -0.7, 0.0);
        let through = Vec3::forward_right_down::<velocity::meter_per_second>(3.0, 0.2, 0.0);
        let velocity = to_ecef * current + sample.attitude * through;
        let state = State::new(sample.position, velocity, sample.attitude)
            .with_water_current(current)
            .with_odometer_scale(0.5);
        let forward = BodySpeedModel::<f64>::forward(meters_per_second(0.1)).unwrap();
        let right = BodySpeedModel::<f64>::to_the_right(meters_per_second(0.1)).unwrap();
        assert!((forward.through_the_water().observe(&state).x - 3.0).abs() < 1e-9);
        assert!((right.through_the_water().observe(&state).x - 0.2).abs() < 1e-9);
        // Without states for the current, the water stands still over the ground.
        let without = NavState::<f64, 0, 9, { blocks::NONE }>::new(state.position, state.velocity, state.attitude);
        assert_eq!(forward.through_the_water().observe(&without), forward.observe(&without));
    }

    #[test]
    fn a_deviation_must_be_more_than_zero() {
        for sigma in [0.0, -1.0] {
            let refused = BodySpeedModel::<f64>::forward(meters_per_second(sigma));
            assert!(matches!(refused, Err(NavError::Invalid { .. })), "{refused:?}");
        }
        let refused = BodySpeedModel::<f64>::to_the_right(meters_per_second(f64::NAN));
        assert!(matches!(refused, Err(NavError::NonFinite { .. })), "{refused:?}");
    }
}
