//! What a filter predicts a barometer to measure: a height, off by a bias.
//!
//! [`pressure_height`](crate::pressure_height) turns the pressure into the height at which a standard day has it.
//! The air is never quite that of a standard day, and the standard counts from the level of the sea instead of
//! the ellipsoid. So this height is off from the true one by the weather and by the geoid, **together up to a
//! hundred metres or more**. The error changes slowly. The filter estimates it as an extra state of its
//! [`NavState`], and GNSS shows it how large the error is. What a barometer adds is how the height changes between
//! the fixes, with much less noise than theirs.
//!
//! A change of height is off too if the air is warmer or colder than on a standard day: by 3.5 % for 10 degrees,
//! so by 3.5 m over a climb of 100 m. For the filter that is a change of the bias.
//!
//! The measurement is a bare number of metres, and its noise is in m^2, because `estimate` calculates with plain
//! numbers.

use estimate::FilterError;
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Matrix1, RealField, SMatrix, Vector1, Vector3};
use uom::si::acceleration;
use uom::si::f64::{Acceleration, Length, Pressure};

use crate::error::check_more_than_zero;
use crate::state::{Groups, narrow};
use crate::{Geodetic, NavError, NavState, standard_atmosphere};

/// Predicts the height that a barometer gives: that of the vehicle, plus the bias.
///
/// [`NavState::baro_bias`] is the bias. A state without it has none, and then the height is taken as it is.
///
/// If the position has no latitude, being within 50 km of the Earth's centre or not finite, the prediction is NaN
/// and the Jacobian is an error, so the filter refuses the update.
///
/// # Examples
///
/// ```
/// use strapdown::estimate::covariance::Dense;
/// use strapdown::estimate::filter::Update;
/// use strapdown::estimate::gaussian::Ekf;
/// use strapdown::nalgebra::{SMatrix, Vector1};
/// use strapdown::uom::si::f64::{Angle, Length, Pressure};
/// use strapdown::uom::si::{angle, length, pressure};
/// use strapdown::{
///     BaroModel, BaroSample, Geodetic, LatitudeLongitude, NavState16, Rot, Vec3, pressure_height,
/// };
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(45.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let attitude = place.ned_to_ecef() * Rot::level_north();
/// let state: NavState16<f64> = NavState16::new(place.to_ecef(), Vec3::zeros(), attitude);
/// // The variance of everything is 1, but for the bias, which may be 100 m.
/// let mut covariance = SMatrix::<f64, 16, 16>::identity();
/// covariance[(15, 15)] = 100.0 * 100.0;
/// let mut filter = Ekf::new(state, Dense::new(covariance)?)?;
///
/// // On a standard day, this would be the pressure at 160 m.
/// let sample = BaroSample {
///     pressure: Pressure::new::<pressure::hectopascal>(994.17),
///     sigma: Pressure::new::<pressure::pascal>(2.0),
/// };
/// let height = pressure_height(sample.pressure)?;
/// let model = BaroModel::new(height, sample.sigma)?;
/// filter.update(&model, &Vector1::new(height.get::<length::meter>()))?;
///
/// use strapdown::estimate::filter::Filter;
/// let bias = filter.belief().mean().baro_bias();
/// assert!((bias.unwrap().get::<length::meter>() - 60.0).abs() < 0.1);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaroModel<T: RealField + Copy> {
    /// The variance of the measured height, in m^2.
    noise: T,
}

impl<T: RealField + Copy> BaroModel<T> {
    /// The model of a barometer that measured the pressure of `height`, with the standard deviation `sigma`.
    ///
    /// In metres, that deviation is larger the thinner the air: 1 Pa is 8 cm at the level of the sea and 14 cm at
    /// 5 km.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if one of the numbers is a NaN or an infinity. Returns
    /// [`NavError::Invalid`] if `height` is below -1 km or above 20 km, and if `sigma` is not more than zero.
    pub fn new(height: Length, sigma: Pressure) -> Result<Self, NavError> {
        check_more_than_zero(sigma.value, "barometer sigma")?;
        let deviation = height_deviation(height, sigma)?;
        Ok(Self {
            noise: narrow(deviation.value * deviation.value),
        })
    }
}

/// How far a height is off if the pressure there is off by `sigma`.
pub(crate) fn height_deviation(height: Length, sigma: Pressure) -> Result<Length, NavError> {
    // The pressure falls by the weight of the air on the way up. Gravity is 0.6 % less than this at 20 km.
    let weight = standard_atmosphere(height)?.density * Acceleration::new::<acceleration::standard_gravity>(1.0);
    Ok(sigma / weight)
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u16> MeasurementModel<NavState<T, E, N, B>>
    for BaroModel<T>
{
    type Z = Vector1<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u16> GaussianMeasurement<NavState<T, E, N, B>>
    for BaroModel<T>
{
    fn observe(&self, state: &NavState<T, E, N, B>) -> Vector1<T> {
        let bias = state.baro_bias().unwrap_or_default();
        let height = Geodetic::from_ecef(&state.position).map_or(f64::NAN, |place| (place.height() + bias).value);
        Vector1::new(narrow(height))
    }

    fn measurement_noise(&self, _: &NavState<T, E, N, B>) -> Matrix1<T> {
        Matrix1::new(self.noise)
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u16> LinearizeMeasurement<NavState<T, E, N, B>>
    for BaroModel<T>
{
    fn observation_jacobian(&self, state: &NavState<T, E, N, B>) -> Result<SMatrix<T, 1, N>, FilterError> {
        let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
        let place = Geodetic::from_ecef(&state.position).map_err(|_| FilterError::NonFinite)?;
        let down = place.ned_to_ecef().raw() * Vector3::z_axis();
        let mut jacobian = SMatrix::<f64, 1, N>::zeros();
        jacobian.fixed_view_mut::<1, 3>(0, 0).copy_from(&-down.transpose());
        if let Some(start) = Groups::chosen::<N, B>().baro {
            jacobian.fixed_view_mut::<1, 1>(0, start).fill(1.0);
        }
        Ok(jacobian.map(narrow))
    }
}

#[cfg(test)]
mod tests {
    use estimate::FilterError;
    use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
    use nalgebra::Vector1;
    use uom::si::f64::{Length, Pressure};
    use uom::si::{length, pressure};

    use super::BaroModel;
    use crate::process::{assert_jacobian_matches, sample_state};
    use crate::{Geodetic, NavError, NavState15, NavState16, NavState39, Vec3, pressure_height, standard_atmosphere};

    fn meters(number: f64) -> Length {
        Length::new::<length::meter>(number)
    }

    fn pascals(number: f64) -> Pressure {
        Pressure::new::<pressure::pascal>(number)
    }

    fn model<T: nalgebra::RealField + Copy>() -> BaroModel<T> {
        BaroModel::new(meters(100.0), pascals(2.0)).unwrap()
    }

    #[test]
    fn the_jacobian_matches_differences() {
        assert_jacobian_matches!("barometer", &model());
    }

    #[test]
    fn the_prediction_is_the_height_and_the_bias() {
        // The sample state is 100 m above the ellipsoid, and the bias of the barometer 3 m.
        let state = sample_state();
        assert!((model::<f64>().observe(&state).x - 103.0).abs() < 1e-6);
        assert_eq!(state.baro_bias(), Some(meters(3.0)));
        let without_bias: NavState15<f64> = NavState15::new(state.position, state.velocity, state.attitude);
        assert!((model::<f64>().observe(&without_bias).x - 100.0).abs() < 1e-6);
        assert_eq!(without_bias.baro_bias(), None);
        // A height keeps a hundredth of a millimetre in single precision here.
        assert!((model::<f32>().observe(&state.cast()).x - 103.0).abs() < 1e-5);
    }

    #[test]
    fn the_deviation_is_that_of_the_height_that_the_pressure_gives() {
        for height in [-900.0, 0.0, 100.0, 5_000.0, 15_000.0, 19_900.0] {
            let pressure = standard_atmosphere(meters(height)).unwrap().pressure;
            let (lower, upper) = (pressure + pascals(1.0), pressure - pascals(1.0));
            let expected = (pressure_height(upper).unwrap() - pressure_height(lower).unwrap()) / 2.0;
            let model: BaroModel<f64> = BaroModel::new(meters(height), pascals(1.0)).unwrap();
            let deviation = model.measurement_noise(&sample_state()).x.sqrt();
            // Gravity gets weaker further up, by 0.6 % at 20 km. The model leaves that out.
            assert!(
                (deviation / expected.value - 1.0).abs() < 0.007,
                "{deviation} m at {height} m"
            );
        }
    }

    #[test]
    fn a_state_without_a_latitude_has_no_height() {
        let mut state = sample_state();
        state.position = Vec3::zeros();
        assert!(Geodetic::from_ecef(&state.position).is_err());
        assert!(model::<f64>().observe(&state).x.is_nan());
        let jacobian = LinearizeMeasurement::<NavState39<f64>>::observation_jacobian(&model::<f64>(), &state);
        assert_eq!(jacobian, Err(FilterError::NonFinite));
    }

    #[test]
    fn numbers_that_cannot_be_used_are_refused() {
        let refusal = |height, sigma| BaroModel::<f64>::new(meters(height), pascals(sigma)).err();
        let what = "barometer sigma";
        for sigma in [0.0, -1.0] {
            assert_eq!(refusal(100.0, sigma), Some(NavError::Invalid { what }));
        }
        for sigma in [f64::NAN, f64::INFINITY] {
            assert_eq!(refusal(100.0, sigma), Some(NavError::NonFinite { what }));
        }
        let what = "height in the standard atmosphere";
        assert_eq!(refusal(20_001.0, 1.0), Some(NavError::Invalid { what }));
        assert_eq!(refusal(f64::NAN, 1.0), Some(NavError::NonFinite { what }));
    }

    #[test]
    fn it_measures_one_number() {
        fn check<M: MeasurementModel<NavState16<f32>, Z = Vector1<f32>>>() {}
        check::<BaroModel<f32>>();
    }
}
