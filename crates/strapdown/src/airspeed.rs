//! What a filter predicts an airspeed sensor to measure, and that an aircraft flies the way its nose points.
//!
//! An airspeed sensor measures how fast the vehicle moves through the air. The air moves too, so this says something of the
//! velocity over the ground only if the wind is known. The filter estimates it, in two [extra states](NavState#extra-states):
//! while there is GNSS, the airspeed shows the wind, and without GNSS the wind and the airspeed keep the velocity.
//!
//! - [`AirspeedModel`] says how fast the vehicle moves through the air. It doesn't say in which direction.
//! - [`SideslipModel`] says that the air comes from ahead and not from the side. **Only an aircraft that flies on its wings
//!   does that.** A multirotor doesn't, and for it this is wrong.
//!
//! The wind is along the ground. Rising and sinking air passes for an error of the airspeed.
//!
//! An unscented filter tries out winds as far away as 4.6 deviations. At the start that is 46 m/s, faster than a small
//! vehicle flies, so the first airspeed shows it less than an EKF. After five it knows the wind as well.
//!
//! The measurements are bare numbers of m/s and their noise is in (m/s)^2, because `estimate` calculates with plain
//! numbers.

use estimate::FilterError;
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Matrix1, RealField, SMatrix, Vector1, Vector3};
use uom::si::f64::{Angle, Length, Pressure, Velocity};
use uom::si::{angle, velocity};

use crate::error::check_more_than_zero;
use crate::process::attitude_matrix;
use crate::state::{Groups, narrow};
use crate::{Ecef, Geodetic, LinearVelocity, NavError, NavState, Vec3, standard_atmosphere};

/// Predicts how fast the vehicle moves through the air.
///
/// [`NavState::wind`] is the wind. A state without it has none, and then the air stands still over the ground.
///
/// If the position has no latitude, being within 50 km of the Earth's centre or not finite, or if the vehicle doesn't move
/// through the air, the Jacobian is an error, so the filter refuses the update.
///
/// # Examples
///
/// ```
/// use strapdown::estimate::covariance::Dense;
/// use strapdown::estimate::filter::{Filter, Update};
/// use strapdown::estimate::gaussian::Ekf;
/// use strapdown::nalgebra::{SMatrix, Vector1};
/// use strapdown::uom::si::f64::{Angle, Length, Velocity};
/// use strapdown::uom::si::{angle, length, velocity};
/// use strapdown::{AirspeedModel, Geodetic, LatitudeLongitude, NavState21, Rot, Vec3};
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(45.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// // To the north, with 20 m/s over the ground.
/// let to_ecef = place.ned_to_ecef();
/// let velocity = to_ecef * Vec3::north_east_down::<velocity::meter_per_second>(20.0, 0.0, 0.0);
/// let state: NavState21<f64> = NavState21::new(place.to_ecef(), velocity, to_ecef * Rot::level_north());
/// // The velocity is known to 0.1 m/s, and the wind isn't.
/// let mut covariance = SMatrix::<f64, 21, 21>::identity() * 0.01;
/// covariance[(19, 19)] = 100.0;
/// covariance[(20, 20)] = 100.0;
/// let mut filter = Ekf::new(state, Dense::new(covariance)?)?;
///
/// // It moves through the air with 25 m/s, so the wind is against it.
/// let meters_per_second = Velocity::new::<velocity::meter_per_second>;
/// let model = AirspeedModel::new(meters_per_second(0.5))?;
/// filter.update(&model, &Vector1::new(25.0))?;
///
/// let wind = filter.belief().mean().wind().unwrap().get::<velocity::meter_per_second>();
/// assert!((wind.x + 5.0).abs() < 0.1 && wind.y.abs() < 0.1);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirspeedModel<T: RealField + Copy> {
    /// The variance of the measured airspeed, in (m/s)^2.
    noise: T,
}

/// Predicts how fast the vehicle moves through the air to its right, which is zero without sideslip.
///
/// It fails as an [`AirspeedModel`] does, but not for a vehicle that doesn't move through the air.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SideslipModel<T: RealField + Copy> {
    /// The variance of the velocity to the right, in (m/s)^2.
    noise: T,
}

impl<T: RealField + Copy> AirspeedModel<T> {
    /// The model of a true airspeed with the standard deviation `sigma`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if `sigma` is a NaN or an infinity, and [`NavError::Invalid`] if it is not more
    /// than zero.
    pub fn new(sigma: Velocity) -> Result<Self, NavError> {
        Ok(Self {
            noise: variance(sigma, "airspeed sigma")?,
        })
    }
}

impl<T: RealField + Copy> SideslipModel<T> {
    /// The model of a vehicle that flies with `airspeed`, and whose nose is off from where it flies to by an angle with
    /// the standard deviation `sideslip`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if a number is a NaN or an infinity, and [`NavError::Invalid`] if one is not more
    /// than zero.
    pub fn new(airspeed: Velocity, sideslip: Angle) -> Result<Self, NavError> {
        check_more_than_zero(airspeed.value, "airspeed")?;
        let sigma = airspeed * sideslip.get::<angle::radian>();
        Ok(Self {
            noise: variance(sigma, "sideslip")?,
        })
    }
}

fn variance<T: RealField + Copy>(sigma: Velocity, what: &'static str) -> Result<T, NavError> {
    check_more_than_zero(sigma.value, what)?;
    Ok(narrow(sigma.value * sigma.value))
}

/// The slowest motion through the air, in m/s, whose direction means something. Next to zero it is rounding.
const LEAST_AIRFLOW: f64 = 1.0;

/// The true airspeed at which a vehicle at `height` has this dynamic pressure, and how far it is off if the pressure is off
/// by `sigma`. The air is that of a [standard day](standard_atmosphere).
///
/// `None` if the pressure is not more than zero, or if the standard has no air at that height.
pub(crate) fn true_airspeed(dynamic_pressure: Pressure, sigma: Pressure, height: Length) -> Option<[Velocity; 2]> {
    let density = standard_atmosphere(height).ok()?.density.value;
    let airspeed = libm::sqrt(2.0 * dynamic_pressure.value.max(0.0) / density);
    // The pressure is half the density times the square of the airspeed.
    let deviation = sigma.value / (density * airspeed);
    (airspeed > 0.0).then(|| [airspeed, deviation].map(Velocity::new::<velocity::meter_per_second>))
}

/// How the vehicle moves through the air, or `None` where the wind has no direction, because there is no north.
fn through_air<T: RealField + Copy, const E: usize, const N: usize, const B: u16>(
    state: &NavState<T, E, N, B>,
) -> Option<Vec3<Ecef, LinearVelocity>> {
    let to_ecef = Geodetic::from_ecef(&state.position).ok()?.ned_to_ecef();
    Some(state.velocity - to_ecef * state.wind().unwrap_or_else(Vec3::zeros))
}

/// Whether `state` moves through the air fast enough to say from where the air comes, so that a measured airspeed can correct
/// it. A vehicle that hovers in an unknown wind doesn't, whatever its sensor reads.
pub(crate) fn has_airflow<T: RealField + Copy, const E: usize, const N: usize, const B: u16>(
    state: &NavState<T, E, N, B>,
) -> bool {
    through_air(state).is_some_and(|air| air.norm().value >= LEAST_AIRFLOW)
}

/// The derivative of a measurement of how the vehicle moves through the air: with respect to that velocity, `by_velocity`, and
/// to the attitude, `by_attitude`, both along the Earth-fixed axes.
fn jacobian<T: RealField + Copy, const E: usize, const N: usize, const B: u16>(
    state: &NavState<T, E, N, B>,
    by_velocity: &Vector3<f64>,
    by_attitude: &Vector3<f64>,
) -> Result<SMatrix<T, 1, N>, FilterError> {
    let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
    let place = Geodetic::from_ecef(&state.position).map_err(|_| FilterError::NonFinite)?;
    let mut jacobian = SMatrix::<f64, 1, N>::zeros();
    jacobian
        .fixed_view_mut::<1, 3>(0, 3)
        .copy_from(&by_velocity.transpose());
    jacobian
        .fixed_view_mut::<1, 3>(0, 6)
        .copy_from(&by_attitude.transpose());
    // The wind counts the other way. Its change with the position is left out: north turns by 1 degree in 100 km.
    let by_wind = place.ned_to_ecef().raw().inverse() * -by_velocity;
    if let Some(start) = Groups::chosen::<N, B>().wind {
        jacobian
            .fixed_view_mut::<1, 2>(0, start)
            .copy_from(&by_wind.xy().transpose());
    }
    Ok(jacobian.map(narrow))
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u16> MeasurementModel<NavState<T, E, N, B>>
    for AirspeedModel<T>
{
    type Z = Vector1<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u16> GaussianMeasurement<NavState<T, E, N, B>>
    for AirspeedModel<T>
{
    fn observe(&self, state: &NavState<T, E, N, B>) -> Vector1<T> {
        Vector1::new(narrow(through_air(state).map_or(f64::NAN, |air| air.norm().value)))
    }

    fn measurement_noise(&self, _: &NavState<T, E, N, B>) -> Matrix1<T> {
        Matrix1::new(self.noise)
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u16> LinearizeMeasurement<NavState<T, E, N, B>>
    for AirspeedModel<T>
{
    fn observation_jacobian(&self, state: &NavState<T, E, N, B>) -> Result<SMatrix<T, 1, N>, FilterError> {
        let air = through_air(state).ok_or(FilterError::NonFinite)?;
        let ahead = air.si().try_normalize(0.0).ok_or(FilterError::NonFinite)?;
        jacobian(state, &ahead, &Vector3::zeros())
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u16> MeasurementModel<NavState<T, E, N, B>>
    for SideslipModel<T>
{
    type Z = Vector1<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u16> GaussianMeasurement<NavState<T, E, N, B>>
    for SideslipModel<T>
{
    fn observe(&self, state: &NavState<T, E, N, B>) -> Vector1<T> {
        let to_the_right = through_air(state).map_or(f64::NAN, |air| (state.attitude.inverse() * air).si().y);
        Vector1::new(narrow(to_the_right))
    }

    fn measurement_noise(&self, _: &NavState<T, E, N, B>) -> Matrix1<T> {
        Matrix1::new(self.noise)
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u16> LinearizeMeasurement<NavState<T, E, N, B>>
    for SideslipModel<T>
{
    fn observation_jacobian(&self, state: &NavState<T, E, N, B>) -> Result<SMatrix<T, 1, N>, FilterError> {
        let air = through_air(state).ok_or(FilterError::NonFinite)?;
        let right: Vector3<f64> = attitude_matrix(state).column(1).into_owned();
        // An error `psi` of the attitude turns `right` into `right + psi x right`.
        jacobian(state, &right, &right.cross(air.si()))
    }
}

#[cfg(test)]
mod tests {
    use estimate::FilterError;
    use estimate::model::{GaussianMeasurement, LinearizeMeasurement};
    use uom::si::f64::{Angle, Length, Pressure, Velocity};
    use uom::si::{angle, length, pressure, velocity};

    use super::{AirspeedModel, SideslipModel, true_airspeed};
    use crate::process::{assert_jacobian_matches, sample_state};
    use crate::{Geodetic, NavError, NavState19, NavState39, Vec3};

    fn meters_per_second(number: f64) -> Velocity {
        Velocity::new::<velocity::meter_per_second>(number)
    }

    fn degrees(number: f64) -> Angle {
        Angle::new::<angle::degree>(number)
    }

    fn airspeed() -> AirspeedModel<f64> {
        AirspeedModel::new(meters_per_second(1.4)).unwrap()
    }

    fn sideslip() -> SideslipModel<f64> {
        SideslipModel::new(meters_per_second(20.0), degrees(5.0)).unwrap()
    }

    #[test]
    fn the_jacobians_match_differences() {
        assert_jacobian_matches!("airspeed", &airspeed());
        assert_jacobian_matches!("sideslip", &sideslip());
    }

    /// The sample state with the velocity along its own axes and the wind given in m/s.
    fn flying(velocity: [f64; 3], wind: [f64; 2]) -> NavState39<f64> {
        let mut state = sample_state();
        let to_ecef = Geodetic::from_ecef(&state.position).unwrap().ned_to_ecef();
        let wind = Vec3::north_east_down::<velocity::meter_per_second>(wind[0], wind[1], 0.0);
        let [forward, right, down] = velocity;
        let through_air = Vec3::forward_right_down::<velocity::meter_per_second>(forward, right, down);
        state.velocity = to_ecef * wind + state.attitude * through_air;
        state.with_wind(wind)
    }

    #[test]
    fn they_measure_the_way_through_the_air() {
        for wind in [[0.0, 0.0], [7.0, -11.0]] {
            let state = flying([20.0, -3.0, 1.0], wind);
            let speed = 20.0_f64.hypot(3.0).hypot(1.0);
            assert!((airspeed().observe(&state).x - speed).abs() < 1e-9);
            assert!((sideslip().observe(&state).x + 3.0).abs() < 1e-9);
        }
    }

    #[test]
    fn without_states_for_the_wind_the_air_stands_still() {
        let state = flying([20.0, 0.0, 0.0], [0.0, 0.0]);
        let without: NavState19<f64> = NavState19::new(state.position, state.velocity, state.attitude);
        assert_eq!(without.wind(), None);
        assert!((airspeed().observe(&without).x - 20.0).abs() < 1e-9);
        let jacobian = airspeed().observation_jacobian(&without).unwrap();
        assert!(jacobian.iter().skip(15).all(|number| *number == 0.0));
    }

    #[test]
    fn a_state_that_shows_no_direction_is_refused() {
        let mut centre = sample_state();
        centre.position = Vec3::zeros();
        assert!(airspeed().observe(&centre).x.is_nan() && sideslip().observe(&centre).x.is_nan());
        assert_eq!(airspeed().observation_jacobian(&centre), Err(FilterError::NonFinite));
        assert_eq!(sideslip().observation_jacobian(&centre), Err(FilterError::NonFinite));
        let still = flying([0.0; 3], [0.0; 2]);
        assert_eq!(airspeed().observation_jacobian(&still), Err(FilterError::NonFinite));
        assert!(sideslip().observation_jacobian(&still).is_ok());
    }

    #[test]
    fn the_noise_of_the_sideslip_grows_with_the_airspeed() {
        let deviation = |speed| {
            let model: SideslipModel<f64> = SideslipModel::new(meters_per_second(speed), degrees(5.0)).unwrap();
            model.measurement_noise(&sample_state()).x.sqrt()
        };
        assert!((deviation(20.0) - 20.0 * 5.0_f64.to_radians()).abs() < 1e-12);
        assert!((deviation(40.0) - 2.0 * deviation(20.0)).abs() < 1e-12);
    }

    #[test]
    fn numbers_that_cannot_be_used_are_refused() {
        let airspeed = |sigma| AirspeedModel::<f64>::new(meters_per_second(sigma)).err();
        let sideslip = |speed, angle| SideslipModel::<f64>::new(meters_per_second(speed), degrees(angle)).err();
        for number in [0.0, -1.0] {
            let invalid = |what| Some(NavError::Invalid { what });
            assert_eq!(airspeed(number), invalid("airspeed sigma"));
            assert_eq!(sideslip(number, 5.0), invalid("airspeed"));
            assert_eq!(sideslip(20.0, number), invalid("sideslip"));
        }
        let what = "airspeed sigma";
        assert_eq!(airspeed(f64::NAN), Some(NavError::NonFinite { what }));
    }

    #[test]
    fn thin_air_needs_a_higher_airspeed_for_the_same_pressure() {
        let pascals = Pressure::new::<pressure::pascal>;
        let at =
            |height, dynamic: f64| true_airspeed(pascals(dynamic), pascals(10.0), Length::new::<length::meter>(height));
        // Half of 1.225 kg/m^3 times the square of 20 m/s.
        let [speed, deviation] = at(0.0, 245.0).unwrap();
        assert!((speed.value - 20.0).abs() < 1e-3);
        let higher = at(0.0, 255.0).unwrap()[0];
        assert!((deviation.value - (higher - speed).value).abs() < 0.01);
        // The air at 5 km has 60 % of the density at the level of the sea.
        assert!((at(5_000.0, 245.0).unwrap()[0].value - 25.8).abs() < 0.1);
        for (height, dynamic) in [(0.0, 0.0), (0.0, -3.0), (25_000.0, 245.0), (f64::NAN, 245.0)] {
            assert_eq!(at(height, dynamic), None, "{height} m, {dynamic} Pa");
        }
    }
}
