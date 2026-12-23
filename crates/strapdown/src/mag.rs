//! What a filter predicts a magnetometer to measure: how far the vehicle is turned about the vertical.
//!
//! The filter's attitude says which way the vehicle is tilted. With that, the measured field is turned to north,
//! east and down, and only its horizontal part is used. If this part points elsewhere than that of the Earth's
//! field, the vehicle seems to have turned about the vertical by the angle between the two, against what the filter's
//! attitude says. That angle is the measurement. It isn't a heading, which has no meaning when the vehicle points
//! straight up. The angle always has one.
//!
//! The prediction for a state is the same angle, for the field that the magnetometer would read if that state were
//! true: the Earth's field in the vehicle's axes, and the magnetometer's bias. So three errors can turn it:
//!
//! - **The heading**, by as much as it is wrong.
//! - **The tilt**, because the field points steeply into the ground in most places. A tilt about the horizontal part
//!   of the field turns the angle by the tangent of the field's dip times as much. The dip is 64 degrees at 45 degrees
//!   north in Europe, so there it is twice the tilt, and more the nearer the magnetic poles are.
//! - **The magnetometer's bias**, by its part across the Earth's field over the horizontal part of that field. At 45
//!   degrees north, 1 uT across 21 uT is 2.7 degrees.
//!
//! A filter corrects each by how uncertain it is.
//!
//! # What the bias covers
//!
//! Iron and currents on board add a field that turns with the vehicle. That is the magnetometer's bias, the second to
//! fourth extra states of a [`NavState`]. It doesn't average out, and while the vehicle keeps its heading, the
//! magnetometer alone can't tell it from a turn. When the vehicle turns, it can.
//!
//! **It doesn't cover an error in the Earth's field itself**, which stays where it is when the vehicle turns. It turns
//! the heading by as much as the direction of the field is wrong. With a world magnetic model that is typically
//! under a degree, but steel in the ground or in a building can make it any angle.
//!
//! # When the field on board changes
//!
//! **If the field on board changes across the Earth's, along the ground, the filter tilts the vehicle.** After a
//! while it knows the sum of the three errors much better than each of them. What it expects to change within seconds
//! is the attitude, by the noise of the gyroscope, and not the bias. So it takes the change for a turn, and about as
//! much for a tilt, until GNSS corrects that. In simulated hovers at 45 degrees north, a jump of 1 uT moved the tilt
//! by 0.6 degrees, one of 5 uT by 5 degrees and one of 20 uT by 16. A change along down does almost nothing.
//!
//! # Where there is no measurement
//!
//! The horizontal part of the Earth's field vanishes near the magnetic poles. Below 2 uT, where the World Magnetic
//! Model says that compasses can't be relied on, there is no measurement. If a state says that the bias cancels the
//! horizontal part to less than that, there is no prediction either: it is a NaN. The filter then refuses the update
//! with [`FilterError::NonFinite`] and stays as it was.
//!
//! The noise is in rad^2, because `estimate` calculates with plain numbers.

use estimate::FilterError;
use estimate::manifold::so2::So2;
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Matrix1, RealField, SMatrix, Vector2, Vector3};
use uom::si::f64::MagneticFluxDensity;

use crate::error::check_more_than_zero;
use crate::gnss::is_finite;
use crate::state::narrow;
use crate::{Body, Ecef, Geodetic, MagneticField, NavError, NavState, Ned, Rot, Vec3};

/// The least horizontal part of a field that shows a direction, in teslas. The World Magnetic Model calls the places
/// with less "blackout zones".
const LEAST_HORIZONTAL_FIELD: f64 = 2e-6;

/// Predicts how far a vehicle is turned about the vertical, against the attitude that the filter had.
///
/// The magnetometer's bias is the second to fourth extra states of the [`NavState`], which [`NavState::mag_bias`]
/// gives. A state without them has none, and then the field is taken as it is.
///
/// The [module](self) says what turns the prediction, and which errors it doesn't cover. A model is for one update:
/// make a new one from the filter's state for each sample.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length, MagneticFluxDensity};
/// use strapdown::uom::si::{angle, length, magnetic_flux_density};
/// use strapdown::{Body, Geodetic, LatitudeLongitude, MagModel, NavState15, Ned, RollPitchHeading, Rot, Vec3};
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(45.0),
///         longitude: Angle::new::<angle::degree>(10.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let heading = |degrees| {
///     Rot::<Body, Ned>::from_roll_pitch_heading(RollPitchHeading {
///         heading: Angle::new::<angle::degree>(degrees),
///         ..RollPitchHeading::default()
///     })
/// };
/// let field = Vec3::north_east_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0);
///
/// // The vehicle heads east. The filter believes that it heads 10 degrees to the left of that.
/// let measured = heading(90.0).inverse() * field;
/// let state: NavState15<f64> =
///     NavState15::new(place.to_ecef(), Vec3::zeros(), place.ned_to_ecef() * heading(80.0));
/// let sigma = MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(0.5);
/// let model = MagModel::new(&state, field, sigma)?;
/// let turn = model.measured_turn(measured).unwrap();
/// assert!((turn.degrees() - 10.0).abs() < 1e-9);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MagModel<T: RealField + Copy> {
    /// From the body axes to north, east and down, by the attitude and the position that the filter had.
    to_ned: Rot<Body, Ned>,
    /// The Earth's field.
    field: Vec3<Ecef, MagneticField>,
    /// The Earth's field along north and east, in teslas.
    horizontal: Vector2<f64>,
    /// The variance of the measured turn, in rad^2.
    noise: T,
}

impl<T: RealField + Copy> MagModel<T> {
    /// The model for a filter whose mean is `state`, where the Earth's field is `field`, and for a magnetometer
    /// whose noise has the standard deviation `sigma` on each axis.
    ///
    /// The deviation of the measured turn, in radians, is that divided by the horizontal part of `field`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if one of the numbers is a NaN or an infinity. Returns [`NavError::Invalid`]
    /// if `sigma` is not more than zero, or if the horizontal part of `field` is under 2 uT. Returns
    /// [`NavError::NearEarthCentre`] if the state is within 50 km of the Earth's centre.
    pub fn new<const E: usize, const N: usize>(
        state: &NavState<T, E, N>,
        field: Vec3<Ned, MagneticField>,
        sigma: MagneticFluxDensity,
    ) -> Result<Self, NavError> {
        check_more_than_zero(sigma.value, "magnetometer sigma")?;
        if !is_finite(field.si()) {
            return Err(NavError::NonFinite { what: "magnetic field" });
        }
        let horizontal = horizontal(field).ok_or(NavError::Invalid {
            what: "horizontal magnetic field",
        })?;
        let deviation = sigma.value / horizontal.norm();
        let ned_to_ecef = Geodetic::from_ecef(&state.position)?.ned_to_ecef();
        Ok(Self {
            to_ned: ned_to_ecef.inverse() * state.attitude,
            field: ned_to_ecef * field,
            horizontal,
            noise: narrow(deviation * deviation),
        })
    }

    /// How far the vehicle is turned about the down axis if the magnetometer reads `measured`, from the attitude in
    /// the model. It is positive from north towards east. What the tilt and the magnetometer's bias do to it is still
    /// in it.
    ///
    /// `None` if the horizontal part of `measured` is under 2 uT, and shows no direction.
    pub fn measured_turn(&self, measured: Vec3<Body, MagneticField>) -> Option<So2<T>> {
        let measured = horizontal(self.to_ned * measured)?;
        // The further the vehicle has turned to the right, the further to the left the field seems to point.
        let turn = libm::atan2(measured.perp(&self.horizontal), measured.dot(&self.horizontal));
        Some(So2::from_radians(narrow(turn)))
    }

    /// What a magnetometer without noise reads if `state` is true.
    fn reading<const E: usize, const N: usize>(&self, state: &NavState<T, E, N>) -> Vec3<Body, MagneticField> {
        state.attitude.inverse() * self.field + state.mag_bias().unwrap_or_else(Vec3::zeros)
    }
}

/// The part of `field` along north and east, in teslas, or `None` if it is too weak to show a direction.
pub(crate) fn horizontal(field: Vec3<Ned, MagneticField>) -> Option<Vector2<f64>> {
    Some(field.si().xy()).filter(|horizontal| horizontal.norm() >= LEAST_HORIZONTAL_FIELD)
}

impl<T: RealField + Copy, const E: usize, const N: usize> MeasurementModel<NavState<T, E, N>> for MagModel<T> {
    type Z = So2<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize> GaussianMeasurement<NavState<T, E, N>> for MagModel<T> {
    /// A NaN if the horizontal part of the field is under 2 uT in this state.
    fn observe(&self, state: &NavState<T, E, N>) -> So2<T> {
        self.measured_turn(self.reading(state))
            .unwrap_or_else(|| So2::from_radians(narrow(f64::NAN)))
    }

    fn measurement_noise(&self, _: &NavState<T, E, N>) -> Matrix1<T> {
        Matrix1::new(self.noise)
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> LinearizeMeasurement<NavState<T, E, N>> for MagModel<T> {
    fn observation_jacobian(&self, state: &NavState<T, E, N>) -> Result<SMatrix<T, 1, N>, FilterError> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        let seen = horizontal(self.to_ned * self.reading(state)).ok_or(FilterError::NonFinite)?;
        // If something is added to the field, the measured turn changes by its part across the horizontal field, to the
        // left, over that field.
        let across = Vector3::new(seen.y, -seen.x, 0.0) / seen.norm_squared();
        let by_bias = self.to_ned.raw().inverse() * across;
        // If the attitude turns by psi, that is as if `field x psi` were added to the Earth's field.
        let by_attitude = (state.attitude.raw() * by_bias).cross(self.field.si());
        let mut jacobian = SMatrix::<f64, 1, N>::zeros();
        jacobian
            .fixed_view_mut::<1, 3>(0, 6)
            .copy_from(&by_attitude.transpose());
        // The bias is the second to fourth of the extra states, if they are there.
        if state.mag_bias().is_some() {
            jacobian.fixed_columns_mut::<3>(16).copy_from(&by_bias.transpose());
        }
        Ok(jacobian.map(narrow))
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use estimate::FilterError;
    use estimate::covariance::Dense;
    use estimate::gaussian::{Ekf, Ukf};
    use estimate::manifold::Manifold;
    use estimate::manifold::so2::So2;
    use estimate::model::{GaussianMeasurement, LinearizeMeasurement};
    use nalgebra::{SMatrix, SVector, Vector3};
    use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
    use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};

    use super::MagModel;
    use crate::process::{assert_jacobian_matches, sample_state};
    use crate::{
        Body, Ecef, Geodetic, InsFilter, MagneticField, Micros, NavError, NavState, NavState15, NavState19, Ned,
        RollPitchHeading, Rot, StartSigmas, StartState, Vec3,
    };

    fn microteslas(number: f64) -> MagneticFluxDensity {
        MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(number)
    }

    fn along_ned(north: f64, east: f64, down: f64) -> Vec3<Ned, MagneticField> {
        Vec3::north_east_down::<magnetic_flux_density::microtesla>(north, east, down)
    }

    /// The Earth's field at 45 degrees north and 10 degrees east, about.
    fn field() -> Vec3<Ned, MagneticField> {
        along_ned(21.0, 1.5, 43.0)
    }

    fn to_ecef() -> Rot<Ned, Ecef> {
        Geodetic::from_ecef(&sample_state().position).unwrap().ned_to_ecef()
    }

    /// The sample state with this attitude, in degrees.
    fn state_at(roll: f64, pitch: f64, heading: f64) -> NavState15<f64> {
        let angles = RollPitchHeading {
            roll: Angle::new::<angle::degree>(roll),
            pitch: Angle::new::<angle::degree>(pitch),
            heading: Angle::new::<angle::degree>(heading),
        };
        let attitude = to_ecef() * Rot::<Body, Ned>::from_roll_pitch_heading(angles);
        NavState15::new(sample_state().position, Vec3::zeros(), attitude)
    }

    /// `state`, turned by this rotation vector about north, east and down, in radians.
    fn turned<const E: usize, const N: usize>(state: &NavState<f64, E, N>, about_ned: [f64; 3]) -> NavState<f64, E, N> {
        let mut delta = SVector::<f64, N>::zeros();
        delta
            .fixed_rows_mut::<3>(6)
            .copy_from(&(to_ecef().raw() * Vector3::from(about_ned)));
        state.boxplus(&delta)
    }

    /// The state with the biases of a barometer and a magnetometer that is otherwise `state`.
    fn with_mag_bias(state: &NavState15<f64>, bias: Vec3<Body, MagneticField>) -> NavState19<f64> {
        let mut with_bias = NavState::new(state.position, state.velocity, state.attitude);
        let [forward, right, down] = (*bias.si()).into();
        with_bias.extra = [70.0, forward, right, down].into();
        with_bias
    }

    fn along_body(forward: f64, right: f64, down: f64) -> Vec3<Body, MagneticField> {
        Vec3::forward_right_down::<magnetic_flux_density::microtesla>(forward, right, down)
    }

    /// What a magnetometer without noise and bias reads on a vehicle whose state is `truth`.
    fn reading<const E: usize, const N: usize>(
        truth: &NavState<f64, E, N>,
        field: Vec3<Ned, MagneticField>,
    ) -> Vec3<Body, MagneticField> {
        truth.attitude.inverse() * (to_ecef() * field)
    }

    fn model(state: &NavState15<f64>, field: Vec3<Ned, MagneticField>) -> MagModel<f64> {
        MagModel::new(state, field, microteslas(0.5)).unwrap()
    }

    /// Attitudes in degrees, among them some that have no heading.
    const ATTITUDES: [[f64; 3]; 7] = [
        [0.0, 0.0, 0.0],
        [20.0, -10.0, 135.0],
        [0.0, 90.0, 0.0],
        [30.0, 90.0, 100.0],
        [0.0, -90.0, 0.0],
        [180.0, 0.0, -60.0],
        [-90.0, 45.0, 170.0],
    ];

    /// The model is made from another state than the one that it predicts for, as a UKF uses it.
    #[test]
    fn the_jacobian_matches_differences() {
        for about_ned in [[0.0; 3], [0.1, -0.2, 0.4]] {
            let believed = turned(&sample_state(), about_ned);
            let model: MagModel<f64> = MagModel::new(&believed, field(), microteslas(0.5)).unwrap();
            assert_jacobian_matches("magnetometer", &model);
        }
    }

    #[test]
    fn it_measures_the_turn_that_the_filter_does_not_know_of() {
        for [roll, pitch, heading] in ATTITUDES {
            let believed = state_at(roll, pitch, heading);
            let model = model(&believed, field());
            for degrees in [0.0, 1.0, -1.0, 90.0, -120.0, 179.0, -179.0] {
                let turn = f64::to_radians(degrees);
                let truth = turned(&believed, [0.0, 0.0, turn]);
                let measured = model.measured_turn(reading(&truth, field())).unwrap();
                assert!(
                    (measured.radians() - turn).abs() < 1e-9,
                    "{measured:?} for {degrees} degrees at {roll}, {pitch}, {heading}"
                );
                // That is what the model predicts for the truth.
                assert!(model.observe(&truth).boxminus(&measured).x.abs() < 1e-9);
            }
        }
    }

    #[test]
    fn a_turn_of_359_degrees_is_one_of_minus_1_degree() {
        let believed = state_at(0.0, 0.0, 0.5);
        let truth = state_at(0.0, 0.0, 359.5);
        let measured = model(&believed, field())
            .measured_turn(reading(&truth, field()))
            .unwrap();
        assert!((measured.degrees() + 1.0).abs() < 1e-9);
        // On either side of south, a filter sees the short way too.
        let difference = So2::from_degrees(-179.5).boxminus(&So2::<f64>::from_degrees(179.5)).x;
        assert!((difference - PI / 180.0).abs() < 1e-12);
    }

    /// Whatever the filter got wrong: its heading, its tilt or the magnetometer's bias.
    #[test]
    fn the_prediction_is_what_is_measured_if_the_state_is_true() {
        let bias = along_body(3.0, -4.0, 5.0);
        for [roll, pitch, heading] in ATTITUDES {
            let believed = state_at(roll, pitch, heading);
            let model = model(&believed, field());
            for about_ned in [[0.0; 3], [0.0, 0.0, -3.0], [0.1, -0.2, 0.0], [-0.1, 0.05, 1.0]] {
                let truth = with_mag_bias(&turned(&believed, about_ned), bias);
                let measured = model.measured_turn(reading(&truth, field()) + bias).unwrap();
                assert!(
                    model.observe(&truth).boxminus(&measured).x.abs() < 1e-9,
                    "{about_ned:?} at {roll}, {pitch}, {heading}"
                );
            }
        }
    }

    /// A field that is too far to the right makes the vehicle seem to have turned to the left.
    #[test]
    fn a_bias_to_the_right_turns_the_prediction_to_the_left() {
        let believed = state_at(0.0, 0.0, 0.0);
        let model = model(&believed, along_ned(20.0, 0.0, 43.0));
        let turn = |bias| model.observe(&with_mag_bias(&believed, bias)).degrees();
        assert!((turn(along_body(0.0, 20.0, 0.0)) + 45.0).abs() < 1e-9);
        assert!((turn(along_body(0.0, -20.0, 0.0)) - 45.0).abs() < 1e-9);
        // Along the field, or along the down axis of a level vehicle, a bias turns nothing.
        assert!(turn(along_body(7.0, 0.0, 30.0)).abs() < 1e-9);
    }

    #[test]
    fn a_state_without_the_magnetometers_bias_has_none() {
        fn assert_has_no_bias<const E: usize, const N: usize>(believed: &NavState15<f64>) {
            let mut state: NavState<f64, E, N> = NavState::new(believed.position, believed.velocity, believed.attitude);
            state.extra = [1e-5; E].into();
            let model = model(believed, field());
            assert!(model.observe(&state).radians().abs() < 1e-12);
            let jacobian = model.observation_jacobian(&state).unwrap();
            assert_eq!(
                jacobian
                    .iter()
                    .skip(9)
                    .fold(0.0, |sum, slope| sum + slope.abs())
                    .to_bits(),
                0
            );
        }
        let believed = state_at(5.0, -3.0, 70.0);
        assert_has_no_bias::<0, 15>(&believed);
        assert_has_no_bias::<1, 16>(&believed);
        // Three states would hold the bias along forward and right only.
        assert_has_no_bias::<3, 18>(&believed);
    }

    /// The number in the documentation: how much a tilt that the filter doesn't know of turns the measurement. The
    /// prediction has it too.
    #[test]
    fn a_tilt_turns_the_measurement_by_the_tangent_of_the_dip() {
        // Its horizontal part points to the north.
        let field = along_ned(21.0, 0.0, 43.0);
        let believed = state_at(5.0, -3.0, 70.0);
        let model = model(&believed, field);
        let tangent = 43.0 / 21.0;
        assert!((f64::atan(tangent).to_degrees() - 64.0).abs() < 0.1);
        for tilt in [1e-4, -1e-4] {
            let tilted = turned(&believed, [tilt, 0.0, 0.0]);
            for turn in [
                model.measured_turn(reading(&tilted, field)).unwrap(),
                model.observe(&tilted),
            ] {
                assert!((turn.radians() / tilt + tangent).abs() < 1e-3, "{turn:?}");
            }
            let along_the_field = turned(&believed, [0.0, tilt, 0.0]);
            assert!(model.observe(&along_the_field).radians().abs() < 1e-9);
        }
    }

    #[test]
    fn the_deviation_is_that_of_the_field_over_its_horizontal_part() {
        let believed = state_at(10.0, 20.0, 30.0);
        // A horizontal part of 25 uT, whatever is below it.
        for down in [0.0, 60.0] {
            let model: MagModel<f64> =
                MagModel::new(&believed, along_ned(20.0, -15.0, down), microteslas(0.5)).unwrap();
            assert!((model.measurement_noise(&believed).x.sqrt() - 0.5 / 25.0).abs() < 1e-15);
        }
    }

    #[test]
    fn a_field_without_a_horizontal_part_shows_nothing() {
        let believed = state_at(10.0, 20.0, 30.0);
        let refusal = |field| MagModel::<f64>::new(&believed, field, microteslas(0.5)).err();
        let what = "horizontal magnetic field";
        for weak in [along_ned(0.0, 0.0, 0.0), along_ned(1.0, -1.7, 57.0)] {
            assert_eq!(refusal(weak), Some(NavError::Invalid { what }));
            assert_eq!(model(&believed, field()).measured_turn(reading(&believed, weak)), None);
        }
        let strong = along_ned(1.0, -1.8, 57.0);
        assert_eq!(refusal(strong), None);
        assert!(
            model(&believed, field())
                .measured_turn(reading(&believed, strong))
                .is_some()
        );
    }

    /// Checks that `filter` refuses to update with a prediction that has no direction, and stays as it was.
    fn assert_refuses<F: InsFilter<f64, 4, 19>>(mut filter: F) {
        let (mean, covariance) = (filter.mean(), filter.covariance());
        let model = MagModel::new(&mean, field(), microteslas(0.5)).unwrap();
        assert!(model.observe(&mean).radians().is_nan());
        assert_eq!(model.observation_jacobian(&mean), Err(FilterError::NonFinite));
        let measured = model.measured_turn(along_body(20.0, 5.0, 40.0)).unwrap();
        assert_eq!(filter.update(&model, &measured).err(), Some(FilterError::NonFinite));
        assert_eq!((filter.mean(), filter.covariance()), (mean, covariance));
    }

    /// The bias of such a state cancels the horizontal part of the Earth's field.
    #[test]
    fn a_state_that_leaves_no_horizontal_field_updates_nothing() {
        let believed = state_at(10.0, 20.0, 30.0);
        let bias = reading(&believed, along_ned(-20.0, -1.0, 0.0));
        let state = with_mag_bias(&believed, bias);
        assert_refuses(Ekf::new(state, Dense::new(covariance()).unwrap()).unwrap());
        assert_refuses(Ukf::new(state, Dense::new(covariance()).unwrap()).unwrap());
    }

    #[test]
    fn numbers_that_cannot_be_used_are_refused() {
        let good = state_at(0.0, 0.0, 0.0);
        let refusal = |field, sigma| MagModel::<f64>::new(&good, field, microteslas(sigma)).err();
        let what = "magnetometer sigma";
        assert_eq!(refusal(field(), 0.0), Some(NavError::Invalid { what }));
        assert_eq!(refusal(field(), -1.0), Some(NavError::Invalid { what }));
        assert_eq!(refusal(field(), f64::NAN), Some(NavError::NonFinite { what }));
        let what = "magnetic field";
        for bad in [along_ned(f64::NAN, 0.0, 0.0), along_ned(21.0, 0.0, f64::INFINITY)] {
            assert_eq!(refusal(bad, 0.5), Some(NavError::NonFinite { what }));
        }
        let mut centre = good;
        centre.position = Vec3::zeros();
        let refused = MagModel::new(&centre, field(), microteslas(0.5));
        assert_eq!(refused, Err(NavError::NearEarthCentre));
    }

    /// The deviations of a filter that has flown for a while: of its tilt and its heading in degrees, and of the
    /// magnetometer's bias on each axis in microteslas.
    const TILT: f64 = 0.18;
    const HEADING: f64 = 2.0;
    const BIAS: f64 = 1.0;

    fn covariance() -> SMatrix<f64, 19, 19> {
        let start = StartState {
            time: Micros(0),
            position: sample_state().position,
            velocity: Vec3::zeros(),
            attitude: Rot::identity(),
            sigmas: StartSigmas {
                position: Length::new::<length::meter>(2.0),
                velocity: Velocity::new::<velocity::meter_per_second>(0.2),
                tilt: Angle::new::<angle::degree>(TILT),
                heading: Angle::new::<angle::degree>(HEADING),
                accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
                gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            },
        };
        let bias = microteslas(BIAS).value;
        start.covariance([100.0, bias, bias, bias]).unwrap()
    }

    /// Updates `filter` with a field that is 5 uT wrong across the Earth's, and checks who takes the blame: the
    /// heading, the tilt and the bias of the magnetometer, each by how uncertain it was. Each part may differ from that
    /// by the fraction `tolerance`.
    fn assert_shares_the_error<F: InsFilter<f64, 4, 19>>(mut filter: F, believed: &NavState19<f64>, tolerance: f64) {
        // The Earth's field points to the north here, and is 21 uT along the ground.
        let (earth, disturbed) = (along_ned(21.0, 0.0, 43.0), along_ned(21.0, 5.0, 43.0));
        let model = MagModel::new(believed, earth, microteslas(0.5)).unwrap();
        let measured = model.measured_turn(reading(believed, disturbed)).unwrap();
        filter.update(&model, &measured).unwrap();
        let after = filter.mean();

        let across = |microteslas: f64| (microteslas / 21.0).to_degrees();
        let tangent = 43.0 / 21.0;
        let variances = [HEADING, tangent * TILT, across(BIAS), across(0.5)].map(|deviation| deviation * deviation);
        let gain = measured.degrees() / variances.iter().sum::<f64>();
        let change = to_ecef().raw().inverse() * after.boxminus(believed).fixed_rows::<3>(6);
        let [about_north, about_east, about_down] = change.map(f64::to_degrees).into();
        let bias = to_ecef().inverse() * (believed.attitude * after.mag_bias().unwrap());
        let is_close = |found: f64, expected: f64| (found / expected - 1.0).abs() < tolerance;
        assert!(is_close(about_down, gain * variances[0]), "{about_down}");
        assert!(is_close(about_north, -gain * variances[1] / tangent), "{about_north}");
        assert!(about_east.abs() < tolerance * about_north.abs(), "{about_east}");
        assert!(is_close(across(bias.si().y * 1e6), -gain * variances[2]), "{bias:?}");
        // The documentation says so.
        assert!(about_north.abs() < 0.1);
    }

    #[test]
    fn a_wrong_field_is_shared_between_heading_bias_and_tilt() {
        for [roll, pitch, heading] in ATTITUDES {
            let believed = with_mag_bias(&state_at(roll, pitch, heading), Vec3::zeros());
            let covariance = || Dense::new(covariance()).unwrap();
            assert_shares_the_error(Ekf::new(believed, covariance()).unwrap(), &believed, 1e-9);
            // A UKF looks at states that are the root of 19 deviations away, where the bias is 4.4 uT. There the angle
            // isn't proportional to the bias any more, by about the square of 4.4 over 21.
            let curvature = 19.0 * (BIAS / 21.0) * (BIAS / 21.0);
            assert_shares_the_error(Ukf::new(believed, covariance()).unwrap(), &believed, curvature);
        }
    }

    #[test]
    fn a_single_precision_filter_gets_the_same_numbers() {
        let believed = state_at(20.0, -10.0, 135.0);
        let bias = along_body(1.0, -2.0, 3.0);
        let truth = with_mag_bias(&turned(&believed, [0.01, 0.02, 0.3]), bias);
        let double: MagModel<f64> = model(&believed, field());
        let single: MagModel<f32> = MagModel::new(&believed.cast(), field(), microteslas(0.5)).unwrap();
        let measured = single.measured_turn(reading(&truth, field()) + bias).unwrap();
        assert!((f64::from(measured.radians()) - double.observe(&truth).radians()).abs() < 1e-6);
        assert!(single.observe(&truth.cast()).boxminus(&measured).x.abs() < 1e-6);
        let slopes = single.observation_jacobian(&truth.cast()).unwrap().map(f64::from);
        let expected = double.observation_jacobian(&truth).unwrap();
        assert!((slopes - expected).amax() < 1e-6 * expected.amax());
    }
}
