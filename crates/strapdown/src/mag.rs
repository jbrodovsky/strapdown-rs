//! What a filter predicts a magnetometer to measure: how far the vehicle is turned about the vertical.
//!
//! The filter's attitude says which way the vehicle is tilted. With that, the measured field is turned to north,
//! east and down, and only its horizontal part is used. If this part points elsewhere than that of the Earth's
//! field, the vehicle seems to have turned about the vertical by the angle between the two, against what the filter's
//! attitude says. That angle is the measurement. It isn't a heading, which has no meaning when the vehicle points
//! straight up. The angle always has one.
//!
//! The prediction for a state is the sum of two turns: that of the vehicle about the vertical, and the one that the
//! magnetometer's bias makes it seem to have. The second is the part of the bias across the Earth's horizontal field,
//! over the strength of that field. At 45 degrees north, 1 uT across 21 uT is 2.7 degrees.
//!
//! # What the bias covers
//!
//! Iron and currents on board add a field that turns with the vehicle. That is the magnetometer's bias, three of the
//! [extra states](NavState#extra-states) of a [`NavState`]. It doesn't average out, and while the vehicle keeps its
//! heading, the magnetometer alone can't tell it from a turn. When the vehicle turns, it can.
//!
//! **The prediction is only right for a small bias**, because it leaves out that a bias along the field changes the
//! field's strength. For 1 uT across and as much along, it is 0.13 degrees off. For 5 uT it is 0.25 degrees off if all
//! of the bias is across, but 3.7 if as much is along. The filter is then far too sure of the bias, so calibrate the
//! magnetometer first.
//!
//! **The bias doesn't cover an error in the Earth's field itself**, which stays where it is when the vehicle turns. It
//! turns the heading by as much as the direction of the field is wrong. With a world magnetic model that is typically
//! under a degree, but steel in the ground or in a building can make it any angle.
//!
//! # What the model leaves out
//!
//! **An error in the filter's tilt turns the measurement too**, by the tangent of the field's dip times that error.
//! That is twice the error at 45 degrees north. The prediction leaves this out, because a filter that knows of it
//! corrects its tilt with the magnetometer: in simulated hovers, a motor that added 5 uT to the field then tilted the
//! vehicle by 5 degrees, and without it by 0.1.
//!
//! **A filter that is told only the noise of the magnetometer therefore has a normalised innovation squared above 1**,
//! and the more so the steeper the field and the quieter the magnetometer. In simulated weaves with a noise of
//! 0.25 uT and no allowance, it was about 1.0 at the magnetic equator, 1.03 at 45 degrees north and 1.1 at 65 degrees
//! north. With the 0.015 uT of a good magnetometer it was about 12 at 45 degrees north. The numbers are those of one
//! motion and one set of sensors, and move in the second decimal with another. That is this omission and no fault of
//! the samples.
//!
//! **So the noise has to allow for it.** An [`Ins`](crate::Ins) adds
//! [`unmodeled_magnetic_field`](crate::InsConfig::unmodeled_magnetic_field) to the noise of each sample. With a noise
//! of 0.5 uT and nothing else, a filter is soon too sure of its heading, of the magnetometer's bias and of the
//! gyroscope's bias about the vertical while the vehicle keeps turning. After a minute along a simulated weave, it
//! stated 0.20 degrees for its heading and was 0.29 off. With 5 uT more, it stated 0.29 and was 0.30 off.
//!
//! **The heading follows a change of the field on board** while the vehicle keeps its heading. In simulated hovers,
//! 5 uT across the Earth's field turned it by 3 degrees in 10 s and by 11 in a minute. In the end it is 13 degrees off,
//! and **the filter still states 1.75.** It rejects none of the samples either. So in a hover, neither the stated
//! deviation nor the reports show that the heading is wrong. If the vehicle then accelerates, it can also [cost
//! position](crate::InsConfig::unmodeled_magnetic_field).
//!
//! # With an unscented filter
//!
//! A UKF tries out states as far away as the square root of the number of states times each deviation: 4.4 deviations
//! for the 19 states of a filter with both biases. If one of them turns the prediction by more than half a circle, the
//! filter takes it for a turn the other way. An EKF has no such limits.
//!
//! - **The deviation of the magnetometer's bias has to stay under 0.72 of the Earth's horizontal field**: 15 uT where
//!   that is 21 uT. Beyond it, the filter corrects the bias in the wrong direction.
//! - **That of the heading should stay under 41 degrees.** Beyond it, the filter still turns the right way, but not as
//!   far as an EKF: with 1 uT for the bias, it turned 1% less at 60 degrees, and 20% less at 80. In simulated weaves
//!   that started 90 degrees off, a UKF that was told 60 was right within 10 s, and one that was told 80 was not.
//!
//! # Near the magnetic poles
//!
//! The horizontal part vanishes there. Below 2 uT, where the World Magnetic Model says that compasses can't be
//! relied on, there is no measurement.
//!
//! The noise is in rad^2, because `estimate` calculates with plain numbers.

use estimate::FilterError;
use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use estimate::manifold::so3::{Left, So3};
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Matrix1, RealField, SMatrix, Vector2, Vector3};
use uom::si::f64::MagneticFluxDensity;

use crate::error::check_more_than_zero;
use crate::gnss::is_finite;
use crate::state::{Groups, narrow};
use crate::{Body, Ecef, Geodetic, MagneticField, NavError, NavState, Ned, Rot, RotationVector, Vec3};

/// The least horizontal part of a field that shows a direction, in teslas. The World Magnetic Model calls the places
/// with less "blackout zones".
const LEAST_HORIZONTAL_FIELD: f64 = 2e-6;

/// Predicts how far a vehicle is turned about the vertical, against the attitude that the filter had.
///
/// [`NavState::mag_bias`] is the magnetometer's bias. A state without it has none, and then the field is taken as it
/// is.
///
/// The [module](self) says what this measures and what it leaves out. A model is for one update: make a new one from
/// the filter's state for each sample.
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
    /// The filter's attitude, from which the turn is counted.
    attitude: Rot<Body, Ecef>,
    /// From the Earth-fixed axes to north, east and down at the filter's position.
    to_ned: Rot<Ecef, Ned>,
    /// The Earth's field along north and east, in teslas.
    horizontal: Vector2<f64>,
    /// The variance of the measured turn, in rad^2.
    noise: T,
}

impl<T: RealField + Copy> MagModel<T> {
    /// The model for a filter whose mean is `state`, where the Earth's field is `field`. `sigma` is the standard
    /// deviation, on each axis, of everything that makes the magnetometer wrong but its bias: its noise and [what the
    /// model leaves out](self#what-the-model-leaves-out).
    ///
    /// The deviation of the measured turn, in radians, is that divided by the horizontal part of `field`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if one of the numbers is a NaN or an infinity. Returns [`NavError::Invalid`]
    /// if `sigma` is not more than zero, or if the horizontal part of `field` is under 2 uT. Returns
    /// [`NavError::NearEarthCentre`] if the state is within 50 km of the Earth's centre.
    pub fn new<const E: usize, const N: usize, const B: u32>(
        state: &NavState<T, E, N, B>,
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
        Ok(Self {
            attitude: state.attitude,
            to_ned: Geodetic::from_ecef(&state.position)?.ned_to_ecef().inverse(),
            horizontal,
            noise: narrow(deviation * deviation),
        })
    }

    /// How far the vehicle is turned about the down axis if the magnetometer reads `measured`, from the attitude in
    /// the model. It is positive from north towards east. What the magnetometer's bias does to it is still in it.
    ///
    /// `None` if the horizontal part of `measured` is under 2 uT, and shows no direction.
    pub fn measured_turn(&self, measured: Vec3<Body, MagneticField>) -> Option<So2<T>> {
        let measured = horizontal(self.to_ned * (self.attitude * measured))?;
        // The further the vehicle has turned to the right, the further to the left the field seems to point.
        let turn = libm::atan2(measured.perp(&self.horizontal), measured.dot(&self.horizontal));
        Some(So2::from_radians(narrow(turn)))
    }

    /// By how many radians a bias of one tesla along each body axis turns the measurement: its part across the Earth's
    /// horizontal field, to the left, over the strength of that field.
    fn turn_by_bias(&self) -> Vector3<f64> {
        let across = Vector3::new(self.horizontal.y, -self.horizontal.x, 0.0) / self.horizontal.norm_squared();
        self.attitude.raw().inverse() * (self.to_ned.raw().inverse() * across)
    }
}

/// The part of `field` along north and east, in teslas, or `None` if it is too weak to show a direction.
pub(crate) fn horizontal(field: Vec3<Ned, MagneticField>) -> Option<Vector2<f64>> {
    Some(field.si().xy()).filter(|horizontal| horizontal.norm() >= LEAST_HORIZONTAL_FIELD)
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> MeasurementModel<NavState<T, E, N, B>>
    for MagModel<T>
{
    type Z = So2<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> GaussianMeasurement<NavState<T, E, N, B>>
    for MagModel<T>
{
    fn observe(&self, state: &NavState<T, E, N, B>) -> So2<T> {
        let attitude = |attitude: Rot<Body, Ecef>| So3::<f64, Left>::from_unit_quaternion(*attitude.raw());
        let turn = attitude(state.attitude).boxminus(&attitude(self.attitude));
        let about_ned = self.to_ned * Vec3::<Ecef, RotationVector>::from_si(turn);
        let by_bias = state.mag_bias().map_or(0.0, |bias| self.turn_by_bias().dot(bias.si()));
        So2::from_radians(narrow(about_ned.si().z + by_bias))
    }

    fn measurement_noise(&self, _: &NavState<T, E, N, B>) -> Matrix1<T> {
        Matrix1::new(self.noise)
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> LinearizeMeasurement<NavState<T, E, N, B>>
    for MagModel<T>
{
    fn observation_jacobian(&self, _: &NavState<T, E, N, B>) -> Result<SMatrix<T, 1, N>, FilterError> {
        let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
        let down = self.to_ned.inverse().raw() * Vector3::z_axis();
        let mut jacobian = SMatrix::<f64, 1, N>::zeros();
        jacobian.fixed_view_mut::<1, 3>(0, 6).copy_from(&down.transpose());
        if let Some(start) = Groups::chosen::<N, B>().mag {
            jacobian
                .fixed_view_mut::<1, 3>(0, start)
                .copy_from(&self.turn_by_bias().transpose());
        }
        Ok(jacobian.map(narrow))
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use estimate::covariance::Dense;
    use estimate::gaussian::{Ekf, Ukf};
    use estimate::manifold::Manifold;
    use estimate::manifold::so2::So2;
    use estimate::model::{GaussianMeasurement, LinearizeMeasurement};
    use nalgebra::{SMatrix, SVector, Vector2, Vector3};
    use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
    use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};

    use super::MagModel;
    use crate::process::{assert_jacobian_matches, sample_state};
    use crate::{
        Body, Ecef, Geodetic, InsFilter, MagneticField, Micros, NavError, NavState, NavState15, NavState19, Ned,
        RollPitchHeading, Rot, StartBiases, StartSigmas, StartState, Vec3,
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
        NavState::new(state.position, state.velocity, state.attitude)
            .with_baro_bias(Length::new::<length::meter>(70.0))
            .with_mag_bias(bias)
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

    #[test]
    fn the_jacobian_matches_differences() {
        let model: MagModel<f64> = MagModel::new(&sample_state(), field(), microteslas(0.5)).unwrap();
        assert_jacobian_matches!("magnetometer", &model);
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

    /// A field that is too far to the right makes the vehicle seem to have turned to the left.
    #[test]
    fn the_bias_turns_the_prediction_by_its_part_across_the_field() {
        for [roll, pitch, heading] in ATTITUDES {
            let believed = state_at(roll, pitch, heading);
            // The horizontal part is 25 uT.
            let model = model(&believed, along_ned(20.0, -15.0, 43.0));
            for turn in [0.0, 0.1, -3.0] {
                let predicted = |bias| {
                    let bias = believed.attitude.inverse() * (to_ecef() * bias);
                    let state = with_mag_bias(&turned(&believed, [0.0, 0.0, turn]), bias);
                    model.observe(&state).boxminus(&So2::from_radians(turn)).x
                };
                // 5 uT to the right of the field, and then to the left.
                assert!((predicted(along_ned(3.0, 4.0, 0.0)) + 0.2).abs() < 1e-9);
                assert!((predicted(along_ned(-3.0, -4.0, 0.0)) - 0.2).abs() < 1e-9);
                // Along the field, or along down, a bias turns nothing.
                assert!(predicted(along_ned(4.0, -3.0, 30.0)).abs() < 1e-9);
            }
        }
    }

    /// The numbers in the documentation: how far the prediction is off, since it is linear in the bias.
    #[test]
    fn the_prediction_is_right_for_a_small_bias() {
        let believed = state_at(5.0, -3.0, 70.0);
        // Its horizontal part points to the north.
        let field = along_ned(21.0, 0.0, 43.0);
        let model = model(&believed, field);
        let off = |bias| {
            let bias = believed.attitude.inverse() * (to_ecef() * bias);
            let measured = model.measured_turn(reading(&believed, field) + bias).unwrap();
            let predicted = model.observe(&with_mag_bias(&believed, bias));
            predicted.boxminus(&measured).x.to_degrees().abs()
        };
        assert!((off(along_ned(0.0, 5.0, 0.0)) - 0.25).abs() < 0.01);
        assert!((off(along_ned(1.0, 1.0, 0.0)) - 0.13).abs() < 0.01);
        assert!((off(along_ned(-5.0, 5.0, 0.0)) - 3.7).abs() < 0.1);
    }

    #[test]
    fn a_state_without_the_magnetometers_bias_has_none() {
        fn assert_has_no_bias<const E: usize, const N: usize>(believed: &NavState15<f64>) {
            let state: NavState<f64, E, N> = NavState::new(believed.position, believed.velocity, believed.attitude);
            let state = state
                .with_baro_bias(Length::new::<length::meter>(3.0))
                .with_mag_bias(along_body(10.0, 10.0, 10.0));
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
    }

    /// The UKF never asks for the Jacobian, so the prediction itself must not know about tilt.
    #[test]
    fn a_tilt_changes_no_prediction() {
        for [roll, pitch, heading] in ATTITUDES {
            let believed = state_at(roll, pitch, heading);
            let model = model(&believed, field());
            let predicted = |about_ned| {
                let state = with_mag_bias(&turned(&believed, about_ned), along_body(1.0, -2.0, 3.0));
                model.observe(&state).radians()
            };
            let level = predicted([0.0; 3]);
            for (north, east) in [(0.5, 0.0), (0.0, -0.5), (0.3, 0.4)] {
                assert!((predicted([north, east, 0.0]) - level).abs() < 1e-12);
                assert!((predicted([north, east, 0.2]) - level - 0.2).abs() < 1e-12);
            }
        }
    }

    /// The number in the documentation: what the prediction leaves out.
    #[test]
    fn an_error_in_tilt_turns_the_measurement_by_the_tangent_of_the_dip() {
        // Its horizontal part points to the north.
        let field = along_ned(21.0, 0.0, 43.0);
        let believed = state_at(5.0, -3.0, 70.0);
        let measured = |about_ned| {
            let truth = turned(&believed, about_ned);
            model(&believed, field).measured_turn(reading(&truth, field)).unwrap()
        };
        let tangent = 43.0 / 21.0;
        assert!((f64::atan(tangent).to_degrees() - 64.0).abs() < 0.1);
        for tilt in [1e-4, -1e-4] {
            let about_north = measured([tilt, 0.0, 0.0]).radians();
            assert!((about_north / tilt + tangent).abs() < 1e-3, "{about_north}");
            assert!(measured([0.0, tilt, 0.0]).radians().abs() < 1e-9);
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

    /// Updates `filter`, which believes that the vehicle is level and heads north, with a sample that shows a turn of
    /// 11 degrees to the right. Returns how far it turns to the right, in degrees, and by how much more it takes the
    /// magnetometer to be off to the left, in microteslas.
    fn turn_and_bias<F: InsFilter<f64, 4, 19>>(mut filter: F) -> Vector2<f64> {
        let (before, earth) = (filter.mean(), along_ned(21.0, 0.0, 43.0));
        let model = MagModel::new(&before, earth, microteslas(0.5)).unwrap();
        let measured = model.measured_turn(along_body(21.0, -4.0, 43.0)).unwrap();
        filter.update(&model, &measured).unwrap();
        let change = filter.mean().boxminus(&before);
        let turn = to_ecef().raw().inverse() * change.fixed_rows::<3>(6).into_owned();
        Vector2::new(turn.z.to_degrees(), -1e6 * change[17])
    }

    /// What an EKF and a UKF make of it, for these deviations of the heading in degrees and of the bias in
    /// microteslas. They believe in a bias that cancels the horizontal part of the Earth's field.
    fn with_ekf_and_ukf(heading: f64, mag_bias: f64) -> [Vector2<f64>; 2] {
        let state = with_mag_bias(&state_at(0.0, 0.0, 0.0), along_body(-21.0, 0.0, 0.0));
        let covariance = || Dense::new(covariance(heading.to_radians(), mag_bias)).unwrap();
        [
            turn_and_bias(Ekf::new(state, covariance()).unwrap()),
            turn_and_bias(Ukf::new(state, covariance()).unwrap()),
        ]
    }

    /// Also if the bias may be nearly as large as the horizontal part of the Earth's field, and is believed to cancel
    /// it. The model is linear in the turn and in the bias, so both filters should do the same.
    #[test]
    fn a_large_bias_leaves_a_prediction() {
        for (heading, mag_bias) in [(6.0, 1.0), (41.0, 1.0), (6.0, 15.0), (41.0, 15.0)] {
            let [ekf, ukf] = with_ekf_and_ukf(heading, mag_bias);
            assert!((ekf - ukf).amax() < 1e-6, "{heading}, {mag_bias}: {ekf} {ukf}");
            assert!(ekf.x > 0.0 && ekf.y > 0.0, "{heading}, {mag_bias}: {ekf}");
        }
    }

    /// The limit of the bias in the documentation. Beyond it, a UKF corrects the bias the wrong way.
    #[test]
    fn a_ukf_goes_wrong_where_the_documentation_says_so() {
        let [ekf, ukf] = with_ekf_and_ukf(6.0, 16.0);
        assert!(ekf.y > 3.0 && ukf.y < -3.0, "{ekf} {ukf}");
    }

    /// The numbers in the documentation. `estimate` before 0.5 turned the vehicle the wrong way from 42 degrees on.
    #[test]
    fn a_ukf_that_hardly_knows_its_heading_turns_the_right_way_but_less() {
        for (heading, least, most) in [
            (42.0, 0.99, 1.0),
            (60.0, 0.98, 0.99),
            (80.0, 0.79, 0.82),
            (180.0, 0.9, 1.0),
        ] {
            let [ekf, ukf] = with_ekf_and_ukf(heading, 1.0);
            let share = ukf.x / ekf.x;
            assert!(least < share && share < most, "{heading}: {share}");
        }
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

    /// The deviations of the tilt and of the heading before an update, in radians.
    const TILT: f64 = 0.02;
    const HEADING: f64 = 0.1;

    /// The uncertainty of a filter that knows its tilt better than its heading. The deviation of the heading is in
    /// radians, and that of the magnetometer's bias on each axis in microteslas.
    fn covariance(heading: f64, mag_bias: f64) -> SMatrix<f64, 19, 19> {
        let start = StartState {
            time: Micros(0),
            position: sample_state().position,
            velocity: Vec3::zeros(),
            attitude: to_ecef() * Rot::level_north(),
            biases: StartBiases::default(),
            sigmas: StartSigmas {
                position: Length::new::<length::meter>(2.0),
                velocity: Velocity::new::<velocity::meter_per_second>(0.2),
                tilt: Angle::new::<angle::radian>(TILT),
                heading: Angle::new::<angle::radian>(heading),
                accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
                gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
                baro_bias: Length::new::<length::meter>(100.0),
                mag_bias: microteslas(mag_bias),
            },
        };
        start.covariance().unwrap()
    }

    /// Checks that `filter`, which believes that it is at `believed`, shares a disturbance between its heading and the
    /// bias of the magnetometer by how uncertain each is, and doesn't tilt.
    fn assert_turns_and_does_not_tilt<F: InsFilter<f64, 4, 19>>(mut filter: F, believed: &NavState19<f64>) {
        // The vehicle's motors add this to the Earth's field, whose horizontal part is 25 uT.
        let (earth, added) = (along_ned(20.0, -15.0, 43.0), along_ned(-4.0, 6.0, 15.0));
        let model = MagModel::new(believed, earth, microteslas(0.5)).unwrap();
        let measured = model.measured_turn(reading(believed, earth + added)).unwrap();
        filter.update(&model, &measured).unwrap();

        let variances = [HEADING, 2.0 / 25.0, 0.5 / 25.0].map(|deviation| deviation * deviation);
        let gain = measured.radians() / variances.iter().sum::<f64>();
        let to_ned = to_ecef().raw().inverse();
        let change = to_ned * filter.mean().boxminus(believed).fixed_rows::<3>(6).into_owned();
        assert!((change.z - gain * variances[0]).abs() < 1e-9, "{change}");
        // The disturbance is large against what the filter knows of the tilt.
        assert!(change.z.abs() > 3.0 * TILT);
        assert!(change.xy().amax() < 1e-9, "{change}");
        // To the right of the field is east and a little north.
        let bias = to_ecef().inverse() * (believed.attitude * filter.mean().mag_bias().unwrap());
        let across = Vector3::new(0.6, 0.8, 0.0) * (-25e-6 * gain * variances[1]);
        assert!((bias.si() - across).amax() < 1e-15, "{bias:?}");

        let along_ned = to_ned.to_rotation_matrix();
        let attitude = filter.covariance().fixed_view::<3, 3>(6, 6).into_owned();
        let tilts = (along_ned * attitude * along_ned.inverse()).diagonal().xy();
        assert!(tilts.iter().all(|variance| (variance.sqrt() - TILT).abs() < 1e-9));
    }

    #[test]
    fn a_disturbed_field_turns_the_vehicle_and_does_not_tilt_it() {
        for [roll, pitch, heading] in ATTITUDES {
            let believed = with_mag_bias(&state_at(roll, pitch, heading), Vec3::zeros());
            let covariance = || Dense::new(covariance(HEADING, 2.0)).unwrap();
            assert_turns_and_does_not_tilt(Ekf::new(believed, covariance()).unwrap(), &believed);
            assert_turns_and_does_not_tilt(Ukf::new(believed, covariance()).unwrap(), &believed);
        }
    }

    #[test]
    fn a_single_precision_filter_gets_the_same_numbers() {
        let believed = state_at(20.0, -10.0, 135.0);
        let bias = along_body(1.0, -2.0, 3.0);
        let truth = with_mag_bias(&turned(&believed, [0.0, 0.0, 0.3]), bias);
        let double: MagModel<f64> = model(&believed, field());
        let single: MagModel<f32> = MagModel::new(&believed.cast(), field(), microteslas(0.5)).unwrap();
        let field = reading(&truth, field()) + bias;
        let (measured, expected) = (
            single.measured_turn(field).unwrap(),
            double.measured_turn(field).unwrap(),
        );
        assert!((f64::from(measured.radians()) - expected.radians()).abs() < 1e-6);
        let (predicted, expected) = (single.observe(&truth.cast()), double.observe(&truth));
        assert!((f64::from(predicted.radians()) - expected.radians()).abs() < 1e-6);
        let slopes = single.observation_jacobian(&truth.cast()).unwrap().map(f64::from);
        let expected = double.observation_jacobian(&truth).unwrap();
        assert!((slopes - expected).amax() < 1e-6 * expected.amax());
    }
}
