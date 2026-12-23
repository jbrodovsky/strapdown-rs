//! What a filter predicts a magnetometer to measure: how far the vehicle is turned about the vertical.
//!
//! The filter's attitude says which way the vehicle is tilted. With that, the measured field is turned to north,
//! east and down, and only its horizontal part is used. If this part points elsewhere than that of the Earth's
//! field, the vehicle has turned about the vertical by the angle between the two, against what the filter's
//! attitude says. That angle is the measurement. It isn't a heading, which has no meaning when the vehicle points
//! straight up. The angle always has one.
//!
//! # The magnetometer's own turn
//!
//! Iron and currents on board, or an error in the Earth's field, turn what the magnetometer sees, and that looks as
//! if the vehicle had turned. The error stays about the same, so it doesn't average out. The filter estimates it as the
//! second extra state of its [`NavState`], and the measurement is the sum of both turns. A magnetometer alone can't
//! tell them apart. What the filter knew of the heading at the start can, and so can GNSS once the vehicle
//! accelerates.
//!
//! # What the model leaves out
//!
//! A magnetometer near a motor or above a steel roof reads a field that is wrong in strength and direction. If the
//! filter took it as three numbers, it would tilt the vehicle to explain them. So this model knows only turns about
//! the vertical, and nothing about tilt. That has a price, since the field points steeply into the ground in most
//! places: **an error in the filter's tilt turns the measured angle**. An error about the horizontal direction of
//! the field turns it by the tangent of the field's dip, times that error. The dip is 64 degrees at 45 degrees
//! north in Europe, so there it is twice the error in tilt, and more the nearer the magnetic poles are.
//!
//! The filter doesn't know of this, so it is too sure of its heading. In simulation, with a noise of 0.5 uT:
//!
//! - In hovers of 10 minutes, where the filter was told of twice the error that the magnetometer had, the square of the
//!   heading's error was on average 1.26 times the variance that the filter stated. A part of that isn't from the
//!   tilt, but from [standing still](crate::Ins#standing-still).
//! - In flights whose heading swung by 25 degrees to either side every 12 s, it was 2.2 times that variance, because
//!   there the tilt's error keeps changing. A [walk](crate::InsNoise::extra) of the magnetometer's turn of 0.2 to 0.4
//!   degrees per root second covers most of it, and leaves 1.1 to 1.2. In a hover, so large a walk loses the heading.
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
use crate::state::narrow;
use crate::{Body, Ecef, Geodetic, MagneticField, NavError, NavState, Ned, Rot, RotationVector, Vec3};

/// The least horizontal part of a field that shows a direction, in teslas. The World Magnetic Model calls the places
/// with less "blackout zones".
const LEAST_HORIZONTAL_FIELD: f64 = 2e-6;

/// Predicts how far a vehicle is turned about the vertical, against the attitude that the filter had.
///
/// It adds the magnetometer's own turn, the second extra state of the [`NavState`], which [`NavState::mag_turn`]
/// gives. A state without it has none, and then the measured turn is taken for that of the vehicle.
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
        Ok(Self {
            attitude: state.attitude,
            to_ned: Geodetic::from_ecef(&state.position)?.ned_to_ecef().inverse(),
            horizontal,
            noise: narrow(deviation * deviation),
        })
    }

    /// How far the vehicle is turned about the down axis if the magnetometer reads `measured`, from the attitude in
    /// the model. It is positive from north towards east. The magnetometer's own turn is still in it.
    ///
    /// `None` if the horizontal part of `measured` is under 2 uT, and shows no direction.
    pub fn measured_turn(&self, measured: Vec3<Body, MagneticField>) -> Option<So2<T>> {
        let measured = horizontal(self.to_ned * (self.attitude * measured))?;
        // The further the vehicle has turned to the right, the further to the left the field seems to point.
        let turn = libm::atan2(measured.perp(&self.horizontal), measured.dot(&self.horizontal));
        Some(So2::from_radians(narrow(turn)))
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
    fn observe(&self, state: &NavState<T, E, N>) -> So2<T> {
        let attitude = |attitude: Rot<Body, Ecef>| So3::<f64, Left>::from_unit_quaternion(*attitude.raw());
        let turn = attitude(state.attitude).boxminus(&attitude(self.attitude));
        let about_ned = self.to_ned * Vec3::<Ecef, RotationVector>::from_si(turn);
        let own_turn = state.mag_turn().unwrap_or_default();
        So2::from_radians(narrow(about_ned.si().z + own_turn.value))
    }

    fn measurement_noise(&self, _: &NavState<T, E, N>) -> Matrix1<T> {
        Matrix1::new(self.noise)
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> LinearizeMeasurement<NavState<T, E, N>> for MagModel<T> {
    fn observation_jacobian(&self, _: &NavState<T, E, N>) -> Result<SMatrix<T, 1, N>, FilterError> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        let down = self.to_ned.inverse().raw() * Vector3::z_axis();
        let mut jacobian = SMatrix::<f64, 1, N>::zeros();
        jacobian.fixed_view_mut::<1, 3>(0, 6).copy_from(&down.transpose());
        // The magnetometer's own turn is the second of the extra states, if there is one.
        if let Some(own_turn) = jacobian.get_mut(16) {
            *own_turn = 1.0;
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
    use estimate::model::GaussianMeasurement;
    use nalgebra::{RealField, SMatrix, SVector, Vector3};
    use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
    use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};

    use super::MagModel;
    use crate::process::{assert_jacobian_matches, sample_state};
    use crate::{
        Body, Ecef, Geodetic, InsFilter, MagneticField, Micros, NavError, NavState, NavState15, NavState16, NavState17,
        Ned, RollPitchHeading, Rot, StartSigmas, StartState, Vec3,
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
    fn turned(state: &NavState15<f64>, about_ned: [f64; 3]) -> NavState15<f64> {
        let mut delta = SVector::<f64, 15>::zeros();
        delta
            .fixed_rows_mut::<3>(6)
            .copy_from(&(to_ecef().raw() * Vector3::from(about_ned)));
        state.boxplus(&delta)
    }

    /// What a magnetometer without errors reads on a vehicle whose state is `truth`.
    fn reading(truth: &NavState15<f64>, field: Vec3<Ned, MagneticField>) -> Vec3<Body, MagneticField> {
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
        assert_jacobian_matches("magnetometer", &model);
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

    /// The state with 0, 1 or 2 extra states that is otherwise `state`.
    fn with_extra<const E: usize, const N: usize>(state: &NavState15<f64>, extra: [f64; E]) -> NavState<f64, E, N> {
        let mut with_extra = NavState::new(state.position, state.velocity, state.attitude);
        with_extra.extra = extra.into();
        with_extra
    }

    /// A magnetometer that shows the vehicle further to the right than it is sees the field further to the left.
    #[test]
    fn the_magnetometers_own_turn_adds_to_that_of_the_vehicle() {
        let off = 0.3;
        let (sin, cos) = f64::sin_cos(-off);
        let seen = along_ned(21.0 * cos - 1.5 * sin, 21.0 * sin + 1.5 * cos, 43.0);
        for [roll, pitch, heading] in ATTITUDES {
            let believed = state_at(roll, pitch, heading);
            let model = model(&believed, field());
            for turn in [0.0, 0.1, -3.0] {
                let truth = turned(&believed, [0.0, 0.0, turn]);
                let measured = model.measured_turn(reading(&truth, seen)).unwrap();
                assert!(So2::from_radians(turn + off).boxminus(&measured).x.abs() < 1e-9);

                let with_both: NavState17<f64> = with_extra(&truth, [70.0, off]);
                assert!(model.observe(&with_both).boxminus(&measured).x.abs() < 1e-9);
                // Without a state for it, the turn is taken as that of the vehicle.
                let with_bias: NavState16<f64> = with_extra(&truth, [70.0]);
                assert!(model.observe(&with_bias).boxminus(&So2::from_radians(turn)).x.abs() < 1e-9);
            }
        }
    }

    /// The UKF never asks for the Jacobian, so the prediction itself must not know about tilt.
    #[test]
    fn a_tilt_changes_no_prediction() {
        for [roll, pitch, heading] in ATTITUDES {
            let believed = state_at(roll, pitch, heading);
            let model = model(&believed, field());
            for (north, east) in [(0.5, 0.0), (0.0, -0.5), (0.3, 0.4)] {
                let tilted = model.observe(&turned(&believed, [north, east, 0.0]));
                assert!(tilted.radians().abs() < 1e-12, "{tilted:?}");
                let both = model.observe(&turned(&believed, [north, east, 0.2]));
                assert!((both.radians() - 0.2).abs() < 1e-12, "{both:?}");
            }
        }
    }

    /// The numbers in the documentation: what the model leaves out.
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
            assert!((about_north.abs() / 1e-4 - tangent).abs() < 1e-3, "{about_north}");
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

    /// The uncertainty of a filter that knows its tilt better than its heading.
    fn covariance<T: RealField + Copy>() -> SMatrix<T, 15, 15> {
        let start = StartState {
            time: Micros(0),
            position: sample_state().position,
            velocity: Vec3::zeros(),
            attitude: Rot::identity(),
            sigmas: StartSigmas {
                position: Length::new::<length::meter>(2.0),
                velocity: Velocity::new::<velocity::meter_per_second>(0.2),
                tilt: Angle::new::<angle::radian>(TILT),
                heading: Angle::new::<angle::radian>(HEADING),
                accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
                gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            },
        };
        start.covariance([]).unwrap()
    }

    /// Checks that `filter`, which believes that it is at `believed`, turns to where a disturbed field points, and
    /// doesn't tilt, though that field would fit better if it did.
    fn assert_turns_and_does_not_tilt<F: InsFilter<f64, 0, 15>>(mut filter: F, believed: &NavState15<f64>) {
        // The vehicle's motors add this to the Earth's field.
        let disturbed = field() + along_ned(-4.0, 6.0, 15.0);
        let model = model(believed, field());
        let measured = model.measured_turn(reading(believed, disturbed)).unwrap();
        filter.update(&model, &measured).unwrap();

        let to_ned = to_ecef().raw().inverse();
        let change = filter.mean().boxminus(believed);
        let about_ned = to_ned * change.fixed_rows::<3>(6).into_owned();
        let noise = 0.5 / 21.0_f64.hypot(1.5);
        let gain = HEADING * HEADING / (HEADING * HEADING + noise * noise);
        assert!((about_ned.z - gain * measured.radians()).abs() < 1e-9, "{about_ned}");
        assert!(about_ned.z.abs() > 0.1);
        assert!(about_ned.xy().amax() < 1e-9, "{about_ned}");

        let along_ned = to_ned.to_rotation_matrix();
        let attitude = filter.covariance().fixed_view::<3, 3>(6, 6).into_owned();
        let variances = (along_ned * attitude * along_ned.inverse()).diagonal();
        assert!((variances.x.sqrt() - TILT).abs() < 1e-9 && (variances.y.sqrt() - TILT).abs() < 1e-9);
        assert!((variances.z - HEADING * HEADING * (1.0 - gain)).abs() < 1e-9);
    }

    #[test]
    fn a_disturbed_field_turns_the_vehicle_and_does_not_tilt_it() {
        for [roll, pitch, heading] in ATTITUDES {
            let believed = state_at(roll, pitch, heading);
            let covariance = || Dense::new(covariance()).unwrap();
            assert_turns_and_does_not_tilt(Ekf::new(believed, covariance()).unwrap(), &believed);
            assert_turns_and_does_not_tilt(Ukf::new(believed, covariance()).unwrap(), &believed);
        }
    }

    #[test]
    fn a_single_precision_filter_gets_the_same_numbers() {
        let believed = state_at(20.0, -10.0, 135.0);
        let truth = turned(&believed, [0.0, 0.0, 0.3]);
        let single: MagModel<f32> = MagModel::new(&believed.cast(), field(), microteslas(0.5)).unwrap();
        let measured = single.measured_turn(reading(&truth, field())).unwrap();
        assert!((measured.radians() - 0.3).abs() < 1e-6);
        assert!((single.observe(&truth.cast()).radians() - 0.3).abs() < 1e-6);
    }
}
