use estimate::FilterError;
use estimate::covariance::{Covariance as _, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::Ekf;
use estimate::manifold::Manifold;
use nalgebra::{Matrix3, SMatrix, SVector};
use uom::si::f64::{Angle, Length};
use uom::si::{angle, length};

use super::{Angles, FullStateEkf};
use crate::{
    Body, Covariance, EcefPoint, FixVelocity, Geodetic, GnssFix, InsFilter, LatitudeLongitude, NavState15, Ned,
    PositionModel, RollPitchHeading, Rot, Vec3,
};

fn place() -> Geodetic {
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    Geodetic::new(below, Length::new::<length::meter>(100.0)).unwrap()
}

/// A state at the place with this attitude, in degrees.
fn state_at(roll: f64, pitch: f64, heading: f64) -> NavState15<f64> {
    let angles = RollPitchHeading {
        roll: Angle::new::<angle::degree>(roll),
        pitch: Angle::new::<angle::degree>(pitch),
        heading: Angle::new::<angle::degree>(heading),
    };
    let attitude = place().ned_to_ecef() * Rot::<Body, Ned>::from_roll_pitch_heading(angles);
    NavState15::new(place().to_ecef(), Vec3::zeros(), attitude)
}

/// Sure of the position to 1 m, and of the attitude to this many degrees.
fn covariance(attitude_degrees: f64) -> Dense<f64, nalgebra::Const<15>> {
    let mut matrix = SMatrix::<f64, 15, 15>::identity() * 1e-6;
    matrix.fixed_view_mut::<3, 3>(0, 0).fill_diagonal(1.0);
    matrix
        .fixed_view_mut::<3, 3>(6, 6)
        .fill_diagonal(attitude_degrees.to_radians().powi(2));
    Dense::new(matrix).unwrap()
}

/// The position of an antenna 10 m ahead of the vehicle, as it is if the vehicle is at the place with this attitude,
/// known to 1 cm: it says where the nose points.
fn antenna_ahead(truth: &NavState15<f64>) -> (PositionModel<f64>, EcefPoint<f64>) {
    let lever_arm = Vec3::<Body, _>::forward_right_down::<length::meter>(10.0, 0.0, 0.0);
    let position = truth.position + truth.attitude * lever_arm;
    let fix = GnssFix {
        position,
        position_covariance: Covariance::from_standard_deviations::<length::meter>([0.01; 3]),
        has_height: true,
        velocity: FixVelocity::None,
    };
    (PositionModel::new(&fix, lever_arm).unwrap(), EcefPoint::new(position))
}

/// The angles of `state` in degrees.
fn degrees(state: &NavState15<f64>) -> [f64; 3] {
    let angles = (place().ned_to_ecef().inverse() * state.attitude).roll_pitch_heading();
    [angles.roll, angles.pitch, angles.heading].map(|angle| angle.get::<angle::degree>())
}

#[test]
fn it_can_run_an_ins() {
    const fn check<F: InsFilter<T, E, N>, T: nalgebra::RealField + Copy, const E: usize, const N: usize>() {}
    check::<FullStateEkf<f64, 0, 15>, f64, 0, 15>();
    check::<FullStateEkf<f32, 0, 15>, f32, 0, 15>();
    check::<FullStateEkf<f64, 4, 19>, f64, 4, 19>();
}

#[test]
fn the_jacobians_are_those_of_the_angles() {
    let state = state_at(20.0, -35.0, 110.0);
    let angles = Angles::of(&state).unwrap();
    let step = 1e-6;
    let mut numeric = Matrix3::zeros();
    for axis in 0..3 {
        let mut turn = SVector::<f64, 15>::zeros();
        turn[6 + axis] = step;
        let turned = Angles::of(&state.boxplus(&turn)).unwrap();
        numeric.set_column(axis, &((turned.angles - angles.angles) / step));
    }
    assert!(
        (numeric - angles.angles_by_turn()).norm() < 1e-5,
        "{numeric} {}",
        angles.angles_by_turn()
    );
    let both = angles.angles_by_turn() * angles.turn_by_angles();
    assert!((both - Matrix3::identity()).norm() < 1e-12);
}

#[test]
fn a_prediction_is_that_of_the_error_state_filter() {
    use uom::si::{acceleration, angular_velocity, magnetic_flux_density};

    use crate::{
        AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, ImuIncrement, InsNoise, MagBiasWalk, Micros,
        Motion, WindWalk,
    };
    let state = state_at(5.0, 10.0, 40.0);
    let mut full = FullStateEkf::new(state, covariance(2.0)).unwrap();
    let mut error = Ekf::new(state, covariance(2.0)).unwrap();
    let increment = ImuIncrement {
        angle: Vec3::<Body, _>::forward_right_down::<angle::radian>(1e-3, -2e-3, 3e-3),
        velocity: Vec3::<Body, _>::forward_right_down::<uom::si::velocity::meter_per_second>(0.01, 0.0, -0.098),
        interval: Micros(10_000),
    };
    let motion = Motion::corrected(None, &increment);
    let noise = InsNoise {
        accel: AccelNoise::per_root_hertz::<acceleration::standard_gravity>(175e-6),
        gyro: GyroNoise::per_root_hour::<angle::degree>(0.3),
        accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
        gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-5),
        baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
        mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.0),
        wind: WindWalk::LIGHT_TURBULENCE,
        blocks: crate::BlockNoise::DEFAULT,
    };
    full.predict(&noise, &motion).unwrap();
    error.predict(&noise, &motion).unwrap();
    assert_eq!(full.belief(), error.belief());
}

#[test]
fn a_small_update_is_nearly_that_of_the_error_state_filter() {
    let state = state_at(5.0, 10.0, 40.0);
    let (model, position) = antenna_ahead(&state_at(5.01, 10.01, 40.01));
    let mut full = FullStateEkf::new(state, covariance(2.0)).unwrap();
    let mut error = Ekf::new(state, covariance(2.0)).unwrap();
    let report = full.update(&model, &position).unwrap();
    let other = error.update(&model, &position).unwrap();
    assert!((report.nis() - other.nis()).abs() < 1e-12);
    let apart = full.belief().mean().boxminus(error.belief().mean());
    assert!(apart.norm() < 1e-6, "{apart}");
    let covariances = full.belief().covariance().dense() - error.belief().covariance().dense();
    assert!(covariances.norm() < 1e-6, "{}", covariances.norm());
}

/// With the nose 70° up and a heading that is 20° off, the two forms correct the attitude differently.
#[test]
fn a_large_update_with_the_nose_up_differs() {
    let state = state_at(0.0, 70.0, 0.0);
    let truth = state_at(0.0, 70.0, 20.0);
    let (model, position) = antenna_ahead(&truth);
    let mut full = FullStateEkf::new(state, covariance(20.0)).unwrap();
    let mut error = Ekf::new(state, covariance(20.0)).unwrap();
    full.update(&model, &position).unwrap();
    error.update(&model, &position).unwrap();
    let [full_roll, _, _] = degrees(full.belief().mean());
    let [error_roll, _, _] = degrees(error.belief().mean());
    assert!((full_roll - error_roll).abs() > 0.1, "{full_roll} {error_roll}");
}

#[test]
fn straight_up_it_refuses_an_update() {
    let state = state_at(0.0, 90.0, 0.0);
    let (model, position) = antenna_ahead(&state);
    let mut full = FullStateEkf::new(state, covariance(2.0)).unwrap();
    assert_eq!(full.update(&model, &position), Err(FilterError::Degenerate));
    assert_eq!(full.belief().mean(), &state);
    assert!(
        Ekf::new(state, covariance(2.0))
            .unwrap()
            .update(&model, &position)
            .is_ok()
    );
}
