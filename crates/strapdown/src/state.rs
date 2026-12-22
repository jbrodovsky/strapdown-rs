//! The navigation state and its Earth-frame mechanization.
//!
//! Position and velocity are relative to the Earth and resolved in [`Ecef`], and the attitude
//! takes the body axes to the Earth-fixed axes (Groves section 5.3).

use estimate::manifold::so3::{Left, So3};
use estimate::manifold::{Manifold, Tangent};
use nalgebra::allocator::Allocator;
use nalgebra::{Const, DefaultAllocator, Matrix3, OMatrix, RealField, SVector, UnitQuaternion, Vector3};

use crate::{Body, Ecef, Motion, Rot, Vec3, earth_rate, gravity};

/// Below this angle, in radians, the reset Jacobian's coefficients come from their series: the
/// closed forms lose digits to cancellation there.
const SERIES_ANGLE: f64 = 1e-3;

/// The state of the navigation system.
///
/// Position, velocity and attitude are always `f64`. The sensor biases and the `E` extra states
/// have the filter's scalar type `T`. `N` is the number of dimensions of the error state and must
/// be `15 + E`: three each for position, velocity, attitude, accelerometer bias and gyroscope
/// bias, then the extra states. [`mechanize`], [`cast`](Self::cast), the [`Manifold`] operators
/// and the process models do not compile otherwise.
///
/// # Error state
///
/// As a [`Manifold`], the state takes an error of `N` elements in the order position, velocity,
/// attitude, accelerometer bias, gyroscope bias, extra states. All but the attitude add. The
/// attitude error `psi` is a rotation vector about the Earth-fixed axes: `q+ = Exp(psi) q`.
///
/// ```compile_fail,E0080
/// use strapdown::nalgebra::{SVector, Vector3};
/// use strapdown::{Motion, NavState, Rot, Vec3, mechanize};
///
/// // One extra state needs 16 dimensions, not 15.
/// let state: NavState<f64, 1, 15> = NavState {
///     position: Vec3::new(6_378_137.0, 0.0, 0.0),
///     velocity: Vec3::zeros(),
///     attitude: Rot::identity(),
///     accel_bias: Vector3::zeros(),
///     gyro_bias: Vector3::zeros(),
///     extra: SVector::zeros(),
/// };
/// let motion = Motion { rotation: Vec3::zeros(), velocity: Vec3::zeros(), seconds: 0.01 };
/// mechanize(&state, &motion);
/// ```
///
/// ```compile_fail,E0080
/// use strapdown::estimate::manifold::Manifold;
/// use strapdown::nalgebra::{SVector, Vector3};
/// use strapdown::{NavState, Rot, Vec3};
///
/// let state: NavState<f64, 1, 15> = NavState {
///     position: Vec3::new(6_378_137.0, 0.0, 0.0),
///     velocity: Vec3::zeros(),
///     attitude: Rot::identity(),
///     accel_bias: Vector3::zeros(),
///     gyro_bias: Vector3::zeros(),
///     extra: SVector::zeros(),
/// };
/// state.boxplus(&SVector::zeros());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavState<T: RealField + Copy, const E: usize, const N: usize> {
    /// Position, in metres.
    pub position: Vec3<Ecef>,
    /// Velocity relative to the Earth, in m/s.
    pub velocity: Vec3<Ecef>,
    /// The rotation from the body axes to the Earth-fixed axes.
    pub attitude: Rot<Body, Ecef>,
    /// Accelerometer bias in body axes, in m/s^2: what the sensor reads above the truth.
    pub accel_bias: Vector3<T>,
    /// Gyroscope bias in body axes, in rad/s: what the sensor reads above the truth.
    pub gyro_bias: Vector3<T>,
    /// Further states, which the mechanization holds constant.
    pub extra: SVector<T, E>,
}

/// A [`NavState`] with no extra states.
pub type NavState15<T> = NavState<T, 0, 15>;

/// A [`NavState`] with one extra state.
pub type NavState16<T> = NavState<T, 1, 16>;

impl<T: RealField + Copy, const E: usize, const N: usize> NavState<T, E, N> {
    /// Fails the build if `N` is not the number of error states. Every function that relies on
    /// `N` names this constant.
    pub(crate) const DIMENSIONS_AGREE: () = assert!(N == 15 + E, "a NavState needs N == 15 + E");

    /// This state with its biases and extra states converted to the scalar type `U`, for example
    /// to compare an `f32` filter with `f64` truth.
    pub fn cast<U: RealField + Copy>(&self) -> NavState<U, E, N> {
        let () = Self::DIMENSIONS_AGREE;
        NavState {
            position: self.position,
            velocity: self.velocity,
            attitude: self.attitude,
            accel_bias: self.accel_bias.map(wide).map(narrow),
            gyro_bias: self.gyro_bias.map(wide).map(narrow),
            extra: self.extra.map(wide).map(narrow),
        }
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> Manifold for NavState<T, E, N> {
    type Scalar = T;
    type Dim = Const<N>;

    fn boxplus(&self, delta: &Tangent<Self>) -> Self {
        let () = Self::DIMENSIONS_AGREE;
        let part = |start| delta.fixed_rows::<3>(start).into_owned();
        let turn: Vector3<f64> = part(6).map(wide);
        let attitude = So3::<f64, Left>::from_unit_quaternion(*self.attitude.raw()).boxplus(&turn);
        Self {
            position: self.position + Vec3::from_raw(part(0).map(wide)),
            velocity: self.velocity + Vec3::from_raw(part(3).map(wide)),
            attitude: Rot::from_raw(*attitude.unit_quaternion()),
            accel_bias: self.accel_bias + part(9),
            gyro_bias: self.gyro_bias + part(12),
            extra: self.extra + delta.fixed_rows::<E>(15),
        }
    }

    fn boxminus(&self, base: &Self) -> Tangent<Self> {
        let () = Self::DIMENSIONS_AGREE;
        // The large coordinates are subtracted in `f64`, and only the differences narrowed.
        let attitude = |state: &Self| So3::<f64, Left>::from_unit_quaternion(*state.attitude.raw());
        let position = (self.position - base.position).raw().map(narrow);
        let velocity = (self.velocity - base.velocity).raw().map(narrow);
        let turn = attitude(self).boxminus(&attitude(base)).map(narrow);
        let mut error = SVector::<T, N>::zeros();
        error.fixed_rows_mut::<3>(0).copy_from(&position);
        error.fixed_rows_mut::<3>(3).copy_from(&velocity);
        error.fixed_rows_mut::<3>(6).copy_from(&turn);
        error
            .fixed_rows_mut::<3>(9)
            .copy_from(&(self.accel_bias - base.accel_bias));
        error
            .fixed_rows_mut::<3>(12)
            .copy_from(&(self.gyro_bias - base.gyro_bias));
        error.fixed_rows_mut::<E>(15).copy_from(&(self.extra - base.extra));
        error
    }

    /// Exact, so that filters need not difference coordinates as large as these: the identity,
    /// except for the attitude block.
    fn reset_jacobian(&self, correction: &Tangent<Self>) -> Option<OMatrix<T, Const<N>, Const<N>>>
    where
        DefaultAllocator: Allocator<Const<N>, Const<N>>,
    {
        let () = Self::DIMENSIONS_AGREE;
        let turn = correction.fixed_rows::<3>(6).into_owned().map(wide);
        let mut jacobian = OMatrix::<T, Const<N>, Const<N>>::identity();
        jacobian
            .fixed_view_mut::<3, 3>(6, 6)
            .copy_from(&left_jacobian(&turn).map(narrow));
        Some(jacobian)
    }
}

/// The derivative of `Log(Exp(turn + error) Exp(turn)^-1)` with respect to `error`, at zero: the
/// left Jacobian of the rotation group. `estimate`'s `So3` does not provide it.
fn left_jacobian(turn: &Vector3<f64>) -> Matrix3<f64> {
    let angle = turn.norm();
    let squared = angle * angle;
    let (first, second) = if angle < SERIES_ANGLE {
        (0.5 - squared / 24.0, 1.0 / 6.0 - squared / 120.0)
    } else {
        let (sine, cosine) = libm::sincos(angle);
        ((1.0 - cosine) / squared, (angle - sine) / (squared * angle))
    };
    let cross = turn.cross_matrix();
    Matrix3::identity() + cross * first + cross * cross * second
}

/// `value` as an `f64`.
pub(crate) fn wide<T: RealField>(value: T) -> f64 {
    // `RealField` promises this conversion. It is exact for `f32` and `f64`, so the check that
    // "unchecked" skips has nothing to find.
    nalgebra::convert_unchecked(value)
}

/// `value` rounded to the filter's scalar type.
pub(crate) fn narrow<T: RealField>(value: f64) -> T {
    nalgebra::convert(value)
}

/// The state at the end of the interval of `motion`, starting from `state`.
///
/// The state's biases are removed from the motion first, and are themselves held constant, as
/// are the extra states. Everything is computed in `f64`.
pub fn mechanize<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    motion: &Motion,
) -> NavState<T, E, N> {
    let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
    let seconds = motion.seconds;
    let (rotation, velocity_change) = remove_biases(state, motion);
    // The specific force is turned into the Earth-fixed axes at the middle of the interval, to
    // first order in the Earth's rotation.
    let turned = state.attitude * velocity_change;
    let specific_force_change = turned - earth_rate().cross(turned) * (seconds / 2.0);
    let velocity = advance_velocity(state, specific_force_change, seconds);
    NavState {
        position: state.position + (state.velocity + velocity) * (seconds / 2.0),
        velocity,
        attitude: advance_attitude(state.attitude, rotation, seconds),
        ..*state
    }
}

/// The rotation and velocity change of `motion` with the biases of `state` taken out.
fn remove_biases<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    motion: &Motion,
) -> (Vec3<Body>, Vec3<Body>) {
    let bias_turn = Vec3::<Body>::from_raw(state.gyro_bias.map(wide)) * motion.seconds;
    let bias_change = Vec3::<Body>::from_raw(state.accel_bias.map(wide)) * motion.seconds;
    let rotation = motion.rotation - bias_turn;
    // The last term takes the gyroscope bias out of the rotation correction already applied.
    let velocity = motion.velocity - bias_change - bias_turn.cross(motion.velocity) * 0.5;
    (rotation, velocity)
}

/// The velocity at the end of an interval, with gravity taken at its middle position and the
/// Coriolis acceleration at its middle velocity.
fn advance_velocity<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    specific_force_change: Vec3<Ecef>,
    seconds: f64,
) -> Vec3<Ecef> {
    let start = state.velocity;
    let gravity = gravity(&(state.position + start * (seconds / 2.0)));
    let acceleration_at = |velocity| gravity - earth_rate().cross(velocity) * 2.0;
    let middle = start + (specific_force_change + acceleration_at(start) * seconds) * 0.5;
    start + specific_force_change + acceleration_at(middle) * seconds
}

/// The attitude after the body has turned by `rotation` relative to inertial space while the
/// Earth turned for `seconds`.
fn advance_attitude(attitude: Rot<Body, Ecef>, rotation: Vec3<Body>, seconds: f64) -> Rot<Body, Ecef> {
    let earth = UnitQuaternion::from_scaled_axis(earth_rate().raw() * -seconds);
    let body = UnitQuaternion::from_scaled_axis(*rotation.raw());
    let turned = earth * attitude.raw() * body;
    Rot::from_raw(UnitQuaternion::new_normalize(turned.into_inner()))
}

#[cfg(test)]
mod tests {
    use super::{NavState, NavState15, NavState16, mechanize};
    use crate::{Body, Geodetic, ImuIncrement, Micros, Motion, Rot, Vec3, earth_rate, gravity};
    use estimate::manifold::{Manifold, axioms};
    use nalgebra::{Matrix3, SMatrix, SVector, UnitQuaternion, Vector1, Vector3};

    /// Checks both manifold axioms between two states that differ in every part.
    fn check_axioms<const E: usize, const N: usize>() {
        let base: NavState<f64, E, N> = NavState {
            position: Geodetic::from_degrees(45.0, -75.0, 100.0).to_ecef(),
            velocity: Vec3::new(200.0, -100.0, 50.0),
            attitude: Rot::from_raw(UnitQuaternion::from_euler_angles(0.3, -0.2, 1.1)),
            accel_bias: Vector3::new(0.1, -0.2, 0.3),
            gyro_bias: Vector3::new(0.01, 0.02, -0.03),
            extra: SVector::repeat(2.0),
        };
        let target = NavState {
            position: base.position + Vec3::new(-300.0, 20.0, 5.0),
            velocity: Vec3::new(-3.0, 4.0, 5.0),
            attitude: Rot::from_raw(UnitQuaternion::from_euler_angles(-1.0, 0.7, -2.0)),
            accel_bias: Vector3::zeros(),
            gyro_bias: Vector3::zeros(),
            extra: SVector::repeat(-1.0),
        };
        let delta = SVector::<f64, N>::from_fn(|row, _| 0.1 * f64::from(u8::try_from(row).unwrap()) - 0.7);
        axioms::check(&base, &target, &delta, 1e-8).unwrap();
    }

    #[test]
    fn the_error_state_satisfies_the_manifold_axioms() {
        check_axioms::<0, 15>();
        check_axioms::<1, 16>();
    }

    #[test]
    fn a_rotation_error_is_about_the_earth_fixed_axes() {
        let state = state_at(Vec3::zeros());
        let mut delta = SVector::<f64, 15>::zeros();
        delta.fixed_rows_mut::<3>(6).copy_from(&Vector3::new(0.1, -0.2, 0.05));
        let turned = state.boxplus(&delta);
        let turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.1, -0.2, 0.05));
        assert!(turned.attitude.raw().angle_to(&(turn * state.attitude.raw())) < 1e-12);
    }

    fn state_at(velocity: Vec3<crate::Ecef>) -> NavState15<f64> {
        NavState {
            position: Geodetic::from_degrees(45.0, -75.0, 100.0).to_ecef(),
            velocity,
            attitude: Rot::from_raw(UnitQuaternion::from_euler_angles(0.3, -0.2, 1.1)),
            accel_bias: Vector3::zeros(),
            gyro_bias: Vector3::zeros(),
            extra: SVector::zeros(),
        }
    }

    #[test]
    fn the_reset_jacobian_matches_differences_in_the_attitude() {
        let state = state_at(Vec3::new(200.0, -100.0, 50.0));
        // A large attitude correction, so that a wrong sign or a missing term shows.
        let mut correction = SVector::<f64, 15>::repeat(0.2);
        correction
            .fixed_rows_mut::<3>(6)
            .copy_from(&Vector3::new(0.7, -0.4, 1.1));
        // Below the threshold of the series, too.
        for scale in [1.0, 1e-6, 0.0] {
            let correction = correction * scale;
            let analytic = state.reset_jacobian(&correction).unwrap();
            let corrected = state.boxplus(&correction);
            let step = 1e-5;
            let differences = Matrix3::from_fn(|row, column| {
                let mut delta = SVector::<f64, 15>::zeros();
                delta[6 + column] = step;
                let forward = state.boxplus(&(correction + delta)).boxminus(&corrected);
                let backward = state.boxplus(&(correction - delta)).boxminus(&corrected);
                (forward[6 + row] - backward[6 + row]) / (2.0 * step)
            });
            let error = (analytic.fixed_view::<3, 3>(6, 6) - differences).amax();
            assert!(error < 1e-9, "scale {scale}: largest difference {error:e}");
            let mut others = analytic;
            others.fixed_view_mut::<3, 3>(6, 6).fill_with_identity();
            assert_eq!(others, SMatrix::<f64, 15, 15>::identity());
        }
    }

    #[test]
    fn a_single_precision_state_has_a_reset_jacobian() {
        let state = state_at(Vec3::zeros()).cast::<f32>();
        assert!(state.reset_jacobian(&SVector::repeat(0.01)).is_some());
    }

    #[test]
    fn a_single_precision_state_keeps_a_centimetre() {
        let state = state_at(Vec3::zeros()).cast::<f32>();
        let mut delta = SVector::<f32, 15>::zeros();
        delta[0] = 0.01;
        let moved = state.boxplus(&delta).boxminus(&state);
        let error = (moved - delta).amax();
        assert!(error < 1e-6, "lost {error:e} m");
    }

    /// Mechanizes 60 s of 100 Hz samples from a vehicle that holds its attitude and its
    /// Earth-relative velocity, so that its end position is known exactly.
    fn cruise_for_a_minute(start: NavState15<f64>) -> NavState15<f64> {
        let interval = Micros(10_000);
        let dt = interval.as_seconds();
        let to_body = start.attitude.inverse();
        let mut state = start;
        let mut previous = None;
        for step in 0..6000 {
            let middle = start.position + start.velocity * ((f64::from(step) + 0.5) * dt);
            let specific_force = earth_rate().cross(start.velocity) * 2.0 - gravity(&middle);
            let current = ImuIncrement {
                angle: to_body * (earth_rate() * dt),
                velocity: to_body * (specific_force * dt),
                interval,
            };
            state = mechanize(&state, &Motion::corrected(previous.as_ref(), &current));
            previous = Some(current);
        }
        state
    }

    #[test]
    fn standing_still_stays_still() {
        let start = state_at(Vec3::zeros());
        let end = cruise_for_a_minute(start);
        assert!((end.position - start.position).norm() < 1e-4);
        assert!(end.velocity.norm() < 1e-5);
        assert!(end.attitude.raw().angle_to(start.attitude.raw()) < 1e-10);
    }

    #[test]
    fn a_steady_cruise_follows_a_straight_earth_fixed_line() {
        let start = state_at(Vec3::new(200.0, -100.0, 50.0));
        let end = cruise_for_a_minute(start);
        assert!((end.position - (start.position + start.velocity * 60.0)).norm() < 1e-3);
        assert!((end.velocity - start.velocity).norm() < 1e-5);
        assert!(end.attitude.raw().angle_to(start.attitude.raw()) < 1e-10);
    }

    #[test]
    fn one_long_step_matches_many_short_ones() {
        let start = state_at(Vec3::new(200.0, -100.0, 50.0));
        let whole = Motion {
            rotation: Vec3::zeros(),
            velocity: Vec3::new(2.0, 1.0, -1.5),
            seconds: 0.1,
        };
        let part = Motion {
            velocity: whole.velocity / 1000.0,
            seconds: whole.seconds / 1000.0,
            ..whole
        };
        let long = mechanize(&start, &whole);
        let short = (0..1000).fold(start, |state, _| mechanize(&state, &part));
        assert!((long.position - short.position).norm() < 1e-5);
        assert!((long.velocity - short.velocity).norm() < 1e-6);
    }

    #[test]
    fn biases_are_removed_from_the_motion() {
        let unbiased = state_at(Vec3::new(10.0, 0.0, 0.0));
        let accel_bias = Vector3::new(0.5, -0.4, 0.3);
        let gyro_bias = Vector3::new(-0.2, 0.3, 0.1);
        let biased = NavState {
            accel_bias,
            gyro_bias,
            ..unbiased
        };
        let dt = 0.01;
        let raw = Motion {
            rotation: Vec3::new(0.02, -0.05, 0.01),
            velocity: Vec3::new(0.1, 0.3, -0.98),
            seconds: dt,
        };
        let turned = Vec3::<Body>::from_raw(gyro_bias * dt).cross(raw.velocity);
        let clean = Motion {
            rotation: raw.rotation - Vec3::from_raw(gyro_bias * dt),
            velocity: raw.velocity - Vec3::from_raw(accel_bias * dt) - turned * 0.5,
            seconds: dt,
        };
        let expected = NavState {
            accel_bias,
            gyro_bias,
            ..mechanize(&unbiased, &clean)
        };
        assert_eq!(mechanize(&biased, &raw), expected);
    }

    #[test]
    fn mechanizing_leaves_biases_and_extra_states_alone() {
        let state: NavState16<f32> = NavState {
            position: Geodetic::from_degrees(0.0, 0.0, 0.0).to_ecef(),
            velocity: Vec3::zeros(),
            attitude: Rot::identity(),
            accel_bias: Vector3::new(0.1, 0.2, 0.3),
            gyro_bias: Vector3::new(0.01, 0.02, 0.03),
            extra: Vector1::new(4.0),
        };
        let motion = Motion {
            rotation: Vec3::zeros(),
            velocity: Vec3::zeros(),
            seconds: 0.01,
        };
        let next = mechanize(&state, &motion);
        assert_eq!(next.accel_bias, state.accel_bias);
        assert_eq!(next.gyro_bias, state.gyro_bias);
        assert_eq!(next.extra, state.extra);
        assert_ne!(next.velocity, state.velocity);
    }

    #[test]
    fn casting_changes_only_the_precision_of_biases_and_extra_states() {
        let double: NavState16<f64> = NavState {
            position: Vec3::new(1_000_000.1, -2.0, 3.0),
            velocity: Vec3::new(0.1, 0.2, 0.3),
            attitude: Rot::from_raw(UnitQuaternion::from_euler_angles(0.1, 0.2, 0.3)),
            accel_bias: Vector3::new(0.5, -0.25, 0.1),
            gyro_bias: Vector3::new(0.125, 0.2, -1.0),
            extra: Vector1::new(0.3),
        };
        let single = double.cast::<f32>();
        assert_eq!(single.position, double.position);
        assert_eq!(single.velocity, double.velocity);
        assert_eq!(single.attitude, double.attitude);
        assert_eq!(single.accel_bias, Vector3::new(0.5_f32, -0.25, 0.1));
        assert_eq!(single.gyro_bias, Vector3::new(0.125_f32, 0.2, -1.0));
        assert_eq!(single.extra, Vector1::new(0.3_f32));
        let back = single.cast::<f64>();
        assert!((back.accel_bias - double.accel_bias).norm() < 1e-7);
        assert!((back.gyro_bias - double.gyro_bias).norm() < 1e-7);
        assert!((back.extra - double.extra).norm() < 1e-7);
    }
}
