//! The navigation state and its Earth-frame mechanization.
//!
//! Position and velocity are relative to the Earth and resolved in [`Ecef`], and the attitude
//! takes the body axes to the Earth-fixed axes (Groves section 5.3).

use estimate::manifold::so3::{Left, So3};
use estimate::manifold::{Manifold, Tangent};
use nalgebra::allocator::Allocator;
use nalgebra::{Const, DefaultAllocator, Matrix3, OMatrix, RealField, SMatrix, SVector, UnitQuaternion, Vector3};
use uom::si::f64::{Length, Time};
use uom::si::length;

use crate::{
    AngularRate, Body, Ecef, LinearAcceleration, LinearVelocity, MagneticField, Motion, Ned, Position, Rot,
    RotationVector, Vec3, earth_rate, gravity,
};

/// The state of the navigation system.
///
/// Position, velocity and attitude are always `f64`. The sensor biases and the `E` extra states
/// have the filter's scalar type `T`. `N` is the number of dimensions of the error state and must
/// be `15 + E`: three each for position, velocity, attitude, accelerometer bias and gyroscope
/// bias, then the extra states. `E` is 0, 1, 4 or 6. A program with another `E` or `N` does not build.
///
/// # Extra states
///
/// A barometer and a magnetometer are wrong by something that stays about the same, and have extra states for it:
///
/// - With one, it is **the bias of the barometer**, in metres: how far the height that its pressure gives is above the
///   true one. It holds what the weather and the geoid do to [`pressure_height`](crate::pressure_height).
/// - With four, the other three are **the bias of the magnetometer**, in teslas along forward, right and down: what it
///   reads above the Earth's field. It holds the field of iron and currents on board, which turns with the vehicle.
/// - With six, the last two are **the wind** where the vehicle is, in m/s: how the air moves towards the north and the
///   east. An airspeed sensor says nothing of the velocity over the ground without it.
///
/// [`BaroModel`](crate::BaroModel) uses the first, [`MagModel`](crate::MagModel) the next three, and
/// [`AirspeedModel`](crate::AirspeedModel) and [`SideslipModel`](crate::SideslipModel) the wind. An [`Ins`](crate::Ins)
/// fuses a sensor only if its states are there.
///
/// A filter needs the deviation of each at the start, which are
/// [`StartSigmas::baro_bias`](crate::StartSigmas::baro_bias) and
/// [`StartSigmas::mag_bias`](crate::StartSigmas::mag_bias), and their random walks in [`InsNoise`](crate::InsNoise). A
/// filter with a magnetometer but no barometer has the first state too, with any deviation above zero. The same goes for
/// one with an airspeed sensor but without one of the others. Nobody has to state the wind: a
/// [`StartState`](crate::StartState) takes it for zero, with a deviation of 10 m/s along each axis.
///
/// # Error state
///
/// As a [`Manifold`], the state takes an error of `N` elements in the order position, velocity, attitude, accelerometer
/// bias, gyroscope bias, extra states. They are in SI units: metres, m/s, radians, m/s^2, rad/s, and metres, teslas
/// and m/s for the extra states. All but the attitude add. The attitude error `psi` is a rotation vector about the Earth-fixed
/// axes: `q+ = Exp(psi) q`.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::length;
/// use strapdown::{Geodetic, NavState15, Rot, Vec3, units};
///
/// let position = Vec3::earth_fixed::<length::kilometer>(6378.137, 0.0, 0.0);
/// let attitude = Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north();
/// // An accelerometer that reads 20 mg too much along its forward axis.
/// let accel_bias = Vec3::forward_right_down::<units::milli_standard_gravity>(20.0, 0.0, 0.0);
/// let state: NavState15<f64> =
///     NavState15::new(position, Vec3::zeros(), attitude).with_biases(accel_bias, Vec3::zeros());
/// assert_eq!(state.accel_bias(), accel_bias);
/// # Ok::<(), strapdown::NavError>(())
/// ```
///
/// With one extra state there are 16 dimensions:
///
/// ```
/// use strapdown::uom::si::length;
/// use strapdown::{Geodetic, NavState, Rot, Vec3};
///
/// let position = Vec3::earth_fixed::<length::kilometer>(6378.137, 0.0, 0.0);
/// let attitude = Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north();
/// let state: NavState<f64, 1, 16> = NavState::new(position, Vec3::zeros(), attitude);
/// assert_eq!(state.gyro_bias(), Vec3::zeros());
/// # Ok::<(), strapdown::NavError>(())
/// ```
///
/// With 15, it does not build:
///
/// ```compile_fail,E0080
/// use strapdown::uom::si::length;
/// use strapdown::{Geodetic, NavState, Rot, Vec3};
///
/// let position = Vec3::earth_fixed::<length::kilometer>(6378.137, 0.0, 0.0);
/// let attitude = Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north();
/// let state: NavState<f64, 1, 15> = NavState::new(position, Vec3::zeros(), attitude);
/// assert_eq!(state.gyro_bias(), Vec3::zeros());
/// # Ok::<(), strapdown::NavError>(())
/// ```
///
/// Nor does it with two extra states, because there is no sensor that has them:
///
/// ```compile_fail,E0080
/// use strapdown::uom::si::length;
/// use strapdown::{Geodetic, NavState, Rot, Vec3};
///
/// let position = Vec3::earth_fixed::<length::kilometer>(6378.137, 0.0, 0.0);
/// let attitude = Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north();
/// let state: NavState<f64, 2, 17> = NavState::new(position, Vec3::zeros(), attitude);
/// assert_eq!(state.gyro_bias(), Vec3::zeros());
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavState<T: RealField + Copy, const E: usize, const N: usize> {
    /// Position.
    pub position: Vec3<Ecef, Position>,
    /// Velocity relative to the Earth.
    pub velocity: Vec3<Ecef, LinearVelocity>,
    /// The rotation from the body axes to the Earth-fixed axes.
    pub attitude: Rot<Body, Ecef>,
    /// In m/s^2, along the body axes. [`Vec3`] has no scalar type `T`, so the getter adds the type.
    accel_bias: Vector3<T>,
    /// In rad/s, along the body axes.
    gyro_bias: Vector3<T>,
    /// The [biases of a barometer and of a magnetometer, and the wind](Self#extra-states), in m, in T along the body axes
    /// and in m/s along north and east. The mechanization holds them constant.
    extra: SVector<T, E>,
}

/// A [`NavState`] without extra states.
pub type NavState15<T> = NavState<T, 0, 15>;

/// A [`NavState`] with one extra state: the bias of a barometer.
pub type NavState16<T> = NavState<T, 1, 16>;

/// A [`NavState`] with four extra states: the biases of a barometer and of a magnetometer.
pub type NavState19<T> = NavState<T, 4, 19>;

/// A [`NavState`] with six extra states: the biases of a barometer and of a magnetometer, and the wind.
pub type NavState21<T> = NavState<T, 6, 21>;

/// Where the wind begins in the error state, if it is there.
pub(crate) const WIND_STATES: usize = 19;

impl<T: RealField + Copy, const E: usize, const N: usize> NavState<T, E, N> {
    /// Fails the build if there is no such state. Every function that relies on `E` or `N` names this constant.
    pub(crate) const DIMENSIONS_AGREE: () = assert!(
        N == 15 + E && matches!(E, 0 | 1 | 4 | 6),
        "a NavState needs 0, 1, 4 or 6 extra states, and N == 15 + E"
    );

    /// The state with this position, velocity and attitude. Its biases and extra states are zero.
    pub fn new(
        position: Vec3<Ecef, Position>,
        velocity: Vec3<Ecef, LinearVelocity>,
        attitude: Rot<Body, Ecef>,
    ) -> Self {
        let () = Self::DIMENSIONS_AGREE;
        Self {
            position,
            velocity,
            attitude,
            accel_bias: Vector3::zeros(),
            gyro_bias: Vector3::zeros(),
            extra: SVector::zeros(),
        }
    }

    /// This state with other biases, rounded to `T`. The first is of the accelerometer and the second of the
    /// gyroscope: what each sensor reads above the truth.
    #[must_use]
    pub fn with_biases(self, accel_bias: Vec3<Body, LinearAcceleration>, gyro_bias: Vec3<Body, AngularRate>) -> Self {
        Self {
            accel_bias: accel_bias.si().map(narrow),
            gyro_bias: gyro_bias.si().map(narrow),
            ..self
        }
    }

    /// This state with another [bias of the barometer](Self::baro_bias), rounded to `T`. One without that state stays
    /// as it is.
    #[must_use]
    pub fn with_baro_bias(mut self, bias: Length) -> Self {
        if let Some(state) = self.extra.get_mut(0) {
            *state = narrow(bias.get::<length::meter>());
        }
        self
    }

    /// This state with another [bias of the magnetometer](Self::mag_bias), rounded to `T`. One without those states
    /// stays as it is.
    #[must_use]
    pub fn with_mag_bias(mut self, bias: Vec3<Body, MagneticField>) -> Self {
        for (state, number) in self.extra.iter_mut().skip(1).take(3).zip(bias.si()) {
            *state = narrow(*number);
        }
        self
    }

    /// This state with another [wind](Self::wind), rounded to `T`. What it has along down is left out. One without those
    /// states stays as it is.
    #[must_use]
    pub fn with_wind(mut self, wind: Vec3<Ned, LinearVelocity>) -> Self {
        for (state, number) in self.extra.iter_mut().skip(4).zip(wind.si()) {
            *state = narrow(*number);
        }
        self
    }

    /// Accelerometer bias: what the sensor reads above the truth.
    pub fn accel_bias(&self) -> Vec3<Body, LinearAcceleration> {
        Vec3::from_si(self.accel_bias.map(wide))
    }

    /// Gyroscope bias: what the sensor reads above the truth.
    pub fn gyro_bias(&self) -> Vec3<Body, AngularRate> {
        Vec3::from_si(self.gyro_bias.map(wide))
    }

    /// The bias of the barometer: how far the height that its pressure gives is above the true one. `None` if there are
    /// no [extra states](Self#extra-states).
    pub fn baro_bias(&self) -> Option<Length> {
        self.extra.get(0).map(|bias| Length::new::<length::meter>(wide(*bias)))
    }

    /// Magnetometer bias: what the sensor reads above the Earth's field. `None` if there are fewer than four [extra
    /// states](Self#extra-states).
    pub fn mag_bias(&self) -> Option<Vec3<Body, MagneticField>> {
        let [forward, right, down] = [1, 2, 3].map(|index| self.extra.get(index).copied().map(wide));
        Some(Vec3::from_si(Vector3::new(forward?, right?, down?)))
    }

    /// The wind where the vehicle is: how the air moves over the ground. It has no part along down. `None` if there are
    /// fewer than six [extra states](Self#extra-states).
    pub fn wind(&self) -> Option<Vec3<Ned, LinearVelocity>> {
        let [north, east] = [4, 5].map(|index| self.extra.get(index).copied().map(wide));
        Some(Vec3::from_si(Vector3::new(north?, east?, 0.0)))
    }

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
            position: self.position + Vec3::from_si(part(0).map(wide)),
            velocity: self.velocity + Vec3::from_si(part(3).map(wide)),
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
        let position = (self.position - base.position).si().map(narrow);
        let velocity = (self.velocity - base.velocity).si().map(narrow);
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

    /// Only the attitude is curved, so the rest is the identity. Without this, a filter would find it by moving the state
    /// along each of its dimensions, both ways.
    fn reset_jacobian(&self, correction: &Tangent<Self>) -> Option<OMatrix<T, Const<N>, Const<N>>>
    where
        DefaultAllocator: Allocator<Const<N>, Const<N>>,
    {
        let turn: Vector3<f64> = correction.fixed_rows::<3>(6).into_owned().map(wide);
        let mut jacobian = OMatrix::<T, Const<N>, Const<N>>::identity();
        let of_attitude = left_jacobian(&turn).map(narrow);
        jacobian.view_mut((6, 6), (3, 3)).copy_from(&of_attitude);
        Some(jacobian)
    }
}

/// How the rotation by `turn`, a rotation vector, changes if that changes a little: `exp(turn + small)` is
/// `exp(left_jacobian(turn) * small) * exp(turn)`.
fn left_jacobian(turn: &Vector3<f64>) -> Matrix3<f64> {
    /// Below this angle, the first terms of the series are exact in `f64`, and the closed form isn't.
    const SMALL: f64 = 1e-2;
    let angle_squared = turn.norm_squared();
    let angle = libm::sqrt(angle_squared);
    let (once, twice) = if angle < SMALL {
        let squared = angle_squared;
        (
            0.5 - squared / 24.0 + squared * squared / 720.0,
            1.0 / 6.0 - squared / 120.0 + squared * squared / 5_040.0,
        )
    } else {
        (
            (1.0 - libm::cos(angle)) / angle_squared,
            (angle - libm::sin(angle)) / (angle_squared * angle),
        )
    };
    let cross = turn.cross_matrix();
    Matrix3::identity() + cross * once + cross * cross * twice
}

/// The part of `all` for the first `N` error states of a [`NavState`] that has all extra states. A state without some
/// of them ignores their numbers in this way.
///
/// Fails the build if no state has `N` of them.
pub(crate) fn first_states<const N: usize>(all: &SMatrix<f64, 21, 21>) -> SMatrix<f64, N, N> {
    const {
        assert!(
            matches!(N, 15 | 16 | 19 | 21),
            "a NavState has 15, 16, 19 or 21 error states"
        );
    };
    all.fixed_view::<N, N>(0, 0).into_owned()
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
    let duration = motion.duration;
    let (rotation, velocity_change) = remove_biases(state, motion);
    // The specific force is turned into the Earth-fixed axes at the middle of the interval, to
    // first order in the Earth's rotation.
    let turned = state.attitude * velocity_change;
    let specific_force_change = turned - earth_rate().cross(turned) * (duration / 2.0);
    let velocity = advance_velocity(state, specific_force_change, duration);
    NavState {
        position: state.position + (state.velocity + velocity) * (duration / 2.0),
        velocity,
        attitude: advance_attitude(state.attitude, rotation, duration),
        ..*state
    }
}

/// The rotation and velocity change of `motion` with the biases of `state` taken out.
fn remove_biases<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    motion: &Motion,
) -> (Vec3<Body, RotationVector>, Vec3<Body, LinearVelocity>) {
    let bias_turn = state.gyro_bias() * motion.duration;
    let bias_change = state.accel_bias() * motion.duration;
    let rotation = motion.rotation - bias_turn;
    // The last term takes the gyroscope bias out of the rotation correction already applied.
    let velocity = motion.velocity - bias_change - bias_turn.cross(motion.velocity) * 0.5;
    (rotation, velocity)
}

/// The velocity at the end of an interval, with gravity taken at its middle position and the
/// Coriolis acceleration at its middle velocity.
fn advance_velocity<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    specific_force_change: Vec3<Ecef, LinearVelocity>,
    duration: Time,
) -> Vec3<Ecef, LinearVelocity> {
    let start = state.velocity;
    let gravity = gravity(&(state.position + start * (duration / 2.0)));
    let acceleration_at = |velocity| gravity - earth_rate().cross(velocity) * 2.0;
    let middle = start + (specific_force_change + acceleration_at(start) * duration) * 0.5;
    start + specific_force_change + acceleration_at(middle) * duration
}

/// The attitude after the body has turned by `rotation` relative to inertial space while the
/// Earth turned for `duration`.
fn advance_attitude(
    attitude: Rot<Body, Ecef>,
    rotation: Vec3<Body, RotationVector>,
    duration: Time,
) -> Rot<Body, Ecef> {
    let earth = UnitQuaternion::from_scaled_axis(*(earth_rate() * -duration).si());
    let body = UnitQuaternion::from_scaled_axis(*rotation.si());
    let turned = earth * attitude.raw() * body;
    Rot::from_raw(UnitQuaternion::new_normalize(turned.into_inner()))
}

#[cfg(test)]
mod tests {
    use super::{NavState, NavState15, NavState16, NavState19, mechanize, narrow, wide};
    use crate::{
        AngularRate, Body, Covariance, Ecef, EcefPoint, FixVelocity, Geodetic, GnssFix, ImuIncrement,
        LatitudeLongitude, LinearAcceleration, LinearVelocity, Micros, Motion, Ned, PositionModel, RollPitchHeading,
        Rot, Vec3, earth_rate, gravity,
    };
    use estimate::covariance::{Covariance as _, Dense};
    use estimate::filter::{Filter, Update};
    use estimate::gaussian::Ekf;
    use estimate::manifold::{Manifold, axioms};
    use nalgebra::{RealField, SMatrix, SVector, UnitQuaternion, Vector1, Vector3, Vector4};
    use uom::si::f64::{Angle, Length, Time};
    use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, time, velocity};

    fn place(latitude_degrees: f64, longitude_degrees: f64, height_meters: f64) -> Geodetic {
        Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(latitude_degrees),
                longitude: Angle::new::<angle::degree>(longitude_degrees),
            },
            Length::new::<length::meter>(height_meters),
        )
        .unwrap()
    }

    /// The rotation by these angles, in radians.
    fn turn(roll: f64, pitch: f64, heading: f64) -> UnitQuaternion<f64> {
        let angles = RollPitchHeading {
            roll: Angle::new::<angle::radian>(roll),
            pitch: Angle::new::<angle::radian>(pitch),
            heading: Angle::new::<angle::radian>(heading),
        };
        *Rot::<Body, Ned>::from_roll_pitch_heading(angles).raw()
    }

    /// Checks both manifold axioms between two states that differ in every part.
    fn check_axioms<const E: usize, const N: usize>() {
        let mut base: NavState<f64, E, N> = NavState::new(
            place(45.0, -75.0, 100.0).to_ecef(),
            Vec3::earth_fixed::<velocity::meter_per_second>(200.0, -100.0, 50.0),
            Rot::from_raw(turn(0.3, -0.2, 1.1)),
        )
        .with_biases(
            Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.1, -0.2, 0.3),
            Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.01, 0.02, -0.03),
        );
        base.extra = SVector::repeat(2.0);
        let mut target = NavState::new(
            base.position + Vec3::earth_fixed::<length::meter>(-300.0, 20.0, 5.0),
            Vec3::earth_fixed::<velocity::meter_per_second>(-3.0, 4.0, 5.0),
            Rot::from_raw(turn(-1.0, 0.7, -2.0)),
        );
        target.extra = SVector::repeat(-1.0);
        let delta = SVector::<f64, N>::from_fn(|row, _| 0.1 * f64::from(u8::try_from(row).unwrap()) - 0.7);
        axioms::check(&base, &target, &delta, 1e-8).unwrap();
    }

    /// The Jacobian must be what the definition gives: move the correction along each dimension, both ways.
    #[test]
    fn the_reset_jacobian_is_that_of_small_steps() {
        const STEP: f64 = 1e-6;
        let position = place(48.0, 11.0, 500.0).to_ecef();
        let start = NavState19::<f64>::new(position, Vec3::zeros(), Rot::from_raw(turn(0.3, -0.2, 2.0)));
        for size in [0.0, 1e-9, 1e-4, 0.009_9, 0.010_1, 0.5, 3.0] {
            let mut correction = SVector::<f64, 19>::repeat(0.01);
            let along = Vector3::new(0.48, -0.6, 0.64);
            correction.fixed_rows_mut::<3>(6).copy_from(&(along * size));
            let end = start.boxplus(&correction);
            let exact = start.reset_jacobian(&correction).unwrap();
            for column in 0..19 {
                let mut small = SVector::<f64, 19>::zeros();
                small[column] = STEP;
                let ahead = start.boxplus(&(correction + small)).boxminus(&end);
                let behind = start.boxplus(&(correction - small)).boxminus(&end);
                let numerical = (ahead - behind) / (2.0 * STEP);
                // A position is only known to a nanometre, which is a thousandth of a step.
                let limit = if column < 3 { 2e-3 } else { 1e-8 };
                let error = (exact.column(column) - numerical).amax();
                assert!(error < limit, "{error} in column {column} after a turn by {size}");
            }
        }
    }

    #[test]
    fn the_error_state_satisfies_the_manifold_axioms() {
        check_axioms::<0, 15>();
        check_axioms::<1, 16>();
        check_axioms::<4, 19>();
        check_axioms::<6, 21>();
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

    fn state_at(velocity: Vec3<crate::Ecef, LinearVelocity>) -> NavState15<f64> {
        NavState::new(
            place(45.0, -75.0, 100.0).to_ecef(),
            velocity,
            Rot::from_raw(turn(0.3, -0.2, 1.1)),
        )
    }

    /// Biases whose numbers have no exact `f32`.
    fn biases() -> (Vec3<Body, LinearAcceleration>, Vec3<Body, AngularRate>) {
        (
            Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.1, -0.2, 1e-7),
            Vec3::forward_right_down::<angular_velocity::degree_per_second>(0.3, 1e-5, -7.0),
        )
    }

    #[test]
    fn a_new_state_has_no_biases_and_no_extra_states() {
        let NavState { position, attitude, .. } = state_at(Vec3::zeros());
        let state: NavState16<f32> = NavState::new(position, Vec3::zeros(), attitude);
        assert_eq!(state.position, position);
        assert_eq!(state.accel_bias(), Vec3::zeros());
        assert_eq!(state.gyro_bias(), Vec3::zeros());
        assert_eq!(state.baro_bias(), Some(Length::default()));
    }

    #[test]
    fn the_extra_states_are_the_biases_of_the_barometer_and_the_magnetometer() {
        let baro = Length::new::<length::meter>(3.0);
        let mag = Vec3::forward_right_down::<magnetic_flux_density::tesla>(1e-6, -2e-6, 5e-7);
        let state = state_at(Vec3::zeros()).with_baro_bias(baro).with_mag_bias(mag);
        assert_eq!((state.baro_bias(), state.mag_bias()), (None, None));
        let NavState {
            position,
            velocity,
            attitude,
            ..
        } = state;
        let state = NavState16::<f64>::new(position, velocity, attitude)
            .with_baro_bias(baro)
            .with_mag_bias(mag);
        assert_eq!((state.baro_bias(), state.mag_bias()), (Some(baro), None));
        let without = NavState19::<f64>::new(position, velocity, attitude);
        let state = without.with_baro_bias(baro).with_mag_bias(mag);
        assert_eq!((state.baro_bias(), state.mag_bias()), (Some(baro), Some(mag)));
        // The order of the error state.
        let expected = Vector4::new(3.0, 1e-6, -2e-6, 5e-7);
        assert_eq!(state.boxminus(&without).fixed_rows::<4>(15).into_owned(), expected);
    }

    #[test]
    fn biases_are_read_as_they_were_given() {
        let bits = |vector: &Vector3<f64>| [vector.x, vector.y, vector.z].map(f64::to_bits);
        let (accel_bias, gyro_bias) = biases();
        let state = state_at(Vec3::zeros()).with_biases(accel_bias, gyro_bias);
        assert_eq!(bits(state.accel_bias().si()), bits(accel_bias.si()));
        assert_eq!(bits(state.gyro_bias().si()), bits(gyro_bias.si()));
    }

    #[test]
    fn a_single_precision_state_rounds_its_biases() {
        let (accel_bias, gyro_bias) = biases();
        let state = state_at(Vec3::zeros()).cast::<f32>().with_biases(accel_bias, gyro_bias);
        let near = |found: &Vector3<f64>, given: &Vector3<f64>| {
            found.iter().zip(given).all(|(found, given)| {
                assert_ne!(found.to_bits(), given.to_bits(), "nothing was rounded");
                (found - given).abs() < 1e-6 * given.abs()
            })
        };
        assert!(near(state.accel_bias().si(), accel_bias.si()));
        assert!(near(state.gyro_bias().si(), gyro_bias.si()));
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

    /// The covariance diagonal and the size of the attitude correction after an `Ekf` with the
    /// scalar type `T` takes one position fix, whose antenna the attitude error moves.
    fn update_with_reset<T: RealField + Copy>() -> (SVector<f64, 15>, f64) {
        let start = state_at(Vec3::earth_fixed::<velocity::meter_per_second>(20.0, -10.0, 5.0));
        let lever_arm = Vec3::forward_right_down::<length::meter>(2.0, 0.5, -1.0);
        let turned = start.attitude.raw() * turn(0.2, -0.3, 0.4);
        let measured = start.position + Rot::<Body, Ecef>::from_raw(turned) * lever_arm;
        let deviations = [1.0, 1.0, 0.3, 0.1, 0.01];
        let variances = SVector::<T, 15>::from_fn(|row, _| narrow(deviations[row / 3] * deviations[row / 3]));
        let covariance = Dense::new(SMatrix::from_diagonal(&variances)).unwrap();
        let mut filter = Ekf::new(start.cast::<T>(), covariance)
            .unwrap()
            .with_covariance_reset(true);
        let fix = GnssFix {
            position: measured,
            position_covariance: Covariance::from_standard_deviations::<length::centimeter>([10.0; 3]),
            has_height: true,
            velocity: FixVelocity::None,
        };
        let model = PositionModel::new(&fix, lever_arm).unwrap();
        filter.update(&model, &EcefPoint::new(measured)).unwrap();
        let belief = filter.belief();
        let correction = belief.mean().attitude.raw().angle_to(start.attitude.raw());
        (belief.covariance().dense().diagonal().map(wide), correction)
    }

    #[test]
    fn the_covariance_reset_by_differences_holds_in_single_precision() {
        let (single, single_correction) = update_with_reset::<f32>();
        let (double, double_correction) = update_with_reset::<f64>();
        assert!(single_correction > 0.1 && double_correction > 0.1);
        for (row, (single, double)) in single.iter().zip(&double).enumerate() {
            let difference = (single - double).abs() / double;
            assert!(difference < 1e-3, "row {row}: {single:e} against {double:e}");
        }
    }

    /// Mechanizes 60 s of 100 Hz samples from a vehicle that holds its attitude and its
    /// Earth-relative velocity, so that its end position is known exactly.
    fn cruise_for_a_minute(start: NavState15<f64>) -> NavState15<f64> {
        let interval = Micros(10_000);
        let dt = interval.as_time();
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
        assert!((end.position - start.position).norm().get::<length::meter>() < 1e-4);
        assert!(end.velocity.norm().get::<velocity::meter_per_second>() < 1e-5);
        assert!(end.attitude.raw().angle_to(start.attitude.raw()) < 1e-10);
    }

    #[test]
    fn a_steady_cruise_follows_a_straight_earth_fixed_line() {
        let start = state_at(Vec3::earth_fixed::<velocity::meter_per_second>(200.0, -100.0, 50.0));
        let end = cruise_for_a_minute(start);
        let expected = start.position + start.velocity * Time::new::<time::second>(60.0);
        assert!((end.position - expected).norm().get::<length::meter>() < 1e-3);
        assert!(
            (end.velocity - start.velocity)
                .norm()
                .get::<velocity::meter_per_second>()
                < 1e-5
        );
        assert!(end.attitude.raw().angle_to(start.attitude.raw()) < 1e-10);
    }

    #[test]
    fn one_long_step_matches_many_short_ones() {
        let start = state_at(Vec3::earth_fixed::<velocity::meter_per_second>(200.0, -100.0, 50.0));
        let whole = Motion {
            rotation: Vec3::zeros(),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(2.0, 1.0, -1.5),
            duration: Time::new::<time::second>(0.1),
        };
        let part = Motion {
            velocity: whole.velocity / 1000.0,
            duration: whole.duration / 1000.0,
            ..whole
        };
        let long = mechanize(&start, &whole);
        let short = (0..1000).fold(start, |state, _| mechanize(&state, &part));
        assert!((long.position - short.position).norm().get::<length::meter>() < 1e-5);
        assert!(
            (long.velocity - short.velocity)
                .norm()
                .get::<velocity::meter_per_second>()
                < 1e-6
        );
    }

    #[test]
    fn biases_are_removed_from_the_motion() {
        let unbiased = state_at(Vec3::earth_fixed::<velocity::meter_per_second>(10.0, 0.0, 0.0));
        let accel_bias = Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.5, -0.4, 0.3);
        let gyro_bias = Vec3::forward_right_down::<angular_velocity::radian_per_second>(-0.2, 0.3, 0.1);
        let biased = unbiased.with_biases(accel_bias, gyro_bias);
        let duration = Time::new::<time::second>(0.01);
        let raw = Motion {
            rotation: Vec3::forward_right_down::<angle::radian>(0.02, -0.05, 0.01),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.1, 0.3, -0.98),
            duration,
        };
        let turned = (gyro_bias * duration).cross(raw.velocity);
        let clean = Motion {
            rotation: raw.rotation - gyro_bias * duration,
            velocity: raw.velocity - accel_bias * duration - turned * 0.5,
            duration,
        };
        let expected = mechanize(&unbiased, &clean).with_biases(accel_bias, gyro_bias);
        assert_eq!(mechanize(&biased, &raw), expected);
    }

    #[test]
    fn mechanizing_leaves_biases_and_extra_states_alone() {
        let start = place(0.0, 0.0, 0.0);
        let attitude = start.ned_to_ecef() * Rot::level_north();
        let mut state: NavState16<f32> = NavState::new(start.to_ecef(), Vec3::zeros(), attitude).with_biases(
            Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.1, 0.2, 0.3),
            Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.01, 0.02, 0.03),
        );
        state.extra = Vector1::new(4.0);
        let motion = Motion {
            rotation: Vec3::zeros(),
            velocity: Vec3::zeros(),
            duration: Time::new::<time::second>(0.01),
        };
        let next = mechanize(&state, &motion);
        assert_eq!(next.accel_bias(), state.accel_bias());
        assert_eq!(next.gyro_bias(), state.gyro_bias());
        assert_eq!(next.extra, state.extra);
        assert_ne!(next.velocity, state.velocity);
    }

    #[test]
    fn casting_changes_only_the_precision_of_biases_and_extra_states() {
        let mut double: NavState16<f64> = NavState::new(
            Vec3::earth_fixed::<length::meter>(1_000_000.1, -2.0, 3.0),
            Vec3::earth_fixed::<velocity::meter_per_second>(0.1, 0.2, 0.3),
            Rot::from_raw(turn(0.1, 0.2, 0.3)),
        )
        .with_biases(
            Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.5, -0.25, 0.1),
            Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.125, 0.2, -1.0),
        );
        double.extra = Vector1::new(0.3);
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
