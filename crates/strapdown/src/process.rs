//! How the navigation state moves and how its uncertainty grows.
//!
//! [`InsNoise`] drives a filter with IMU data: its transition is [`mechanize`], its Jacobian is
//! analytic, and its noise comes from the sensors' densities. [`Coast`] bridges a gap in the IMU
//! data. Both are process models for `estimate`'s Gaussian filters, computed in `f64` and then
//! narrowed to the filter's scalar type.
//!
//! The order of the error state is that of [`NavState`]'s [`Manifold`](estimate::manifold::Manifold)
//! implementation: position, velocity, attitude, accelerometer bias, gyroscope bias, extra states. The
//! noise and the Jacobians are in its SI units.

use estimate::FilterError;
use estimate::model::{GaussianProcess, LinearizeProcess, ProcessModel};
use nalgebra::{Matrix3, RealField, SMatrix};
use uom::si::{acceleration, angular_velocity};

use crate::earth::gravity_gradient;
use crate::state::{first_states, narrow};
use crate::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, MagBiasWalk, Micros, Motion, NavState,
    earth_rate, mechanize,
};

/// The noise of the inertial sensors, and the random walks of the biases of all sensors.
///
/// Each is a density: over `dt` seconds, a density of `d` SI units adds a variance of `d^2 dt`. The
/// [`noise`](crate::noise) module says which line of a datasheet each one is. [`Ins::new`](crate::Ins::new)
/// refuses one that is negative or not finite. The process input is the [`Motion`] to mechanize.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density};
/// use strapdown::{AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, InsNoise, MagBiasWalk};
///
/// let noise = InsNoise {
///     accel: AccelNoise::per_root_hertz::<acceleration::standard_gravity>(175e-6),
///     gyro: GyroNoise::per_root_hour::<angle::degree>(0.3),
///     accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
///     gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-5),
///     baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
///     mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.0),
/// };
/// assert_eq!(noise.baro_bias.si(), 0.1);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InsNoise {
    /// The noise of the accelerometer.
    pub accel: AccelNoise,
    /// The noise of the gyroscope.
    pub gyro: GyroNoise,
    /// The random walk of the accelerometer's bias.
    pub accel_bias: AccelBiasWalk,
    /// The random walk of the gyroscope's bias.
    pub gyro_bias: GyroBiasWalk,
    /// The random walk of a barometer's bias. 6 m per root hour let it change by 6 m in an hour, as the weather does.
    ///
    /// A filter without a [state](NavState#extra-states) for the bias ignores this.
    pub baro_bias: BaroBiasWalk,
    /// The random walk of a magnetometer's bias along each axis: **zero for a vehicle that hovers**, also if the field
    /// on board changes.
    ///
    /// A walk makes the filter forget where north is, unless it can see its heading in how it accelerates. This is how
    /// far the heading was off after 10 minutes in 400 simulated hovers, though no field was added on board:
    ///
    /// | Walk | Error (RMS) | Stated |
    /// |---|---|---|
    /// | 0 | 2.0 degrees | 1.7 degrees |
    /// | 6 uT per root hour | 5.8 degrees | 5.2 degrees |
    /// | 15 uT per root hour | 19 degrees | 7.1 degrees |
    ///
    /// In return, the filter takes a field that is added for bias, as soon as the vehicle accelerates. In [the dash
    /// with 15 uT and the gentle weave](crate::InsConfig::unmodeled_magnetic_field), a walk of 15 uT per root hour left
    /// the position within 4.5 m in 99 of 100 dashes instead of 2, and in all weaves. The worst of 1,000 dashes was
    /// 9.6 m off, though. So a walk is for a vehicle whose field changes and that hardly ever hovers or flies straight.
    ///
    /// A filter without [states](NavState#extra-states) for the bias ignores this.
    pub mag_bias: MagBiasWalk,
}

/// Bridges a gap in the IMU data by holding the velocity and attitude, with large noise.
///
/// The motion that nothing measures counts as noise, with these densities.
/// [`Ins::new`](crate::Ins::new) refuses one that is negative or not finite. The process input is the
/// length of the gap.
///
/// # How long a gap
///
/// The default densities were checked on gaps of 1 s while weaving at 6 m/s^2, where the heading
/// changes by up to 14 degrees within a gap, with the filter's covariance reset on. A longer gap
/// while the vehicle turns leaves the filter overconfident afterwards, the more so the longer the
/// gap: its linear update cannot absorb so large a change of attitude. [`Ins`](crate::Ins) does not
/// refuse such a gap.
/// The remedy is to start afresh from a new [`StartState`](crate::StartState).
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::{acceleration, angular_velocity};
/// use strapdown::{AccelNoise, Coast, GyroNoise};
///
/// let coast = Coast {
///     acceleration: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(5.0),
///     rotation: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(0.2),
/// };
/// assert_eq!(coast, Coast::default());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coast {
    /// The density of the unmeasured acceleration.
    pub acceleration: AccelNoise,
    /// The density of the unmeasured rotation rate.
    pub rotation: GyroNoise,
}

impl Default for Coast {
    fn default() -> Self {
        Self {
            acceleration: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(5.0),
            rotation: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(0.2),
        }
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> ProcessModel<NavState<T, E, N>> for InsNoise {
    type Input = Motion;
}

impl<T: RealField + Copy, const E: usize, const N: usize> GaussianProcess<NavState<T, E, N>> for InsNoise {
    fn transition(&self, state: &NavState<T, E, N>, motion: &Motion) -> NavState<T, E, N> {
        mechanize(state, motion)
    }

    fn process_noise(&self, _: &NavState<T, E, N>, motion: &Motion) -> SMatrix<T, N, N> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        first_states::<N>(&noise_matrix(self, motion.duration.value)).map(narrow)
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> LinearizeProcess<NavState<T, E, N>> for InsNoise {
    fn transition_jacobian(&self, state: &NavState<T, E, N>, motion: &Motion) -> Result<SMatrix<T, N, N>, FilterError> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        Ok(ins_jacobian(state, motion).map(narrow))
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> ProcessModel<NavState<T, E, N>> for Coast {
    type Input = Micros;
}

impl<T: RealField + Copy, const E: usize, const N: usize> GaussianProcess<NavState<T, E, N>> for Coast {
    fn transition(&self, state: &NavState<T, E, N>, gap: &Micros) -> NavState<T, E, N> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        let mut end = *state;
        end.position = state.position + state.velocity * gap.as_time();
        end
    }

    fn process_noise(&self, _: &NavState<T, E, N>, gap: &Micros) -> SMatrix<T, N, N> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        // The biases are not expected to wander far within a gap.
        let densities = InsNoise {
            accel: self.acceleration,
            gyro: self.rotation,
            accel_bias: AccelBiasWalk::from_si(0.0),
            gyro_bias: GyroBiasWalk::from_si(0.0),
            baro_bias: BaroBiasWalk::from_si(0.0),
            mag_bias: MagBiasWalk::from_si(0.0),
        };
        first_states::<N>(&noise_matrix(&densities, gap.as_seconds())).map(narrow)
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> LinearizeProcess<NavState<T, E, N>> for Coast {
    fn transition_jacobian(&self, _: &NavState<T, E, N>, gap: &Micros) -> Result<SMatrix<T, N, N>, FilterError> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        let mut jacobian = SMatrix::<f64, N, N>::identity();
        jacobian.fixed_view_mut::<3, 3>(0, 3).fill_diagonal(gap.as_seconds());
        Ok(jacobian.map(narrow))
    }
}

/// The process noise over `seconds`. White acceleration noise is integrated into velocity and
/// position; every other state is a random walk (Groves section 14.2).
fn noise_matrix(densities: &InsNoise, seconds: f64) -> SMatrix<f64, 19, 19> {
    let mut noise = SMatrix::<f64, 19, 19>::zeros();
    let accel = densities.accel.si() * densities.accel.si();
    let variance = |density: f64| density * density * seconds;
    let position = accel * seconds * seconds * seconds / 3.0;
    let covariance = accel * seconds * seconds / 2.0;
    noise.fixed_view_mut::<3, 3>(0, 0).fill_diagonal(position);
    noise.fixed_view_mut::<3, 3>(0, 3).fill_diagonal(covariance);
    noise.fixed_view_mut::<3, 3>(3, 0).fill_diagonal(covariance);
    noise.fixed_view_mut::<3, 3>(3, 3).fill_diagonal(accel * seconds);
    noise
        .fixed_view_mut::<3, 3>(6, 6)
        .fill_diagonal(variance(densities.gyro.si()));
    noise
        .fixed_view_mut::<3, 3>(9, 9)
        .fill_diagonal(variance(densities.accel_bias.si()));
    noise
        .fixed_view_mut::<3, 3>(12, 12)
        .fill_diagonal(variance(densities.gyro_bias.si()));
    noise
        .fixed_view_mut::<1, 1>(15, 15)
        .fill(variance(densities.baro_bias.si()));
    noise
        .fixed_view_mut::<3, 3>(16, 16)
        .fill_diagonal(variance(densities.mag_bias.si()));
    noise
}

/// The derivative of one three-element block of the next error state with respect to each block of
/// the present one. The extra states do not move the navigation states.
struct Row {
    position: Matrix3<f64>,
    velocity: Matrix3<f64>,
    attitude: Matrix3<f64>,
    accel_bias: Matrix3<f64>,
    gyro_bias: Matrix3<f64>,
}

impl Row {
    /// Writes this row into `jacobian`, starting at row `start`.
    fn write<const N: usize>(&self, jacobian: &mut SMatrix<f64, N, N>, start: usize) {
        jacobian.fixed_view_mut::<3, 3>(start, 0).copy_from(&self.position);
        jacobian.fixed_view_mut::<3, 3>(start, 3).copy_from(&self.velocity);
        jacobian.fixed_view_mut::<3, 3>(start, 6).copy_from(&self.attitude);
        jacobian.fixed_view_mut::<3, 3>(start, 9).copy_from(&self.accel_bias);
        jacobian.fixed_view_mut::<3, 3>(start, 12).copy_from(&self.gyro_bias);
    }
}

/// The Jacobian of [`mechanize`] about `state`, to first order in the interval (Groves section
/// 14.2). The biases and extra states are constant, so their rows are those of the identity.
fn ins_jacobian<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    motion: &Motion,
) -> SMatrix<f64, N, N> {
    let velocity = velocity_row(state, motion);
    let mut jacobian = SMatrix::<f64, N, N>::identity();
    position_row(&velocity, motion.duration.value).write(&mut jacobian, 0);
    velocity.write(&mut jacobian, 3);
    attitude_row(state, motion).write(&mut jacobian, 6);
    jacobian
}

/// How the velocity at the end of the interval depends on the state at its start.
fn velocity_row<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    motion: &Motion,
) -> Row {
    let seconds = motion.duration.value;
    let attitude = attitude_matrix(state);
    let bias_change = state.accel_bias().si() * seconds;
    let specific_force_change = attitude * (motion.velocity.si() - bias_change);
    Row {
        position: gravity_gradient(&state.position) * seconds,
        velocity: Matrix3::identity() - earth_rate().si().cross_matrix() * (2.0 * seconds),
        attitude: -specific_force_change.cross_matrix(),
        accel_bias: -attitude * seconds,
        gyro_bias: attitude * motion.velocity.si().cross_matrix() * (seconds / 2.0),
    }
}

/// How the position at the end of the interval depends on the state at its start. The position
/// advances by the mean of the velocities at the two ends.
fn position_row(velocity: &Row, seconds: f64) -> Row {
    let half = seconds / 2.0;
    Row {
        position: Matrix3::identity() + velocity.position * half,
        velocity: (Matrix3::identity() + velocity.velocity) * half,
        attitude: velocity.attitude * half,
        accel_bias: velocity.accel_bias * half,
        gyro_bias: velocity.gyro_bias * half,
    }
}

/// How the attitude error at the end of the interval depends on the state at its start.
fn attitude_row<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    motion: &Motion,
) -> Row {
    let seconds = motion.duration.value;
    let rotation = motion.rotation.si() - state.gyro_bias().si() * seconds;
    let turned = Matrix3::identity() + rotation.cross_matrix() * 0.5;
    Row {
        position: Matrix3::zeros(),
        velocity: Matrix3::zeros(),
        attitude: Matrix3::identity() - earth_rate().si().cross_matrix() * seconds,
        accel_bias: Matrix3::zeros(),
        gyro_bias: -attitude_matrix(state) * turned * seconds,
    }
}

/// The matrix that turns body axes into Earth-fixed axes.
pub(crate) fn attitude_matrix<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
) -> Matrix3<f64> {
    state.attitude.raw().to_rotation_matrix().into_inner()
}

/// A tilted, moving state with every bias, for the tests of the models.
#[cfg(test)]
pub(crate) fn sample_state() -> crate::NavState19<f64> {
    use uom::si::f64::{Angle, Length};
    use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};

    let origin = crate::Geodetic::new(
        crate::LatitudeLongitude {
            latitude: Angle::new::<angle::radian>(0.7),
            longitude: Angle::new::<angle::radian>(-1.3),
        },
        Length::new::<length::meter>(100.0),
    )
    .unwrap();
    let tilt = nalgebra::UnitQuaternion::from_scaled_axis(nalgebra::Vector3::new(0.3, -0.8, 1.7));
    NavState::new(
        origin.to_ecef(),
        crate::Vec3::earth_fixed::<velocity::meter_per_second>(40.0, -25.0, 13.0),
        crate::Rot::from_raw(origin.ned_to_ecef().raw() * tilt),
    )
    .with_biases(
        crate::Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.05, 0.02, -0.1),
        crate::Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.01, 0.002, -0.01),
    )
    .with_baro_bias(Length::new::<length::meter>(3.0))
    .with_mag_bias(crate::Vec3::forward_right_down::<magnetic_flux_density::tesla>(
        4e-6, -3e-6, 5e-6,
    ))
}

/// The Jacobian of `model` at [`sample_state`], by central differences through `boxplus` and `boxminus`.
#[cfg(test)]
fn measurement_differences<M, const R: usize>(model: &M) -> SMatrix<f64, R, 19>
where
    M: estimate::model::GaussianMeasurement<crate::NavState19<f64>>,
    M::Z: estimate::manifold::Manifold<Scalar = f64, Dim = nalgebra::Const<R>>,
{
    use estimate::manifold::Manifold;

    let mut jacobian = SMatrix::<f64, R, 19>::zeros();
    for (index, mut column) in jacobian.column_iter_mut().enumerate() {
        let size = match index {
            0..3 => 10.0,
            3..6 => 0.01,
            // The bias of a magnetometer, which is a few 1e-6 T.
            16..19 => 1e-10,
            _ => 1e-4,
        };
        let mut step = nalgebra::SVector::<f64, 19>::zeros();
        step[index] = size;
        let forward = model.observe(&sample_state().boxplus(&step));
        let backward = model.observe(&sample_state().boxplus(&-step));
        column.copy_from(&(forward.boxminus(&backward) / (2.0 * size)));
    }
    jacobian
}

/// Checks the Jacobian of a measurement model at [`sample_state`] against differences.
#[cfg(test)]
pub(crate) fn assert_jacobian_matches<M, const R: usize>(name: &str, model: &M)
where
    M: estimate::model::LinearizeMeasurement<crate::NavState19<f64>>,
    M::Z: estimate::manifold::Manifold<Scalar = f64, Dim = nalgebra::Const<R>>,
{
    let analytic = model.observation_jacobian(&sample_state()).unwrap();
    let error = (analytic - measurement_differences::<M, R>(model)).amax();
    assert!(error < 1e-5, "{name}: largest difference {error:e}");
}

#[cfg(test)]
mod tests {
    use estimate::manifold::Manifold;
    use estimate::model::{GaussianProcess, LinearizeProcess};
    use nalgebra::{SMatrix, SVector};
    use uom::si::f64::Time;
    use uom::si::{angle, time, velocity};

    use super::{Coast, InsNoise, sample_state as state};
    use crate::state::narrow;
    use crate::{
        AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, MagBiasWalk, Micros, Motion, NavState,
        NavState15, NavState19, Vec3, mechanize,
    };

    type Matrix19 = SMatrix<f64, 19, 19>;

    /// The numbers are in SI units.
    const NOISE: InsNoise = InsNoise {
        accel: AccelNoise::from_si(0.05),
        gyro: GyroNoise::from_si(1e-3),
        accel_bias: AccelBiasWalk::from_si(1e-3),
        gyro_bias: GyroBiasWalk::from_si(1e-5),
        baro_bias: BaroBiasWalk::from_si(0.2),
        mag_bias: MagBiasWalk::from_si(3e-8),
    };

    const TWO_SECONDS: Micros = Micros(2_000_000);

    fn motion() -> Motion {
        Motion {
            rotation: Vec3::forward_right_down::<angle::radian>(0.01, -0.03, 0.02),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.03, 0.05, -0.12),
            duration: Time::new::<time::second>(0.01),
        }
    }

    /// The transition Jacobian by central differences through `boxplus` and `boxminus`.
    fn differences(start: &NavState19<f64>, transition: impl Fn(&NavState19<f64>) -> NavState19<f64>) -> Matrix19 {
        let mut jacobian = Matrix19::zeros();
        for (index, mut column) in jacobian.column_iter_mut().enumerate() {
            let size = match index {
                0..3 => 10.0,
                3..6 => 0.01,
                _ => 1e-4,
            };
            let mut step = SVector::<f64, 19>::zeros();
            step[index] = size;
            let forward = transition(&start.boxplus(&step));
            let backward = transition(&start.boxplus(&-step));
            column.copy_from(&(forward.boxminus(&backward) / (2.0 * size)));
        }
        jacobian
    }

    #[test]
    fn transition_jacobian_matches_differences() {
        let analytic = NOISE.transition_jacobian(&state(), &motion()).unwrap();
        let differences = differences(&state(), |state| mechanize(state, &motion()));
        let error = analytic - differences;
        assert!(error.amax() < 2e-5, "largest difference {:e}", error.amax());
        // The small Earth-rate and gravity-gradient terms live in these blocks.
        for (row, column) in [(3, 0), (3, 3), (6, 6)] {
            let error = error.fixed_view::<3, 3>(row, column).amax();
            assert!(error < 1e-9, "block ({row}, {column}): largest difference {error:e}");
        }
    }

    #[test]
    fn coast_jacobian_matches_differences() {
        let coast = Coast::default();
        let gap = Micros(500_000);
        let analytic: Matrix19 = coast.transition_jacobian(&state(), &gap).unwrap();
        let differences = differences(&state(), |state| coast.transition(state, &gap));
        // Rounding the large Earth-fixed coordinates limits the differences to a few 1e-8.
        let error = (analytic - differences).amax();
        assert!(error < 1e-7, "largest difference {error:e}");
    }

    #[test]
    fn the_transitions_move_the_mean_as_described() {
        let start = state();
        assert_eq!(NOISE.transition(&start, &motion()), mechanize(&start, &motion()));
        let coasted = Coast::default().transition(&start, &TWO_SECONDS);
        let mut expected = start;
        expected.position = start.position + start.velocity * Time::new::<time::second>(2.0);
        assert_eq!(coasted, expected);
    }

    fn assert_is_a_covariance(noise: &Matrix19) {
        assert_eq!(*noise, noise.transpose());
        let smallest = noise.symmetric_eigen().eigenvalues.min();
        assert!(smallest > -1e-12 * noise.amax(), "eigenvalue {smallest}");
    }

    #[test]
    fn noise_has_the_given_densities() {
        let seconds = 0.1;
        let motion = Motion {
            duration: Time::new::<time::second>(seconds),
            ..motion()
        };
        let noise: Matrix19 = NOISE.process_noise(&state(), &motion);
        assert_is_a_covariance(&noise);
        let variances = [
            (0, 0.05 * 0.05 * seconds * seconds * seconds / 3.0),
            (3, 0.05 * 0.05 * seconds),
            (6, 1e-6 * seconds),
            (9, 1e-6 * seconds),
            (12, 1e-10 * seconds),
            (16, 9e-16 * seconds),
        ];
        for (start, variance) in variances {
            for axis in start..start + 3 {
                assert!((noise[(axis, axis)] - variance).abs() <= 1e-12 * variance);
            }
        }
        let covariance = 0.05 * 0.05 * seconds * seconds / 2.0;
        assert!((noise[(0, 3)] - covariance).abs() <= 1e-12 * covariance);
        assert!((noise[(15, 15)] - 0.04 * seconds).abs() < 1e-15);
    }

    #[test]
    fn coasting_adds_noise_to_position_velocity_and_attitude_only() {
        let coast = Coast::default();
        assert_eq!(
            (coast.acceleration, coast.rotation),
            (AccelNoise::from_si(5.0), GyroNoise::from_si(0.2))
        );
        let noise: Matrix19 = coast.process_noise(&state(), &TWO_SECONDS);
        assert_is_a_covariance(&noise);
        assert!((noise[(0, 0)] - 25.0 * 8.0 / 3.0).abs() < 1e-12);
        assert!((noise[(0, 3)] - 25.0 * 2.0).abs() < 1e-12);
        assert!((noise[(3, 3)] - 25.0 * 2.0).abs() < 1e-12);
        assert!((noise[(6, 6)] - 0.04 * 2.0).abs() < 1e-12);
        assert_eq!(noise.fixed_view::<10, 10>(9, 9).amax().to_bits(), 0.0_f64.to_bits());
    }

    /// Checks that the noise of two half steps, the first pushed through the second's transition,
    /// is that of one whole step in the position and velocity blocks.
    fn assert_halves_add_up(half: &Matrix19, transition: &Matrix19, whole: &Matrix19, tolerance: f64) {
        let halves = transition * half * transition.transpose() + half;
        for (row, column) in [(0, 0), (0, 3), (3, 0), (3, 3)] {
            let expected = whole.fixed_view::<3, 3>(row, column);
            let error = (halves.fixed_view::<3, 3>(row, column) - expected).amax();
            assert!(error <= tolerance * expected.amax(), "block ({row}, {column}): {error}");
        }
    }

    #[test]
    fn half_steps_add_up_to_a_whole_step() {
        // No measured rotation, and a 1 g specific force.
        let whole = Motion {
            rotation: Vec3::zeros(),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 0.0, -0.981),
            duration: Time::new::<time::second>(0.1),
        };
        let (first, second) = whole.split(0.5);
        let start = state();
        let middle = NOISE.transition(&start, &first);
        assert_halves_add_up(
            &NOISE.process_noise(&start, &first),
            &NOISE.transition_jacobian(&middle, &second).unwrap(),
            &NOISE.process_noise(&start, &whole),
            1e-4,
        );
        let coast = Coast::default();
        let second = Micros(1_000_000);
        assert_halves_add_up(
            &coast.process_noise(&start, &second),
            &coast.transition_jacobian(&start, &second).unwrap(),
            &coast.process_noise(&start, &TWO_SECONDS),
            1e-12,
        );
    }

    /// Checks that an `f32` filter gets the `f64` matrices of both models, rounded.
    fn check_single_precision<const E: usize, const N: usize>(double: &NavState<f64, E, N>) {
        let single = double.cast::<f32>();
        let coast = Coast::default();
        let process: SMatrix<f32, N, N> = NOISE.process_noise(&single, &motion());
        let expected: SMatrix<f64, N, N> = NOISE.process_noise(double, &motion());
        assert_eq!(process, expected.map(narrow::<f32>));
        let jacobian: SMatrix<f32, N, N> = NOISE.transition_jacobian(&single, &motion()).unwrap();
        let expected: SMatrix<f64, N, N> = NOISE.transition_jacobian(double, &motion()).unwrap();
        assert!((jacobian.map(f64::from) - expected).amax() < 1e-6);
        let process: SMatrix<f32, N, N> = coast.process_noise(&single, &TWO_SECONDS);
        let expected: SMatrix<f64, N, N> = coast.process_noise(double, &TWO_SECONDS);
        assert_eq!(process, expected.map(narrow::<f32>));
        let jacobian: SMatrix<f32, N, N> = coast.transition_jacobian(&single, &TWO_SECONDS).unwrap();
        let expected: SMatrix<f64, N, N> = coast.transition_jacobian(double, &TWO_SECONDS).unwrap();
        assert!((jacobian.map(f64::from) - expected).amax() < 1e-6);
    }

    #[test]
    fn a_single_precision_filter_gets_the_same_matrices() {
        let double = state();
        check_single_precision(&double);
        let without_extra: NavState15<f64> = NavState::new(double.position, double.velocity, double.attitude)
            .with_biases(double.accel_bias(), double.gyro_bias());
        check_single_precision(&without_extra);
    }
}
