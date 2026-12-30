//! How the navigation state moves and how its uncertainty grows.
//!
//! [`InsNoise`] drives a filter with IMU data: its transition is [`mechanize`], its Jacobian is
//! analytic, and its noise comes from the sensors' densities. It is a process model for `estimate`'s
//! Gaussian filters, computed in `f64` and then narrowed to the filter's scalar type.
//!
//! The order of the error state is that of [`NavState`]'s [`Manifold`](estimate::manifold::Manifold)
//! implementation: position, velocity, attitude, accelerometer bias, gyroscope bias, extra states. The
//! noise and the Jacobians are in its SI units.

use estimate::FilterError;
use estimate::model::{GaussianProcess, LinearizeProcess, ProcessModel};
use nalgebra::{Matrix3, RealField, SMatrix};

use crate::error::check_zero_or_more;
use crate::state::{Groups, narrow, sensor_errors};
use crate::surroundings::{OnEarth, Surroundings};
use crate::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, MagBiasWalk, Motion, NavError, NavState,
    WindWalk, mechanize,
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
/// use strapdown::{AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, InsNoise, MagBiasWalk, WindWalk};
///
/// let noise = InsNoise {
///     accel: AccelNoise::per_root_hertz::<acceleration::standard_gravity>(175e-6),
///     gyro: GyroNoise::per_root_hour::<angle::degree>(0.3),
///     accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
///     gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-5),
///     baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
///     mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.0),
///     wind: WindWalk::LIGHT_TURBULENCE,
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
    /// How the wind changes: in time, and because the vehicle flies on to where it is another. **Too little is worse than
    /// too much.** The filter then takes a wind that it has learned for a sure thing and, without GNSS, trusts the airspeed
    /// more than a good IMU. In simulated flights with gusts of 1 m/s and a minute without GNSS, a filter that was told 0.05 m/s
    /// per root second was 3 to 4 times as wrong as it said. [`WindWalk::LIGHT_TURBULENCE`] is a good start. A filter without
    /// [states](NavState#extra-states) for the wind ignores this.
    pub wind: WindWalk,
}

impl InsNoise {
    /// Checks that every number can be a density. The error names the one that can't.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        let densities = [
            (self.accel.si(), "accelerometer noise"),
            (self.gyro.si(), "gyroscope noise"),
            (self.accel_bias.si(), "accelerometer bias walk"),
            (self.gyro_bias.si(), "gyroscope bias walk"),
            (self.baro_bias.si(), "barometer bias walk"),
            (self.mag_bias.si(), "magnetometer bias walk"),
            (self.wind.si(), "wind walk"),
        ];
        densities
            .into_iter()
            .try_for_each(|(density, what)| check_zero_or_more(density, what))
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> ProcessModel<NavState<T, E, N, B>>
    for InsNoise
{
    type Input = Motion;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> GaussianProcess<NavState<T, E, N, B>>
    for InsNoise
{
    fn transition(&self, state: &NavState<T, E, N, B>, motion: &Motion) -> NavState<T, E, N, B> {
        mechanize(state, motion)
    }

    fn process_noise(&self, _: &NavState<T, E, N, B>, motion: &Motion) -> SMatrix<T, N, N> {
        let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
        noise_matrix::<N, B>(self, motion.duration.value).map(narrow)
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> LinearizeProcess<NavState<T, E, N, B>>
    for InsNoise
{
    fn transition_jacobian(
        &self,
        state: &NavState<T, E, N, B>,
        motion: &Motion,
    ) -> Result<SMatrix<T, N, N>, FilterError> {
        let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
        Ok(ins_jacobian::<OnEarth, T, E, N, B>(state, motion).map(narrow))
    }
}

/// The process noise over `seconds`. White acceleration noise is integrated into velocity and
/// position; every other state is a random walk (Groves section 14.2), except the calibration of the IMU, which is
/// constant.
pub(crate) fn noise_matrix<const N: usize, const B: u32>(densities: &InsNoise, seconds: f64) -> SMatrix<f64, N, N> {
    let groups = Groups::chosen::<N, B>();
    let mut noise = SMatrix::<f64, N, N>::zeros();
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
    if let Some(start) = groups.accel_bias {
        noise
            .fixed_view_mut::<3, 3>(start, start)
            .fill_diagonal(variance(densities.accel_bias.si()));
    }
    if let Some(start) = groups.gyro_bias {
        noise
            .fixed_view_mut::<3, 3>(start, start)
            .fill_diagonal(variance(densities.gyro_bias.si()));
    }
    if let Some(start) = groups.baro {
        noise
            .fixed_view_mut::<1, 1>(start, start)
            .fill(variance(densities.baro_bias.si()));
    }
    if let Some(start) = groups.mag {
        noise
            .fixed_view_mut::<3, 3>(start, start)
            .fill_diagonal(variance(densities.mag_bias.si()));
    }
    if let Some(start) = groups.wind {
        noise
            .fixed_view_mut::<2, 2>(start, start)
            .fill_diagonal(variance(densities.wind.si()));
    }
    noise
}

/// The derivative of one three-element block of the next error state with respect to each block of
/// the present one. Of the extra states, only the calibration of the IMU moves the navigation states, and it does so as a
/// bias that changes with the motion.
struct Row {
    position: Matrix3<f64>,
    velocity: Matrix3<f64>,
    attitude: Matrix3<f64>,
    accel_bias: Matrix3<f64>,
    gyro_bias: Matrix3<f64>,
}

impl Row {
    /// Writes this row for `motion` into `jacobian`, starting at row `start`.
    fn write<const N: usize, const B: u32>(&self, jacobian: &mut SMatrix<f64, N, N>, start: usize, motion: &Motion) {
        jacobian.fixed_view_mut::<3, 3>(start, 0).copy_from(&self.position);
        jacobian.fixed_view_mut::<3, 3>(start, 3).copy_from(&self.velocity);
        jacobian.fixed_view_mut::<3, 3>(start, 6).copy_from(&self.attitude);
        let groups = Groups::chosen::<N, B>();
        if let Some(column) = groups.accel_bias {
            jacobian
                .fixed_view_mut::<3, 3>(start, column)
                .copy_from(&self.accel_bias);
        }
        if let Some(column) = groups.gyro_bias {
            jacobian
                .fixed_view_mut::<3, 3>(start, column)
                .copy_from(&self.gyro_bias);
        }
        if groups.calibration.is_none() {
            return;
        }
        let seconds = motion.duration.value;
        // In no time nothing moves, and there is nothing to divide by.
        if seconds <= 0.0 {
            return;
        }
        let of_accel = motion
            .velocity
            .si()
            .iter()
            .map(|change| self.accel_bias * (change / seconds));
        let of_gyro = motion
            .rotation
            .si()
            .iter()
            .map(|turn| self.gyro_bias * (turn / seconds));
        let blocks = of_accel.chain(of_gyro);
        // Each column is what one number of the calibration does, in the order of an `ImuCalibration`.
        let columns = blocks.flat_map(|block| [0, 1, 2].map(|column| block.column(column).into_owned()));
        for (element, column) in columns.enumerate() {
            if let Some(place) = groups.calibration_element(element) {
                jacobian.fixed_view_mut::<3, 1>(start, place).copy_from(&column);
            }
        }
    }
}

/// The Jacobian of [`mechanize_in`](crate::state::mechanize_in) the same surroundings about `state`, to first order in the
/// interval (Groves section 14.2). The biases and extra states are constant, so their rows are those of the identity.
pub(crate) fn ins_jacobian<S: Surroundings, T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    motion: &Motion,
) -> SMatrix<f64, N, N> {
    let velocity = velocity_row::<S, T, E, N, B>(state, motion);
    let mut jacobian = SMatrix::<f64, N, N>::identity();
    position_row(&velocity, motion.duration.value).write::<N, B>(&mut jacobian, 0, motion);
    velocity.write::<N, B>(&mut jacobian, 3, motion);
    attitude_row::<S, T, E, N, B>(state, motion).write::<N, B>(&mut jacobian, 6, motion);
    jacobian
}

/// How the velocity at the end of the interval depends on the state at its start.
fn velocity_row<S: Surroundings, T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    motion: &Motion,
) -> Row {
    let seconds = motion.duration.value;
    let attitude = attitude_matrix(state);
    // Without what the gyroscope's error does to the rotation correction. That is a part of half the angle by which the bias
    // turns in one step, which no filter notices.
    let (_, bias_change) = sensor_errors(state, motion);
    let specific_force_change = attitude * (motion.velocity - bias_change).si();
    Row {
        position: S::gravity_gradient(&state.position) * seconds,
        velocity: Matrix3::identity() - S::rate().si().cross_matrix() * (2.0 * seconds),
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
fn attitude_row<S: Surroundings, T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    motion: &Motion,
) -> Row {
    let seconds = motion.duration.value;
    let (bias_turn, _) = sensor_errors(state, motion);
    let turned = Matrix3::identity() + (motion.rotation - bias_turn).si().cross_matrix() * 0.5;
    Row {
        position: Matrix3::zeros(),
        velocity: Matrix3::zeros(),
        attitude: Matrix3::identity() - S::rate().si().cross_matrix() * seconds,
        accel_bias: Matrix3::zeros(),
        gyro_bias: -attitude_matrix(state) * turned * seconds,
    }
}

/// The matrix that turns body axes into Earth-fixed axes.
pub(crate) fn attitude_matrix<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
) -> Matrix3<f64> {
    state.attitude.raw().to_rotation_matrix().into_inner()
}

/// A tilted, moving state with every bias, for the tests of the models.
#[cfg(test)]
pub(crate) fn sample_state() -> crate::NavState39<f64> {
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
    .with_wind(crate::Vec3::north_east_down::<velocity::meter_per_second>(
        6.0, -8.0, 0.0,
    ))
    .with_imu_calibration(&crate::ImuCalibration {
        accel: Matrix3::new(3.0, -1.0, 2.0, 0.5, -2.0, 1.0, 0.0, 2.0, 4.0) * 1e-3,
        gyro: Matrix3::new(-5.0, 4.0, 1.0, 2.0, 3.0, -4.0, 1.0, 0.0, 2.0) * 1e-3,
    })
}

/// A state with the blocks of the list `B` that has what [`sample_state`] has in them.
#[cfg(test)]
pub(crate) fn sample_of<const E: usize, const N: usize, const B: u32>() -> NavState<f64, E, N, B> {
    let full = sample_state();
    let calibration = full.imu_calibration().unwrap();
    NavState::new(full.position, full.velocity, full.attitude)
        .with_biases(full.accel_bias(), full.gyro_bias())
        .with_baro_bias(full.baro_bias().unwrap())
        .with_mag_bias(full.mag_bias().unwrap())
        .with_wind(full.wind().unwrap())
        .with_imu_calibration(&calibration)
        .with_gnss_lever_arm(crate::Vec3::forward_right_down::<uom::si::length::meter>(
            0.2, -0.1, 0.3,
        ))
}

/// How far to move the state with this `index` of a state with the blocks of the list `B`, to take a difference.
#[cfg(test)]
fn step_size<const N: usize, const B: u32>(index: usize) -> f64 {
    let groups = Groups::chosen::<N, B>();
    let within = |start: Option<usize>, states: usize| {
        start.is_some_and(|start| (start..start.saturating_add(states)).contains(&index))
    };
    match index {
        0..3 => 10.0,
        3..6 => 0.01,
        _ if within(groups.wind, 2) => 0.01,
        // The bias of a magnetometer, which is a few 1e-6 T.
        _ if within(groups.mag, 3) => 1e-10,
        _ => 1e-4,
    }
}

/// Checks the Jacobian of a measurement model at [`sample_of`] a state with the blocks of the list `B` against central
/// differences through `boxplus` and `boxminus`.
#[cfg(test)]
pub(crate) fn assert_jacobian_matches_in<M, const R: usize, const E: usize, const N: usize, const B: u32>(
    name: &str,
    model: &M,
) where
    M: estimate::model::LinearizeMeasurement<NavState<f64, E, N, B>>,
    M::Z: estimate::manifold::Manifold<Scalar = f64, Dim = nalgebra::Const<R>>,
{
    use estimate::manifold::Manifold;

    let state = sample_of::<E, N, B>();
    let analytic: SMatrix<f64, R, N> = model.observation_jacobian(&state).unwrap();
    for index in 0..N {
        let size = step_size::<N, B>(index);
        let mut step = nalgebra::SVector::<f64, N>::zeros();
        step[index] = size;
        let forward = model.observe(&state.boxplus(&step));
        let backward = model.observe(&state.boxplus(&-step));
        let column = forward.boxminus(&backward) / (2.0 * size);
        let error = (analytic.column(index) - column).amax();
        assert!(
            error < 1e-5,
            "{name}, column {index} of {N}: largest difference {error:e}"
        );
    }
}

/// Checks the Jacobian of a measurement model against differences: at [`sample_state`], and at states with fewer blocks.
#[cfg(test)]
macro_rules! assert_jacobian_matches {
    ($name:expr, $model:expr) => {{
        use $crate::blocks::{GYRO_BIAS, NONE, STANDARD, WIND};
        use $crate::process::{
            MOST_BUT_GYRO_BIAS, PARTS_OF_THE_CALIBRATION, WITH_THE_LEVER_ARM, assert_jacobian_matches_in as check,
        };
        let (name, model) = ($name, $model);
        check::<_, _, 24, 39, STANDARD>(name, model);
        check::<_, _, 0, 9, NONE>(name, model);
        check::<_, _, 2, 14, { GYRO_BIAS | WIND }>(name, model);
        check::<_, _, 21, 33, MOST_BUT_GYRO_BIAS>(name, model);
        check::<_, _, 9, 24, PARTS_OF_THE_CALIBRATION>(name, model);
        check::<_, _, 3, 18, WITH_THE_LEVER_ARM>(name, model);
    }};
}
#[cfg(test)]
pub(crate) use assert_jacobian_matches;

/// A list without the bias of the gyroscope and that of the barometer, which the standard states can't leave out.
#[cfg(test)]
pub(crate) const MOST_BUT_GYRO_BIAS: u32 =
    crate::blocks::ACCEL_BIAS | crate::blocks::MAG_BIAS | crate::blocks::IMU_CALIBRATION;

/// A list with the misalignment of the accelerometer and the scale errors of the gyroscope, which are parts of the calibration
/// of the IMU, beside both biases.
#[cfg(test)]
pub(crate) const PARTS_OF_THE_CALIBRATION: u32 = crate::blocks::ACCEL_BIAS
    | crate::blocks::GYRO_BIAS
    | crate::blocks::ACCEL_MISALIGNMENT
    | crate::blocks::GYRO_SCALE;

/// A list with the error of the lever arm of the GNSS antenna, beside both biases.
#[cfg(test)]
pub(crate) const WITH_THE_LEVER_ARM: u32 =
    crate::blocks::ACCEL_BIAS | crate::blocks::GYRO_BIAS | crate::blocks::GNSS_LEVER_ARM;

#[cfg(test)]
pub(crate) mod tests {
    use estimate::manifold::Manifold;
    use estimate::model::{GaussianProcess, LinearizeProcess};
    use nalgebra::{SMatrix, SVector};
    use uom::si::f64::Time;
    use uom::si::{angle, time, velocity};

    use super::{InsNoise, sample_of, sample_state as state};
    use crate::state::narrow;
    use crate::{
        AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, MagBiasWalk, Motion, NavState, NavState15,
        NavState39, Vec3, WindWalk, blocks, mechanize,
    };

    type Matrix39 = SMatrix<f64, 39, 39>;

    /// The numbers are in SI units.
    pub(crate) const NOISE: InsNoise = InsNoise {
        accel: AccelNoise::from_si(0.05),
        gyro: GyroNoise::from_si(1e-3),
        accel_bias: AccelBiasWalk::from_si(1e-3),
        gyro_bias: GyroBiasWalk::from_si(1e-5),
        baro_bias: BaroBiasWalk::from_si(0.2),
        mag_bias: MagBiasWalk::from_si(3e-8),
        wind: WindWalk::from_si(0.3),
    };

    fn motion() -> Motion {
        Motion {
            rotation: Vec3::forward_right_down::<angle::radian>(0.01, -0.03, 0.02),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.03, 0.05, -0.12),
            duration: Time::new::<time::second>(0.01),
        }
    }

    /// The transition Jacobian by central differences through `boxplus` and `boxminus`.
    fn differences(start: &NavState39<f64>, transition: impl Fn(&NavState39<f64>) -> NavState39<f64>) -> Matrix39 {
        let mut jacobian = Matrix39::zeros();
        for (index, mut column) in jacobian.column_iter_mut().enumerate() {
            let size = match index {
                0..3 => 10.0,
                3..6 => 0.01,
                _ => 1e-4,
            };
            let mut step = SVector::<f64, 39>::zeros();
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
    fn the_transition_is_the_mechanization() {
        let start = state();
        assert_eq!(NOISE.transition(&start, &motion()), mechanize(&start, &motion()));
    }

    #[test]
    fn in_no_time_no_error_changes() {
        let (nothing, _) = motion().split(0.0);
        let jacobian = NOISE.transition_jacobian(&state(), &nothing).unwrap();
        assert_eq!(jacobian, Matrix39::identity());
    }

    fn assert_is_a_covariance(noise: &Matrix39) {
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
        let noise: Matrix39 = NOISE.process_noise(&state(), &motion);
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
        assert!(
            [19, 20]
                .iter()
                .all(|state| (noise[(*state, *state)] - 0.09 * seconds).abs() < 1e-15)
        );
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
        let half: Matrix39 = NOISE.process_noise(&start, &first);
        let transition = NOISE.transition_jacobian(&middle, &second).unwrap();
        let halves = transition * half * transition.transpose() + half;
        let whole: Matrix39 = NOISE.process_noise(&start, &whole);
        for (row, column) in [(0, 0), (0, 3), (3, 0), (3, 3)] {
            let expected = whole.fixed_view::<3, 3>(row, column);
            let error = (halves.fixed_view::<3, 3>(row, column) - expected).amax();
            assert!(error <= 1e-4 * expected.amax(), "block ({row}, {column}): {error}");
        }
    }

    /// Checks the transition Jacobian of a state with the blocks of the list `B` against central differences.
    fn check_jacobian<const E: usize, const N: usize, const B: u32>() {
        let start = sample_of::<E, N, B>();
        let analytic: SMatrix<f64, N, N> = NOISE.transition_jacobian(&start, &motion()).unwrap();
        for index in 0..N {
            let size = match index {
                0..3 => 10.0,
                3..6 => 0.01,
                _ => 1e-4,
            };
            let mut step = SVector::<f64, N>::zeros();
            step[index] = size;
            let forward = mechanize(&start.boxplus(&step), &motion());
            let backward = mechanize(&start.boxplus(&-step), &motion());
            let column = forward.boxminus(&backward) / (2.0 * size);
            let error = (analytic.column(index) - column).amax();
            assert!(error < 2e-5, "column {index} of {N}: largest difference {error:e}");
        }
    }

    #[test]
    fn the_jacobian_of_any_list_of_blocks_matches_differences() {
        check_jacobian::<0, 9, { blocks::NONE }>();
        check_jacobian::<0, 12, { blocks::ACCEL_BIAS }>();
        check_jacobian::<2, 14, { blocks::GYRO_BIAS | blocks::WIND }>();
        check_jacobian::<3, 15, { blocks::ACCEL_BIAS | blocks::MAG_BIAS }>();
        check_jacobian::<18, 27, { blocks::IMU_CALIBRATION }>();
        check_jacobian::<21, 33, { blocks::GYRO_BIAS | blocks::MAG_BIAS | blocks::IMU_CALIBRATION }>();
        check_jacobian::<3, 12, { blocks::GYRO_SCALE }>();
        check_jacobian::<3, 18, { super::WITH_THE_LEVER_ARM }>();
        check_jacobian::<6, 15, { blocks::WIND | blocks::BARO_BIAS | blocks::GNSS_LEVER_ARM }>();
        check_jacobian::<6, 15, { blocks::ACCEL_MISALIGNMENT }>();
        check_jacobian::<9, 24, { super::PARTS_OF_THE_CALIBRATION }>();
        check_jacobian::<10, 19, { blocks::BARO_BIAS | blocks::ACCEL_SCALE | blocks::GYRO_MISALIGNMENT }>();
    }

    /// The four parts of the calibration together are the whole: all that a filter gets is the same, bit for bit.
    #[test]
    fn the_four_parts_of_the_calibration_are_the_whole() {
        const PARTS: u32 =
            blocks::ACCEL_SCALE | blocks::ACCEL_MISALIGNMENT | blocks::GYRO_SCALE | blocks::GYRO_MISALIGNMENT;
        let whole = sample_of::<18, 27, { blocks::IMU_CALIBRATION }>();
        let parts = sample_of::<18, 27, PARTS>();
        assert_eq!(parts.imu_calibration(), whole.imu_calibration());
        assert_eq!(
            mechanize(&parts, &motion()).boxminus(&parts).map(f64::to_bits),
            mechanize(&whole, &motion()).boxminus(&whole).map(f64::to_bits)
        );
        assert_eq!(
            NOISE.transition_jacobian(&parts, &motion()).unwrap().map(f64::to_bits),
            NOISE.transition_jacobian(&whole, &motion()).unwrap().map(f64::to_bits)
        );
        assert_eq!(
            NOISE.process_noise(&parts, &motion()).map(f64::to_bits),
            NOISE.process_noise(&whole, &motion()).map(f64::to_bits)
        );
    }

    /// A state that lists every block is the standard one with 39 dimensions: all that a filter gets is the same, bit for
    /// bit.
    #[test]
    fn a_list_of_the_standard_blocks_gives_the_same_bits() {
        let (standard, list) = (state(), sample_of::<24, 39, { blocks::ALL }>());
        let bits = |matrix: Matrix39| matrix.map(f64::to_bits);
        assert_eq!(mechanize(&list, &motion()).boxminus(&list).map(f64::to_bits), {
            let moved = mechanize(&standard, &motion());
            moved.boxminus(&standard).map(f64::to_bits)
        });
        assert_eq!(
            bits(NOISE.transition_jacobian(&list, &motion()).unwrap()),
            bits(NOISE.transition_jacobian(&standard, &motion()).unwrap())
        );
        assert_eq!(
            bits(NOISE.process_noise(&list, &motion())),
            bits(NOISE.process_noise(&standard, &motion()))
        );
    }

    #[test]
    fn a_state_without_a_block_has_no_noise_for_it() {
        let state = sample_of::<2, 14, { blocks::GYRO_BIAS | blocks::WIND }>();
        let noise: SMatrix<f64, 14, 14> = NOISE.process_noise(&state, &motion());
        let seconds = motion().duration.value;
        let expected = [(6, 1e-6), (9, 1e-10), (12, 0.09), (13, 0.09)];
        for (row, density) in expected {
            assert!(
                (noise[(row, row)] - density * seconds).abs() <= 1e-12 * density * seconds,
                "{row}"
            );
        }
    }

    /// Checks that an `f32` filter gets the `f64` matrices, rounded.
    fn check_single_precision<const E: usize, const N: usize, const B: u32>(double: &NavState<f64, E, N, B>) {
        let single = double.cast::<f32>();
        let process: SMatrix<f32, N, N> = NOISE.process_noise(&single, &motion());
        let expected: SMatrix<f64, N, N> = NOISE.process_noise(double, &motion());
        assert_eq!(process, expected.map(narrow::<f32>));
        let jacobian: SMatrix<f32, N, N> = NOISE.transition_jacobian(&single, &motion()).unwrap();
        let expected: SMatrix<f64, N, N> = NOISE.transition_jacobian(double, &motion()).unwrap();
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
