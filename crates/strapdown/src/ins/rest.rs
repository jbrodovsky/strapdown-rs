//! What an INS makes of a vehicle on the ground that stands still. [`Ins`](super::Ins#standing-still) says what for.
//!
//! The velocity of zero is the zero velocity update of Groves, section 15.3.1. What the IMU reads at rest holds the zero
//! angular rate update of section 15.3.2.

use estimate::FilterError;
use estimate::consistency::chi_squared_quantile;
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Matrix3, RealField, SMatrix, SVector, Vector3};
use uom::si::f64::{Time, Velocity};
use uom::si::velocity::meter_per_second;

use crate::process::attitude_matrix;
use crate::standstill::ImuSum;
use crate::state::{Groups, narrow, wide};
use crate::{
    Body, Covariance, GateConfig, ImuIncrement, InsNoise, LinearVelocity, Motion, Movement, NavError, NavState, Ned,
    RotationVector, Standstill, Vec3, VelocityModel, earth_rate, gravity,
};

/// How far the velocity of a vehicle that stands may be off zero, as a standard deviation in m/s. It may still roll out
/// when the standstill is seen, and has begun to roll before that is over.
const STANDING_SPEED: f64 = 0.05;
/// What the means of a gyroscope and an accelerometer without noise are still uncertain by, in rad/s and in m/s^2.
const LEAST_DEVIATIONS: [f64; 2] = [1e-6, 1e-3];

/// Knows whether the vehicle stands, and what the IMU has measured since.
#[derive(Clone, Debug)]
pub(super) struct Rest {
    detector: Standstill,
    limits: BelievableLimits,
    /// Whether the state is held.
    held: bool,
    /// What the IMU measured on top of what it would at rest, in the block that isn't over yet. If the vehicle turns out to
    /// have moved in it, the filter gets this.
    withheld: (Vec3<Body, RotationVector>, Vec3<Body, LinearVelocity>),
}

/// How large the normalised squares of the innovations may be for a standstill to be believable.
#[derive(Clone, Copy, Debug)]
pub(super) struct BelievableLimits {
    velocity: f64,
    means: f64,
}

impl BelievableLimits {
    /// Those of `gate`, but no wider than those of the default gate. A wrong standstill does more harm than one that is found
    /// a block later.
    fn of(gate: Option<&GateConfig>) -> Result<Self, FilterError> {
        let widest = GateConfig::default().probability;
        let probability = gate.map_or(widest, |gate| gate.probability.min(widest));
        Ok(Self {
            velocity: chi_squared_quantile(probability, 3)?,
            means: chi_squared_quantile(probability, 6)?,
        })
    }
}

/// What a block of IMU data shows of a vehicle that stands.
#[derive(Clone, Copy, Debug)]
pub(super) struct Standing {
    pub(super) means: ImuMeans,
    /// Whether the filter has yet to learn the means. It has integrated those of the first block already, before anyone
    /// knew that the vehicle stands.
    pub(super) are_news: bool,
}

/// The mean rate and specific force of an IMU at rest, along the body axes in SI units.
#[derive(Clone, Copy, Debug)]
pub(super) struct ImuMeans {
    pub(super) values: SVector<f64, 6>,
    /// How uncertain the rate and the force are by the noise at rest.
    pub(super) at_rest: [f64; 2],
    /// The same by the noise that the filter is told, and no less than at rest.
    pub(super) by_filter: [f64; 2],
}

impl ImuMeans {
    /// The means over `block`, for a vehicle that stands by these `limits` and a filter that is told this `noise`.
    pub(super) fn of(block: &ImuSum, limits: &Movement, noise: &InsNoise) -> Self {
        let (rate, force) = (block.rate(), block.specific_force());
        let mut values = SVector::<f64, 6>::zeros();
        values.fixed_rows_mut::<3>(0).copy_from(rate.si());
        values.fixed_rows_mut::<3>(3).copy_from(force.si());
        let (rate, force) = limits.deviations_of_a_block();
        let root = libm::sqrt(block.duration.as_seconds());
        let at_rest = at_least([rate.value, force.value]);
        let [rate, force] = at_least([noise.gyro.si() / root, noise.accel.si() / root]);
        let [least_rate, least_force] = at_rest;
        Self {
            values,
            at_rest,
            by_filter: [rate.max(least_rate), force.max(least_force)],
        }
    }
}

/// These deviations with [`LEAST_DEVIATIONS`] on top.
fn at_least([rate, force]: [f64; 2]) -> [f64; 2] {
    let [least_rate, least_force] = LEAST_DEVIATIONS;
    [libm::hypot(rate, least_rate), libm::hypot(force, least_force)]
}

impl Rest {
    /// `gate` is the one behind which the filter is.
    pub(super) fn new(limits: Movement, gate: Option<&GateConfig>) -> Result<Self, NavError> {
        Ok(Self {
            detector: Standstill::new(limits)?,
            limits: BelievableLimits::of(gate)?,
            held: false,
            withheld: (Vec3::zeros(), Vec3::zeros()),
        })
    }

    /// What the filter is to integrate instead of what the IMU `measured`, if the state is held: what an IMU at rest in
    /// `state` reads. The rest is withheld.
    pub(super) fn hold_back<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        &mut self,
        measured: &ImuIncrement,
        state: &NavState<T, E, N, B>,
    ) -> Option<ImuIncrement> {
        if !self.held {
            return None;
        }
        let at_rest = increment_at_rest(state, measured);
        let (angle, velocity) = &mut self.withheld;
        *angle = *angle + measured.angle - at_rest.angle;
        *velocity = *velocity + measured.velocity - at_rest.velocity;
        Some(at_rest)
    }

    /// If the state isn't held any more, gives all that was withheld, once. It has no duration, because the filter has
    /// integrated that time already.
    pub(super) fn release(&mut self) -> Option<Motion> {
        let nothing = (Vec3::zeros(), Vec3::zeros());
        if self.held || self.withheld == nothing {
            return None;
        }
        let (rotation, velocity) = core::mem::replace(&mut self.withheld, nothing);
        Some(Motion {
            rotation,
            velocity,
            duration: Time::default(),
        })
    }

    /// Looks for a standstill in what the IMU `measured`. At the end of a block, says whether the vehicle stood in it, and with what
    /// means. The filter has to agree by [`hold`](Self::hold), or the state is let go.
    pub(super) fn look(&mut self, measured: &ImuIncrement, noise: &InsNoise) -> Result<Option<Standing>, NavError> {
        self.detector.update(measured)?;
        let Some(block) = self.detector.finished_block() else {
            return Ok(None);
        };
        let was_held = core::mem::replace(&mut self.held, false);
        let standing = Standing {
            means: ImuMeans::of(&block, self.detector.limits(), noise),
            are_news: was_held,
        };
        Ok(self.detector.is_still().then_some(standing))
    }

    pub(super) const fn limits(&self) -> BelievableLimits {
        self.limits
    }

    /// Holds the state from now on, and forgets what was withheld, because it was only noise.
    pub(super) fn hold(&mut self) {
        self.held = true;
        self.withheld = (Vec3::zeros(), Vec3::zeros());
    }

    /// Lets the state go and looks for a standstill afresh, as at a gap in the IMU data. What was withheld can still be
    /// [released](Self::release).
    pub(super) fn start_over(&mut self) {
        self.detector.start_over();
        self.held = false;
    }
}

/// What the IMU of a vehicle that stands in `state` would read over the interval of `measured`.
pub(super) fn increment_at_rest<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    measured: &ImuIncrement,
) -> ImuIncrement {
    let to_body = state.attitude.inverse();
    let duration = measured.interval.as_time();
    let mut rate = to_body * earth_rate() + state.gyro_bias();
    let mut force = to_body * -gravity(&state.position) + state.accel_bias();
    if let Some(calibration) = state.imu_calibration() {
        rate = Vec3::from_si(miscalibrated(&calibration.gyro, rate.si()));
        force = Vec3::from_si(miscalibrated(&calibration.accel, force.si()));
    }
    ImuIncrement {
        angle: rate * duration,
        velocity: force * duration,
        interval: measured.interval,
    }
}

/// The reading of which [`mechanize`](crate::mechanize) makes `calibrated`. It takes out `calibration` times the reading, not
/// times the true motion, so this is a series, whose terms get smaller by a factor of a hundred or more.
fn miscalibrated(calibration: &Matrix3<f64>, calibrated: &Vector3<f64>) -> Vector3<f64> {
    let first = calibrated + calibration * calibrated;
    calibrated + calibration * first
}

/// The model of the velocity of a vehicle that stands in `state`. What it measures is zero.
pub(super) fn standing_velocity<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
) -> Result<VelocityModel<T>, NavError> {
    let deviations = [Velocity::new::<meter_per_second>(STANDING_SPEED).value; 3];
    let covariance = Covariance::<Ned, _>::from_standard_deviations::<meter_per_second>(deviations);
    VelocityModel::of_other(&state.position, &covariance, Vec3::zeros(), Vec3::zeros())
}

/// Predicts the means that the IMU of a vehicle at rest reads: the turn of the Earth and what holds the vehicle against
/// gravity, each with the bias of its sensor.
///
/// They show the biases of the gyroscope and the tilt, but no heading: that would only show in how the turn of the Earth
/// is shared between the axes, which is far below the noise of a small gyroscope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestModel<T: RealField + Copy> {
    noise: SMatrix<T, 6, 6>,
}

impl<T: RealField + Copy> RestModel<T> {
    /// For means with these standard deviations, of the rate in rad/s and of the force in m/s^2.
    pub(super) fn new(deviations: [f64; 2]) -> Self {
        let [rate, force] = deviations.map(|deviation| deviation * deviation);
        let variances = SVector::from([rate, rate, rate, force, force, force]);
        Self {
            noise: SMatrix::from_diagonal(&variances).map(narrow),
        }
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> MeasurementModel<NavState<T, E, N, B>>
    for RestModel<T>
{
    type Z = SVector<T, 6>;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> GaussianMeasurement<NavState<T, E, N, B>>
    for RestModel<T>
{
    fn observe(&self, state: &NavState<T, E, N, B>) -> SVector<T, 6> {
        let to_body = state.attitude.inverse();
        let (true_rate, true_force) = (to_body * earth_rate(), to_body * -gravity(&state.position));
        let mut rate = true_rate + state.gyro_bias();
        let mut force = true_force + state.accel_bias();
        if let Some(calibration) = state.imu_calibration() {
            rate = rate + Vec3::from_si(calibration.gyro * true_rate.si());
            force = force + Vec3::from_si(calibration.accel * true_force.si());
        }
        let mut means = SVector::<f64, 6>::zeros();
        means.fixed_rows_mut::<3>(0).copy_from(rate.si());
        means.fixed_rows_mut::<3>(3).copy_from(force.si());
        means.map(narrow)
    }

    fn measurement_noise(&self, _: &NavState<T, E, N, B>) -> SMatrix<T, 6, 6> {
        self.noise
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> LinearizeMeasurement<NavState<T, E, N, B>>
    for RestModel<T>
{
    fn observation_jacobian(&self, state: &NavState<T, E, N, B>) -> Result<SMatrix<T, 6, N>, FilterError> {
        let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
        let to_body = attitude_matrix(state).transpose();
        let mut jacobian = SMatrix::<f64, 6, N>::zeros();
        jacobian
            .fixed_view_mut::<3, 3>(0, 6)
            .copy_from(&(to_body * earth_rate().si().cross_matrix()));
        let groups = Groups::chosen::<N, B>();
        if let Some(column) = groups.gyro_bias {
            jacobian.fixed_view_mut::<3, 3>(0, column).fill_with_identity();
        }
        jacobian
            .fixed_view_mut::<3, 3>(3, 6)
            .copy_from(&(to_body * (-gravity(&state.position)).si().cross_matrix()));
        if let Some(column) = groups.accel_bias {
            jacobian.fixed_view_mut::<3, 3>(3, column).fill_with_identity();
        }
        if let Some(calibration) = state.imu_calibration() {
            let rate = to_body * earth_rate().si();
            let force = to_body * -gravity(&state.position).si();
            // Each number of a matrix adds one axis of the true motion to one reading.
            let mut element = 0_usize;
            for (first_row, motion) in [(3_usize, force), (0, rate)] {
                for (axis, reading) in motion
                    .iter()
                    .flat_map(|axis| [0_usize, 1, 2].map(|reading| (*axis, reading)))
                {
                    let row = first_row.saturating_add(reading);
                    let place = groups.calibration_element(element);
                    if let Some(entry) = place.and_then(|column| jacobian.get_mut((row, column))) {
                        *entry = axis;
                    }
                    element = element.saturating_add(1);
                }
            }
            // What the tilt adds to the readings goes through the calibration too.
            for (row, matrix) in [(0, calibration.gyro), (3, calibration.accel)] {
                let by_tilt: SMatrix<f64, 3, 3> = jacobian.fixed_view::<3, 3>(row, 6).into_owned();
                jacobian
                    .fixed_view_mut::<3, 3>(row, 6)
                    .copy_from(&(by_tilt + matrix * by_tilt));
            }
        }
        Ok(jacobian.map(narrow))
    }
}

/// Whether a filter with this `state` and `covariance` can believe that the vehicle stands, and that the IMU then reads
/// `means`. A vehicle that brakes evenly also has an IMU that reads the same all the time, but it reads another tilt.
///
/// The gates ask the same about the velocity, but a filter that goes back for late measurements only says later what they decided.
/// `limits` are how far off the two may be.
pub(super) fn is_believable<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    covariance: &SMatrix<T, N, N>,
    means: &ImuMeans,
    limits: BelievableLimits,
) -> bool {
    let covariance = covariance.map(wide);
    let velocity = standing_velocity(state).is_ok_and(|model| {
        LinearizeMeasurement::<NavState<T, E, N, B>>::observation_jacobian(&model, state).is_ok_and(|jacobian| {
            let expected = variances(&jacobian.map(wide), &covariance) + model.measurement_noise(state).map(wide);
            let innovation: Vector3<T> = model.observe(state);
            is_within(&innovation.map(wide), expected, limits.velocity)
        })
    });
    let model = RestModel::<T>::new(means.at_rest);
    let at_rest =
        LinearizeMeasurement::<NavState<T, E, N, B>>::observation_jacobian(&model, state).is_ok_and(|jacobian| {
            let expected = variances(&jacobian.map(wide), &covariance) + model.measurement_noise(state).map(wide);
            let innovation: SVector<T, 6> = model.observe(state) - means.values.map(narrow);
            is_within(&innovation.map(wide), expected, limits.means)
        });
    velocity && at_rest
}

/// The covariance of what is measured by `jacobian` in a state with this `covariance`.
fn variances<const M: usize, const N: usize>(
    jacobian: &SMatrix<f64, M, N>,
    covariance: &SMatrix<f64, N, N>,
) -> SMatrix<f64, M, M> {
    jacobian * covariance * jacobian.transpose()
}

/// Whether the normalised square of `innovation`, whose covariance is `expected`, is no more than `limit`.
fn is_within<const M: usize>(innovation: &SVector<f64, M>, expected: SMatrix<f64, M, M>, limit: f64) -> bool {
    expected
        .cholesky()
        .is_some_and(|factor| innovation.dot(&factor.solve(innovation)) <= limit)
}
