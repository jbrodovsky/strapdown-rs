//! What an INS makes of a vehicle on the ground that stands still. [`Ins`](super::Ins#standing-still) says what for.

use estimate::FilterError;
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Const, DimMin, RealField, SMatrix, SVector, Vector3};
use uom::si::f64::Velocity;
use uom::si::velocity::meter_per_second;

use crate::process::attitude_matrix;
use crate::standstill::ImuSum;
use crate::state::{narrow, wide};
use crate::{
    Body, Covariance, ImuIncrement, InsNoise, LinearVelocity, Movement, NavError, NavState, Ned, RotationVector,
    Standstill, Vec3, VelocityModel, earth_rate, gravity,
};

/// How far the velocity of a vehicle that stands may be off zero, as a standard deviation in m/s. It may still roll out
/// when the standstill is seen, and has begun to roll before that is over.
const STANDING_SPEED: f64 = 0.05;
/// The squares of three independent numbers with a deviation of 1 add up to more than this with a probability of 1e-3,
/// which is that of the default gate. A wrong standstill does more harm than one that is found a block later.
pub(super) const BELIEVABLE_OF_THREE: f64 = 16.266_236_196_238_1;
/// The same for six numbers.
pub(super) const BELIEVABLE_OF_SIX: f64 = 22.457_744_484_825_3;
/// What the means of a gyroscope and an accelerometer without noise are still uncertain by, in rad/s and in m/s^2.
const LEAST_DEVIATIONS: [f64; 2] = [1e-6, 1e-3];

/// Knows whether the vehicle stands, and what the IMU has measured since.
#[derive(Clone, Debug)]
pub(super) struct Rest {
    detector: Standstill,
    /// Whether the state is held.
    held: bool,
    /// What the IMU measured on top of what it would at rest, in the block that isn't over yet. If the vehicle turns out to
    /// have moved in it, the filter gets this.
    withheld: (Vec3<Body, RotationVector>, Vec3<Body, LinearVelocity>),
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
    /// The same by the noise that the filter is told.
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
        Self {
            values,
            at_rest: at_least([rate.value, force.value]),
            by_filter: at_least([noise.gyro.si() / root, noise.accel.si() / root]),
        }
    }
}

/// These deviations with [`LEAST_DEVIATIONS`] on top.
fn at_least([rate, force]: [f64; 2]) -> [f64; 2] {
    let [least_rate, least_force] = LEAST_DEVIATIONS;
    [libm::hypot(rate, least_rate), libm::hypot(force, least_force)]
}

impl Rest {
    pub(super) fn new(limits: Movement) -> Result<Self, NavError> {
        Ok(Self {
            detector: Standstill::new(limits)?,
            held: false,
            withheld: (Vec3::zeros(), Vec3::zeros()),
        })
    }

    /// Takes in what the IMU `measured`, and gives what the filter is to integrate for it. If the state is held, that is
    /// what an IMU at rest in `state` reads. After it was let go, it is `measured` with all that was withheld.
    pub(super) fn take_in<T: RealField + Copy, const E: usize, const N: usize>(
        &mut self,
        measured: &ImuIncrement,
        state: &NavState<T, E, N>,
    ) -> ImuIncrement {
        let (angle, velocity) = &mut self.withheld;
        if !self.held {
            let whole = ImuIncrement {
                angle: measured.angle + *angle,
                velocity: measured.velocity + *velocity,
                interval: measured.interval,
            };
            (*angle, *velocity) = (Vec3::zeros(), Vec3::zeros());
            return whole;
        }
        let at_rest = increment_at_rest(state, measured);
        *angle = *angle + measured.angle - at_rest.angle;
        *velocity = *velocity + measured.velocity - at_rest.velocity;
        at_rest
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

    /// Holds the state from now on, and forgets what was withheld, because it was only noise.
    pub(super) fn hold(&mut self) {
        self.held = true;
        self.withheld = (Vec3::zeros(), Vec3::zeros());
    }

    /// Forgets everything, as at a gap in the IMU data.
    pub(super) fn start_over(&mut self) {
        self.detector.start_over();
        self.held = false;
        self.withheld = (Vec3::zeros(), Vec3::zeros());
    }
}

/// What the IMU of a vehicle that stands in `state` would read over the interval of `measured`.
fn increment_at_rest<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    measured: &ImuIncrement,
) -> ImuIncrement {
    let to_body = state.attitude.inverse();
    let duration = measured.interval.as_time();
    ImuIncrement {
        angle: (to_body * earth_rate() + state.gyro_bias()) * duration,
        velocity: (to_body * -gravity(&state.position) + state.accel_bias()) * duration,
        interval: measured.interval,
    }
}

/// The model of the velocity of a vehicle that stands in `state`. What it measures is zero.
pub(super) fn standing_velocity<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
) -> Result<VelocityModel<T>, NavError> {
    let deviations = [Velocity::new::<meter_per_second>(STANDING_SPEED).value; 3];
    let covariance = Covariance::<Ned, _>::from_standard_deviations::<meter_per_second>(deviations);
    VelocityModel::new(&state.position, &covariance, Vec3::zeros(), Vec3::zeros())
}

/// Predicts the means that the IMU of a vehicle at rest reads: the turn of the Earth and what holds the vehicle against
/// gravity, each with the bias of its sensor.
///
/// They show the biases of the gyroscope and the tilt, but no heading: that would only show in how the turn of the Earth
/// is shared between the axes, which is far below the noise of a small gyroscope.
#[derive(Clone, Copy, Debug)]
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

impl<T: RealField + Copy, const E: usize, const N: usize> MeasurementModel<NavState<T, E, N>> for RestModel<T> {
    type Z = SVector<T, 6>;
}

impl<T: RealField + Copy, const E: usize, const N: usize> GaussianMeasurement<NavState<T, E, N>> for RestModel<T> {
    fn observe(&self, state: &NavState<T, E, N>) -> SVector<T, 6> {
        let to_body = state.attitude.inverse();
        let rate = to_body * earth_rate() + state.gyro_bias();
        let force = to_body * -gravity(&state.position) + state.accel_bias();
        let mut means = SVector::<f64, 6>::zeros();
        means.fixed_rows_mut::<3>(0).copy_from(rate.si());
        means.fixed_rows_mut::<3>(3).copy_from(force.si());
        means.map(narrow)
    }

    fn measurement_noise(&self, _: &NavState<T, E, N>) -> SMatrix<T, 6, 6> {
        self.noise
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> LinearizeMeasurement<NavState<T, E, N>> for RestModel<T> {
    fn observation_jacobian(&self, state: &NavState<T, E, N>) -> Result<SMatrix<T, 6, N>, FilterError> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        let to_body = attitude_matrix(state).transpose();
        let mut jacobian = SMatrix::<f64, 6, N>::zeros();
        jacobian
            .fixed_view_mut::<3, 3>(0, 6)
            .copy_from(&(to_body * earth_rate().si().cross_matrix()));
        jacobian.fixed_view_mut::<3, 3>(0, 12).fill_with_identity();
        jacobian
            .fixed_view_mut::<3, 3>(3, 6)
            .copy_from(&(to_body * (-gravity(&state.position)).si().cross_matrix()));
        jacobian.fixed_view_mut::<3, 3>(3, 9).fill_with_identity();
        Ok(jacobian.map(narrow))
    }
}

/// Whether a filter with this `state` and `covariance` can believe that the vehicle stands, and that the IMU then reads
/// `means`. A vehicle that brakes evenly also has an IMU that reads the same all the time, but it reads another tilt.
///
/// The gates ask the same, but a filter that goes back for late measurements only says later what they decided.
pub(super) fn is_believable<T: RealField + Copy, const E: usize, const N: usize>(
    state: &NavState<T, E, N>,
    covariance: &SMatrix<T, N, N>,
    means: &ImuMeans,
) -> bool {
    let covariance = covariance.map(wide);
    let velocity = standing_velocity(state).is_ok_and(|model| {
        LinearizeMeasurement::<NavState<T, E, N>>::observation_jacobian(&model, state).is_ok_and(|jacobian| {
            let expected = variances(&jacobian.map(wide), &covariance) + model.measurement_noise(state).map(wide);
            let innovation: Vector3<T> = model.observe(state);
            is_within(&innovation.map(wide), expected, BELIEVABLE_OF_THREE)
        })
    });
    let model = RestModel::<T>::new(means.at_rest);
    let at_rest =
        LinearizeMeasurement::<NavState<T, E, N>>::observation_jacobian(&model, state).is_ok_and(|jacobian| {
            let expected = variances(&jacobian.map(wide), &covariance) + model.measurement_noise(state).map(wide);
            let innovation: SVector<T, 6> = model.observe(state) - means.values.map(narrow);
            is_within(&innovation.map(wide), expected, BELIEVABLE_OF_SIX)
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
fn is_within<const M: usize>(innovation: &SVector<f64, M>, expected: SMatrix<f64, M, M>, limit: f64) -> bool
where
    Const<M>: DimMin<Const<M>, Output = Const<M>>,
{
    expected
        .cholesky()
        .is_some_and(|factor| innovation.dot(&(factor.inverse() * innovation)) <= limit)
}
