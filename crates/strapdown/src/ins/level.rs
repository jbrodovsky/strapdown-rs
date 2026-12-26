//! What an INS makes of gravity while nothing else shows it its velocity. [`Ins`](super::Ins#levelling-without-fixes) says what for.

use estimate::FilterError;
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{RealField, SMatrix, Vector3};
use uom::si::acceleration::meter_per_second_squared;
use uom::si::f64::Acceleration;

use crate::imu::turn;
use crate::process::attitude_matrix;
use crate::state::narrow;
use crate::{
    Body, LinearAcceleration, MeasurementKind, MeasurementReport, Micros, Motion, NavState, Outcome, Vec3, gravity,
};

/// How long nothing may have shown the velocity before the INS levels itself, and over how long it then averages.
const BLOCK: Micros = Micros(1_000_000);
/// How far the mean specific force may be off what gravity makes it, as a share of that. A vehicle that turns or climbs away
/// harder doesn't show where down is.
const MOST_OFF: f64 = 0.1;

/// Averages the specific force over blocks of a second.
#[derive(Clone, Debug)]
pub(super) struct Leveling {
    /// By how much the mean acceleration of the vehicle over a block is off zero, as a standard deviation.
    sigma: Acceleration,
    /// The block that isn't over yet.
    block: Option<Motion>,
    /// When something last showed the velocity, or the state was held.
    aided_at: Micros,
}

/// The mean specific force over a block, less what turns the velocity of the vehicle along with its axes.
#[derive(Clone, Copy, Debug)]
pub(super) struct MeanForce {
    /// Along the body axes at the end of the block.
    pub(super) force: Vec3<Body, LinearAcceleration>,
    /// How far each component is off what holds the vehicle against gravity, as a standard deviation.
    pub(super) sigma: Acceleration,
}

/// Whether the filter has learned from what `report` is on how fast the vehicle is, if only by where it is from one time to the
/// next. A measurement that it rejected taught it nothing.
pub(super) const fn shows_velocity(report: &MeasurementReport) -> bool {
    let is_fused = matches!(report.outcome, Outcome::Accepted | Outcome::Forced);
    is_fused
        && matches!(
            report.kind,
            MeasurementKind::GnssPosition
                | MeasurementKind::GnssVelocity
                | MeasurementKind::Position(_)
                | MeasurementKind::Velocity(_)
                | MeasurementKind::Airspeed
                | MeasurementKind::StandingStill
        )
}

impl Leveling {
    pub(super) const fn new(sigma: Acceleration, start: Micros) -> Self {
        Self {
            sigma,
            block: None,
            aided_at: start,
        }
    }

    /// Notes that something else shows the velocity `now`.
    pub(super) const fn note_aid(&mut self, now: Micros) {
        self.aided_at = now;
        self.block = None;
    }

    /// Begins a new block, as after a gap in the IMU data.
    pub(super) const fn start_over(&mut self) {
        self.block = None;
    }

    /// Takes in the `motion` up to `end`. At the end of a block, returns the mean force in it, if that is about as large as
    /// gravity makes it in `state`.
    ///
    /// A plane that turns flies on nose first, so a part of the force turns its velocity as fast as its axes. A multirotor may
    /// turn about without that. So this part is left out, and is taken to be as uncertain as it is large.
    pub(super) fn look<T: RealField + Copy, const E: usize, const N: usize>(
        &mut self,
        motion: &Motion,
        end: Micros,
        state: &NavState<T, E, N>,
    ) -> Option<MeanForce> {
        if end.since(self.aided_at)? <= BLOCK {
            return None;
        }
        let motion = Motion {
            rotation: motion.rotation - state.gyro_bias() * motion.duration,
            ..*motion
        };
        let block = self.block.map_or(motion, |block| block.then(&motion));
        if block.duration < BLOCK.as_time() {
            self.block = Some(block);
            return None;
        }
        self.block = None;
        let to_end = turn(-block.rotation);
        let rate = block.rotation.si() / block.duration.value;
        let turning = Vec3::from_si(rate.cross((state.attitude.inverse() * state.velocity).si()));
        let force = to_end * (block.velocity / block.duration) - turning;
        let ratio = force.si().norm() / gravity(&state.position).si().norm();
        ((ratio - 1.0).abs() < MOST_OFF).then_some(MeanForce {
            force,
            sigma: Acceleration::new::<meter_per_second_squared>(libm::hypot(self.sigma.value, turning.si().norm())),
        })
    }
}

/// Predicts the specific force on a vehicle that doesn't accelerate: what holds it against gravity, with the bias of the
/// accelerometer.
///
/// It shows the tilt, and no heading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GravityModel<T: RealField + Copy> {
    noise: SMatrix<T, 3, 3>,
}

impl<T: RealField + Copy> GravityModel<T> {
    /// For a mean force that is off by `sigma` along each axis.
    pub(super) fn new(sigma: Acceleration) -> Self {
        Self {
            noise: SMatrix::from_diagonal_element(narrow(sigma.value * sigma.value)),
        }
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> MeasurementModel<NavState<T, E, N>> for GravityModel<T> {
    type Z = Vector3<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize> GaussianMeasurement<NavState<T, E, N>> for GravityModel<T> {
    fn observe(&self, state: &NavState<T, E, N>) -> Vector3<T> {
        let force = state.attitude.inverse() * -gravity(&state.position) + state.accel_bias();
        force.si().map(narrow)
    }

    fn measurement_noise(&self, _: &NavState<T, E, N>) -> SMatrix<T, 3, 3> {
        self.noise
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize> LinearizeMeasurement<NavState<T, E, N>> for GravityModel<T> {
    fn observation_jacobian(&self, state: &NavState<T, E, N>) -> Result<SMatrix<T, 3, N>, FilterError> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        let to_body = attitude_matrix(state).transpose();
        let mut jacobian = SMatrix::<f64, 3, N>::zeros();
        jacobian
            .fixed_view_mut::<3, 3>(0, 6)
            .copy_from(&(to_body * (-gravity(&state.position)).si().cross_matrix()));
        jacobian.fixed_view_mut::<3, 3>(0, 9).fill_with_identity();
        Ok(jacobian.map(narrow))
    }
}
