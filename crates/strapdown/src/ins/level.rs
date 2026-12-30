//! What an INS makes of gravity while nothing else shows it its velocity. [`Ins`](super::Ins#levelling-without-fixes) says what for.

use estimate::FilterError;
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{RealField, SMatrix, Vector3};
use uom::si::acceleration::meter_per_second_squared;
use uom::si::f64::Acceleration;

use super::usual::UsualAcceleration;
use crate::imu::turn;
use crate::process::attitude_matrix;
use crate::state::Groups;
use crate::state::narrow;
use crate::{
    AngularRate, Body, LinearAcceleration, MeasurementKind, MeasurementReport, Micros, Motion, NavState, Outcome, Vec3,
    gravity,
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
    /// Learns `sigma`, for a vehicle that moves nose first.
    learner: Option<Learner>,
}

/// Learns from the seconds in which something shows the velocity.
#[derive(Clone, Debug)]
struct Learner {
    usual: UsualAcceleration,
    /// The second that isn't over yet.
    block: Option<Motion>,
}

/// The mean specific force over a block.
#[derive(Clone, Copy, Debug)]
pub(super) struct MeanForce {
    /// Along the body axes at the end of the block. If `turn_rate` is zero, this is without what turns the velocity of the
    /// vehicle along with its axes.
    pub(super) force: Vec3<Body, LinearAcceleration>,
    /// How fast the velocity turned with the vehicle, if the force is to tell of the velocity too, or else zero.
    pub(super) turn_rate: Vec3<Body, AngularRate>,
    /// How far each component is off what holds the vehicle against gravity, as a standard deviation.
    pub(super) sigma: Acceleration,
}

/// Whether the filter has learned from what `report` is on how fast the vehicle is, if only by where it is from one time to the
/// next. A measurement that it rejected taught it nothing. Neither does the speed through the water count: the current may be
/// anything, and a log that reads ahead alone doesn't show how the vehicle rolls.
pub(super) const fn shows_velocity(report: &MeasurementReport) -> bool {
    let is_fused = matches!(report.outcome, Outcome::Accepted | Outcome::Forced);
    is_fused
        && matches!(
            report.kind,
            MeasurementKind::GnssPosition
                | MeasurementKind::GnssVelocity
                | MeasurementKind::Position(_)
                | MeasurementKind::Velocity(_)
                | MeasurementKind::Odometry(_)
                | MeasurementKind::Airspeed
                | MeasurementKind::StandingStill
        )
}

/// What a block shows.
struct Seen {
    /// The mean specific force along the body axes at the end, less `turning`.
    force: Vec3<Body, LinearAcceleration>,
    turn_rate: Vec3<Body, AngularRate>,
    /// The part of the force that turns the velocity as fast as the axes.
    turning: Vec3<Body, LinearAcceleration>,
}

impl Seen {
    /// Looks at a `block` that ends in `state`, or returns `None` if the force in it isn't about as large as gravity makes it.
    fn new<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        block: &Motion,
        state: &NavState<T, E, N, B>,
    ) -> Option<Self> {
        let turn_rate = block.rotation / block.duration;
        let turning = turning(turn_rate, state);
        let force = turn(-block.rotation) * (block.velocity / block.duration) - turning;
        let ratio = force.si().norm() / gravity(&state.position).si().norm();
        ((ratio - 1.0).abs() < MOST_OFF).then_some(Self {
            force,
            turn_rate,
            turning,
        })
    }
}

/// What turns the velocity of a vehicle that moves nose first at `turn_rate`.
fn turning<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    turn_rate: Vec3<Body, AngularRate>,
    state: &NavState<T, E, N, B>,
) -> Vec3<Body, LinearAcceleration> {
    let velocity = state.attitude.inverse() * state.velocity;
    Vec3::from_si(turn_rate.si().cross(velocity.si()))
}

/// The specific force on a vehicle that doesn't accelerate, as its accelerometer measures it.
fn force_at_rest<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
) -> Vec3<Body, LinearAcceleration> {
    state.attitude.inverse() * -gravity(&state.position) + state.accel_bias()
}

/// Adds `motion` to a block, and returns the block once it is over.
fn add_to(open: &mut Option<Motion>, motion: Motion) -> Option<Motion> {
    let block = open.take().map_or(motion, |block| block.then(&motion));
    if block.duration < BLOCK.as_time() {
        *open = Some(block);
        return None;
    }
    Some(block)
}

impl Learner {
    /// Takes in the `motion` up to `state`, whose velocity something else shows.
    fn learn<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        &mut self,
        motion: Motion,
        state: &NavState<T, E, N, B>,
    ) {
        let Some(block) = add_to(&mut self.block, motion) else {
            return;
        };
        if let Some(seen) = Seen::new(&block, state) {
            let acceleration = *(state.attitude * (seen.force - force_at_rest(state))).si();
            let up = state.position.si().normalize();
            self.usual.add(acceleration - up * acceleration.dot(&up));
        }
    }

    fn start_over(&mut self) {
        self.block = None;
        self.usual.start_over();
    }
}

impl Leveling {
    /// With `moves_nose_first`, it learns to use more than `sigma` while something else shows the velocity, and its force
    /// tells of the velocity in turns.
    pub(super) fn new(sigma: Acceleration, moves_nose_first: bool, start: Micros) -> Self {
        Self {
            sigma,
            block: None,
            aided_at: start,
            learner: moves_nose_first.then(|| Learner {
                usual: UsualAcceleration::new(sigma),
                block: None,
            }),
        }
    }

    /// Notes that something else shows the velocity `now`.
    pub(super) const fn note_aid(&mut self, now: Micros) {
        self.aided_at = now;
        self.block = None;
    }

    /// Begins a new block, as after a gap in the IMU data.
    pub(super) fn start_over(&mut self) {
        self.block = None;
        if let Some(learner) = &mut self.learner {
            learner.start_over();
        }
    }

    /// Takes in the `motion` up to `end`. At the end of a block, returns the mean force in it, if that is about as large as
    /// gravity makes it in `state`.
    ///
    /// A plane that turns flies on nose first, so a part of the force turns its velocity as fast as its axes. A multirotor may
    /// turn about without that. So this part is left out, and is taken to be as uncertain as it is large.
    pub(super) fn look<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        &mut self,
        motion: &Motion,
        end: Micros,
        state: &NavState<T, E, N, B>,
    ) -> Option<MeanForce> {
        let motion = Motion {
            rotation: motion.rotation - state.gyro_bias() * motion.duration,
            ..*motion
        };
        if end.since(self.aided_at)? <= BLOCK {
            if let Some(learner) = &mut self.learner {
                learner.learn(motion, state);
            }
            return None;
        }
        let sigma = self.learner.as_mut().map_or(self.sigma, |learner| {
            learner.start_over();
            learner.usual.sigma()
        });
        let block = add_to(&mut self.block, motion)?;
        let seen = Seen::new(&block, state)?;
        let (force, turn_rate) = if self.learner.is_some() {
            (seen.force + seen.turning, seen.turn_rate)
        } else {
            (seen.force, Vec3::zeros())
        };
        let sigma = libm::hypot(sigma.value, seen.turning.si().norm());
        Some(MeanForce {
            force,
            turn_rate,
            sigma: Acceleration::new::<meter_per_second_squared>(sigma),
        })
    }
}

/// Predicts the specific force on a vehicle that doesn't accelerate.
///
/// That is what holds it against gravity, with the bias of the accelerometer. If the vehicle moves nose first and turns, what
/// turns its velocity comes on top.
///
/// It shows the tilt, and no heading. In a turn, it also shows how fast such a vehicle is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GravityModel<T: RealField + Copy> {
    turn_rate: Vec3<Body, AngularRate>,
    noise: SMatrix<T, 3, 3>,
}

impl<T: RealField + Copy> GravityModel<T> {
    /// For the measurement `mean`.
    pub(super) fn new(mean: &MeanForce) -> Self {
        Self {
            turn_rate: mean.turn_rate,
            noise: SMatrix::from_diagonal_element(narrow(mean.sigma.value * mean.sigma.value)),
        }
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> MeasurementModel<NavState<T, E, N, B>>
    for GravityModel<T>
{
    type Z = Vector3<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> GaussianMeasurement<NavState<T, E, N, B>>
    for GravityModel<T>
{
    fn observe(&self, state: &NavState<T, E, N, B>) -> Vector3<T> {
        let force = force_at_rest(state) + turning(self.turn_rate, state);
        force.si().map(narrow)
    }

    fn measurement_noise(&self, _: &NavState<T, E, N, B>) -> SMatrix<T, 3, 3> {
        self.noise
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> LinearizeMeasurement<NavState<T, E, N, B>>
    for GravityModel<T>
{
    fn observation_jacobian(&self, state: &NavState<T, E, N, B>) -> Result<SMatrix<T, 3, N>, FilterError> {
        let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
        let to_body = attitude_matrix(state).transpose();
        let from_velocity = self.turn_rate.si().cross_matrix() * to_body;
        let from_tilt = to_body * (-gravity(&state.position)).si().cross_matrix()
            + from_velocity * state.velocity.si().cross_matrix();
        let mut jacobian = SMatrix::<f64, 3, N>::zeros();
        jacobian.fixed_view_mut::<3, 3>(0, 3).copy_from(&from_velocity);
        jacobian.fixed_view_mut::<3, 3>(0, 6).copy_from(&from_tilt);
        if let Some(column) = Groups::chosen::<N, B>().accel_bias {
            jacobian.fixed_view_mut::<3, 3>(0, column).fill_with_identity();
        }
        Ok(jacobian.map(narrow))
    }
}
