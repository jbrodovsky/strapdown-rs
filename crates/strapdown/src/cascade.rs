//! One navigator whose solution is a measurement of another, without counting twice what both know.

use estimate::FilterError;
use estimate::filter::Filter;
use estimate::gaussian::Ekf;
use estimate::manifold::Manifold as _;
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{RealField, SMatrix, SVector};
use uom::si::f64::Length;

use crate::error::check_more_than_zero;
use crate::gnss::{is_covariance, is_finite};
use crate::state::{narrow, wide};
use crate::{
    Body, CustomMeasurement, CustomUpdate, Ecef, Estimator, Fused, Geodetic, History, Ins, InsFilter, LinearVelocity,
    MeasurementKind, MeasurementReport, Micros, NavError, NavSolution, NavState, Position, Rot, Sensor, SensorEvent,
    SensorSample, SourceId, Vec3,
};

/// How many numbers a [`KnownSolution`] has.
const NUMBERS: usize = 9;
/// How often the interval that the weight is in is halved.
const HALVINGS: usize = 40;

/// Which navigators of a [`CascadedIns`] a [`Sensor`] is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The one whose solution the other gets.
    First,
    /// The one that gets it, and gives the solution.
    Second,
    /// Both of them.
    Both,
    /// None. The samples change nothing, and there is no report on them.
    Neither,
}

/// A navigator that can take in the solution of another one: an [`Ins`] whose
/// [custom measurement](Ins::with_custom) is a [`KnownSolution`].
pub trait SecondStage: Estimator {
    /// Takes in what another navigator found at `measured_at`.
    ///
    /// # Errors
    ///
    /// Those of [`Ins::handle_custom`].
    fn take_solution(
        &mut self,
        measured_at: Micros,
        solution: &KnownSolution,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError>;
}

impl<F, T, const E: usize, const N: usize, const B: u32, H, const AHEAD: usize> SecondStage
    for Ins<F, T, E, N, KnownSolution, H, AHEAD>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    KnownSolution: CustomMeasurement<F, T>,
    H: History<F, T, E, N, KnownSolution>,
{
    fn take_solution(
        &mut self,
        measured_at: Micros,
        solution: &KnownSolution,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        self.handle_custom(measured_at, *solution, report)
    }
}

/// Two navigators that go by the same IMU, the first of which gives its solution to the second as a [`KnownSolution`].
///
/// The solution of both is that of the second. It counts nothing twice, whatever the two have in common: the IMU, the
/// start, and even a sensor that is for [both](Stage::Both). So unlike the ones of a
/// [`FederatedIns`](crate::FederatedIns), they need no [larger variances](crate::InsConfig::shared_among).
///
/// The first navigator can be any [`Estimator`]. If it goes wrong slowly, the second follows it: only three can show
/// which one is wrong.
#[derive(Clone, Debug)]
pub struct CascadedIns<I, S, A> {
    first: I,
    second: S,
    stage_of: A,
    source: SourceId,
    interval: Micros,
    next: Micros,
}

impl<I: Estimator, S: SecondStage, A: Fn(Sensor) -> Stage> CascadedIns<I, S, A> {
    /// Gives the solution of `first` to `second` once per `interval`, as [`MeasurementKind::Position`] of `source`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the interval is zero.
    pub fn new(first: I, second: S, stage_of: A, source: SourceId, interval: Micros) -> Result<Self, NavError> {
        check_more_than_zero(interval.as_seconds(), "interval of a cascade")?;
        Ok(Self {
            first,
            second,
            stage_of,
            source,
            interval,
            next: interval,
        })
    }

    /// The navigator whose solution the other one gets.
    pub const fn first(&self) -> &I {
        &self.first
    }

    /// The navigator that gives the solution.
    pub const fn second(&self) -> &S {
        &self.second
    }

    fn give_to_both(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let first = self.first.handle(event, report);
        let second = self.second.handle(event, report);
        first.and(second)
    }

    /// The second navigator gets the solution of the first, if it is time for that.
    fn pass_on(&mut self, now: Micros, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        if now < self.next {
            return Ok(());
        }
        self.next = Micros(now.0.saturating_add(self.interval.0));
        let solution = KnownSolution::of(&self.first, self.source)?;
        self.second.take_solution(now, &solution, report)
    }
}

impl<I: Estimator, S: SecondStage, A: Fn(Sensor) -> Stage> Estimator for CascadedIns<I, S, A> {
    /// Gives the data of an IMU to both, and a sample of another sensor to whom it is for. `report` gets the reports
    /// of both.
    ///
    /// # Errors
    ///
    /// Returns the first error of the two. The second navigator gets its data all the same if the first fails.
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let Some(sensor) = Sensor::of(&event.sample) else {
            self.give_to_both(event, report)?;
            return match event.sample {
                SensorSample::Imu(_) => self.pass_on(event.measured_at, report),
                _ => Ok(()),
            };
        };
        match (self.stage_of)(sensor) {
            Stage::First => self.first.handle(event, report),
            Stage::Second => self.second.handle(event, report),
            Stage::Both => self.give_to_both(event, report),
            Stage::Neither => Ok(()),
        }
    }

    fn solution(&self) -> NavSolution {
        self.second.solution()
    }

    fn joint_covariance(&self) -> SMatrix<f64, 9, 9> {
        self.second.joint_covariance()
    }

    fn finish(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let first = self.first.finish(report);
        let second = self.second.finish(report);
        first.and(second)
    }

    fn lasting_position_error(&self) -> [Length; 3] {
        self.second.lasting_position_error()
    }
}

/// The position, velocity and attitude that another navigator has found, as a [custom measurement](Ins::with_custom)
/// of an [`Ins`].
///
/// A [`PositionFix`](crate::PositionFix) is taken to be independent of all that the filter knows. The solution of
/// another navigator isn't: its error now is much the same as a second ago, and both may go by the same IMU or have
/// the same receiver. Fused as a fix, once a second, it makes the filter too sure of itself.
///
/// So this is fused by *covariance intersection*. The filter gives up some of its own information for that of the
/// other solution:
///
/// ```text
/// information = (1 - share) * its own + share * that of the other
/// ```
///
/// The result is no surer than the truth allows, whatever the two have in common. The price is that it may be less
/// sure than it could be. The share is the one that makes the volume of the uncertainty of all states smallest. If
/// that is none, the other solution adds nothing, and the report says [`Outcome::Unused`](crate::Outcome::Unused).
///
/// Its biases aren't part of it, so the filter knows its own less well afterwards. Give the solution once a second or
/// less often, not at each step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KnownSolution {
    /// Which navigator it is from.
    pub source: SourceId,
    /// Where the vehicle is: the point that the state of the INS describes.
    pub position: Vec3<Ecef, Position>,
    /// How fast this point moves relative to the Earth.
    pub velocity: Vec3<Ecef, LinearVelocity>,
    /// How the vehicle is turned.
    pub attitude: Rot<Body, Ecef>,
    /// The joint covariance of the position, the velocity and the attitude, three rows and columns each, along the
    /// Earth-fixed axes and in SI units. The error of the attitude is a rotation vector, as in a [`NavState`]. It has to be
    /// symmetric but for rounding, and positive definite.
    pub covariance: SMatrix<f64, 9, 9>,
}

impl KnownSolution {
    /// What `navigator` knows now.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::NearEarthCentre`] if its position has no latitude.
    pub fn of(navigator: &impl Estimator, source: SourceId) -> Result<Self, NavError> {
        let solution = navigator.solution();
        let to_ecef = Geodetic::from_ecef(&solution.position)?.ned_to_ecef();
        let turn = to_ecef.raw().to_rotation_matrix().into_inner();
        let mut each = SMatrix::<f64, 9, 9>::zeros();
        for start in [0, 3, 6] {
            each.fixed_view_mut::<3, 3>(start, start).copy_from(&turn);
        }
        let covariance = each * navigator.joint_covariance() * each.transpose();
        Ok(Self {
            source,
            position: solution.position,
            velocity: solution.velocity,
            attitude: solution.attitude,
            // Of an `f32` filter, the rounding can be more than is taken for symmetric.
            covariance: (covariance + covariance.transpose()) * 0.5,
        })
    }
}

impl<T, const E: usize, const N: usize, const B: u32> CustomMeasurement<Ekf<NavState<T, E, N, B>>, T> for KnownSolution
where
    T: RealField + Copy,
    Ekf<NavState<T, E, N, B>>: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
{
    fn kind(&self) -> MeasurementKind {
        MeasurementKind::Position(self.source)
    }

    fn degrees_of_freedom(&self) -> u8 {
        9
    }

    fn check(&self) -> Result<(), NavError> {
        let is_good = is_finite(self.position.si())
            && is_finite(self.velocity.si())
            && is_finite(&self.attitude.raw().coords)
            && is_finite(&self.covariance);
        if !is_good {
            return Err(NavError::NonFinite { what: "known solution" });
        }
        if !is_covariance(&self.covariance) {
            return Err(NavError::Invalid {
                what: "covariance of a known solution",
            });
        }
        Ok(())
    }

    fn fuse(&self, update: CustomUpdate<'_, Ekf<NavState<T, E, N, B>>, T>) -> Result<Fused, NavError> {
        let state = update.state();
        let own = update.covariance().fixed_view::<NUMBERS, NUMBERS>(0, 0).map(wide);
        let Some(share) = share(&own, &self.covariance, N) else {
            return Ok(update.skip());
        };
        let model = Offset {
            from: state,
            noise: (self.covariance / share).map(narrow),
        };
        let found = NavState::new(self.position, self.velocity, self.attitude);
        let offset = apart(&found, &state);
        update.with_share(1.0 - share, &model, &offset)
    }
}

/// How much of the information of the other solution to take, and how much less of the filter's own to keep, or `None`
/// if the other solution adds nothing.
///
/// It makes the determinant of the covariance of all `states` smallest.
fn share(own: &SMatrix<f64, 9, 9>, other: &SMatrix<f64, 9, 9>, states: usize) -> Option<f64> {
    let whiten = other.cholesky()?.l().try_inverse()?;
    let ratios = (whiten * own * whiten.transpose()).symmetric_eigenvalues();
    let unseen = f64::from(u8::try_from(states.saturating_sub(NUMBERS)).unwrap_or(u8::MAX));
    // The derivative of the logarithm of the determinant with respect to the share. It only grows.
    let slope = |share: f64| {
        let kept = 1.0 - share;
        let seen: f64 = ratios.iter().map(|ratio| (1.0 - ratio) / (kept + ratio * share)).sum();
        unseen / kept + seen
    };
    if slope(0.0) >= 0.0 {
        return None;
    }
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..HALVINGS {
        let middle = f64::midpoint(low, high);
        if slope(middle) < 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    Some(f64::midpoint(low, high))
}

/// How far the position, velocity and attitude of `state` are from those of `from`.
fn apart<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    from: &NavState<T, E, N, B>,
) -> SVector<T, NUMBERS> {
    state.boxminus(from).fixed_rows::<NUMBERS>(0).into_owned()
}

/// How far the position, the velocity and the attitude are from those of another state.
#[derive(Debug)]
pub(crate) struct Offset<T: RealField + Copy, const E: usize, const N: usize, const B: u32> {
    from: NavState<T, E, N, B>,
    noise: SMatrix<T, NUMBERS, NUMBERS>,
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> MeasurementModel<NavState<T, E, N, B>>
    for Offset<T, E, N, B>
{
    type Z = SVector<T, NUMBERS>;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> GaussianMeasurement<NavState<T, E, N, B>>
    for Offset<T, E, N, B>
{
    fn observe(&self, state: &NavState<T, E, N, B>) -> SVector<T, NUMBERS> {
        apart(state, &self.from)
    }

    fn measurement_noise(&self, _: &NavState<T, E, N, B>) -> SMatrix<T, NUMBERS, NUMBERS> {
        self.noise
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> LinearizeMeasurement<NavState<T, E, N, B>>
    for Offset<T, E, N, B>
{
    fn observation_jacobian(&self, _: &NavState<T, E, N, B>) -> Result<SMatrix<T, NUMBERS, N>, FilterError> {
        let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
        let mut jacobian = SMatrix::<T, NUMBERS, N>::zeros();
        jacobian.fixed_view_mut::<NUMBERS, NUMBERS>(0, 0).fill_with_identity();
        Ok(jacobian)
    }
}

#[cfg(test)]
mod tests;
