//! An INS with each way to deal with late measurements.

use std::panic::resume_unwind;
use std::thread;

use strapdown::nalgebra::SMatrix;
use strapdown::uom::si::f64::Length;
use strapdown::{
    CustomMeasurement, DelayedHorizonIns, Estimator, Ins, InsConfig, InsFilter, MeasurementReport, Micros, NavError,
    NavSolution, NoCustom, RollbackIns, SensorEvent, blocks,
};

use crate::config::LateMeasurements;

/// How many steps a rollback stores.
pub(crate) const ROLLBACK_STEPS: usize = 64;
/// By how many steps a delayed filter stays behind.
pub(crate) const DELAY_STEPS: usize = 40;
/// How many measurements can wait for a delayed filter.
pub(crate) const WAITING: usize = 32;

/// An INS around the filter `F` for each kind of [`LateMeasurements`]. They differ in size by a factor of 40.
#[derive(Debug)]
pub(super) enum InsByHistory<
    F: InsFilter<f64, E, N, B>,
    const E: usize,
    const N: usize,
    const B: u32 = { blocks::STANDARD },
    X: CustomMeasurement<F, f64> = NoCustom,
> {
    OnTime(Box<Ins<F, f64, E, N, X>>),
    Rollback(Box<RollbackIns<F, f64, E, N, ROLLBACK_STEPS, X>>),
    DelayedHorizon(Box<DelayedHorizonIns<F, f64, E, N, DELAY_STEPS, WAITING, X>>),
}

impl<F, X, const E: usize, const N: usize, const B: u32> InsByHistory<F, E, N, B, X>
where
    F: InsFilter<f64, E, N, B>,
    X: CustomMeasurement<F, f64>,
{
    pub(super) fn new(filter: F, start: Micros, config: InsConfig, late: LateMeasurements) -> Result<Self, NavError>
    where
        F: Send,
        X: Send,
    {
        let ins = Ins::with_custom(filter, start, config)?;
        Ok(match late {
            LateMeasurements::Unused => Self::OnTime(Box::new(ins)),
            LateMeasurements::Rollback => Self::Rollback(with_room(|| Ok(Box::new(ins.with_rollback())))?),
            LateMeasurements::DelayedHorizon => {
                Self::DelayedHorizon(with_room(|| ins.with_delayed_horizon().map(Box::new))?)
            }
        })
    }

    pub(super) fn filter(&self) -> &F {
        match self {
            Self::OnTime(ins) => ins.filter(),
            Self::Rollback(ins) => ins.filter(),
            Self::DelayedHorizon(ins) => ins.filter(),
        }
    }

    /// The covariance of the filter's state.
    pub(super) fn covariance(&self) -> SMatrix<f64, N, N> {
        match self {
            Self::OnTime(ins) => ins.covariance(),
            Self::Rollback(ins) => ins.covariance(),
            Self::DelayedHorizon(ins) => ins.covariance(),
        }
    }
}

impl<F, X, const E: usize, const N: usize, const B: u32> Clone for InsByHistory<F, E, N, B, X>
where
    F: InsFilter<f64, E, N, B> + Clone,
    X: CustomMeasurement<F, f64>,
{
    fn clone(&self) -> Self {
        match self {
            Self::OnTime(ins) => Self::OnTime(copy_of(&**ins)),
            Self::Rollback(ins) => Self::Rollback(copy_of(&**ins)),
            Self::DelayedHorizon(ins) => Self::DelayedHorizon(copy_of(&**ins)),
        }
    }
}

/// A copy of `ins`. In a function of its own, only the kind that is there takes the stack for it.
#[inline(never)]
fn copy_of<T: Clone>(ins: &T) -> Box<T> {
    Box::new(ins.clone())
}

/// How large the stack is on which an INS is made.
const ROOM: usize = 16 << 20;

/// What `make` returns. An INS is on the stack before it is in its box, and one with many states and a history takes more than a
/// megabyte there: more than a thread may have. So this makes it in a thread with enough room.
fn with_room<T: Send>(make: impl FnOnce() -> Result<T, NavError> + Send) -> Result<T, NavError> {
    let what = "late_measurements: the system has no thread to spare in which to make this INS";
    thread::scope(|scope| {
        let maker = thread::Builder::new().stack_size(ROOM).spawn_scoped(scope, make);
        let made = maker.map_err(|_| NavError::Invalid { what })?.join();
        made.unwrap_or_else(|panic| resume_unwind(panic))
    })
}

impl<F, X, const E: usize, const N: usize, const B: u32> Estimator for InsByHistory<F, E, N, B, X>
where
    F: InsFilter<f64, E, N, B>,
    X: CustomMeasurement<F, f64>,
{
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        match self {
            Self::OnTime(ins) => ins.handle(event, report),
            Self::Rollback(ins) => ins.handle(event, report),
            Self::DelayedHorizon(ins) => ins.handle(event, report),
        }
    }

    fn finish(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        match self {
            Self::OnTime(ins) => ins.finish(report),
            Self::Rollback(ins) => ins.finish(report),
            Self::DelayedHorizon(ins) => ins.finish(report),
        }
    }

    fn lasting_position_error(&self) -> [Length; 3] {
        match self {
            Self::OnTime(ins) => ins.lasting_position_error(),
            Self::Rollback(ins) => ins.lasting_position_error(),
            Self::DelayedHorizon(ins) => ins.lasting_position_error(),
        }
    }

    fn solution(&self) -> NavSolution {
        match self {
            Self::OnTime(ins) => ins.solution(),
            Self::Rollback(ins) => ins.solution(),
            Self::DelayedHorizon(ins) => ins.solution(),
        }
    }

    fn joint_covariance(&self) -> SMatrix<f64, 9, 9> {
        match self {
            Self::OnTime(ins) => ins.joint_covariance(),
            Self::Rollback(ins) => ins.joint_covariance(),
            Self::DelayedHorizon(ins) => ins.joint_covariance(),
        }
    }
}
