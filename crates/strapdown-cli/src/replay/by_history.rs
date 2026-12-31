//! An INS with each way to deal with late measurements.

use strapdown::nalgebra::SMatrix;
use strapdown::uom::si::f64::Length;
use strapdown::{
    DelayedHorizonIns, Estimator, Ins, InsConfig, InsFilter, MeasurementReport, Micros, NavError, NavSolution,
    RollbackIns, SensorEvent,
};

use crate::config::LateMeasurements;

/// How many steps a rollback stores.
const ROLLBACK_STEPS: usize = 64;
/// By how many steps a delayed filter stays behind.
const DELAY_STEPS: usize = 40;
/// How many measurements can wait for a delayed filter.
const WAITING: usize = 32;

/// An INS around the filter `F` for each kind of [`LateMeasurements`]. They differ in size by a factor of 40.
#[derive(Clone, Debug)]
pub(super) enum InsByHistory<F: InsFilter<f64, E, N>, const E: usize, const N: usize> {
    OnTime(Box<Ins<F, f64, E, N>>),
    Rollback(Box<RollbackIns<F, f64, E, N, ROLLBACK_STEPS>>),
    DelayedHorizon(Box<DelayedHorizonIns<F, f64, E, N, DELAY_STEPS, WAITING>>),
}

impl<F: InsFilter<f64, E, N>, const E: usize, const N: usize> InsByHistory<F, E, N> {
    pub(super) fn new(filter: F, start: Micros, config: InsConfig, late: LateMeasurements) -> Result<Self, NavError> {
        let ins = Ins::new(filter, start, config)?;
        Ok(match late {
            LateMeasurements::Unused => Self::OnTime(Box::new(ins)),
            LateMeasurements::Rollback => Self::Rollback(Box::new(ins.with_rollback())),
            LateMeasurements::DelayedHorizon => Self::DelayedHorizon(Box::new(ins.with_delayed_horizon()?)),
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

impl<F: InsFilter<f64, E, N>, const E: usize, const N: usize> Estimator for InsByHistory<F, E, N> {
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
