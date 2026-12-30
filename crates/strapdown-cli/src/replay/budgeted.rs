//! An INS whose filter carries an [error budget](strapdown::estimate::budget) along: how much of its covariance each source
//! of error has caused.

use strapdown::estimate::FilterError;
use strapdown::estimate::budget::ErrorBudget;
use strapdown::estimate::covariance::Covariance as _;
use strapdown::estimate::filter::{Filter, InflateObserved, Predict, Update};
use strapdown::estimate::gaussian::{Ekf, GaussianReport};
use strapdown::estimate::model::{GaussianMeasurement, GaussianProcess, MeasurementModel};
use strapdown::nalgebra::{Const, Matrix3, SMatrix};
use strapdown::uom::si::f64::Angle;
use strapdown::{
    AccelBiasWalk, AccelNoise, AirspeedModel, BaroBiasWalk, BaroModel, BodySpeedModel, CalibrationSigmas, Estimator,
    Geodetic, GravityModel, GroundPositionModel, GroundVelocityModel, GyroBiasWalk, GyroNoise, InsConfig, InsFilter,
    InsNoise, MagBiasWalk, MagModel, Motion, NavError, NavSolution, NavState, PositionModel, RestModel, SideslipModel,
    StartState, StateBlock, VelocityModel, WindWalk,
};

use super::{Search, search};
use crate::config::{Date, EstimatorConfig, EstimatorKind};

/// Room for the sources of a budget: up to 11 at the start, 7 of the process, 9 of the measurements, and the rejections.
const SOURCES: usize = 28;

/// What a rejected measurement adds: the filter grows less sure of what was measured.
const REJECTIONS: &str = "rejected measurements";
/// What the solution states on top of the covariance of the filter.
const LASTING: &str = "lasting GNSS error";

/// The part that one source of error has in the covariances of a solution, along north, east and down and in SI units.
#[derive(Clone, Debug)]
pub(crate) struct Share {
    pub(crate) source: &'static str,
    pub(crate) position: Matrix3<f64>,
    pub(crate) velocity: Matrix3<f64>,
    pub(crate) attitude: Matrix3<f64>,
}

/// An INS that knows its error budget.
pub(crate) trait BudgetedIns: Estimator {
    /// The share of each source. Together they are the covariances of the [solution](Estimator::solution).
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NearEarthCentre`] if the solution is there.
    fn shares(&self) -> Result<Vec<Share>, NavError>;
}

/// An EKF with its budget.
#[derive(Clone, Debug)]
struct Budgeted<const E: usize, const N: usize> {
    filter: Ekf<NavState<f64, E, N>>,
    budget: Box<ErrorBudget<f64, Const<N>, SOURCES>>,
}

impl<const E: usize, const N: usize> Budgeted<E, N> {
    fn new(start: &StartState, calibration: &CalibrationSigmas) -> Result<Self, NavError> {
        let filter = super::ekf(start, calibration)?;
        let mut budget = Box::new(ErrorBudget::new([])?);
        for (source, share) in shares_at_start::<E, N>(start, calibration)? {
            add(&mut budget, source, &share)?;
        }
        Ok(Self { filter, budget })
    }
}

/// Adds `share`, unless it is nothing: a source that never does anything takes no place.
fn add<const N: usize>(
    budget: &mut ErrorBudget<f64, Const<N>, SOURCES>,
    source: &'static str,
    share: &SMatrix<f64, N, N>,
) -> Result<(), FilterError> {
    if share.amax() > 0.0 {
        budget.add(source, share)?;
    }
    Ok(())
}

/// What each block of the state adds to the covariance at the start. The attitude has two sources: the tilt and the heading.
fn shares_at_start<const E: usize, const N: usize>(
    start: &StartState,
    calibration: &CalibrationSigmas,
) -> Result<Vec<(&'static str, SMatrix<f64, N, N>)>, NavError> {
    let whole: SMatrix<f64, N, N> = start.covariance_with(calibration)?;
    let mut without_heading = *start;
    without_heading.sigmas.heading = Angle::default();
    let without_heading: SMatrix<f64, N, N> = without_heading.covariance_with(calibration)?;
    // The blocks are independent of each other at the start, so the rows of a block have all of it.
    let rows_of = |matrix: &SMatrix<f64, N, N>, wanted: StateBlock| {
        let mut share = SMatrix::<f64, N, N>::zeros();
        for state in NavState::<f64, E, N>::layout().states() {
            if state.block == wanted {
                share.set_row(state.index, &matrix.row(state.index));
            }
        }
        share
    };
    let mut shares = Vec::new();
    for state in NavState::<f64, E, N>::layout().states() {
        let source = name_at_start(state.block);
        if shares.iter().any(|(name, _)| *name == source) {
            continue;
        }
        if state.block == StateBlock::Attitude {
            let tilt = rows_of(&without_heading, state.block);
            shares.push((source, tilt));
            shares.push(("heading at the start", rows_of(&whole, state.block) - tilt));
        } else {
            shares.push((source, rows_of(&whole, state.block)));
        }
    }
    Ok(shares)
}

/// What the uncertainty of `block` at the start is called.
const fn name_at_start(block: StateBlock) -> &'static str {
    match block {
        StateBlock::Position => "position at the start",
        StateBlock::Velocity => "velocity at the start",
        StateBlock::Attitude => "tilt at the start",
        StateBlock::AccelBias => "accelerometer bias at the start",
        StateBlock::GyroBias => "gyroscope bias at the start",
        StateBlock::BaroBias => "barometer bias at the start",
        StateBlock::MagBias => "magnetometer bias at the start",
        StateBlock::Wind => "wind at the start",
        other => other.name(),
    }
}

/// `noise` as the sum of its sources, each with nothing of the others.
const fn sources_of(noise: &InsNoise) -> [(&'static str, InsNoise); 7] {
    let none = InsNoise {
        accel: AccelNoise::from_si(0.0),
        gyro: GyroNoise::from_si(0.0),
        accel_bias: AccelBiasWalk::from_si(0.0),
        gyro_bias: GyroBiasWalk::from_si(0.0),
        baro_bias: BaroBiasWalk::from_si(0.0),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::from_si(0.0),
        blocks: noise.blocks,
    };
    let InsNoise {
        accel,
        gyro,
        accel_bias,
        gyro_bias,
        baro_bias,
        mag_bias,
        wind,
        ..
    } = *noise;
    [
        ("accelerometer noise", InsNoise { accel, ..none }),
        ("gyroscope noise", InsNoise { gyro, ..none }),
        ("accelerometer bias walk", InsNoise { accel_bias, ..none }),
        ("gyroscope bias walk", InsNoise { gyro_bias, ..none }),
        ("barometer bias walk", InsNoise { baro_bias, ..none }),
        ("magnetometer bias walk", InsNoise { mag_bias, ..none }),
        ("wind walk", InsNoise { wind, ..none }),
    ]
}

impl<const E: usize, const N: usize> Filter for Budgeted<E, N> {
    type State = NavState<f64, E, N>;
    type Belief = <Ekf<NavState<f64, E, N>> as Filter>::Belief;

    fn belief(&self) -> &Self::Belief {
        self.filter.belief()
    }
}

impl<const E: usize, const N: usize> Predict<InsNoise> for Budgeted<E, N> {
    fn predict(&mut self, noise: &InsNoise, motion: &Motion) -> Result<(), FilterError> {
        let mean = self.filter.belief().mean();
        let noises = sources_of(noise).map(|(source, one)| (source, one.process_noise(mean, motion)));
        let noises = noises.into_iter().filter(|(_, share)| share.amax() > 0.0);
        self.budget.predict(&self.filter, noise, motion, noises)?;
        self.filter.predict(noise, motion)
    }
}

/// Updates with these models, each of which has so many numbers and a noise of this name.
macro_rules! updates {
    ($($model:ident, $numbers:literal: $source:literal;)*) => {$(
        impl<const E: usize, const N: usize> Update<$model<f64>> for Budgeted<E, N> {
            type Report = GaussianReport<f64, Const<$numbers>>;

            fn update(
                &mut self,
                model: &$model<f64>,
                measured: &<$model<f64> as MeasurementModel<NavState<f64, E, N>>>::Z,
            ) -> Result<Self::Report, FilterError> {
                let before = self.filter.clone();
                let noise = model.measurement_noise(before.belief().mean());
                let report = self.filter.update(model, measured)?;
                self.budget
                    .update(&before, &self.filter, model, [($source, noise)])?;
                Ok(report)
            }
        }

        impl<const E: usize, const N: usize> InflateObserved<$model<f64>> for Budgeted<E, N> {
            fn inflate_observed(&mut self, model: &$model<f64>, factor: f64) -> Result<(), FilterError> {
                let before = self.filter.belief().covariance().dense();
                self.filter.inflate_observed(model, factor)?;
                let added = self.filter.belief().covariance().dense() - before;
                add(&mut self.budget, REJECTIONS, &added)
            }
        }
    )*};
}

updates! {
    PositionModel, 3: "GNSS position noise";
    GroundPositionModel, 2: "GNSS position noise";
    VelocityModel, 3: "GNSS velocity noise";
    GroundVelocityModel, 2: "GNSS velocity noise";
    BaroModel, 1: "barometer noise";
    MagModel, 1: "magnetometer noise";
    AirspeedModel, 1: "airspeed noise";
    SideslipModel, 1: "sideslip that is assumed";
    BodySpeedModel, 1: "speed noise";
    GravityModel, 3: "acceleration that is assumed";
    RestModel, 6: "IMU noise at rest";
}

impl<const E: usize, const N: usize> BudgetedIns for Search<Budgeted<E, N>, E, N>
where
    Budgeted<E, N>: InsFilter<f64, E, N>,
{
    fn shares(&self) -> Result<Vec<Share>, NavError> {
        let to_ned = Geodetic::from_ecef(&self.solution().position)?.ned_to_ecef().inverse();
        let turn = to_ned.raw().to_rotation_matrix().into_inner();
        let along_ned = |covariance: &SMatrix<f64, N, N>, first| {
            turn * covariance.fixed_view::<3, 3>(first, first) * turn.transpose()
        };
        let mut shares: Vec<_> = (self.best().filter().budget.shares())
            .map(|(source, covariance)| Share {
                source,
                position: along_ned(covariance, 0),
                velocity: along_ned(covariance, 3),
                attitude: along_ned(covariance, 6),
            })
            .collect();
        let lasting = self.lasting_position_error().map(|deviation| deviation.value);
        if lasting.iter().any(|deviation| *deviation > 0.0) {
            shares.push(Share {
                source: LASTING,
                position: Matrix3::from_diagonal(&lasting.map(|deviation| deviation * deviation).into()),
                velocity: Matrix3::zeros(),
                attitude: Matrix3::zeros(),
            });
        }
        if self.is_searching() {
            shares.push(other_headings(&self.solution(), &self.best().solution()));
        }
        Ok(shares)
    }
}

/// What a search for the heading adds to the covariance of the `best` estimator, because another one may be right: what its
/// `solution` states on top.
fn other_headings(solution: &NavSolution, best: &NavSolution) -> Share {
    Share {
        source: "other headings that may be right",
        position: more_than_nothing(solution.position_covariance.si() - best.position_covariance.si()),
        velocity: more_than_nothing(solution.velocity_covariance.si() - best.velocity_covariance.si()),
        attitude: more_than_nothing(solution.attitude_covariance.si() - best.attitude_covariance.si()),
    }
}

/// `difference` without what is negative in it. The others can be a little surer of themselves than the best one, and no
/// source takes anything away.
fn more_than_nothing(difference: Matrix3<f64>) -> Matrix3<f64> {
    let mut parts = difference.symmetric_eigen();
    parts.eigenvalues.apply(|variance| *variance = variance.max(0.0));
    parts.recompose()
}

/// The INS that `config` asks for, as [`AnyIns::new`](super::AnyIns::new) makes it, with a budget.
///
/// # Errors
///
/// Those of [`AnyIns::new`](super::AnyIns::new), and [`NavError::Invalid`] for a filter that isn't an EKF.
pub(crate) fn budgeted(
    config: &EstimatorConfig,
    start: &StartState,
    date: Option<Date>,
) -> Result<Box<dyn BudgetedIns>, NavError> {
    if config.kind != EstimatorKind::Ekf {
        return Err(NavError::Invalid {
            what: "kind: only an `ekf` can say where its uncertainty comes from",
        });
    }
    let ins_config = super::ins_config(config, start, date)?;
    let start = super::start_for(config, start)?;
    let has_two = config.baro || config.mag;
    match (config.imu_calibration, config.airspeed, has_two) {
        (false, false, false) => boxed::<0, 15>(config, &start, ins_config),
        (false, false, true) => boxed::<4, 19>(config, &start, ins_config),
        (false, true, _) => boxed::<6, 21>(config, &start, ins_config),
        (true, false, false) => boxed::<18, 33>(config, &start, ins_config),
        (true, false, true) => boxed::<22, 37>(config, &start, ins_config),
        (true, true, _) => boxed::<24, 39>(config, &start, ins_config),
    }
}

fn boxed<const E: usize, const N: usize>(
    config: &EstimatorConfig,
    start: &StartState,
    ins_config: InsConfig,
) -> Result<Box<dyn BudgetedIns>, NavError>
where
    Budgeted<E, N>: InsFilter<f64, E, N>,
{
    Ok(Box::new(search(config, start, ins_config, Budgeted::<E, N>::new)?))
}
