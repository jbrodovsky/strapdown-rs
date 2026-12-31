//! An INS that also works out what its measurements [say about each of its states](strapdown::estimate::observability).

use strapdown::estimate::FilterError;
use strapdown::estimate::covariance::Covariance as _;
use strapdown::estimate::filter::{Filter, InflateObserved, Predict, Update};
use strapdown::estimate::gaussian::{Ekf, GaussianReport};
use strapdown::estimate::model::{GaussianProcess, LinearizeProcess, MeasurementModel, ProcessModel};
use strapdown::estimate::observability::Observability;
use strapdown::nalgebra::allocator::Allocator;
use strapdown::nalgebra::{Const, DefaultAllocator, DimDiff, DimSub, Matrix3, SMatrix, SVector, U1};
use strapdown::{
    AirspeedModel, BaroModel, BodySpeedModel, CalibrationSigmas, Estimator, Geodetic, GravityModel,
    GroundPositionModel, GroundVelocityModel, InsConfig, InsFilter, InsNoise, MagModel, Motion, NavError, NavState,
    PositionModel, RestModel, SideslipModel, StartState, StateLayout, VelocityModel,
};

use super::{Search, search};
use crate::config::{Date, EstimatorConfig, EstimatorKind};

/// The deviation that a state gets if the config says that it is known exactly. The analysis needs a number above zero.
const EXACTLY_KNOWN: f64 = 1e-12;

/// What the measurements up to some moment say about the states at the start.
#[derive(Clone, Debug)]
pub(crate) struct Observed {
    /// What the states are. The first three blocks are along north, east and down here.
    pub(crate) layout: StateLayout,
    /// The deviation of each state at the start, in SI units.
    pub(crate) before: Vec<f64>,
    /// That which is left if the measurements are used, too.
    pub(crate) after: Vec<f64>,
    /// Mixtures of states about which the measurements say something or nothing, those with the least first.
    pub(crate) directions: Vec<ObservedDirection>,
}

/// A mixture of states.
#[derive(Clone, Debug)]
pub(crate) struct ObservedDirection {
    /// Which part of its uncertainty is left, from 0 to 1.
    pub(crate) left: f64,
    /// How much each state has in it. The shares add up to 1.
    pub(crate) shares: Vec<f64>,
}

/// An INS that knows what its measurements show.
pub(crate) trait ObservingIns: Estimator {
    /// What they have shown so far.
    ///
    /// # Errors
    ///
    /// Returns a [`NavError`] if the numbers don't allow an analysis.
    fn observed(&self) -> Result<Observed, NavError>;
}

/// An EKF with the observability of its states.
#[derive(Clone, Debug)]
struct Observing<const E: usize, const N: usize> {
    filter: Ekf<NavState<f64, E, N>>,
    span: Box<Observability<NavState<f64, E, N>>>,
    before: SVector<f64, N>,
}

/// Counts the errors of the position, the velocity and the attitude along north, east and down from here on. A step of it before all others turns what
/// the analysis says of the start.
struct AlongNed(Matrix3<f64>);

impl<const E: usize, const N: usize> ProcessModel<NavState<f64, E, N>> for AlongNed {
    type Input = ();
}

impl<const E: usize, const N: usize> GaussianProcess<NavState<f64, E, N>> for AlongNed {
    fn transition(&self, state: &NavState<f64, E, N>, (): &()) -> NavState<f64, E, N> {
        *state
    }

    fn process_noise(&self, _state: &NavState<f64, E, N>, (): &()) -> SMatrix<f64, N, N> {
        SMatrix::zeros()
    }
}

impl<const E: usize, const N: usize> LinearizeProcess<NavState<f64, E, N>> for AlongNed {
    fn transition_jacobian(&self, _state: &NavState<f64, E, N>, (): &()) -> Result<SMatrix<f64, N, N>, FilterError> {
        let mut turn = SMatrix::<f64, N, N>::identity();
        for block in [0, 3, 6] {
            turn.fixed_view_mut::<3, 3>(block, block).copy_from(&self.0);
        }
        Ok(turn)
    }
}

impl<const E: usize, const N: usize> Observing<E, N> {
    fn new(start: &StartState, calibration: &CalibrationSigmas) -> Result<Self, NavError> {
        let filter = super::ekf(start, calibration)?;
        let to_ecef = Geodetic::from_ecef(&start.position)?.ned_to_ecef();
        let along_ned = AlongNed(to_ecef.raw().to_rotation_matrix().into_inner());
        let state = *filter.belief().mean();
        let mut span = Box::new(Observability::new());
        span.predict(&state, &along_ned, &())?;
        let turn: SMatrix<f64, N, N> = along_ned.transition_jacobian(&state, &())?;
        let covariance = turn.transpose() * filter.belief().covariance().dense() * turn;
        Ok(Self {
            filter,
            span,
            before: covariance.diagonal().map(f64::sqrt),
        })
    }

    fn observed(&self) -> Result<Observed, NavError>
    where
        Const<N>: DimSub<U1>,
        DefaultAllocator: Allocator<DimDiff<Const<N>, U1>>,
    {
        let scales = self.before.map(|deviation| deviation.max(EXACTLY_KNOWN));
        let report = self.span.report(&scales)?;
        let directions = report.directions().map(|direction| ObservedDirection {
            left: (1.0 + direction.information()).recip().sqrt(),
            // The error is as large as the scales, and its shares are to be free of them.
            shares: direction
                .error()
                .iter()
                .zip(scales.iter())
                .map(|(error, scale)| (error / scale).powi(2))
                .collect(),
        });
        Ok(Observed {
            layout: NavState::<f64, E, N>::layout(),
            before: self.before.iter().copied().collect(),
            after: report.remaining_deviations().iter().copied().collect(),
            directions: directions.collect(),
        })
    }
}

impl<const E: usize, const N: usize> Filter for Observing<E, N> {
    type State = NavState<f64, E, N>;
    type Belief = <Ekf<NavState<f64, E, N>> as Filter>::Belief;

    fn belief(&self) -> &Self::Belief {
        self.filter.belief()
    }
}

impl<const E: usize, const N: usize> Predict<InsNoise> for Observing<E, N> {
    fn predict(&mut self, noise: &InsNoise, motion: &Motion) -> Result<(), FilterError> {
        self.span.predict(self.filter.belief().mean(), noise, motion)?;
        self.filter.predict(noise, motion)
    }
}

macro_rules! updates {
    ($($model:ident, $numbers:literal;)*) => {$(
        impl<const E: usize, const N: usize> Update<$model<f64>> for Observing<E, N> {
            type Report = GaussianReport<f64, Const<$numbers>>;

            fn update(
                &mut self,
                model: &$model<f64>,
                measured: &<$model<f64> as MeasurementModel<NavState<f64, E, N>>>::Z,
            ) -> Result<Self::Report, FilterError> {
                self.span.update(self.filter.belief().mean(), model)?;
                self.filter.update(model, measured)
            }
        }

        /// The filter gets less sure of what was measured. What the measurements show stays what it was.
        impl<const E: usize, const N: usize> InflateObserved<$model<f64>> for Observing<E, N> {
            fn inflate_observed(&mut self, model: &$model<f64>, factor: f64) -> Result<(), FilterError> {
                self.filter.inflate_observed(model, factor)
            }
        }
    )*};
}

updates! {
    PositionModel, 3;
    GroundPositionModel, 2;
    VelocityModel, 3;
    GroundVelocityModel, 2;
    BaroModel, 1;
    MagModel, 1;
    AirspeedModel, 1;
    SideslipModel, 1;
    BodySpeedModel, 1;
    GravityModel, 3;
    RestModel, 6;
}

impl<const E: usize, const N: usize> ObservingIns for Search<Observing<E, N>, E, N>
where
    Observing<E, N>: InsFilter<f64, E, N>,
    Const<N>: DimSub<U1>,
    DefaultAllocator: Allocator<DimDiff<Const<N>, U1>>,
{
    fn observed(&self) -> Result<Observed, NavError> {
        self.best().filter().observed()
    }
}

/// The INS that `config` asks for, as [`AnyIns::new`](super::AnyIns::new) makes it, with what its measurements show.
///
/// # Errors
///
/// Those of [`AnyIns::new`](super::AnyIns::new), and [`NavError::Invalid`] for a filter that isn't an EKF.
pub(crate) fn observing(
    config: &EstimatorConfig,
    start: &StartState,
    date: Option<Date>,
) -> Result<Box<dyn ObservingIns>, NavError> {
    config.refuse_schemes()?;
    config.refuse_chosen_blocks()?;
    if config.kind != EstimatorKind::Ekf {
        return Err(NavError::Invalid {
            what: "kind: only an `ekf` can say what its measurements show",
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
) -> Result<Box<dyn ObservingIns>, NavError>
where
    Observing<E, N>: InsFilter<f64, E, N>,
    Search<Observing<E, N>, E, N>: ObservingIns,
{
    Ok(Box::new(search(
        config,
        start,
        &config.calibration_sigmas(),
        ins_config,
        Observing::<E, N>::new,
    )?))
}
