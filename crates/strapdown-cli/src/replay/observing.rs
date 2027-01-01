//! An INS that also works out what its measurements [say about each of its states](strapdown::estimate::observability).

use strapdown::estimate::FilterError;
use strapdown::estimate::filter::{Filter, InflateObserved, Predict, Update, UpdateReport};
use strapdown::estimate::gaussian::Ekf;
use strapdown::estimate::manifold::Manifold;
use strapdown::estimate::model::{
    GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
};
use strapdown::estimate::observability::Observability;
use strapdown::nalgebra::allocator::Allocator;
use strapdown::nalgebra::{Const, DefaultAllocator, DimDiff, DimSub, Matrix3, SMatrix, SVector, U1};
use strapdown::{
    CustomMeasurement, Estimator, Geodetic, InsConfig, InsFilter, NavError, NavState, OutsideBlock, StartState,
    StateRow, WithOutside, blocks,
};

use super::{Search, by_blocks, search};
use crate::config::{Date, EstimatorConfig, EstimatorKind};

/// The deviation that a state gets if the config says that it is known exactly. The analysis needs a number above zero.
const EXACTLY_KNOWN: f64 = 1e-12;

/// What the measurements up to some moment say about the states at the start.
#[derive(Clone, Debug)]
pub struct Observed {
    /// What the states are. The first three blocks are along north, east and down here. All else has an entry for each of these, in their order.
    pub(crate) states: Vec<StateRow>,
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
pub trait ObservingIns: Estimator {
    /// What they have shown so far.
    ///
    /// # Errors
    ///
    /// Returns a [`NavError`] if the numbers don't allow an analysis.
    fn observed(&self) -> Result<Observed, NavError>;
}

/// A filter that says what its measurements show.
pub trait ShowsStates {
    /// What they have shown so far.
    ///
    /// # Errors
    ///
    /// Returns a [`NavError`] if the numbers don't allow an analysis.
    fn observed(&self) -> Result<Observed, NavError>;
}

/// The filter `F`, which linearizes its models, with the observability of its states.
#[derive(Clone, Debug)]
pub struct Observing<F, const E: usize, const N: usize, const B: u32 = { blocks::STANDARD }> {
    filter: F,
    span: Box<Observability<NavState<f64, E, N, B>>>,
    before: SVector<f64, N>,
    /// The states to report on.
    states: Vec<StateRow>,
}

/// Counts the errors of the position, the velocity and the attitude along north, east and down from here on. A step of it before all others turns what
/// the analysis says of the start.
struct AlongNed(Matrix3<f64>);

impl<const E: usize, const N: usize, const B: u32> ProcessModel<NavState<f64, E, N, B>> for AlongNed {
    type Input = ();
}

impl<const E: usize, const N: usize, const B: u32> GaussianProcess<NavState<f64, E, N, B>> for AlongNed {
    fn transition(&self, state: &NavState<f64, E, N, B>, (): &()) -> NavState<f64, E, N, B> {
        *state
    }

    fn process_noise(&self, _state: &NavState<f64, E, N, B>, (): &()) -> SMatrix<f64, N, N> {
        SMatrix::zeros()
    }
}

impl<const E: usize, const N: usize, const B: u32> LinearizeProcess<NavState<f64, E, N, B>> for AlongNed {
    fn transition_jacobian(&self, _state: &NavState<f64, E, N, B>, (): &()) -> Result<SMatrix<f64, N, N>, FilterError> {
        let mut turn = SMatrix::<f64, N, N>::identity();
        for block in [0, 3, 6] {
            turn.fixed_view_mut::<3, 3>(block, block).copy_from(&self.0);
        }
        Ok(turn)
    }
}

impl<F, const E: usize, const N: usize, const B: u32> Observing<F, E, N, B>
where
    F: InsFilter<f64, E, N, B>,
{
    /// Watches `filter`, which is at its start, and reports on these `states`.
    pub(super) fn new(filter: F, states: Vec<StateRow>) -> Result<Self, NavError> {
        let state = filter.mean();
        let to_ecef = Geodetic::from_ecef(&state.position)?.ned_to_ecef();
        let along_ned = AlongNed(to_ecef.raw().to_rotation_matrix().into_inner());
        let mut span = Box::new(Observability::new());
        span.predict(&state, &along_ned, &())?;
        let turn: SMatrix<f64, N, N> = along_ned.transition_jacobian(&state, &())?;
        let covariance = turn.transpose() * filter.covariance() * turn;
        Ok(Self {
            filter,
            span,
            before: covariance.diagonal().map(f64::sqrt),
            states,
        })
    }

    /// The numbers of the states to report on, out of those of all.
    fn of_states(&self, all: &[f64]) -> Vec<f64> {
        let number = |state: &StateRow| all.get(state.index).copied();
        self.states.iter().filter_map(number).collect()
    }
}

impl<F, const E: usize, const N: usize, const B: u32> ShowsStates for Observing<F, E, N, B>
where
    F: InsFilter<f64, E, N, B>,
    Const<N>: DimSub<U1>,
    DefaultAllocator: Allocator<DimDiff<Const<N>, U1>>,
{
    fn observed(&self) -> Result<Observed, NavError> {
        let scales = self.before.map(|deviation| deviation.max(EXACTLY_KNOWN));
        let report = self.span.report(&scales)?;
        let directions = report.directions().map(|direction| {
            let (errors, scales) = (direction.error(), scales.iter());
            // The error is as large as the scales, and its shares are to be free of them.
            let shares: Vec<_> = errors
                .iter()
                .zip(scales)
                .map(|(error, scale)| (error / scale).powi(2))
                .collect();
            ObservedDirection {
                left: (1.0 + direction.information()).recip().sqrt(),
                shares: self.of_states(&shares),
            }
        });
        // One that is made of states that the filter doesn't know of has next to nothing of the others.
        let is_of_these = |direction: &ObservedDirection| direction.shares.iter().sum::<f64>() > 0.5;
        Ok(Observed {
            states: self.states.clone(),
            before: self.of_states(self.before.as_slice()),
            after: self.of_states(report.remaining_deviations().as_slice()),
            directions: directions.filter(is_of_these).collect(),
        })
    }
}

impl<F: ShowsStates, P: OutsideBlock<COUNT>, const COUNT: usize> ShowsStates for WithOutside<F, P, COUNT> {
    fn observed(&self) -> Result<Observed, NavError> {
        self.filter().observed()
    }
}

impl<F: Filter, const E: usize, const N: usize, const B: u32> Filter for Observing<F, E, N, B> {
    type State = F::State;
    type Belief = F::Belief;

    fn belief(&self) -> &Self::Belief {
        self.filter.belief()
    }
}

impl<F, M, const E: usize, const N: usize, const B: u32> Predict<M> for Observing<F, E, N, B>
where
    F: InsFilter<f64, E, N, B> + Predict<M>,
    M: LinearizeProcess<NavState<f64, E, N, B>>,
{
    fn predict(&mut self, model: &M, input: &M::Input) -> Result<(), FilterError> {
        self.span.predict(&self.filter.mean(), model, input)?;
        self.filter.predict(model, input)
    }
}

impl<F, H, const E: usize, const N: usize, const B: u32> Update<H> for Observing<F, E, N, B>
where
    F: InsFilter<f64, E, N, B> + Update<H>,
    H: GaussianMeasurement<NavState<f64, E, N, B>> + LinearizeMeasurement<NavState<f64, E, N, B>>,
    DefaultAllocator: Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, Const<N>>,
{
    type Report = <F as Update<H>>::Report;

    fn update(&mut self, model: &H, measured: &H::Z) -> Result<Self::Report, FilterError> {
        self.span.update(&self.filter.mean(), model)?;
        self.filter.update(model, measured)
    }
}

/// The filter gets less sure of what was measured. What the measurements show stays what it was.
impl<F, H, const E: usize, const N: usize, const B: u32> InflateObserved<H> for Observing<F, E, N, B>
where
    Self: Update<H, State = F::State, Report = <F as Update<H>>::Report>,
    F: InflateObserved<H>,
    H: MeasurementModel<F::State>,
{
    fn inflate_observed(
        &mut self,
        model: &H,
        factor: <<Self as Update<H>>::Report as UpdateReport>::Scalar,
    ) -> Result<(), FilterError> {
        self.filter.inflate_observed(model, factor)
    }
}

impl<F, X, const E: usize, const N: usize, const B: u32> ObservingIns for Search<F, E, N, B, X>
where
    F: InsFilter<f64, E, N, B> + ShowsStates,
    X: CustomMeasurement<F, f64>,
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
    if config.kind != EstimatorKind::Ekf {
        return Err(NavError::Invalid {
            what: "kind: only an `ekf` can say what its measurements show",
        });
    }
    let ins_config = super::ins_config(config, start, date)?;
    let start = super::start_for(config, start)?;
    if let Some(chosen) = config.chosen_blocks() {
        return by_blocks::observing(config, chosen, &start, ins_config);
    }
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
    Observing<Ekf<NavState<f64, E, N>>, E, N>: InsFilter<f64, E, N> + ShowsStates,
    Ekf<NavState<f64, E, N>>: InsFilter<f64, E, N>,
{
    let ins: Search<Observing<Ekf<NavState<f64, E, N>>, E, N>, E, N> = search(
        config,
        start,
        &config.calibration_sigmas(),
        ins_config,
        |start, calibration| {
            let states = NavState::<f64, E, N>::layout().states().collect();
            Observing::new(super::ekf(start, calibration)?, states)
        },
    )?;
    Ok(Box::new(ins))
}
