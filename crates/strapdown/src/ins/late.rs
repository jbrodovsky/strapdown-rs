//! What an INS does about measurements that come late.

use core::fmt::Debug;

use estimate::FilterError;
use estimate::filter::Filter;
use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate, Rollback, SplitInput, SplitSteps};
use estimate::manifold::Manifold;
use nalgebra::Const;
use nalgebra::RealField;
use uom::si::f64::Length;

use super::custom::{CustomMeasurement, NoCustom};
use super::gated::{GatedFilter, Step};
#[cfg(test)]
use super::gates::Gates;
use super::waiting::{Decisions, Stamped};
use super::{Ins, InsConfig};
use crate::{InsFilter, MeasurementReport, Micros, NavError, NavState, mechanize};

/// An [`Ins`] that [goes back](Ins::with_rollback) for late measurements.
pub type RollbackIns<F, T, const E: usize, const N: usize, const STEPS: usize, X = NoCustom, const AHEAD: usize = 4> =
    Ins<F, T, E, N, X, WithRollback<F, T, E, N, STEPS, X>, AHEAD>;

/// An [`Ins`] whose filter [waits](Ins::with_delayed_horizon) for late measurements.
pub type DelayedHorizonIns<
    F,
    T,
    const E: usize,
    const N: usize,
    const STEPS: usize,
    const WAITING: usize,
    X = NoCustom,
    const AHEAD: usize = 4,
> = Ins<F, T, E, N, X, WithDelayedHorizon<F, T, E, N, STEPS, WAITING, X>, AHEAD>;

/// What an [`Ins`] does about [late measurements](Ins#late-measurements): [`OnTime`], [`WithRollback`] or
/// [`WithDelayedHorizon`], and nothing else.
pub trait History<F: Filter, T: RealField + Copy, const E: usize, const N: usize, X>:
    sealed::Keeper<F, T, E, N, X>
{
}

impl<H, F: Filter, T: RealField + Copy, const E: usize, const N: usize, X> History<F, T, E, N, X> for H where
    H: sealed::Keeper<F, T, E, N, X>
{
}

mod sealed {
    use nalgebra::RealField;
    use uom::si::f64::Length;

    use super::{Filter, InsConfig, MeasurementReport, Micros, NavError, Stamped, Step};

    /// The filter of an INS, with what is needed to give it a measurement from before the present.
    pub trait Keeper<F: Filter, T: RealField + Copy, const E: usize, const N: usize, X> {
        /// The filter as it is, which can be behind the present.
        fn filter(&self) -> &F;

        /// What the receiver stated of the fixes that the position of the filter follows, as standard deviations along
        /// north, east and down.
        fn stated_by_receiver(&self) -> [Length; 3];

        /// The time of the filter.
        fn filter_time(&self) -> Micros;

        /// The state at the [`time`](Self::time).
        fn present(&self) -> F::State;

        /// Where the last step ended.
        fn time(&self) -> Micros;

        /// The oldest time from which a measurement can still be fused, or `None` if only one from the present can.
        fn horizon(&self) -> Option<Micros>;

        /// Goes on by one step, which ends at `end`. If the step fails, the time stays as it is.
        fn predict(
            &mut self,
            config: &InsConfig,
            step: Step,
            end: Micros,
            report: &mut dyn FnMut(MeasurementReport),
        ) -> Result<(), NavError>;

        /// Fuses a measurement from no later than the [`time`](Self::time), or keeps it for later. It is reported once,
        /// now or later.
        fn update(
            &mut self,
            config: &InsConfig,
            stamped: Stamped<X>,
            report: &mut dyn FnMut(MeasurementReport),
        ) -> Result<(), NavError>;

        /// Gives the reports that it has held back, and the first of the errors.
        fn finish(&mut self, _report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
            Ok(())
        }
    }
}

/// What became of one measurement.
#[derive(Clone, Copy, Debug)]
pub struct Verdict {
    reports: [Option<MeasurementReport>; 2],
    outcome: Result<(), NavError>,
}

impl Verdict {
    /// Passes on the reports, and the error unless `outcome` has one already.
    fn pass_on(self, report: &mut dyn FnMut(MeasurementReport), outcome: &mut Result<(), NavError>) {
        self.reports.into_iter().flatten().for_each(report);
        if outcome.is_ok() {
            *outcome = self.outcome;
        }
    }
}

/// Fuses `stamped`, which is from the time of the filter.
fn fuse<F, T, const E: usize, const N: usize, const B: u32, X>(
    filter: &mut GatedFilter<F, T, E, N>,
    config: &InsConfig,
    stamped: &Stamped<X>,
) -> Verdict
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    X: CustomMeasurement<F, T>,
{
    let mut decisions = Decisions::default();
    let outcome = filter.update(config, &stamped.measurement, &mut decisions);
    Verdict {
        reports: stamped.reports(decisions),
        outcome,
    }
}

/// An [`Ins`] that takes every measurement as it comes, and can't use a late one. This is the default.
#[derive(Clone, Debug)]
pub struct OnTime<F, T, const E: usize, const N: usize> {
    filter: GatedFilter<F, T, E, N>,
    time: Micros,
}

impl<F, T, const E: usize, const N: usize> OnTime<F, T, E, N> {
    pub(super) const fn new(filter: GatedFilter<F, T, E, N>, time: Micros) -> Self {
        Self { filter, time }
    }

    #[cfg(test)]
    pub(super) const fn filter_mut(&mut self) -> &mut F {
        &mut self.filter.filter
    }

    #[cfg(test)]
    pub(super) const fn gates(&self) -> Option<&Gates<T>> {
        self.filter.gates.as_ref()
    }
}

impl<F, T, const E: usize, const N: usize, const B: u32, X> sealed::Keeper<F, T, E, N, X> for OnTime<F, T, E, N>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    X: CustomMeasurement<F, T>,
{
    fn filter(&self) -> &F {
        &self.filter.filter
    }

    fn stated_by_receiver(&self) -> [Length; 3] {
        self.filter.stated_by_receiver
    }

    fn filter_time(&self) -> Micros {
        self.time
    }

    fn present(&self) -> NavState<T, E, N, B> {
        self.filter.filter.mean()
    }

    fn time(&self) -> Micros {
        self.time
    }

    fn horizon(&self) -> Option<Micros> {
        None
    }

    fn predict(
        &mut self,
        config: &InsConfig,
        step: Step,
        end: Micros,
        _: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        self.filter.predict(&config.noise, &step)?;
        self.time = end;
        Ok(())
    }

    fn update(
        &mut self,
        config: &InsConfig,
        stamped: Stamped<X>,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let mut outcome = Ok(());
        fuse(&mut self.filter, config, &stamped).pass_on(report, &mut outcome);
        outcome
    }
}

/// How `estimate`'s wrappers predict and update the filter of an INS.
#[derive(Clone, Debug)]
pub struct InsModels<X> {
    config: InsConfig,
    measurement: core::marker::PhantomData<fn() -> X>,
}

impl<X> InsModels<X> {
    const fn new(config: InsConfig) -> Self {
        Self {
            config,
            measurement: core::marker::PhantomData,
        }
    }
}

impl<F, T, const E: usize, const N: usize, const B: u32, X> Models<GatedFilter<F, T, E, N>> for InsModels<X>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    X: CustomMeasurement<F, T>,
{
    type Input = Step;
    type Measurement = Stamped<X>;
    type Report = Verdict;

    fn predict(&self, filter: &mut GatedFilter<F, T, E, N>, step: &Step) -> Result<(), FilterError> {
        filter.predict(&self.config.noise, step)
    }

    /// Never an error: one is in the verdict, so that the replay of the other measurements goes on.
    fn update(&self, filter: &mut GatedFilter<F, T, E, N>, stamped: &Stamped<X>) -> Result<Verdict, FilterError> {
        Ok(fuse(filter, &self.config, stamped))
    }
}

impl<F, T, const E: usize, const N: usize, const B: u32, X> SplitInput<GatedFilter<F, T, E, N>, Micros> for InsModels<X>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    X: CustomMeasurement<F, T>,
{
    fn split(&self, step: &Step, from: Micros, at: Micros, to: Micros) -> Option<(Step, Step)> {
        if !(from < at && at < to) {
            return None;
        }
        let fraction = at.since(from)?.as_seconds() / to.since(from)?.as_seconds();
        let (first, second) = step.motion.split(fraction);
        Some((
            Step { motion: first, ..*step },
            Step {
                motion: second,
                ..*step
            },
        ))
    }
}

impl<F, T, const E: usize, const N: usize, const B: u32, X> PropagateEstimate<GatedFilter<F, T, E, N>> for InsModels<X>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    X: CustomMeasurement<F, T>,
{
    fn propagate(&self, state: &NavState<T, E, N, B>, step: &Step) -> Result<NavState<T, E, N, B>, FilterError> {
        Ok(mechanize(state, &step.motion))
    }
}

/// Reports a measurement as unused that a wrapper refused with `error`. Being too late, or one too many, is no error.
fn refuse<X>(
    stamped: &Stamped<X>,
    error: FilterError,
    report: &mut dyn FnMut(MeasurementReport),
) -> Result<(), NavError> {
    stamped.report_unused(report);
    match error {
        FilterError::OutsideHorizon | FilterError::BufferFull => Ok(()),
        error => Err(error.into()),
    }
}

/// An [`Ins`] [with a rollback](Ins::with_rollback). `F` is an [`InsFilter`](crate::InsFilter) on any
/// [`NavState`], and `X` what [`Ins::with_custom`] takes.
#[derive(Clone, Debug)]
pub struct WithRollback<F, T, const E: usize, const N: usize, const STEPS: usize, X>(
    Rollback<GatedFilter<F, T, E, N>, InsModels<X>, Micros, STEPS, SplitSteps>,
)
where
    GatedFilter<F, T, E, N>: Filter<State: Manifold<Dim = Const<N>> + Clone + Debug>,
    InsModels<X>: Models<GatedFilter<F, T, E, N>, Input = Step, Measurement = Stamped<X>>,
    X: Clone + Debug;

impl<F, T, const E: usize, const N: usize, const B: u32, const STEPS: usize, X> WithRollback<F, T, E, N, STEPS, X>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    X: CustomMeasurement<F, T>,
{
    pub(super) fn new(now: OnTime<F, T, E, N>, config: InsConfig) -> Self {
        Self(Rollback::new(now.filter, InsModels::new(config), now.time).with_split_steps())
    }
}

impl<F, T, const E: usize, const N: usize, const B: u32, const STEPS: usize, X> sealed::Keeper<F, T, E, N, X>
    for WithRollback<F, T, E, N, STEPS, X>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    X: CustomMeasurement<F, T>,
{
    fn filter(&self) -> &F {
        &self.0.filter().filter
    }

    fn stated_by_receiver(&self) -> [Length; 3] {
        self.0.filter().stated_by_receiver
    }

    fn filter_time(&self) -> Micros {
        self.0.time()
    }

    fn present(&self) -> NavState<T, E, N, B> {
        self.filter().mean()
    }

    fn time(&self) -> Micros {
        self.0.time()
    }

    fn horizon(&self) -> Option<Micros> {
        Some(self.0.horizon())
    }

    fn predict(
        &mut self,
        _: &InsConfig,
        step: Step,
        end: Micros,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let mut outcome = Ok(());
        let predicted = self
            .0
            .predict_with(step, end, |verdict, _| verdict.pass_on(report, &mut outcome));
        outcome.and_then(|()| Ok(predicted?))
    }

    fn update(
        &mut self,
        _: &InsConfig,
        stamped: Stamped<X>,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let mut outcome = Ok(());
        let updated = self.0.update_with(stamped, stamped.measured_at, |verdict, _| {
            verdict.pass_on(report, &mut outcome);
        });
        match updated {
            Ok(()) => outcome,
            Err(error) => {
                let refused = refuse(&stamped, error, report);
                outcome.and(refused)
            }
        }
    }

    fn finish(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let mut outcome = Ok(());
        self.0.flush(|verdict, _| verdict.pass_on(report, &mut outcome));
        outcome
    }
}

/// An [`Ins`] [with a delayed horizon](Ins::with_delayed_horizon). `F` is an [`InsFilter`](crate::InsFilter) on any
/// [`NavState`], and `X` what [`Ins::with_custom`] takes.
#[derive(Clone, Debug)]
pub struct WithDelayedHorizon<F, T, const E: usize, const N: usize, const STEPS: usize, const WAITING: usize, X>(
    DelayedHorizon<GatedFilter<F, T, E, N>, InsModels<X>, Micros, STEPS, WAITING, SplitSteps>,
)
where
    GatedFilter<F, T, E, N>: Filter<State: Manifold<Dim = Const<N>> + Clone + Debug>,
    InsModels<X>: Models<GatedFilter<F, T, E, N>, Input = Step, Measurement = Stamped<X>>,
    X: Clone + Debug;

impl<F, T, const E: usize, const N: usize, const B: u32, const STEPS: usize, const WAITING: usize, X>
    WithDelayedHorizon<F, T, E, N, STEPS, WAITING, X>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    X: CustomMeasurement<F, T>,
{
    pub(super) fn new(now: OnTime<F, T, E, N>, config: InsConfig) -> Result<Self, NavError> {
        let delayed = DelayedHorizon::new(now.filter, InsModels::new(config), now.time)?;
        Ok(Self(delayed.with_split_steps()))
    }
}

impl<F, T, const E: usize, const N: usize, const B: u32, const STEPS: usize, const WAITING: usize, X>
    sealed::Keeper<F, T, E, N, X> for WithDelayedHorizon<F, T, E, N, STEPS, WAITING, X>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    X: CustomMeasurement<F, T>,
{
    fn filter(&self) -> &F {
        &self.0.filter().filter
    }

    fn stated_by_receiver(&self) -> [Length; 3] {
        self.0.filter().stated_by_receiver
    }

    fn filter_time(&self) -> Micros {
        self.0.delayed_time()
    }

    fn present(&self) -> NavState<T, E, N, B> {
        *self.0.output()
    }

    fn time(&self) -> Micros {
        self.0.time()
    }

    fn horizon(&self) -> Option<Micros> {
        Some(self.0.delayed_time())
    }

    fn predict(
        &mut self,
        _: &InsConfig,
        step: Step,
        end: Micros,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let mut outcome = Ok(());
        let stepped = self
            .0
            .step_with(step, end, |verdict, _| verdict.pass_on(report, &mut outcome));
        outcome.and_then(|()| {
            stepped?;
            Ok(())
        })
    }

    fn update(
        &mut self,
        _: &InsConfig,
        stamped: Stamped<X>,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let mut outcome = Ok(());
        let updated = self.0.measure_with(stamped, stamped.measured_at, |verdict, _| {
            verdict.pass_on(report, &mut outcome);
        });
        match updated {
            Ok(()) => outcome,
            Err(error) => {
                let refused = refuse(&stamped, error, report);
                outcome.and(refused)
            }
        }
    }
}
