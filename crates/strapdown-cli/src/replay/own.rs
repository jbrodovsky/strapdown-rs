//! States of one's own in the filter that a config asks for.

use std::fmt::{Debug, Formatter, Result as FormatResult};
use std::sync::Arc;

use strapdown::nalgebra::Matrix3;
use strapdown::{
    CalibrationSigmas, CustomMeasurement, Estimator, InsConfig, InsFilter, MeasurementKind, NavError, NavState,
    Observation, Observer, OutsideBlock, OutsideStates, SourceId, StartState, StateBlock, StateLayout, WithOutside,
    blocks,
};

use super::by_blocks::{ALL, ALL_BUT_LASTING, BlockEkf, in_roles, known_states};
use super::observing::{Observing, ObservingIns, ShowsStates};
use super::{Search, bias_covariances_of, search};
use crate::config::{BlockRole, ChosenBlocks, EstimatorConfig};

/// A block of states of one's own for the filter of an [`EstimatorConfig`], and the measurement that shows them.
///
/// [`OutsideBlock`] says what the states are and how they change. The [measurement](Self::Measurement) has to work with every list of
/// states and with every filter: implement its model for `NavState<f64, E, N, B>` with any `E`, `N` and `B`, and the measurement for any
/// filter `F` that can update with it, as the example does. It reads itself from the
/// numbers of a [`CustomSample`](strapdown::CustomSample) with
/// [`from_sample`](CustomMeasurement::from_sample), so a sensor gives it as a [`SensorEvent`](strapdown::SensorEvent) like any
/// other, it is in a [log](crate::log), and a replay fuses it again.
///
/// Give it to an estimator as [`OwnStates`].
pub trait OwnBlock<const COUNT: usize>: OutsideBlock<COUNT> + Clone + Debug + Send + Sync + 'static {
    /// What shows the states. [`NoCustom`](strapdown::NoCustom) if nothing does.
    type Measurement: Copy + Debug + Send + Sync + 'static;

    /// The other blocks that change what the sensor should read, such as the position for a distance. This is for the list of
    /// `strapdown states` only.
    const SEEN_WITH: &'static [StateBlock];

    /// The sources whose measurements this block reads. Empty for a block without a measurement.
    const SOURCES: &'static [SourceId] = &[];
}

/// The filter of an [`OwnBlock`], with room for the blocks in `B`.
type OwnFilter<P, const COUNT: usize, const E: usize, const N: usize, const B: u32> =
    WithOutside<BlockEkf<E, N, B>, P, COUNT>;
/// An [`OwnFilter`] with what its measurements show.
type ObservingOwnFilter<P, const COUNT: usize, const E: usize, const N: usize, const B: u32> =
    WithOutside<Observing<BlockEkf<E, N, B>, E, N, B>, P, COUNT>;
type OwnSearch<P, const COUNT: usize, const E: usize, const N: usize, const B: u32> =
    Search<OwnFilter<P, COUNT, E, N, B>, E, N, B, <P as OwnBlock<COUNT>>::Measurement>;

/// The states of an [`OwnBlock`] for an [`EstimatorConfig`], which has them as its [`own_states`](EstimatorConfig::own_states).
///
/// **Two are equal if they look the same with [`Debug`]**, which has the settings of the block.
#[derive(Clone)]
pub struct OwnStates {
    maker: Arc<dyn MakesOwnIns>,
    role: BlockRole,
}

impl OwnStates {
    /// The states of `block`, of which there can be from 1 to 6.
    pub fn new<P, const COUNT: usize>(block: P) -> Self
    where
        P: OwnBlock<COUNT>,
        Own<P, COUNT>: MakesOwnIns,
    {
        Self {
            maker: Arc::new(Own(block)),
            role: BlockRole::Estimated,
        }
    }

    /// What the filter does with them. It estimates them unless this says otherwise.
    #[must_use]
    pub fn with_role(self, role: BlockRole) -> Self {
        Self { role, ..self }
    }

    /// What the filter does with them.
    pub const fn role(&self) -> BlockRole {
        self.role
    }

    /// What they are called.
    pub fn states(&self) -> &'static OutsideStates {
        self.maker.states()
    }

    /// `layout` with these states after its own. `layout` is for the blocks in `list`.
    pub(super) fn layout(&self, list: u32) -> Option<StateLayout> {
        let states = self.states();
        let count = u32::try_from(states.states.len()).ok()?;
        StateLayout::of_blocks(list | blocks::outside(count))?.with_outside(states)
    }

    /// What its measurement shows in `layout`.
    pub(super) fn observations(&self, layout: &StateLayout) -> impl Iterator<Item = Observation> + use<> {
        let mut seen = self.maker.seen_with().to_vec();
        seen.push(StateBlock::Outside(self.states().name));
        let states = layout.select_blocks(&seen);
        self.maker.sources().iter().map(move |source| Observation {
            observer: Observer::Measurement(MeasurementKind::Custom(*source)),
            states,
        })
    }

    /// The INS with the `chosen` blocks and these.
    pub(super) fn ins(
        &self,
        config: &EstimatorConfig,
        chosen: ChosenBlocks,
        start: &StartState,
        settings: InsConfig,
    ) -> Result<Box<dyn OwnIns>, NavError> {
        self.maker.ins(&self.wanted(config, chosen, start, settings))
    }

    /// The same INS, with what its measurements show.
    pub(super) fn observing(
        &self,
        config: &EstimatorConfig,
        chosen: ChosenBlocks,
        start: &StartState,
        settings: InsConfig,
    ) -> Result<Box<dyn ObservingIns>, NavError> {
        self.maker.observing(&self.wanted(config, chosen, start, settings))
    }

    fn wanted<'a>(
        &self,
        config: &'a EstimatorConfig,
        chosen: ChosenBlocks,
        start: &'a StartState,
        settings: InsConfig,
    ) -> Wanted<'a> {
        Wanted {
            config,
            chosen,
            start,
            settings,
            is_considered: self.role == BlockRole::Considered,
        }
    }
}

impl Debug for OwnStates {
    fn fmt(&self, f: &mut Formatter<'_>) -> FormatResult {
        f.debug_struct("OwnStates")
            .field("block", &self.maker)
            .field("role", &self.role)
            .finish()
    }
}

impl PartialEq for OwnStates {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.maker, &other.maker) && self.role == other.role || format!("{self:?}") == format!("{other:?}")
    }
}

/// An INS with states of one's own.
pub trait OwnIns: Estimator + Debug + Send + Sync {
    /// The covariances of the biases of the accelerometer and the gyroscope.
    fn bias_covariances(&self) -> [Matrix3<f64>; 2];

    /// Another one like it.
    fn copy(&self) -> Box<dyn OwnIns>;
}

impl Clone for Box<dyn OwnIns> {
    fn clone(&self) -> Self {
        self.as_ref().copy()
    }
}

/// An [`OwnBlock`] whose number of states is part of the type.
#[derive(Clone, Copy, Debug)]
pub struct Own<P, const COUNT: usize>(P);

/// What makes the INS for an [`OwnBlock`]. [`Own`] does, for blocks of 1 to 6 states, if the measurement works with every list of
/// states.
pub trait MakesOwnIns: Debug + Send + Sync {
    /// What the states are called.
    fn states(&self) -> &'static OutsideStates;

    /// [`OwnBlock::SEEN_WITH`].
    fn seen_with(&self) -> &'static [StateBlock];

    /// [Custom measurement sources](OwnBlock::SOURCES).
    fn sources(&self) -> &'static [SourceId];

    /// Makes the INS.
    ///
    /// # Errors
    ///
    /// Those of [`AnyIns::new`](super::AnyIns::new).
    fn ins(&self, wanted: &Wanted<'_>) -> Result<Box<dyn OwnIns>, NavError>;

    /// Makes the INS, with what its measurements show.
    ///
    /// # Errors
    ///
    /// Those of [`AnyIns::new`](super::AnyIns::new).
    fn observing(&self, wanted: &Wanted<'_>) -> Result<Box<dyn ObservingIns>, NavError>;
}

/// The INS that an [`EstimatorConfig`] asks for.
#[derive(Clone, Copy, Debug)]
pub struct Wanted<'a> {
    config: &'a EstimatorConfig,
    chosen: ChosenBlocks,
    start: &'a StartState,
    settings: InsConfig,
    /// Whether the filter only considers the states of one's own.
    is_considered: bool,
}

impl<P, const COUNT: usize, const E: usize, const N: usize, const B: u32> OwnIns for OwnSearch<P, COUNT, E, N, B>
where
    P: OwnBlock<COUNT>,
    OwnFilter<P, COUNT, E, N, B>: InsFilter<f64, E, N, B> + Send + Sync,
    P::Measurement: CustomMeasurement<OwnFilter<P, COUNT, E, N, B>, f64>,
{
    fn bias_covariances(&self) -> [Matrix3<f64>; 2] {
        bias_covariances_of(self)
    }

    fn copy(&self) -> Box<dyn OwnIns> {
        Box::new(self.clone())
    }
}

impl Wanted<'_> {
    /// The filter at `start`, with room for the blocks in `B` and for the states of `block`.
    fn filter<P, const COUNT: usize, const E: usize, const N: usize, const B: u32>(
        &self,
        block: &P,
        start: &StartState,
        calibration: &CalibrationSigmas,
    ) -> Result<BlockEkf<E, N, B>, NavError>
    where
        P: OwnBlock<COUNT>,
        BlockEkf<E, N, B>: InsFilter<f64, E, N, B>,
    {
        let sigmas = self.config.blocks.sigmas(*calibration);
        let covariance = start.covariance_with_outside::<f64, P, COUNT, N, B>(&sigmas, block)?;
        in_roles(self.config, self.chosen, start, covariance, self.is_considered)
    }
}

/// The INS with a filter that has room for the blocks in `B`.
fn around<P, const COUNT: usize, const E: usize, const N: usize, const B: u32>(
    block: &P,
    wanted: &Wanted<'_>,
) -> Result<Box<dyn OwnIns>, NavError>
where
    P: OwnBlock<COUNT>,
    BlockEkf<E, N, B>: InsFilter<f64, E, N, B>,
    OwnFilter<P, COUNT, E, N, B>: InsFilter<f64, E, N, B> + Send + Sync,
    P::Measurement: CustomMeasurement<OwnFilter<P, COUNT, E, N, B>, f64>,
{
    let Wanted {
        config,
        start,
        settings,
        ..
    } = *wanted;
    let calibration = config.calibration_sigmas();
    let ins: OwnSearch<P, COUNT, E, N, B> = search(config, start, &calibration, settings, |start, calibration| {
        let filter = wanted.filter::<P, COUNT, E, N, B>(block, start, calibration)?;
        Ok(WithOutside::new(filter, block.clone()))
    })?;
    Ok(Box::new(ins))
}

/// As [`around`], with what the measurements show.
fn observing_around<P, const COUNT: usize, const E: usize, const N: usize, const B: u32>(
    block: &P,
    wanted: &Wanted<'_>,
) -> Result<Box<dyn ObservingIns>, NavError>
where
    P: OwnBlock<COUNT>,
    BlockEkf<E, N, B>: InsFilter<f64, E, N, B>,
    ObservingOwnFilter<P, COUNT, E, N, B>: InsFilter<f64, E, N, B> + ShowsStates + Send + Sync,
    P::Measurement: CustomMeasurement<ObservingOwnFilter<P, COUNT, E, N, B>, f64>,
{
    let Wanted {
        config,
        start,
        settings,
        ..
    } = *wanted;
    let layout = NavState::<f64, E, N, B>::layout().with_outside(P::STATES);
    let layout = layout.unwrap_or_else(NavState::<f64, E, N, B>::layout);
    let states = known_states(&layout, wanted.chosen.known);
    let calibration = config.calibration_sigmas();
    let ins: Search<ObservingOwnFilter<P, COUNT, E, N, B>, E, N, B, P::Measurement> =
        search(config, start, &calibration, settings, |start, calibration| {
            let filter = wanted.filter::<P, COUNT, E, N, B>(block, start, calibration)?;
            Ok(WithOutside::new(Observing::new(filter, states.clone())?, block.clone()))
        })?;
    Ok(Box::new(ins))
}

/// Which states there are is a part of the type of a filter, and nothing can be added to a number there. So each number of
/// states has its own lists.
macro_rules! makes_ins_with {
    ($($count:literal)*) => {$(
        impl<P> MakesOwnIns for Own<P, $count>
        where
            P: OwnBlock<$count>,
            P::Measurement: CustomMeasurement<OwnFilter<
                    P,
                    $count,
                    { blocks::extra_states(ALL_BUT_LASTING | blocks::outside($count)) },
                    { blocks::error_states(ALL_BUT_LASTING | blocks::outside($count)) },
                    { ALL_BUT_LASTING | blocks::outside($count) },
                >, f64>
                + CustomMeasurement<OwnFilter<
                    P,
                    $count,
                    { blocks::extra_states(ALL | blocks::outside($count)) },
                    { blocks::error_states(ALL | blocks::outside($count)) },
                    { ALL | blocks::outside($count) },
                >, f64>
                + CustomMeasurement<ObservingOwnFilter<
                    P,
                    $count,
                    { blocks::extra_states(ALL_BUT_LASTING | blocks::outside($count)) },
                    { blocks::error_states(ALL_BUT_LASTING | blocks::outside($count)) },
                    { ALL_BUT_LASTING | blocks::outside($count) },
                >, f64>
                + CustomMeasurement<ObservingOwnFilter<
                    P,
                    $count,
                    { blocks::extra_states(ALL | blocks::outside($count)) },
                    { blocks::error_states(ALL | blocks::outside($count)) },
                    { ALL | blocks::outside($count) },
                >, f64>,
        {
            fn states(&self) -> &'static OutsideStates {
                P::STATES
            }

            fn sources(&self) -> &'static [SourceId] {
                P::SOURCES
            }

            fn seen_with(&self) -> &'static [StateBlock] {
                P::SEEN_WITH
            }

            fn ins(&self, wanted: &Wanted<'_>) -> Result<Box<dyn OwnIns>, NavError> {
                if wanted.chosen.known & blocks::GNSS_ERROR == 0 {
                    around::<
                        P,
                        $count,
                        { blocks::extra_states(ALL_BUT_LASTING | blocks::outside($count)) },
                        { blocks::error_states(ALL_BUT_LASTING | blocks::outside($count)) },
                        { ALL_BUT_LASTING | blocks::outside($count) },
                    >(&self.0, wanted)
                } else {
                    around::<
                        P,
                        $count,
                        { blocks::extra_states(ALL | blocks::outside($count)) },
                        { blocks::error_states(ALL | blocks::outside($count)) },
                        { ALL | blocks::outside($count) },
                    >(&self.0, wanted)
                }
            }

            fn observing(&self, wanted: &Wanted<'_>) -> Result<Box<dyn ObservingIns>, NavError> {
                if wanted.chosen.known & blocks::GNSS_ERROR == 0 {
                    observing_around::<
                        P,
                        $count,
                        { blocks::extra_states(ALL_BUT_LASTING | blocks::outside($count)) },
                        { blocks::error_states(ALL_BUT_LASTING | blocks::outside($count)) },
                        { ALL_BUT_LASTING | blocks::outside($count) },
                    >(&self.0, wanted)
                } else {
                    observing_around::<
                        P,
                        $count,
                        { blocks::extra_states(ALL | blocks::outside($count)) },
                        { blocks::error_states(ALL | blocks::outside($count)) },
                        { ALL | blocks::outside($count) },
                    >(&self.0, wanted)
                }
            }
        }
    )*};
}

makes_ins_with!(1 2 3 4 5 6);
