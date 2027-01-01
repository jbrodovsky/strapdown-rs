//! An INS whose filter has the blocks of states that a config chose.
//!
//! Which states a filter has is a part of its type, and there are thousands of lists of blocks. So this has a filter with
//! room for all of them, in which a block that is left out is held at zero: it starts there without any uncertainty, nothing makes it
//! uncertain and nothing corrects it. The others then get what they get in a filter that doesn't have it.

use std::sync::Arc;

use strapdown::estimate::covariance::{Considered, Dense};
use strapdown::estimate::gaussian::KalmanFilter;
use strapdown::nalgebra::{Const, Matrix3, SMatrix, SVector};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, BlockNoise, CalibrationSigmas, Estimator, GyroBiasWalk, InsConfig, InsFilter,
    InsNoise, MagBiasWalk, MeasurementKind, MeasurementReport, NavError, NavState, Outcome, SensorEvent, SensorSample,
    StartState, StateBlock, StateLayout, StateRow, Vec3, WindWalk, blocks,
};

use super::budgeted::{Budgeted, BudgetedIns};
use super::observing::{Observing, ObservingIns, ShowsStates};
use super::own::{OwnIns, OwnStates};
use super::{Search, bias_covariances_of, search};
use crate::config::{BlockRole, CALIBRATION, ChosenBlocks, EstimatorConfig};
use crate::scenario::TrueErrors;

/// The blocks that each filter here has room for.
const FEW: u32 = blocks::ACCEL_BIAS
    | blocks::GYRO_BIAS
    | blocks::BARO_BIAS
    | blocks::MAG_BIAS
    | blocks::WIND
    | blocks::GNSS_LEVER_ARM
    | blocks::ODOMETER_SCALE
    | blocks::WATER_CURRENT
    | blocks::GNSS_DELAY;
/// An INS with states for the lasting error of the receiver doesn't add that error to the uncertainty that it states, so
/// room for them isn't enough to be without.
const FEW_LASTING: u32 = FEW | blocks::GNSS_ERROR;
pub(super) const ALL_BUT_LASTING: u32 = FEW | CALIBRATION;
pub(super) const ALL: u32 = ALL_BUT_LASTING | blocks::GNSS_ERROR;

/// An EKF of which some states are considered.
pub(super) type BlockEkf<const E: usize, const N: usize, const B: u32> =
    KalmanFilter<NavState<f64, E, N, B>, BlockCovariance<N>>;
type BlockCovariance<const N: usize> = Considered<Dense<f64, Const<N>>, Const<N>>;
type BlockSearch<const E: usize, const N: usize, const B: u32> = Search<BlockEkf<E, N, B>, E, N, B>;

/// An INS with the blocks of a [`ChosenBlocks`].
#[derive(Clone, Debug)]
pub(super) struct InsByBlocks {
    ins: InsWithRoom,
    own: Option<StateLayout>,
    known: u32,
    airspeed: bool,
}

#[derive(Clone, Debug)]
enum InsWithRoom {
    Few(BlockSearch<{ blocks::extra_states(FEW) }, { blocks::error_states(FEW) }, FEW>),
    FewLasting(BlockSearch<{ blocks::extra_states(FEW_LASTING) }, { blocks::error_states(FEW_LASTING) }, FEW_LASTING>),
    AllButLasting(
        BlockSearch<
            { blocks::extra_states(ALL_BUT_LASTING) },
            { blocks::error_states(ALL_BUT_LASTING) },
            ALL_BUT_LASTING,
        >,
    ),
    All(BlockSearch<{ blocks::extra_states(ALL) }, { blocks::error_states(ALL) }, ALL>),
    /// It has room for all of them, and has states of one's own.
    Own(Box<dyn OwnIns>),
}

impl InsByBlocks {
    /// The INS that `config` asks for, with the blocks that it `chosen`. `start` has a deviation for the bias of each
    /// sensor in use.
    pub(super) fn new(
        config: &EstimatorConfig,
        chosen: ChosenBlocks,
        start: &StartState,
        settings: InsConfig,
    ) -> Result<Self, NavError> {
        let known = chosen.known;
        let settings = settings_of(config, chosen, settings);
        if let Some(own) = own_states(config) {
            return Ok(Self {
                ins: InsWithRoom::Own(own.ins(config, chosen, start, settings)?),
                own: own.layout(known),
                known,
                airspeed: config.airspeed,
            });
        }
        let ins = match (known & CALIBRATION != 0, known & blocks::GNSS_ERROR != 0) {
            (false, false) => InsWithRoom::Few(around(config, chosen, start, settings)?),
            (false, true) => InsWithRoom::FewLasting(around(config, chosen, start, settings)?),
            (true, false) => InsWithRoom::AllButLasting(around(config, chosen, start, settings)?),
            (true, true) => InsWithRoom::All(around(config, chosen, start, settings)?),
        };
        Ok(Self {
            ins,
            own: None,
            known,
            airspeed: config.airspeed,
        })
    }

    /// The states that the filter knows of.
    pub(super) const fn layout(&self) -> StateLayout {
        if let Some(layout) = self.own {
            return layout;
        }
        match StateLayout::of_blocks(self.known) {
            Some(layout) => layout,
            // Every list that a config can choose is one.
            None => NavState::<f64, 0, 15>::layout(),
        }
    }

    pub(super) fn bias_covariances(&self) -> [Matrix3<f64>; 2] {
        match &self.ins {
            InsWithRoom::Few(ins) => bias_covariances_of(ins),
            InsWithRoom::FewLasting(ins) => bias_covariances_of(ins),
            InsWithRoom::AllButLasting(ins) => bias_covariances_of(ins),
            InsWithRoom::All(ins) => bias_covariances_of(ins),
            InsWithRoom::Own(ins) => ins.bias_covariances(),
        }
    }

    pub(super) fn estimator(&self) -> &dyn Estimator {
        match &self.ins {
            InsWithRoom::Few(ins) => ins,
            InsWithRoom::FewLasting(ins) => ins,
            InsWithRoom::AllButLasting(ins) => ins,
            InsWithRoom::All(ins) => ins,
            InsWithRoom::Own(ins) => &**ins,
        }
    }

    pub(super) fn estimator_mut(&mut self) -> &mut dyn Estimator {
        match &mut self.ins {
            InsWithRoom::Few(ins) => ins,
            InsWithRoom::FewLasting(ins) => ins,
            InsWithRoom::AllButLasting(ins) => ins,
            InsWithRoom::All(ins) => ins,
            InsWithRoom::Own(ins) => &mut **ins,
        }
    }

    /// The report on a measurement in `event` that is [unused](unused).
    pub(super) fn unused(&self, event: &SensorEvent) -> Option<MeasurementReport> {
        unused(self.known, self.airspeed, event)
    }
}

/// The report on a measurement in `event` that the filter has room for, but that one with the blocks in `known` couldn't use. `None` if
/// it can. `airspeed` says whether the config uses an airspeed sensor.
pub(crate) fn unused(known: u32, airspeed: bool, event: &SensorEvent) -> Option<MeasurementReport> {
    let (kind, degrees_of_freedom) = match &event.sample {
        SensorSample::Airspeed(_) if !airspeed => (MeasurementKind::Airspeed, 1),
        SensorSample::WaterSpeed(speed) if known & blocks::WATER_CURRENT == 0 => {
            let axes = [speed.forward.is_some(), speed.right.is_some()];
            (
                MeasurementKind::WaterSpeed(speed.source),
                axes.into_iter().map(u8::from).sum(),
            )
        }
        _ => return None,
    };
    Some(MeasurementReport {
        measured_at: event.measured_at,
        kind,
        nis: None,
        degrees_of_freedom,
        outcome: Outcome::Unused,
    })
}

/// The states of one's own that the filter of `config` knows of.
fn own_states(config: &EstimatorConfig) -> Option<&OwnStates> {
    let own = config.own_states.as_ref();
    own.filter(|own| own.role() != BlockRole::LeftOut)
}

/// `settings` for a filter with the `chosen` blocks.
pub(super) fn settings_of(config: &EstimatorConfig, chosen: ChosenBlocks, settings: InsConfig) -> InsConfig {
    let known = chosen.known;
    InsConfig {
        noise: noise_of(&settings.noise, config.blocks.noise(known), known),
        ..settings
    }
}

/// The INS of [`InsByBlocks::new`], with what its measurements show.
pub(super) fn observing(
    config: &EstimatorConfig,
    chosen: ChosenBlocks,
    start: &StartState,
    settings: InsConfig,
) -> Result<Box<dyn ObservingIns>, NavError> {
    let settings = settings_of(config, chosen, settings);
    if let Some(own) = own_states(config) {
        return own.observing(config, chosen, start, settings);
    }
    match (chosen.known & CALIBRATION != 0, chosen.known & blocks::GNSS_ERROR != 0) {
        (false, false) => observing_around::<{ blocks::extra_states(FEW) }, { blocks::error_states(FEW) }, FEW>(
            config, chosen, start, settings,
        ),
        (false, true) => {
            observing_around::<{ blocks::extra_states(FEW_LASTING) }, { blocks::error_states(FEW_LASTING) }, FEW_LASTING>(
                config, chosen, start, settings,
            )
        }
        (true, false) => observing_around::<
            { blocks::extra_states(ALL_BUT_LASTING) },
            { blocks::error_states(ALL_BUT_LASTING) },
            ALL_BUT_LASTING,
        >(config, chosen, start, settings),
        (true, true) => observing_around::<{ blocks::extra_states(ALL) }, { blocks::error_states(ALL) }, ALL>(
            config, chosen, start, settings,
        ),
    }
}

fn observing_around<const E: usize, const N: usize, const B: u32>(
    config: &EstimatorConfig,
    chosen: ChosenBlocks,
    start: &StartState,
    settings: InsConfig,
) -> Result<Box<dyn ObservingIns>, NavError>
where
    BlockEkf<E, N, B>: InsFilter<f64, E, N, B>,
    Observing<BlockEkf<E, N, B>, E, N, B>: InsFilter<f64, E, N, B> + ShowsStates,
{
    let calibration = config.calibration_sigmas();
    let ins: Search<Observing<BlockEkf<E, N, B>, E, N, B>, E, N, B> =
        search(config, start, &calibration, settings, |start, calibration| {
            let states = known_states(&NavState::<f64, E, N, B>::layout(), chosen.known);
            Observing::new(filter_of(config, chosen, start, calibration)?, states)
        })?;
    Ok(Box::new(ins))
}

/// The INS of [`InsByBlocks::new`], with the error that it really makes if the sensors have the errors of `truth`.
pub(super) fn budgeted(
    config: &EstimatorConfig,
    chosen: ChosenBlocks,
    start: &StartState,
    settings: InsConfig,
    truth: &Arc<TrueErrors>,
) -> Result<Box<dyn BudgetedIns>, NavError> {
    if own_states(config).is_some() {
        return Err(NavError::Invalid {
            what: "own_states: nothing says how large the real error of such a state is, so it has no budget",
        });
    }
    let maker = Budgeter {
        config,
        chosen,
        start,
        settings: settings_of(config, chosen, settings),
        truth,
    };
    match (chosen.known & CALIBRATION != 0, chosen.known & blocks::GNSS_ERROR != 0) {
        (false, false) if truth.has_more_than_biases() => maker.make::<
            { blocks::extra_states(FEW) },
            { blocks::error_states(FEW) },
            FEW,
            { blocks::extra_states(ALL) },
            { blocks::error_states(ALL) },
            ALL,
        >(),
        (false, false) => maker.make::<
            { blocks::extra_states(FEW) },
            { blocks::error_states(FEW) },
            FEW,
            { blocks::extra_states(FEW) },
            { blocks::error_states(FEW) },
            FEW,
        >(),
        (false, true) => maker.make::<
            { blocks::extra_states(FEW_LASTING) },
            { blocks::error_states(FEW_LASTING) },
            FEW_LASTING,
            { blocks::extra_states(ALL) },
            { blocks::error_states(ALL) },
            ALL,
        >(),
        (true, false) => maker.make::<
            { blocks::extra_states(ALL_BUT_LASTING) },
            { blocks::error_states(ALL_BUT_LASTING) },
            ALL_BUT_LASTING,
            { blocks::extra_states(ALL) },
            { blocks::error_states(ALL) },
            ALL,
        >(),
        (true, true) => maker.make::<
            { blocks::extra_states(ALL) },
            { blocks::error_states(ALL) },
            ALL,
            { blocks::extra_states(ALL) },
            { blocks::error_states(ALL) },
            ALL,
        >(),
    }
}

/// What [`budgeted`] makes an INS of.
struct Budgeter<'a> {
    config: &'a EstimatorConfig,
    chosen: ChosenBlocks,
    start: &'a StartState,
    settings: InsConfig,
    truth: &'a Arc<TrueErrors>,
}

impl Budgeter<'_> {
    /// For a filter with room for the blocks in `B`, and a truth that has those in `TB`.
    fn make<const E: usize, const N: usize, const B: u32, const TE: usize, const TN: usize, const TB: u32>(
        &self,
    ) -> Result<Box<dyn BudgetedIns>, NavError>
    where
        BlockEkf<E, N, B>: InsFilter<f64, E, N, B>,
        Budgeted<BlockCovariance<N>, E, N, B, TE, TN, TB>: InsFilter<f64, E, N, B>,
    {
        let Self {
            config, chosen, start, ..
        } = *self;
        let calibration = config.calibration_sigmas();
        let ins: Search<Budgeted<BlockCovariance<N>, E, N, B, TE, TN, TB>, E, N, B> =
            search(config, start, &calibration, self.settings, |start, calibration| {
                let filter = filter_of(config, chosen, start, calibration)?;
                Budgeted::new(filter, start, Arc::clone(self.truth))
            })?;
        Ok(Box::new(ins))
    }
}

/// The states of a `layout` with room for more that a filter with the blocks in `known` has.
pub(super) fn known_states(layout: &StateLayout, known: u32) -> Vec<StateRow> {
    let is_known = |row: &StateRow| block_of(row).is_none_or(|block| known & block != 0);
    layout.states().filter(is_known).collect()
}

/// The noise of a filter that knows of the blocks in `known`. What it doesn't know of doesn't change.
pub(crate) fn noise_of(noise: &InsNoise, of_blocks: BlockNoise, known: u32) -> InsNoise {
    let knows = |block: u32| known & block != 0;
    let mut noise = InsNoise {
        blocks: of_blocks,
        ..*noise
    };
    if !knows(blocks::ACCEL_BIAS) {
        noise.accel_bias = AccelBiasWalk::from_si(0.0);
    }
    if !knows(blocks::GYRO_BIAS) {
        noise.gyro_bias = GyroBiasWalk::from_si(0.0);
    }
    if !knows(blocks::BARO_BIAS) {
        noise.baro_bias = BaroBiasWalk::from_si(0.0);
    }
    if !knows(blocks::MAG_BIAS) {
        noise.mag_bias = MagBiasWalk::from_si(0.0);
    }
    if !knows(blocks::WIND) {
        noise.wind = WindWalk::from_si(0.0);
    }
    noise
}

fn around<const E: usize, const N: usize, const B: u32>(
    config: &EstimatorConfig,
    chosen: ChosenBlocks,
    start: &StartState,
    settings: InsConfig,
) -> Result<BlockSearch<E, N, B>, NavError>
where
    BlockEkf<E, N, B>: InsFilter<f64, E, N, B>,
{
    let calibration = config.calibration_sigmas();
    search(config, start, &calibration, settings, |start, calibration| {
        filter_of(config, chosen, start, calibration)
    })
}

/// The filter at `start`, with the `chosen` blocks out of those in `B`.
pub(super) fn filter_of<const E: usize, const N: usize, const B: u32>(
    config: &EstimatorConfig,
    chosen: ChosenBlocks,
    start: &StartState,
    calibration: &CalibrationSigmas,
) -> Result<BlockEkf<E, N, B>, NavError>
where
    BlockEkf<E, N, B>: InsFilter<f64, E, N, B>,
{
    let covariance = start.covariance_with_blocks::<f64, N, B>(&config.blocks.sigmas(*calibration))?;
    in_roles(config, chosen, start, covariance, false)
}

/// The filter at `start` with this `covariance`, with every block in its role. `considers_own` is for states that strapdown doesn't
/// know.
pub(super) fn in_roles<const E: usize, const N: usize, const B: u32>(
    config: &EstimatorConfig,
    chosen: ChosenBlocks,
    start: &StartState,
    mut covariance: SMatrix<f64, N, N>,
    considers_own: bool,
) -> Result<BlockEkf<E, N, B>, NavError>
where
    BlockEkf<E, N, B>: InsFilter<f64, E, N, B>,
{
    let rows: Vec<StateRow> = NavState::<f64, E, N, B>::layout().states().collect();
    let is_of = |list: u32| {
        let is_of = |row: &StateRow| block_of(row).is_some_and(|block| list & block != 0);
        SVector::<bool, N>::from_iterator(rows.iter().map(is_of))
    };
    if let Some(deviation) = config.blocks.wind.and_then(|wind| wind.start_m_s) {
        for (row, is_wind) in is_of(blocks::WIND).iter().enumerate() {
            if let Some(variance) = covariance.get_mut((row, row)).filter(|_| *is_wind) {
                *variance = deviation * deviation;
            }
        }
    }
    let left_out = is_of(!chosen.known);
    for (row, is_left_out) in left_out.iter().enumerate() {
        if *is_left_out {
            covariance.row_mut(row).fill(0.0);
            covariance.column_mut(row).fill(0.0);
        }
    }
    let is_own = |row: &StateRow| considers_own && matches!(row.block, StateBlock::Outside(_));
    let own = SVector::<bool, N>::from_iterator(rows.iter().map(is_own));
    let covariance = Considered::new(Dense::new(covariance)?)
        .considering(&left_out)
        .considering(&is_of(chosen.considered))
        .considering(&own);
    let mut start = *start;
    if chosen.known & blocks::ACCEL_BIAS == 0 {
        start.biases.accel = Vec3::zeros();
    }
    if chosen.known & blocks::GYRO_BIAS == 0 {
        start.biases.gyro = Vec3::zeros();
    }
    if chosen.known & blocks::BARO_BIAS == 0 {
        start.biases.baro = strapdown::uom::si::f64::Length::default();
    }
    if chosen.known & blocks::MAG_BIAS == 0 {
        start.biases.mag = Vec3::zeros();
    }
    Ok(KalmanFilter::new(start.mean_with_blocks(), covariance)?.with_covariance_reset(true))
}

/// The block of a state. `None` for the motion itself, which every filter has.
pub(crate) fn block_of(row: &StateRow) -> Option<u32> {
    // `right by right` is a scale error, and `right by down` a misalignment.
    let is_scale = row.component.split_once(" by ").is_some_and(|(of, by)| of == by);
    Some(match row.block {
        StateBlock::AccelBias => blocks::ACCEL_BIAS,
        StateBlock::GyroBias => blocks::GYRO_BIAS,
        StateBlock::BaroBias => blocks::BARO_BIAS,
        StateBlock::MagBias => blocks::MAG_BIAS,
        StateBlock::Wind => blocks::WIND,
        StateBlock::AccelCalibration if is_scale => blocks::ACCEL_SCALE,
        StateBlock::AccelCalibration => blocks::ACCEL_MISALIGNMENT,
        StateBlock::GyroCalibration if is_scale => blocks::GYRO_SCALE,
        StateBlock::GyroCalibration => blocks::GYRO_MISALIGNMENT,
        StateBlock::GnssLeverArm => blocks::GNSS_LEVER_ARM,
        StateBlock::GnssError => blocks::GNSS_ERROR,
        StateBlock::OdometerScale => blocks::ODOMETER_SCALE,
        StateBlock::WaterCurrent => blocks::WATER_CURRENT,
        StateBlock::GnssDelay => blocks::GNSS_DELAY,
        _ => return None,
    })
}
