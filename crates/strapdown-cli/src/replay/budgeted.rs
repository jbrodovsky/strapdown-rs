//! An INS that also knows the error that its filter [really makes](strapdown::estimate::budget::TrueCovariance), and which source has caused how
//! much of it.

use std::sync::Arc;

use strapdown::estimate::FilterError;
use strapdown::estimate::budget::TrueCovariance;
use strapdown::estimate::covariance::{Covariance, Dense};
use strapdown::estimate::filter::{Filter, InflateObserved, Predict, Update};
use strapdown::estimate::gaussian::{Ekf, GaussianReport, KalmanFilter};
use strapdown::estimate::manifold::so2::So2;
use strapdown::estimate::model::{GaussianMeasurement, GaussianProcess, LinearizeMeasurement, MeasurementModel};
use strapdown::nalgebra::{Const, Matrix1, Matrix2, Matrix3, SMatrix};
use strapdown::uom::si::f64::{Angle, Length, Time, Velocity};
use strapdown::uom::si::length;
use strapdown::{
    AccelBiasWalk, AccelNoise, AirspeedModel, BaroBiasWalk, BaroModel, BlockNoise, BlockSigmas, BodySpeedModel, Ecef,
    Estimator, GaussMarkov, Geodetic, GravityModel, GroundPositionModel, GroundVelocityModel, GyroBiasWalk, GyroNoise,
    InsConfig, InsFilter, InsNoise, MagBiasWalk, MagModel, MagneticField, Motion, NavError, NavSolution, NavState,
    PositionModel, RestModel, SideslipModel, StartSigmas, StartState, StateBlock, Vec3, VelocityModel, WindWalk,
    blocks,
};

use super::{Search, by_blocks, search};
use crate::config::{Date, EstimatorConfig, EstimatorKind};
use crate::scenario::TrueErrors;

/// Room for the sources of an error: up to 12 at the start, 7 of the process, 9 of the measurements, and the lasting error of the fixes.
const SOURCES: usize = 32;

/// The error of the fixes that lasts.
const LASTING: &str = "lasting GNSS error";

/// The true state of a vehicle whose sensors have no errors but noise and biases.
const FEW_BLOCKS: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::BARO_BIAS | blocks::MAG_BIAS | blocks::WIND;
/// That of a vehicle whose IMU is also scaled and turned, and whose fixes are off for longer than one.
const ALL_BLOCKS: u32 = FEW_BLOCKS | blocks::IMU_CALIBRATION | blocks::GNSS_ERROR;

/// The part that one source has in the real error of a solution: covariances along north, east and down and in SI units.
#[derive(Clone, Debug)]
pub(crate) struct Share {
    pub(crate) source: &'static str,
    pub(crate) position: Matrix3<f64>,
    pub(crate) velocity: Matrix3<f64>,
    pub(crate) attitude: Matrix3<f64>,
}

/// An INS that knows where its errors come from.
pub(crate) trait BudgetedIns: Estimator {
    /// The share of each source in the error that the filter really makes.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NearEarthCentre`] if the solution is there.
    fn shares(&self) -> Result<Vec<Share>, NavError>;
}

/// An EKF of `N` states with the covariance of its real error, for a truth of `TN` states: those of the blocks `TB`, which have to be all of `B`
/// and may be more.
#[derive(Clone, Debug)]
pub(super) struct Budgeted<
    C,
    const E: usize,
    const N: usize,
    const B: u32,
    const TE: usize,
    const TN: usize,
    const TB: u32,
> {
    filter: KalmanFilter<NavState<f64, E, N, B>, C>,
    real: Box<TrueCovariance<NavState<f64, E, N, B>, NavState<f64, TE, TN, TB>, SOURCES>>,
    truth: Arc<TrueErrors>,
}

impl<C, const E: usize, const N: usize, const B: u32, const TE: usize, const TN: usize, const TB: u32>
    Budgeted<C, E, N, B, TE, TN, TB>
where
    C: Covariance<f64, Const<N>>,
    KalmanFilter<NavState<f64, E, N, B>, C>: InsFilter<f64, E, N, B>,
{
    /// `filter`, which is at `start`.
    pub(super) fn new(
        filter: KalmanFilter<NavState<f64, E, N, B>, C>,
        start: &StartState,
        truth: Arc<TrueErrors>,
    ) -> Result<Self, NavError> {
        let shares = shares_at_start::<TE, TN, TB>(&true_start(start, &truth), &truth)?;
        let real = Box::new(TrueCovariance::new(shares)?);
        Ok(Self { filter, real, truth })
    }

    /// The true state, where the filter believes to be. In a run without errors that is where the vehicle is.
    fn true_state(&self) -> NavState<f64, TE, TN, TB> {
        let NavState {
            position,
            velocity,
            attitude,
            ..
        } = mean_of(&self.filter);
        NavState::new(position, velocity, attitude)
    }
}

/// What `filter` believes the state to be.
fn mean_of<F: InsFilter<f64, E, N, B>, const E: usize, const N: usize, const B: u32>(
    filter: &F,
) -> NavState<f64, E, N, B> {
    filter.mean()
}

/// `start` with the real uncertainty of the biases.
fn true_start(start: &StartState, truth: &TrueErrors) -> StartState {
    StartState {
        sigmas: StartSigmas {
            accel_bias: truth.imu.accel_bias,
            gyro_bias: truth.imu.gyro_bias,
            baro_bias: truth.baro_bias,
            mag_bias: truth.mag_bias,
            ..start.sigmas
        },
        ..*start
    }
}

/// `share`, with the rows and the columns of the lasting error scaled from a deviation of 1 m to the real ones.
fn with_real_lasting_error<const TE: usize, const TN: usize, const TB: u32>(
    mut share: SMatrix<f64, TN, TN>,
    truth: &TrueErrors,
) -> SMatrix<f64, TN, TN> {
    let states = NavState::<f64, TE, TN, TB>::layout().states();
    let of_error = states.filter(|state| state.block == StateBlock::GnssError);
    for (state, variance) in of_error.zip(&truth.lasting) {
        if let Some(element) = share.get_mut((state.index, state.index)) {
            *element *= variance;
        }
    }
    share
}

/// The shares that are more than nothing: a source that never does anything takes no place.
fn without_empty<const TN: usize>(
    shares: impl IntoIterator<Item = (&'static str, SMatrix<f64, TN, TN>)>,
) -> impl Iterator<Item = (&'static str, SMatrix<f64, TN, TN>)> {
    shares.into_iter().filter(|(_, share)| share.amax() > 0.0)
}

/// What each block of the true state adds to the covariance at the start. The attitude has two sources: the tilt and the heading.
fn shares_at_start<const TE: usize, const TN: usize, const TB: u32>(
    start: &StartState,
    truth: &TrueErrors,
) -> Result<Vec<(&'static str, SMatrix<f64, TN, TN>)>, NavError> {
    let blocks = BlockSigmas {
        calibration: truth.imu.calibration,
        gnss_error: Length::new::<length::meter>(1.0),
        // A simulated vehicle has no error of these.
        gnss_lever_arm: Length::default(),
        odometer_scale: 0.0,
        water_current: Velocity::default(),
        gnss_delay: Time::default(),
        starts_from_a_fix: false,
    };
    let covariance = |start: &StartState| start.covariance_with_blocks::<f64, TN, TB>(&blocks);
    let whole = with_real_lasting_error::<TE, TN, TB>(covariance(start)?, truth);
    let mut without_heading = *start;
    without_heading.sigmas.heading = Angle::default();
    let without_heading = covariance(&without_heading)?;
    let layout = NavState::<f64, TE, TN, TB>::layout();
    // The blocks are independent of each other at the start, so the rows of a block have all of it.
    let rows_of = |matrix: &SMatrix<f64, TN, TN>, wanted: StateBlock| {
        let mut share = SMatrix::<f64, TN, TN>::zeros();
        for state in layout.states().filter(|state| state.block == wanted) {
            share.set_row(state.index, &matrix.row(state.index));
        }
        share
    };
    let mut shares = Vec::new();
    for state in layout.states() {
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
    Ok(without_empty(shares).collect())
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
        StateBlock::GnssError => LASTING,
        other => other.name(),
    }
}

/// `noise` as the sum of its sources, each with nothing of the others.
fn sources_of(noise: &InsNoise) -> [(&'static str, InsNoise); 7] {
    let none = InsNoise {
        accel: AccelNoise::from_si(0.0),
        gyro: GyroNoise::from_si(0.0),
        accel_bias: AccelBiasWalk::from_si(0.0),
        gyro_bias: GyroBiasWalk::from_si(0.0),
        baro_bias: BaroBiasWalk::from_si(0.0),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::from_si(0.0),
        blocks: BlockNoise {
            gnss_error: GaussMarkov {
                deviation: Length::default(),
                ..noise.blocks.gnss_error
            },
            ..noise.blocks
        },
    };
    let InsNoise {
        accel,
        gyro,
        accel_bias,
        gyro_bias,
        baro_bias,
        mag_bias,
        blocks,
        ..
    } = *noise;
    [
        ("accelerometer noise", InsNoise { accel, ..none }),
        ("gyroscope noise", InsNoise { gyro, ..none }),
        ("accelerometer bias walk", InsNoise { accel_bias, ..none }),
        ("gyroscope bias walk", InsNoise { gyro_bias, ..none }),
        ("barometer bias walk", InsNoise { baro_bias, ..none }),
        ("magnetometer bias walk", InsNoise { mag_bias, ..none }),
        (LASTING, InsNoise { blocks, ..none }),
    ]
}

impl<C, const E: usize, const N: usize, const B: u32, const TE: usize, const TN: usize, const TB: u32> Filter
    for Budgeted<C, E, N, B, TE, TN, TB>
where
    KalmanFilter<NavState<f64, E, N, B>, C>: Filter<State = NavState<f64, E, N, B>>,
{
    type State = NavState<f64, E, N, B>;
    type Belief = <KalmanFilter<NavState<f64, E, N, B>, C> as Filter>::Belief;

    fn belief(&self) -> &Self::Belief {
        self.filter.belief()
    }
}

impl<C, const E: usize, const N: usize, const B: u32, const TE: usize, const TN: usize, const TB: u32> Predict<InsNoise>
    for Budgeted<C, E, N, B, TE, TN, TB>
where
    C: Covariance<f64, Const<N>>,
    KalmanFilter<NavState<f64, E, N, B>, C>: InsFilter<f64, E, N, B>,
{
    fn predict(&mut self, noise: &InsNoise, motion: &Motion) -> Result<(), FilterError> {
        let (state, truth) = (self.true_state(), &*self.truth);
        let noises = sources_of(&truth.noise).map(|(source, one)| {
            let added = one.process_noise(&state, motion);
            (source, with_real_lasting_error::<TE, TN, TB>(added, truth))
        });
        self.real.predict(&state, &truth.noise, motion, without_empty(noises))?;
        self.filter.predict(noise, motion)
    }
}

/// What the sensor behind a model really is: the model that is right for the true state, and the covariance of its noise.
macro_rules! updates {
    ($($model:ident, $numbers:literal: $source:literal, $sensor:expr;)*) => {$(
        impl<C, const E: usize, const N: usize, const B: u32, const TE: usize, const TN: usize, const TB: u32> Update<$model<f64>>
            for Budgeted<C, E, N, B, TE, TN, TB>
        where
            C: Covariance<f64, Const<N>>,
            KalmanFilter<NavState<f64, E, N, B>, C>: InsFilter<f64, E, N, B>,
        {
            type Report = GaussianReport<f64, Const<$numbers>>;

            fn update(
                &mut self,
                model: &$model<f64>,
                measured: &<$model<f64> as MeasurementModel<NavState<f64, E, N, B>>>::Z,
            ) -> Result<Self::Report, FilterError> {
                let state = self.true_state();
                let told: SMatrix<f64, $numbers, $numbers> = model.measurement_noise(&state);
                let (sensor, noise) = $sensor(&*self.truth, &state, model, told);
                let before = self.filter.clone();
                let report = self.filter.update(model, measured)?;
                self.real
                    .update((&before, &self.filter, model), (&state, &sensor), [($source, noise)])?;
                Ok(report)
            }
        }

        /// The filter gets less sure of what was measured. Its error stays what it was.
        impl<C, const E: usize, const N: usize, const B: u32, const TE: usize, const TN: usize, const TB: u32>
            InflateObserved<$model<f64>> for Budgeted<C, E, N, B, TE, TN, TB>
        where
            C: Covariance<f64, Const<N>>,
            KalmanFilter<NavState<f64, E, N, B>, C>: InsFilter<f64, E, N, B>,
        {
            fn inflate_observed(&mut self, model: &$model<f64>, factor: f64) -> Result<(), FilterError> {
                self.filter.inflate_observed(model, factor)
            }
        }
    )*};
}

updates! {
    PositionModel, 3: "GNSS position noise", |truth, state, model: &PositionModel<f64>, _| (*model, position_noise(truth, state, model));
    GroundPositionModel, 2: "GNSS position noise", |truth, _, model: &GroundPositionModel<f64>, _| {
        let told = model.stated_covariance().si().fixed_view::<2, 2>(0, 0).into_owned();
        (*model, ground_noise(truth, 0, told))
    };
    VelocityModel, 3: "GNSS velocity noise", |truth, state, model: &_, told| (*model, fix_noise(truth, state, 1, told));
    GroundVelocityModel, 2: "GNSS velocity noise", |truth, _, model: &_, told| (*model, ground_noise(truth, 1, told));
    BaroModel, 1: "barometer noise", as_told;
    MagModel, 1: "magnetometer noise", |truth, state, model: &_, _| TrueMagnetometer::new(truth, state, model);
    AirspeedModel, 1: "airspeed noise", as_told;
    SideslipModel, 1: "sideslip that is assumed", as_told;
    BodySpeedModel, 1: "speed noise", as_told;
    GravityModel, 3: "acceleration that is assumed", as_told;
    RestModel, 6: "IMU noise at rest", as_told;
}

/// For a sensor that is what the filter was told.
const fn as_told<X, H: Copy, R>(_truth: &TrueErrors, _state: &X, model: &H, told: R) -> (H, R) {
    (*model, told)
}

/// The real noise of a position, which is number 0, or of a velocity, number 1, along the axes of the Earth. It is as `told` if only the
/// receiver knows.
fn fix_noise<const TE: usize, const TN: usize, const TB: u32>(
    truth: &TrueErrors,
    state: &NavState<f64, TE, TN, TB>,
    which: usize,
    told: Matrix3<f64>,
) -> Matrix3<f64> {
    let variances = truth.fix.as_ref().and_then(|fix| fix.get(which));
    let real = variances.and_then(|variances| along_ecef(state, &Matrix3::from_diagonal(variances)));
    real.unwrap_or(told)
}

/// The real noise of the `model` of a position. If only the receiver knows it, it is as large as that states. The covariance with which
/// the filter fuses it depends on what the filter assumes, and no sensor changes by that.
fn position_noise<const TE: usize, const TN: usize, const TB: u32>(
    truth: &TrueErrors,
    state: &NavState<f64, TE, TN, TB>,
    model: &PositionModel<f64>,
) -> Matrix3<f64> {
    let stated = model.stated_covariance().si();
    fix_noise(truth, state, 0, along_ecef(state, stated).unwrap_or(*stated))
}

/// A `covariance` along north, east and down, along the axes of the Earth. `None` if the `state` has no place on it.
fn along_ecef<const TE: usize, const TN: usize, const TB: u32>(
    state: &NavState<f64, TE, TN, TB>,
    covariance: &Matrix3<f64>,
) -> Option<Matrix3<f64>> {
    let place = Geodetic::from_ecef(&state.position).ok()?;
    let turn = place.ned_to_ecef().raw().to_rotation_matrix().into_inner();
    Some(turn * covariance * turn.transpose())
}

/// As [`fix_noise`], along north and east.
fn ground_noise(truth: &TrueErrors, which: usize, told: Matrix2<f64>) -> Matrix2<f64> {
    let variances = truth.fix.as_ref().and_then(|fix| fix.get(which));
    variances.map_or(told, |variances| Matrix2::from_diagonal(&variances.xy()))
}

/// The magnetometer as it is. The [`MagModel`] of a filter leaves out on purpose that an error in its tilt turns the reading, too.
struct TrueMagnetometer {
    model: MagModel<f64>,
    /// The field along the axes of the Earth.
    field: Vec3<Ecef, MagneticField>,
}

impl TrueMagnetometer {
    fn new<const TE: usize, const TN: usize, const TB: u32>(
        truth: &TrueErrors,
        state: &NavState<f64, TE, TN, TB>,
        model: &MagModel<f64>,
    ) -> (Self, Matrix1<f64>) {
        let (field, noise) = truth.field;
        let to_ecef = Geodetic::from_ecef(&state.position).map(|place| place.ned_to_ecef());
        let sensor = Self {
            model: *model,
            field: to_ecef.map_or_else(|_| Vec3::zeros(), |to_ecef| to_ecef * field),
        };
        let deviation = noise / field.si().xy().norm();
        (sensor, Matrix1::new(deviation * deviation))
    }
}

impl<const TE: usize, const TN: usize, const TB: u32> MeasurementModel<NavState<f64, TE, TN, TB>> for TrueMagnetometer {
    type Z = So2<f64>;
}

impl<const TE: usize, const TN: usize, const TB: u32> GaussianMeasurement<NavState<f64, TE, TN, TB>>
    for TrueMagnetometer
{
    fn observe(&self, state: &NavState<f64, TE, TN, TB>) -> So2<f64> {
        let bias = state.mag_bias().unwrap_or_else(Vec3::zeros);
        let reading = state.attitude.inverse() * self.field + bias;
        self.model
            .measured_turn(reading)
            .unwrap_or_else(|| So2::from_radians(0.0))
    }

    fn measurement_noise(&self, _state: &NavState<f64, TE, TN, TB>) -> Matrix1<f64> {
        Matrix1::zeros()
    }
}

impl<const TE: usize, const TN: usize, const TB: u32> LinearizeMeasurement<NavState<f64, TE, TN, TB>>
    for TrueMagnetometer
{
}

impl<C, const E: usize, const N: usize, const B: u32, const TE: usize, const TN: usize, const TB: u32> BudgetedIns
    for Search<Budgeted<C, E, N, B, TE, TN, TB>, E, N, B>
where
    Budgeted<C, E, N, B, TE, TN, TB>: InsFilter<f64, E, N, B>,
    KalmanFilter<NavState<f64, E, N, B>, C>: InsFilter<f64, E, N, B>,
{
    fn shares(&self) -> Result<Vec<Share>, NavError> {
        let to_ned = Geodetic::from_ecef(&self.solution().position)?.ned_to_ecef().inverse();
        let turn = to_ned.raw().to_rotation_matrix().into_inner();
        let along_ned = |covariance: &SMatrix<f64, TN, TN>, first| {
            turn * covariance.fixed_view::<3, 3>(first, first) * turn.transpose()
        };
        let shares = self.best().filter().real.budget().shares();
        let mut shares: Vec<_> = shares
            .map(|(source, covariance)| Share {
                source,
                position: along_ned(covariance, 0),
                velocity: along_ned(covariance, 3),
                attitude: along_ned(covariance, 6),
            })
            .collect();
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

/// The INS that `config` asks for, as [`AnyIns::new`](super::AnyIns::new) makes it, with the error that it really makes if the sensors
/// have the errors of `truth`.
///
/// # Errors
///
/// Those of [`AnyIns::new`](super::AnyIns::new), and [`NavError::Invalid`] for a filter that isn't an EKF or that has states of one's own.
pub(crate) fn budgeted(
    config: &EstimatorConfig,
    start: &StartState,
    date: Option<Date>,
    truth: &Arc<TrueErrors>,
) -> Result<Box<dyn BudgetedIns>, NavError> {
    config.refuse_schemes()?;
    if config.kind != EstimatorKind::Ekf {
        return Err(NavError::Invalid {
            what: "kind: only an `ekf` can say where its errors come from",
        });
    }
    let ins_config = super::ins_config(config, start, date)?;
    let start = super::start_for(config, start)?;
    if let Some(chosen) = config.chosen_blocks() {
        return by_blocks::budgeted(config, chosen, &start, ins_config, truth);
    }
    let has_two = config.baro || config.mag;
    match (config.imu_calibration, config.airspeed, has_two) {
        (false, false, false) => boxed::<0, 15>(config, &start, ins_config, truth),
        (false, false, true) => boxed::<4, 19>(config, &start, ins_config, truth),
        (false, true, _) => boxed::<6, 21>(config, &start, ins_config, truth),
        (true, false, false) => boxed::<18, 33>(config, &start, ins_config, truth),
        (true, false, true) => boxed::<22, 37>(config, &start, ins_config, truth),
        (true, true, _) => boxed::<24, 39>(config, &start, ins_config, truth),
    }
}

type OfSensors<const E: usize, const N: usize, const TE: usize, const TN: usize, const TB: u32> =
    Budgeted<Dense<f64, Const<N>>, E, N, { blocks::STANDARD }, TE, TN, TB>;

/// With as few true states as will do, because they cost the most time.
fn boxed<const E: usize, const N: usize>(
    config: &EstimatorConfig,
    start: &StartState,
    ins_config: InsConfig,
    truth: &Arc<TrueErrors>,
) -> Result<Box<dyn BudgetedIns>, NavError>
where
    Ekf<NavState<f64, E, N>>: InsFilter<f64, E, N>,
    OfSensors<E, N, 6, 21, FEW_BLOCKS>: InsFilter<f64, E, N>,
    OfSensors<E, N, 27, 42, ALL_BLOCKS>: InsFilter<f64, E, N>,
{
    let calibration = config.calibration_sigmas();
    Ok(if config.imu_calibration || truth.has_more_than_biases() {
        Box::new(search(
            config,
            start,
            &calibration,
            ins_config,
            |start, calibration| {
                let filter = super::ekf(start, calibration)?;
                OfSensors::<E, N, 27, 42, ALL_BLOCKS>::new(filter, start, Arc::clone(truth))
            },
        )?)
    } else {
        Box::new(search(
            config,
            start,
            &calibration,
            ins_config,
            |start, calibration| {
                let filter = super::ekf(start, calibration)?;
                OfSensors::<E, N, 6, 21, FEW_BLOCKS>::new(filter, start, Arc::clone(truth))
            },
        )?)
    })
}
