//! Replays: a log run through any number of estimators.
//!
//! [`run`] gives every sensor event of a log to every estimator of a [`ReplayConfig`].
//! [`replay_estimators`] does the same with estimators that no config names, such as your own. Each run
//! of the log starts new estimators from its start state, or from one that the replay finds while the vehicle
//! is at rest, if the config says [`align`](crate::config::Source::Recording::align). In the output folder they write:
//!
//! - `replay.mcap`, a [log](crate::log) of the start states and events that the estimators were
//!   given, with their solutions and reports. **It contains the positions of the recording.** It can
//!   be replayed again. If the config withholds or corrupts fixes, the events are those that the estimators got, and
//!   `/extra/recorded_fix` has each of the others: whether it was withheld, and where it was as recorded.
//! - `track.svg`, a plot of the ground tracks and fixes in metres north and east of the first start.
//!   It has no latitude or longitude, but shows the shape of the route.
//!
//! Damage to a log may show only at its end (see [a damaged log](crate::log#a-damaged-log)). So both
//! files have temporary names, `<name>.partial` or `<name>.partial-1` and so on, until the whole log
//! has been read without an error. A replay that fails removes them, and leaves the output of an
//! older one as it was. A folder that it made stays, empty. A replay that is killed leaves the
//! temporary files behind.

mod at_rest;
mod budgeted;
pub(crate) mod by_blocks;
pub(crate) mod by_history;
mod by_scheme;
mod error;
mod fix_changes;
mod named;
mod observing;
mod own;
mod warning;

use std::fs::{self, File};
use std::io::Write as _;
use std::path::Path;

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::full_state::FullStateEkf;
use strapdown::nalgebra::{Matrix3, SMatrix};
use strapdown::uom::si::f64::{Length, MagneticFluxDensity, Time};
use strapdown::uom::si::{length, magnetic_flux_density, time};
use strapdown::{
    AngularRate, Body, CalibrationSigmas, Covariance, CustomMeasurement, Estimator, FixVelocity, GnssFix,
    HeadingSearch, InsConfig, InsFilter, LastingGnssError, LinearAcceleration, MeasurementKind, MeasurementReport,
    Micros, NavError, NavSolution, NavState, NavState15, NavState19, NavState21, NavState33, NavState37, NavState39,
    NoCustom, Observation, Observer, Outcome, Position, Sensor, SensorEvent, SensorSample, SourceId, StartState,
    StateLayout, Vec3, blocks,
};
use strapdown_physics::VehicleId;

use crate::config::{BlockRole, Date, EstimatorConfig, EstimatorKind, Output, ReplayConfig, Source};
use crate::files::{Unfinished, io_error};
use crate::log::{LogError, LogItem, LogReader, LogWriter, SolutionInterval};
use crate::magnetic_field::earth_magnetic_field;
use crate::outcomes::OutcomeCounts;
use crate::plot::{GroundTrack, REPLAY_SPACING};
use crate::scenario::MOST_RECEIVERS;
use crate::score::{ErrorSummary, Track, antenna, horizontal_distances};
use crate::table::table;

pub use by_scheme::AnyScheme;
pub use error::ReplayError;
pub use named::NamedEstimator;
pub use own::{MakesOwnIns, Own, OwnBlock, OwnIns, OwnStates, Wanted};

use at_rest::starts_at_rest;
pub(crate) use budgeted::{BudgetedIns, Share, budgeted};
use by_blocks::InsByBlocks;
use by_history::InsByHistory;
use fix_changes::{ChangedRun, FixChanges};
pub(crate) use named::check_names;
pub(crate) use observing::{Observed, ObservingIns, observing};

/// An INS whose filter was chosen when the program ran, by an [`EstimatorConfig`].
///
/// Every filter has the covariance reset on, which matters after a gap in the IMU data. It has states for the biases of
/// a barometer and a magnetometer only if the config asks for one of these sensors or for an airspeed sensor, and for the
/// wind only with the latter. It reports the samples of a sensor
/// that isn't asked for as unused.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
/// use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
/// use strapdown::{
///     Estimator, Geodetic, LatitudeLongitude, Micros, Rot, StartBiases, StartSigmas, StartState, Vec3,
/// };
/// use strapdown_cli::config::{EstimatorConfig, EstimatorKind};
/// use strapdown_cli::replay::AnyIns;
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(45.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let start = StartState {
///     time: Micros(0),
///     position: place.to_ecef(),
///     velocity: Vec3::zeros(),
///     attitude: place.ned_to_ecef() * Rot::level_north(),
///     biases: StartBiases::default(),
///     sigmas: StartSigmas {
///         position: Length::new::<length::meter>(2.0),
///         velocity: Velocity::new::<velocity::meter_per_second>(0.2),
///         tilt: Angle::new::<angle::degree>(1.0),
///         heading: Angle::new::<angle::degree>(3.0),
///         accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
///         gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
///         baro_bias: Length::default(),
///         mag_bias: MagneticFluxDensity::default(),
///     },
/// };
/// // Only an estimator that uses a magnetometer needs the date.
/// let ins = AnyIns::new(&EstimatorConfig::new(EstimatorKind::Ukf), &start, None)?;
/// assert_eq!(ins.solution().position, start.position);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Debug)]
pub struct AnyIns {
    ins: InsByKind,
    /// What the standard deviations of the fixes are multiplied by.
    gnss_scale: f64,
    /// Whether the INS gets the samples of a barometer.
    baro: bool,
    settings: InsConfig,
    own: Option<OwnStates>,
}

/// How many headings are tried beside the one that the start states.
pub(crate) const OTHER_HEADINGS: usize = 7;
/// The deviation of the bias of a barometer that isn't used but has a state, in metres.
pub(crate) const UNUSED_BARO_BIAS: f64 = 1.0;
/// That of a magnetometer that isn't used but has a state, in T.
pub(crate) const UNUSED_MAG_BIAS: f64 = 1e-6;

/// An INS around the filter `F`, or several while the heading isn't known.
type Search<F, const E: usize, const N: usize, const B: u32 = { blocks::STANDARD }, X = NoCustom> =
    HeadingSearch<InsByHistory<F, E, N, B, X>, OTHER_HEADINGS>;

/// An INS of each [`EstimatorKind`]: without extra states, with those for the biases of a barometer and a magnetometer, and
/// with those for the wind too. Each is there again with states for the calibration of the IMU. And there is an EKF with the
/// blocks that a config chooses.
#[derive(Clone, Debug)]
enum InsByKind {
    Ekf(Search<Ekf<NavState15<f64>>, 0, 15>),
    Ukf(Search<Ukf<NavState15<f64>>, 0, 15>),
    FullStateEkf(Search<FullStateEkf<f64, 0, 15>, 0, 15>),
    AidedEkf(Search<Ekf<NavState19<f64>>, 4, 19>),
    AidedUkf(Search<Ukf<NavState19<f64>>, 4, 19>),
    AidedFullStateEkf(Search<FullStateEkf<f64, 4, 19>, 4, 19>),
    AirspeedEkf(Search<Ekf<NavState21<f64>>, 6, 21>),
    AirspeedUkf(Search<Ukf<NavState21<f64>>, 6, 21>),
    AirspeedFullStateEkf(Search<FullStateEkf<f64, 6, 21>, 6, 21>),
    CalibratingEkf(Search<Ekf<NavState33<f64>>, 18, 33>),
    CalibratingUkf(Search<Ukf<NavState33<f64>>, 18, 33>),
    CalibratingFullStateEkf(Search<FullStateEkf<f64, 18, 33>, 18, 33>),
    CalibratingAidedEkf(Search<Ekf<NavState37<f64>>, 22, 37>),
    CalibratingAidedUkf(Search<Ukf<NavState37<f64>>, 22, 37>),
    CalibratingAidedFullStateEkf(Search<FullStateEkf<f64, 22, 37>, 22, 37>),
    CalibratingAirspeedEkf(Search<Ekf<NavState39<f64>>, 24, 39>),
    CalibratingAirspeedUkf(Search<Ukf<NavState39<f64>>, 24, 39>),
    CalibratingAirspeedFullStateEkf(Search<FullStateEkf<f64, 24, 39>, 24, 39>),
    Chosen(InsByBlocks),
}

impl AnyIns {
    /// The INS that `config` asks for, at `start`. `date` is the day of the start, which only a magnetometer needs: the
    /// INS takes the [Earth's magnetic field](earth_magnetic_field) from the start to its end.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] or [`NavError::NonFinite`] if a setting or a standard deviation of
    /// `start` cannot be used, and says which. A deviation of zero for the bias of a barometer or a magnetometer that
    /// `config` uses is one: it means that nobody stated it, and a filter that believed it would be wrong without
    /// knowing. Returns [`NavError::Invalid`] too if `config` uses a magnetometer and `date` is `None` or not in the
    /// years of the [model](earth_magnetic_field). Returns [`NavError::NearEarthCentre`] if `start` is within
    /// 50 km of the Earth's centre, and [`NavError::Filter`] if the filter refuses the start. Returns [`NavError::Invalid`] too if
    /// `config` asks for several INS with a [`Scheme`](crate::config::Scheme), which [`AnyScheme`] makes.
    pub fn new(config: &EstimatorConfig, start: &StartState, date: Option<Date>) -> Result<Self, NavError> {
        Self::shared_among(1, config, start, date)
    }

    /// One of this many INS of a [`FederatedIns`](strapdown::FederatedIns) that have an IMU and a start in common.
    fn shared_among(
        locals: u8,
        config: &EstimatorConfig,
        start: &StartState,
        date: Option<Date>,
    ) -> Result<Self, NavError> {
        config.refuse_schemes()?;
        let mut ins_config = ins_config(config, start, date)?;
        let mut start = start_for(config, start)?;
        let mut calibration = config.calibration_sigmas();
        // One that is alone keeps every bit.
        if locals > 1 {
            ins_config = with_more_receivers(ins_config.shared_among(locals)?);
            start.sigmas = start.sigmas.shared_among(locals);
            calibration = calibration.shared_among(locals);
        }
        let ins = InsByKind::new(config, &start, &calibration, ins_config)?;
        Ok(Self {
            ins,
            gnss_scale: config.gnss_scale,
            baro: config.baro,
            settings: ins_config,
            own: config.own_states.clone().filter(|own| own.role() != BlockRole::LeftOut),
        })
    }

    /// Which states its filter has.
    pub const fn layout(&self) -> StateLayout {
        self.ins.layout()
    }

    /// The covariances of the [accelerometer's](NavSolution::accel_bias) and the [gyroscope's](NavSolution::gyro_bias) bias, along
    /// the axes of the body. With [`late_measurements = "delayed-horizon"`](EstimatorConfig::late_measurements) they are those of
    /// the filter, which is a little behind the solution.
    pub fn bias_covariances(&self) -> (Covariance<Body, LinearAcceleration>, Covariance<Body, AngularRate>) {
        let [accel, gyro] = self.ins.bias_covariances();
        (Covariance::from_si(accel), Covariance::from_si(gyro))
    }

    /// The measurements that it can fuse, each with the states that it shows.
    pub fn observations(&self) -> impl Iterator<Item = Observation> + use<> {
        self.observations_with(&self.layout())
    }

    /// The measurements that a filter with its settings and the states of `layout` could fuse.
    pub fn observations_with(&self, layout: &StateLayout) -> impl Iterator<Item = Observation> + use<> {
        let baro = self.baro;
        let own = self
            .own
            .as_ref()
            .map(|own| own.observations(layout))
            .into_iter()
            .flatten();
        self.settings
            .observations(layout)
            .chain(own)
            .filter(move |seen| baro || seen.observer != Observer::Measurement(MeasurementKind::BaroHeight))
    }
}

/// Which sensors besides the GNSS receiver an estimator has states for.
#[derive(Clone, Copy)]
enum Aiding {
    None,
    BaroAndMag,
    Airspeed,
}

impl InsByKind {
    fn new(
        config: &EstimatorConfig,
        start: &StartState,
        calibration: &CalibrationSigmas,
        ins_config: InsConfig,
    ) -> Result<Self, NavError> {
        use EstimatorKind::{Ekf, FullStateEkf, Ukf};
        if let Some(chosen) = config.chosen_blocks() {
            return Ok(Self::Chosen(InsByBlocks::new(config, chosen, start, ins_config)?));
        }
        let kind = config.kind;
        let aiding = if config.airspeed {
            Aiding::Airspeed
        } else if config.baro || config.mag {
            Aiding::BaroAndMag
        } else {
            Aiding::None
        };
        Ok(if config.imu_calibration {
            match (aiding, kind) {
                (Aiding::None, Ekf) => Self::CalibratingEkf(search(config, start, calibration, ins_config, ekf)?),
                (Aiding::None, Ukf) => Self::CalibratingUkf(search(config, start, calibration, ins_config, ukf)?),
                (Aiding::None, FullStateEkf) => {
                    Self::CalibratingFullStateEkf(search(config, start, calibration, ins_config, full_state_ekf)?)
                }
                (Aiding::BaroAndMag, Ekf) => {
                    Self::CalibratingAidedEkf(search(config, start, calibration, ins_config, ekf)?)
                }
                (Aiding::BaroAndMag, Ukf) => {
                    Self::CalibratingAidedUkf(search(config, start, calibration, ins_config, ukf)?)
                }
                (Aiding::BaroAndMag, FullStateEkf) => {
                    Self::CalibratingAidedFullStateEkf(search(config, start, calibration, ins_config, full_state_ekf)?)
                }
                (Aiding::Airspeed, Ekf) => {
                    Self::CalibratingAirspeedEkf(search(config, start, calibration, ins_config, ekf)?)
                }
                (Aiding::Airspeed, Ukf) => {
                    Self::CalibratingAirspeedUkf(search(config, start, calibration, ins_config, ukf)?)
                }
                (Aiding::Airspeed, FullStateEkf) => Self::CalibratingAirspeedFullStateEkf(search(
                    config,
                    start,
                    calibration,
                    ins_config,
                    full_state_ekf,
                )?),
            }
        } else {
            match (aiding, kind) {
                (Aiding::None, Ekf) => Self::Ekf(search(config, start, calibration, ins_config, ekf)?),
                (Aiding::None, Ukf) => Self::Ukf(search(config, start, calibration, ins_config, ukf)?),
                (Aiding::None, FullStateEkf) => {
                    Self::FullStateEkf(search(config, start, calibration, ins_config, full_state_ekf)?)
                }
                (Aiding::BaroAndMag, Ekf) => Self::AidedEkf(search(config, start, calibration, ins_config, ekf)?),
                (Aiding::BaroAndMag, Ukf) => Self::AidedUkf(search(config, start, calibration, ins_config, ukf)?),
                (Aiding::BaroAndMag, FullStateEkf) => {
                    Self::AidedFullStateEkf(search(config, start, calibration, ins_config, full_state_ekf)?)
                }
                (Aiding::Airspeed, Ekf) => Self::AirspeedEkf(search(config, start, calibration, ins_config, ekf)?),
                (Aiding::Airspeed, Ukf) => Self::AirspeedUkf(search(config, start, calibration, ins_config, ukf)?),
                (Aiding::Airspeed, FullStateEkf) => {
                    Self::AirspeedFullStateEkf(search(config, start, calibration, ins_config, full_state_ekf)?)
                }
            }
        })
    }

    const fn layout(&self) -> StateLayout {
        match self {
            Self::Ekf(ins) => layout_of(ins),
            Self::Ukf(ins) => layout_of(ins),
            Self::FullStateEkf(ins) => layout_of(ins),
            Self::AidedEkf(ins) => layout_of(ins),
            Self::AidedUkf(ins) => layout_of(ins),
            Self::AidedFullStateEkf(ins) => layout_of(ins),
            Self::AirspeedEkf(ins) => layout_of(ins),
            Self::AirspeedUkf(ins) => layout_of(ins),
            Self::AirspeedFullStateEkf(ins) => layout_of(ins),
            Self::CalibratingEkf(ins) => layout_of(ins),
            Self::CalibratingUkf(ins) => layout_of(ins),
            Self::CalibratingFullStateEkf(ins) => layout_of(ins),
            Self::CalibratingAidedEkf(ins) => layout_of(ins),
            Self::CalibratingAidedUkf(ins) => layout_of(ins),
            Self::CalibratingAidedFullStateEkf(ins) => layout_of(ins),
            Self::CalibratingAirspeedEkf(ins) => layout_of(ins),
            Self::CalibratingAirspeedUkf(ins) => layout_of(ins),
            Self::CalibratingAirspeedFullStateEkf(ins) => layout_of(ins),
            Self::Chosen(ins) => ins.layout(),
        }
    }

    fn bias_covariances(&self) -> [Matrix3<f64>; 2] {
        match self {
            Self::Ekf(ins) => bias_covariances_of(ins),
            Self::Ukf(ins) => bias_covariances_of(ins),
            Self::FullStateEkf(ins) => bias_covariances_of(ins),
            Self::AidedEkf(ins) => bias_covariances_of(ins),
            Self::AidedUkf(ins) => bias_covariances_of(ins),
            Self::AidedFullStateEkf(ins) => bias_covariances_of(ins),
            Self::AirspeedEkf(ins) => bias_covariances_of(ins),
            Self::AirspeedUkf(ins) => bias_covariances_of(ins),
            Self::AirspeedFullStateEkf(ins) => bias_covariances_of(ins),
            Self::CalibratingEkf(ins) => bias_covariances_of(ins),
            Self::CalibratingUkf(ins) => bias_covariances_of(ins),
            Self::CalibratingFullStateEkf(ins) => bias_covariances_of(ins),
            Self::CalibratingAidedEkf(ins) => bias_covariances_of(ins),
            Self::CalibratingAidedUkf(ins) => bias_covariances_of(ins),
            Self::CalibratingAidedFullStateEkf(ins) => bias_covariances_of(ins),
            Self::CalibratingAirspeedEkf(ins) => bias_covariances_of(ins),
            Self::CalibratingAirspeedUkf(ins) => bias_covariances_of(ins),
            Self::CalibratingAirspeedFullStateEkf(ins) => bias_covariances_of(ins),
            Self::Chosen(ins) => ins.bias_covariances(),
        }
    }

    fn estimator(&self) -> &dyn Estimator {
        match self {
            Self::Ekf(ins) => ins,
            Self::Ukf(ins) => ins,
            Self::FullStateEkf(ins) => ins,
            Self::AidedEkf(ins) => ins,
            Self::AidedUkf(ins) => ins,
            Self::AidedFullStateEkf(ins) => ins,
            Self::AirspeedEkf(ins) => ins,
            Self::AirspeedUkf(ins) => ins,
            Self::AirspeedFullStateEkf(ins) => ins,
            Self::CalibratingEkf(ins) => ins,
            Self::CalibratingUkf(ins) => ins,
            Self::CalibratingFullStateEkf(ins) => ins,
            Self::CalibratingAidedEkf(ins) => ins,
            Self::CalibratingAidedUkf(ins) => ins,
            Self::CalibratingAidedFullStateEkf(ins) => ins,
            Self::CalibratingAirspeedEkf(ins) => ins,
            Self::CalibratingAirspeedUkf(ins) => ins,
            Self::CalibratingAirspeedFullStateEkf(ins) => ins,
            Self::Chosen(ins) => ins.estimator(),
        }
    }

    fn estimator_mut(&mut self) -> &mut dyn Estimator {
        match self {
            Self::Ekf(ins) => ins,
            Self::Ukf(ins) => ins,
            Self::FullStateEkf(ins) => ins,
            Self::AidedEkf(ins) => ins,
            Self::AidedUkf(ins) => ins,
            Self::AidedFullStateEkf(ins) => ins,
            Self::AirspeedEkf(ins) => ins,
            Self::AirspeedUkf(ins) => ins,
            Self::AirspeedFullStateEkf(ins) => ins,
            Self::CalibratingEkf(ins) => ins,
            Self::CalibratingUkf(ins) => ins,
            Self::CalibratingFullStateEkf(ins) => ins,
            Self::CalibratingAidedEkf(ins) => ins,
            Self::CalibratingAidedUkf(ins) => ins,
            Self::CalibratingAidedFullStateEkf(ins) => ins,
            Self::CalibratingAirspeedEkf(ins) => ins,
            Self::CalibratingAirspeedUkf(ins) => ins,
            Self::CalibratingAirspeedFullStateEkf(ins) => ins,
            Self::Chosen(ins) => ins.estimator_mut(),
        }
    }
}

/// The states of the filter in an INS, which its type has.
const fn layout_of<F: InsFilter<f64, E, N>, const E: usize, const N: usize>(_: &Search<F, E, N>) -> StateLayout {
    NavState::<f64, E, N>::layout()
}

/// The covariances of the biases of the accelerometer and the gyroscope, which every filter here has.
fn bias_covariances_of<F, X, const E: usize, const N: usize, const B: u32>(
    ins: &Search<F, E, N, B, X>,
) -> [Matrix3<f64>; 2]
where
    F: InsFilter<f64, E, N, B>,
    X: CustomMeasurement<F, f64>,
{
    let covariance = ins.best().covariance();
    // Every filter has at least 15 states, and these are there in all.
    [9, 12].map(|first| covariance.fixed_view::<3, 3>(first, first).into_owned())
}

/// The INS around what `filter` makes of a start, for each heading that is tried. That is only the one of `start` if
/// `config` wants no search.
fn search<F, X, const E: usize, const N: usize, const B: u32>(
    config: &EstimatorConfig,
    start: &StartState,
    calibration: &CalibrationSigmas,
    ins_config: InsConfig,
    filter: impl Fn(&StartState, &CalibrationSigmas) -> Result<F, NavError>,
) -> Result<Search<F, E, N, B, X>, NavError>
where
    F: InsFilter<f64, E, N, B> + Send,
    X: CustomMeasurement<F, f64> + Send,
{
    let make = |start: &StartState| {
        let filter = filter(start, calibration)?;
        InsByHistory::new(filter, start.time, ins_config, config.late_measurements)
    };
    if config.heading_search {
        HeadingSearch::new(start, make)
    } else {
        Ok(HeadingSearch::without_search(make(start)?))
    }
}

/// The settings of the INS that `config` asks for, at `start` and on the day `date`.
fn ins_config(config: &EstimatorConfig, start: &StartState, date: Option<Date>) -> Result<InsConfig, NavError> {
    let mut ins_config = config.ins_config()?;
    if config.mag {
        let date = date.ok_or(NavError::Invalid {
            what: "mag: the Earth's magnetic field needs a day, so state the `date` in `[source]`",
        })?;
        ins_config.magnetic_field = Some(earth_magnetic_field(&start.position, date)?);
    }
    ins_config.standstill = config.standstill_limits(&ins_config.noise, start);
    Ok(ins_config)
}

fn ekf<const E: usize, const N: usize>(
    start: &StartState,
    calibration: &CalibrationSigmas,
) -> Result<Ekf<NavState<f64, E, N>>, NavError> {
    let covariance = Dense::new(start.covariance_with(calibration)?)?;
    Ok(Ekf::new(start.mean(), covariance)?.with_covariance_reset(true))
}

fn full_state_ekf<const E: usize, const N: usize>(
    start: &StartState,
    calibration: &CalibrationSigmas,
) -> Result<FullStateEkf<f64, E, N>, NavError> {
    let covariance = Dense::new(start.covariance_with(calibration)?)?;
    Ok(FullStateEkf::new(start.mean(), covariance)?)
}

fn ukf<const E: usize, const N: usize>(
    start: &StartState,
    calibration: &CalibrationSigmas,
) -> Result<Ukf<NavState<f64, E, N>>, NavError> {
    let covariance = Dense::new(start.covariance_with(calibration)?)?;
    Ok(Ukf::new(start.mean(), covariance)?.with_covariance_reset(true))
}

/// `start` for the filter that `config` asks for.
fn start_for(config: &EstimatorConfig, start: &StartState) -> Result<StartState, NavError> {
    if config.airspeed || config.baro || config.mag || config.chosen_blocks().is_some() {
        with_both_biases(start, config)
    } else {
        Ok(*start)
    }
}

/// `start` for a filter with states for the biases of a barometer and a magnetometer, of which `config` uses one,
/// both or none.
///
/// An unscented filter needs a deviation above zero for each state. That of a sensor that isn't used is set to 1, whatever
/// the start says: nothing measures that bias, so it tells the filter nothing about the other states.
fn with_both_biases(start: &StartState, config: &EstimatorConfig) -> Result<StartState, NavError> {
    let mut start = *start;
    let sigmas = &mut start.sigmas;
    if !config.baro {
        sigmas.baro_bias = Length::new::<length::meter>(UNUSED_BARO_BIAS);
    } else if sigmas.baro_bias == Length::default() {
        return Err(NavError::Invalid {
            what: "baro: the start doesn't state the deviation of the barometer's bias (`baro_bias_m` in a log)",
        });
    }
    if !config.mag {
        sigmas.mag_bias = MagneticFluxDensity::new::<magnetic_flux_density::tesla>(UNUSED_MAG_BIAS);
    } else if sigmas.mag_bias == MagneticFluxDensity::default() {
        return Err(NavError::Invalid {
            what: "mag: the start doesn't state the deviation of the magnetometer's bias (`mag_bias_t` in a log)",
        });
    }
    Ok(start)
}

impl Estimator for AnyIns {
    /// Takes in one event, as an [`Ins`](strapdown::Ins) does. The covariances of a fix are first multiplied by the
    /// square of the scale.
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        // An INS would use it if its filter has a state for the bias, which it also has for one of the other sensors alone.
        if matches!(event.sample, SensorSample::Baro(_)) && !self.baro {
            report(MeasurementReport {
                measured_at: event.measured_at,
                kind: MeasurementKind::BaroHeight,
                nis: None,
                degrees_of_freedom: 1,
                outcome: Outcome::Unused,
            });
            return Ok(());
        }
        if let InsByKind::Chosen(ins) = &self.ins
            && let Some(unused) = ins.unused(event)
        {
            report(unused);
            return Ok(());
        }
        let event = with_scaled_fix(event, self.gnss_scale);
        self.ins.estimator_mut().handle(&event, report)
    }

    fn finish(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.ins.estimator_mut().finish(report)
    }

    fn lasting_position_error(&self) -> [Length; 3] {
        self.ins.estimator().lasting_position_error()
    }

    fn solution(&self) -> NavSolution {
        self.ins.estimator().solution()
    }

    fn joint_covariance(&self) -> SMatrix<f64, 9, 9> {
        self.ins.estimator().joint_covariance()
    }
}

/// Which GNSS receiver a sensor is, from 0 on, or `None` if it is something else. A fix is from the first, and the others are the
/// sources from 1 on.
pub(crate) const fn receiver(sensor: Sensor) -> Option<u8> {
    match sensor {
        Sensor::Gnss => Some(0),
        Sensor::Position(SourceId(source)) | Sensor::Velocity(SourceId(source))
            if source > 0 && source < MOST_RECEIVERS =>
        {
            Some(source)
        }
        _ => None,
    }
}

/// `settings` for an INS that may hear only the other [receivers](receiver), and so takes what lasts of their errors from what they state.
const fn with_more_receivers(settings: InsConfig) -> InsConfig {
    let lasting_gnss_error = match settings.lasting_gnss_error {
        LastingGnssError::AsStated => LastingGnssError::AsStatedByMore([SourceId(1), SourceId(2)]),
        other => other,
    };
    InsConfig {
        lasting_gnss_error,
        ..settings
    }
}

/// `event`, with the standard deviations multiplied by `scale` if it is from a GNSS receiver. A scale of 1 changes
/// no bit.
pub(crate) fn with_scaled_fix(event: &SensorEvent, scale: f64) -> SensorEvent {
    let mut event = *event;
    if Sensor::of(&event.sample).and_then(receiver).is_none() {
        return event;
    }
    let factor = scale * scale;
    if let SensorSample::Position(fix) = &mut event.sample {
        fix.covariance = Covariance::from_si(fix.covariance.si() * factor);
    }
    if let SensorSample::Velocity(fix) = &mut event.sample {
        fix.covariance = Covariance::from_si(fix.covariance.si() * factor);
    }
    if let SensorSample::Gnss(fix) = &mut event.sample {
        fix.position_covariance = Covariance::from_si(fix.position_covariance.si() * factor);
        match &mut fix.velocity {
            FixVelocity::None => {}
            FixVelocity::Ground { covariance, .. } => *covariance = Covariance::from_si(covariance.si() * factor),
            FixVelocity::Full { covariance, .. } => *covariance = Covariance::from_si(covariance.si() * factor),
        }
    }
    event
}

/// How one estimator did over a whole log.
///
/// A fix is one measurement of the position and, if it has a velocity, one of that. **Only those are counted.** A
/// barometer or a magnetometer measures so often that the fixes would be lost among its samples. The log has the
/// reports on them.
///
/// Both NIS here are **per degree of freedom**, unlike the one of a [`MeasurementReport`].
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    /// What the config calls the estimator.
    pub name: String,
    /// How many runs the log has. Each started a new estimator.
    pub segments: usize,
    /// How many of these began with a start that the replay found at rest, because the config said
    /// [`align`](Source::Recording::align). The others began with the start of the log.
    pub aligned: usize,
    /// What became of the positions and velocities. Those that were still waiting for IMU data when their run ended
    /// count as unused, and the log has no report of them.
    pub counts: OutcomeCounts,
    /// The normalised innovation squared (NIS) of the positions per degree of freedom: the sum of the
    /// NIS over the sum of the degrees of freedom. It averages 1 if the uncertainty that the filter
    /// states is right, and is NaN if there is no NIS.
    ///
    /// Rejected measurements count too. Without them, a gate would make any filter look consistent.
    pub position_nis_per_degree_of_freedom: f64,
    /// The NIS of the velocities, also per degree of freedom, and in the same way.
    pub velocity_nis_per_degree_of_freedom: f64,
    /// How far the estimator was from the fixes as they were recorded, in the plane of north and east. `None` if the
    /// config neither [withholds](ReplayConfig::withhold) nor [corrupts](ReplayConfig::corrupt) any.
    ///
    /// It is about the fixes that the estimator didn't get like that: all of them if they are corrupted, and otherwise
    /// those that are withheld. **They are no truth**, but have the errors of the receiver.
    pub errors_at_recorded_fixes: Option<ErrorSummary>,
}

/// `summaries` as a table for a terminal, with a dash for a NIS that there is not. A second table has the errors at the
/// recorded fixes, if there are any.
pub fn summary_table(summaries: &[Summary]) -> String {
    let headings = [
        "estimator",
        "segments",
        "accepted",
        "forced",
        "rejected",
        "unused",
        "position NIS/DOF",
        "velocity NIS/DOF",
    ];
    let nis = |value: f64| {
        if value.is_nan() {
            "-".to_owned()
        } else {
            format!("{value:.3}")
        }
    };
    let rows: Vec<_> = summaries
        .iter()
        .map(|summary| {
            [
                summary.name.clone(),
                summary.segments.to_string(),
                summary.counts.accepted.to_string(),
                summary.counts.forced.to_string(),
                summary.counts.rejected.to_string(),
                summary.counts.unused.to_string(),
                nis(summary.position_nis_per_degree_of_freedom),
                nis(summary.velocity_nis_per_degree_of_freedom),
            ]
        })
        .collect();
    let mut tables = table(headings, &rows);
    if let Some(errors) = error_table(summaries) {
        tables.push('\n');
        tables.push_str(&errors);
    }
    tables
}

/// How far the estimators were from the recorded fixes, or `None` if no summary says.
fn error_table(summaries: &[Summary]) -> Option<String> {
    let headings = [
        "distance from the recorded fixes",
        "fixes",
        "RMS m",
        "median m",
        "95% m",
        "max m",
    ];
    let metres = |distance: Length| {
        let distance = distance.get::<length::meter>();
        if distance.is_nan() {
            "-".to_owned()
        } else {
            format!("{distance:.1}")
        }
    };
    let row = |summary: &Summary| {
        let errors = summary.errors_at_recorded_fixes?;
        Some([
            summary.name.clone(),
            errors.count.to_string(),
            metres(errors.rms),
            metres(errors.median),
            metres(errors.p95),
            metres(errors.max),
        ])
    };
    let rows: Vec<_> = summaries.iter().filter_map(row).collect();
    (!rows.is_empty()).then(|| table(headings, &rows))
}

/// The NIS of some measurements, and their degrees of freedom.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NisTotal {
    nis: f64,
    degrees_of_freedom: f64,
}

impl NisTotal {
    /// Counts the measurement in `report`, if it has a NIS.
    pub(crate) fn add(&mut self, report: &MeasurementReport) {
        if let Some(nis) = report.nis {
            self.nis += nis;
            self.degrees_of_freedom += f64::from(report.degrees_of_freedom);
        }
    }

    /// The NIS per degree of freedom, or NaN if there is none.
    pub(crate) fn per_degree(self) -> f64 {
        self.nis / self.degrees_of_freedom
    }
}

/// What has become of the fixes that one estimator was given, over all runs so far.
#[derive(Clone, Debug, Default)]
pub(crate) struct Tally {
    segments: usize,
    aligned: usize,
    counts: OutcomeCounts,
    /// Given to the estimator of the present run, and not reported yet.
    waiting: usize,
    position: NisTotal,
    velocity: NisTotal,
    /// How far it was from the fixes as recorded, if any are changed.
    distances: Option<Vec<Length>>,
}

impl Tally {
    /// Counts the parts of the fix in `event`, if it has one, which the estimator is about to get.
    const fn give(&mut self, event: &SensorEvent) {
        if let SensorSample::Gnss(fix) = &event.sample {
            let measurements = match fix.velocity {
                FixVelocity::None => 1,
                FixVelocity::Ground { .. } | FixVelocity::Full { .. } => 2,
            };
            self.waiting = self.waiting.saturating_add(measurements);
        }
    }

    /// Counts the part of a fix that `report` is about. Nothing else is counted.
    fn add(&mut self, report: &MeasurementReport) {
        match report.kind {
            MeasurementKind::GnssPosition => self.position.add(report),
            MeasurementKind::GnssVelocity => self.velocity.add(report),
            _ => return,
        }
        self.waiting = self.waiting.saturating_sub(1);
        self.counts.add(report.outcome);
    }

    /// Ends the present run: what is still waiting will never be fused.
    const fn end_run(&mut self) {
        self.segments = self.segments.saturating_add(1);
        self.counts.unused = self.counts.unused.saturating_add(self.waiting);
        self.waiting = 0;
    }

    /// Whether no run has ended yet.
    pub(crate) const fn is_empty(&self) -> bool {
        self.segments == 0
    }

    fn summary(&self, name: &str) -> Summary {
        Summary {
            name: name.to_owned(),
            segments: self.segments,
            aligned: self.aligned,
            counts: self.counts,
            position_nis_per_degree_of_freedom: self.position.per_degree(),
            velocity_nis_per_degree_of_freedom: self.velocity.per_degree(),
            errors_at_recorded_fixes: self.distances.clone().map(ErrorSummary::new),
        }
    }
}

/// One estimator during one run of a log.
pub(crate) struct Running<'a> {
    name: &'a str,
    estimator: Box<dyn Estimator>,
    tally: &'a mut Tally,
}

impl<'a> Running<'a> {
    /// Starts the estimator that `new_estimator` makes at `start`. Errors call it `name`, and what
    /// becomes of its measurements is counted in `tally`.
    pub(crate) fn start(
        name: &'a str,
        start: &StartState,
        tally: &'a mut Tally,
        new_estimator: impl FnOnce(&StartState) -> Result<Box<dyn Estimator>, NavError>,
    ) -> Result<Self, ReplayError> {
        let estimator = new_estimator(start).map_err(|cause| failed(name, start.time, cause))?;
        Ok(Self { name, estimator, tally })
    }

    /// Gives `event` to the estimator, and its reports to `report`.
    pub(crate) fn handle(
        &mut self,
        event: &SensorEvent,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), ReplayError> {
        self.tally.give(event);
        let tally = &mut *self.tally;
        let mut count_and_report = |measurement: MeasurementReport| {
            tally.add(&measurement);
            report(measurement);
        };
        self.estimator
            .handle(event, &mut count_and_report)
            .map_err(|cause| failed(self.name, event.measured_at, cause))
    }

    pub(crate) fn solution(&self) -> NavSolution {
        self.estimator.solution()
    }

    /// Ends the run, and gives `report` what the estimator still held back.
    pub(crate) fn end(mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), ReplayError> {
        let tally = &mut *self.tally;
        let finished = self.estimator.finish(&mut |measurement| {
            tally.add(&measurement);
            report(measurement);
        });
        tally.end_run();
        finished.map_err(|cause| failed(self.name, self.estimator.solution().time, cause))
    }
}

/// The error of an estimator that failed at `time`.
pub(crate) fn failed(name: &str, time: Micros, cause: NavError) -> ReplayError {
    ReplayError::Estimator {
        name: name.to_owned(),
        time,
        cause,
    }
}

/// The error to report for `error`, which ended a replay of `log`.
///
/// An estimator that fails may have stumbled over a hole that damage left in the log, which the log
/// itself reports only at its end. So the rest of it is read first.
pub(crate) fn root_cause(error: ReplayError, log: &mut LogReader) -> ReplayError {
    if matches!(error, ReplayError::Estimator { .. }) {
        log.find_map(Result::err).map_or(error, ReplayError::Log)
    } else {
        error
    }
}

/// Runs the log that `config` names through its estimators, and writes the results to its output
/// folder. See the [module](self) for what these are.
///
/// It is [`replay_estimators`] with an [`AnyScheme`] for each estimator of the config. If the config says
/// [`align`](Source::Recording::align), it also reads the log once before that, to find the starts.
///
/// # Errors
///
/// Returns a [`ReplayError`], and leaves no output, if a setting of an estimator, of
/// [`withhold`](ReplayConfig::withhold) or of [`corrupt`](ReplayConfig::corrupt) cannot be used, if a fix is at no
/// place to which an error can be added, if the log is [local](LogReader::is_local), because every one of these needs a
/// place on the Earth, or if [`replay_estimators`] fails.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown_cli::config::ReplayConfig;
/// use strapdown_cli::replay::{ReplayError, run, summary_table};
///
/// let config = ReplayConfig::read(Path::new("examples/replay.toml"))?;
/// print!("{}", summary_table(&run(&config)?));
/// # Ok::<(), ReplayError>(())
/// ```
pub fn run(config: &ReplayConfig) -> Result<Vec<Summary>, ReplayError> {
    for estimator in &config.estimator {
        estimator.check_named()?;
    }
    let Source::Recording { path, date, align } = &config.source;
    refuse_local(path)?;
    let changes = || FixChanges::new(config.withhold.as_ref(), config.corrupt.as_ref());
    let any_ins = config.estimator.iter().map(|estimator| {
        let new_estimator = |start: &StartState| -> Result<Box<dyn Estimator>, NavError> {
            Ok(Box::new(AnyScheme::new(estimator, start, *date)?))
        };
        NamedEstimator {
            lever_arm: estimator.lever_arm(),
            ..NamedEstimator::new(estimator.name(), new_estimator)
        }
    });
    let starts = match config.estimator.first() {
        Some(estimator) if *align => starts_at_rest(path, estimator, *date, changes()?)?,
        _ => Vec::new(),
    };
    replay_from(&starts, changes()?, path, any_ins.collect(), &config.output)
}

/// Does what [`run`] does for any estimators: runs `log` through each of `estimators`, and writes the
/// results to `output`. The summaries are in the order of `estimators`.
///
/// [`score_estimator`](crate::score::score_estimator) scores such an estimator.
///
/// Events are read one at a time, and the plot keeps a bounded number of points. So the memory needed
/// hardly grows with the length of the log: only the index of the log that is written does. It is held
/// until the end, takes under 1% of the log's size, and lets other MCAP tools seek in it.
///
/// # Errors
///
/// Returns a [`ReplayError`], and leaves no output, if:
///
/// - there is no estimator, one has an empty name or two have the same;
/// - the interval between solutions cannot be used;
/// - the log cannot be read, is damaged or has no start state;
/// - the output would be written over the log, or cannot be written;
/// - an estimator cannot be made or fails.
///
/// # Examples
///
/// The README of this crate replays an estimator that it writes itself. This is an EKF without the
/// covariance reset, which a config cannot ask for:
///
/// ```no_run
/// use std::path::{Path, PathBuf};
///
/// use strapdown::estimate::covariance::Dense;
/// use strapdown::estimate::gaussian::Ekf;
/// use strapdown::{Ins, NavState15, StartState};
/// use strapdown_cli::config::{EstimatorConfig, EstimatorKind, Output};
/// use strapdown_cli::replay::{NamedEstimator, ReplayError, replay_estimators, summary_table};
///
/// let settings = EstimatorConfig::new(EstimatorKind::Ekf);
/// let without_reset = NamedEstimator::new("ekf, no reset", |start: &StartState| {
///     let mean: NavState15<f64> = start.mean();
///     let filter = Ekf::new(mean, Dense::new(start.covariance()?)?)?;
///     Ok(Box::new(Ins::new(filter, start.time, settings.ins_config()?)?))
/// });
/// let output = Output::new(PathBuf::from("drive"));
/// let summaries = replay_estimators(Path::new("drive.mcap"), vec![without_reset], &output)?;
/// print!("{}", summary_table(&summaries));
/// # Ok::<(), ReplayError>(())
/// ```
pub fn replay_estimators(
    log: &Path,
    estimators: Vec<NamedEstimator<'_>>,
    output: &Output,
) -> Result<Vec<Summary>, ReplayError> {
    replay_from(&[], FixChanges::none(), log, estimators, output)
}

/// Does what [`replay_estimators`] does, but begins each run at its start in `starts`, if there is one. The log's own
/// start and the events up to that time are left out. The fixes have `changes`.
fn replay_from(
    starts: &[Option<StartState>],
    changes: FixChanges,
    log: &Path,
    mut estimators: Vec<NamedEstimator<'_>>,
    output: &Output,
) -> Result<Vec<Summary>, ReplayError> {
    if estimators.is_empty() {
        return Err(ReplayError::NoEstimator { log: log.to_owned() });
    }
    check_names(&estimators.iter().map(|estimator| estimator.name.as_str()))?;
    let solution_interval = output
        .solution_interval()
        .ok_or_else(|| ReplayError::SolutionInterval {
            folder: output.folder.clone(),
            interval: Time::new::<time::second>(output.solution_interval_s),
        })?;
    let mut reader = LogReader::open(log)?;
    let files = OutputFiles::create(&output.folder, log)?;
    let plot = GroundTrack::new(
        estimators.iter().map(|estimator| estimator.name.as_str()),
        REPLAY_SPACING,
    );
    let (new_log, plot) = if reader.is_local() {
        let new_log = LogWriter::start_local(files.log.path(), files.log_file)?;
        (new_log, plot.on_local_plane())
    } else {
        (LogWriter::start(files.log.path(), files.log_file)?, plot)
    };
    let mut recorder = Recorder {
        log: new_log,
        vehicle: VehicleId::default(),
        plot,
        solution_interval,
    };
    let new_tally = Tally {
        distances: changes.change_something().then(Vec::new),
        ..Tally::default()
    };
    let mut tallies = vec![new_tally; estimators.len()];
    replay_runs(
        starts,
        changes,
        &mut estimators,
        &mut reader,
        &mut tallies,
        &mut recorder,
    )
    .map_err(|error| root_cause(error, &mut reader))?;
    if tallies.iter().all(Tally::is_empty) {
        return Err(ReplayError::NoRun { path: log.to_owned() });
    }

    let Recorder { log, plot, .. } = recorder;
    log.finish()?;
    let mut plot_file = files.plot_file;
    plot_file
        .write_all(plot.svg().as_bytes())
        .map_err(io_error(files.plot.path()))?;
    drop(plot_file);
    // The older plot goes first. So if a step fails, no plot is beside a log that it doesn't belong to.
    files.plot.remove_older()?;
    files.log.put_in_place()?;
    files.plot.put_in_place()?;
    let summary = |(estimator, tally): (&NamedEstimator<'_>, &Tally)| tally.summary(&estimator.name);
    Ok(estimators.iter().zip(&tallies).map(summary).collect())
}

/// The files of a replay, while they have temporary names.
struct OutputFiles {
    // The open files come first, so that they are closed before an unfinished one is removed.
    log_file: File,
    plot_file: File,
    log: Unfinished,
    plot: Unfinished,
}

impl OutputFiles {
    /// Makes both files in `folder`, and the folder if it does not exist. Neither may take the place of `input` or of
    /// a folder.
    fn create(folder: &Path, input: &Path) -> Result<Self, ReplayError> {
        let outputs = ["replay.mcap", "track.svg"].map(|name| folder.join(name));
        let real_input = input.canonicalize().map_err(io_error(input))?;
        for output in &outputs {
            // An output that does not exist is not the input, which does.
            if output.canonicalize().is_ok_and(|real| real == real_input) {
                return Err(ReplayError::OutputIsInput {
                    output: output.clone(),
                    log: input.to_owned(),
                });
            }
        }
        fs::create_dir_all(folder).map_err(io_error(folder))?;
        let [log, plot] = &outputs;
        let (log, log_file) = Unfinished::create(log)?;
        let (plot, plot_file) = Unfinished::create(plot)?;
        Ok(Self {
            log_file,
            plot_file,
            log,
            plot,
        })
    }
}

/// Where the results of a replay are collected.
struct Recorder {
    log: LogWriter,
    /// The vehicle of the run.
    vehicle: VehicleId,
    plot: GroundTrack,
    /// The least time between two solutions in the log.
    solution_interval: Micros,
}

impl Recorder {
    /// Adds `item`, which is about the vehicle of the run, to the log.
    fn write(&mut self, item: &LogItem) -> Result<(), LogError> {
        self.log.write(self.vehicle, item)
    }
}

/// An estimator during a run, with what the log has of it.
struct Recorded<'a> {
    /// Its place among the estimators of the replay.
    index: usize,
    running: Running<'a>,
    solution_interval: SolutionInterval,
    /// Where its antenna was, if the fixes are changed.
    track: Option<AntennaTrack>,
}

/// Where the antenna of an estimator was during a run.
struct AntennaTrack {
    track: Track,
    /// From the point that the estimator navigates to the antenna.
    lever_arm: Vec3<Body, Position>,
}

impl AntennaTrack {
    fn push(&mut self, solution: &NavSolution) {
        let (time, position) = antenna(solution, self.lever_arm);
        self.track.push(time, position);
    }
}

/// Replays every run of `log` through new estimators, from its start in `starts` if there is one. The fixes have
/// `changes`.
fn replay_runs(
    starts: &[Option<StartState>],
    mut changes: FixChanges,
    estimators: &mut [NamedEstimator<'_>],
    log: &mut LogReader,
    tallies: &mut [Tally],
    recorder: &mut Recorder,
) -> Result<(), ReplayError> {
    let mut starts = starts.iter().copied();
    while let Some((mut start, events)) = log.next_segment()? {
        recorder.vehicle = events.vehicle();
        let mut run = ChangedRun::new(events, &start, &mut changes)?;
        if let Some(at_rest) = starts.next().flatten() {
            start = at_rest;
            pass_over(&mut run, start.time)?;
            for tally in &mut *tallies {
                tally.aligned = tally.aligned.saturating_add(1);
            }
        }
        let mut recorded = Vec::new();
        for (index, (estimator, tally)) in estimators.iter_mut().zip(&mut *tallies).enumerate() {
            recorded.push(Recorded::start(
                index,
                estimator,
                tally,
                &start,
                recorder.solution_interval,
            )?);
        }
        replay_run(&start, run, recorded, recorder)?;
    }
    Ok(())
}

/// Passes over the events of `run` up to the IMU data that end at `time`.
fn pass_over(run: &mut ChangedRun<'_, '_>, time: Micros) -> Result<(), ReplayError> {
    while let Some(changed) = run.next()? {
        let is_imu = |event: SensorEvent| matches!(event.sample, SensorSample::Imu(_)) && event.measured_at >= time;
        if changed.event.is_some_and(is_imu) {
            break;
        }
    }
    Ok(())
}

/// Gives the events of one `run` to `estimators`, which are at `start`.
fn replay_run(
    start: &StartState,
    mut run: ChangedRun<'_, '_>,
    mut estimators: Vec<Recorded<'_>>,
    recorder: &mut Recorder,
) -> Result<(), ReplayError> {
    recorder.write(&LogItem::Start(*start))?;
    recorder.plot.start_run(&start.position);
    let mut recorded_fixes = Vec::new();
    while let Some(changed) = run.next()? {
        if let Some(recorded) = changed.recorded {
            recorder.write(&recorded.log_item())?;
            recorded_fixes.push((recorded.time, recorded.fix));
        }
        let Some(event) = changed.event else {
            continue;
        };
        recorder.write(&LogItem::Event(event))?;
        if let SensorSample::Gnss(fix) = &event.sample {
            recorder.plot.add_fix(event.measured_at, &fix.position);
        }
        for estimator in &mut estimators {
            estimator.handle(&event, recorder)?;
        }
    }
    for estimator in estimators {
        estimator.end(&recorded_fixes, recorder)?;
    }
    Ok(())
}

impl<'a> Recorded<'a> {
    /// Starts `estimator`, the one at `index`, at `start`.
    fn start(
        index: usize,
        estimator: &'a mut NamedEstimator<'_>,
        tally: &'a mut Tally,
        start: &StartState,
        solution_interval: Micros,
    ) -> Result<Self, ReplayError> {
        let lever_arm = estimator.lever_arm;
        let mut track = tally.distances.is_some().then(|| AntennaTrack {
            track: Track::default(),
            lever_arm,
        });
        let running = Running::start(&estimator.name, start, tally, &mut estimator.new_estimator)?;
        if let Some(track) = &mut track {
            track.push(&running.solution());
        }
        Ok(Self {
            index,
            running,
            solution_interval: SolutionInterval::new(solution_interval),
            track,
        })
    }

    /// Gives `event` to the estimator, and records its reports and, after an IMU event, its solution.
    fn handle(&mut self, event: &SensorEvent, recorder: &mut Recorder) -> Result<(), ReplayError> {
        let mut reports = Vec::new();
        self.running.handle(event, &mut |report| reports.push(report))?;
        write_reports(self.running.name, reports, recorder)?;
        if let Some(track) = &mut self.track {
            track.push(&self.running.solution());
        }
        if !matches!(event.sample, SensorSample::Imu(_)) {
            return Ok(());
        }
        let solution = self.running.solution();
        recorder
            .plot
            .add_solution(self.index, solution.time, &solution.position);
        if self.solution_interval.is_due(&solution) {
            self.write(&solution, recorder)?;
        }
        Ok(())
    }

    /// Ends the run, and writes its last solution if the log does not have it, and the last reports. The distances from
    /// `recorded_fixes` are kept.
    fn end(self, recorded_fixes: &[(Micros, GnssFix)], recorder: &mut Recorder) -> Result<(), ReplayError> {
        let solution = self.running.solution();
        if self.solution_interval.lacks(&solution) {
            self.write(&solution, recorder)?;
        }
        if let (Some(track), Some(distances)) = (&self.track, &mut self.running.tally.distances) {
            distances.extend(horizontal_distances(&track.track, recorded_fixes));
        }
        let name = self.running.name;
        let mut reports = Vec::new();
        self.running.end(&mut |report| reports.push(report))?;
        write_reports(name, reports, recorder)
    }

    fn write(&self, solution: &NavSolution, recorder: &mut Recorder) -> Result<(), ReplayError> {
        let (name, solution) = (self.running.name.to_owned(), *solution);
        recorder.write(&LogItem::Solution { name, solution })?;
        Ok(())
    }
}

/// Writes the `reports` of the estimator called `name`.
fn write_reports(name: &str, reports: Vec<MeasurementReport>, recorder: &mut Recorder) -> Result<(), ReplayError> {
    for report in reports {
        let name = name.to_owned();
        recorder.write(&LogItem::Report { name, report })?;
    }
    Ok(())
}

/// Refuses a log whose vehicles are nowhere on the Earth: an INS can't tell the gravity there.
pub(crate) fn refuse_local(path: &Path) -> Result<(), ReplayError> {
    if LogReader::open(path)?.is_local() {
        return Err(ReplayError::LocalLog { path: path.to_owned() });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use strapdown::{MeasurementKind, MeasurementReport, Micros, Outcome};

    use super::{OutcomeCounts, Tally};

    /// There can be a hundred of them for each fix, and nobody would find the fixes among them.
    #[test]
    fn only_the_parts_of_fixes_are_counted() {
        let mut tally = Tally {
            waiting: 1,
            ..Tally::default()
        };
        for kind in [MeasurementKind::BaroHeight, MeasurementKind::MagHeading] {
            for outcome in [Outcome::Accepted, Outcome::Forced, Outcome::Rejected, Outcome::Unused] {
                tally.add(&MeasurementReport {
                    measured_at: Micros(0),
                    kind,
                    nis: Some(1.0),
                    degrees_of_freedom: 1,
                    outcome,
                });
            }
        }
        // The part of a fix that is still waiting is not taken for one of them.
        tally.end_run();
        let one_unused = OutcomeCounts {
            unused: 1,
            ..OutcomeCounts::default()
        };
        assert_eq!(tally.summary("ekf").counts, one_unused);
    }
}
