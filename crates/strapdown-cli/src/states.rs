//! Which states the filters of a config have, and what each measurement shows of them.
//!
//! The keys of an estimator decide this: `baro` adds the bias of a barometer, `airspeed` the wind, `standstill` lets a vehicle that
//! stands show its velocity. [`read`] makes the filter that the config asks for and describes it, so the list is that of the filter
//! and not of a second set of rules.
//!
//! The [`Display`](fmt::Display) of a [`FilterReport`] has two tables, and as JSON it has the same for a program. The names of the
//! measurements are those of the reports in a [log](crate::log).

use std::fmt;
use std::path::Path;

use serde::Serialize;
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};
use strapdown::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, Geodetic, GyroBiasWalk, GyroNoise, InsNoise, LatitudeLongitude,
    LocalConfig, LocalNavigator, MagBiasWalk, Micros, NavError, Observation, PlanarConfig, PlanarNavigator, Rot,
    StartBiases, StartSigmas, StartState, StateBlock, StateLayout, StateRow, TangentPlane, Vec3, WindWalk,
};

use crate::config::{ConfigError, Date, EstimatorConfig, ReplayConfig, from_toml, read_file, text_of};
use crate::replay::{AnyIns, ReplayError};
use crate::scenario::Scenario;
use crate::table::table;

/// The filter of an estimator.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FilterReport {
    /// What the config calls the estimator, or the kind of navigator.
    pub name: String,
    /// Its states, in the order of its error state and of the rows of its covariance.
    pub states: Vec<StateReport>,
    /// The measurements that it can fuse, if the vehicle has the sensor.
    pub measurements: Vec<MeasurementReport>,
}

/// One state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct StateReport {
    /// Its place in the error state. The first one has 0.
    pub index: usize,
    /// What it is a part of, such as `gyroscope bias`.
    pub block: &'static str,
    /// Which part: an axis.
    pub component: &'static str,
    /// The unit of its error. Empty for a ratio.
    pub unit: &'static str,
    /// The sensor that it is there for, or `None` for the motion itself.
    pub needed_by: Option<&'static str>,
}

/// One kind of measurement.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MeasurementReport {
    /// Its name in the reports of a log.
    pub name: &'static str,
    /// The places of the states that change what it should read. A filter also learns of others from it, through the correlations
    /// between them.
    pub shows: Vec<usize>,
}

impl FilterReport {
    fn new(name: &str, layout: &StateLayout, observations: impl Iterator<Item = Observation>) -> Self {
        let shown = |observation: Observation| MeasurementReport {
            name: observation.observer.name(),
            shows: (layout.states().map(|state| state.index))
                .filter(|index| observation.states.contains(*index))
                .collect(),
        };
        Self {
            name: name.to_owned(),
            states: layout.states().map(StateReport::from).collect(),
            measurements: observations.map(shown).collect(),
        }
    }

    /// The filter of `config`. What it is told of a place and a day is made up, because neither changes the states.
    ///
    /// # Errors
    ///
    /// Returns a [`NavError`], which names the setting, if one of the estimator's cannot be used.
    pub fn of(config: &EstimatorConfig) -> Result<Self, NavError> {
        let ins = AnyIns::new(config, &some_start()?, Some(SOME_DAY))?;
        Ok(Self::new(config.name(), &ins.layout(), ins.observations()))
    }

    /// The filter of a [`LocalNavigator`] with a range finder above a level floor, for rooms and maps without a place on the Earth.
    /// No config asks for one.
    pub fn local() -> Self {
        let config = LocalConfig::new(some_noise());
        Self::new("local", &LocalNavigator::layout(), config.observations())
    }

    /// The filter of a [`PlanarNavigator`] on a plane with a place on the Earth and an antenna above the point that is navigated.
    /// No config asks for one.
    ///
    /// # Errors
    ///
    /// Returns none in practice: the place is fixed.
    pub fn planar() -> Result<Self, NavError> {
        let config = PlanarConfig::new(TangentPlane::new(some_place()?));
        Ok(Self::new("planar", &PlanarNavigator::layout(), config.observations()))
    }
}

impl From<StateRow> for StateReport {
    fn from(state: StateRow) -> Self {
        Self {
            index: state.index,
            block: state.block.name(),
            component: state.component,
            unit: state.unit,
            needed_by: StateBlock::needed_by(state.block),
        }
    }
}

/// Places as ranges, such as `0-2, 6`.
fn ranges(places: impl IntoIterator<Item = usize>) -> String {
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for place in places {
        match ranges.last_mut() {
            Some((_, last)) if last.checked_add(1) == Some(place) => *last = place,
            _ => ranges.push((place, place)),
        }
    }
    let text = |(first, last): &(usize, usize)| {
        if first == last {
            first.to_string()
        } else {
            format!("{first}-{last}")
        }
    };
    ranges.iter().map(text).collect::<Vec<_>>().join(", ")
}

impl fmt::Display for FilterReport {
    /// Prints a table of the states, one of the measurements, and which states no measurement shows.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let states: Vec<_> = self.states.iter().map(StateReport::cells).collect();
        let measurements = self.measurements.iter();
        let shown: Vec<_> = measurements
            .map(|measurement| [measurement.name.to_owned(), ranges(measurement.shows.iter().copied())])
            .collect();
        writeln!(f, "{}: {} states\n", self.name, self.states.len())?;
        writeln!(f, "{}", table(["state", "index", "unit", "needed by"], &states))?;
        write!(f, "{}", table(["measurement", "shows"], &shown))?;
        let is_hidden = |index: &usize| self.measurements.iter().all(|one| !one.shows.contains(index));
        let hidden = ranges(self.states.iter().map(|state| state.index).filter(is_hidden));
        if hidden.is_empty() {
            return Ok(());
        }
        writeln!(f, "\nNo measurement shows {hidden} directly.")
    }
}

impl StateReport {
    fn cells(&self) -> [String; 4] {
        let or_dash = |text: &str| if text.is_empty() { "-" } else { text }.to_owned();
        [
            format!("{}, {}", self.block, self.component),
            self.index.to_string(),
            or_dash(self.unit),
            or_dash(self.needed_by.unwrap_or_default()),
        ]
    }
}

/// The filter of each estimator in the file at `path`: a config for a replay, or a scenario.
///
/// # Errors
///
/// Returns a [`ReplayError`] if the file cannot be read, is neither, or has an estimator with a setting that cannot be used.
pub fn read(path: &Path) -> Result<Vec<FilterReport>, ReplayError> {
    let estimators = estimators_of(path)?;
    if estimators.is_empty() {
        return Err(ReplayError::NoEstimator { log: path.to_owned() });
    }
    let report = |config: &EstimatorConfig| {
        FilterReport::of(config).map_err(|cause| ReplayError::Setting {
            name: config.name().to_owned(),
            cause,
        })
    };
    estimators.iter().map(report).collect()
}

/// The estimators of a file. Only a scenario has a vehicle.
fn estimators_of(path: &Path) -> Result<Vec<EstimatorConfig>, ConfigError> {
    let file: toml::Table = from_toml(path, &text_of(path)?)?;
    if file.contains_key("vehicle") {
        return Ok(Scenario::read(path)?.estimator);
    }
    if !file.contains_key("source") {
        return Err(ConfigError::Neither { path: path.to_owned() });
    }
    Ok(read_file::<ReplayConfig>(path)?.estimator)
}

/// A day on which there is a model of the Earth's magnetic field.
const SOME_DAY: Date = Date {
    year: 2026,
    month: 1,
    day: 1,
};

fn some_place() -> Result<Geodetic, NavError> {
    let place = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::default(),
    };
    Geodetic::new(place, Length::default())
}

/// A start whose deviations are all above zero, as each filter needs them.
fn some_start() -> Result<StartState, NavError> {
    let place = some_place()?;
    Ok(StartState {
        time: Micros(0),
        position: place.to_ecef(),
        velocity: Vec3::zeros(),
        attitude: place.ned_to_ecef() * Rot::level_north(),
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(1.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.1),
            tilt: Angle::new::<angle::degree>(1.0),
            heading: Angle::new::<angle::degree>(1.0),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.01),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: Length::new::<length::meter>(1.0),
            mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
        },
    })
}

const fn some_noise() -> InsNoise {
    InsNoise {
        accel: AccelNoise::from_si(1e-3),
        gyro: GyroNoise::from_si(1e-4),
        accel_bias: AccelBiasWalk::from_si(0.0),
        gyro_bias: GyroBiasWalk::from_si(0.0),
        baro_bias: BaroBiasWalk::from_si(0.0),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::from_si(0.0),
    }
}
