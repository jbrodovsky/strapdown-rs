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
    AccelBiasWalk, AccelNoise, BaroBiasWalk, BlockNoise, Geodetic, Giver, GyroBiasWalk, GyroNoise, InsNoise,
    LatitudeLongitude, LocalConfig, LocalNavigator, MagBiasWalk, Micros, NavError, Observation, PlanarConfig,
    PlanarMagnetometer, PlanarNavigator, Rot, StartBiases, StartSigmas, StartState, StateBlock, StateLayout, StateRow,
    TangentPlane, Vec3, WindWalk, blocks,
};

use crate::config::{
    BlockRole, ConfigError, Date, EstimatorConfig, ReplayConfig, Scheme, from_toml, read_file, text_of,
};
use crate::replay::by_blocks::block_of;
use crate::replay::{AnyIns, ReplayError};
use crate::scenario::{Scenario, Sensors};
use crate::table::table;

/// The filter of an estimator.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FilterReport {
    /// What the config calls the estimator, or the kind of navigator.
    pub name: String,
    /// The blocks of a filter that is described [with a list](Self::with_layout) in place of the estimator's own
    /// states, besides position, velocity and attitude. Left out for the estimator's own filter.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocks: Option<Vec<&'static str>>,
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
    /// Whether the filter only [considers](crate::config::BlockRole::Considered) it. Left out of the JSON if not.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub considered: bool,
}

/// One kind of measurement.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MeasurementReport {
    /// Its name in the reports of a log.
    pub name: &'static str,
    /// The places of the states that change what it should read. A filter also learns of others from it, through the correlations
    /// between them.
    pub shows: Vec<usize>,
    /// What gives it.
    pub given_by: GivenBy,
    /// Whether the vehicle of the scenario has the sensor that gives it. `None` for an assumption, which needs no sensor and
    /// which nobody checks against the vehicle, for a config for a replay, whose recording isn't read, and for a navigator
    /// without a config.
    pub in_scenario: Option<bool>,
}

/// What gives a measurement. As JSON it is the name: a sensor, `another source` than a GNSS receiver, or `an assumption`
/// about the vehicle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GivenBy(pub Giver);

impl Serialize for GivenBy {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0.name())
    }
}

impl MeasurementReport {
    /// Whether the estimator counts on a sensor for it that the vehicle of the scenario doesn't have. Another source than a
    /// GNSS receiver is not counted on: a filter takes its fixes if there are any.
    fn is_missed(&self) -> bool {
        self.in_scenario == Some(false) && self.given_by.0 != Giver::OtherSource
    }
}

impl FilterReport {
    fn new(name: &str, layout: &StateLayout, observations: impl Iterator<Item = Observation>) -> Self {
        let shown = |observation: Observation| MeasurementReport {
            name: observation.observer.name(),
            shows: (layout.states().map(|state| state.index))
                .filter(|index| observation.states.contains(*index))
                .collect(),
            given_by: GivenBy(observation.observer.given_by()),
            in_scenario: None,
        };
        Self {
            name: name.to_owned(),
            blocks: None,
            states: layout.states().map(StateReport::from).collect(),
            measurements: observations.map(shown).collect(),
        }
    }

    /// The filter of `config`, or that of the first INS if its [scheme](Scheme) has several. What it is told of a place and a day is made up, because neither changes the states.
    ///
    /// # Errors
    ///
    /// Returns a [`NavError`], which names the setting, if one of the estimator's cannot be used.
    pub fn of(config: &EstimatorConfig) -> Result<Self, NavError> {
        let ins = one_ins(config)?;
        let layout = ins.layout();
        let mut report = Self::new(config.name(), &layout, ins.observations());
        let considered = (config.chosen_blocks()).map_or(blocks::NONE, |chosen| chosen.considered);
        let considers_own = (config.own_states.as_ref()).is_some_and(|own| own.role() == BlockRole::Considered);
        for (state, row) in report.states.iter_mut().zip(layout.states()) {
            state.considered = match row.block {
                StateBlock::Outside(_) => considers_own,
                _ => block_of(&row).is_some_and(|block| considered & block != 0),
            };
        }
        Ok(report)
    }

    /// As [`of`](Self::of), for a filter with the settings of `config` and the states of `layout` in place of its own: one
    /// that a program builds with the library from a [list of blocks](strapdown::blocks) and not with a config.
    ///
    /// # Errors
    ///
    /// Those of [`of`](Self::of).
    pub fn with_layout(config: &EstimatorConfig, layout: &StateLayout) -> Result<Self, NavError> {
        let ins = one_ins(config)?;
        let mut blocks: Vec<_> = (layout.states().map(|state| state.block))
            .filter(|block| {
                !matches!(
                    block,
                    StateBlock::Position | StateBlock::Velocity | StateBlock::Attitude
                )
            })
            .map(StateBlock::name)
            .collect();
        blocks.dedup();
        Ok(Self {
            blocks: Some(blocks),
            ..Self::new(config.name(), layout, ins.observations_with(layout))
        })
    }

    /// This report for a vehicle with `sensors`: each measurement that a sensor gives says whether the vehicle has it.
    #[must_use]
    pub fn in_a_scenario(mut self, sensors: &Sensors) -> Self {
        for measurement in &mut self.measurements {
            measurement.in_scenario = match measurement.given_by.0 {
                Giver::Assumption => None,
                Giver::Gnss => Some(sensors.gnss.is_some()),
                Giver::Barometer => Some(sensors.baro.is_some()),
                Giver::Magnetometer => Some(sensors.mag.is_some()),
                Giver::Imu => Some(true),
                // A simulated vehicle has no other sensors.
                _ => Some(false),
            };
        }
        self
    }

    /// The filter of a [`LocalNavigator`] with a range finder above a level floor, for rooms and maps without a place on the Earth.
    /// No config asks for one.
    pub fn local() -> Self {
        let config = LocalConfig::new(some_noise());
        Self::new("local", &LocalNavigator::layout(), config.observations())
    }

    /// The filter of a [`PlanarNavigator`] on a plane with a place on the Earth, a magnetometer, a GNSS receiver with lasting errors and an antenna above the point that is navigated.
    /// No config asks for one.
    ///
    /// # Errors
    ///
    /// Returns none in practice: the place is fixed.
    pub fn planar() -> Result<Self, NavError> {
        let magnetometer = PlanarMagnetometer::new(Vec3::north_east_down::<magnetic_flux_density::microtesla>(
            20.0, 2.0, 45.0,
        ));
        let config = PlanarConfig {
            gnss_error: Some(BlockNoise::DEFAULT.gnss_error),
            magnetometer: Some(magnetometer),
            ..PlanarConfig::new(TangentPlane::new(some_place()?))
        };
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
            considered: false,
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
        let cells = |measurement: &MeasurementReport| {
            [
                measurement.name.to_owned(),
                ranges(measurement.shows.iter().copied()),
                measurement.given_by.0.name().to_owned(),
            ]
        };
        let with_answer = |measurement: &MeasurementReport| {
            let [name, shows, given_by] = cells(measurement);
            let answer = match measurement.in_scenario {
                Some(true) => "yes",
                Some(false) => "no",
                None => "-",
            };
            [name, shows, given_by, answer.to_owned()]
        };
        let blocks = self.blocks.as_ref().map_or_else(String::new, |blocks| {
            if blocks.is_empty() {
                " with no block".to_owned()
            } else {
                format!(" with {}", blocks.join(", "))
            }
        });
        writeln!(f, "{}{blocks}: {} states\n", self.name, self.states.len())?;
        writeln!(f, "{}", table(["state", "index", "unit", "needed by"], &states))?;
        let headings = ["measurement", "shows", "given by"];
        if self.measurements.iter().any(|one| one.in_scenario.is_some()) {
            let [name, shows, given_by] = headings;
            let rows: Vec<_> = self.measurements.iter().map(with_answer).collect();
            write!(f, "{}", table([name, shows, given_by, "in the scenario"], &rows))?;
        } else {
            let rows: Vec<_> = self.measurements.iter().map(cells).collect();
            write!(f, "{}", table(headings, &rows))?;
        }
        let missed: Vec<_> = self.measurements.iter().filter(|one| one.is_missed()).collect();
        if !missed.is_empty() {
            let names: Vec<_> = missed.iter().map(|one| one.name).collect();
            let givers: Vec<_> = missed.iter().map(|one| one.given_by.0.name()).collect();
            writeln!(
                f,
                "\nThe vehicle of the scenario has no {}, so nothing gives this estimator {}.",
                unique(&givers).join(" or "),
                names.join(" or ")
            )?;
        }
        let considered = ranges(
            self.states
                .iter()
                .filter(|state| state.considered)
                .map(|state| state.index),
        );
        if !considered.is_empty() {
            writeln!(
                f,
                "\nThe filter only considers {considered}: it knows how uncertain they are, and never corrects them."
            )?;
        }
        let is_hidden = |index: &usize| self.measurements.iter().all(|one| !one.shows.contains(index));
        let hidden = ranges(self.states.iter().map(|state| state.index).filter(is_hidden));
        if hidden.is_empty() {
            return Ok(());
        }
        writeln!(f, "\nNo measurement shows {hidden} directly.")
    }
}

/// The names without those that came before.
fn unique<'a>(names: &[&'a str]) -> Vec<&'a str> {
    let mut unique = Vec::new();
    for name in names {
        if !unique.contains(name) {
            unique.push(*name);
        }
    }
    unique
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
pub fn read(path: &Path, layout: Option<&StateLayout>) -> Result<Vec<FilterReport>, ReplayError> {
    let (estimators, sensors) = estimators_of(path)?;
    if estimators.is_empty() {
        return Err(ReplayError::NoEstimator { log: path.to_owned() });
    }
    let report = |config: &EstimatorConfig| {
        let described = layout.map_or_else(
            || FilterReport::of(config),
            |layout| FilterReport::with_layout(config, layout),
        );
        let filter = described.map_err(|cause| ReplayError::Setting {
            name: config.name().to_owned(),
            cause,
        })?;
        Ok(match &sensors {
            Some(sensors) => filter.in_a_scenario(sensors),
            None => filter,
        })
    };
    estimators.iter().map(report).collect()
}

/// The estimators of a file, and the sensors of its vehicle. Only a scenario has a vehicle.
fn estimators_of(path: &Path) -> Result<(Vec<EstimatorConfig>, Option<Sensors>), ConfigError> {
    let file: toml::Table = from_toml(path, &text_of(path)?)?;
    if file.contains_key("vehicle") {
        let scenario = Scenario::read(path)?;
        return Ok((scenario.estimator, Some(scenario.sensors)));
    }
    if !file.contains_key("source") {
        return Err(ConfigError::Neither { path: path.to_owned() });
    }
    Ok((read_file::<ReplayConfig>(path)?.estimator, None))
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

/// The INS of `config`, or the first one if its [scheme](Scheme) has several.
fn one_ins(config: &EstimatorConfig) -> Result<AnyIns, NavError> {
    let one = EstimatorConfig {
        scheme: Scheme::Single,
        ..config.clone()
    };
    AnyIns::new(&one, &some_start()?, Some(SOME_DAY))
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
        blocks: strapdown::BlockNoise::DEFAULT,
    }
}
