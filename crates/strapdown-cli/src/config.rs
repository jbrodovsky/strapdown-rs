//! What a replay does: where its sensor events come from, its estimators and where its output goes.
//!
//! `strapdown replay` takes a [`ReplayConfig`]. It is made in code or read from a TOML file, with the same result:
//!
//! ```toml
//! [source]
//! kind = "recording"
//! path = "target/test_data.mcap"
//!
//! [[estimator]]
//! kind = "ekf"
//!
//! [[estimator]]
//! name = "ukf, cautious"
//! kind = "ukf"
//! gnss_scale = 2.0
//!
//! [output]
//! folder = "target/replay"
//! ```
//!
//! **A path in a config is relative to the folder in which the program runs**, not to that of the
//! config file. An unknown key or part is an error.
//!
//! **The name of a key ends in the unit of its number**, if it has one: `_m_s2_per_sqrt_hz` stands for m/s^2
//! per square root of a hertz, and `_ut` for microteslas.

mod blocks;

use std::borrow::Cow;
use std::fmt;
use std::fs;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use crate::parts::{ImuPart, Parts, optional_part, parts_file, with_parts};
use crate::replay::{OwnStates, ReplayError};
use crate::scenario::GnssLasting;
use crate::score::Withhold;
use crate::simulation::faults::Period;
use serde::de::value::SeqAccessDeserializer;
use serde::de::{DeserializeOwned, Error as _, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use strapdown::uom::si::angle::degree;
use strapdown::uom::si::f64::{Acceleration, Angle, Length, MagneticFluxDensity, Time, Velocity};
use strapdown::uom::si::magnetic_flux_density::microtesla;
use strapdown::uom::si::time::second;
use strapdown::uom::si::velocity::meter_per_second;
use strapdown::uom::si::{acceleration, angular_velocity, length};
use strapdown::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, BiasSigmas, Body, CalibrationSigmas, GateConfig, GyroBiasWalk, GyroNoise,
    InsConfig, InsNoise, LastingGnssError, MagBiasWalk, Micros, Movement, NavError, Position, StartState, Vec3,
    WindWalk,
};
use toml::Spanned;
use toml::de::{DeTable, DeValue};

pub use blocks::{
    BiasBlock, BlockRole, BlocksConfig, GnssDelayBlock, GnssErrorBlock, LeverArmBlock, MisalignmentBlock, ScaleBlock,
    WaterCurrentBlock, WindBlock,
};
pub(crate) use blocks::{CALIBRATION, ChosenBlocks};
/// A day. A config file has it without quotes: `date = 2026-06-21`.
pub use toml::value::Date;

/// Why a config file cannot be used. A replay checks the values after it has read them, and has its own errors for
/// those.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ConfigError {
    /// The file could not be read.
    #[error("{}: {cause}", path.display())]
    Io {
        /// The config file.
        path: PathBuf,
        /// What the operating system said.
        cause: std::io::Error,
    },
    /// The file is not TOML, lacks a key, or has a key or a part that is not known.
    // The text of a TOML error ends in a line break.
    #[error("{}: {}", path.display(), cause.to_string().trim_end())]
    Toml {
        /// The config file.
        path: PathBuf,
        /// Where it is wrong, and how.
        cause: toml::de::Error,
    },
    /// The file is neither a config for a replay nor a scenario.
    #[error("{}: neither a config for `replay`, which has a `[source]`, nor a scenario, which has a `[vehicle]`", path.display())]
    Neither {
        /// The file.
        path: PathBuf,
    },
    /// A file of [parts](crate::parts) has one that can't be used.
    #[error("{}: part `{part}`: {problem}", path.display())]
    Part {
        /// The file of the parts.
        path: PathBuf,
        /// The name of the part.
        part: String,
        /// What is wrong with it.
        problem: String,
    },
}

/// Reads the TOML file at `path`, and the file of parts that it names, if it does.
pub(crate) fn read_file<C: DeserializeOwned>(path: &Path) -> Result<C, ConfigError> {
    from_toml(path, &text_of(path)?)
}

/// As [`read_file`], with this `number` under `key`, in place of what the file has there or doesn't. A key is the names of the sections
/// and that of the number, with dots between them: `sensors.gnss.delay_s`. In `estimator.gnss_scale`, it is that of every estimator.
pub(crate) fn read_file_with<C: DeserializeOwned>(path: &Path, key: &str, number: f64) -> Result<C, ConfigError> {
    let text = text_of(path)?;
    let parts = match parts_file(&text) {
        Some(file) => {
            let parts = text_of(&file)?;
            Parts::from_toml(&file, &parts)?;
            parts
        }
        None => String::new(),
    };
    let mut config = with_parts(&text, &parts).map_err(toml_error(path))?;
    let line = format!("number = {number}");
    let number = DeTable::parse(&line).map_err(toml_error(path))?;
    let number = number.get_ref().get("number").cloned();
    number
        .and_then(|number| put(config.get_mut(), key, &number))
        .ok_or_else(|| toml_error(path)(toml::de::Error::custom(format!("there is no section for `{key}`"))))?;
    C::deserialize(toml::Deserializer::from(config)).map_err(toml_error(path))
}

/// Puts `number` into `table` under `key`. `None` if there is no such section.
fn put<'a>(table: &mut DeTable<'a>, key: &'a str, number: &Spanned<DeValue<'a>>) -> Option<()> {
    let Some((section, rest)) = key.split_once('.') else {
        table.insert(Spanned::new(number.span(), Cow::Borrowed(key)), number.clone());
        return Some(());
    };
    match table.get_mut(section)?.get_mut() {
        DeValue::Table(table) => put(table, rest, number),
        DeValue::Array(tables) => tables.iter_mut().try_for_each(|table| match table.get_mut() {
            DeValue::Table(table) => put(table, rest, number),
            _ => None,
        }),
        _ => None,
    }
}

pub(crate) fn text_of(path: &Path) -> Result<String, ConfigError> {
    fs::read_to_string(path).map_err(|cause| ConfigError::Io {
        path: path.to_owned(),
        cause,
    })
}

/// Reads the `text` of the config file at `path`, and the file of parts that it names, if it does.
pub(crate) fn from_toml<C: DeserializeOwned>(path: &Path, text: &str) -> Result<C, ConfigError> {
    let Some(file) = parts_file(text) else {
        return toml::from_str(text).map_err(toml_error(path));
    };
    let parts = text_of(&file)?;
    Parts::from_toml(&file, &parts)?;
    let with_parts = with_parts(text, &parts).map_err(toml_error(path))?;
    C::deserialize(toml::Deserializer::from(with_parts)).map_err(|mut cause| {
        // So that the message shows the line.
        cause.set_input(Some(text));
        toml_error(path)(cause)
    })
}

/// Makes a [`ConfigError::Toml`] about `path`.
pub(crate) fn toml_error(path: &Path) -> impl FnOnce(toml::de::Error) -> ConfigError {
    let path = path.to_owned();
    move |cause| ConfigError::Toml { path, cause }
}

/// The settings of a replay.
///
/// # Examples
///
/// ```
/// use std::path::PathBuf;
///
/// use strapdown_cli::config::{EstimatorConfig, EstimatorKind, Output, ReplayConfig, Source};
///
/// let cautious = EstimatorConfig {
///     name: Some("ukf, cautious".to_owned()),
///     gnss_scale: 2.0,
///     ..EstimatorConfig::new(EstimatorKind::Ukf)
/// };
/// let config = ReplayConfig {
///     source: Source::Recording { path: PathBuf::from("target/test_data.mcap"), date: None, align: false },
///     withhold: None,
///     corrupt: None,
///     estimator: vec![EstimatorConfig::new(EstimatorKind::Ekf), cautious],
///     parts: None,
///     output: Output::new(PathBuf::from("target/replay")),
/// };
/// assert_eq!(config.estimator[0].name(), "ekf");
/// ```
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayConfig {
    /// Where the sensor events come from.
    pub source: Source,
    /// Which fixes no estimator gets. Without this section they get all.
    #[serde(default)]
    pub withhold: Option<WithholdFixes>,
    /// The errors that are added to the fixes. Without this section there are none.
    #[serde(default)]
    pub corrupt: Option<CorruptFixes>,
    /// The estimators to run, each on every event. There must be at least one, and their names must
    /// differ.
    #[serde(default, deserialize_with = "estimator_sections")]
    pub estimator: Vec<EstimatorConfig>,
    /// A file of [parts](crate::parts) of your own, whose names an estimator's `imu` can then have. It is read together with the
    /// config, and has no use in a config that is made in code.
    #[serde(default)]
    pub parts: Option<PathBuf>,
    /// Where the results go.
    pub output: Output,
}

/// Reads the `[[estimator]]` sections. It is a `Vec` in every way but that the error for `[estimator]`
/// says what to write.
pub(crate) fn estimator_sections<'de, D: Deserializer<'de>>(sections: D) -> Result<Vec<EstimatorConfig>, D::Error> {
    struct Sections;

    impl<'de> Visitor<'de> for Sections {
        type Value = Vec<EstimatorConfig>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a list: write `[[estimator]]`, with two brackets, above the keys of each estimator")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, sections: A) -> Result<Self::Value, A::Error> {
            Vec::deserialize(SeqAccessDeserializer::new(sections))
        }
    }

    sections.deserialize_seq(Sections)
}

/// Where the sensor events of a replay come from. In a config file, `kind` says which.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum Source {
    /// A log, such as an importer writes.
    Recording {
        /// The log.
        path: PathBuf,
        /// The day of the recording. Only an estimator that uses a magnetometer needs it, for the [Earth's magnetic
        /// field](crate::magnetic_field), which changes from year to year.
        #[serde(default)]
        date: Option<Date>,
        /// Whether to find the start of each run while the vehicle is at rest, instead of taking the one that the log
        /// has. It is meant for a run that begins at rest, where a filter [grows sure of a heading that nothing
        /// measures](strapdown::Ins#standing-still).
        ///
        /// An [`Alignment`](strapdown::Alignment) takes in the events until the vehicle moves, and the estimators start
        /// 3 s before that. It uses the noise, the lever arm and the scale of the first estimator, and the deviations of
        /// the biases that the log's start states. The heading is from the magnetometer if that estimator uses one, and
        /// otherwise that of the log's start, with its deviation.
        ///
        /// A run that doesn't begin at rest, or not for long enough, keeps the log's start.
        /// [`Summary::aligned`](crate::replay::Summary::aligned) counts the others.
        #[serde(default)]
        align: bool,
    },
}

/// Which fixes the estimators of a replay don't get, to see how they do without. In a config file, `kind` says which
/// schedule it is.
///
/// Each run of the log begins the schedule anew, at the start that the log has. [`Withhold`] has the details.
///
/// # Examples
///
/// ```
/// use strapdown_cli::config::WithholdFixes;
///
/// // A minute with fixes, then half a minute without, and so on.
/// let outages: WithholdFixes = toml::from_str("kind = 'outages'\non_s = 60.0\noff_s = 30.0")?;
/// assert_eq!(outages, WithholdFixes::Outages { on_s: 60.0, off_s: 30.0 });
/// # Ok::<(), toml::de::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WithholdFixes {
    /// They get one fix in so many seconds.
    KeepEvery {
        /// The time from one fix that they get to the next, in seconds: more than zero.
        every_s: f64,
    },
    /// They get every fix for some time, then none for some time, and so on.
    Outages {
        /// How long they get the fixes, in seconds: more than zero.
        on_s: f64,
        /// How long they get none, in seconds: more than zero.
        off_s: f64,
    },
}

impl WithholdFixes {
    /// The schedule, if its times can be used.
    pub(crate) fn schedule(&self) -> Result<Withhold, NavError> {
        let time = |seconds, what| {
            Micros::from_seconds(seconds)
                .filter(|time| *time > Micros(0))
                .ok_or(NavError::Invalid { what })
        };
        Ok(match *self {
            Self::KeepEvery { every_s } => {
                Withhold::KeepEvery(time(every_s, "withhold.every_s: it must be more than zero seconds")?)
            }
            Self::Outages { on_s, off_s } => Withhold::Outage {
                on: time(on_s, "withhold.on_s: it must be more than zero seconds")?,
                off: time(off_s, "withhold.off_s: it must be more than zero seconds")?,
            },
        })
    }
}

/// The errors that a replay adds to every fix of its log, to see how the estimators do with a worse receiver.
///
/// They come on top of those that the recording has. All estimators get the same fixes. **Each fix also states the noise
/// and what lasts**, as an [`AddedGnssErrors`](strapdown_physics::AddedGnssErrors) does, but not an [`offset`](Self::offset).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CorruptFixes {
    /// What the random numbers are drawn from: the same seed gives the same errors. Each run of the log has numbers of its
    /// own. The default is 0.
    pub seed: u64,
    /// The standard deviations of noise of the position along north, east and down, in metres. It is new in every fix. The
    /// default is 0.
    pub position_ned_m: [f64; 3],
    /// The standard deviations of noise of the velocity along north, east and down, in m/s. The default is 0.
    pub velocity_ned_m_s: [f64; 3],
    /// Errors that last from one fix to the next. Without this section there are none.
    pub lasting: Option<GnssLasting>,
    /// Times in which every position is off by the same distance.
    pub offset: Vec<FixOffset>,
}

/// Some time in which the positions of the fixes are off by the same distance, and don't say so.
///
/// It is about the fixes that were measured after `from_s` and up to `until_s`, as with a
/// [`Fault`](crate::scenario::Fault). So one at `from_s` itself is not off, and one at `until_s` is.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FixOffset {
    /// How far, in metres north, east and down.
    pub offset_ned_m: [f64; 3],
    /// When it begins, in seconds after the start that the log has for a run.
    pub from_s: f64,
    /// When it ends. Without it, it lasts until the end of the run.
    #[serde(default)]
    pub until_s: Option<f64>,
}

/// A [`FixOffset`] whose numbers can be used.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Offset {
    pub(crate) ned_m: [f64; 3],
    pub(crate) period: Period,
}

impl CorruptFixes {
    /// The offsets, if their numbers can be used.
    pub(crate) fn offsets(&self) -> Result<Vec<Offset>, NavError> {
        self.offset.iter().map(FixOffset::checked).collect()
    }
}

impl FixOffset {
    fn checked(&self) -> Result<Offset, NavError> {
        if !self.offset_ned_m.iter().all(|distance| distance.is_finite()) {
            return Err(NavError::NonFinite {
                what: "corrupt.offset.offset_ned_m",
            });
        }
        let period = Period::from_seconds(self.from_s, self.until_s).ok_or(NavError::Invalid {
            what: "corrupt.offset: from_s must be zero or more seconds, and until_s later",
        })?;
        Ok(Offset {
            ned_m: self.offset_ned_m,
            period,
        })
    }
}

/// The estimator parts to choose from: an inertial navigation system with one of these filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EstimatorKind {
    /// An extended Kalman filter.
    Ekf,
    /// An unscented Kalman filter.
    Ukf,
    /// An extended Kalman filter on the [full state](strapdown::full_state), with the attitude as roll, pitch and
    /// heading. The other two estimate an error and correct the state with it.
    #[serde(rename = "full_state_ekf")]
    FullStateEkf,
}

impl EstimatorKind {
    /// The name of this kind in a config file.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ekf => "ekf",
            Self::Ukf => "ukf",
            Self::FullStateEkf => "full_state_ekf",
        }
    }
}

/// How many navigators an estimator has, and how they work together.
///
/// Those with several are for a vehicle with several GNSS receivers. The first receiver sends each `GnssFix`. The others send a
/// [`PositionFix`](strapdown::PositionFix) and a [`VelocityFix`](strapdown::VelocityFix) with the [source](strapdown::SourceId) 1 and 2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scheme {
    /// One INS, which gets all measurements.
    #[default]
    Single,
    /// An INS for each of three receivers, and a solution from all of them. One that contradicts the others is left out: see
    /// [`FederatedIns`](strapdown::FederatedIns). The barometer, the magnetometer and the airspeed sensor are for all three.
    Federated,
    /// An INS with the first receiver and all other sensors, which gives its solution once a second to another with the other
    /// receivers: see [`CascadedIns`](strapdown::CascadedIns). The second one is an EKF with 15 states.
    Cascaded,
}

impl Scheme {
    /// The name of this scheme in a config file.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Federated => "federated",
            Self::Cascaded => "cascaded",
        }
    }
}

/// What an estimator does about a [measurement that comes late](strapdown::Ins#late-measurements): after IMU data that are from
/// after it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LateMeasurements {
    /// Reports it as unused.
    #[default]
    Unused,
    /// Goes back to its time and [calculates anew](strapdown::Ins::with_rollback) what came after it, from the last 64 steps.
    Rollback,
    /// Has a filter that [stays behind](strapdown::Ins::with_delayed_horizon) by 40 steps. Up to 32 measurements wait for it.
    DelayedHorizon,
}

/// The settings of one estimator. In a config file, everything but the kind has a default, which is
/// that of [`new`](Self::new).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EstimatorConfig {
    /// What the output calls the estimator, or `None` for the name of its scheme if it has several navigators, and otherwise that of
    /// its kind.
    #[serde(default)]
    pub name: Option<String>,
    /// Which estimator it is.
    pub kind: EstimatorKind,
    /// Whether it is one INS, or several that work together. The settings here are then those of each.
    #[serde(default)]
    pub scheme: Scheme,
    /// Which IMU it is, for its noise: a part, or a typical one of a grade, such as `tactical`. In a config file, its
    /// [name](strapdown_physics::ImuModel::name), or that of a part from the file that `parts` names.
    #[serde(default, deserialize_with = "optional_part")]
    pub imu: Option<ImuPart>,
    /// What the noise of [`imu`](Self::imu) is multiplied by, because the vehicle shakes it. It must be positive. `None`
    /// is 1, and the only choice without `imu`.
    #[serde(default)]
    pub imu_noise_scale: Option<f64>,
    /// Accelerometer noise, in m/s^2 per square root of a hertz. `None` is that of [`imu`](Self::imu), or 0.05
    /// without one.
    #[serde(default)]
    pub accel_noise_m_s2_per_sqrt_hz: Option<f64>,
    /// Gyroscope noise, in rad/s per square root of a hertz. `None` is that of [`imu`](Self::imu), or 1e-3 without one.
    #[serde(default)]
    pub gyro_noise_rad_s_per_sqrt_hz: Option<f64>,
    /// The random walk of the accelerometer bias, in m/s^2 per square root of a second. `None` is that which suits
    /// [`imu`](Self::imu), if it is a grade or its datasheet says how stable its bias is, and otherwise 1e-3.
    #[serde(default)]
    pub accel_bias_walk_m_s2_per_sqrt_s: Option<f64>,
    /// The random walk of the gyroscope bias, in rad/s per square root of a second. `None` is that which suits
    /// [`imu`](Self::imu), if it is a grade or its datasheet says how stable its bias is, and otherwise 1e-5.
    #[serde(default)]
    pub gyro_bias_walk_rad_s_per_sqrt_s: Option<f64>,
    /// What the standard deviations that each GNSS receiver states are multiplied by, for position
    /// and velocity. It must be positive.
    ///
    /// The positions and velocities of the sources 1 and 2 are those of the second and the third receiver. Those of other sources
    /// stay as they are.
    #[serde(default = "default_gnss_scale")]
    pub gnss_scale: f64,
    /// How far off the receiver is for longer than one fix, as standard deviations along north, east and down in metres.
    /// The estimator adds it to the uncertainty of the position that it states, and does nothing else with it. `None` is what
    /// the receiver [states of its fixes](LastingGnssError::AsStated), and zeros are right for a simulated receiver whose errors are
    /// new in every fix.
    ///
    /// With several receivers, each navigator of the [`scheme`](Self::scheme) takes it for the error of all of its receivers
    /// together. If `n` of them share a navigator and go wrong independently, that is the error of one over the root of `n`.
    #[serde(default)]
    pub gnss_lasting_error_ned_m: Option<[f64; 3]>,
    /// How far the time of a fix may be off without the receiver saying so, as a standard deviation in seconds. See
    /// [`InsConfig::gnss_timing_error`].
    #[serde(default)]
    pub gnss_timing_error_s: f64,
    /// How far the velocity of a fix is off along each axis for reasons that the receiver doesn't state, as a standard
    /// deviation in m/s. See [`InsConfig::unmodeled_gnss_velocity`].
    #[serde(default)]
    pub gnss_unmodeled_velocity_m_s: f64,
    /// For a vehicle that flies: how much it accelerates on average over a second, as a standard deviation in m/s^2. With it, the
    /// estimator levels itself on gravity while it has no fixes. See [`InsConfig::unaided_acceleration`].
    pub unaided_acceleration_m_s2: Option<f64>,
    /// Whether the vehicle only moves along its nose, as a rover and most boats do. The estimator then learns how much it
    /// accelerates. It needs `unaided_acceleration_m_s2`. See [`InsConfig::moves_nose_first`].
    #[serde(default)]
    pub moves_nose_first: bool,
    /// From the point that the estimator navigates to the GNSS antenna, in metres along the axes of the
    /// log's IMU data. For a phone recording these are the phone's own, not the vehicle's.
    #[serde(default)]
    pub gnss_lever_arm_m: [f64; 3],
    /// Whether measurements that look wrong are rejected, as [`GateConfig`] describes.
    #[serde(default = "default_gate")]
    pub gate: bool,
    /// The probability that the gate accepts a good measurement: more than 0 and less than 1. `None`
    /// is the default of [`GateConfig`], and the only choice without a gate.
    #[serde(default)]
    pub gate_probability: Option<f64>,
    /// What the gate multiplies the variance of what was measured by after each rejection: 1 or more.
    /// `None` is the default of [`GateConfig`], and the only choice without a gate.
    #[serde(default)]
    pub gate_inflation: Option<f64>,
    /// Which failure in a row the gate fuses all the same, as [`GateConfig::forced_after`] describes.
    /// 0 means never. `None` is the default of [`GateConfig`], and the only choice without a gate.
    #[serde(default)]
    pub gate_forced_after: Option<u32>,
    /// Whether a barometer corrects the height. The log's start must state how uncertain the
    /// [bias](strapdown::StartSigmas::baro_bias) is.
    #[serde(default)]
    pub baro: bool,
    /// The random walk of the barometer's bias, in metres per square root of an hour. `None` is 6, as
    /// [`InsNoise::baro_bias`] suggests for the weather, and the only choice without `baro`.
    #[serde(default)]
    pub baro_bias_walk_m_per_sqrt_h: Option<f64>,
    /// Whether a magnetometer corrects the heading. The log's start must state how uncertain the
    /// [bias](strapdown::StartSigmas::mag_bias) is, and the source needs a date.
    #[serde(default)]
    pub mag: bool,
    /// The random walk of the magnetometer's bias, in microteslas per square root of an hour. `None` is 0, for a bias
    /// that stays the same, and the only choice without `mag`.
    #[serde(default)]
    pub mag_bias_walk_ut_per_sqrt_h: Option<f64>,
    /// How far the field at the magnetometer may be from the one that the filter expects, for all reasons but noise, in
    /// microteslas. `None` is the default of [`InsConfig::unmodeled_magnetic_field`], and the only choice without `mag`.
    #[serde(default)]
    pub unmodeled_magnetic_field_ut: Option<f64>,
    /// Whether an airspeed sensor is used. The estimator then also estimates the [wind](strapdown::NavState::wind).
    #[serde(default)]
    pub airspeed: bool,
    /// The airspeed in m/s from which on the sensor is used, as [`InsConfig::least_airspeed`] describes. `None` is the
    /// default there, and the only choice without `airspeed`.
    #[serde(default)]
    pub least_airspeed_m_s: Option<f64>,
    /// The random walk of the wind along north and east, in m/s per square root of a second. `None` is
    /// [`WindWalk::LIGHT_TURBULENCE`], and the only choice without `airspeed`.
    #[serde(default)]
    pub wind_walk_m_s_per_sqrt_s: Option<f64>,
    /// For an **aircraft that flies on its wings**: how far its nose is off from where it flies to through the air, as a
    /// standard deviation in degrees. `None` makes no use of that, as it has to be for a multirotor, and is the only choice
    /// without `airspeed`. See [`InsConfig::sideslip`].
    #[serde(default)]
    pub sideslip_deg: Option<f64>,
    /// Whether the estimator also learns the [scale errors and the misalignment](strapdown::ImuCalibration) of the IMU,
    /// from how the vehicle turns and accelerates while it has fixes. It starts from those that are usual for
    /// [`imu`](Self::imu), or for a cheap one that nobody has calibrated. That makes 18 states more, and each step of the
    /// filter takes about nine times as long.
    #[serde(default)]
    pub imu_calibration: bool,
    /// For a vehicle on the ground: whether to make use of it when it [stands still](InsConfig::standstill). The noise at
    /// rest and the deviations of the biases at the start say what counts as standing.
    #[serde(default)]
    pub standstill: bool,
    /// Accelerometer noise while the vehicle stands with its engine running, in m/s^2 per square root of a hertz. `None` is
    /// 0.006, which suits a phone in a car, and the only choice without `standstill`. With too much, a car that creeps
    /// passes for one that stands.
    #[serde(default)]
    pub standstill_accel_noise_m_s2_per_sqrt_hz: Option<f64>,
    /// Gyroscope noise while the vehicle stands with its engine running, in rad/s per square root of a hertz. `None` is
    /// 2e-4, which suits a phone in a car, and the only choice without `standstill`.
    #[serde(default)]
    pub standstill_gyro_noise_rad_s_per_sqrt_hz: Option<f64>,
    /// What becomes of measurements that come late. A step is as long as [`InsConfig::filter_interval`] at most, and
    /// each measurement splits one.
    #[serde(default)]
    pub late_measurements: LateMeasurements,
    /// Whether to try several headings at once if the start of a run states its heading to no better than 22.5 degrees.
    /// See [`HeadingSearch`](strapdown::HeadingSearch). Only a [single](Scheme::Single) INS does.
    #[serde(default = "default_heading_search")]
    pub heading_search: bool,
    /// The blocks of states of the filter that are to be otherwise than its sensors ask for, such as
    /// `[estimator.blocks.gnss_error]`. Only an [`Ekf`](EstimatorKind::Ekf) has the choice.
    #[serde(default)]
    pub blocks: BlocksConfig,
    /// States of one's own beside those of `blocks`. No config file has them: a program that brings a block
    /// [puts them here](crate::replay::OwnBlock).
    #[serde(skip)]
    pub own_states: Option<OwnStates>,
}

/// The defaults of the noise settings, which suit a phone in a car.
const ACCEL_NOISE: f64 = 0.05;
const GYRO_NOISE: f64 = 1e-3;
const ACCEL_BIAS_WALK: f64 = 1e-3;
const GYRO_BIAS_WALK: f64 = 1e-5;

const fn default_gnss_scale() -> f64 {
    1.0
}

const fn default_heading_search() -> bool {
    true
}

const fn default_gate() -> bool {
    true
}

/// The default of [`EstimatorConfig::baro_bias_walk_m_per_sqrt_h`].
const BARO_BIAS_WALK: f64 = 6.0;
/// The default of [`EstimatorConfig::mag_bias_walk_ut_per_sqrt_h`].
const MAG_BIAS_WALK: f64 = 0.0;
/// The default of [`EstimatorConfig::standstill_accel_noise_m_s2_per_sqrt_hz`].
pub(crate) const STANDSTILL_ACCEL_NOISE: f64 = 0.006;
/// The default of [`EstimatorConfig::standstill_gyro_noise_rad_s_per_sqrt_hz`].
pub(crate) const STANDSTILL_GYRO_NOISE: f64 = 2e-4;

/// Where the results go.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    /// The folder for the log and the plots. It is made if it does not exist.
    pub folder: PathBuf,
    /// The least time between two solutions in the log, in seconds, except that the last one of each
    /// run is always written. 0 writes one after every IMU event. The scores, the summary and the
    /// plot do not depend on it.
    #[serde(default = "default_solution_interval")]
    pub solution_interval_s: f64,
}

const fn default_solution_interval() -> f64 {
    0.1
}

impl Output {
    /// Output to `folder`, with a solution every 0.1 s.
    pub const fn new(folder: PathBuf) -> Self {
        Self {
            folder,
            solution_interval_s: default_solution_interval(),
        }
    }

    /// The least time between two solutions in the log, or `None` if the number can't be used.
    pub fn solution_interval(&self) -> Option<Micros> {
        Micros::from_seconds(self.solution_interval_s)
    }
}

impl ReplayConfig {
    /// Reads the config file at `path`.
    ///
    /// # Errors
    ///
    /// Returns a [`ReplayError`] if the file cannot be read, is not TOML, lacks a key, or has a key or
    /// a part that is not known. [`run`](crate::replay::run) checks the values.
    pub fn read(path: &Path) -> Result<Self, ReplayError> {
        Ok(read_file(path)?)
    }
}

impl EstimatorConfig {
    /// An estimator of `kind` with the default settings: noise that suits a phone, the receiver's own
    /// standard deviations, no lever arm, the default gate, no barometer, magnetometer or airspeed sensor, no use for what
    /// comes late, and a search for a heading that isn't known.
    pub const fn new(kind: EstimatorKind) -> Self {
        Self {
            name: None,
            kind,
            scheme: Scheme::Single,
            imu: None,
            imu_noise_scale: None,
            accel_noise_m_s2_per_sqrt_hz: None,
            gyro_noise_rad_s_per_sqrt_hz: None,
            accel_bias_walk_m_s2_per_sqrt_s: None,
            gyro_bias_walk_rad_s_per_sqrt_s: None,
            gnss_scale: default_gnss_scale(),
            gnss_lasting_error_ned_m: None,
            gnss_timing_error_s: 0.0,
            gnss_unmodeled_velocity_m_s: 0.0,
            unaided_acceleration_m_s2: None,
            moves_nose_first: false,
            gnss_lever_arm_m: [0.0; 3],
            gate: default_gate(),
            gate_probability: None,
            gate_inflation: None,
            gate_forced_after: None,
            baro: false,
            baro_bias_walk_m_per_sqrt_h: None,
            mag: false,
            mag_bias_walk_ut_per_sqrt_h: None,
            unmodeled_magnetic_field_ut: None,
            airspeed: false,
            imu_calibration: false,
            least_airspeed_m_s: None,
            wind_walk_m_s_per_sqrt_s: None,
            sideslip_deg: None,
            standstill: false,
            standstill_accel_noise_m_s2_per_sqrt_hz: None,
            standstill_gyro_noise_rad_s_per_sqrt_hz: None,
            late_measurements: LateMeasurements::Unused,
            heading_search: default_heading_search(),
            blocks: BlocksConfig::NONE,
            own_states: None,
        }
    }

    /// What the output calls the estimator.
    pub fn name(&self) -> &str {
        self.name.as_deref().unwrap_or_else(|| match self.scheme {
            Scheme::Single => self.kind.name(),
            several => several.name(),
        })
    }

    /// Checks that the settings can be used. The error names the setting.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        self.check_scheme()?;
        self.check_imu()?;
        if !(self.gnss_scale.is_finite() && self.gnss_scale > 0.0) {
            return Err(NavError::Invalid {
                what: "gnss_scale: it must be more than zero",
            });
        }
        let is_usable = |deviation: &f64| deviation.is_finite() && *deviation >= 0.0;
        if !self.gnss_lasting_error_ned_m.iter().flatten().all(is_usable) {
            return Err(NavError::Invalid {
                what: "gnss_lasting_error_ned_m: they must be finite and zero or more",
            });
        }
        if !is_usable(&self.gnss_timing_error_s) {
            return Err(NavError::Invalid {
                what: "gnss_timing_error_s: it must be finite and zero or more",
            });
        }
        if !is_usable(&self.gnss_unmodeled_velocity_m_s) {
            return Err(NavError::Invalid {
                what: "gnss_unmodeled_velocity_m_s: it must be finite and zero or more",
            });
        }
        let is_positive = |acceleration: f64| acceleration.is_finite() && acceleration > 0.0;
        if !self.unaided_acceleration_m_s2.is_none_or(is_positive) {
            return Err(NavError::Invalid {
                what: "unaided_acceleration_m_s2: it must be finite and more than zero",
            });
        }
        if self.moves_nose_first && self.unaided_acceleration_m_s2.is_none() {
            return Err(NavError::Invalid {
                what: "moves_nose_first: it has no use without `unaided_acceleration_m_s2`",
            });
        }
        if !self.gnss_lever_arm_m.iter().all(|length| length.is_finite()) {
            return Err(NavError::NonFinite {
                what: "gnss_lever_arm_m",
            });
        }
        self.check_gate()?;
        self.check_baro_and_mag()?;
        self.check_airspeed()?;
        self.check_blocks()?;
        self.check_standstill()
    }

    /// Checks that the scheme can do what the other settings ask for.
    pub(crate) fn check_scheme(&self) -> Result<(), NavError> {
        let is_cascaded = self.scheme == Scheme::Cascaded;
        let what = if self.scheme == Scheme::Federated && self.standstill {
            "standstill: each INS of a `federated` scheme would find the same one, and it would count three times"
        } else if is_cascaded && self.kind != EstimatorKind::Ekf {
            "scheme: a `cascaded` one needs `kind = \"ekf\"`"
        } else if is_cascaded && self.imu_calibration {
            "imu_calibration: the second INS of a `cascaded` scheme has no states for it"
        } else if is_cascaded && self.late_measurements != LateMeasurements::Unused {
            "late_measurements: the second INS of a `cascaded` scheme can't use them"
        } else {
            return Ok(());
        };
        Err(NavError::Invalid { what })
    }

    /// Refuses a scheme with several INS, for what works with one.
    pub(crate) fn refuse_schemes(&self) -> Result<(), NavError> {
        if self.scheme == Scheme::Single {
            return Ok(());
        }
        Err(NavError::Invalid {
            what: "scheme: only a `single` INS can be used here",
        })
    }

    /// Checks the noise settings of the IMU.
    fn check_imu(&self) -> Result<(), NavError> {
        let is_bad = |setting: Option<f64>| !setting.is_none_or(|density| density.is_finite() && density >= 0.0);
        let what = if is_bad(self.accel_noise_m_s2_per_sqrt_hz) {
            "accel_noise_m_s2_per_sqrt_hz: it must be finite and zero or more"
        } else if is_bad(self.gyro_noise_rad_s_per_sqrt_hz) {
            "gyro_noise_rad_s_per_sqrt_hz: it must be finite and zero or more"
        } else if is_bad(self.accel_bias_walk_m_s2_per_sqrt_s) {
            "accel_bias_walk_m_s2_per_sqrt_s: it must be finite and zero or more"
        } else if is_bad(self.gyro_bias_walk_rad_s_per_sqrt_s) {
            "gyro_bias_walk_rad_s_per_sqrt_s: it must be finite and zero or more"
        } else if self.imu.is_none() && self.imu_noise_scale.is_some() {
            "imu_noise_scale: it has no use without `imu`"
        } else if !self
            .imu_noise_scale
            .is_none_or(|scale| scale.is_finite() && scale > 0.0)
        {
            "imu_noise_scale: it must be more than zero"
        } else if !self.imu_noise_has_a_variance() {
            "accel_noise_m_s2_per_sqrt_hz, gyro_noise_rad_s_per_sqrt_hz or imu_noise_scale: it is too large"
        } else {
            return Ok(());
        };
        Err(NavError::Invalid { what })
    }

    /// Whether the squares of the IMU's noise, which a filter works with, are finite.
    fn imu_noise_has_a_variance(&self) -> bool {
        let (accel, gyro) = self.imu_noise();
        [accel.si(), gyro.si()]
            .iter()
            .all(|density| (density * density).is_finite())
    }

    /// The noise of the IMU. A number that is set wins over that of the model, and that over the default.
    fn imu_noise(&self) -> (AccelNoise, GyroNoise) {
        let model = self
            .imu
            .map(|model| model.errors().with_vibration(self.imu_noise_scale.unwrap_or(1.0)));
        let accel = AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>;
        let gyro = GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>;
        (
            self.accel_noise_m_s2_per_sqrt_hz
                .map(accel)
                .or_else(|| model.map(|model| model.accel_noise))
                .unwrap_or_else(|| accel(ACCEL_NOISE)),
            self.gyro_noise_rad_s_per_sqrt_hz
                .map(gyro)
                .or_else(|| model.map(|model| model.gyro_noise))
                .unwrap_or_else(|| gyro(GYRO_NOISE)),
        )
    }

    /// The random walks of the biases that suit the IMU, in SI units, or the defaults if nothing is known of them.
    fn usual_bias_walks(&self) -> (f64, f64) {
        self.imu
            .map(|model| model.errors().filter_noise())
            .filter(|noise| noise.gyro_bias_walk.si() > 0.0)
            .map_or((ACCEL_BIAS_WALK, GYRO_BIAS_WALK), |noise| {
                (noise.accel_bias_walk.si(), noise.gyro_bias_walk.si())
            })
    }

    fn lasting_gnss_error(&self) -> LastingGnssError {
        self.gnss_lasting_error_ned_m
            .map_or(LastingGnssError::AsStated, |deviations| {
                LastingGnssError::NorthEastDown(deviations.map(Length::new::<length::meter>))
            })
    }

    /// What the file of its [`imu`](Self::imu) doesn't state and this estimator makes up for.
    pub fn gaps(&self) -> Vec<String> {
        let Some(imu @ ImuPart::Own { grade, missing, .. }) = self.imu else {
            return Vec::new();
        };
        let mut gaps = Vec::new();
        let are_set = self.accel_bias_walk_m_s2_per_sqrt_s.is_some() && self.gyro_bias_walk_rad_s_per_sqrt_s.is_some();
        if !are_set && imu.errors().filter_noise().gyro_bias_walk.si() <= 0.0 {
            // A file can state both as zero. That is no gap of the file, but no filter can follow a bias that it takes for fixed.
            let is_stated =
                !missing.lacks("gyro.bias_walk_deg_h_per_sqrt_s") && !missing.lacks("gyro.bias_instability_deg_h");
            let why = if is_stated {
                "states that the bias of the gyroscope doesn't move, and a filter that takes that for true can't follow a bias"
            } else {
                "doesn't state how the bias of the gyroscope moves"
            };
            gaps.push(format!(
                "estimator `{}`: the file of its IMU {why}. The walks that no key sets are {ACCEL_BIAS_WALK} m/s^2/√s and \
                 {GYRO_BIAS_WALK} rad/s/√s",
                self.name()
            ));
        }
        if self.imu_calibration && grade.is_none() {
            gaps.push(format!(
                "estimator `{}`: the file of its IMU states no `grade`. Its scale errors are taken to be those of a \
                 consumer IMU",
                self.name()
            ));
        }
        gaps
    }

    /// How large the scale errors and the misalignment of [`imu`](Self::imu) usually are.
    pub(crate) fn calibration_sigmas(&self) -> CalibrationSigmas {
        self.imu
            .map_or_else(CalibrationSigmas::default, |model| model.filter_noise().calibration)
    }

    /// Checks the settings of the gate, which only make sense if it is on.
    fn check_gate(&self) -> Result<(), NavError> {
        let probability_is_good = |probability: f64| probability > 0.0 && probability < 1.0;
        let inflation_is_good = |inflation: f64| inflation.is_finite() && inflation >= 1.0;
        let what = if !self.gate && self.gate_probability.is_some() {
            "gate_probability: it has no use with `gate = false`"
        } else if !self.gate && self.gate_inflation.is_some() {
            "gate_inflation: it has no use with `gate = false`"
        } else if !self.gate && self.gate_forced_after.is_some() {
            "gate_forced_after: it has no use with `gate = false`"
        } else if !self.gate_probability.is_none_or(probability_is_good) {
            "gate_probability: it must be more than 0 and less than 1"
        } else if !self.gate_inflation.is_none_or(inflation_is_good) {
            "gate_inflation: it must be finite and 1 or more"
        } else {
            return Ok(());
        };
        Err(NavError::Invalid { what })
    }

    /// Checks the settings of the barometer and of the magnetometer, which only make sense with that sensor.
    fn check_baro_and_mag(&self) -> Result<(), NavError> {
        let without_use = |used: bool, setting: Option<f64>| !used && setting.is_some();
        let is_bad = |setting: Option<f64>| !setting.is_none_or(|number| number.is_finite() && number >= 0.0);
        let what = if without_use(self.baro, self.baro_bias_walk_m_per_sqrt_h) {
            "baro_bias_walk_m_per_sqrt_h: it has no use without `baro = true`"
        } else if without_use(self.mag, self.mag_bias_walk_ut_per_sqrt_h) {
            "mag_bias_walk_ut_per_sqrt_h: it has no use without `mag = true`"
        } else if without_use(self.mag, self.unmodeled_magnetic_field_ut) {
            "unmodeled_magnetic_field_ut: it has no use without `mag = true`"
        } else if is_bad(self.baro_bias_walk_m_per_sqrt_h) {
            "baro_bias_walk_m_per_sqrt_h: it must be finite and zero or more"
        } else if is_bad(self.mag_bias_walk_ut_per_sqrt_h) {
            "mag_bias_walk_ut_per_sqrt_h: it must be finite and zero or more"
        } else if is_bad(self.unmodeled_magnetic_field_ut) {
            "unmodeled_magnetic_field_ut: it must be finite and zero or more"
        } else {
            return Ok(());
        };
        Err(NavError::Invalid { what })
    }

    /// Checks the settings of the airspeed sensor, which only make sense with one.
    fn check_airspeed(&self) -> Result<(), NavError> {
        let without_use = |setting: Option<f64>| !self.airspeed && setting.is_some();
        let is_bad = |setting: Option<f64>| !setting.is_none_or(|number| number.is_finite() && number > 0.0);
        let what = if without_use(self.least_airspeed_m_s) {
            "least_airspeed_m_s: it has no use without `airspeed = true`"
        } else if without_use(self.wind_walk_m_s_per_sqrt_s) {
            "wind_walk_m_s_per_sqrt_s: it has no use without `airspeed = true`"
        } else if without_use(self.sideslip_deg) {
            "sideslip_deg: it has no use without `airspeed = true`"
        } else if is_bad(self.least_airspeed_m_s) {
            "least_airspeed_m_s: it must be more than zero"
        } else if !self
            .wind_walk_m_s_per_sqrt_s
            .is_none_or(|walk| walk.is_finite() && walk >= 0.0)
        {
            "wind_walk_m_s_per_sqrt_s: it must be finite and zero or more"
        } else if is_bad(self.sideslip_deg) {
            "sideslip_deg: it must be more than zero"
        } else {
            return Ok(());
        };
        Err(NavError::Invalid { what })
    }

    /// Checks the noise at rest, which only makes sense if a standstill is used.
    fn check_standstill(&self) -> Result<(), NavError> {
        let accel = self.standstill_accel_noise_m_s2_per_sqrt_hz;
        let gyro = self.standstill_gyro_noise_rad_s_per_sqrt_hz;
        let is_bad = |noise: Option<f64>| !noise.is_none_or(|noise| noise.is_finite() && noise >= 0.0);
        let what = if !self.standstill && accel.is_some() {
            "standstill_accel_noise_m_s2_per_sqrt_hz: it has no use without `standstill = true`"
        } else if !self.standstill && gyro.is_some() {
            "standstill_gyro_noise_rad_s_per_sqrt_hz: it has no use without `standstill = true`"
        } else if is_bad(accel) {
            "standstill_accel_noise_m_s2_per_sqrt_hz: it must be finite and zero or more"
        } else if is_bad(gyro) {
            "standstill_gyro_noise_rad_s_per_sqrt_hz: it must be finite and zero or more"
        } else {
            return Ok(());
        };
        Err(NavError::Invalid { what })
    }

    /// The limits by which an INS tells that the vehicle stands, if it is to, at `start`.
    pub(crate) fn standstill_limits(&self, noise: &InsNoise, start: &StartState) -> Option<Movement> {
        let accel = self
            .standstill_accel_noise_m_s2_per_sqrt_hz
            .unwrap_or(STANDSTILL_ACCEL_NOISE);
        let gyro = self
            .standstill_gyro_noise_rad_s_per_sqrt_hz
            .unwrap_or(STANDSTILL_GYRO_NOISE);
        let at_rest = InsNoise {
            accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(accel),
            gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(gyro),
            ..*noise
        };
        let sigmas = &start.sigmas;
        let around_zero = Movement::limits(
            &at_rest,
            &BiasSigmas {
                accel: sigmas.accel_bias,
                gyro: sigmas.gyro_bias,
                baro: sigmas.baro_bias,
                mag: sigmas.mag_bias,
            },
        );
        // The IMU reads the biases that the start knows too.
        self.standstill.then(|| Movement {
            gyro_mean: around_zero.gyro_mean + start.biases.gyro.norm(),
            accel_offset: around_zero.accel_offset + start.biases.accel.norm(),
            ..around_zero
        })
    }

    /// Checks that the settings can be used. The error also names the estimator.
    pub(crate) fn check_named(&self) -> Result<(), ReplayError> {
        self.check().map_err(|cause| ReplayError::Setting {
            name: self.name().to_owned(),
            cause,
        })
    }

    /// From the point that the estimator navigates to the GNSS antenna. A log doesn't say how its IMU is
    /// mounted.
    pub(crate) fn lever_arm(&self) -> Vec3<Body, Position> {
        let [x, y, z] = self.gnss_lever_arm_m;
        Vec3::imu_axes::<length::meter>(x, y, z)
    }

    /// The settings of the INS, for one that is made around a filter that no config names.
    ///
    /// They leave out what is not the INS's, or not known here:
    ///
    /// - [`gnss_scale`](Self::gnss_scale): an [`AnyIns`](crate::replay::AnyIns) scales each fix before the INS gets it.
    /// - [`baro`](Self::baro) and [`airspeed`](Self::airspeed): an INS uses these sensors if its filter has states for the
    ///   bias and the wind.
    /// - [`heading_search`](Self::heading_search) and [`late_measurements`](Self::late_measurements): those are chosen
    ///   when the INS is made.
    /// - [`standstill`](Self::standstill): its limits also depend on the biases at the start.
    /// - [`mag`](Self::mag): the INS also needs the [Earth's magnetic
    ///   field](crate::magnetic_field::earth_magnetic_field) at the start.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] or [`NavError::NonFinite`], which name the setting, if one of the
    /// estimator's cannot be used.
    pub fn ins_config(&self) -> Result<InsConfig, NavError> {
        self.check()?;
        let default_gate = GateConfig::default();
        let gate = GateConfig {
            probability: self.gate_probability.unwrap_or(default_gate.probability),
            inflation: self.gate_inflation.unwrap_or(default_gate.inflation),
            // 0 is no number of a failure, which stands for never.
            forced_after: self
                .gate_forced_after
                .map_or(default_gate.forced_after, NonZeroU32::new),
        };
        let baro_bias_walk = self.baro_bias_walk_m_per_sqrt_h.unwrap_or(BARO_BIAS_WALK);
        let mag_bias_walk = self.mag_bias_walk_ut_per_sqrt_h.unwrap_or(MAG_BIAS_WALK);
        let (accel, gyro) = self.imu_noise();
        let (accel_walk, gyro_walk) = self.usual_bias_walks();
        let mut config = InsConfig {
            gnss_lever_arm: self.lever_arm(),
            gate: self.gate.then_some(gate),
            sideslip: self.sideslip_deg.map(Angle::new::<degree>),
            gnss_timing_error: Time::new::<second>(self.gnss_timing_error_s),
            unmodeled_gnss_velocity: Velocity::new::<meter_per_second>(self.gnss_unmodeled_velocity_m_s),
            unaided_acceleration: self
                .unaided_acceleration_m_s2
                .map(Acceleration::new::<acceleration::meter_per_second_squared>),
            moves_nose_first: self.moves_nose_first,
            lasting_gnss_error: self.lasting_gnss_error(),
            ..InsConfig::new(InsNoise {
                accel,
                gyro,
                accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(
                    self.accel_bias_walk_m_s2_per_sqrt_s.unwrap_or(accel_walk),
                ),
                gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(
                    self.gyro_bias_walk_rad_s_per_sqrt_s.unwrap_or(gyro_walk),
                ),
                baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(baro_bias_walk),
                mag_bias: MagBiasWalk::per_root_hour::<microtesla>(mag_bias_walk),
                wind: self.wind_walk_m_s_per_sqrt_s.map_or(
                    WindWalk::LIGHT_TURBULENCE,
                    WindWalk::per_root_second::<meter_per_second>,
                ),
                blocks: strapdown::BlockNoise::DEFAULT,
            })
        };
        if let Some(field) = self.unmodeled_magnetic_field_ut {
            config.unmodeled_magnetic_field = MagneticFluxDensity::new::<microtesla>(field);
        }
        if let Some(airspeed) = self.least_airspeed_m_s {
            config.least_airspeed = Velocity::new::<meter_per_second>(airspeed);
        }
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroU32;

    use strapdown::{GateConfig, NavError};

    use strapdown_physics::ImuModel;

    use super::EstimatorConfig;

    /// The gate of an INS with `keys` in its section of a config file.
    fn gate(keys: &str) -> Option<GateConfig> {
        let config: EstimatorConfig = toml::from_str(&format!("kind = \"ekf\"\n{keys}")).unwrap();
        config.ins_config().unwrap().gate
    }

    /// The bits of the four noise settings of an INS with `keys` in its section of a config file, in SI units:
    /// those of the accelerometer and the gyroscope, then those of their biases.
    fn noise(keys: &str) -> [u64; 4] {
        let config: EstimatorConfig = toml::from_str(&format!("kind = \"ekf\"\n{keys}")).unwrap();
        let noise = config.ins_config().unwrap().noise;
        [
            noise.accel.si(),
            noise.gyro.si(),
            noise.accel_bias.si(),
            noise.gyro_bias.si(),
        ]
        .map(f64::to_bits)
    }

    #[test]
    fn each_noise_key_reaches_its_setting_unchanged() {
        let keys = "gyro_bias_walk_rad_s_per_sqrt_s = 4.7e-6\naccel_bias_walk_m_s2_per_sqrt_s = 3.3e-4\n\
                    gyro_noise_rad_s_per_sqrt_hz = 2.1e-3\naccel_noise_m_s2_per_sqrt_hz = 0.13";
        assert_eq!(noise(keys), [0.13, 2.1e-3, 3.3e-4, 4.7e-6].map(f64::to_bits));
        assert_eq!(noise(""), [0.05, 1e-3, 1e-3, 1e-5].map(f64::to_bits));
    }

    #[test]
    fn an_imu_has_the_noise_of_its_model_unless_a_key_says_otherwise() {
        let model = ImuModel::Icm42688p.errors();
        let walks = [1e-3, 1e-5];
        let expected = |accel, gyro| [accel, gyro, walks[0], walks[1]].map(f64::to_bits);
        let (accel, gyro) = (model.accel_noise.si(), model.gyro_noise.si());
        assert_eq!(noise("imu = \"icm42688p\""), expected(accel, gyro));
        assert_eq!(
            noise("imu = \"icm42688p\"\nimu_noise_scale = 5.0"),
            expected(accel * 5.0, gyro * 5.0)
        );
        assert_eq!(
            noise("imu = \"icm42688p\"\naccel_noise_m_s2_per_sqrt_hz = 0.13"),
            expected(0.13, gyro)
        );
    }

    #[test]
    fn the_bias_walks_are_those_of_a_grade_and_of_a_datasheet_that_has_them() {
        for name in ["tactical", "adis16470"] {
            let told = ImuModel::from_name(name).unwrap().errors().filter_noise();
            let expected = [
                told.accel.si(),
                told.gyro.si(),
                told.accel_bias_walk.si(),
                told.gyro_bias_walk.si(),
            ];
            assert_eq!(noise(&format!("imu = \"{name}\"")), expected.map(f64::to_bits));
        }
        let own = noise("imu = \"tactical\"\ngyro_bias_walk_rad_s_per_sqrt_s = 4.7e-6");
        assert_eq!(own[3], 4.7e-6_f64.to_bits());
    }

    #[test]
    fn an_unknown_imu_is_refused_with_the_names_of_those_that_are_known() {
        let refusal = toml::from_str::<EstimatorConfig>("kind = \"ekf\"\nimu = \"mpu6000\"").unwrap_err();
        let expected = "unknown IMU `mpu6000`, expected one of `lsm6dso`, `icm20602`, `icm20649`, \
                        `icm20689`, `icm42688p`, `bmi055`, `bmi088`, `adis16448`, `adis16470`, `adis16495`, \
                        `consumer`, `industrial`, `tactical`, `navigation`, `strategic`, or a part from the file that `parts` names";
        assert_eq!(refusal.message(), expected);
    }

    #[test]
    fn a_scale_must_be_positive_and_needs_an_imu() {
        for (keys, what) in [
            ("imu_noise_scale = 2.0", "imu_noise_scale: it has no use without `imu`"),
            (
                "imu = \"bmi088\"\nimu_noise_scale = 0.0",
                "imu_noise_scale: it must be more than zero",
            ),
            (
                "imu = \"bmi088\"\nimu_noise_scale = nan",
                "imu_noise_scale: it must be more than zero",
            ),
            (
                "imu = \"bmi088\"\nimu_noise_scale = 1e308",
                "accel_noise_m_s2_per_sqrt_hz, gyro_noise_rad_s_per_sqrt_hz or imu_noise_scale: it is too large",
            ),
            (
                "gyro_noise_rad_s_per_sqrt_hz = 1e200",
                "accel_noise_m_s2_per_sqrt_hz, gyro_noise_rad_s_per_sqrt_hz or imu_noise_scale: it is too large",
            ),
        ] {
            let config: EstimatorConfig = toml::from_str(&format!("kind = \"ekf\"\n{keys}")).unwrap();
            assert_eq!(config.check(), Err(NavError::Invalid { what }));
        }
    }

    #[test]
    fn each_key_changes_its_part_of_the_gate() {
        let default = GateConfig::default();
        assert_eq!(gate(""), Some(default));
        assert_eq!(gate("gate = true"), Some(default));
        assert_eq!(gate("gate = false"), None);
        let (probability, inflation) = (0.9, 1.5);
        assert_eq!(
            gate("gate_probability = 0.9"),
            Some(GateConfig { probability, ..default })
        );
        assert_eq!(gate("gate_inflation = 1.5"), Some(GateConfig { inflation, ..default }));
        let both = "gate_inflation = 1.5\ngate_probability = 0.9";
        let expected = GateConfig {
            probability,
            inflation,
            ..default
        };
        assert_eq!(gate(both), Some(expected));
        let forced_after = NonZeroU32::new(3);
        assert_eq!(
            gate("gate_forced_after = 3"),
            Some(GateConfig {
                forced_after,
                ..default
            })
        );
    }

    #[test]
    fn zero_means_that_no_failure_is_forced() {
        let never = GateConfig {
            forced_after: None,
            ..GateConfig::default()
        };
        assert_eq!(gate("gate_forced_after = 0"), Some(never));
    }

    #[test]
    fn a_failure_to_force_must_be_a_whole_number_and_needs_the_gate() {
        for value in ["-1", "2.5", "\"5\""] {
            let keys = format!("kind = \"ekf\"\ngate_forced_after = {value}");
            let refusal = toml::from_str::<EstimatorConfig>(&keys).unwrap_err();
            // The value is what is wrong, not the syntax or the key.
            let message = refusal.message();
            assert!(
                message.starts_with("invalid ") && message.ends_with("expected u32"),
                "{message}"
            );
            assert!(refusal.to_string().contains("gate_forced_after"), "{refusal}");
        }
        let without_a_gate: EstimatorConfig =
            toml::from_str("kind = \"ekf\"\ngate = false\ngate_forced_after = 0").unwrap();
        let what = "gate_forced_after: it has no use with `gate = false`";
        assert_eq!(without_a_gate.check(), Err(NavError::Invalid { what }));
    }
}
