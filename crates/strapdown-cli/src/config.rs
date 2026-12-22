//! What a replay does: the log it reads, the estimators it runs and where its output goes.
//!
//! A [`ReplayConfig`] is made in code or read from a TOML file, with the same result:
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

use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use strapdown::{InsConfig, InsNoise, Micros, NavError, Vec3};

use crate::replay::ReplayError;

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
///     source: Source::Recording { path: PathBuf::from("target/test_data.mcap") },
///     estimator: vec![EstimatorConfig::new(EstimatorKind::Ekf), cautious],
///     output: Output::new(PathBuf::from("target/replay")),
/// };
/// assert_eq!(config.estimator[0].name(), "ekf");
/// ```
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayConfig {
    /// Where the sensor events come from.
    pub source: Source,
    /// The estimators to run, each on every event. There must be at least one, and their names must
    /// differ.
    #[serde(default)]
    pub estimator: Vec<EstimatorConfig>,
    /// Where the results go.
    pub output: Output,
}

/// Where the sensor events of a replay come from. In a config file, `kind` says which.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum Source {
    /// A log, such as an importer writes.
    Recording {
        /// The log.
        path: PathBuf,
    },
}

/// The estimator parts to choose from: an inertial navigation system with one of these filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EstimatorKind {
    /// An extended Kalman filter.
    Ekf,
    /// An unscented Kalman filter.
    Ukf,
}

impl EstimatorKind {
    /// The name of this kind in a config file.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ekf => "ekf",
            Self::Ukf => "ukf",
        }
    }
}

/// The settings of one estimator. In a config file, everything but the kind has a default, which is
/// that of [`new`](Self::new).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EstimatorConfig {
    /// What the output calls the estimator, or `None` for the name of its kind.
    #[serde(default)]
    pub name: Option<String>,
    /// Which estimator it is.
    pub kind: EstimatorKind,
    /// Accelerometer noise, in m/s^2 per square root of a hertz.
    #[serde(default = "default_accel_noise")]
    pub accel_noise: f64,
    /// Gyroscope noise, in rad/s per square root of a hertz.
    #[serde(default = "default_gyro_noise")]
    pub gyro_noise: f64,
    /// The random walk of the accelerometer bias, in m/s^2 per square root of a second.
    #[serde(default = "default_accel_bias_walk")]
    pub accel_bias_walk: f64,
    /// The random walk of the gyroscope bias, in rad/s per square root of a second.
    #[serde(default = "default_gyro_bias_walk")]
    pub gyro_bias_walk: f64,
    /// What the standard deviations that the GNSS receiver states are multiplied by, for position
    /// and velocity. It must be positive.
    #[serde(default = "default_gnss_scale")]
    pub gnss_scale: f64,
    /// From the point that the estimator navigates to the GNSS antenna, in metres along the body
    /// axes. The body axes are those of the log's IMU data.
    #[serde(default)]
    pub gnss_lever_arm_m: [f64; 3],
}

const fn default_accel_noise() -> f64 {
    0.05
}

const fn default_gyro_noise() -> f64 {
    1e-3
}

const fn default_accel_bias_walk() -> f64 {
    1e-3
}

const fn default_gyro_bias_walk() -> f64 {
    1e-5
}

const fn default_gnss_scale() -> f64 {
    1.0
}

/// Where the results of a replay go.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    /// The folder for `replay.mcap` and `track.svg`. It is made if it does not exist.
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

    /// The least time between two solutions in the log.
    pub(crate) fn solution_interval(&self) -> Result<Micros, ReplayError> {
        Micros::from_seconds(self.solution_interval_s).ok_or_else(|| ReplayError::SolutionInterval {
            folder: self.folder.clone(),
            seconds: self.solution_interval_s,
        })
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
        let text = fs::read_to_string(path).map_err(|cause| ReplayError::Io {
            path: path.to_owned(),
            cause,
        })?;
        toml::from_str(&text).map_err(|cause| ReplayError::Config {
            path: path.to_owned(),
            cause,
        })
    }

    /// Checks that there are estimators, that their names differ and that their settings can be used.
    pub(crate) fn check_estimators(&self) -> Result<(), ReplayError> {
        if self.estimator.is_empty() {
            let Source::Recording { path } = &self.source;
            return Err(ReplayError::NoEstimator { log: path.clone() });
        }
        for (index, estimator) in self.estimator.iter().enumerate() {
            let name = estimator.name();
            if name.trim().is_empty() {
                return Err(ReplayError::EmptyName {
                    number: index.saturating_add(1),
                });
            }
            if self.estimator.iter().take(index).any(|other| other.name() == name) {
                return Err(ReplayError::DuplicateName { name: name.to_owned() });
            }
            estimator.check_named()?;
        }
        Ok(())
    }
}

impl EstimatorConfig {
    /// An estimator of `kind` with the default settings: noise that suits a phone, the receiver's own
    /// standard deviations and no lever arm.
    pub const fn new(kind: EstimatorKind) -> Self {
        Self {
            name: None,
            kind,
            accel_noise: default_accel_noise(),
            gyro_noise: default_gyro_noise(),
            accel_bias_walk: default_accel_bias_walk(),
            gyro_bias_walk: default_gyro_bias_walk(),
            gnss_scale: default_gnss_scale(),
            gnss_lever_arm_m: [0.0; 3],
        }
    }

    /// What the output calls the estimator.
    pub fn name(&self) -> &str {
        self.name.as_deref().unwrap_or_else(|| self.kind.name())
    }

    /// Checks that the settings can be used. The error names the setting.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        let densities = [
            (self.accel_noise, "accel_noise: it must be zero or more"),
            (self.gyro_noise, "gyro_noise: it must be zero or more"),
            (self.accel_bias_walk, "accel_bias_walk: it must be zero or more"),
            (self.gyro_bias_walk, "gyro_bias_walk: it must be zero or more"),
        ];
        for (density, what) in densities {
            if !(density.is_finite() && density >= 0.0) {
                return Err(NavError::Invalid { what });
            }
        }
        if !(self.gnss_scale.is_finite() && self.gnss_scale > 0.0) {
            return Err(NavError::Invalid {
                what: "gnss_scale: it must be more than zero",
            });
        }
        if !self.gnss_lever_arm_m.iter().all(|length| length.is_finite()) {
            return Err(NavError::NonFinite {
                what: "gnss_lever_arm_m",
            });
        }
        Ok(())
    }

    /// Checks that the settings can be used. The error also names the estimator.
    pub(crate) fn check_named(&self) -> Result<(), ReplayError> {
        self.check().map_err(|cause| ReplayError::Setting {
            name: self.name().to_owned(),
            cause,
        })
    }

    /// From the point that the estimator navigates to the GNSS antenna.
    pub(crate) const fn lever_arm(&self) -> Vec3<strapdown::Body> {
        let [x, y, z] = self.gnss_lever_arm_m;
        Vec3::new(x, y, z)
    }

    /// The settings of the INS.
    pub(crate) fn ins_config(&self) -> InsConfig<0> {
        InsConfig {
            gnss_lever_arm: self.lever_arm(),
            ..InsConfig::new(InsNoise {
                accel: self.accel_noise,
                gyro: self.gyro_noise,
                accel_bias: self.accel_bias_walk,
                gyro_bias: self.gyro_bias_walk,
                extra: [],
            })
        }
    }
}
