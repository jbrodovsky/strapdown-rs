//! A new config file, for somebody who has none to start from.
//!
//! [`REPLAY_TEMPLATE`] is a file for a replay in which every option is explained. What a replay needs is filled in, and the
//! rest is commented out, with its default.
//!
//! **An option that is commented out has its `#` right in front of the key**, and an explanation has a space after it. The
//! tests go by that: they ask the types of [`config`](crate::config) for their keys, and compare each value with the default.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// The TOML text of a [`ReplayConfig`](crate::config::ReplayConfig) with every option.
///
/// # Examples
///
/// ```
/// use strapdown_cli::config::{EstimatorKind, ReplayConfig};
/// use strapdown_cli::setup::REPLAY_TEMPLATE;
///
/// let config: ReplayConfig = toml::from_str(REPLAY_TEMPLATE)?;
/// assert_eq!(config.estimator[0].kind, EstimatorKind::Ekf);
/// # Ok::<(), toml::de::Error>(())
/// ```
pub const REPLAY_TEMPLATE: &str = include_str!("../templates/replay.toml");

/// Why a new config file could not be written.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SetupError {
    /// There is a file with this name, which stays as it is.
    #[error("{} is there already, and is not replaced", path.display())]
    Exists {
        /// The file.
        path: PathBuf,
    },
    /// The file could not be written.
    #[error("{}: {cause}", path.display())]
    Io {
        /// The file.
        path: PathBuf,
        /// What the operating system said.
        cause: io::Error,
    },
}

/// Writes `text` to a new file at `path`.
///
/// # Errors
///
/// Returns [`SetupError::Exists`] if there is something at `path` already, which stays as it is, and [`SetupError::Io`] if the
/// file can't be written.
pub fn write_new(path: &Path, text: &str) -> Result<(), SetupError> {
    let failed = |cause: io::Error| {
        let path = path.to_owned();
        if cause.kind() == io::ErrorKind::AlreadyExists {
            SetupError::Exists { path }
        } else {
            SetupError::Io { path, cause }
        }
    };
    let mut file = File::create_new(path).map_err(failed)?;
    file.write_all(text.as_bytes()).map_err(|cause| {
        // Half a file would be in the way of the next try. If it can't be removed, the first error still says more.
        fs::remove_file(path).ok();
        failed(cause)
    })
}

#[cfg(test)]
mod tests {
    use serde::de::DeserializeOwned;
    use strapdown::CalibrationSigmas;

    use super::REPLAY_TEMPLATE;
    use crate::config::{
        BlocksConfig, CorruptFixes, EstimatorConfig, FixOffset, Output, ReplayConfig, STANDSTILL_ACCEL_NOISE,
        STANDSTILL_GYRO_NOISE, Source, WithholdFixes,
    };
    use crate::scenario::GnssLasting;

    /// An option of the template.
    struct Entry {
        section: String,
        key: &'static str,
        value: &'static str,
        is_on: bool,
    }

    fn entries() -> Vec<Entry> {
        let mut section = String::new();
        let mut entries = Vec::new();
        for line in REPLAY_TEMPLATE.lines() {
            let option = line.strip_prefix('#').unwrap_or(line);
            if option.starts_with('[') {
                section = option.trim_matches(['[', ']']).to_owned();
            } else if let Some((key, value)) = option.split_once(" = ").filter(|(key, _)| !key.contains(' ')) {
                entries.push(Entry {
                    section: section.clone(),
                    key,
                    value,
                    is_on: !line.starts_with('#'),
                });
            }
        }
        entries
    }

    /// The options of a section for which `wanted` holds, as TOML.
    fn section(name: &str, wanted: impl Fn(&Entry) -> bool) -> String {
        let entries = entries().into_iter();
        entries
            .filter(|entry| entry.section == name && wanted(entry))
            .map(|entry| format!("{} = {}", entry.key, entry.value))
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn read<C: DeserializeOwned>(text: &str) -> C {
        toml::from_str(text).unwrap_or_else(|error| panic!("{error}in:\n{text}"))
    }

    /// The keys that a section can have, from the error about one that it can't.
    fn keys<C: DeserializeOwned>(kind: &str) -> Vec<String> {
        let Err(error) = toml::from_str::<C>(&format!("{kind}\nno_such_key = 1")) else {
            panic!("an unknown key was accepted");
        };
        let message = error.message();
        let (_, expected) = message
            .split_once("unknown field `no_such_key`, expected ")
            .unwrap_or_else(|| panic!("{message}"));
        expected.split('`').skip(1).step_by(2).map(str::to_owned).collect()
    }

    #[test]
    fn the_template_has_every_key() {
        let entries = entries();
        let mut count: usize = 0;
        for (section, keys) in [
            ("", keys::<ReplayConfig>("")),
            ("source", keys::<Source>("kind = 'recording'")),
            ("withhold", keys::<WithholdFixes>("kind = 'outages'")),
            ("withhold", keys::<WithholdFixes>("kind = 'keep_every'")),
            ("corrupt", keys::<CorruptFixes>("")),
            ("corrupt.lasting", keys::<GnssLasting>("")),
            ("corrupt.offset", keys::<FixOffset>("")),
            ("estimator", keys::<EstimatorConfig>("")),
            ("estimator.blocks", keys::<BlocksConfig>("")),
            ("output", keys::<Output>("")),
        ] {
            for key in keys {
                let path = if section.is_empty() {
                    key.clone()
                } else {
                    format!("{section}.{key}")
                };
                let is_there = entries
                    .iter()
                    .any(|entry| entry.section == path || (entry.section == section && entry.key == key));
                assert!(is_there, "the template lacks `{key}` in [{section}]");
                count = count.saturating_add(1);
            }
        }
        assert!(count > 40, "{count}");
    }

    #[test]
    fn the_template_works_as_it_is() {
        let config: ReplayConfig = read(REPLAY_TEMPLATE);
        assert_eq!(config.withhold, None);
        assert_eq!(config.corrupt, None);
        let [estimator] = config.estimator.as_slice() else {
            panic!("{config:?}");
        };
        assert_eq!(*estimator, EstimatorConfig::new(estimator.kind));
        assert_eq!(config.output, Output::new(config.output.folder.clone()));
    }

    /// The options of these sections are off, and have their defaults.
    #[test]
    fn the_defaults_outside_of_the_estimators_are_true() {
        let on = |entry: &Entry| entry.is_on;
        assert_eq!(
            read::<Source>(&section("source", |entry| entry.is_on || entry.key == "align")),
            read::<Source>(&section("source", on))
        );
        assert_eq!(
            read::<Output>(&section("output", |_| true)),
            read::<Output>(&section("output", on))
        );
        assert_eq!(
            read::<CorruptFixes>(&section("corrupt", |_| true)),
            CorruptFixes::default()
        );
        assert_eq!(
            read::<GnssLasting>(&section("corrupt.lasting", |_| true)),
            GnssLasting::default()
        );
    }

    /// The start and the noise of each block are those of the block without any number.
    #[test]
    fn the_defaults_of_the_blocks_are_true() {
        let blocks: Vec<_> = (entries().into_iter())
            .filter(|entry| entry.section == "estimator.blocks")
            .collect();
        assert_eq!(blocks.len(), 14);
        for Entry { key, value, .. } in blocks {
            let stated: BlocksConfig = read(&format!("{key} = {value}"));
            let bare: BlocksConfig = read(&format!("{key} = {{}}"));
            assert_ne!(stated, BlocksConfig::NONE);
            assert_eq!(stated.noise(u32::MAX), bare.noise(u32::MAX), "{key}");
            if !key.contains("accel_") && !key.contains("gyro_") {
                let sigmas = |blocks: &BlocksConfig| blocks.sigmas(CalibrationSigmas::default());
                assert_eq!(sigmas(&stated), sigmas(&bare), "{key}");
            }
        }
    }

    /// What has no default can be taken in as it is.
    #[test]
    fn the_examples_can_be_used() {
        read::<Source>(&section("source", |_| true));
        read::<FixOffset>(&section("corrupt.offset", |_| true));
        // The numbers of a sensor count only if it is used.
        let estimator = section("estimator", |_| true).replace("= false", "= true");
        read::<EstimatorConfig>(&estimator).ins_config().unwrap();
        let outages = read::<WithholdFixes>(&section("withhold", |entry| entry.key != "every_s"));
        outages.schedule().unwrap();
        let kept = section("withhold", |entry| entry.key == "every_s");
        read::<WithholdFixes>(&format!("kind = 'keep_every'\n{kept}"))
            .schedule()
            .unwrap();
    }

    /// Some numbers count only if a sensor is used, so each option is taken in beside an estimator that uses all of them.
    #[test]
    fn the_defaults_of_an_estimator_are_true() {
        let sensors = ["baro", "mag", "airspeed", "imu_calibration", "standstill"];
        let all = "kind = 'ekf'\nbaro = true\nmag = true\nairspeed = true\nstandstill = true\n";
        let with_all: EstimatorConfig = read(all);
        let bare: EstimatorConfig = read("kind = 'ekf'");
        let mut count: usize = 0;
        for Entry { key, value, .. } in entries().into_iter().filter(|entry| entry.section == "estimator") {
            let line = format!("{key} = {value}");
            match key {
                "kind" | "imu" | "gnss_lasting_error_ned_m" | "sideslip_deg" | "unaided_acceleration_m_s2" => continue,
                "imu_noise_scale" => {
                    let imu = "kind = 'ekf'\nimu = 'bmi088'\n";
                    let scaled: EstimatorConfig = read(&format!("{imu}{line}"));
                    assert_eq!(settings(&scaled), settings(&read(imu)), "{line}");
                }
                "standstill_accel_noise_m_s2_per_sqrt_hz" => {
                    assert_eq!(number(value), STANDSTILL_ACCEL_NOISE.to_bits());
                }
                "standstill_gyro_noise_rad_s_per_sqrt_hz" => {
                    assert_eq!(number(value), STANDSTILL_GYRO_NOISE.to_bits());
                }
                key if sensors.contains(&key) => {
                    assert_eq!(
                        read::<EstimatorConfig>(&format!("kind = 'ekf'\n{line}")),
                        bare,
                        "{line}"
                    );
                }
                _ => {
                    let changed: EstimatorConfig = read(&format!("{all}{line}"));
                    assert_eq!(settings(&changed), settings(&with_all), "{line}");
                }
            }
            count = count.saturating_add(1);
        }
        assert!(count > 20, "{count}");
    }

    /// Everything that an estimator is made with, with the defaults worked out.
    fn settings(config: &EstimatorConfig) -> String {
        let EstimatorConfig {
            gate,
            baro,
            mag,
            airspeed,
            standstill,
            gnss_scale,
            late_measurements,
            heading_search,
            ..
        } = config;
        format!(
            "{} {:?} {gate} {baro} {mag} {airspeed} {standstill} {gnss_scale} {late_measurements:?} {heading_search}",
            config.name(),
            config.ins_config().unwrap()
        )
    }

    fn number(value: &str) -> u64 {
        value.parse::<f64>().unwrap().to_bits()
    }
}
