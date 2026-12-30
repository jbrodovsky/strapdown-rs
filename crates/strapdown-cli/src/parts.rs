//! The sensors that a config can name: those of the catalogue, and your own from a file.
//!
//! A file of parts is TOML, with the numbers in the units of a datasheet:
//!
//! ```toml
//! [[imu]]
//! name = "my-imu"
//! grade = "industrial"
//! source = "data sheet rev. B, table 2"
//! conditions = "25 °C"
//! accel = { max_rate_hz = 1000, range_g = 16, noise_ug_per_sqrt_hz = 60, bias_instability_ug = 20 }
//! gyro = { max_rate_hz = 1000, range_deg_s = 500, angular_random_walk_deg_per_sqrt_h = 0.2 }
//! ```
//!
//! The other tables are [`[[gnss]]`](GnssSection), [`[[baro]]`](BaroSection) and [`[[mag]]`](MagSection). A config names the file with
//! `parts = "my-parts.toml"`, and then the part as one of the catalogue: `imu = "my-imu"`.
//!
//! **Only the name and the source are needed. A number that the source doesn't state is left out**, and `strapdown parts` shows
//! that it is. What can't be used without it, such as an IMU without its noise in a simulation, is an error.

mod listing;
mod section;

use std::collections::BTreeSet;
use std::fmt;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use serde::de::value::MapAccessDeserializer;
use serde::de::{DeserializeOwned, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use strapdown_physics::{BaroErrors, GnssErrors, ImuGrade, ImuModel, MagErrors};
use toml::Spanned;
use toml::de::{DeTable, DeValue};

use crate::config::{ConfigError, text_of, toml_error};

pub use listing::PartsReport;
pub use section::{
    AccelSection, BaroSection, GnssSection, Grade, GyroSection, ImuGaps, ImuPart, ImuSection, MagSection, PriceClass,
};

/// The parts of the catalogue, as a file of parts.
const BUILT_IN: &str = include_str!("parts/built_in.toml");

/// What is in a file of parts.
///
/// # Examples
///
/// ```
/// use strapdown_cli::parts::Parts;
///
/// let parts = Parts::built_in()?;
/// let bmi088 = parts.imu.iter().find(|part| part.name == "bmi088").unwrap();
/// assert_eq!(bmi088.gyro.max_rate_hz, Some(2000.0));
/// // Its datasheet doesn't say how stable the bias is.
/// assert!(bmi088.not_stated().contains(&"gyro.bias_instability_deg_h"));
/// # Ok::<(), strapdown_cli::config::ConfigError>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Parts {
    /// The IMUs.
    pub imu: Vec<ImuSection>,
    /// The GNSS receivers.
    pub gnss: Vec<GnssSection>,
    /// The barometers.
    pub baro: Vec<BaroSection>,
    /// The magnetometers.
    pub mag: Vec<MagSection>,
}

impl Parts {
    /// Those that a config can name without a file, the typical IMU of each grade included.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if the file inside this crate can't be used, which a test makes sure that it can.
    pub fn built_in() -> Result<Self, ConfigError> {
        let mut parts = Self::checked(Path::new("built_in.toml"), BUILT_IN)?;
        let grades = ImuModel::ALL.into_iter().filter_map(|model| match model {
            ImuModel::Typical(grade) => Some(grade),
            _ => None,
        });
        parts.imu.extend(grades.map(ImuSection::typical));
        Ok(parts)
    }

    /// Reads the file of parts at `path`.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if the file can't be read or isn't TOML, or if a part has a key that isn't known, a number that can't be
    /// used, or a name that another part has.
    pub fn read(path: &Path) -> Result<Self, ConfigError> {
        Self::from_toml(path, &text_of(path)?)
    }

    /// Reads the `text` of a file of parts. The errors call it `path`.
    ///
    /// # Errors
    ///
    /// The same as [`read`](Self::read), but for the file.
    pub fn from_toml(path: &Path, text: &str) -> Result<Self, ConfigError> {
        let parts = Self::checked(path, text)?;
        let taken = |name: &str| part_error(path, name, "a sensor of the catalogue has this name: choose another");
        let imu = parts.imu.iter().map(|part| &part.name);
        reject_known::<ImuPart>(imu).map_err(taken)?;
        reject_known::<GnssErrors>(parts.gnss.iter().map(|part| &part.name)).map_err(taken)?;
        reject_known::<BaroErrors>(parts.baro.iter().map(|part| &part.name)).map_err(taken)?;
        reject_known::<MagErrors>(parts.mag.iter().map(|part| &part.name)).map_err(taken)?;
        Ok(parts)
    }

    /// The parts in `text`, if all of their numbers can be used and no two of a kind have the same name.
    fn checked(path: &Path, text: &str) -> Result<Self, ConfigError> {
        let parts: Self = toml::from_str(text).map_err(toml_error(path))?;
        Ok(Self {
            imu: check_all(path, parts.imu, |part| &part.name, ImuSection::checked)?,
            gnss: check_all(path, parts.gnss, |part| &part.name, GnssSection::checked)?,
            baro: check_all(path, parts.baro, |part| &part.name, BaroSection::checked)?,
            mag: check_all(path, parts.mag, |part| &part.name, MagSection::checked)?,
        })
    }

    /// Adds the parts of `others` after these.
    pub fn append(&mut self, others: Self) {
        self.imu.extend(others.imu);
        self.gnss.extend(others.gnss);
        self.baro.extend(others.baro);
        self.mag.extend(others.mag);
    }
}

fn part_error(path: &Path, part: &str, problem: impl Into<String>) -> ConfigError {
    ConfigError::Part {
        path: path.to_owned(),
        part: part.to_owned(),
        problem: problem.into(),
    }
}

/// `parts` after `check`, if that finds nothing wrong and their names differ.
fn check_all<S>(
    path: &Path,
    parts: Vec<S>,
    name_of: impl Fn(&S) -> &String,
    check: impl Fn(S) -> Result<S, String>,
) -> Result<Vec<S>, ConfigError> {
    let mut names = BTreeSet::new();
    let mut checked = Vec::with_capacity(parts.len());
    for part in parts {
        let name = name_of(&part).clone();
        if !names.insert(name.clone()) {
            return Err(part_error(path, &name, "another part of its kind has the same name"));
        }
        checked.push(check(part).map_err(|problem| part_error(path, &name, problem))?);
    }
    Ok(checked)
}

/// The first of `names` that the catalogue has, as an error.
fn reject_known<'a, P: NamedPart>(mut names: impl Iterator<Item = &'a String>) -> Result<(), &'a str> {
    names
        .find(|name| P::known(name).is_some())
        .map_or(Ok(()), |name| Err(name))
}

/// A sensor that a config names, either one of the catalogue or one from a file.
pub(crate) trait NamedPart: Sized {
    /// What a file has of it.
    type Section: DeserializeOwned;
    /// What it is, for an error.
    const KIND: &'static str;

    /// The one of the catalogue that has this name.
    fn known(name: &str) -> Option<Self>;
    /// The names in the catalogue.
    fn names() -> Vec<&'static str>;
    /// The one that a file describes. The error says what it lacks.
    fn from_section(section: Self::Section) -> Result<Self, String>;
}

impl NamedPart for ImuPart {
    type Section = ImuSection;
    const KIND: &'static str = "IMU";

    fn known(name: &str) -> Option<Self> {
        ImuModel::from_name(name).map(Self::Model)
    }

    fn names() -> Vec<&'static str> {
        ImuModel::ALL.map(ImuModel::name).to_vec()
    }

    fn from_section(section: ImuSection) -> Result<Self, String> {
        section.checked()?.part()
    }
}

impl NamedPart for GnssErrors {
    type Section = GnssSection;
    const KIND: &'static str = "GNSS receiver";

    fn known(name: &str) -> Option<Self> {
        (name == "zedf9p-rtk").then(Self::zed_f9p_rtk)
    }

    fn names() -> Vec<&'static str> {
        vec!["zedf9p-rtk"]
    }

    fn from_section(section: GnssSection) -> Result<Self, String> {
        section.checked()?.part()
    }
}

impl NamedPart for BaroErrors {
    type Section = BaroSection;
    const KIND: &'static str = "barometer";

    fn known(name: &str) -> Option<Self> {
        (name == "bmp388").then(Self::bmp388)
    }

    fn names() -> Vec<&'static str> {
        vec!["bmp388"]
    }

    fn from_section(section: BaroSection) -> Result<Self, String> {
        section.checked()?.part()
    }
}

impl NamedPart for MagErrors {
    type Section = MagSection;
    const KIND: &'static str = "magnetometer";

    fn known(name: &str) -> Option<Self> {
        (name == "rm3100").then(Self::rm3100)
    }

    fn names() -> Vec<&'static str> {
        vec!["rm3100"]
    }

    fn from_section(section: MagSection) -> Result<Self, String> {
        section.checked()?.part()
    }
}

/// Reads a part: the name of one in the catalogue, or the table that [`with_parts`] has put in the place of another name.
pub(crate) fn part<'de, P: NamedPart, D: Deserializer<'de>>(deserializer: D) -> Result<P, D::Error> {
    struct NameOrTable<P>(PhantomData<P>);

    impl<'de, P: NamedPart> Visitor<'de> for NameOrTable<P> {
        type Value = P;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "the name of a part: the {}", P::KIND)
        }

        fn visit_str<E: serde::de::Error>(self, name: &str) -> Result<P, E> {
            P::known(name).ok_or_else(|| {
                let (kind, known) = (P::KIND, P::names().join("`, `"));
                E::custom(format!(
                    "unknown {kind} `{name}`, expected one of `{known}`, or a part from the file that `parts` names"
                ))
            })
        }

        fn visit_map<A: MapAccess<'de>>(self, table: A) -> Result<P, A::Error> {
            let section = P::Section::deserialize(MapAccessDeserializer::new(table))?;
            P::from_section(section).map_err(serde::de::Error::custom)
        }
    }

    deserializer.deserialize_any(NameOrTable(PhantomData))
}

/// As [`part`], for a key that can be left out.
pub(crate) fn optional_part<'de, P: NamedPart, D: Deserializer<'de>>(deserializer: D) -> Result<Option<P>, D::Error> {
    part(deserializer).map(Some)
}

/// The file that the key `parts` of a config names. `None` if it has none, or if the `text` isn't TOML.
pub(crate) fn parts_file(text: &str) -> Option<PathBuf> {
    let config = DeTable::parse(text).ok()?;
    let file = config.get_ref().get("parts")?.get_ref().as_str()?;
    Some(PathBuf::from(file))
}

/// The config in `text`, with the table of a part from the text of the file `parts` wherever a key has the name of that part.
pub(crate) fn with_parts<'a>(text: &'a str, parts: &'a str) -> Result<Spanned<DeTable<'a>>, toml::de::Error> {
    let mut config = DeTable::parse(text)?;
    let parts = DeTable::parse(parts)?;
    let parts = parts.get_ref();
    if let Some(sensors) = config.get_mut().get_mut("sensors") {
        put_part(sensors, "imu", parts, "imu");
        for sensor in ["gnss", "baro", "mag"] {
            if let Some(section) = table_mut(sensors).and_then(|sensors| sensors.get_mut(sensor)) {
                put_part(section, "model", parts, sensor);
            }
        }
    }
    if let Some(DeValue::Array(estimators)) = config.get_mut().get_mut("estimator").map(Spanned::get_mut) {
        for estimator in estimators.iter_mut() {
            put_part(estimator, "imu", parts, "imu");
        }
    }
    Ok(config)
}

fn table_mut<'t, 'a>(value: &'t mut Spanned<DeValue<'a>>) -> Option<&'t mut DeTable<'a>> {
    match value.get_mut() {
        DeValue::Table(table) => Some(table),
        _ => None,
    }
}

/// Replaces the name that `section` has under `key` by the table of the part of this `kind` that has the name, if there is one.
fn put_part<'a>(section: &mut Spanned<DeValue<'a>>, key: &str, parts: &DeTable<'a>, kind: &str) {
    let Some(value) = table_mut(section).and_then(|section| section.get_mut(key)) else {
        return;
    };
    let of_this_kind = parts.get(kind).and_then(|parts| parts.get_ref().as_array());
    let has_the_name = |part: &&Spanned<DeValue<'a>>| {
        let name = part.get_ref().get("name").and_then(|name| name.get_ref().as_str());
        name.is_some() && name == value.get_ref().as_str()
    };
    if let Some(part) = of_this_kind.and_then(|parts| parts.iter().find(has_the_name)) {
        // The place is that of the name, so that an error about the part shows the line of the config.
        *value = Spanned::new(value.span(), part.get_ref().clone());
    }
}

impl fmt::Display for Grade {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(ImuGrade::from(*self).name())
    }
}
