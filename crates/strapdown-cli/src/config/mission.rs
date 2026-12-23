//! A mission file: what a vehicle is to do on a flight, and where it may be.

use std::fmt;
use std::path::Path;

use serde::{Deserialize, Deserializer};
use strapdown::uom::si::f64::{Length, Time};
use strapdown::uom::si::{length, time};
use strapdown_autopilot::{Geofence, GeofenceError, Mission, MissionError, MissionItem, Place};

use super::ConfigError;
use super::sections::{numbered_sections, part_section};

/// A mission as a file has it: its items, and the fences around it.
///
/// All places and heights are from the start, which is where the vehicle stands when it is armed. Both vehicles can fly
/// the same file, and `strapdown plan` writes one. Its text as TOML is what [`Display`](fmt::Display) prints.
///
/// # Examples
///
/// ```
/// use strapdown_cli::config::MissionConfig;
///
/// let file = r#"
///     [[item]]
///     kind = "take-off"
///     height_m = 60
///
///     [[item]]
///     kind = "waypoint"
///     north_m = 800
///     east_m = 300
///     height_m = 100
///
///     [[item]]
///     kind = "loiter"
///     seconds = 60
///     radius_m = 200
///
///     [[item]]
///     kind = "return"
///
///     [[item]]
///     kind = "land"
///
///     [[fence]]
///     kind = "keep-in"
///     corners_m = [[-1500, -1500], [2500, -1500], [2500, 1500], [-1500, 1500]]
/// "#;
/// let config: MissionConfig = toml::from_str(file)?;
/// assert_eq!(config.mission()?.items().len(), 5);
/// assert_eq!(config.geofences()?.len(), 1);
/// assert_eq!(toml::from_str::<MissionConfig>(&config.to_string())?, config);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MissionConfig {
    /// What to do, one after the other. The rules are those of [`Mission`].
    #[serde(default, deserialize_with = "item_sections")]
    pub item: Vec<ItemConfig>,
    /// Where the vehicle may be. There can be none.
    #[serde(default, deserialize_with = "fence_sections")]
    pub fence: Vec<FenceConfig>,
}

/// One part of a mission, as [`MissionItem`] describes it. In a file, `kind` says which.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(remote = "Self", rename_all = "kebab-case", deny_unknown_fields)]
pub enum ItemConfig {
    /// Take off.
    TakeOff {
        /// How high to climb.
        height_m: f64,
    },
    /// Fly straight to a place.
    Waypoint {
        /// How far north it is.
        north_m: f64,
        /// How far east it is.
        east_m: f64,
        /// How high it is.
        height_m: f64,
    },
    /// Stay at the last place.
    Loiter {
        /// For how long.
        seconds: f64,
        /// The radius of the circle that a fixed-wing flies.
        radius_m: f64,
    },
    /// Fly back to the start along the waypoints. It has no keys, and the braces are what refuses any.
    Return {},
    /// Land at the last place. It has no keys either.
    Land {},
}

impl<'de> Deserialize<'de> for ItemConfig {
    fn deserialize<D: Deserializer<'de>>(section: D) -> Result<Self, D::Error> {
        part_section(section, Self::deserialize)
    }
}

/// A [`Geofence`].
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FenceConfig {
    /// On which side of it the vehicle has to be.
    pub kind: FenceKind,
    /// Its corners, one after the other: how far north each one is, and how far east.
    pub corners_m: Vec<[f64; 2]>,
}

/// On which side of a fence the vehicle has to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FenceKind {
    /// Inside.
    KeepIn,
    /// Outside.
    KeepOut,
}

/// A fence of a file that can't be one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("`[[fence]]` number {number}: {cause}")]
pub struct FenceError {
    /// Which one, counted from 1.
    pub number: usize,
    /// What is wrong with it.
    pub cause: GeofenceError,
}

fn item_sections<'de, D: Deserializer<'de>>(sections: D) -> Result<Vec<ItemConfig>, D::Error> {
    numbered_sections(sections, "item")
}

pub(super) fn fence_sections<'de, D: Deserializer<'de>>(sections: D) -> Result<Vec<FenceConfig>, D::Error> {
    numbered_sections(sections, "fence")
}

impl MissionConfig {
    /// Reads the mission file at `path`.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if the file cannot be read, is not TOML, lacks a key, or has a key or a part that is not
    /// known. [`mission`](Self::mission) and [`geofences`](Self::geofences) check the values.
    pub fn read(path: &Path) -> Result<Self, ConfigError> {
        super::read_file(path)
    }

    /// The mission, for a [`Commander`](strapdown_autopilot::Commander).
    ///
    /// # Errors
    ///
    /// Returns a [`MissionError`] with the first item that can't be, and why.
    pub fn mission(&self) -> Result<Mission, MissionError> {
        let items: Vec<_> = self.item.iter().map(MissionItem::from).collect();
        Mission::new(&items)
    }

    /// The fences, in their order.
    ///
    /// # Errors
    ///
    /// Returns a [`FenceError`] with the first fence that can't be, and why.
    pub fn geofences(&self) -> Result<Vec<Geofence>, FenceError> {
        geofences(&self.fence)
    }
}

/// The fences that `configs` describe.
pub(crate) fn geofences(configs: &[FenceConfig]) -> Result<Vec<Geofence>, FenceError> {
    let fence = |(number, config): (usize, &FenceConfig)| {
        let corners: Vec<_> = config.corners_m.iter().map(|corner| place(*corner)).collect();
        let fence = match config.kind {
            FenceKind::KeepIn => Geofence::keep_in(&corners),
            FenceKind::KeepOut => Geofence::keep_out(&corners),
        };
        fence.map_err(|cause| FenceError { number, cause })
    };
    (1..).zip(configs).map(fence).collect()
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// The place so many metres to the north and to the east.
fn place([north, east]: [f64; 2]) -> Place {
    Place {
        north: meters(north),
        east: meters(east),
    }
}

impl From<&ItemConfig> for MissionItem {
    fn from(item: &ItemConfig) -> Self {
        match *item {
            ItemConfig::TakeOff { height_m } => Self::TakeOff {
                height: meters(height_m),
            },
            ItemConfig::Waypoint {
                north_m,
                east_m,
                height_m,
            } => Self::Waypoint {
                north: meters(north_m),
                east: meters(east_m),
                height: meters(height_m),
            },
            ItemConfig::Loiter { seconds, radius_m } => Self::Loiter {
                duration: Time::new::<time::second>(seconds),
                radius: meters(radius_m),
            },
            ItemConfig::Return {} => Self::Return,
            ItemConfig::Land {} => Self::Land,
        }
    }
}

/// The text of a mission file, from which the same mission can be read, bit for bit.
impl fmt::Display for MissionConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut is_first = true;
        let mut section = |f: &mut fmt::Formatter<'_>, name: &str| {
            let gap = if is_first { "" } else { "\n" };
            is_first = false;
            writeln!(f, "{gap}[[{name}]]")
        };
        for item in &self.item {
            section(f, "item")?;
            item.fmt(f)?;
        }
        for fence in &self.fence {
            section(f, "fence")?;
            fence.fmt(f)?;
        }
        Ok(())
    }
}

/// Its keys, one in each line.
impl fmt::Display for ItemConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (kind, keys): (_, &[(&str, f64)]) = match *self {
            Self::TakeOff { height_m } => ("take-off", &[("height_m", height_m)]),
            Self::Waypoint {
                north_m,
                east_m,
                height_m,
            } => (
                "waypoint",
                &[("north_m", north_m), ("east_m", east_m), ("height_m", height_m)],
            ),
            Self::Loiter { seconds, radius_m } => ("loiter", &[("seconds", seconds), ("radius_m", radius_m)]),
            Self::Return {} => ("return", &[]),
            Self::Land {} => ("land", &[]),
        };
        writeln!(f, "kind = \"{kind}\"")?;
        keys.iter()
            .try_for_each(|(key, number)| writeln!(f, "{key} = {number:?}"))
    }
}

/// Its keys, one in each line.
impl fmt::Display for FenceConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.kind {
            FenceKind::KeepIn => "keep-in",
            FenceKind::KeepOut => "keep-out",
        };
        writeln!(f, "kind = \"{kind}\"")?;
        writeln!(f, "corners_m = {:?}", self.corners_m)
    }
}

#[cfg(test)]
mod tests {
    use super::{FenceConfig, FenceKind, ItemConfig, MissionConfig};

    fn read(text: &str) -> Result<MissionConfig, String> {
        toml::from_str(text).map_err(|error| error.to_string())
    }

    #[test]
    fn what_is_written_reads_back_bit_for_bit() {
        let config = MissionConfig {
            item: vec![
                ItemConfig::TakeOff { height_m: 60.0 },
                ItemConfig::Waypoint {
                    north_m: 0.1 + 0.2,
                    east_m: -1.0 / 3.0,
                    height_m: 1e-20,
                },
                ItemConfig::Loiter {
                    seconds: 1e300,
                    radius_m: f64::MIN_POSITIVE,
                },
                ItemConfig::Return {},
                ItemConfig::Land {},
            ],
            fence: vec![FenceConfig {
                kind: FenceKind::KeepOut,
                corners_m: vec![[0.0, 1.5], [-2.0, 1e-9], [3.0, 7.0]],
            }],
        };
        assert_eq!(read(&config.to_string()), Ok(config));
        assert_eq!(read(""), Ok(MissionConfig::default()));
    }

    #[test]
    fn an_error_says_which_section_is_wrong() {
        for (text, parts) in [
            (
                "[[item]]\nkind = \"land\"\n[[item]]\nkind = \"waypoint\"\nnorth_m = 1",
                ["`[[item]]` number 2", "east_m"],
            ),
            ("[[item]]\nkind = \"land\"\nheight_m = 1", ["number 1", "height_m"]),
            ("[[item]]\nkind = \"hover\"", ["number 1", "hover"]),
            ("[item]\nkind = \"land\"", ["[[item]]", "two brackets"]),
            (
                "[[fence]]\nkind = \"keep-off\"\ncorners_m = []",
                ["`[[fence]]` number 1", "keep-off"],
            ),
            ("[[leg]]\nkind = \"line\"", ["leg", "unknown"]),
        ] {
            let message = read(text).unwrap_err();
            for part in parts {
                assert!(message.contains(part), "no {part:?} in: {message}");
            }
        }
    }

    #[test]
    fn the_numbers_are_checked_when_they_are_used() {
        let config = read(
            "[[item]]\nkind = \"take-off\"\nheight_m = -5\n[[item]]\nkind = \"land\"\n\
             [[fence]]\nkind = \"keep-in\"\ncorners_m = [[0, 0], [1, 1]]",
        )
        .unwrap();
        assert!(config.mission().unwrap_err().to_string().contains("item 1"));
        let message = config.geofences().unwrap_err().to_string();
        assert_eq!(message, "`[[fence]]` number 1: it has fewer than 3 corners");
    }
}
