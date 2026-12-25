//! Floor plans: the walls of a building, seen from above.

use std::path::Path;

use serde::Deserialize;
use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::{Angle, Length};
use strapdown::uom::si::{angle, length};
use strapdown::{NavError, PlanarPose};

use crate::error::check_not_negative;
use crate::geometry::Wall;
use crate::{Tag, WorldError, map_image};

/// The walls of a building on one floor, and a good place to start from.
///
/// # Files
///
/// A plan is a TOML file. All numbers are in metres, north and east of a point of your choice. Each entry of `walls` is a
/// line with any number of corners:
///
/// ```
/// use strapdown_world::FloorPlan;
///
/// let plan = FloorPlan::from_toml(
///     r#"
///     name = "a room with a door to the north"
///     start = { north = 1.0, east = 1.5, heading_deg = 90.0 }
///     walls = [
///         [[4.0, 1.0], [4.0, 0.0], [0.0, 0.0], [0.0, 3.0], [4.0, 3.0], [4.0, 2.0]],
///     ]
///     "#,
/// )?;
/// assert_eq!(plan.walls().len(), 5);
/// # Ok::<(), strapdown_world::WorldError>(())
/// ```
///
/// `tags` names the flat square [tags](Tag) on the walls that a [`TagCamera`](crate::TagCamera) knows. `heading_deg` is the
/// way that a tag faces, and `size` its side:
///
/// ```
/// # use strapdown_world::FloorPlan;
/// let plan = FloorPlan::from_toml(
///     r#"
///     walls = [[[0.0, 0.0], [0.0, 5.0]]]
///     tags = [{ north = 0.0, east = 2.0, heading_deg = 0.0, size = 0.2 }]
///     "#,
/// )?;
/// assert_eq!(plan.tags().len(), 1);
/// # Ok::<(), strapdown_world::WorldError>(())
/// ```
///
/// [`load`](Self::load) also reads the maps that ROS tools save, a PGM image with a YAML file beside it.
#[derive(Clone, Debug, PartialEq)]
pub struct FloorPlan {
    name: String,
    start: PlanarPose,
    walls: Vec<Wall>,
    tags: Vec<Tag>,
}

/// A plan as it is in a file.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanFile {
    #[serde(default)]
    name: String,
    #[serde(default)]
    start: StartFile,
    walls: Vec<Vec<[f64; 2]>>,
    #[serde(default)]
    tags: Vec<TagFile>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct StartFile {
    north: f64,
    east: f64,
    #[serde(default)]
    heading_deg: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TagFile {
    north: f64,
    east: f64,
    heading_deg: f64,
    size: f64,
}

impl From<TagFile> for Tag {
    fn from(tag: TagFile) -> Self {
        Self {
            place: pose(tag.north, tag.east, tag.heading_deg),
            size: Length::new::<length::meter>(tag.size),
        }
    }
}

/// A pose from metres and degrees.
fn pose(north: f64, east: f64, heading: f64) -> PlanarPose {
    PlanarPose {
        north: Length::new::<length::meter>(north),
        east: Length::new::<length::meter>(east),
        heading: Angle::new::<angle::degree>(heading),
    }
}

impl FloorPlan {
    /// A plan with these walls. `start` is only a suggestion for whoever puts a robot into it.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if a number is a NaN or an infinity, and [`NavError::Invalid`] if there are no walls.
    pub fn new(name: impl Into<String>, start: PlanarPose, walls: Vec<Wall>) -> Result<Self, NavError> {
        if walls.is_empty() {
            return Err(NavError::Invalid {
                what: "floor plan: no walls",
            });
        }
        let corners = walls
            .iter()
            .flat_map(|wall| [wall.from.x, wall.from.y, wall.to.x, wall.to.y]);
        let numbers = corners.chain([start.north.value, start.east.value, start.heading.value]);
        for number in numbers {
            check_not_negative(number.abs(), "floor plan")?;
        }
        Ok(Self {
            name: name.into(),
            start,
            walls,
            tags: Vec::new(),
        })
    }

    /// The same plan with these tags on its walls, instead of those that it had.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a number of a tag isn't finite, or its size isn't more than
    /// zero.
    pub fn with_tags(mut self, tags: Vec<Tag>) -> Result<Self, NavError> {
        tags.iter().try_for_each(Tag::check)?;
        self.tags = tags;
        Ok(self)
    }

    /// Reads a plan from the text of a TOML file.
    ///
    /// # Errors
    ///
    /// Returns [`WorldError::Toml`] if the text isn't such a plan, and otherwise the errors of [`new`](Self::new).
    pub fn from_toml(text: &str) -> Result<Self, WorldError> {
        let file: PlanFile = toml::from_str(text)?;
        let start = pose(file.start.north, file.start.east, file.start.heading_deg);
        let walls = file.walls.iter().flat_map(|corners| {
            corners.iter().zip(corners.iter().skip(1)).map(|(from, to)| Wall {
                from: Vector2::from(*from),
                to: Vector2::from(*to),
            })
        });
        let plan = Self::new(file.name, start, walls.collect())?;
        Ok(plan.with_tags(file.tags.into_iter().map(Tag::from).collect())?)
    }

    /// Reads a plan from a file: a TOML file, or the YAML file of a map that ROS tools saved (`map_server`, `slam_toolbox`
    /// and others). The image of the map has to be a PGM file.
    ///
    /// In a map, only the taken cells are walls, and not the unknown ones. Its x axis is taken for east and its y axis for
    /// north. The start is the origin of these axes.
    ///
    /// # Errors
    ///
    /// Returns [`WorldError::Read`] if a file can't be read, and otherwise an error that says what is wrong with it.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, WorldError> {
        let path = path.as_ref();
        let text = read_text(path)?;
        let is_map = path.extension().is_some_and(|end| end == "yaml" || end == "yml");
        if !is_map {
            return Self::from_toml(&text);
        }
        let description = map_image::Description::parse(&text)?;
        let image = read(&path.with_file_name(&description.image))?;
        let walls = map_image::Image::parse(&image)?.walls(&description);
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        Ok(Self::new(name, PlanarPose::default(), walls)?)
    }

    /// An office floor of 16 by 11 m: six rooms with doors of 1 m along a corridor, and some furniture. Ten tags
    /// of 20 cm hang in the corridor.
    ///
    /// # Errors
    ///
    /// None, unless the file that comes with this crate is broken.
    pub fn office() -> Result<Self, WorldError> {
        Self::from_toml(include_str!("../plans/office.toml"))
    }

    /// A corridor of 40 m with smooth walls. A lidar in the middle sees the two sides and nothing else, so nobody can tell
    /// from its scans how far the robot has come.
    ///
    /// # Errors
    ///
    /// None, unless the file that comes with this crate is broken.
    pub fn corridor() -> Result<Self, WorldError> {
        Self::from_toml(include_str!("../plans/corridor.toml"))
    }

    /// A corridor that goes round a block and ends where it begins, 44 m in all.
    ///
    /// # Errors
    ///
    /// None, unless the file that comes with this crate is broken.
    pub fn ring() -> Result<Self, WorldError> {
        Self::from_toml(include_str!("../plans/ring.toml"))
    }

    /// What it is called.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// A good place to start from.
    pub const fn start(&self) -> PlanarPose {
        self.start
    }

    /// The walls.
    pub fn walls(&self) -> &[Wall] {
        &self.walls
    }

    /// The tags on the walls.
    pub fn tags(&self) -> &[Tag] {
        &self.tags
    }
}

pub(crate) fn read_text(path: &Path) -> Result<String, WorldError> {
    Ok(String::from_utf8_lossy(&read(path)?).into_owned())
}

fn read(path: &Path) -> Result<Vec<u8>, WorldError> {
    std::fs::read(path).map_err(|source| WorldError::Read {
        path: path.to_owned(),
        source,
    })
}
