//! A room with people in it, from a file.

use std::path::Path;

use serde::Deserialize;
use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::uom::si::{length, velocity};
use strapdown_physics::Seed;

use crate::plan::read_text;
use crate::{FloorPlan, Person, Scene, WorldError};

/// A floor plan and who walks there.
///
/// # Files
///
/// A scenario is a TOML file. `plan` is one of the plans of this crate (`office`, `corridor` or `ring`), or the path of a file
/// that [`FloorPlan::load`] reads, from where the scenario is. The rest is in metres and metres per second:
///
/// ```
/// use strapdown_physics::Seed;
/// use strapdown_world::Scenario;
///
/// let scenario = Scenario::from_toml(
///     r#"
///     plan = "corridor"
///
///     ## Walks up and down, and gives way to nobody.
///     [[people]]
///     places = [[5.0, 0.6], [30.0, 0.6]]
///
///     ## Walks around the robot.
///     [[people]]
///     places = [[30.0, 1.4], [5.0, 1.4]]
///     gives_way = true
///     speed = 0.8
///     radius = 0.3
///     "#,
/// )?;
/// let scene = scenario.scene(Seed::single(1))?;
/// assert_eq!(scene.people().count(), 2);
/// # Ok::<(), strapdown_world::WorldError>(())
/// ```
///
/// Without a `speed` and a `radius`, a person walks at 1 m/s and has a radius of 0.25 m.
#[derive(Clone, Debug, PartialEq)]
pub struct Scenario {
    /// The building.
    pub plan: FloorPlan,
    /// Who walks there.
    pub people: Vec<Person>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScenarioFile {
    plan: String,
    #[serde(default)]
    people: Vec<PersonFile>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PersonFile {
    places: Vec<[f64; 2]>,
    #[serde(default)]
    gives_way: bool,
    #[serde(default = "usual_speed")]
    speed: f64,
    #[serde(default = "usual_radius")]
    radius: f64,
}

const fn usual_speed() -> f64 {
    1.0
}

const fn usual_radius() -> f64 {
    0.25
}

impl From<PersonFile> for Person {
    fn from(person: PersonFile) -> Self {
        Self {
            radius: Length::new::<length::meter>(person.radius),
            speed: Velocity::new::<velocity::meter_per_second>(person.speed),
            places: person.places.into_iter().map(Vector2::from).collect(),
            gives_way: person.gives_way,
        }
    }
}

impl Scenario {
    /// Reads a scenario from the text of a TOML file. The path of a plan is from the working directory.
    ///
    /// # Errors
    ///
    /// Returns [`WorldError::Toml`] if the text isn't a scenario, and otherwise the errors of [`FloorPlan::load`].
    pub fn from_toml(text: &str) -> Result<Self, WorldError> {
        Self::parse(text, Path::new(""))
    }

    /// Reads a scenario from a TOML file.
    ///
    /// # Errors
    ///
    /// Returns [`WorldError::Read`] if the file can't be read, and otherwise the errors of [`from_toml`](Self::from_toml).
    pub fn load(path: impl AsRef<Path>) -> Result<Self, WorldError> {
        let path = path.as_ref();
        Self::parse(&read_text(path)?, path.parent().unwrap_or_else(|| Path::new("")))
    }

    fn parse(text: &str, folder: &Path) -> Result<Self, WorldError> {
        let file: ScenarioFile = toml::from_str(text)?;
        let plan = match file.plan.as_str() {
            "office" => FloorPlan::office()?,
            "corridor" => FloorPlan::corridor()?,
            "ring" => FloorPlan::ring()?,
            path => FloorPlan::load(folder.join(path))?,
        };
        Ok(Self {
            plan,
            people: file.people.into_iter().map(Person::from).collect(),
        })
    }

    /// The scene at the start of the run that `seed` names. The same seed gives the same run.
    ///
    /// # Errors
    ///
    /// The errors of [`Scene::with_people`].
    pub fn scene(&self, seed: Seed) -> Result<Scene, WorldError> {
        Ok(Scene::with_people(self.plan.clone(), &self.people, seed)?)
    }
}
