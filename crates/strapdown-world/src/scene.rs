//! What is around a robot right now.

use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::Length;
use strapdown::uom::si::length::meter;
use strapdown::{NavError, PlanarPose};

use crate::FloorPlan;
use crate::error::check_positive;
use crate::geometry::Place;

/// The outline of a robot on the floor. Both are around the point that its [`PlanarPose`] describes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Footprint {
    /// A round robot.
    Circle {
        /// Its radius.
        radius: Length,
    },
    /// A robot with four corners.
    Rectangle {
        /// How far it reaches ahead.
        front: Length,
        /// How far it reaches back.
        back: Length,
        /// Half of its width.
        half_width: Length,
    },
}

impl Footprint {
    fn check(&self) -> Result<(), NavError> {
        let lengths = match self {
            Self::Circle { radius } => [*radius; 3],
            Self::Rectangle {
                front,
                back,
                half_width,
            } => [*front, *back, *half_width],
        };
        lengths
            .iter()
            .try_for_each(|length| check_positive(length.get::<meter>(), "footprint"))
    }
}

/// The room that a robot is in. The robot's sensors look at it, and it says when the robot touches something.
///
/// # Examples
///
/// ```
/// use strapdown::PlanarPose;
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
/// use strapdown_world::{FloorPlan, Footprint, Scene};
///
/// let metres = Length::new::<length::meter>;
/// let scene = Scene::new(FloorPlan::corridor()?);
/// let robot = Footprint::Circle { radius: metres(0.2) };
///
/// // The corridor runs to the north, and is 2 m wide.
/// let mut pose = PlanarPose { north: metres(20.0), east: metres(1.0), heading: Angle::default() };
/// let to_the_right = scene.distance(&pose, Angle::new::<angle::degree>(90.0), metres(12.0)).unwrap();
/// assert!((to_the_right - metres(1.0)).get::<length::meter>().abs() < 1e-9);
/// assert!(!scene.is_touched_by(&robot, &pose)?);
/// pose.east = metres(1.85);
/// assert!(scene.is_touched_by(&robot, &pose)?);
/// # Ok::<(), strapdown_world::WorldError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    plan: FloorPlan,
}

impl Scene {
    /// This building, with nobody in it.
    pub const fn new(plan: FloorPlan) -> Self {
        Self { plan }
    }

    /// The building.
    pub const fn plan(&self) -> &FloorPlan {
        &self.plan
    }

    /// How far it is from `pose` to the next thing in a direction, given from the forward axis towards the right. `None` if
    /// there is nothing within `reach`.
    pub fn distance(
        &self,
        pose: &PlanarPose,
        direction: strapdown::uom::si::f64::Angle,
        reach: Length,
    ) -> Option<Length> {
        let place = Place::new(pose);
        let direction = crate::geometry::towards(place.heading + direction.value);
        self.cast(place.position, direction, reach.get::<meter>())
            .map(Length::new::<meter>)
    }

    /// The same in metres, along a unit vector.
    pub(crate) fn cast(&self, origin: Vector2<f64>, direction: Vector2<f64>, reach: f64) -> Option<f64> {
        let walls = self.plan.walls().iter();
        let nearest = walls
            .filter_map(|wall| wall.distance_along(origin, direction))
            .fold(f64::INFINITY, f64::min);
        (nearest <= reach).then_some(nearest)
    }

    /// How far it is from this pose to the nearest thing, in any direction. A plan always has walls, so there is one.
    pub fn clearance(&self, pose: &PlanarPose) -> Length {
        let position = Place::new(pose).position;
        let walls = self.plan.walls().iter();
        let nearest = walls
            .map(|wall| (wall.nearest(position) - position).norm())
            .fold(f64::INFINITY, f64::min);
        Length::new::<meter>(nearest)
    }

    /// Whether a robot with this outline touches something at `pose`. Its sensors and its motion don't change by that:
    /// whoever simulates it decides what a touch means.
    ///
    /// **It only looks at this moment.** So ask often enough that the robot can't jump through a wall, such as every 10 ms.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a number of the pose isn't finite, or one of the outline
    /// isn't more than zero.
    pub fn is_touched_by(&self, robot: &Footprint, pose: &PlanarPose) -> Result<bool, NavError> {
        robot.check()?;
        let place = Place::new(pose);
        if !place.is_finite() {
            return Err(NavError::NonFinite { what: "robot pose" });
        }
        Ok(match robot {
            Footprint::Circle { radius } => self.clearance(pose) <= *radius,
            Footprint::Rectangle {
                front,
                back,
                half_width,
            } => {
                let side = half_width.get::<meter>();
                let low = Vector2::new(-back.get::<meter>(), -side);
                let high = Vector2::new(front.get::<meter>(), side);
                let mut walls = self.plan.walls().iter();
                walls.any(|wall| wall.seen_from(&place).reaches_into(low, high))
            }
        })
    }
}
