//! What is around a robot right now.

use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::Length;
use strapdown::uom::si::length::meter;
use strapdown::{Micros, NavError, PlanarPose};
use strapdown_physics::Seed;

use crate::error::check_positive;
use crate::geometry::Place;
use crate::people::{Disc, Walker, distance_to, walkers};
use crate::{FloorPlan, Person};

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

    /// The radius of the circle around the robot's point that has all of it, in metres.
    fn reach(&self) -> f64 {
        match self {
            Self::Circle { radius } => radius.get::<meter>(),
            Self::Rectangle {
                front,
                back,
                half_width,
            } => front.max(*back).get::<meter>().hypot(half_width.get::<meter>()),
        }
    }

    /// Whether a robot at `place` with this outline touches something round.
    fn touches(&self, place: &Place, disc: &Disc) -> bool {
        let middle = place.to_body(disc.position);
        let outside = match self {
            Self::Circle { radius } => (middle.norm() - radius.get::<meter>()).max(0.0),
            Self::Rectangle {
                front,
                back,
                half_width,
            } => {
                let (front, back, side) = (front.get::<meter>(), back.get::<meter>(), half_width.get::<meter>());
                let nearest = Vector2::new(middle.x.clamp(-back, front), middle.y.clamp(-side, side));
                (middle - nearest).norm()
            }
        };
        outside <= disc.radius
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
    walkers: Vec<Walker>,
    /// Where the robot was at the last step.
    robot: Option<Vector2<f64>>,
}

impl Scene {
    /// This building, with nobody in it.
    pub const fn new(plan: FloorPlan) -> Self {
        Self {
            plan,
            walkers: Vec::new(),
            robot: None,
        }
    }

    /// This building with these people, each at the first of their places. The same seed gives the same run.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if somebody has no places, or a number can't be used.
    pub fn with_people(plan: FloorPlan, people: &[Person], seed: Seed) -> Result<Self, NavError> {
        Ok(Self {
            walkers: walkers(people, seed)?,
            ..Self::new(plan)
        })
    }

    /// Lets everybody walk on for `dt`. The robot is at `pose` by now and has this outline, so that those who give way can
    /// walk around it.
    ///
    /// Call it after each step of the simulation, such as every 10 ms. A call without anybody in the building costs nothing.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if `dt` is zero, a number of the pose isn't finite, or one of
    /// the outline isn't more than zero. Nobody has moved then.
    pub fn step(&mut self, dt: Micros, robot: &Footprint, pose: &PlanarPose) -> Result<(), NavError> {
        robot.check()?;
        let place = Place::new(pose);
        if !place.is_finite() {
            return Err(NavError::NonFinite { what: "robot pose" });
        }
        let seconds = dt.as_seconds();
        check_positive(seconds, "time to walk for")?;
        let before = self.robot.replace(place.position).unwrap_or(place.position);
        let robot = Disc {
            position: place.position,
            velocity: (place.position - before) / seconds,
            radius: robot.reach(),
        };
        // Everybody goes by where the others were at the start of the step, so the order doesn't matter.
        let discs: Vec<_> = self.walkers.iter().map(|walker| walker.disc).collect();
        for (number, walker) in self.walkers.iter_mut().enumerate() {
            let everybody_else = discs.iter().enumerate().filter(|(other, _)| *other != number);
            let others: Vec<_> = everybody_else.map(|(_, disc)| *disc).chain([robot]).collect();
            walker.step(seconds, self.plan.walls(), &others);
        }
        Ok(())
    }

    /// Where everybody is, north and east in metres, and their radius. They are in the order in which they were given.
    pub fn people(&self) -> impl Iterator<Item = (Vector2<f64>, Length)> {
        let discs = self.walkers.iter().map(|walker| walker.disc);
        discs.map(|disc| (disc.position, Length::new::<meter>(disc.radius)))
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
        let people = self.walkers.iter();
        let nearest = walls
            .filter_map(|wall| wall.distance_along(origin, direction))
            .chain(people.filter_map(|walker| walker.disc.distance_along(origin, direction)))
            .fold(f64::INFINITY, f64::min);
        (nearest <= reach).then_some(nearest)
    }

    /// How far it is from this pose to the nearest thing, in any direction: a wall or somebody. A plan
    /// always has walls, so there is one.
    pub fn clearance(&self, pose: &PlanarPose) -> Length {
        let position = Place::new(pose).position;
        let people = self.walkers.iter().map(|walker| walker.disc);
        let nearest = people
            .map(|disc| ((disc.position - position).norm() - disc.radius).max(0.0))
            .fold(distance_to(self.plan.walls(), position), f64::min);
        Length::new::<meter>(nearest)
    }

    /// Who a robot with this outline touches at `pose`, by their number in [`people`](Self::people). If several, the first.
    ///
    /// # Errors
    ///
    /// Those of [`is_touched_by`](Self::is_touched_by).
    pub fn person_touched_by(&self, robot: &Footprint, pose: &PlanarPose) -> Result<Option<usize>, NavError> {
        robot.check()?;
        let place = Place::new(pose);
        if !place.is_finite() {
            return Err(NavError::NonFinite { what: "robot pose" });
        }
        Ok(self
            .walkers
            .iter()
            .position(|walker| robot.touches(&place, &walker.disc)))
    }

    /// Whether a robot with this outline touches a wall or somebody at `pose`. Its sensors and its motion don't change by that:
    /// whoever simulates it decides what a touch means.
    ///
    /// **It only looks at this moment.** So ask often enough that the robot can't jump through a wall, such as every 10 ms.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a number of the pose isn't finite, or one of the outline
    /// isn't more than zero.
    pub fn is_touched_by(&self, robot: &Footprint, pose: &PlanarPose) -> Result<bool, NavError> {
        if self.person_touched_by(robot, pose)?.is_some() {
            return Ok(true);
        }
        let place = Place::new(pose);
        Ok(match robot {
            Footprint::Circle { radius } => distance_to(self.plan.walls(), place.position) <= radius.get::<meter>(),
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
