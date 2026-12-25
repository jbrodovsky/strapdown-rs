//! People who walk through a room.

use rand_chacha::ChaCha12Rng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::NavError;
use strapdown::nalgebra::{Rotation2, Vector2};
use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::uom::si::length::meter;
use strapdown::uom::si::velocity::meter_per_second;
use strapdown_physics::Seed;

use crate::Wall;
use crate::error::{check_not_negative, check_positive};

/// What the random numbers of the people are for.
const PEOPLE_STREAM: u32 = 104;

/// How much the pace differs from run to run, as a part of it.
const PACE_SPREAD: f64 = 0.1;

/// How near to a place somebody who gives way has to come, in metres.
const THERE: f64 = 0.3;

/// How often somebody who gives way thinks about where to go, in seconds, and how far ahead.
const THINKS_EVERY: f64 = 0.1;
const LOOKS_AHEAD: f64 = 2.5;

/// The same for walls. They don't move, so there is time to turn.
const SEES_WALLS_AHEAD: f64 = 0.8;

/// How long it takes to change the pace, in seconds.
const ANSWERS_WITHIN: f64 = 0.2;

/// The room that somebody leaves between them and anything else, in metres.
const MARGIN: f64 = 0.1;

/// Somebody who walks from place to place. From above, a person is round.
#[derive(Clone, Debug, PartialEq)]
pub struct Person {
    /// How far they reach to each side.
    pub radius: Length,
    /// How fast they walk. In each run, it is typically a tenth more or less, as the seed says.
    pub speed: Velocity,
    /// Where they walk, from one place to the next: north and east in metres. They start at the first. At the last, they
    /// turn around, or begin again if that is the first one too.
    ///
    /// They don't plan a way. So put the next place where one can see it from the last.
    pub places: Vec<Vector2<f64>>,
    /// Whether they walk around the robot, others and what is in their way. If not, they walk straight on, and it is for the
    /// robot to get out of their way.
    pub gives_way: bool,
}

impl Person {
    fn check(&self) -> Result<(), NavError> {
        check_positive(self.radius.value, "person's radius")?;
        check_positive(self.speed.value, "person's speed")?;
        if self.places.is_empty() {
            return Err(NavError::Invalid {
                what: "person: no places to walk to",
            });
        }
        let mut numbers = self.places.iter().flatten();
        numbers.try_for_each(|number| check_not_negative(number.abs(), "person's places"))
    }
}

/// Something round that moves, in metres and metres per second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Disc {
    pub(crate) position: Vector2<f64>,
    pub(crate) velocity: Vector2<f64>,
    pub(crate) radius: f64,
}

impl Disc {
    /// How far a beam goes from `origin` along the unit vector `direction` before it meets this. Zero from within.
    pub(crate) fn distance_along(&self, origin: Vector2<f64>, direction: Vector2<f64>) -> Option<f64> {
        let to_middle = self.position - origin;
        let nearest = to_middle.dot(&direction);
        let aside_squared = to_middle.norm_squared() - nearest * nearest;
        let half_squared = self.radius * self.radius - aside_squared;
        let distance = nearest - half_squared.max(0.0).sqrt();
        let is_within = to_middle.norm() <= self.radius;
        if is_within {
            Some(0.0)
        } else {
            (half_squared >= 0.0 && distance >= 0.0).then_some(distance)
        }
    }

    /// When the two touch if both go on like this, in seconds. `None` if they do but are moving apart.
    fn meets(&self, other: &Self) -> Option<f64> {
        let velocity = self.velocity - other.velocity;
        let speed = velocity.norm();
        let grown = Self {
            radius: self.radius + other.radius,
            ..*other
        };
        let to_other = other.position - self.position;
        if to_other.norm() <= grown.radius {
            (to_other.dot(&velocity) >= 0.0).then_some(0.0)
        } else if speed > 0.0 {
            grown
                .distance_along(self.position, velocity / speed)
                .map(|distance| distance / speed)
        } else {
            None
        }
    }
}

/// A person on their way.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Walker {
    pub(crate) disc: Disc,
    pace: f64,
    /// Where they walk, there and back if need be. They go through it again and again.
    round: Vec<Vector2<f64>>,
    /// Which of these is next.
    next: usize,
    gives_way: bool,
    /// How they would like to move, and how long that holds.
    wish: Vector2<f64>,
    holds_for: f64,
}

/// The people, each with a pace of their own that the seed gives.
pub(crate) fn walkers(people: &[Person], seed: Seed) -> Result<Vec<Walker>, NavError> {
    let mut rng = seed.generator(PEOPLE_STREAM);
    people.iter().map(|person| Walker::new(person, &mut rng)).collect()
}

impl Walker {
    fn new(person: &Person, rng: &mut ChaCha12Rng) -> Result<Self, NavError> {
        person.check()?;
        let normal: f64 = StandardNormal.sample(rng);
        let mut round = person.places.clone();
        if round.first() == round.last() {
            round.pop();
            if round.is_empty() {
                round.clone_from(&person.places);
            }
        } else {
            let back = person.places.iter().rev().skip(1);
            round.extend(back.take(person.places.len().saturating_sub(2)));
        }
        Ok(Self {
            disc: Disc {
                position: round.first().copied().unwrap_or_default(),
                velocity: Vector2::zeros(),
                radius: person.radius.get::<meter>(),
            },
            pace: person.speed.get::<meter_per_second>() * normal.clamp(-3.0, 3.0).mul_add(PACE_SPREAD, 1.0),
            next: 0,
            round,
            gives_way: person.gives_way,
            wish: Vector2::zeros(),
            holds_for: 0.0,
        })
    }

    fn goal(&self) -> Vector2<f64> {
        self.round.get(self.next).copied().unwrap_or(self.disc.position)
    }

    const fn turn_to_next(&mut self) {
        self.next = self.next.saturating_add(1);
        if self.next >= self.round.len() {
            self.next = 0;
        }
    }

    /// Walks on for `seconds`. `others` are the robot and everybody else.
    pub(crate) fn step(&mut self, seconds: f64, walls: &[Wall], others: &[Disc]) {
        if self.gives_way {
            self.walk_around(seconds, walls, others);
        } else {
            self.walk_straight(seconds);
        }
    }

    fn walk_straight(&mut self, seconds: f64) {
        let mut left = self.pace * seconds;
        let from = self.disc.position;
        // Every place at most once, for a walk that goes nowhere.
        for _ in 0..self.round.len() {
            let way = self.goal() - self.disc.position;
            let distance = way.norm();
            if distance > left {
                self.disc.position += way * (left / distance);
                break;
            }
            self.disc.position = self.goal();
            left -= distance;
            self.turn_to_next();
        }
        self.disc.velocity = (self.disc.position - from) / seconds;
    }

    fn walk_around(&mut self, seconds: f64, walls: &[Wall], others: &[Disc]) {
        if (self.goal() - self.disc.position).norm() < THERE {
            self.turn_to_next();
        }
        self.holds_for -= seconds;
        if self.holds_for <= 0.0 {
            self.wish = self.choose(walls, others);
            self.holds_for = THINKS_EVERY;
        }
        let share = 1.0 - libm::exp(-seconds / ANSWERS_WITHIN);
        self.disc.velocity += (self.wish - self.disc.velocity) * share;
        let next = self.disc.position + self.disc.velocity * seconds;
        // Nobody walks into anything, but they may walk away from what they are too near to.
        let room = |position: Vector2<f64>| {
            let to_others = others
                .iter()
                .map(|other| (other.position - position).norm() - other.radius);
            to_others.fold(distance_to(walls, position), f64::min)
        };
        if room(next) >= self.disc.radius || room(next) >= room(self.disc.position) {
            self.disc.position = next;
        } else {
            self.disc.velocity = Vector2::zeros();
        }
    }

    /// The best of some velocities: it goes towards the goal, and touches nothing soon.
    fn choose(&self, walls: &[Wall], others: &[Disc]) -> Vector2<f64> {
        let way = self.goal() - self.disc.position;
        let distance = way.norm();
        if distance <= 0.0 {
            return Vector2::zeros();
        }
        let straight = way * (self.pace / distance);
        let turns = (-6_i32..=6).map(|part| f64::from(part) * std::f64::consts::PI / 12.0);
        let choices = turns.flat_map(|turn| [1.0, 0.5].map(|part| (turn, part)));
        // To stand still costs as much as to turn away altogether.
        let start = (self.cost(Vector2::zeros(), walls, others) + 2.5, Vector2::zeros());
        let (_, best) = choices.fold(start, |best, (turn, part)| {
            let velocity = Rotation2::new(turn) * straight * part;
            // Who has begun to walk past something on one side doesn't change their mind for little.
            let change = (velocity - self.disc.velocity).norm() / self.pace;
            let cost = self.cost(velocity, walls, others) + turn.abs() + (1.0 - part) + change / 2.0;
            if cost < best.0 { (cost, velocity) } else { best }
        });
        best
    }

    /// What it costs to touch something with this velocity: the more, the sooner. To come nearer than the margin costs less, so
    /// that a narrow way is still one.
    fn cost(&self, velocity: Vector2<f64>, walls: &[Wall], others: &[Disc]) -> f64 {
        let soonness = |time: f64| (1.0 - time / LOOKS_AHEAD).max(0.0);
        let soonest = |margin: f64| {
            let grown = Disc {
                velocity,
                radius: self.disc.radius + margin,
                ..self.disc
            };
            let times = others.iter().filter_map(|other| grown.meets(other));
            times.fold(LOOKS_AHEAD, f64::min)
        };
        let walks_into_wall = [0.25, 0.5, 1.0].into_iter().find(|part| {
            let there = self.disc.position + velocity * (part * SEES_WALLS_AHEAD);
            velocity.norm() > 0.0 && distance_to(walls, there) < self.disc.radius
        });
        let wall = walks_into_wall.map_or(0.0, |part| 1.25 - part);
        6.0 * (soonness(soonest(0.0)) + wall) + soonness(soonest(MARGIN))
    }
}

/// How far the nearest wall is.
pub(crate) fn distance_to(walls: &[Wall], point: Vector2<f64>) -> f64 {
    walls
        .iter()
        .map(|wall| (wall.nearest(point) - point).norm())
        .fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use super::Disc;
    use strapdown::nalgebra::Vector2;

    #[test]
    fn a_beam_meets_the_near_side_of_a_disc() {
        let disc = Disc {
            position: Vector2::new(3.0, 0.0),
            velocity: Vector2::zeros(),
            radius: 0.5,
        };
        let cast = |north, east, direction| disc.distance_along(Vector2::new(north, east), direction);
        assert_eq!(cast(0.0, 0.0, Vector2::x()), Some(2.5));
        // 0.3 m aside, where the disc is 0.4 m deep.
        assert!((cast(0.0, 0.3, Vector2::x()).unwrap() - 2.6).abs() < 1e-12);
        assert_eq!(cast(0.0, 0.6, Vector2::x()), None);
        assert_eq!(cast(0.0, 0.0, -Vector2::x()), None);
        assert_eq!(cast(3.2, 0.0, Vector2::y()), Some(0.0));
    }
}
