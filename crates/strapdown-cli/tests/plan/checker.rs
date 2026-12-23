//! A second program that looks at a route, and is simpler than the planner.
//!
//! It walks along the route in steps of a metre. At each, it measures how far it is to every fence, and how high the ground
//! is wherever the vehicle could be, from the hills themselves. It has no grid, and shares nothing with the planner.

use std::f64::consts::TAU;

use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::{AngularVelocity, Velocity};
use strapdown::uom::si::{angular_velocity, velocity};
use strapdown_autopilot::{FixedWing, Multirotor, Vehicle, aerosonde, x500};
use strapdown_cli::config::VehicleKind;

use crate::common::{Fence, Map, Mound, distance, meters};

/// What a vehicle can do on the way, in m and s.
pub(crate) struct Ability {
    /// With the wind from behind.
    ground_speed: f64,
    course_rate: f64,
    /// Up as well as down.
    climb_rate: f64,
}

impl Ability {
    /// That of the vehicle of `map` at this `height`.
    pub(crate) fn new(map: &Map, height: f64) -> Self {
        let height = meters(height);
        let speed = Velocity::new::<velocity::meter_per_second>(map.speed);
        let per_second = |rate: AngularVelocity| rate.get::<angular_velocity::radian_per_second>();
        match map.vehicle {
            VehicleKind::Multirotor => {
                let control = Multirotor::new(&x500::properties(), &x500::response()).unwrap();
                Self {
                    ground_speed: map.speed,
                    course_rate: per_second(control.max_course_rate(speed, height).unwrap()),
                    climb_rate: control.max_climb_rate(speed).get::<velocity::meter_per_second>(),
                }
            }
            VehicleKind::FixedWing => {
                let control = FixedWing::new(&aerosonde::properties(), &aerosonde::response()).unwrap();
                let up = control.max_climb_rate(speed, height).unwrap();
                let down = control.max_descent_rate(speed, height).unwrap();
                Self {
                    ground_speed: map.speed + map.wind,
                    course_rate: per_second(control.max_course_rate(speed, height).unwrap()),
                    climb_rate: up.min(down).get::<velocity::meter_per_second>(),
                }
            }
        }
    }

    /// How far the vehicle can get away from its legs behind a corner, in metres.
    ///
    /// If it turns round with the wind from behind, it ends up two radii beside its leg. And before it turns, it flies
    /// straight on for up to 1.5 s.
    fn swing(&self) -> f64 {
        2.0 * self.ground_speed / self.course_rate + 1.5 * self.ground_speed
    }

    /// The most metres of height for each metre of way.
    pub(crate) fn slope(&self) -> f64 {
        self.climb_rate / self.ground_speed
    }
}

/// How far the vehicle can get away from its legs in the height of the start or the goal, with the clearance on top.
pub(crate) fn room(map: &Map) -> f64 {
    Ability::new(map, map.start[2].max(map.goal[2])).swing() + map.clearance
}

/// What is wrong with a vehicle at `place`, if it can be anywhere within `room` of it.
pub(crate) fn trouble(map: &Map, place: [f64; 3], room: f64) -> Option<String> {
    let [north, east, height] = place;
    let [[south, west], [north_end, east_end]] = map.corners;
    let to_the_edge = [north - south, north_end - north, east - west, east_end - east];
    if to_the_edge.iter().any(|distance| *distance < room) {
        return Some(format!("{place:?} is too close to the edge of the map"));
    }
    let to_the_fences = room_to_the_fences(map, [north, east]);
    if to_the_fences < room {
        return Some(format!("{place:?} has {to_the_fences} m of room to the fences"));
    }
    let ground = highest_ground(&map.hills, [north, east], room);
    (height < ground + map.clearance).then(|| format!("{place:?} is too low above ground of up to {ground} m"))
}

/// How far `place` is from the closest border of a fence. It is below zero in a forbidden area.
pub(crate) fn room_to_the_fences(map: &Map, place: [f64; 2]) -> f64 {
    let room = |fence: &Fence| {
        let (is_inside, to_the_border) = look_at(fence, Vector2::from(place));
        if is_inside == fence.is_keep_in {
            to_the_border
        } else {
            -to_the_border
        }
    };
    map.fences.iter().map(room).fold(f64::INFINITY, f64::min)
}

/// Whether `place` is inside a fence, and how far it is from its border.
fn look_at(fence: &Fence, place: Vector2<f64>) -> (bool, f64) {
    let mut next_corners = fence.corners.clone();
    next_corners.rotate_left(1);
    let (mut turned, mut closest) = (0.0, f64::INFINITY);
    for (begin, end) in fence.corners.iter().zip(next_corners) {
        let (begin, end) = (Vector2::from(*begin) - place, Vector2::from(end) - place);
        // Seen from the place, the side turns by this angle. All of them together make one turn if it is inside.
        turned += begin.perp(&end).atan2(begin.dot(&end));
        let way = end - begin;
        let part = (-begin.dot(&way) / way.norm_squared()).clamp(0.0, 1.0);
        closest = (begin + way * part).norm().min(closest);
    }
    (turned.abs() > TAU / 2.0, closest)
}

/// The highest ground within `room` of a place. A hill gets lower from its top on in all directions, so that is as close
/// to the top as one can get.
pub(crate) fn highest_ground(hills: &[Mound], place: [f64; 2], room: f64) -> f64 {
    let height = |hill: &Mound| {
        let from_top = (distance(&place, &hill.top) - room).max(0.0);
        let part = from_top / (hill.width / 2.0);
        if part < 1.0 {
            hill.height * (1.0 - part * part).powi(2)
        } else {
            0.0
        }
    };
    hills.iter().map(height).fold(0.0, f64::max)
}

/// Checks that `route` leads from the start to the goal, that there is no trouble anywhere on it, and that no leg is too
/// steep, or too short to settle on.
#[track_caller]
pub(crate) fn check(map: &Map, route: &[[f64; 3]]) {
    assert_eq!((route.first(), route.last()), (Some(&map.start), Some(&map.goal)));
    let room = room(map);
    for leg in route.windows(2) {
        let ability = Ability::new(map, leg[0][2].max(leg[1][2]));
        let long = distance(&leg[0], &leg[1]);
        let slope = (leg[1][2] - leg[0][2]).abs() / long;
        // Here and below, a rounding error doesn't count.
        assert!(slope < ability.slope() + 1e-9, "a slope of {slope} in {route:?}");
        let is_long_enough = route.len() == 2 || long >= 2.0 * ability.swing();
        assert!(is_long_enough, "a leg of {long} m in {route:?}");
        let steps = long.ceil();
        for step in (0..).map(f64::from).take_while(|step| *step <= steps) {
            let part = step / steps;
            let place = [0, 1, 2].map(|axis| leg[0][axis] + part * (leg[1][axis] - leg[0][axis]));
            assert_eq!(trouble(map, place, room - 1e-6), None, "{route:?}");
        }
    }
}
