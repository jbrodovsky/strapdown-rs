//! Requests for which there is no route, and what the message says.

use strapdown::uom::si::f64::Velocity;
use strapdown::uom::si::velocity;
use strapdown_cli::config::VehicleKind;
use strapdown_cli::plan::plan_route;

use crate::common::{Fence, Map, Mound, rectangle};

const X500: VehicleKind = VehicleKind::Multirotor;
const AEROSONDE: VehicleKind = VehicleKind::FixedWing;

/// Checks that there is no route on `map`, and that the message has these `parts`.
#[track_caller]
fn refused(map: &Map, parts: &[&str]) {
    let message = map.plan().unwrap_err().to_string();
    println!("{message}");
    for part in parts {
        assert!(message.contains(part), "no {part:?} in: {message}");
    }
}

/// Checks the same with the start and the goal at `place`, one after the other.
#[track_caller]
fn both_refused(map: &Map, place: [f64; 3], parts: &[&str]) {
    let mut at_start = map.clone();
    at_start.start = place;
    refused(&at_start, &[&["the start"], parts].concat());
    let mut at_goal = map.clone();
    at_goal.goal = place;
    refused(&at_goal, &[&["the goal"], parts].concat());
}

#[test]
fn an_end_in_a_forbidden_area() {
    let mut map = Map::empty(X500);
    map.fences = vec![
        Fence::keep_in(&rectangle([-400.0, -2_000.0], [4_400.0, 2_000.0])),
        Fence::keep_out(&rectangle([1_000.0, 1_000.0], [1_500.0, 1_500.0])),
    ];
    both_refused(&map, [1_200.0, 1_200.0, 100.0], &["fence 2", "forbids"]);
    both_refused(&map, [1_200.0, 2_200.0, 100.0], &["fence 1", "forbids"]);
    // 25.5 m for turning round, 15 m before the turn begins, and the 20 m of clearance.
    both_refused(&map, [1_200.0, 960.0, 100.0], &["fence 2", "40.0 m", "60.5 m"]);
    both_refused(&map, [1_200.0, 1_950.0, 100.0], &["fence 1", "50.0 m", "60.5 m"]);
}

#[test]
fn an_end_too_close_to_the_ground() {
    let mut map = Map::empty(X500);
    both_refused(&map, [1_000.0, 1_000.0, 19.0], &["19.0 m", "20.0 m"]);
    both_refused(&map, [1_000.0, 1_000.0, -5.0], &["-5.0 m", "20.0 m"]);
    map.hills = vec![Mound {
        top: [1_000.0, 1_000.0],
        height: 100.0,
        width: 400.0,
    }];
    // On the top, and beside it at a height that is right for the ground there but not for the top.
    both_refused(&map, [1_000.0, 1_000.0, 110.0], &["110.0 m", "120.0 m"]);
    both_refused(&map, [1_000.0, 1_050.0, 110.0], &["110.0 m", "120.0 m"]);
}

#[test]
fn an_end_outside_the_map() {
    let map = Map::empty(X500);
    for place in [
        [-501.0, 0.0, 100.0],
        [4_600.0, 0.0, 100.0],
        [0.0, -2_600.0, 100.0],
        [0.0, 1e9, 100.0],
        [f64::NAN, 0.0, 100.0],
    ] {
        both_refused(&map, place, &["isn't on the map"]);
    }
    both_refused(&map, [4_480.0, 0.0, 100.0], &["edge of the map"]);
}

#[test]
fn a_goal_that_is_the_start() {
    let mut map = Map::empty(X500);
    map.goal = map.start;
    refused(&map, &["the goal is at the start"]);
}

#[test]
fn a_wall_without_a_gap() {
    for vehicle in [X500, AEROSONDE] {
        let mut map = Map::empty(vehicle);
        let wall = |north| Fence::keep_out(&rectangle([north, -3_000.0], [north + 50.0, 3_000.0]));
        let harmless = Fence::keep_out(&rectangle([100.0, 1_000.0], [200.0, 1_100.0]));
        map.fences = vec![harmless, wall(2_000.0)];
        refused(&map, &["no way", "fence 2"]);
        map.fences.push(wall(2_800.0));
        refused(&map, &["no way", "no single fence"]);
    }
}

/// A valley between two ridges is no way out for a vehicle that may not go beyond the ends of the valley, but a hill never
/// is in the way for good: the vehicle can always go up and down until it is high enough.
#[test]
fn a_hill_alone_is_never_in_the_way() {
    for vehicle in [X500, AEROSONDE] {
        let mut map = Map::empty(vehicle);
        let hill = |[north, east]: [f64; 2]| Mound {
            top: [north, east],
            height: 600.0,
            width: 1_500.0,
        };
        let around = (0..24).map(|number| {
            let bearing = f64::from(number) * 15.0_f64.to_radians();
            hill([2_000.0 + 1_600.0 * bearing.cos(), 1_600.0 * bearing.sin()])
        });
        map.hills = around.collect();
        map.start = [2_000.0, 0.0, 100.0];
        map.goal = [2_300.0, 0.0, 700.0];
        assert!(map.plan().is_ok());
    }
}

/// The aircraft has 200 m by 200 m to fly in, which is less than the length of a leg. It could go straight to the goal, if
/// it could climb so steeply.
#[test]
fn a_climb_that_is_too_steep() {
    let mut map = Map::empty(AEROSONDE);
    map.start = [0.0, 0.0, 100.0];
    map.goal = [100.0, 100.0, 200.0];
    let room = crate::checker::room(&map);
    let (least, most) = (-50.0 - room, 150.0 + room);
    map.corners = [[-1_000.0, -1_000.0], [1_000.0, 1_000.0]];
    map.fences = vec![Fence::keep_in(&rectangle([least, least], [most, most]))];
    refused(&map, &["no way", "steep"]);
    map.goal[2] = 110.0;
    assert_eq!(map.plan().unwrap(), [map.start, map.goal]);
}

#[test]
fn a_speed_that_the_vehicle_can_not_fly_at() {
    let mut map = Map::empty(AEROSONDE);
    map.speed = 15.0;
    refused(&map, &["15.00 m/s", "21."]);
    map.speed = 25.0;
    map.wind = 40.0;
    refused(&map, &["at no speed"]);
    let mut map = Map::empty(X500);
    map.speed = 16.0;
    refused(&map, &["16.00 m/s", "13."]);
    for speed in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        map.speed = speed;
        refused(&map, &["speed"]);
    }
    map.speed = 5.0;
    for wind in [-1.0, f64::NAN] {
        map.wind = wind;
        refused(&map, &["wind"]);
    }
}

#[test]
fn a_clearance_that_is_none() {
    let mut map = Map::empty(X500);
    for clearance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        map.clearance = clearance;
        refused(&map, &["clearance"]);
    }
}

/// At a height at which there is no air, nobody can say how fast an aircraft climbs.
#[test]
fn a_height_without_air() {
    let mut map = Map::empty(AEROSONDE);
    map.goal[2] = 60_000.0;
    refused(&map, &["height"]);
    let mut request = Map::empty(X500).request();
    request.goal.height *= f64::NAN;
    request.speed = Velocity::new::<velocity::meter_per_second>(5.0);
    assert!(plan_route(&request).is_err());
}
