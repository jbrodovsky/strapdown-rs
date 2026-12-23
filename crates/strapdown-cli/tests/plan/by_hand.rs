//! Maps for which anyone can see where the route has to go.

use std::f64::consts::SQRT_2;

use strapdown_cli::config::VehicleKind;

use crate::checker::{check, room};
use crate::common::{Fence, Map, Mound, distance, length, rectangle};

const BOTH: [VehicleKind; 2] = [VehicleKind::Multirotor, VehicleKind::FixedWing];

/// Plans a route on `map` and has the checker look at it.
#[track_caller]
fn planned(map: &Map) -> Vec<[f64; 3]> {
    let route = map.plan().unwrap();
    check(map, &route);
    route
}

/// The highest point of a route.
fn top(route: &[[f64; 3]]) -> f64 {
    route.iter().map(|place| place[2]).fold(f64::NEG_INFINITY, f64::max)
}

/// Where a route first comes to `north`, as metres to the east, and its height there.
fn crossing(route: &[[f64; 3]], north: f64) -> [f64; 2] {
    let leg = route.windows(2).find(|leg| leg[1][0] >= north).unwrap();
    let part = (north - leg[0][0]) / (leg[1][0] - leg[0][0]);
    [1, 2].map(|axis| leg[0][axis] + part * (leg[1][axis] - leg[0][axis]))
}

#[test]
fn with_nothing_in_the_way_there_is_one_leg() {
    for vehicle in BOTH {
        let mut map = Map::empty(vehicle);
        map.goal[2] = 200.0;
        assert_eq!(planned(&map), [map.start, map.goal]);
        // No corner comes after it, so it may also be shorter than a leg that has one behind it.
        map.goal = [30.0, 0.0, 100.0];
        assert_eq!(planned(&map), [map.start, map.goal]);
    }
}

#[test]
fn it_goes_round_a_forbidden_area() {
    for vehicle in BOTH {
        let mut map = Map::empty(vehicle);
        // Its middle is 100 m to the west of the straight way.
        map.fences = vec![Fence::keep_out(&rectangle([1_500.0, -600.0], [2_500.0, 400.0]))];
        let route = planned(&map);
        // The shorter way is that to the east. With a string round the corners, grown to a square, it would be this long.
        let room = room(&map);
        let string = 2.0 * (1_500.0 - room).hypot(400.0 + room) + 1_000.0 + 2.0 * room;
        assert!(crossing(&route, 2_000.0)[0] > 400.0, "{route:?}");
        assert!(length(&route) < 1.05 * string, "{route:?}");
    }
}

#[test]
fn it_finds_the_gap_in_a_wall() {
    for vehicle in BOTH {
        let mut map = Map::empty(vehicle);
        // Wide enough for the vehicle and a little more than a cell of the grid that the search goes over.
        let gap = 2.0 * room(&map) + 150.0;
        map.fences = vec![
            Fence::keep_out(&rectangle([2_000.0, -3_000.0], [2_100.0, 1_000.0])),
            Fence::keep_out(&rectangle([2_000.0, 1_000.0 + gap], [2_100.0, 3_000.0])),
        ];
        let route = planned(&map);
        assert!(
            (1_000.0..1_000.0 + gap).contains(&crossing(&route, 2_050.0)[0]),
            "{route:?}"
        );
        assert!(route.len() < 7, "{route:?}");
    }
}

/// Over the top, it would have to climb by 220 m, and the way round is only about 100 m longer. It may still climb over the
/// foot of the hill to cut the corner.
#[test]
fn it_goes_round_a_hill_rather_than_over_it() {
    for vehicle in BOTH {
        let mut map = Map::empty(vehicle);
        map.hills = vec![Mound {
            top: [2_000.0, 100.0],
            height: 300.0,
            width: 800.0,
        }];
        let route = planned(&map);
        let climb = top(&route) - 100.0;
        assert!(climb < 60.0, "{route:?}");
        assert!(crossing(&route, 2_000.0)[0] < -200.0, "{route:?}");
        assert!(climb + length(&route) < 4_200.0, "{route:?}");
    }
}

/// It reaches from one edge of the map to the other.
#[test]
fn it_crosses_a_ridge() {
    for vehicle in BOTH {
        let mut map = Map::empty(vehicle);
        let hill = |number| Mound {
            top: [2_000.0, -2_600.0 + 200.0 * f64::from(number)],
            height: 200.0,
            width: 1_000.0,
        };
        map.hills = (0..27).map(hill).collect();
        let route = planned(&map);
        assert!((210.0..260.0).contains(&top(&route)), "{route:?}");
        assert!(crossing(&route, 2_000.0)[1] > 210.0, "{route:?}");
        assert!(length(&route) < 4_100.0, "{route:?}");
    }
}

#[test]
fn it_makes_a_detour_to_climb() {
    for vehicle in BOTH {
        let mut map = Map::empty(vehicle);
        map.start = [2_000.0, 0.0, 100.0];
        map.goal = [2_600.0, 0.0, 600.0];
        let route = planned(&map);
        // The checker has seen that no leg is too steep. The aircraft climbs by about 160 m on each kilometre, and the
        // multirotor by 300 m.
        let shortest = match vehicle {
            VehicleKind::Multirotor => 500.0 / 0.34,
            VehicleKind::FixedWing => 500.0 / 0.17,
        };
        assert!(
            (shortest..1.5 * shortest).contains(&length(&route)),
            "{} m: {route:?}",
            length(&route)
        );
    }
}

/// The start is at the end of one arm, and the goal at the end of the other one.
#[test]
fn it_stays_in_an_area_like_an_l() {
    for vehicle in BOTH {
        let mut map = Map::empty(vehicle);
        map.start = [0.0, -1_500.0, 100.0];
        map.goal = [3_500.0, 1_500.0, 100.0];
        let l = [
            [-400.0, -2_000.0],
            [-400.0, 2_000.0],
            [3_900.0, 2_000.0],
            [3_900.0, 1_000.0],
            [600.0, 1_000.0],
            [600.0, -2_000.0],
        ];
        map.fences = vec![Fence::keep_in(&l)];
        let route = planned(&map);
        // To the inner corner and on from there, but not closer to it than the vehicle may come.
        let corner = [600.0 - room(&map) / SQRT_2, 1_000.0 + room(&map) / SQRT_2];
        let string = distance(&map.start, &corner) + distance(&corner, &map.goal);
        assert!(length(&route) < 1.05 * string, "{route:?}");
    }
}

/// The same input gives the same route to the bit, so the order of anything random would show.
#[test]
fn it_is_the_same_each_time() {
    let mut map = Map::empty(VehicleKind::FixedWing);
    map.fences = vec![Fence::keep_out(&rectangle([1_500.0, -500.0], [2_500.0, 500.0]))];
    map.hills = vec![Mound {
        top: [3_000.0, 900.0],
        height: 300.0,
        width: 1_500.0,
    }];
    let bits = || {
        let route = planned(&map);
        route.into_iter().flatten().map(f64::to_bits).collect::<Vec<_>>()
    };
    let first = bits();
    for _ in 0..5 {
        assert_eq!(bits(), first);
    }
}
