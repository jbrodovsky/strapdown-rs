//! Random maps: a second program looks at each route, and at each map for which there is none.

use std::collections::BTreeSet;
use std::f64::consts::TAU;
use std::time::{Duration, Instant};

use rand_chacha::ChaCha12Rng;
use rand_core::{Rng as _, SeedableRng as _};
use strapdown_cli::config::VehicleKind;
use strapdown_cli::plan::{Obstacle, PlaceProblem, RouteError, plan_route};

use crate::checker::{check, highest_ground, room, trouble};
use crate::common::{Fence, Map, Mound};

/// Random numbers that are the same in each run.
pub(crate) struct Random(ChaCha12Rng);

impl Random {
    pub(crate) fn new(seed: u64) -> Self {
        Self(ChaCha12Rng::seed_from_u64(seed))
    }

    /// A number from `least` to `most`.
    pub(crate) fn between(&mut self, least: f64, most: f64) -> f64 {
        least + (most - least) * f64::from(self.0.next_u32()) / f64::from(u32::MAX)
    }

    fn is_likely(&mut self, probability: f64) -> bool {
        self.between(0.0, 1.0) < probability
    }

    /// From `least` to `most` things that `make` makes.
    fn some<T>(&mut self, [least, most]: [f64; 2], make: impl Fn(&mut Self) -> T) -> Vec<T> {
        let count = self.between(least, most + 1.0).floor();
        let numbers = (1..).map(f64::from).take_while(|number| *number <= count);
        numbers.map(|_| make(self)).collect()
    }

    /// A shape with 3 to 8 corners round `middle`, each in a random distance from it.
    fn star(&mut self, middle: [f64; 2], [closest, farthest]: [f64; 2]) -> Vec<[f64; 2]> {
        let distances = self.some([3.0, 8.0], |random| random.between(closest, farthest));
        let count = distances.len() as f64;
        let corner = |(distance, number): (f64, u32)| {
            let bearing = TAU * f64::from(number) / count;
            [
                middle[0] + distance * bearing.cos(),
                middle[1] + distance * bearing.sin(),
            ]
        };
        distances.into_iter().zip(0..).map(corner).collect()
    }

    fn hill(&mut self) -> Mound {
        Mound {
            top: [self.between(0.0, 4_000.0), self.between(-2_000.0, 2_000.0)],
            height: self.between(50.0, 400.0),
            width: self.between(500.0, 2_000.0),
        }
    }

    fn forbidden_area(&mut self) -> Fence {
        let middle = [self.between(500.0, 3_500.0), self.between(-2_000.0, 2_000.0)];
        Fence::keep_out(&self.star(middle, [200.0, 1_200.0]))
    }

    /// A place so far to the north, at least as high as it must be.
    fn end(&mut self, map: &Map, north: f64) -> [f64; 3] {
        let east = self.between(-1_500.0, 1_500.0);
        let ground = highest_ground(&map.hills, [north, east], room(map) + MORE_GROUND);
        [north, east, ground + map.clearance + self.between(0.0, 100.0)]
    }

    /// A map with the start in the south and the goal in the north. For most maps, neither is at a forbidden place.
    pub(crate) fn map(&mut self, vehicle: VehicleKind) -> Map {
        let mut map = Map::empty(vehicle);
        map.hills = self.some([0.0, 6.0], Self::hill);
        map.fences = self.some([1.0, 6.0], Self::forbidden_area);
        if self.is_likely(0.3) {
            map.fences
                .push(Fence::keep_in(&self.star([2_000.0, 0.0], [1_800.0, 4_000.0])));
        }
        for _ in 0..5 {
            map.start = self.end(&map, 0.0);
            map.goal = self.end(&map, 4_000.0);
            if [map.start, map.goal]
                .iter()
                .all(|end| trouble(&map, *end, room(&map)).is_none())
            {
                break;
            }
        }
        map
    }
}

/// The planner is careful about the ground, and takes it up to so many metres further away than the vehicle can get. That is
/// half a cell of its map, the diagonals of two cells, and a little for the wider turns in the thinner air high up.
const MORE_GROUND: f64 = 25.0 + 2.0 * 71.0 + 13.0;

/// How far apart the places are that the flood fill looks at, in metres.
const SPACING: f64 = 50.0;

/// Whether there is a way from the start to the goal, at a height at which no hill matters, for a vehicle that needs so much
/// `room`. It goes from one place to its four neighbours until there are no new ones.
fn has_a_way(map: &Map, room: f64) -> bool {
    let is_free = |(north, east): (i32, i32)| {
        let place = [f64::from(north) * SPACING, f64::from(east) * SPACING, 10_000.0];
        trouble(map, place, room).is_none()
    };
    let nearest = |place: f64| {
        let distance = |number: &i32| (f64::from(*number) * SPACING - place).abs();
        (-100..=100).min_by(|one, other| distance(one).total_cmp(&distance(other)))
    };
    let [start, goal] = [map.start, map.goal].map(|end| (nearest(end[0]).unwrap(), nearest(end[1]).unwrap()));
    let mut to_look_at = vec![start];
    let mut seen = BTreeSet::from([start]);
    while let Some((north, east)) = to_look_at.pop() {
        for (to_north, to_east) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let place = (north.saturating_add(to_north), east.saturating_add(to_east));
            if place == goal {
                return true;
            }
            if is_free(place) && seen.insert(place) {
                to_look_at.push(place);
            }
        }
    }
    false
}

/// One step of the search, in metres: twice the swing of the vehicle, or 2.8 cells of a hundred metres.
fn step(map: &Map) -> f64 {
    (2.0 * (room(map) - map.clearance)).max(280.0)
}

#[test]
fn a_second_program_agrees_about_random_maps() {
    let mut random = Random::new(1);
    let (mut routes, mut forbidden_ends, mut dead_ends) = (0, 0, 0);
    for number in 0..200 {
        let vehicle = if number % 2 == 0 {
            VehicleKind::Multirotor
        } else {
            VehicleKind::FixedWing
        };
        let map = random.map(vehicle);
        let room = room(&map);
        match map.plan() {
            Ok(route) => {
                check(&map, &route);
                routes += 1;
            }
            Err(RouteError::BadPlace { problem, .. }) => {
                let is_ground = matches!(problem, PlaceProblem::TooLow { .. } | PlaceProblem::NearTheEdge { .. });
                let room = if is_ground { room + MORE_GROUND } else { 1.1 * room };
                let is_right = [map.start, map.goal]
                    .iter()
                    .any(|end| trouble(&map, *end, room).is_some());
                assert!(is_right, "map {number}, {problem}: {map:?}");
                forbidden_ends += 1;
            }
            Err(RouteError::NoWay { obstacle }) => {
                let should_have = has_a_way(&map, room + step(&map) / 2.0);
                let is_climb = matches!(obstacle, Obstacle::Climb);
                assert_eq!(should_have, is_climb, "map {number}, {obstacle}: {map:?}");
                dead_ends += 1;
            }
            Err(error) => panic!("map {number}: {error}"),
        }
    }
    println!("{routes} routes, {forbidden_ends} forbidden ends and {dead_ends} maps without a way");
    assert!(routes >= 100 && forbidden_ends >= 10 && dead_ends >= 10);
}

/// The planner has to look at many places here. Behind the ridge, the goal is in a bay that is open to the north.
#[test]
fn a_large_map_takes_less_than_a_second() {
    for vehicle in [VehicleKind::Multirotor, VehicleKind::FixedWing] {
        let mut map = Map::empty(vehicle);
        let hill = |number| Mound {
            top: [1_500.0, -2_600.0 + 200.0 * f64::from(number)],
            height: 400.0,
            width: 1_000.0,
        };
        map.hills = (0..27).map(hill).collect();
        map.goal[0] = 3_000.0;
        let bay = [
            [2_400.0, -1_500.0],
            [2_400.0, 1_500.0],
            [3_500.0, 1_500.0],
            [3_500.0, 1_400.0],
            [2_500.0, 1_400.0],
            [2_500.0, -1_400.0],
            [3_500.0, -1_400.0],
            [3_500.0, -1_500.0],
        ];
        map.fences = vec![Fence::keep_out(&bay)];
        let request = map.request();
        // Other programs may slow it down, so one run of many has to be fast enough.
        let is_fast = |_| {
            let begin = Instant::now();
            assert!(plan_route(&request).is_ok());
            println!("{vehicle:?}: {:?}", begin.elapsed());
            begin.elapsed() < Duration::from_secs(1)
        };
        assert!((0..20).any(is_fast), "{vehicle:?}");
        check(&map, &map.plan().unwrap());
    }
}
