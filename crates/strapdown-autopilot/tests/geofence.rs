//! Geofences, by hand and against a second, plainer way to say the same.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::f64::consts::TAU;

use rand_chacha::ChaCha12Rng;
use rand_core::{Rng as _, SeedableRng as _};
use strapdown::nalgebra::{Matrix2, Vector2};
use strapdown::uom::si::f64::Length;
use strapdown::uom::si::length;
use strapdown_autopilot::{Geofence, GeofenceError, MOST_CORNERS, PathPoint, Place};

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// A place in metres to the north and to the east.
fn place([north, east]: [f64; 2]) -> Place {
    Place {
        north: meters(north),
        east: meters(east),
    }
}

fn places(corners: &[[f64; 2]]) -> Vec<Place> {
    corners.iter().copied().map(place).collect()
}

/// A shape like a U that is open to the north. Its arms are 20 m wide, and the bay between them is 60 m wide.
const U: [[f64; 2]; 8] = [
    [0.0, 0.0],
    [100.0, 0.0],
    [100.0, 20.0],
    [30.0, 20.0],
    [30.0, 80.0],
    [100.0, 80.0],
    [100.0, 100.0],
    [0.0, 100.0],
];

/// The same shape, with its corners the other way round.
fn reversed(corners: &[[f64; 2]]) -> Vec<[f64; 2]> {
    corners.iter().rev().copied().collect()
}

/// Checks that a fence round `corners` surrounds `within` or not, whichever way round the corners are given.
#[track_caller]
fn check(corners: &[[f64; 2]], within: [f64; 2], is_inside: bool) {
    for corners in [corners.to_vec(), reversed(corners)] {
        let keep_in = Geofence::keep_in(&places(&corners)).unwrap();
        let keep_out = Geofence::keep_out(&places(&corners)).unwrap();
        assert_eq!(keep_in.allows(place(within)), is_inside, "{within:?} in {corners:?}");
        assert_eq!(keep_out.allows(place(within)), !is_inside, "{within:?} in {corners:?}");
    }
}

#[test]
fn a_place_is_inside_or_outside() {
    let square = [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]];
    for inside in [[50.0, 50.0], [0.1, 0.1], [99.9, 50.0], [99.9, 99.9]] {
        check(&square, inside, true);
    }
    // Beside a side, beside a corner, and beyond a corner on the line of a side.
    for outside in [
        [-0.1, 50.0],
        [50.0, 100.1],
        [100.1, 100.1],
        [-0.1, -0.1],
        [200.0, 100.0],
        [0.0, -50.0],
    ] {
        check(&square, outside, false);
    }
}

#[test]
fn the_bay_of_a_u_is_outside() {
    for inside in [[15.0, 50.0], [90.0, 10.0], [90.0, 90.0], [29.9, 50.0]] {
        check(&U, inside, true);
    }
    for outside in [[30.1, 50.0], [90.0, 50.0], [90.0, 20.1], [100.1, 10.0], [100.0, 50.0]] {
        check(&U, outside, false);
    }
}

/// Neither kind of fence allows it.
#[test]
fn the_border_itself_is_forbidden() {
    let corners = places(&U);
    for fence in [
        Geofence::keep_in(&corners).unwrap(),
        Geofence::keep_out(&corners).unwrap(),
    ] {
        for on_the_border in [[0.0, 0.0], [30.0, 80.0], [0.0, 50.0], [30.0, 50.0], [60.0, 20.0]] {
            assert!(!fence.allows(place(on_the_border)), "{on_the_border:?}");
            let distance = fence.distance_from_border(place(on_the_border), place(on_the_border));
            assert_eq!(distance, meters(0.0), "{on_the_border:?}");
        }
    }
}

/// A NaN is no place, and a vehicle that doesn't know where it is isn't allowed there.
#[test]
fn a_place_that_is_not_finite_is_allowed_nowhere() {
    let corners = places(&U);
    for fence in [
        Geofence::keep_in(&corners).unwrap(),
        Geofence::keep_out(&corners).unwrap(),
    ] {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for nowhere in [place([bad, 50.0]), place([50.0, bad])] {
                assert!(!fence.allows(nowhere), "{bad}");
                let distance = fence.distance_from_border(nowhere, place([500.0, 500.0]));
                assert_eq!(distance, meters(0.0), "{bad}");
            }
        }
    }
}

#[test]
fn a_leg_stays_as_far_from_the_border_as_its_closest_point() {
    let fence = Geofence::keep_out(&places(&U)).unwrap();
    let cases = [
        // Past the southern side, and past the south-western corner at an angle.
        ([-40.0, -500.0], [-40.0, 500.0], 40.0),
        ([-60.0, 0.0], [0.0, -60.0], 60.0 / 2.0_f64.sqrt()),
        // It ends before it gets to the fence, 30 m to the west and 40 m to the south of a corner.
        ([-540.0, -430.0], [-40.0, -30.0], 50.0),
        // In the bay, 25 m from one arm and 35 m from the other.
        ([70.0, 45.0], [200.0, 45.0], 25.0),
        // Through an arm, through both and with one end inside.
        ([70.0, -50.0], [70.0, 50.0], 0.0),
        ([70.0, -50.0], [70.0, 500.0], 0.0),
        ([10.0, 10.0], [500.0, 500.0], 0.0),
        // All of it inside, 5 m from the southern side.
        ([5.0, 15.0], [12.0, 50.0], 5.0),
    ];
    for (from, to, expected) in cases {
        for (from, to) in [(from, to), (to, from)] {
            let distance = fence.distance_from_border(place(from), place(to));
            let distance = distance.get::<length::meter>();
            assert!((distance - expected).abs() < 1e-9, "{from:?} to {to:?}: {distance}");
        }
    }
}

#[test]
fn the_height_of_a_point_does_not_matter() {
    let fence = Geofence::keep_out(&places(&U)).unwrap();
    for height in [-100.0, 0.0, 1e6] {
        let point = PathPoint {
            north: meters(15.0),
            east: meters(50.0),
            height: meters(height),
        };
        assert!(!fence.allows(point.into()));
    }
}

#[test]
fn a_shape_that_is_no_fence_is_refused_with_its_reason() {
    let square = [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]];
    let circle = |count: usize| -> Vec<[f64; 2]> {
        let angle = |number: usize| TAU * number as f64 / count as f64;
        (0..count)
            .map(|number| [angle(number).cos(), angle(number).sin()])
            .collect()
    };
    let cases = [
        (vec![], GeofenceError::TooFewCorners, "it has fewer than 3 corners"),
        (
            square[..2].to_vec(),
            GeofenceError::TooFewCorners,
            "it has fewer than 3 corners",
        ),
        (
            circle(MOST_CORNERS + 1),
            GeofenceError::TooManyCorners,
            "it has more than 16 corners",
        ),
        (
            vec![[0.0, 0.0], [100.0, 0.0], [100.0, f64::NAN]],
            GeofenceError::NotFinite { corner: 3 },
            "corner 3 isn't at a finite place",
        ),
        (
            vec![[0.0, 0.0], [f64::INFINITY, 0.0], [100.0, 0.0]],
            GeofenceError::NotFinite { corner: 2 },
            "corner 2 isn't at a finite place",
        ),
        // Beside each other, and with another one between them.
        (
            vec![[0.0, 0.0], [100.0, 0.0], [100.0, 0.0], [0.0, 100.0]],
            GeofenceError::SameCorner { first: 2, second: 3 },
            "corners 2 and 3 are the same place",
        ),
        (
            vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 0.0]],
            GeofenceError::SameCorner { first: 1, second: 4 },
            "corners 1 and 4 are the same place",
        ),
        // A bow tie: the side from the first corner to the second crosses the one from the third to the fourth.
        (
            vec![[0.0, 0.0], [100.0, 100.0], [100.0, 0.0], [0.0, 100.0]],
            GeofenceError::SidesMeet { first: 1, second: 3 },
            "the sides after corners 1 and 3 cross or touch",
        ),
        // A corner on another side.
        (
            vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 50.0], [50.0, 0.0]],
            GeofenceError::SidesMeet { first: 1, second: 4 },
            "the sides after corners 1 and 4 cross or touch",
        ),
        // A side that goes back over the one before it, so that there is nothing in between.
        (
            vec![[0.0, 0.0], [100.0, 0.0], [50.0, 0.0]],
            GeofenceError::SidesMeet { first: 1, second: 2 },
            "the sides after corners 1 and 2 cross or touch",
        ),
    ];
    for (corners, error, message) in cases {
        for refused in [
            Geofence::keep_in(&places(&corners)),
            Geofence::keep_out(&places(&corners)),
        ] {
            assert_eq!(refused.unwrap_err(), error, "{corners:?}");
        }
        assert_eq!(error.to_string(), message);
    }
    assert!(Geofence::keep_in(&places(&circle(MOST_CORNERS))).is_ok());
}

/// Numbers whose square is no number any more are never mistaken for a good fence.
#[test]
fn a_fence_larger_than_any_world_is_refused() {
    let corners = [[0.0, 0.0], [1e200, 0.0], [1e200, 1e200]];
    assert!(Geofence::keep_in(&places(&corners)).is_err());
}

/// Random numbers that are the same in each run.
struct Random(ChaCha12Rng);

impl Random {
    fn new(seed: u64) -> Self {
        Self(ChaCha12Rng::seed_from_u64(seed))
    }

    /// A number from `least` to `most`.
    fn between(&mut self, least: f64, most: f64) -> f64 {
        let part = self.0.next_u32();
        least + (most - least) * f64::from(part) / f64::from(u32::MAX)
    }

    fn place(&mut self) -> [f64; 2] {
        [self.between(-120.0, 120.0), self.between(-120.0, 120.0)]
    }

    /// From 3 to 16 corners round the origin, one after the other, each in a random distance from it. From one to the next
    /// it is less than half a turn, so no sides cross. But the shape can have many bays.
    fn star(&mut self) -> Vec<[f64; 2]> {
        let count = self.between(3.0, 16.99).floor();
        let corners = (0..16).map(f64::from).take_while(|number| *number < count);
        corners
            .map(|number| {
                let bearing = TAU * (number + self.between(0.0, 0.4)) / count;
                let distance = self.between(10.0, 100.0);
                [distance * bearing.cos(), distance * bearing.sin()]
            })
            .collect()
    }
}

/// The corners in pairs that a side joins.
fn sides(corners: &[[f64; 2]]) -> Vec<[Vector2<f64>; 2]> {
    let mut next_corners = corners.to_vec();
    next_corners.rotate_left(1);
    let sides = corners.iter().zip(next_corners);
    sides
        .map(|(begin, end)| [Vector2::from(*begin), Vector2::from(end)])
        .collect()
}

/// How often the border goes round `place`: once, either way round, if the place is inside, and else not at all. Seen from
/// the place, each side turns by the angle between its ends.
fn turns_around(corners: &[[f64; 2]], place: [f64; 2]) -> f64 {
    let place = Vector2::from(place);
    let turn = |[begin, end]: [Vector2<f64>; 2]| {
        let (begin, end) = (begin - place, end - place);
        begin.perp(&end).atan2(begin.dot(&end))
    };
    sides(corners).into_iter().map(turn).sum::<f64>() / TAU
}

/// The distance between two lines, from points on both, which are each 1/200 of the line apart. It is never too small, and
/// too large by no more than half the distance of the points.
fn distance_of_points(one: [Vector2<f64>; 2], other: [Vector2<f64>; 2]) -> f64 {
    let points = |[begin, end]: [Vector2<f64>; 2]| (0..=200).map(move |part| begin.lerp(&end, f64::from(part) / 200.0));
    let distances = points(one).flat_map(|here| points(other).map(move |there| (here - there).norm()));
    distances.fold(f64::INFINITY, f64::min)
}

#[test]
fn inside_is_where_the_border_goes_round_the_place() {
    let mut random = Random::new(1);
    let mut inside = 0;
    for _ in 0..500 {
        let mut corners = random.star();
        if random.between(0.0, 1.0) < 0.5 {
            corners.reverse();
        }
        let keep_in = Geofence::keep_in(&places(&corners)).unwrap();
        let keep_out = Geofence::keep_out(&places(&corners)).unwrap();
        for _ in 0..100 {
            let here = random.place();
            let turns = turns_around(&corners, here).abs();
            assert!(turns < 1e-9 || (turns - 1.0).abs() < 1e-9, "{turns}");
            let is_inside = turns > 0.5;
            assert_eq!(keep_in.allows(place(here)), is_inside, "{here:?} in {corners:?}");
            assert_eq!(keep_out.allows(place(here)), !is_inside, "{here:?} in {corners:?}");
            inside += u32::from(is_inside);
        }
    }
    // Both happen often.
    assert!((5_000..45_000).contains(&inside), "{inside}");
}

#[test]
fn the_distance_is_that_of_the_closest_points() {
    let mut random = Random::new(2);
    for _ in 0..200 {
        let corners = random.star();
        let fence = Geofence::keep_in(&places(&corners)).unwrap();
        let (from, to) = (random.place(), random.place());
        let leg = [from, to].map(Vector2::from);
        let distances = sides(&corners).into_iter().map(|side| distance_of_points(leg, side));
        let of_points = distances.fold(f64::INFINITY, f64::min);
        let distance = fence.distance_from_border(place(from), place(to));
        let distance = distance.get::<length::meter>();
        // The leg and each side are at most 340 m long, so the closest points are at most 0.85 m from one on each.
        assert!(
            (0.0..1.7).contains(&(of_points - distance)),
            "{distance} and {of_points}"
        );
    }
}

/// Whether two lines cross, from where the endless lines through their ends do.
fn lines_cross([a, b]: [Vector2<f64>; 2], [c, d]: [Vector2<f64>; 2]) -> bool {
    let parts = Matrix2::from_columns(&[b - a, c - d]).try_inverse().unwrap() * (c - a);
    parts.iter().all(|part| (0.0..=1.0).contains(part))
}

/// Of corners anywhere, those are refused of which two sides cross.
#[test]
fn sides_that_cross_are_found() {
    let mut random = Random::new(3);
    let mut refused = 0;
    for _ in 0..2_000 {
        let count = if random.between(0.0, 1.0) < 0.5 { 4 } else { 6 };
        let corners: Vec<_> = (0..count).map(|_| random.place()).collect();
        let sides = sides(&corners);
        let pairs = (0..count).flat_map(|first| (first + 2..count).map(move |second| (first, second)));
        // The first side and the last one share a corner.
        let mut strangers = pairs.filter(|pair| *pair != (0, count - 1));
        let crosses = strangers.any(|(first, second)| lines_cross(sides[first], sides[second]));
        assert_eq!(Geofence::keep_in(&places(&corners)).is_err(), crosses, "{corners:?}");
        refused += u32::from(crosses);
    }
    assert!((500..1_500).contains(&refused), "{refused}");
}
