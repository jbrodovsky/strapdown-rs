//! People who walk through rooms, what the lidar sees of them, and how they get past a robot.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::Vector2;
use strapdown::uom::si::angle::degree;
use strapdown::uom::si::f64::{Angle, Length, Velocity};
use strapdown::uom::si::length::meter;
use strapdown::uom::si::velocity::meter_per_second;
use strapdown::{Micros, PlanarPose};
use strapdown_physics::Seed;
use strapdown_world::{FloorPlan, Footprint, Lidar, LidarConfig, Person, Scenario, Scene, WorldError};

const TICK: Micros = Micros(10_000);

fn meters(number: f64) -> Length {
    Length::new::<meter>(number)
}

fn pose(north: f64, east: f64) -> PlanarPose {
    PlanarPose {
        north: meters(north),
        east: meters(east),
        heading: Angle::default(),
    }
}

fn round() -> Footprint {
    Footprint::Circle { radius: meters(0.2) }
}

fn person(places: &[[f64; 2]], gives_way: bool) -> Person {
    Person {
        radius: meters(0.25),
        speed: Velocity::new::<meter_per_second>(1.0),
        places: places.iter().copied().map(Vector2::from).collect(),
        gives_way,
    }
}

/// The corridor, which is 2 m wide and runs to the north.
fn corridor(people: &[Person], seed: u64) -> Scene {
    Scene::with_people(FloorPlan::corridor().unwrap(), people, Seed::single(seed)).unwrap()
}

/// Lets them walk past a robot that goes `way`. Shows `look` every tick.
fn walk(scene: &mut Scene, seconds: u32, way: impl Fn(f64) -> PlanarPose, mut look: impl FnMut(&Scene, &PlanarPose)) {
    for tick in 1..=seconds.saturating_mul(100) {
        let robot = way(f64::from(tick) / 100.0);
        scene.step(TICK, &round(), &robot).unwrap();
        look(scene, &robot);
    }
}

fn first(scene: &Scene) -> Vector2<f64> {
    scene.people().next().unwrap().0
}

#[test]
fn somebody_walks_to_the_end_and_back() {
    let mut scene = corridor(&[person(&[[10.0, 1.0], [14.0, 1.0]], false)], 1);
    let mut north = vec![first(&scene).x];
    walk(
        &mut scene,
        20,
        |_| pose(1.0, 1.0),
        |scene, _| north.push(first(scene).x),
    );
    let (low, high) = (
        north.iter().copied().fold(f64::INFINITY, f64::min),
        north.iter().copied().fold(0.0, f64::max),
    );
    assert!((low - 10.0).abs() < 1e-9 && (high - 14.0).abs() < 0.02, "{low}, {high}");
    // At a steady pace of about 1 m/s.
    let pace = (north[101] - north[1]).abs();
    assert!((0.7..1.3).contains(&pace), "{pace}");
    let turns = north
        .windows(3)
        .filter(|part| (part[1] - part[0]) * (part[2] - part[1]) < 0.0)
        .count();
    assert!((3..=6).contains(&turns), "{turns}");
}

#[test]
fn a_walk_that_ends_where_it_begins_goes_round() {
    let square = [[10.0, 0.5], [11.0, 0.5], [11.0, 1.5], [10.0, 1.5], [10.0, 0.5]];
    let mut scene = corridor(&[person(&square, false)], 1);
    let middle = Vector2::new(10.5, 1.0);
    let mut area = 0.0;
    let mut before = first(&scene);
    walk(
        &mut scene,
        40,
        |_| pose(1.0, 1.0),
        |scene, _| {
            let now = first(scene);
            area += (before - middle).perp(&(now - middle)) / 2.0;
            before = now;
        },
    );
    // About ten rounds of 1 square metre, all the same way.
    assert!((7.0..13.0).contains(&area.abs()), "{area}");
}

#[test]
fn the_lidar_sees_them_and_a_touch_is_noticed() {
    let scene = corridor(&[person(&[[20.0, 1.0]], false)], 1);
    let seen = |north: f64| {
        let reach = meters(5.0);
        scene
            .distance(&pose(north, 1.0), Angle::default(), reach)
            .map(|range| range.value)
    };
    assert!((seen(17.0).unwrap() - 2.75).abs() < 1e-12);
    assert_eq!(seen(10.0), None);
    assert!((scene.clearance(&pose(19.0, 1.0)).value - 0.75).abs() < 1e-12);

    assert_eq!(scene.person_touched_by(&round(), &pose(19.5, 1.0)).unwrap(), None);
    assert_eq!(scene.person_touched_by(&round(), &pose(19.56, 1.0)).unwrap(), Some(0));
    assert!(scene.is_touched_by(&round(), &pose(19.56, 1.0)).unwrap());
    // A wall is no person.
    assert_eq!(scene.person_touched_by(&round(), &pose(10.0, 0.1)).unwrap(), None);
    // Only the front of this robot reaches them, and only if it points there.
    let long = Footprint::Rectangle {
        front: meters(0.8),
        back: meters(0.1),
        half_width: meters(0.2),
    };
    let mut robot = pose(19.0, 1.0);
    assert!(scene.is_touched_by(&long, &robot).unwrap());
    robot.heading = Angle::new::<degree>(180.0);
    assert!(!scene.is_touched_by(&long, &robot).unwrap());
}

/// How often somebody touches the robot, and how often they get from one end to the other, over 100 runs of a minute.
fn meet(gives_way: bool, way: fn(f64) -> PlanarPose) -> (usize, usize) {
    let (mut touches, mut ends) = (0_usize, 0_usize);
    for seed in 0..100 {
        let mut scene = corridor(&[person(&[[30.0, 1.1], [10.0, 1.1]], gives_way)], seed);
        let (mut touched, mut goal) = (false, 10.0);
        walk(&mut scene, 60, way, |scene, robot| {
            touched |= scene.person_touched_by(&round(), robot).unwrap().is_some();
            if (first(scene).x - goal).abs() < 0.5 {
                ends = ends.saturating_add(1);
                goal = 40.0 - goal;
            }
        });
        touches = touches.saturating_add(usize::from(touched));
    }
    (touches, ends)
}

#[test]
fn who_gives_way_walks_around_the_robot() {
    // A robot that stands in the way, and one that comes towards them.
    let stands = |_: f64| pose(20.0, 0.95);
    let comes = |time: f64| pose(0.3_f64.mul_add(time, 10.0), 0.95);
    let (touches, ends) = meet(true, stands);
    assert_eq!(touches, 0);
    // Each has the time for two or three ends.
    assert!(ends >= 175, "{ends}");
    assert_eq!(meet(true, comes).0, 0);
    // Who doesn't give way runs into it each time.
    assert_eq!(meet(false, stands).0, 100);
}

#[test]
fn two_people_who_meet_in_a_corridor_get_past_each_other() {
    let people = [
        person(&[[10.0, 1.0], [30.0, 1.0]], true),
        person(&[[30.0, 1.0], [10.0, 1.0]], true),
    ];
    for seed in 0..100 {
        let mut scene = corridor(&people, seed);
        let mut nearest = f64::INFINITY;
        walk(
            &mut scene,
            20,
            |_| pose(1.0, 1.0),
            |scene, _| {
                let places: Vec<_> = scene.people().map(|(place, _)| place).collect();
                nearest = nearest.min((places[0] - places[1]).norm());
            },
        );
        let places: Vec<_> = scene.people().map(|(place, _)| place.x).collect();
        assert!(nearest > 0.5, "{seed}: {nearest}");
        assert!(places[0] > places[1], "{seed}: {places:?}");
    }
}

/// In a corridor of 1.8 m, a robot in the middle leaves 0.7 m on each side.
#[test]
fn nobody_gets_stuck_beside_a_robot() {
    let people = [
        person(&[[5.2, 15.0], [5.2, 1.0]], true),
        person(&[[5.8, 1.0], [5.8, 15.0]], true),
    ];
    for seed in 0..100 {
        let mut scene = Scene::with_people(FloorPlan::office().unwrap(), &people, Seed::single(seed)).unwrap();
        let mut touched = false;
        walk(
            &mut scene,
            16,
            |_| pose(5.5, 6.5),
            |scene, robot| touched |= scene.person_touched_by(&round(), robot).unwrap().is_some(),
        );
        let east: Vec<_> = scene.people().map(|(place, _)| place.y).collect();
        assert!(
            east[0] < 6.0 && east[1] > 7.0 && !touched,
            "{seed}: {east:?}, {touched}"
        );
    }
}

#[test]
fn nobody_walks_through_a_wall() {
    // There is no way through, for the goal is outside.
    let mut scene = corridor(&[person(&[[20.0, 1.0], [25.0, 5.0]], true)], 1);
    walk(
        &mut scene,
        30,
        |_| pose(1.0, 1.0),
        |scene, _| {
            let east = first(scene).y;
            assert!((0.24..=1.76).contains(&east), "{east}");
        },
    );
}

const SCENARIO: &str = r#"
    plan = "office"
    [[people]]
    places = [[5.5, 14.0], [5.5, 2.0]]
    gives_way = true
    [[people]]
    places = [[5.0, 3.0], [5.0, 12.0]]
    speed = 0.7
"#;

#[test]
fn a_scenario_repeats_from_its_seed() {
    let run = |seed: u64| {
        let mut scene = Scenario::from_toml(SCENARIO)
            .unwrap()
            .scene(Seed::single(seed))
            .unwrap();
        let mut lidar = Lidar::new(LidarConfig::small(), Seed::single(seed)).unwrap();
        let mut scans = Vec::new();
        let mut now = Micros(0);
        walk(
            &mut scene,
            10,
            |time| pose(5.5, 0.2_f64.mul_add(time, 1.0)),
            |scene, robot| {
                now = Micros(now.0 + TICK.0);
                lidar.observe(now, robot, scene).unwrap();
                scans.extend(std::iter::from_fn(|| lidar.next_scan()));
            },
        );
        (scene, scans)
    };
    assert_eq!(run(3), run(3));
    assert_ne!(run(3).0, run(4).0);
}

#[test]
fn a_scenario_names_the_plan_beside_it() {
    let folder = std::env::temp_dir().join(format!("strapdown-world-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("room.toml"), "walls = [[[0.0, 0.0], [0.0, 5.0]]]").unwrap();
    std::fs::write(folder.join("empty.toml"), "plan = \"room.toml\"").unwrap();
    let scenario = Scenario::load(folder.join("empty.toml"));
    let missing = Scenario::load(folder.join("none.toml"));
    std::fs::remove_dir_all(&folder).unwrap();
    assert_eq!(scenario.unwrap().plan.walls().len(), 1);
    assert!(matches!(missing, Err(WorldError::Read { .. })));
    let misspelt = Scenario::from_toml("plan = \"office\"\n[[people]]\nplace = [[0.0, 0.0]]");
    assert!(matches!(misspelt, Err(WorldError::Toml(_))));
}

#[test]
fn unusable_people_and_steps_are_refused() {
    let refused = |change: fn(&mut Person)| {
        let mut person = person(&[[5.0, 1.0], [9.0, 1.0]], true);
        change(&mut person);
        Scene::with_people(FloorPlan::corridor().unwrap(), &[person], Seed::single(1)).is_err()
    };
    assert!(!refused(|_| {}));
    assert!(refused(|person| person.places.clear()));
    assert!(refused(|person| person.places[0].x = f64::NAN));
    assert!(refused(|person| person.radius *= 0.0));
    assert!(refused(|person| person.speed *= -1.0));
    let mut scene = corridor(&[person(&[[5.0, 1.0], [9.0, 1.0]], true)], 1);
    let before = scene.clone();
    assert!(scene.step(Micros(0), &round(), &pose(1.0, 1.0)).is_err());
    assert!(scene.step(TICK, &round(), &pose(f64::NAN, 1.0)).is_err());
    assert_eq!(scene, before);
}
