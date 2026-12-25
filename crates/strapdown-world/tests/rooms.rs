//! The lidar against rooms whose walls are known, and the plans that come with the crate.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use strapdown::nalgebra::Vector2;
use strapdown::uom::si::angle::{degree, radian};
use strapdown::uom::si::f64::{Angle, Length};
use strapdown::uom::si::length::meter;
use strapdown::{Micros, NavError, PlanarPose};
use strapdown_physics::Seed;
use strapdown_world::{FloorPlan, Footprint, Lidar, LidarConfig, Scan, Scene, Wall, WorldError};

const TICK: u64 = 10_000;

fn meters(number: f64) -> Length {
    Length::new::<meter>(number)
}

fn pose(north: f64, east: f64, heading: f64) -> PlanarPose {
    PlanarPose {
        north: meters(north),
        east: meters(east),
        heading: Angle::new::<radian>(heading),
    }
}

/// A square of 10 m around the origin.
fn square() -> Scene {
    let corners = [[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]].map(Vector2::from);
    let ends = corners.iter().cycle().skip(1);
    let walls = corners.iter().zip(ends).map(|(from, to)| Wall { from: *from, to: *to });
    Scene::new(FloorPlan::new("square", PlanarPose::default(), walls.collect()).unwrap())
}

/// How far it is to the side of the square in this direction from the middle.
fn to_side_of_square(angle: f64) -> f64 {
    5.0 / angle.cos().abs().max(angle.sin().abs())
}

fn exact() -> LidarConfig {
    LidarConfig {
        noise: Length::default(),
        missing: 0.0,
        ..LidarConfig::small()
    }
}

/// Every scan within this many ticks, on a way that starts at time 0.
fn scans(config: LidarConfig, scene: &Scene, seed: u64, ticks: u64, way: impl Fn(f64) -> PlanarPose) -> Vec<Scan> {
    let mut lidar = Lidar::new(config, Seed::single(seed)).unwrap();
    let mut scans = Vec::new();
    for tick in 0..=ticks {
        let now = Micros(tick.saturating_mul(TICK));
        lidar.observe(now, &way(now.as_seconds()), scene).unwrap();
        while let Some(scan) = lidar.next_scan() {
            assert!(scan.available_at <= now);
            scans.push(scan);
        }
    }
    scans
}

fn still(_: f64) -> PlanarPose {
    PlanarPose::default()
}

#[test]
fn a_still_lidar_sees_the_walls_where_they_are() {
    let scans = scans(exact(), &square(), 1, 11, still);
    assert_eq!(scans.len(), 1);
    let view = scans[0].view();
    assert_eq!(view.beams().count(), 360);
    for beam in view.beams() {
        let expected = to_side_of_square(beam.angle.get::<radian>());
        assert!((beam.range.unwrap().get::<meter>() - expected).abs() < 1e-9);
    }
}

/// Each beam is from where the robot was when it went out. Here it drives and turns fast.
#[test]
fn the_scan_of_a_moving_robot_is_smeared() {
    let way = |seconds: f64| pose(0.5 * seconds, 0.0, 2.0 * seconds);
    let scans = scans(exact(), &square(), 1, 11, way);
    for beam in scans[0].view().beams() {
        let robot = way(beam.time.as_seconds());
        let direction = (robot.heading + beam.angle).get::<radian>();
        let north = robot.north.get::<meter>();
        // The distance to each side that the beam goes towards. The nearest one stops it.
        let to_north = (5.0 * direction.cos().signum() - north) / direction.cos();
        let to_east = 5.0 / direction.sin().abs();
        let range = beam.range.unwrap().get::<meter>();
        assert!((range - to_north.min(to_east)).abs() < 1e-6, "{beam:?}");
    }
    // In 100 ms it turns by 0.2 rad, so the first and the last beam are 11 degrees further apart than on a robot at rest.
    let last = scans[0].view().beams().last().unwrap();
    assert!((way(last.time.as_seconds()).heading.get::<degree>() - 11.4).abs() < 0.1);
}

#[test]
fn a_mounted_lidar_sees_from_its_own_place() {
    let config = LidarConfig {
        mounting: pose(0.2, -0.1, PI),
        ..exact()
    };
    // The robot points to the east, so the lidar is at 0.1 m north and 0.2 m east, and points to the west.
    let scans = scans(config, &square(), 1, 11, |_| pose(0.0, 0.0, FRAC_PI_2));
    let view = scans[0].view();
    let along = |angle: f64| {
        let beam = view.beams().min_by(|one, other| {
            let off = |beam: &strapdown::Beam| (beam.angle.get::<radian>() - angle).abs();
            off(one).total_cmp(&off(other))
        });
        beam.unwrap().range.unwrap().get::<meter>()
    };
    assert!((along(0.0) - 5.2).abs() < 1e-9);
    assert!((along(FRAC_PI_2) - 4.9).abs() < 1e-9);
}

#[test]
fn a_lidar_can_turn_to_the_left_and_see_only_ahead() {
    let config = LidarConfig {
        beams: 181,
        first_angle: Angle::new::<degree>(90.0),
        sweep: Angle::new::<degree>(-181.0),
        ..exact()
    };
    let scans = scans(config, &square(), 1, 11, |_| pose(0.0, 2.0, 0.0));
    let ranges = scans[0].view().ranges;
    assert_eq!(ranges.len(), 181);
    for (index, expected) in [(0, 3.0), (90, 5.0), (180, 7.0)] {
        assert!((ranges[index].unwrap().get::<meter>() - expected).abs() < 1e-9);
    }
}

#[test]
fn noise_and_missing_returns_are_as_stated() {
    let config = LidarConfig {
        noise: meters(0.02),
        missing: 0.05,
        ..LidarConfig::small()
    };
    let scans = scans(config, &square(), 3, 3_000, still);
    let beams: Vec<_> = scans
        .iter()
        .flat_map(|scan| scan.view().beams().collect::<Vec<_>>())
        .collect();
    let errors: Vec<_> = beams
        .iter()
        .filter_map(|beam| Some(beam.range?.get::<meter>() - to_side_of_square(beam.angle.get::<radian>())))
        .collect();
    let missing = 1.0 - errors.len() as f64 / beams.len() as f64;
    let deviation = (errors.iter().map(|error| error * error).sum::<f64>() / errors.len() as f64).sqrt();
    assert!((missing - 0.05).abs() < 0.002, "{missing}");
    assert!((deviation / 0.02 - 1.0).abs() < 0.01, "{deviation}");
}

#[test]
fn nothing_is_seen_too_near_or_too_far() {
    let config = LidarConfig {
        smallest_range: meters(1.0),
        largest_range: meters(6.0),
        ..exact()
    };
    let scans = scans(config, &square(), 1, 11, |_| pose(4.5, 0.0, 0.0));
    let ranges = scans[0].view().ranges;
    // Ahead at 0.5 m, at the sides at 5 m, and behind at 9.5 m.
    assert_eq!((ranges[180], ranges[0]), (None, None));
    assert!(ranges[90].is_some());
}

#[test]
fn the_same_seed_gives_the_same_scans() {
    let office = Scene::new(FloorPlan::office().unwrap());
    let start = office.plan().start();
    let way = |seconds: f64| PlanarPose {
        east: start.east + meters(0.4 * seconds),
        ..start
    };
    let run = |seed| scans(LidarConfig::small(), &office, seed, 1_000, way);
    let first = run(7);
    assert_eq!(first.len(), 99);
    assert_eq!(first, run(7));
    assert_ne!(first, run(8));
}

/// A cupboard changes what the beams see that meet it, and nothing else.
#[test]
fn one_more_wall_leaves_the_other_beams_as_they_were() {
    let empty = square();
    let mut walls = empty.plan().walls().to_vec();
    walls.push(Wall {
        from: Vector2::new(2.0, -0.5),
        to: Vector2::new(2.0, 0.5),
    });
    let furnished = Scene::new(FloorPlan::new("", PlanarPose::default(), walls).unwrap());
    let run = |scene| scans(LidarConfig::small(), scene, 1, 100, still);
    let (without, with) = (run(&empty), run(&furnished));
    for (without, with) in without.iter().zip(&with) {
        let changed = without
            .view()
            .beams()
            .zip(with.view().beams())
            .filter(|(one, other)| one != other);
        // It covers 28 degrees.
        assert!((20..=30).contains(&changed.count()));
    }
}

#[test]
fn time_does_not_run_backwards() {
    let mut lidar = Lidar::new(exact(), Seed::single(1)).unwrap();
    let scene = square();
    lidar.observe(Micros(TICK), &still(0.0), &scene).unwrap();
    let result = lidar.observe(Micros(0), &still(0.0), &scene);
    let expected = NavError::TimeMismatch {
        expected: Micros(TICK),
        found: Micros(0),
    };
    assert_eq!(result, Err(expected));
    let nowhere = lidar.observe(Micros(TICK), &pose(f64::NAN, 0.0, 0.0), &scene);
    assert_eq!(nowhere, Err(NavError::NonFinite { what: "robot pose" }));
}

#[test]
fn settings_that_make_no_sense_are_refused() {
    let small = LidarConfig::small();
    for config in [
        LidarConfig { beams: 0, ..small },
        LidarConfig {
            turn: Micros(0),
            ..small
        },
        LidarConfig {
            largest_range: meters(0.1),
            ..small
        },
        LidarConfig {
            noise: meters(-0.1),
            ..small
        },
        LidarConfig {
            missing: f64::NAN,
            ..small
        },
        LidarConfig {
            sweep: Angle::default(),
            ..small
        },
    ] {
        assert!(Lidar::new(config, Seed::single(1)).is_err(), "{config:?}");
    }
    assert!(FloorPlan::new("", PlanarPose::default(), Vec::new()).is_err());
}

#[test]
fn a_robot_touches_a_wall_with_its_outline() {
    let scene = square();
    let round = Footprint::Circle { radius: meters(0.3) };
    let long = Footprint::Rectangle {
        front: meters(0.6),
        back: meters(0.2),
        half_width: meters(0.25),
    };
    for (robot, pose, touches) in [
        (round, pose(4.6, 0.0, 0.0), false),
        (round, pose(4.75, 0.0, 0.0), true),
        // Its front is at the wall, and turned round it is far from it.
        (long, pose(4.5, 0.0, 0.0), true),
        (long, pose(4.5, 0.0, PI), false),
        // Only a corner reaches the wall.
        (long, pose(4.45, 0.0, 0.0), true),
        (long, pose(4.36, 0.0, 0.0), false),
        (long, pose(4.36, 0.0, 0.4), true),
    ] {
        assert_eq!(
            scene.is_touched_by(&robot, &pose).unwrap(),
            touches,
            "{robot:?} at {pose:?}"
        );
    }
    let flat = Footprint::Circle { radius: meters(0.0) };
    assert!(scene.is_touched_by(&flat, &PlanarPose::default()).is_err());
}

#[test]
fn the_plans_that_come_with_it_are_closed_and_have_room_at_the_start() {
    for plan in [FloorPlan::office(), FloorPlan::corridor(), FloorPlan::ring()] {
        let scene = Scene::new(plan.unwrap());
        let start = scene.plan().start();
        let name = scene.plan().name();
        assert!(scene.clearance(&start) > meters(0.5), "{name}");
        for step in 0..3_600 {
            let direction = Angle::new::<radian>(f64::from(step) * TAU / 3_600.0);
            assert!(
                scene.distance(&start, direction, meters(60.0)).is_some(),
                "{name}: {step}"
            );
        }
    }
}

/// From the middle of the corridor, a lidar can't see its ends, and what it sees is the same a metre further on.
#[test]
fn a_corridor_does_not_show_how_far_one_has_come() {
    let scene = Scene::new(FloorPlan::corridor().unwrap());
    let ranges = |north: f64| {
        let scans = scans(exact(), &scene, 1, 11, |_| pose(north, 1.0, 0.0));
        scans[0].view().ranges.to_vec()
    };
    let (here, further) = (ranges(18.0), ranges(19.0));
    assert!(here.iter().any(Option::is_none));
    for (here, further) in here.iter().zip(&further) {
        let off = here.unwrap_or_default() - further.unwrap_or_default();
        assert!(off.get::<meter>().abs() < 1e-6);
    }
}

#[test]
fn a_saved_map_is_loaded_with_its_image() {
    let folder = std::env::temp_dir().join(format!("strapdown-world-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    // A room of 3 by 2 cells, with walls of one cell around it.
    std::fs::write(
        folder.join("room.pgm"),
        "P2\n5 4\n255\n0 0 0 0 0\n0 254 254 254 0\n0 254 254 254 0\n0 0 0 0 0\n",
    )
    .unwrap();
    let yaml = "image: room.pgm\nresolution: 1.0\norigin: [-2.5, -2.0, 0.0]\nnegate: 0\noccupied_thresh: 0.65\n\
                free_thresh: 0.25\n";
    std::fs::write(folder.join("room.yaml"), yaml).unwrap();
    let scene = Scene::new(FloorPlan::load(folder.join("room.yaml")).unwrap());
    let missing = FloorPlan::load(folder.join("other.toml"));
    std::fs::remove_dir_all(&folder).unwrap();

    assert_eq!(scene.plan().name(), "room");
    let distance = |degrees: f64| {
        let direction = Angle::new::<degree>(degrees);
        scene
            .distance(&PlanarPose::default(), direction, meters(10.0))
            .unwrap()
            .get::<meter>()
    };
    // The image's y axis is north, so the room is 2 m from north to south and 3 m from west to east.
    for (direction, expected) in [(0.0, 1.0), (90.0, 1.5), (180.0, 1.0), (270.0, 1.5)] {
        assert!((distance(direction) - expected).abs() < 1e-9, "{direction}");
    }
    assert!(matches!(missing, Err(WorldError::Read { .. })));
}

#[test]
fn a_plan_with_a_misspelt_key_is_refused() {
    let text = "wall = [[[0.0, 0.0], [1.0, 0.0]]]";
    assert!(matches!(FloorPlan::from_toml(text), Err(WorldError::Toml(_))));
}
