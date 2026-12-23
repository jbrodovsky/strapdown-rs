//! Whole missions along a planned route: the file, the room to loiter and to land, and the command.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use strapdown::uom::si::f64::Length;
use strapdown_autopilot::{
    FixedWing, FixedWingPilot, Manoeuvre, Manoeuvres, MissionItem, Multirotor, MultirotorPilot, PathPoint, aerosonde,
    x500,
};
use strapdown_cli::config::{FenceConfig, FenceKind, HillConfig, ItemConfig, MissionConfig, RouteConfig, VehicleKind};
use strapdown_cli::plan::plan_mission;

use crate::common::meters;

const BOTH: [VehicleKind; 2] = [VehicleKind::Multirotor, VehicleKind::FixedWing];

fn example_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/route.toml")
}

/// The example, for this `vehicle`.
fn example(vehicle: VehicleKind) -> RouteConfig {
    let mut config = RouteConfig::read(&example_path()).unwrap();
    config.vehicle.kind = vehicle;
    config
}

/// Refuses a manoeuvre that the pilot of this `vehicle` can't fly.
fn check(vehicle: VehicleKind, manoeuvre: &Manoeuvre) {
    let checked = match vehicle {
        VehicleKind::Multirotor => {
            let control = Multirotor::new(&x500::properties(), &x500::response()).unwrap();
            let pilot = MultirotorPilot::new(control, x500::manoeuvres()).unwrap();
            pilot.check(manoeuvre)
        }
        VehicleKind::FixedWing => {
            let aircraft = FixedWing::new(&aerosonde::properties(), &aerosonde::response()).unwrap();
            let pilot = FixedWingPilot::new(aircraft, aerosonde::procedures()).unwrap();
            pilot.check(manoeuvre)
        }
    };
    assert_eq!(checked, Ok(()), "{vehicle:?}: {manoeuvre:?}");
}

/// The places of a mission, with their heights above the ellipsoid.
fn places(mission: &MissionConfig, start_height: f64) -> Vec<PathPoint> {
    let place = |item: &MissionItem| {
        let zero = Length::default();
        let (north, east, height) = match *item {
            MissionItem::TakeOff { height } => (zero, zero, height),
            MissionItem::Waypoint { north, east, height } => (north, east, height),
            _ => return None,
        };
        let height = meters(start_height) + height;
        Some(PathPoint { north, east, height })
    };
    mission.mission().unwrap().items().iter().filter_map(place).collect()
}

#[test]
fn the_example_gives_a_mission_that_each_vehicle_can_fly() {
    for vehicle in BOTH {
        let config = example(vehicle);
        let mission = plan_mission(&config).unwrap();
        println!("{vehicle:?}:\n{mission}");
        assert_eq!(mission.fence, config.fence);
        assert_eq!(mission.item.first(), Some(&ItemConfig::TakeOff { height_m: 60.0 }));
        let end = [
            ItemConfig::Waypoint {
                north_m: 3_500.0,
                east_m: 500.0,
                height_m: 120.0,
            },
            ItemConfig::Loiter {
                seconds: 60.0,
                radius_m: 200.0,
            },
            ItemConfig::Return {},
            ItemConfig::Land {},
        ];
        assert!(mission.item.ends_with(&end));

        let places = places(&mission, 250.0);
        assert!(places.len() > 2, "nothing was in the way");
        for leg in places.windows(2) {
            let (from, to) = (leg[0], leg[1]);
            check(vehicle, &Manoeuvre::Line { from, to });
            check(vehicle, &Manoeuvre::Line { from: to, to: from });
            for fence in mission.geofences().unwrap() {
                assert!(fence.allows(from.into()));
                assert!(fence.distance_from_border(from.into(), to.into()) > meters(20.0));
            }
        }
    }
}

#[test]
fn a_file_gives_the_same_mission_again() {
    let mission = plan_mission(&example(VehicleKind::FixedWing)).unwrap();
    assert_eq!(toml::from_str::<MissionConfig>(&mission.to_string()).unwrap(), mission);
}

/// A steep climb uses all that the vehicle can do. When its places are rounded for the file, it must not get steeper.
#[test]
fn rounding_does_not_make_a_climb_too_steep() {
    for vehicle in BOTH {
        for height in [700.0, 700.123_4, 811.111_1, 950.505_5] {
            let mut config = example(vehicle);
            config.goal.height_m = height;
            let mission = plan_mission(&config).unwrap();
            for leg in places(&mission, 250.0).windows(2) {
                let (from, to) = (leg[0], leg[1]);
                check(vehicle, &Manoeuvre::Line { from, to });
                check(vehicle, &Manoeuvre::Line { from: to, to: from });
            }
        }
    }
}

/// Checks that there is no mission, and that the message has these `parts`.
#[track_caller]
fn refused(config: &RouteConfig, parts: &[&str]) {
    let message = plan_mission(config).unwrap_err().to_string();
    println!("{message}");
    for part in parts {
        assert!(message.contains(part), "no {part:?} in: {message}");
    }
}

fn square(center: [f64; 2], half: f64) -> FenceConfig {
    let corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    FenceConfig {
        kind: FenceKind::KeepOut,
        corners_m: corners
            .map(|corner| [0, 1].map(|axis| center[axis] + half * corner[axis]))
            .to_vec(),
    }
}

/// The aircraft needs 185 m to turn. With the radius of its circle, that is 385 m, and the fence is 300 m from the goal.
#[test]
fn an_aircraft_needs_room_to_circle_round_the_goal() {
    let beside_the_goal = |vehicle| {
        let mut config = example(vehicle);
        config.fence = vec![square([3_500.0, 900.0], 100.0)];
        config
    };
    refused(
        &beside_the_goal(VehicleKind::FixedWing),
        &["the circle round the goal", "fence 1", "300.0 m", "385.0 m"],
    );
    assert!(plan_mission(&beside_the_goal(VehicleKind::Multirotor)).is_ok());
}

/// The aircraft comes down from its last circle wherever the wind wants it to. The x500 comes straight down.
#[test]
fn an_aircraft_needs_a_wide_and_level_place_to_land() {
    let with = |vehicle, fence: Vec<FenceConfig>, hill: Vec<HillConfig>| {
        let mut config = example(vehicle);
        (config.fence, config.hill) = (fence, hill);
        config
    };
    let area = "the area round the start";
    let fence = square([0.0, -700.0], 50.0);
    refused(
        &with(VehicleKind::FixedWing, vec![fence.clone()], Vec::new()),
        &[area, "fence 1", "650.0 m"],
    );
    // Its foot is 500 m away.
    let hill = HillConfig {
        north_m: -300.0,
        east_m: -600.0,
        height_m: 25.0,
        width_m: 400.0,
    };
    refused(
        &with(VehicleKind::FixedWing, Vec::new(), vec![hill]),
        &[area, "isn't level", "25.0 m higher"],
    );
    assert!(plan_mission(&with(VehicleKind::Multirotor, vec![fence], vec![hill])).is_ok());
}

#[test]
fn numbers_that_can_not_be_are_refused() {
    let refused_with = |change: fn(&mut RouteConfig), parts: &[&str]| {
        let mut config = example(VehicleKind::FixedWing);
        change(&mut config);
        refused(&config, parts);
    };
    refused_with(|config| config.goal.loiter_s = 0.0, &["item 3", "duration"]);
    refused_with(|config| config.goal.height_m = f64::NAN, &["item 2", "finite"]);
    refused_with(|config| config.start.take_off_height_m = -60.0, &["item 1", "height"]);
    refused_with(|config| config.goal.north_m = 9_000.0, &["the goal", "map"]);
    refused_with(|config| config.hill[0].width_m = 0.0, &["hill 1"]);
    refused_with(
        |config| config.fence[0].corners_m.truncate(2),
        &["number 1", "3 corners"],
    );
    refused_with(|config| config.wind_m_s = -1.0, &["wind speed"]);
    refused_with(|config| config.clearance_m = 0.0, &["clearance"]);
    refused_with(
        |config| config.start.height_above_ellipsoid_m = 6_000.0,
        &["the speed", "6060 m above the ellipsoid"],
    );
}

fn strapdown_plan(route: &Path, output: &Path) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_strapdown"));
    command.arg("plan").arg(route).arg("-o").arg(output);
    command.output().unwrap()
}

#[test]
fn the_command_writes_the_mission_or_leaves_the_old_one() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("plan-command");
    fs::create_dir_all(&folder).unwrap();
    let output = folder.join("mission.toml");
    let done = strapdown_plan(&example_path(), &output);
    let printed = String::from_utf8(done.stdout).unwrap();
    assert!(done.status.success() && printed.contains("km to the goal"), "{printed}");
    let mission = MissionConfig::read(&output).unwrap();
    assert_eq!(mission, plan_mission(&example(VehicleKind::FixedWing)).unwrap());

    let bad_route = folder.join("route.toml");
    let text = fs::read_to_string(example_path()).unwrap();
    fs::write(&bad_route, text.replace("height_m = 120", "height_m = 10")).unwrap();
    let failed = strapdown_plan(&bad_route, &output);
    let message = String::from_utf8(failed.stderr).unwrap();
    assert!(!failed.status.success() && message.contains("the goal"), "{message}");
    assert_eq!(MissionConfig::read(&output).unwrap(), mission);
    fs::remove_dir_all(&folder).unwrap();
}
