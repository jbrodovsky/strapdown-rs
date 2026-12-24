//! The demo: one mission file, flown by both vehicles from the ground to the ground, within the limits of the design.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::fs;
use std::path::{Path, PathBuf};
use std::{panic, thread};

use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::uom::si::{angle, length, velocity};
use strapdown::{Geodetic, Micros, SensorSample, TangentPlane};
use strapdown_autopilot::{Manoeuvre, Mode, Place};
use strapdown_cli::config::{
    ControllerConfig, ControllerKind, Date, EstimatorConfig, EstimatorKind, FlightConfig, GuidanceConfig,
    MissionSource, OutageConfig, Output, ReplayConfig, RouteConfig, SensorsConfig, SimulatorKind, SimulatorSource,
    Source, StartConfig, VehicleConfig, VehicleKind, WindConfig,
};
use strapdown_cli::fly::{self, BadEnd, FlightError, FlightPart, FlightSummary, StageSummary};
use strapdown_cli::import::{self, Stamps, TableOptions};
use strapdown_cli::log::{LogItem, LogReader};
use strapdown_cli::plan::plan_mission;
use strapdown_cli::replay;

const VEHICLES: [VehicleKind; 2] = [VehicleKind::Multirotor, VehicleKind::FixedWing];

/// A new empty folder for the output of one test.
fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("demo").join(name);
    if folder.exists() {
        fs::remove_dir_all(&folder).unwrap();
    }
    fs::create_dir_all(&folder).unwrap();
    folder
}

fn demo_folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/demo")
}

/// The demo of the vehicle, but into a folder of the test. Tests run in the folder of the crate, so the path of the
/// mission is another one too.
fn demo(vehicle: VehicleKind, output: &Path) -> FlightConfig {
    let name = match vehicle {
        VehicleKind::Multirotor => "multirotor.toml",
        VehicleKind::FixedWing => "fixed-wing.toml",
    };
    let mut config = FlightConfig::read(&demo_folder().join(name)).unwrap();
    let mission = config.mission.as_mut().unwrap();
    assert_eq!(mission.file, Path::new("examples/demo/mission.toml"));
    mission.file = demo_folder().join("mission.toml");
    config.output.folder = output.to_owned();
    config
}

fn read_log(path: &Path) -> Vec<LogItem> {
    LogReader::open(path)
        .unwrap()
        .map(|record| record.unwrap().item)
        .collect()
}

/// The limits of the design for the mission.
struct Limits {
    /// In metres RMS.
    cross_track: f64,
    /// From the place or the circle, in metres.
    loiter: f64,
    /// In metres.
    along: f64,
    across: f64,
    /// In m/s.
    sink_rate: f64,
}

const fn limits(vehicle: VehicleKind) -> Limits {
    match vehicle {
        VehicleKind::Multirotor => Limits {
            cross_track: 2.0,
            loiter: 3.0,
            along: 3.0,
            across: 3.0,
            sink_rate: 1.0,
        },
        VehicleKind::FixedWing => Limits {
            cross_track: 3.0,
            loiter: 5.0,
            along: 60.0,
            across: 10.0,
            sink_rate: 1.5,
        },
    }
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// Checks everything that the design asks of the mission.
fn check(vehicle: VehicleKind, summary: &FlightSummary) {
    let limits = limits(vehicle);
    let mission = summary.mission.as_ref().unwrap();
    assert!(mission.failsafes.is_empty(), "{summary}");
    assert!(summary.failures.is_empty(), "{summary}");

    let items: Vec<_> = mission
        .stages
        .iter()
        .map(|part| (part.stage.mode, part.stage.item))
        .collect();
    let expected = [
        (Mode::TakeOff, 1), // It waits,
        (Mode::TakeOff, 1), // and takes off.
        (Mode::Mission, 2),
        (Mode::Mission, 3),
        (Mode::Return, 2),
        (Mode::Land, 1),
    ];
    assert_eq!(items, expected, "{summary}");

    for StageSummary { stage, distance, .. } in &mission.stages {
        match (stage.manoeuvre, distance) {
            (Manoeuvre::Line { .. }, Some(distance)) => {
                assert!(distance.rms < meters(limits.cross_track), "{summary}");
            }
            (Manoeuvre::Loiter { .. }, distance) => {
                assert!(distance.unwrap().largest < meters(limits.loiter), "{summary}");
            }
            _ => {}
        }
    }
    let [.., there, loiter, back, _] = &mission.stages[..] else {
        panic!("{summary}");
    };
    assert!(back.distance.is_some(), "{summary}");
    assert!(loiter.end.since(there.end).unwrap() >= Micros(60_000_000), "{summary}");

    let touchdown = mission.touchdown.unwrap();
    assert!(touchdown.along.unwrap().abs() < meters(limits.along), "{summary}");
    assert!(touchdown.across.unwrap().abs() < meters(limits.across), "{summary}");
    let most = Velocity::new::<velocity::meter_per_second>(limits.sink_rate);
    assert!(touchdown.sink_rate < most, "{summary}");
    if vehicle == VehicleKind::FixedWing {
        assert!(touchdown.bank.get::<angle::degree>().abs() < 10.0, "{summary}");
    }
}

/// The outage must be over before the vehicle is at the waypoint, and begin when it is on its way.
fn check_outage(summary: &FlightSummary) {
    let outage = summary.outage.unwrap();
    let stages = &summary.mission.as_ref().unwrap().stages;
    let [_, take_off, way_there, ..] = stages.as_slice() else {
        panic!("{summary}");
    };
    assert!(outage.begin > take_off.end, "{summary}");
    assert!(outage.end < way_there.end, "{summary}");
    assert_eq!(outage.end.since(outage.begin), Some(Micros(30_000_000)));
    assert!(outage.standard_deviations < 3.0, "{summary}");
    // Without fixes the position gets worse, or nothing was withheld.
    assert!(outage.position_error > meters(5.0), "{summary}");
}

#[test]
fn both_vehicles_fly_the_demo_within_the_limits() {
    for vehicle in VEHICLES {
        let folder = folder(&format!("{vehicle:?}"));
        let config = demo(vehicle, &folder);
        assert_eq!(fly::warning(&config).unwrap(), None);
        let summary = fly::run(&config).unwrap();
        println!("{summary}\n");
        check(vehicle, &summary);
        check_outage(&summary);

        for plot in ["track.svg", "height-airspeed.svg"] {
            assert!(fs::read_to_string(folder.join(plot)).unwrap().starts_with("<svg"));
        }
        let outage = summary.outage.unwrap();
        let mut fixes = 0;
        for item in read_log(&folder.join("flight.mcap")) {
            if let LogItem::Event(event) = item
                && matches!(event.sample, SensorSample::Gnss(_))
            {
                fixes += 1;
                assert!(!(outage.begin..outage.end).contains(&event.measured_at));
            }
        }
        assert!(fixes > 100);
    }
}

/// The same kind of mission as the demo's, with a forbidden area between the start and the waypoint, and a way round it from
/// the planner. The waypoint of the demo is too close for that: an aircraft needs about a kilometre of room to land.
#[test]
fn both_vehicles_fly_a_planned_mission_round_a_forbidden_area() {
    for vehicle in VEHICLES {
        let folder = folder(&format!("planned_{vehicle:?}"));
        let mut config = demo(vehicle, &folder);
        let mut route = RouteConfig::read(&demo_folder().join("../route.toml")).unwrap();
        route.vehicle.kind = vehicle;
        assert_eq!(route.start.height_above_ellipsoid_m, config.source.start.height_m);
        let planned = plan_mission(&route).unwrap();
        let path = folder.join("mission.toml");
        fs::write(&path, planned.to_string()).unwrap();
        config.mission = Some(MissionSource { file: path });

        let summary = fly::run(&config).unwrap();
        println!("{summary}\n");
        let mission = summary.mission.as_ref().unwrap();
        assert!(mission.failsafes.is_empty() && mission.touchdown.is_some(), "{summary}");
        let forbidden = planned.geofences().unwrap()[0];
        let track = true_track(&folder.join("flight.mcap"));
        assert!(track.len() > 1_000);
        assert!(track.iter().all(|place| forbidden.allows(*place)));
    }
}

/// Where the vehicle truly was at each moment, from where it stood.
fn true_track(log: &Path) -> Vec<Place> {
    let truths = read_log(log).into_iter().filter_map(|item| match item {
        LogItem::Truth(truth) => Some(truth.state.position),
        _ => None,
    });
    let positions: Vec<_> = truths.collect();
    let plane = TangentPlane::new(Geodetic::from_ecef(&positions[0]).unwrap());
    let place = |position| {
        let local = plane.to_local(position).get::<length::meter>();
        Place {
            north: meters(local.x),
            east: meters(local.y),
        }
    };
    positions.iter().map(place).collect()
}

/// In the demo, the aircraft has no GNSS for nearly the whole way to the waypoint. So this shows that it follows the line.
#[test]
fn the_aircraft_reaches_its_line_on_the_way_there_too() {
    let mut config = demo(VehicleKind::FixedWing, &folder("no_outage"));
    config.source.sensors.gnss_outage = None;
    let summary = fly::run(&config).unwrap();
    check(VehicleKind::FixedWing, &summary);
    assert_eq!(summary.outage, None);
    assert!(
        summary.mission.as_ref().unwrap().stages[2].distance.is_some(),
        "{summary}"
    );
}

type Parts = (VehicleKind, EstimatorKind, GuidanceConfig, ControllerKind);

fn combinations() -> Vec<Parts> {
    let laws = [
        GuidanceConfig::VectorField {
            approach_angle_deg: None,
            gain_per_m: None,
        },
        GuidanceConfig::LineOfSight { lookahead_m: None },
        GuidanceConfig::IntegralLineOfSight {
            lookahead_m: None,
            integral_gain_m_s: None,
        },
        GuidanceConfig::PurePursuit { lookahead_m: None },
    ];
    let mut combinations = Vec::new();
    for vehicle in VEHICLES {
        for estimator in [EstimatorKind::Ekf, EstimatorKind::Ukf] {
            for law in laws {
                for controller in [ControllerKind::Geometric, ControllerKind::Pid] {
                    combinations.push((vehicle, estimator, law, controller));
                }
            }
        }
    }
    combinations
}

/// Flies `parts`, and says what is wrong with the flight.
fn fly_combination(parts: &Parts, folder: &Path) -> Option<String> {
    let (vehicle, estimator, guidance, controller) = *parts;
    let mut config = demo(vehicle, folder);
    config.estimator.kind = estimator;
    config.guidance = guidance;
    config.controller.kind = controller;
    config.output.solution_interval_s = 10.0;
    let flight = panic::catch_unwind(|| {
        let summary = fly::run(&config).unwrap();
        check(vehicle, &summary);
        check_outage(&summary);
    });
    fs::remove_dir_all(folder).unwrap();
    flight.err().map(|_| format!("{parts:?}"))
}

#[test]
fn all_32_combinations_fly_the_demo_within_the_limits() {
    let combinations = combinations();
    assert_eq!(combinations.len(), 32);
    let threads = thread::available_parallelism().map_or(1, |threads| threads.get().min(4));
    let failed: Vec<String> = thread::scope(|scope| {
        // Every worker is started before the first is waited for.
        let mut workers = Vec::new();
        for first in 0..threads {
            let mine = combinations.iter().enumerate().skip(first).step_by(threads);
            let fly = |(number, parts)| fly_combination(parts, &folder(&format!("combination_{number}")));
            workers.push(scope.spawn(move || mine.filter_map(fly).collect::<Vec<_>>()));
        }
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    });
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The demo of the multirotor, made in code.
fn in_code(output: &Path) -> FlightConfig {
    FlightConfig {
        source: SimulatorSource {
            kind: SimulatorKind::Simulator,
            seed: 1,
            date: Date {
                year: 2026,
                month: 6,
                day: 21,
            },
            start: StartConfig {
                latitude_deg: 45.0,
                longitude_deg: 10.0,
                height_m: 250.0,
                course_deg: 0.0,
                speed_m_s: None,
            },
            wind: WindConfig::Steady {
                to_north_m_s: -5.0,
                to_east_m_s: 3.75,
            },
            sensors: SensorsConfig {
                gnss_outage: Some(OutageConfig {
                    begin_s: 100.0,
                    duration_s: 30.0,
                }),
                ..SensorsConfig::default()
            },
        },
        vehicle: VehicleConfig {
            kind: VehicleKind::Multirotor,
        },
        estimator: EstimatorConfig {
            accel_noise_m_s2_per_sqrt_hz: 8.6e-3,
            gyro_noise_rad_s_per_sqrt_hz: 1.2e-3,
            accel_bias_walk_m_s2_per_sqrt_s: 1e-4,
            gyro_bias_walk_rad_s_per_sqrt_s: 1e-6,
            gnss_lever_arm_m: [0.0, 0.0, -0.1],
            baro: true,
            baro_bias_walk_m_per_sqrt_h: Some(12.0),
            mag: true,
            ..EstimatorConfig::new(EstimatorKind::Ekf)
        },
        guidance: GuidanceConfig::VectorField {
            approach_angle_deg: None,
            gain_per_m: None,
        },
        controller: ControllerConfig {
            kind: ControllerKind::Geometric,
        },
        leg: Vec::new(),
        mission: Some(MissionSource {
            file: demo_folder().join("mission.toml"),
        }),
        output: Output::new(output.to_owned()),
    }
}

/// Also, a replay of the flight's log with the same estimator gives the same solutions and reports.
#[test]
fn code_and_file_give_the_same_bytes_and_so_does_a_replay() {
    let folder = folder("same");
    let (from_file, from_code) = (folder.join("file"), folder.join("code"));
    let config = demo(VehicleKind::Multirotor, &from_file);
    assert_eq!(config, in_code(&from_file));
    let summary = fly::run(&config).unwrap();
    assert_eq!(fly::run(&in_code(&from_code)).unwrap(), summary);
    for name in ["flight.mcap", "track.svg", "height-airspeed.svg"] {
        // Not with `assert_eq!`, which would print megabytes.
        let same = fs::read(from_file.join(name)).unwrap() == fs::read(from_code.join(name)).unwrap();
        assert!(same, "{name} differs");
    }

    let flown = from_file.join("flight.mcap");
    replay::run(&ReplayConfig {
        source: Source::Recording {
            path: flown.clone(),
            date: Some(config.source.date),
            align: false,
        },
        estimator: vec![config.estimator],
        output: Output::new(folder.join("replay")),
    })
    .unwrap();
    let navigation = |log: &Path| {
        let mut items = read_log(log);
        items.retain(|item| matches!(item, LogItem::Solution { .. } | LogItem::Report { .. }));
        items
    };
    let (flown, replayed) = (navigation(&flown), navigation(&folder.join("replay/replay.mcap")));
    assert!(flown.len() > 1_000);
    assert_eq!(flown.len(), replayed.len());
    for (one, other) in flown.iter().zip(&replayed) {
        // `Debug` prints every bit of an `f64`.
        assert_eq!(format!("{one:?}"), format!("{other:?}"));
    }
}

/// The shipped recording of a phone, with the estimator of the demo. Only what a recording must state for itself is
/// another: the noise of the phone, where its antenna is, and that the table has no barometer and no magnetometer.
#[test]
fn the_estimator_of_the_demo_replays_a_real_recording() {
    let folder = folder("recording");
    let table = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/test_data.csv");
    let log = folder.join("test_data.mcap");
    let options = TableOptions {
        stamps: Stamps::Start,
        fix_offset: strapdown::uom::si::f64::Time::new::<strapdown::uom::si::time::second>(0.805),
    };
    import::to_file(&table, &log, |out| import::table(&table, options, out)).unwrap();

    let phone = EstimatorConfig::new(EstimatorKind::Ekf);
    let estimator = EstimatorConfig {
        accel_noise_m_s2_per_sqrt_hz: phone.accel_noise_m_s2_per_sqrt_hz,
        gyro_noise_rad_s_per_sqrt_hz: phone.gyro_noise_rad_s_per_sqrt_hz,
        accel_bias_walk_m_s2_per_sqrt_s: phone.accel_bias_walk_m_s2_per_sqrt_s,
        gyro_bias_walk_rad_s_per_sqrt_s: phone.gyro_bias_walk_rad_s_per_sqrt_s,
        gnss_lever_arm_m: phone.gnss_lever_arm_m,
        baro: false,
        baro_bias_walk_m_per_sqrt_h: None,
        mag: false,
        ..demo(VehicleKind::Multirotor, &folder).estimator
    };
    let summaries = replay::run(&ReplayConfig {
        source: Source::Recording {
            path: log,
            date: None,
            align: false,
        },
        estimator: vec![estimator],
        output: Output::new(folder.join("replay")),
    })
    .unwrap();
    println!("{}", replay::summary_table(&summaries));
    assert_eq!(summaries[0].warning(), None);
}

fn refused(change: impl FnOnce(&mut FlightConfig), parts: &[&str]) {
    let folder = folder("refused").join("out");
    let mut config = demo(VehicleKind::Multirotor, &folder);
    change(&mut config);
    let message = fly::run(&config).unwrap_err().to_string();
    println!("{message}\n");
    for part in parts {
        assert!(message.contains(part), "no {part} in: {message}");
    }
    assert!(!folder.exists());
}

#[test]
fn what_cannot_be_flown_is_refused_before_anything_is_written() {
    refused(
        |config| {
            config.leg.push(strapdown_cli::config::LegConfig::Line {
                north_m: 10.0,
                east_m: 0.0,
                height_m: 250.0,
                speed_m_s: 1.0,
            });
        },
        &["[mission]", "[[leg]]"],
    );
    let nowhere = |config: &mut FlightConfig| config.mission.as_mut().unwrap().file = PathBuf::from("no.toml");
    refused(nowhere, &["no.toml"]);
    refused(
        |config| config.source.start.speed_m_s = Some(5.0),
        &["speed_m_s", "at rest"],
    );
    let outage = |begin_s, duration_s| {
        move |config: &mut FlightConfig| {
            config.source.sensors.gnss_outage = Some(OutageConfig { begin_s, duration_s });
        }
    };
    refused(outage(-1.0, 30.0), &["[source.sensors]", "gnss_outage.begin_s"]);
    refused(outage(1.0, 0.0), &["[source.sensors]", "gnss_outage.duration_s"]);
    refused(outage(1.0, f64::NAN), &["[source.sensors]", "gnss_outage.duration_s"]);
}

#[test]
fn an_item_or_a_fence_that_cannot_be_is_named() {
    let folder = folder("bad_mission");
    let good = fs::read_to_string(demo_folder().join("mission.toml")).unwrap();
    for (from, to, parts) in [
        ("height_m = 60", "height_m = -60", ["mission.toml", "item 1"]),
        ("[[-1500, -1500], ", "[", ["mission.toml", "[[fence]]"]),
    ] {
        let path = folder.join("mission.toml");
        let bad = good.replacen(from, to, 1);
        assert_ne!(good, bad);
        // Two corners are no area.
        fs::write(&path, bad.replace("[2500, 1500], ", "")).unwrap();
        let mut config = demo(VehicleKind::Multirotor, &folder.join("out"));
        config.mission = Some(MissionSource { file: path });
        let message = fly::run(&config).unwrap_err().to_string();
        for part in parts {
            assert!(message.contains(part), "no {part} in: {message}");
        }
    }
}

/// How a flight ends that never gets off the ground.
#[test]
fn a_vehicle_that_never_gets_ready_says_why() {
    let folder = folder("not_ready");
    let mut config = demo(VehicleKind::FixedWing, &folder);
    config.source.sensors.gnss = false;
    let error = fly::run(&config).unwrap_err();
    let message = error.to_string();
    for part in ["on the ground", "GNSS", "failed-flight.mcap"] {
        assert!(message.contains(part), "no {part} in: {message}");
    }
    let FlightError::EndedBadly {
        part: FlightPart::OnTheGround,
        cause: BadEnd::NotReady { reasons: Some(_) },
        summary,
        ..
    } = error
    else {
        panic!("{message}");
    };
    assert_eq!(summary.duration, Micros(0));
    assert_eq!(summary.mission.unwrap().stages, []);
}

/// Nothing in the summary would show it otherwise, because the vehicle bounces and flies on.
#[test]
fn a_flight_into_the_ground_ends_there() {
    let folder = folder("into_the_ground");
    let mission = fs::read_to_string(demo_folder().join("mission.toml")).unwrap();
    let path = folder.join("mission.toml");
    let low = mission.replacen("height_m = 100", "height_m = 0.05", 1);
    assert_ne!(mission, low);
    fs::write(&path, low).unwrap();
    let mut config = demo(VehicleKind::Multirotor, &folder);
    config.mission = Some(MissionSource { file: path });
    let error = fly::run(&config).unwrap_err();
    assert!(error.to_string().contains("hit the ground at"), "{error}");
    let FlightError::EndedBadly { part, .. } = error else {
        panic!("{error}");
    };
    assert!(matches!(part, FlightPart::Item(2 | 3)), "{part:?}");
}
