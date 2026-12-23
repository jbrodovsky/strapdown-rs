//! The same flight again: from a file and from code, twice, and from its log.

use std::fs;
use std::path::Path;

use strapdown::{MeasurementReport, Micros, NavSolution, SensorSample};
use strapdown_cli::config::{
    ControllerKind, EstimatorConfig, EstimatorKind, FlightConfig, GuidanceConfig, Output, ReplayConfig, Source,
    VehicleKind,
};
use strapdown_cli::log::LogItem;
use strapdown_cli::{fly, replay};

use crate::common::{file, folder, in_code, one_line, read_log};

const VEHICLES: [VehicleKind; 2] = [VehicleKind::Multirotor, VehicleKind::FixedWing];
const OUTPUTS: [&str; 3] = ["flight.mcap", "track.svg", "height-airspeed.svg"];

fn assert_same_files(one: &Path, other: &Path) {
    for name in OUTPUTS {
        // Not with `assert_eq!`, which would print megabytes.
        let same = fs::read(one.join(name)).unwrap() == fs::read(other.join(name)).unwrap();
        assert!(same, "{name} differs");
    }
}

#[test]
fn code_and_file_give_the_same_bytes() {
    for vehicle in VEHICLES {
        let folder = folder(&format!("same_{vehicle:?}"));
        let (from_file, from_code) = (folder.join("file"), folder.join("code"));
        let path = folder.join("flight.toml");
        fs::write(&path, file(vehicle, &from_file)).unwrap();
        let config = FlightConfig::read(&path).unwrap();
        assert_eq!(config, in_code(vehicle, &from_file));
        let summary = fly::run(&config).unwrap();
        assert_eq!(fly::run(&in_code(vehicle, &from_code)).unwrap(), summary);
        assert_same_files(&from_file, &from_code);
    }
}

#[test]
fn another_seed_gives_another_flight() {
    let folder = folder("seeds");
    let mut config = one_line(VehicleKind::Multirotor, 1.0, &folder.join("one"));
    fly::run(&config).unwrap();
    config.source.seed = 8;
    config.output.folder = folder.join("other");
    fly::run(&config).unwrap();
    let log = |name: &str| fs::read(folder.join(name).join("flight.mcap")).unwrap();
    assert!(log("one") != log("other"));
}

/// The solutions and the reports in a log, each in their order.
fn navigation(log: &Path) -> (Vec<NavSolution>, Vec<MeasurementReport>) {
    let (mut solutions, mut reports) = (Vec::new(), Vec::new());
    for item in read_log(log) {
        match item {
            LogItem::Solution { solution, .. } => solutions.push(solution),
            LogItem::Report { report, .. } => reports.push(report),
            _ => {}
        }
    }
    (solutions, reports)
}

/// Flies as `config` says, and replays the log with the estimator of the flight.
fn check_replay(config: &FlightConfig, folder: &Path) {
    fly::run(config).unwrap();
    let flown = config.output.folder.join("flight.mcap");
    let replayed = ReplayConfig {
        source: Source::Recording {
            path: flown.clone(),
            date: Some(config.source.date),
        },
        estimator: vec![config.estimator.clone()],
        output: Output {
            folder: folder.join("replay"),
            ..config.output.clone()
        },
    };
    replay::run(&replayed).unwrap();
    let (solutions, reports) = navigation(&flown);
    let (replayed_solutions, replayed_reports) = navigation(&folder.join("replay/replay.mcap"));
    assert!(solutions.len() > 50 && reports.len() > 10);
    // `Debug` prints every bit of an `f64`.
    assert_eq!(format!("{solutions:?}"), format!("{replayed_solutions:?}"));
    assert_eq!(format!("{reports:?}"), format!("{replayed_reports:?}"));
}

/// The estimators of a flight: the two filters, with and without a barometer and a magnetometer.
fn estimators() -> impl Iterator<Item = EstimatorConfig> {
    let kinds = [EstimatorKind::Ekf, EstimatorKind::Ukf].into_iter();
    let sensors = [(false, false), (true, false), (false, true), (true, true)];
    kinds.flat_map(move |kind| {
        sensors.map(|(baro, mag)| EstimatorConfig {
            baro,
            mag,
            ..EstimatorConfig::new(kind)
        })
    })
}

#[test]
fn a_replay_of_a_flight_gives_the_same_navigation() {
    for (vehicle, estimator) in VEHICLES
        .into_iter()
        .flat_map(|vehicle| estimators().map(move |e| (vehicle, e)))
    {
        let name = format!(
            "replay_{vehicle:?}_{}_{}_{}",
            estimator.name(),
            estimator.baro,
            estimator.mag
        );
        let folder = folder(&name);
        let mut config = in_code(vehicle, &folder.join("flight"));
        config.estimator = estimator;
        check_replay(&config, &folder);
    }
}

/// The IMU has a sample every 4 ms, and the first fix comes 2 ms after the first interval. So with a delay of 2 ms, a fix
/// becomes available together with a sample, and goes before it. With an interval of 502 ms and no delay, each second one
/// is measured together with a sample, and goes after it.
#[test]
fn a_replay_is_the_same_if_a_fix_comes_with_a_sample() {
    for (interval, delay) in [(1.0, 0.002), (0.502, 0.0)] {
        let folder = folder(&format!("replay_together_{interval}"));
        let mut config = one_line(VehicleKind::Multirotor, 5.0, &folder.join("flight"));
        config.source.sensors.gnss_interval_s = interval;
        config.source.sensors.gnss_delay_s = delay;
        config.output.solution_interval_s = 0.0;
        check_replay(&config, &folder);

        let items = read_log(&config.output.folder.join("flight.mcap"));
        let with_a_sample = |item: &&LogItem| {
            matches!(item, LogItem::Event(event)
                if matches!(event.sample, SensorSample::Gnss(_)) && event.available_at.0.is_multiple_of(4_000))
        };
        assert!(items.iter().filter(with_a_sample).count() > 2, "{interval}");
    }
}

/// How the parts fly further than this is checked elsewhere.
#[test]
fn every_combination_of_parts_flies_its_first_second() {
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
    let mut flown = Vec::new();
    for vehicle in VEHICLES {
        for kind in [EstimatorKind::Ekf, EstimatorKind::Ukf] {
            for guidance in laws {
                for controller in [ControllerKind::Geometric, ControllerKind::Pid] {
                    let folder = folder(&format!("combination_{}", flown.len()));
                    let mut config = one_line(vehicle, 1.0, &folder);
                    config.estimator.kind = kind;
                    config.guidance = guidance;
                    config.controller.kind = controller;
                    let summary = fly::run(&config).unwrap();
                    let parts = format!("{vehicle:?}, {kind:?}, {guidance:?}, {controller:?}");
                    assert!(summary.duration >= Micros(900_000), "{parts}: {summary}");
                    assert!(summary.failures.is_empty(), "{parts}: {summary}");
                    flown.push(fs::read(folder.join("flight.mcap")).unwrap());
                }
            }
        }
    }
    // Each part makes a difference.
    assert_eq!(flown.len(), 32);
    for (index, log) in flown.iter().enumerate() {
        assert!(flown.iter().skip(index + 1).all(|other| other != log), "number {index}");
    }
}
