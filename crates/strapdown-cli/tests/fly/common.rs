//! What the tests share: folders, config files and logs.

use std::fs;
use std::path::{Path, PathBuf};

use strapdown_cli::config::{
    ControllerConfig, ControllerKind, Date, EstimatorConfig, EstimatorKind, FlightConfig, GuidanceConfig, LegConfig,
    OrbitDirection, Output, SensorsConfig, SimulatorKind, SimulatorSource, StartConfig, VehicleConfig, VehicleKind,
    WindConfig,
};
use strapdown_cli::log::{LogItem, LogReader};

/// A new empty folder for the output of one test. Each test needs its own name.
pub(crate) fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fly").join(name);
    if folder.exists() {
        fs::remove_dir_all(&folder).unwrap();
    }
    fs::create_dir_all(&folder).unwrap();
    folder
}

/// The names of the files in `folder`, sorted.
pub(crate) fn names(folder: &Path) -> Vec<String> {
    let mut names: Vec<_> = fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort_unstable();
    names
}

pub(crate) fn read_log(path: &Path) -> Vec<LogItem> {
    LogReader::open(path).unwrap().collect::<Result<_, _>>().unwrap()
}

/// The config file of a flight with one leg of each kind, which writes to `output`. It states every key that has no
/// default, and a few others.
pub(crate) fn file(vehicle: VehicleKind, output: &Path) -> String {
    let (kind, speed, radius, north) = match vehicle {
        VehicleKind::Multirotor => ("multirotor", 5.0, 20.0, 30.0),
        VehicleKind::FixedWing => ("fixed-wing", 25.0, 120.0, 200.0),
    };
    format!(
        r#"
[source]
kind = "simulator"
seed = 7
date = 2026-06-21

[source.start]
latitude_deg = 45
longitude_deg = 10
height_m = 250
course_deg = 10.5

[source.wind]
kind = "gusts"
to_north_m_s = 1.5
to_east_m_s = -2
speed_at_20_feet_m_s = 2
height_above_ground_m = 50
airspeed_m_s = {speed}

[source.sensors]
gnss_delay_s = 0.1

[vehicle]
kind = "{kind}"

[estimator]
kind = "ukf"
baro = true
mag = true

[guidance]
kind = "vector-field"
approach_angle_deg = 50

[controller]
kind = "pid"

[[leg]]
kind = "line"
north_m = {north}
east_m = 5
height_m = 252
speed_m_s = {speed}

[[leg]]
kind = "orbit"
north_m = {north}
east_m = {radius}
height_m = 252
radius_m = {radius}
direction = "right"
turns = 0.1
speed_m_s = {speed}

[output]
folder = '{}'
"#,
        output.display()
    )
}

/// The config that [`file`] is about, made in code.
pub(crate) fn in_code(vehicle: VehicleKind, output: &Path) -> FlightConfig {
    let (speed_m_s, radius_m, north_m) = match vehicle {
        VehicleKind::Multirotor => (5.0, 20.0, 30.0),
        VehicleKind::FixedWing => (25.0, 120.0, 200.0),
    };
    FlightConfig {
        source: SimulatorSource {
            kind: SimulatorKind::Simulator,
            seed: 7,
            date: Date {
                year: 2026,
                month: 6,
                day: 21,
            },
            start: StartConfig {
                latitude_deg: 45.0,
                longitude_deg: 10.0,
                height_m: 250.0,
                course_deg: 10.5,
                speed_m_s: None,
            },
            wind: WindConfig::Gusts {
                to_north_m_s: 1.5,
                to_east_m_s: -2.0,
                speed_at_20_feet_m_s: 2.0,
                height_above_ground_m: 50.0,
                airspeed_m_s: speed_m_s,
            },
            sensors: SensorsConfig {
                gnss_delay_s: 0.1,
                ..SensorsConfig::default()
            },
        },
        vehicle: VehicleConfig { kind: vehicle },
        estimator: EstimatorConfig {
            baro: true,
            mag: true,
            ..EstimatorConfig::new(EstimatorKind::Ukf)
        },
        guidance: GuidanceConfig::VectorField {
            approach_angle_deg: Some(50.0),
            gain_per_m: None,
        },
        controller: ControllerConfig {
            kind: ControllerKind::Pid,
        },
        leg: vec![
            LegConfig::Line {
                north_m,
                east_m: 5.0,
                height_m: 252.0,
                speed_m_s,
            },
            LegConfig::Orbit {
                north_m,
                east_m: radius_m,
                height_m: 252.0,
                speed_m_s,
                radius_m,
                direction: OrbitDirection::Right,
                turns: 0.1,
            },
        ],
        output: Output::new(output.to_owned()),
    }
}

/// A flight of the default parts along one level line to the north, which takes so many seconds or a little more.
pub(crate) fn one_line(vehicle: VehicleKind, seconds: f64, output: &Path) -> FlightConfig {
    let speed_m_s = match vehicle {
        VehicleKind::Multirotor => 5.0,
        VehicleKind::FixedWing => 25.0,
    };
    let mut config = in_code(vehicle, output);
    config.source.start.course_deg = 0.0;
    config.source.wind = WindConfig::None;
    config.source.sensors = SensorsConfig::default();
    config.estimator = EstimatorConfig {
        baro: true,
        mag: true,
        ..EstimatorConfig::new(EstimatorKind::Ekf)
    };
    config.guidance = GuidanceConfig::LineOfSight { lookahead_m: None };
    config.controller.kind = ControllerKind::Geometric;
    config.leg = vec![LegConfig::Line {
        north_m: speed_m_s * seconds,
        east_m: 0.0,
        height_m: 250.0,
        speed_m_s,
    }];
    config
}
