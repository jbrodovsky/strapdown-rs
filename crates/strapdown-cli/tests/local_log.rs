//! Logs of a vehicle that is nowhere on the Earth.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::fs::{self, File};
use std::path::{Path, PathBuf};

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Velocity};
use strapdown::uom::si::{angle, angular_velocity, length, velocity};
use strapdown::{
    DifferentialDrive, Estimator, Micros, PlanarConfig, PlanarNavigator, PlanarPose, PlanarStart, Plant, SensorSource,
    SourceId, StartBiases, StartSigmas, StartState, TangentPlane, Vec3,
};
use strapdown_cli::config::{EstimatorConfig, EstimatorKind, Output, ReplayConfig, Source};
use strapdown_cli::log::{FlightTruth, LogError, LogItem, LogReader, LogWriter, repair};
use strapdown_cli::replay::{NamedEstimator, ReplayError, replay_estimators, run};
use strapdown_cli::score::{Withhold, score_withheld};
use strapdown_physics::{
    DifferentialRover, ImuErrors, OdometryErrors, PoseErrors, RoverConfig, Seed, SensorErrors, SensorSuite,
    SimulatedPlant, VehicleId,
};

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn scratch(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("local_{name}"))
}

/// A plane at the origin of its frame, and one that is so far from it that it could be a place on the Earth.
fn planes() -> [TangentPlane; 2] {
    let far = Vec3::earth_fixed::<length::kilometer>(500.0, 4_600.0, 0.1);
    [TangentPlane::local(), TangentPlane::local_at(far).unwrap()]
}

fn write_log(path: &Path, items: &[LogItem]) {
    let mut writer = LogWriter::start_local(path, File::create(path).unwrap()).unwrap();
    for item in items {
        writer.write(VehicleId(0), item).unwrap();
    }
    writer.finish().unwrap();
}

/// The items of a log, which has to be local.
fn read_log(path: &Path) -> Vec<LogItem> {
    let reader = LogReader::open(path).unwrap();
    assert!(reader.is_local());
    reader.map(|record| record.unwrap().item).collect()
}

/// `Debug` tells every `f64` from any other, and keeps the sign of zero.
fn assert_same_bits(read: &[LogItem], written: &[LogItem]) {
    assert_eq!(format!("{read:?}"), format!("{written:?}"));
}

fn navigator(plane: TangentPlane) -> PlanarNavigator {
    let start = PlanarStart {
        time: Micros(0),
        pose: PlanarPose::default(),
        position_sigma: meters(0.01),
        heading_sigma: Angle::new::<angle::degree>(1.0),
    };
    PlanarNavigator::new(PlanarConfig::new(plane), start).unwrap()
}

fn sensors() -> SensorErrors {
    let speed = Velocity::new::<velocity::meter_per_second>;
    SensorErrors {
        odometry: [
            Some(OdometryErrors {
                source: SourceId(1),
                forward: Some(speed(0.01)),
                right: Some(speed(0.01)),
                turn_rate: Some(AngularVelocity::new::<angular_velocity::radian_per_second>(0.05)),
                speed_scale: 0.005,
                turn_scale: 0.005,
                interval: Micros(20_000),
                first_at: Micros(0),
                delay: Micros(0),
            }),
            None,
        ],
        pose: Some(PoseErrors {
            source: SourceId(2),
            position: meters(0.005),
            heading: Some(Angle::new::<angle::degree>(0.5)),
            lever_arm: Vec3::zeros(),
            interval: Micros(100_000),
            first_at: Micros(0),
            delay: Micros(30_000),
        }),
        ..SensorErrors::new(ImuErrors::bmi088())
    }
}

/// Everything that a robot logs that drives on `plane` for five seconds.
fn drive(plane: TangentPlane) -> Vec<LogItem> {
    let wheels = DifferentialDrive::new(meters(0.033), meters(0.16)).unwrap();
    let suite = SensorSuite::new(sensors(), Seed::single(5)).unwrap();
    let config = RoverConfig::new(plane, wheels);
    let mut rover = DifferentialRover::new(config, suite, Micros(0), PlanarPose::default()).unwrap();
    let forward = Velocity::new::<velocity::meter_per_second>(0.5);
    let turn_rate = AngularVelocity::new::<angular_velocity::radian_per_second>(0.4);
    rover.command(&wheels.wheel_rates(forward, turn_rate)).unwrap();
    let mut navigator = navigator(plane);
    let mut items = vec![LogItem::Start(start(&navigator))];
    for now in (0..=5_000_000).step_by(10_000).skip(1).map(Micros) {
        rover.advance(now).unwrap();
        while let Some(event) = rover.next().unwrap() {
            items.push(LogItem::Event(event));
            let mut reports = Vec::new();
            navigator.handle(&event, &mut |report| reports.push(report)).unwrap();
            items.extend(reports.into_iter().map(|report| LogItem::Report {
                name: "planar".to_owned(),
                report,
            }));
        }
        let state = rover.true_state();
        items.push(LogItem::Solution {
            name: "planar".to_owned(),
            solution: navigator.solution(),
        });
        items.push(LogItem::Truth(FlightTruth {
            time: now,
            state,
            airspeed: state.velocity.norm(),
        }));
    }
    items
}

fn start(navigator: &PlanarNavigator) -> StartState {
    let solution = navigator.solution();
    StartState {
        time: solution.time,
        position: solution.position,
        velocity: solution.velocity,
        attitude: solution.attitude,
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: meters(0.01),
            velocity: Velocity::default(),
            tilt: Angle::default(),
            heading: Angle::new::<angle::degree>(1.0),
            accel_bias: strapdown::uom::si::f64::Acceleration::default(),
            gyro_bias: AngularVelocity::default(),
            baro_bias: Length::default(),
            mag_bias: strapdown::uom::si::f64::MagneticFluxDensity::default(),
        },
    }
}

#[test]
fn every_number_survives_the_round_trip() {
    for (plane, name) in planes().into_iter().zip(["round_trip.mcap", "round_trip_far.mcap"]) {
        let mut items = drive(plane);
        // Numbers that are easily lost: a negative zero, and the smallest one.
        let mut first = start(&navigator(plane));
        first.position = Vec3::from_si(Vector3::new(-0.0, 5e-324, 1.0 / 3.0));
        items.push(LogItem::Start(first));
        let path = scratch(name);
        write_log(&path, &items);
        assert_same_bits(&read_log(&path), &items);
    }
}

#[test]
fn only_a_log_that_says_so_is_local() {
    let path = scratch("not_local.mcap");
    let writer = LogWriter::create(&path).unwrap();
    writer.finish().unwrap();
    assert!(!LogReader::open(&path).unwrap().is_local());
}

#[test]
fn a_repaired_log_is_still_local() {
    let (cut, repaired) = (scratch("cut.mcap"), scratch("repaired.mcap"));
    write_log(&cut, &drive(TangentPlane::local()));
    let bytes = fs::read(&cut).unwrap();
    fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
    repair(&cut, &repaired).unwrap();
    assert!(read_log(&repaired).len() > 100);
}

#[test]
fn a_planar_navigator_can_be_replayed() {
    for (plane, name) in planes().into_iter().zip(["replayed", "replayed_far"]) {
        let (items, log) = (drive(plane), scratch(&format!("{name}.mcap")));
        write_log(&log, &items);
        let folder = scratch(name);
        let again = NamedEstimator::new("again", |_: &StartState| Ok(Box::new(navigator(plane))));
        replay_estimators(&log, vec![again], &Output::new(folder.clone())).unwrap();

        let last = |items: &[LogItem]| {
            items.iter().rev().find_map(|item| match item {
                LogItem::Solution { solution, .. } => Some(*solution),
                _ => None,
            })
        };
        let replayed = read_log(&folder.join("replay.mcap"));
        assert_eq!(last(&replayed).unwrap(), last(&items).unwrap());
        let plot = fs::read_to_string(folder.join("track.svg")).unwrap();
        assert!(plot.contains("<path d="), "the plot has no track");
    }
}

#[test]
fn an_ins_is_not_replayed_without_a_place_on_the_earth() {
    for (plane, name) in planes().into_iter().zip(["ins", "ins_far"]) {
        let (log, folder) = (scratch(&format!("{name}.mcap")), scratch(name));
        write_log(&log, &drive(plane));
        for align in [false, true] {
            let config = ReplayConfig {
                source: Source::Recording {
                    path: log.clone(),
                    date: None,
                    align,
                },
                parts: None,
                output: Output::new(folder.clone()),
                withhold: None,
                corrupt: None,
                estimator: vec![EstimatorConfig::new(EstimatorKind::Ekf)],
            };
            let error = run(&config).unwrap_err();
            assert!(matches!(error, ReplayError::LocalLog { .. }), "{error}");
            assert!(!folder.join("replay.mcap").exists());
        }
        let every_second = Withhold::KeepEvery(Micros(1_000_000));
        let error = score_withheld(&EstimatorConfig::new(EstimatorKind::Ekf), &log, every_second).unwrap_err();
        assert!(matches!(error, ReplayError::LocalLog { .. }), "{error}");
    }
}

/// A frame that a later version may add is not taken for the Earth.
#[test]
fn a_log_in_an_unknown_frame_is_refused() {
    let path = scratch("unknown_frame.mcap");
    write_log(&path, &drive(TangentPlane::local()));
    let mut bytes = fs::read(&path).unwrap();
    let place = bytes.windows(5).position(|word| word == b"local").unwrap();
    bytes[place..place + 5].copy_from_slice(b"lunar");
    fs::write(&path, bytes).unwrap();
    let error = LogReader::open(&path).unwrap_err();
    assert!(
        matches!(&error, LogError::Frame { found, .. } if found == "lunar"),
        "{error}"
    );
}
