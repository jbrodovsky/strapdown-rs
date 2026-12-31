//! Logs written and read through the public interface.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use strapdown::nalgebra::{Matrix2, Matrix3, Quaternion, UnitQuaternion};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, velocity};
use strapdown::{
    AirspeedSample, BaroSample, Body, Covariance, CustomSample, FixVelocity, Geodetic, GnssFix, HeadingFix, ImuId,
    ImuIncrement, LatitudeLongitude, MagSample, MeasurementKind, MeasurementReport, Micros, Motion, NavSolution, Ned,
    OdometrySample, Outcome, Position, PositionFix, Quantity, RangeSample, Reading, RollPitchHeading, Rot, SensorEvent,
    SensorSample, SensorSource, SourceId, SpareImuSample, StartBiases, StartSigmas, StartState, Vec3, VelocityFix,
    WaterSpeedSample, mechanize,
};
use strapdown_cli::log::{FlightTruth, LogError, LogItem, LogReader, LogWriter, RepairError, repair};
use strapdown_physics::{BodyState, GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, VehicleId, Weave};

fn place(latitude_degrees: f64, longitude_degrees: f64, height_meters: f64) -> Geodetic {
    Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(latitude_degrees),
            longitude: Angle::new::<angle::degree>(longitude_degrees),
        },
        Length::new::<length::meter>(height_meters),
    )
    .unwrap()
}

/// A path for one test's log. Each test needs its own name.
fn scratch(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}.mcap"))
}

fn write_log(path: &Path, items: &[LogItem]) {
    write_log_of(VehicleId(0), path, items);
}

fn write_log_of(vehicle: VehicleId, path: &Path, items: &[LogItem]) {
    let mut writer = LogWriter::create(path).unwrap();
    for item in items {
        writer.write(vehicle, item).unwrap();
    }
    writer.finish().unwrap();
}

fn read_log(path: &Path) -> Vec<LogItem> {
    LogReader::open(path)
        .unwrap()
        .map(|record| record.unwrap().item)
        .collect()
}

/// A rotating body's noiseless increments must describe the interval ending at the event's stamp,
/// through both the generator and the log. Using the next interval reproduces v1's one-row lead.
#[test]
fn rotating_imu_intervals_end_at_the_logged_time() {
    let motion = PrescribedMotion::new(place(45.0, 10.0, 100.0), Weave::default());
    let interval = Micros(10_000);
    let duration = Micros(600_000_000);
    let receiver = GnssErrors {
        sky: None,
        interval: Micros(1_000_000),
        first_at: Micros(3_000),
        ..GnssErrors::single_frequency()
    };
    let mut sensors = SimulatedSensors::new(
        motion,
        ImuErrors::perfect(),
        interval,
        Some(receiver),
        duration,
        Seed::single(0),
    )
    .unwrap();
    let path = scratch("rotating_interval_ends");
    let mut writer = LogWriter::create(&path).unwrap();
    while let Ok(Some(event)) = sensors.next() {
        writer.write(VehicleId(0), &LogItem::Event(event)).unwrap();
    }
    writer.finish().unwrap();

    let mut state = motion.truth(Micros(0));
    let mut shifted = state;
    let (mut previous, mut previous_shifted) = (None, None);
    let (mut peak, mut shifted_peak) = (0.0_f64, 0.0_f64);
    let mut time = Micros(0);
    let mut fixes = 0;
    for item in read_log(&path) {
        let LogItem::Event(event) = item else {
            panic!("only sensor events were written")
        };
        if let SensorSample::Gnss(fix) = event.sample {
            fixes += 1;
            let truth = motion.truth(event.measured_at);
            assert_eq!(event.available_at, event.measured_at);
            assert!((fix.position - truth.position).norm().get::<length::meter>() < 1e-9);
            let FixVelocity::Full { velocity, .. } = fix.velocity else {
                panic!("the receiver reports all velocity components")
            };
            assert!((velocity - truth.velocity).norm().get::<velocity::meter_per_second>() < 1e-12);
            continue;
        }
        let SensorSample::Imu(increment) = event.sample else {
            panic!("only IMU and GNSS were simulated")
        };
        let end = Micros(time.0 + interval.0);
        assert_eq!(event.measured_at, end);
        assert_eq!(event.available_at, end);
        assert_eq!(increment, motion.increment(time, end));
        state = mechanize(&state, &Motion::corrected(previous.as_ref(), &increment));
        previous = Some(increment);

        let next = motion.increment(end, Micros(end.0 + interval.0));
        shifted = mechanize(&shifted, &Motion::corrected(previous_shifted.as_ref(), &next));
        previous_shifted = Some(next);
        let truth = motion.truth(end);
        let error = (state.position - truth.position).norm().get::<length::meter>();
        let shifted_error = (shifted.position - truth.position).norm().get::<length::meter>();
        assert!(error.is_finite() && shifted_error.is_finite());
        peak = peak.max(error);
        shifted_peak = shifted_peak.max(shifted_error);
        time = end;
    }
    assert_eq!(time, duration);
    assert_eq!(fixes, 600);
    println!("interval ends: {peak} m; one interval early: {shifted_peak} m");
    assert!(peak < 0.03, "correct interval: {peak} m");
    assert!(shifted_peak > 100.0, "one interval early: {shifted_peak} m");
}

/// The error of a log that cannot be opened or read to its end.
fn read_error(path: &Path) -> LogError {
    match LogReader::open(path) {
        Err(error) => error,
        Ok(mut reader) => reader.find_map(Result::err).expect("the log was read without an error"),
    }
}

/// The rotation by these angles, in radians.
fn turn(roll: f64, pitch: f64, heading: f64) -> UnitQuaternion<f64> {
    let angles = RollPitchHeading {
        roll: Angle::new::<angle::radian>(roll),
        pitch: Angle::new::<angle::radian>(pitch),
        heading: Angle::new::<angle::radian>(heading),
    };
    *Rot::<Body, Ned>::from_roll_pitch_heading(angles).raw()
}

fn start(time: u64) -> StartState {
    let place = place(45.0, -75.0, 100.0);
    StartState {
        time: Micros(time),
        position: place.to_ecef(),
        velocity: Vec3::earth_fixed::<velocity::meter_per_second>(1.0 / 3.0, -0.0, 5e-324),
        attitude: Rot::from_raw(turn(0.1, -0.2, 3.0)),
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(2.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.2),
            tilt: Angle::new::<angle::radian>(0.02),
            heading: Angle::new::<angle::radian>(0.05),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: Length::default(),
            mag_bias: MagneticFluxDensity::default(),
        },
    }
}

fn event(time: u64, sample: SensorSample) -> LogItem {
    LogItem::Event(SensorEvent {
        measured_at: Micros(time),
        available_at: Micros(time.saturating_add(7)),
        sample,
    })
}

fn imu(time: u64) -> LogItem {
    let increment = ImuIncrement {
        angle: Vec3::forward_right_down::<angle::radian>(1e-3, -2e-3, 0.1 + 0.2),
        velocity: Vec3::forward_right_down::<velocity::meter_per_second>(f64::MIN_POSITIVE, -9.81e-2, f64::MAX),
        interval: Micros(10_000),
    };
    event(time, SensorSample::Imu(increment))
}

fn gnss(time: u64, velocity: FixVelocity) -> LogItem {
    let fix = GnssFix {
        position: place(45.0, -75.0, 100.0).to_ecef(),
        // Not symmetric, so that a transposed matrix would show.
        position_covariance: Covariance::from_si(Matrix3::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)),
        has_height: true,
        velocity,
    };
    event(time, SensorSample::Gnss(fix))
}

fn nav_solution(time: u64) -> NavSolution {
    let start = start(time);
    NavSolution {
        time: start.time,
        position: start.position,
        velocity: start.velocity,
        attitude: start.attitude,
        accel_bias: Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.01, 0.02, 0.03),
        gyro_bias: Vec3::forward_right_down::<angular_velocity::radian_per_second>(-1e-4, 2e-4, -3e-4),
        position_covariance: Covariance::from_si(Matrix3::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0) / 7.0),
        velocity_covariance: Covariance::from_si(Matrix3::new(9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0) / 3.0),
        attitude_covariance: Covariance::from_si(Matrix3::new(2.0, 7.0, 1.0, 8.0, 3.0, 9.0, 4.0, 6.0, 5.0) * 1e-5),
    }
}

fn solution(name: &str, time: u64) -> LogItem {
    LogItem::Solution {
        name: name.to_owned(),
        solution: nav_solution(time),
    }
}

/// A report on a measurement of three numbers, as a position or a full velocity is.
fn report(name: &str, time: u64, nis: Option<f64>, kind: MeasurementKind, outcome: Outcome) -> LogItem {
    let report = MeasurementReport {
        measured_at: Micros(time),
        kind,
        nis,
        degrees_of_freedom: 3,
        outcome,
    };
    LogItem::Report {
        name: name.to_owned(),
        report,
    }
}

/// A report on a ground velocity, which has two numbers.
fn ground_velocity_report(name: &str, time: u64) -> LogItem {
    let report = MeasurementReport {
        measured_at: Micros(time),
        kind: MeasurementKind::GnssVelocity,
        nis: Some(1.5),
        degrees_of_freedom: 2,
        outcome: Outcome::Accepted,
    };
    LogItem::Report {
        name: name.to_owned(),
        report,
    }
}

/// A barometer sample, with its numbers in pascals.
fn baro(pressure: f64, sigma: f64) -> SensorSample {
    SensorSample::Baro(BaroSample {
        pressure: Pressure::new::<pressure::pascal>(pressure),
        sigma: Pressure::new::<pressure::pascal>(sigma),
    })
}

/// A magnetometer sample, with its numbers in teslas.
fn mag([x, y, z]: [f64; 3], sigma: f64) -> SensorSample {
    SensorSample::Mag(MagSample {
        field: Vec3::forward_right_down::<magnetic_flux_density::tesla>(x, y, z),
        sigma: MagneticFluxDensity::new::<magnetic_flux_density::tesla>(sigma),
    })
}

/// An airspeed sample, with its numbers in pascals.
fn airspeed(dynamic_pressure: f64, sigma: f64) -> SensorSample {
    SensorSample::Airspeed(AirspeedSample {
        dynamic_pressure: Pressure::new::<pressure::pascal>(dynamic_pressure),
        sigma: Pressure::new::<pressure::pascal>(sigma),
    })
}

/// A range sample, with its numbers in metres.
fn range(distance: f64, sigma: f64) -> SensorSample {
    SensorSample::Range(RangeSample {
        distance: Length::new::<length::meter>(distance),
        sigma: Length::new::<length::meter>(sigma),
    })
}

/// A position that isn't from GNSS, with its numbers in metres.
fn other_position(source: u8, position: [f64; 3], variances: Matrix3<f64>, lever_arm: [f64; 3]) -> SensorSample {
    SensorSample::Position(PositionFix {
        source: SourceId(source),
        position: Vec3::from_si(position.into()),
        covariance: Covariance::from_si(variances),
        lever_arm: Vec3::from_si(lever_arm.into()),
        is_reference: source == 255,
    })
}

/// A velocity that isn't from GNSS, with its numbers in SI units.
fn other_velocity(source: u8, velocity: [f64; 3], variances: Matrix3<f64>, lever_arm: [f64; 3]) -> SensorSample {
    SensorSample::Velocity(VelocityFix {
        source: SourceId(source),
        velocity: Vec3::from_si(velocity.into()),
        covariance: Covariance::from_si(variances),
        lever_arm: Vec3::from_si(lever_arm.into()),
    })
}

/// Odometry that measured each of the three that isn't `None`, given with its deviation in SI units.
fn odometry(source: u8, readings: [Option<[f64; 2]>; 3]) -> SensorSample {
    let speed = |[value, sigma]: [f64; 2]| Reading {
        value: Velocity::new::<velocity::meter_per_second>(value),
        sigma: Velocity::new::<velocity::meter_per_second>(sigma),
    };
    SensorSample::Odometry(OdometrySample {
        source: SourceId(source),
        forward: readings[0].map(speed),
        right: readings[1].map(speed),
        turn_rate: readings[2].map(|[value, sigma]| Reading {
            value: AngularVelocity::new::<angular_velocity::radian_per_second>(value),
            sigma: AngularVelocity::new::<angular_velocity::radian_per_second>(sigma),
        }),
    })
}

/// The speed through the water, forward and to the right, each with its deviation in m/s.
fn water_speed(source: u8, readings: [Option<[f64; 2]>; 2]) -> SensorSample {
    let speed = |[value, sigma]: [f64; 2]| Reading {
        value: Velocity::new::<velocity::meter_per_second>(value),
        sigma: Velocity::new::<velocity::meter_per_second>(sigma),
    };
    let [forward, right] = readings.map(|reading| reading.map(speed));
    SensorSample::WaterSpeed(WaterSpeedSample {
        source: SourceId(source),
        forward,
        right,
    })
}

/// Numbers from a sensor that strapdown doesn't know.
fn custom(source: u8, values: &[f64]) -> SensorSample {
    SensorSample::Custom(CustomSample::new(SourceId(source), values).unwrap())
}

/// A heading that isn't from a magnetometer, with its numbers in radians.
fn other_heading(source: u8, heading: f64, sigma: f64) -> SensorSample {
    SensorSample::Heading(HeadingFix {
        source: SourceId(source),
        heading: Angle::new::<angle::radian>(heading),
        sigma: Angle::new::<angle::radian>(sigma),
    })
}

fn spare_imu(number: u8) -> SensorSample {
    SensorSample::SpareImu(SpareImuSample {
        imu: ImuId(number),
        increment: ImuIncrement {
            angle: Vec3::imu_axes::<angle::radian>(0.1, -0.2, 0.3),
            velocity: Vec3::imu_axes::<velocity::meter_per_second>(0.4, 0.5, -0.6),
            interval: Micros(4_000),
        },
    })
}

/// An item of every kind, with every choice that an item holds.
fn every_kind() -> Vec<LogItem> {
    vec![
        LogItem::Start(start(0)),
        imu(10_000),
        event(
            20_000,
            SensorSample::ImuGap {
                until: Micros(u64::MAX),
            },
        ),
        event(25_000, spare_imu(2)),
        gnss(30_000, FixVelocity::None),
        gnss(
            40_000,
            FixVelocity::Ground {
                north: Velocity::new::<velocity::meter_per_second>(3.0),
                east: Velocity::new::<velocity::meter_per_second>(-4.0),
                covariance: Covariance::from_si(Matrix2::new(1.0, 2.0, 3.0, 4.0)),
            },
        ),
        gnss(
            50_000,
            FixVelocity::Full {
                velocity: Vec3::earth_fixed::<velocity::meter_per_second>(1.0, 2.0, 3.0),
                covariance: Covariance::from_si(Matrix3::new(0.9, 0.1, 0.2, 0.3, 0.8, 0.4, 0.5, 0.6, 0.7)),
            },
        ),
        event(52_000, baro(101_325.0 / 3.0, 0.1 + 0.2)),
        event(54_000, mag([2.1e-5, -0.0, 4.4e-5 / 3.0], 5e-324)),
        event(56_000, airspeed(-1.0 / 3.0, f64::MIN_POSITIVE)),
        event(58_000, range(f64::MAX, 0.02)),
        event(
            59_000,
            other_position(
                255,
                [6.4e6, 0.1, -0.2],
                Matrix3::new_scaling(1.0 / 3.0),
                [0.1, -0.2, 0.3],
            ),
        ),
        event(
            59_000,
            other_velocity(0, [0.1, -0.2, 1.0 / 3.0], Matrix3::new_scaling(0.1), [0.3, 0.2, -0.1]),
        ),
        event(
            59_000,
            odometry(
                3,
                [Some([0.1 + 0.2, 0.01]), Some([-0.0, 0.02]), Some([1.0 / 3.0, 0.03])],
            ),
        ),
        event(59_000, odometry(4, [None, None, Some([-2.0, 0.1])])),
        event(59_000, odometry(5, [None; 3])),
        event(59_000, water_speed(6, [Some([1.0 / 3.0, 0.1]), None])),
        event(59_000, other_heading(6, -1.0 / 3.0, 0.01)),
        event(59_000, custom(7, &[1.0 / 3.0, -2.0])),
        event(59_000, custom(8, &[])),
        solution("ekf", 60_000),
        solution("with/a/slash", 60_000),
        report(
            "ekf",
            70_000,
            Some(2.5),
            MeasurementKind::GnssPosition,
            Outcome::Accepted,
        ),
        report("ekf", 70_000, None, MeasurementKind::GnssVelocity, Outcome::Unused),
        ground_velocity_report("ekf", 75_000),
        report(
            "ukf",
            80_000,
            Some(99.0),
            MeasurementKind::GnssPosition,
            Outcome::Forced,
        ),
        report(
            "ukf",
            80_000,
            Some(98.0),
            MeasurementKind::GnssVelocity,
            Outcome::Rejected,
        ),
    ]
}

/// A start state and 60 s of 100 Hz IMU and 1 Hz GNSS events.
fn minute() -> Vec<LogItem> {
    let motion = PrescribedMotion::new(place(45.0, 10.0, 100.0), Weave::default());
    let receiver = GnssErrors {
        sky: None,
        position_ned: [1.5, 1.5, 3.0].map(Length::new::<length::meter>),
        velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(1_000_000),
        first_at: Micros(1_000_000),
        lever_arm: Vec3::forward_right_down::<length::meter>(0.5, 0.0, -1.0),
        lasting: None,
        gaps: None,
    };
    let mut sensors = SimulatedSensors::new(
        motion,
        ImuErrors::bmi088(),
        Micros(10_000),
        Some(receiver),
        Micros(60_000_000),
        Seed::single(7),
    )
    .unwrap();
    let truth = sensors.truth();
    let mut items = vec![LogItem::Start(StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: start(0).sigmas,
    })];
    while let Ok(Some(event)) = sensors.next() {
        items.push(LogItem::Event(event));
    }
    items
}

/// `Debug` prints every `f64` with the digits that tell it from any other, and keeps the sign of
/// zero, so equal text means equal bits.
fn assert_same_bits(read: &[LogItem], written: &[LogItem]) {
    assert_eq!(read.len(), written.len());
    for (read, written) in read.iter().zip(written) {
        assert_eq!(read, written);
        assert_eq!(format!("{read:?}"), format!("{written:?}"));
    }
}

#[test]
fn every_number_survives_the_round_trip() {
    let mut items = minute();
    assert_eq!(items.len(), 1 + 6000 + 60);
    items.extend(every_kind());
    let path = scratch("round_trip");
    write_log(&path, &items);
    assert_same_bits(&read_log(&path), &items);
}

#[test]
fn a_minute_fits_in_a_few_megabytes() {
    let path = scratch("minute");
    write_log(&path, &minute());
    let size = fs::metadata(&path).unwrap().len();
    println!("60 s of 100 Hz IMU and 1 Hz GNSS: {size} bytes");
    assert!(size < 3_000_000);
}

#[test]
fn a_cut_file_gives_its_messages_then_an_error() {
    let items = minute();
    let path = scratch("cut");
    write_log(&path, &items);
    let bytes = fs::read(&path).unwrap();
    fs::write(&path, &bytes[..bytes.len() * 6 / 10]).unwrap();

    let mut reader = LogReader::open(&path).unwrap();
    let mut read = Vec::new();
    let error = loop {
        match reader.next().expect("the cut log ended without an error") {
            Ok(record) => read.push(record.item),
            Err(error) => break error,
        }
    };
    // A cut at 60% of the bytes loses little more than the last 40% of the items.
    assert!(read.len() > items.len() / 2, "only {} items", read.len());
    assert_same_bits(&read, &items[..read.len()]);
    assert!(error.to_string().contains("cut.mcap"), "{error}");
    assert!(reader.next().is_none());
}

#[test]
fn a_cut_anywhere_is_an_error_and_never_a_panic() {
    let items = every_kind();
    let path = scratch("cut_anywhere");
    write_log(&path, &items);
    let bytes = fs::read(&path).unwrap();
    for length in 0..bytes.len() {
        fs::write(&path, &bytes[..length]).unwrap();
        let mut read = Vec::new();
        let mut errors = 0;
        match LogReader::open(&path) {
            Err(_) => errors += 1,
            Ok(reader) => {
                for item in reader {
                    match item {
                        Ok(record) => read.push(record.item),
                        Err(_) => errors += 1,
                    }
                }
            }
        }
        assert_eq!(errors, 1, "cut to {length} bytes");
        assert_same_bits(&read, &items[..read.len()]);
    }
}

/// The items read from a log, and whether reading it ended in an error.
fn read_damaged(path: &Path) -> (Vec<LogItem>, bool) {
    let Ok(reader) = LogReader::open(path) else {
        return (Vec::new(), true);
    };
    let mut read = Vec::new();
    for item in reader {
        match item {
            Ok(record) => read.push(record.item),
            Err(_) => return (read, true),
        }
    }
    (read, false)
}

/// Writes `bytes` with one byte changed, and checks that reading gives every item unchanged or ends
/// in an error, and that no item it gives differs from the ones written.
fn check_damage(path: &Path, bytes: &[u8], position: usize, value: u8, items: &[LogItem]) {
    let mut copy = bytes.to_vec();
    copy[position] = value;
    fs::write(path, &copy).unwrap();
    let (read, failed) = read_damaged(path);
    assert!(
        failed || read == items,
        "byte {position} as {value}: {} items",
        read.len()
    );
    let mut written = items.iter();
    assert!(
        read.iter().all(|item| written.any(|expected| expected == item)),
        "byte {position} as {value}: an item that was not written"
    );
}

/// How long the opcode and the length at the head of a record are, in bytes.
const HEAD: usize = 9;

/// The length of the body of the record at `place`.
fn body_length(bytes: &[u8], place: usize) -> usize {
    let length = bytes[place..].iter().skip(1).take(8);
    let length = length.rev().fold(0, |length, &byte| length << 8 | u64::from(byte));
    usize::try_from(length).unwrap()
}

/// The places of the records that fill `bytes` from `first` to `end`.
fn record_places(bytes: &[u8], first: usize, end: usize) -> impl Iterator<Item = usize> {
    std::iter::successors(Some(first), |&place| {
        Some(place.saturating_add(HEAD).saturating_add(body_length(bytes, place)))
    })
    .take_while(move |&place| place < end)
}

/// The opcode, the place and the body length of every record that is not inside a chunk.
fn top_level_records(bytes: &[u8]) -> Vec<(u8, usize, usize)> {
    let magic = 8;
    record_places(bytes, magic, bytes.len().saturating_sub(magic))
        .map(|place| (bytes[place], place, body_length(bytes, place)))
        .collect()
}

const CHUNK: u8 = 0x06;
const DATA_END: u8 = 0x0f;

/// Values that a damaged byte may take: other opcodes, extremes, and each bit flipped.
fn damaged_values(byte: u8) -> Vec<u8> {
    let mut values = vec![0, 0x06, 0x07, 0x0f, 0x7f, 0x86, 0xff, byte.wrapping_add(40)];
    values.extend((0..8).map(|bit| byte ^ (1 << bit)));
    values.retain(|value| *value != byte);
    values
}

/// Every byte of a log of one chunk with an item of every kind.
#[test]
fn a_damaged_byte_never_panics_or_goes_unnoticed() {
    let items = every_kind();
    let path = scratch("damaged");
    write_log(&path, &items);
    let bytes = fs::read(&path).unwrap();
    for (position, &byte) in bytes.iter().enumerate() {
        for value in [0, 0x0f, 0x7f, 0xff, byte ^ 1, byte.wrapping_add(40)] {
            if value != byte {
                check_damage(&path, &bytes, position, value, &items);
            }
        }
    }
}

/// In a log of several chunks, a skipped chunk would leave a hole with items on both sides.
///
/// Every byte of every record header is damaged: many ways for the records outside the chunks and
/// the chunks' own headers, two ways for the records inside them. Trying every other byte takes too
/// long, so every 97th of the file is tried.
#[test]
fn damage_in_a_log_of_several_chunks_is_noticed() {
    let items = minute()[..700].to_vec();
    let path = scratch("damaged_chunks");
    write_log(&path, &items);
    let bytes = fs::read(&path).unwrap();
    let records = top_level_records(&bytes);
    assert!(records.iter().filter(|record| record.0 == CHUNK).count() >= 3);

    let mut headers = Vec::new();
    let mut inner_headers = Vec::new();
    for &(opcode, place, length) in &records {
        // The opcode and length, then the times, sizes, CRC and compression of a chunk, or the
        // first four bytes of any other record.
        let header = HEAD.saturating_add(if opcode == CHUNK { 40 } else { length.min(4) });
        let header_end = place.saturating_add(header);
        headers.extend(place..header_end);
        if opcode == CHUNK {
            let end = place.saturating_add(HEAD).saturating_add(length);
            for inner in record_places(&bytes, header_end, end) {
                inner_headers.extend(inner..inner.saturating_add(HEAD));
            }
        }
    }
    assert!(inner_headers.len() > items.len().saturating_mul(HEAD));
    for &position in &headers {
        for value in damaged_values(bytes[position]) {
            check_damage(&path, &bytes, position, value, &items);
        }
    }
    for position in inner_headers {
        for value in [bytes[position] ^ 1, 0xff] {
            if value != bytes[position] {
                check_damage(&path, &bytes, position, value, &items);
            }
        }
    }
    for position in (0..bytes.len()).step_by(97) {
        check_damage(&path, &bytes, position, bytes[position] ^ 1, &items);
    }
}

/// `mcap` passes over a record with an opcode it does not know, so a damaged opcode could remove a
/// whole chunk. As `0x0f` it takes the chunk for the end of the data.
#[test]
fn a_chunk_with_a_damaged_opcode_is_an_error() {
    let items = minute()[..700].to_vec();
    let path = scratch("damaged_opcode");
    write_log(&path, &items);
    let bytes = fs::read(&path).unwrap();
    let chunks: Vec<_> = top_level_records(&bytes)
        .into_iter()
        .filter(|record| record.0 == CHUNK)
        .collect();
    // The first chunk starts at time zero, and the second is in the middle of the log.
    for &(_, place, _) in &chunks[..2] {
        for opcode in [0x00, 0x07, 0x0f, 0x86] {
            let mut copy = bytes.clone();
            copy[place] = opcode;
            fs::write(&path, &copy).unwrap();
            let (read, failed) = read_damaged(&path);
            assert!(failed, "chunk at {place} as {opcode}: {} items, no error", read.len());
        }
    }
}

/// `mcap` passes over the record that ends the data if its opcode is damaged, and with it the check
/// of the CRC. Every item before it is whole, so all are given, and only then the error.
#[test]
fn a_damaged_end_of_data_opcode_is_an_error_after_every_item() {
    let items = minute()[..700].to_vec();
    let path = scratch("damaged_data_end");
    write_log(&path, &items);
    let bytes = fs::read(&path).unwrap();
    let ends: Vec<_> = top_level_records(&bytes)
        .into_iter()
        .filter(|record| record.0 == DATA_END)
        .collect();
    let [(_, place, _)] = ends[..] else {
        panic!("{} records end the data", ends.len());
    };
    for opcode in [DATA_END ^ 0x10, DATA_END ^ 0x40, DATA_END ^ 0x80] {
        let mut copy = bytes.clone();
        copy[place] = opcode;
        fs::write(&path, &copy).unwrap();
        let mut reader = LogReader::open(&path).unwrap();
        let read: Vec<_> = reader
            .by_ref()
            .map_while(Result::ok)
            .map(|record| record.item)
            .collect();
        assert_same_bits(&read, &items);
        let error = read_error(&path);
        assert!(matches!(error, LogError::DataEnd { .. }), "opcode {opcode}: {error}");
        assert!(reader.next().is_none());
    }
}

/// Joined with `cat`, two logs would otherwise pass for the first alone.
#[test]
fn bytes_after_the_end_are_an_error() {
    let path = scratch("bytes_after_the_end");
    let items = minute();
    write_log(&path, &items);
    let log = std::fs::read(&path).unwrap();
    // A second log, one byte, and more than the reader takes in at a time.
    for more in [log.clone(), vec![0], vec![7; 200_000]] {
        std::fs::write(&path, [log.clone(), more].concat()).unwrap();
        let mut reader = LogReader::open(&path).unwrap();
        let read: Vec<_> = reader
            .by_ref()
            .map_while(Result::ok)
            .map(|record| record.item)
            .collect();
        assert_same_bits(&read, &items);
        let error = read_error(&path);
        assert!(matches!(error, LogError::BytesAfterEnd { .. }), "{error}");
        let message = error.to_string();
        assert!(
            message.starts_with(&path.display().to_string()) && message.contains("after the end of the log"),
            "{message}"
        );
    }
}

#[test]
fn what_is_left_of_a_cut_log_becomes_a_whole_one() {
    let items = minute();
    let (cut, repaired) = (scratch("to_repair"), scratch("repaired"));
    write_log(&cut, &items);
    let bytes = fs::read(&cut).unwrap();
    fs::write(&cut, &bytes[..bytes.len() * 6 / 10]).unwrap();
    let left: Vec<_> = LogReader::open(&cut)
        .unwrap()
        .flatten()
        .map(|record| record.item)
        .collect();

    let summary = repair(&cut, &repaired).unwrap();
    assert_eq!(usize::try_from(summary.items).unwrap(), left.len());
    assert_same_bits(&read_log(&repaired), &left);
    // Its index is right too, which other tools read first.
    let index = mcap::Summary::read(&fs::read(&repaired).unwrap()).unwrap().unwrap();
    assert_eq!(index.stats.unwrap().message_count, summary.items);
    let last = left.iter().rev().find_map(|item| match item {
        LogItem::Event(event) => Some(event.available_at),
        _ => None,
    });
    assert_eq!(summary.until, last);
    assert_eq!(fs::read(&cut).unwrap().len(), bytes.len() * 6 / 10);
}

/// Whatever is left, it becomes a log with the same items, or there is an error and no file.
#[test]
fn a_log_cut_anywhere_is_repaired_or_refused() {
    let items = every_kind();
    let (cut, repaired) = (scratch("cut_to_repair"), scratch("repaired_anywhere"));
    write_log(&cut, &items);
    let bytes = fs::read(&cut).unwrap();
    let [(_, chunk, chunk_length)] = top_level_records(&bytes)
        .into_iter()
        .filter(|record| record.0 == CHUNK)
        .collect::<Vec<_>>()[..]
    else {
        panic!("not one chunk");
    };
    let chunk_end = chunk.saturating_add(HEAD).saturating_add(chunk_length);
    for length in 0..bytes.len() {
        fs::write(&cut, &bytes[..length]).unwrap();
        fs::remove_file(&repaired).ok();
        // Also if the data has its end, and only what follows it was cut.
        if length >= chunk_end {
            assert!(read_error(&cut).to_string().contains("strapdown repair"), "{length}");
            repair(&cut, &repaired).unwrap();
            assert_same_bits(&read_log(&repaired), &items);
        } else {
            let error = repair(&cut, &repaired).unwrap_err();
            assert!(
                matches!(error, RepairError::Nothing { .. }),
                "cut to {length} bytes: {error}"
            );
            assert!(!repaired.exists(), "cut to {length} bytes");
        }
    }
}

#[test]
fn only_a_log_that_was_cut_short_is_repaired() {
    let (log, repaired) = (scratch("not_to_repair"), scratch("not_repaired"));
    write_log(&log, &minute());
    let refused = |bytes: &[u8]| {
        fs::write(&log, bytes).unwrap();
        fs::write(&repaired, "older").unwrap();
        let error = repair(&log, &repaired).unwrap_err();
        assert_eq!(fs::read_to_string(&repaired).unwrap(), "older");
        error
    };
    let bytes = fs::read(&log).unwrap();
    assert!(matches!(refused(&bytes), RepairError::Whole { .. }));
    let mut damaged = bytes[..bytes.len() * 6 / 10].to_vec();
    damaged[bytes.len() / 3] ^= 1;
    assert!(matches!(refused(&damaged), RepairError::Log(_)));

    let cut = &bytes[..bytes.len() * 6 / 10];
    fs::write(&log, cut).unwrap();
    let folder = log.parent().unwrap();
    let around = folder
        .join("..")
        .join(folder.file_name().unwrap())
        .join(log.file_name().unwrap());
    for same in [&log, &around] {
        assert!(matches!(repair(&log, same), Err(RepairError::SameFile { .. })));
    }
    #[cfg(unix)]
    {
        let link = scratch("link_to_the_cut_log");
        fs::remove_file(&link).ok();
        std::os::unix::fs::symlink(&log, &link).unwrap();
        assert!(matches!(repair(&log, &link), Err(RepairError::SameFile { .. })));
    }
    assert_eq!(fs::read(&log).unwrap(), cut);
}

/// What the documentation warns of: with a damaged opcode, a whole chunk is passed over, and the end that would show it is cut.
#[test]
fn a_chunk_that_damage_hides_is_missing_from_a_repaired_log() {
    let items = minute();
    let (cut, repaired) = (scratch("hidden_chunk"), scratch("without_the_hidden_chunk"));
    write_log(&cut, &items);
    let mut bytes = fs::read(&cut).unwrap();
    let chunks: Vec<_> = top_level_records(&bytes)
        .into_iter()
        .filter(|record| record.0 == CHUNK)
        .collect();
    bytes[chunks[2].1] = 0x86;
    fs::write(&cut, &bytes[..chunks[5].1]).unwrap();

    repair(&cut, &repaired).unwrap();
    let read = read_log(&repaired);
    let before = read
        .iter()
        .zip(&items)
        .take_while(|(read, written)| read == written)
        .count();
    assert!(before < read.len(), "there is no hole");
    let hidden = items.iter().position(|item| *item == read[before]).unwrap();
    assert_same_bits(&read[before..], &items[hidden..][..read.len() - before]);
}

#[test]
fn the_program_repairs_a_log_and_names_the_command_that_does() {
    let (cut, repaired) = (scratch("program_cut"), scratch("program_repaired"));
    write_log(&cut, &minute());
    let bytes = fs::read(&cut).unwrap();
    fs::write(&cut, &bytes[..bytes.len() * 6 / 10]).unwrap();
    fs::remove_file(&repaired).ok();
    let run = |log: &Path| {
        Command::new(env!("CARGO_BIN_EXE_strapdown"))
            .arg("repair")
            .args([log, Path::new("-o"), &repaired])
            .output()
            .unwrap()
    };
    let hint = format!("strapdown repair {} -o ", cut.display());
    assert!(read_error(&cut).to_string().contains(&hint));
    let output = run(&cut);
    let printed = String::from_utf8(output.stdout).unwrap();
    assert!(output.status.success());
    assert!(printed.contains("runs: 1\nlast event: "), "{printed}");
    assert!(read_log(&repaired).len() > 3000);

    fs::write(&cut, &bytes[..100]).unwrap();
    let output = run(&cut);
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(!output.status.success());
    assert!(
        error.contains("so early that nothing") && !error.contains("strapdown repair"),
        "{error}"
    );
}

/// The same bound as for a killed writer, at cuts all through a log of many chunks.
#[test]
fn a_cut_loses_at_most_one_chunk() {
    let path = scratch("cut_bound");
    write_log(&path, &minute());
    let bytes = fs::read(&path).unwrap();
    let count = |length: usize| {
        fs::write(&path, &bytes[..length]).unwrap();
        LogReader::open(&path).map_or(0, |reader| reader.flatten().count())
    };
    let mut before = 0;
    let mut longest_step = 0;
    // Every 4 KiB of the data: a count can only rise by the messages of one chunk at a time.
    for length in (0..bytes.len() * 9 / 10).step_by(4096) {
        let read = count(length);
        assert!(read >= before);
        longest_step = longest_step.max(read - before);
        before = read;
    }
    assert!(before > 4000);
    assert!(longest_step < 300, "a chunk holds {longest_step} messages");
}

/// A writer that is killed never finishes the file.
#[test]
fn a_killed_writer_loses_at_most_the_last_chunk() {
    let items = minute();
    let path = scratch("killed");
    let mut writer = LogWriter::create(&path).unwrap();
    for item in &items {
        writer.write(VehicleId(0), item).unwrap();
    }
    std::mem::forget(writer);
    let whole = scratch("killed_whole");
    write_log(&whole, &items);
    let lost_bytes = fs::metadata(&whole).unwrap().len() - fs::metadata(&path).unwrap().len();

    let mut read = Vec::new();
    let mut failed = false;
    for item in LogReader::open(&path).unwrap() {
        match item {
            Ok(record) => read.push(record.item),
            Err(_) => failed = true,
        }
    }
    assert!(failed);
    assert_same_bits(&read, &items[..read.len()]);
    // A chunk of 64 KiB holds fewer than 300 of these messages.
    assert!(items.len() - read.len() < 300, "lost {}", items.len() - read.len());
    // The summary at the end of the whole file is small, so this bounds the lost messages too.
    assert!(lost_bytes < 100_000, "lost {lost_bytes} bytes");
}

#[test]
fn segments_split_at_each_start() {
    let path = scratch("segments");
    let items = [
        solution("ekf", 0),
        LogItem::Start(start(0)),
        imu(10_000),
        report("ekf", 10_000, None, MeasurementKind::GnssPosition, Outcome::Unused),
        imu(20_000),
        LogItem::Start(start(100_000)),
        LogItem::Start(start(200_000)),
        imu(210_000),
        extra(210_000),
        solution("ekf", 210_000),
    ];
    write_log(&path, &items);

    let mut reader = LogReader::open(&path).unwrap();
    let mut segments = Vec::new();
    while let Some((start, mut segment)) = reader.next_segment().unwrap() {
        let mut times = Vec::new();
        while let Some(event) = segment.next().unwrap() {
            times.push(event.measured_at.0);
        }
        assert!(segment.next().unwrap().is_none());
        segments.push((start.time.0, times));
    }
    let expected = [(0, vec![10_000, 20_000]), (100_000, vec![]), (200_000, vec![210_000])];
    assert_eq!(segments, expected);
    assert!(reader.next_segment().unwrap().is_none());
}

/// Every record says which vehicle it is about, whatever kind it is, also in a log that several vehicles share.
#[test]
fn each_record_keeps_its_vehicle() {
    let path = scratch("vehicles");
    let mut writer = LogWriter::create(&path).unwrap();
    let vehicles = || [0, 7, u32::MAX].map(VehicleId).into_iter().cycle();
    let written: Vec<_> = vehicles().zip(every_kind()).collect();
    for (vehicle, item) in &written {
        writer.write(*vehicle, item).unwrap();
    }
    writer.finish().unwrap();

    let records = LogReader::open(&path).unwrap().map(Result::unwrap);
    let read: Vec<_> = records.map(|record| (record.vehicle, record.item)).collect();
    assert_eq!(read, written);
}

/// The runs of one vehicle say which it is. Its number need not be 0.
#[test]
fn a_segment_names_its_vehicle() {
    let path = scratch("vehicle_7");
    write_log_of(VehicleId(7), &path, &[LogItem::Start(start(0)), imu(10_000)]);
    let mut reader = LogReader::open(&path).unwrap();
    let (_, segment) = reader.next_segment().unwrap().unwrap();
    assert_eq!(segment.vehicle(), VehicleId(7));
}

/// One vehicle's IMU data must never move another's solution.
#[test]
fn segments_of_several_vehicles_are_refused() {
    let second_start = LogItem::Start(start(5_000));
    for (name, item) in [("other_event", imu(20_000)), ("other_start", second_start)] {
        let path = scratch(name);
        let mut writer = LogWriter::create(&path).unwrap();
        writer.write(VehicleId(1), &LogItem::Start(start(0))).unwrap();
        writer.write(VehicleId(1), &imu(10_000)).unwrap();
        writer.write(VehicleId(2), &item).unwrap();
        writer.finish().unwrap();

        let mut reader = LogReader::open(&path).unwrap();
        let (_, mut segment) = reader.next_segment().unwrap().unwrap();
        assert!(segment.next().unwrap().is_some());
        let error = segment.next().unwrap_err();
        let of_both = [VehicleId(1), VehicleId(2)];
        assert!(
            matches!(&error, LogError::SeveralVehicles { vehicles, .. } if *vehicles == of_both),
            "{error}"
        );
    }
}

#[test]
fn a_dropped_segment_is_skipped() {
    let path = scratch("dropped");
    let items = [
        LogItem::Start(start(0)),
        imu(10_000),
        imu(20_000),
        LogItem::Start(start(100_000)),
        imu(110_000),
    ];
    write_log(&path, &items);

    let mut reader = LogReader::open(&path).unwrap();
    let (_, mut first) = reader.next_segment().unwrap().unwrap();
    assert!(first.next().unwrap().is_some());
    let (second, mut segment) = reader.next_segment().unwrap().unwrap();
    assert_eq!(second.time, Micros(100_000));
    assert_eq!(segment.next().unwrap().unwrap().measured_at, Micros(110_000));
}

/// A segment that has reached the next start has taken it from the file, and keeps it.
#[test]
fn the_start_that_ends_a_segment_is_not_lost() {
    let path = scratch("kept_start");
    let items = [LogItem::Start(start(0)), LogItem::Start(start(100_000))];
    write_log(&path, &items);

    let mut reader = LogReader::open(&path).unwrap();
    let (_, mut first) = reader.next_segment().unwrap().unwrap();
    assert!(first.next().unwrap().is_none());
    assert_eq!(reader.next().unwrap().unwrap().item, items[1]);
}

#[test]
fn an_event_before_the_first_start_is_an_error() {
    let path = scratch("no_start");
    write_log(&path, &[imu(10_000), LogItem::Start(start(20_000))]);
    let mut reader = LogReader::open(&path).unwrap();
    let Err(error) = reader.next_segment() else {
        panic!("an event before the first start was accepted");
    };
    let message = error.to_string();
    assert!(
        message.contains("no_start.mcap") && message.contains("/imu"),
        "{message}"
    );
    assert!(reader.next().is_none());
}

#[test]
fn a_number_that_is_not_finite_is_refused() {
    let mut bad_start = start(0);
    bad_start.sigmas.heading = Angle::new::<angle::radian>(f64::INFINITY);
    let mut bad_solution = nav_solution(0);
    let mut bad_covariance = *bad_solution.attitude_covariance.si();
    bad_covariance[(2, 1)] = f64::NAN;
    bad_solution.attitude_covariance = Covariance::from_si(bad_covariance);
    let bad = [
        (LogItem::Start(bad_start), "/start"),
        (
            LogItem::Solution {
                name: "ekf".to_owned(),
                solution: bad_solution,
            },
            "/solution/ekf",
        ),
        (
            report(
                "ukf",
                0,
                Some(f64::NAN),
                MeasurementKind::GnssPosition,
                Outcome::Rejected,
            ),
            "/report/ukf",
        ),
        (
            gnss(
                0,
                FixVelocity::Ground {
                    north: Velocity::new::<velocity::meter_per_second>(f64::NEG_INFINITY),
                    east: Velocity::new::<velocity::meter_per_second>(0.0),
                    covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([1.0; 2]),
                },
            ),
            "/gnss",
        ),
    ];
    let good = [imu(10_000), imu(20_000)];
    let without = scratch("finite_without");
    write_log(&without, &good);
    let path = scratch("finite");
    let mut writer = LogWriter::create(&path).unwrap();
    writer.write(VehicleId(0), &good[0]).unwrap();
    for (item, channel) in &bad {
        let message = writer.write(VehicleId(0), item).unwrap_err().to_string();
        assert!(message.contains(channel) && message.contains("finite"), "{message}");
    }
    writer.write(VehicleId(0), &good[1]).unwrap();
    writer.finish().unwrap();
    assert_eq!(fs::read(&path).unwrap(), fs::read(&without).unwrap());
}

#[test]
fn an_attitude_that_is_not_a_unit_quaternion_is_not_written() {
    let attitude = |w: f64, x: f64| Rot::from_raw(UnitQuaternion::new_unchecked(Quaternion::new(w, x, 0.0, 0.0)));
    let mut bad_start = start(0);
    bad_start.attitude = attitude(1.0, 1.0);
    let mut bad_solution = nav_solution(0);
    bad_solution.attitude = attitude(1.0 + 1e-5, 0.0);
    let bad = [
        (LogItem::Start(bad_start), "/start"),
        (
            LogItem::Solution {
                name: "ekf".to_owned(),
                solution: bad_solution,
            },
            "/solution/ekf",
        ),
    ];
    // Within the tolerance that the reader allows.
    let mut near = start(0);
    near.attitude = attitude(1.0 + 5e-7, 0.0);
    let good = [LogItem::Start(near)];
    let without = scratch("unit_without");
    write_log(&without, &good);
    let path = scratch("unit");
    let mut writer = LogWriter::create(&path).unwrap();
    writer.write(VehicleId(0), &good[0]).unwrap();
    for (item, channel) in &bad {
        let message = writer.write(VehicleId(0), item).unwrap_err().to_string();
        assert!(message.contains(channel) && message.contains("unit"), "{message}");
    }
    writer.finish().unwrap();
    assert_eq!(fs::read(&path).unwrap(), fs::read(&without).unwrap());
    assert_same_bits(&read_log(&path), &good);
}

#[test]
fn a_time_too_late_for_nanoseconds_is_refused() {
    let path = scratch("late");
    let mut writer = LogWriter::create(&path).unwrap();
    let message = writer
        .write(VehicleId(0), &LogItem::Start(start(u64::MAX / 1000 + 1)))
        .unwrap_err()
        .to_string();
    assert!(message.contains("late.mcap") && message.contains("/start"), "{message}");
    writer
        .write(VehicleId(0), &LogItem::Start(start(u64::MAX / 1000)))
        .unwrap();
    writer.finish().unwrap();
    assert_eq!(read_log(&path).len(), 1);
}

#[test]
fn the_same_items_give_the_same_file() {
    let mut items = every_kind();
    items.extend(minute());
    let (first, second) = (scratch("same_first"), scratch("same_second"));
    write_log(&first, &items);
    write_log(&second, &items);
    assert!(fs::read(&first).unwrap() == fs::read(&second).unwrap());
}

#[test]
fn create_replaces_a_file() {
    let path = scratch("replaced");
    write_log(&path, &every_kind());
    write_log(&path, &[imu(10_000)]);
    assert_eq!(read_log(&path), [imu(10_000)]);
}

/// Every write to `/dev/full` fails as it does on a full disk.
#[test]
fn a_full_disk_is_reported_as_one() {
    let full = Path::new("/dev/full");
    if !full.exists() {
        println!("skipped: this system has no /dev/full");
        return;
    }
    let error = LogWriter::create(full).unwrap_err();
    assert!(matches!(error, LogError::Io { .. }), "{error:?}");
    let text = error.to_string();
    assert!(text.starts_with("/dev/full: No space left on device"), "{text}");
}

#[test]
fn a_fix_without_a_height_is_read_as_one() {
    let mut item = gnss(30_000, FixVelocity::None);
    if let LogItem::Event(event) = &mut item
        && let SensorSample::Gnss(fix) = &mut event.sample
    {
        fix.has_height = false;
    }
    let items = [LogItem::Start(start(5)), item, gnss(40_000, FixVelocity::None)];
    let path = scratch("no_height");
    write_log(&path, &items);
    assert_eq!(read_log(&path), items);
}

#[test]
fn messages_carry_their_channels_and_times_in_nanoseconds() {
    let path = scratch("headers");
    write_log(
        &path,
        &[
            LogItem::Start(start(5)),
            imu(10_000),
            event(20_000, SensorSample::ImuGap { until: Micros(30_000) }),
            event(20_000, spare_imu(1)),
            gnss(30_000, FixVelocity::None),
            event(40_000, baro(1.0, 1.0)),
            event(40_000, mag([1.0; 3], 1.0)),
            event(40_000, airspeed(1.0, 1.0)),
            event(40_000, range(1.0, 1.0)),
            event(40_000, other_position(1, [1.0; 3], Matrix3::identity(), [1.0; 3])),
            event(40_000, other_velocity(1, [1.0; 3], Matrix3::identity(), [1.0; 3])),
            event(40_000, odometry(1, [Some([1.0; 2]); 3])),
            event(40_000, other_heading(1, 1.0, 1.0)),
            solution("ekf", 60_000),
            report("ekf", 70_000, None, MeasurementKind::GnssPosition, Outcome::Unused),
            extra(80_000),
        ],
    );
    let bytes = fs::read(&path).unwrap();
    let headers: Vec<_> = mcap::MessageStream::new(&bytes)
        .unwrap()
        .map(|message| {
            let message = message.unwrap();
            assert_eq!(message.channel.message_encoding, "json");
            (message.channel.topic.clone(), message.log_time, message.publish_time)
        })
        .collect();
    let expected = [
        ("/start", 5_000, 5_000),
        ("/imu", 10_007_000, 10_000_000),
        ("/imu_gap", 20_007_000, 20_000_000),
        ("/spare_imu", 20_007_000, 20_000_000),
        ("/gnss", 30_007_000, 30_000_000),
        ("/baro", 40_007_000, 40_000_000),
        ("/mag", 40_007_000, 40_000_000),
        ("/airspeed", 40_007_000, 40_000_000),
        ("/range", 40_007_000, 40_000_000),
        ("/position", 40_007_000, 40_000_000),
        ("/velocity", 40_007_000, 40_000_000),
        ("/odometry", 40_007_000, 40_000_000),
        ("/heading", 40_007_000, 40_000_000),
        ("/solution/ekf", 60_000_000, 60_000_000),
        ("/report/ekf", 70_000_000, 70_000_000),
        ("/extra/winch", 80_000_000, 80_000_000),
    ]
    .map(|(topic, logged, published)| (topic.to_owned(), logged, published));
    assert_eq!(headers, expected);
}

/// A log without a kind of sensor doesn't mention it, so a new kind changes no byte of the logs that lack it.
#[test]
fn a_channel_is_in_the_file_only_if_it_has_a_message() {
    let path = scratch("channels");
    write_log(
        &path,
        &[LogItem::Start(start(0)), imu(10_000), event(20_000, range(1.0, 1.0))],
    );
    let bytes = fs::read(&path).unwrap();
    let summary = mcap::Summary::read(&bytes).unwrap().unwrap();
    let mut topics: Vec<_> = summary
        .channels
        .values()
        .map(|channel| channel.topic.as_str())
        .collect();
    topics.sort_unstable();
    assert_eq!(topics, ["/imu", "/range", "/start"]);
    assert!(summary.schemas.is_empty());
}

/// Writes a file as another program might: the given format record, then one message per channel.
fn foreign_log(path: &Path, format: Option<&str>, messages: &[(&str, &str)]) {
    let mut writer = mcap::WriteOptions::new()
        .compression(None)
        .create(fs::File::create(path).unwrap())
        .unwrap();
    if let Some(format) = format {
        let record = mcap::records::Metadata {
            name: "strapdown".to_owned(),
            metadata: BTreeMap::from([("format".to_owned(), format.to_owned())]),
        };
        writer.write_metadata(&record).unwrap();
    }
    for (topic, data) in messages {
        let channel = writer.add_channel(0, topic, "json", &BTreeMap::new()).unwrap();
        let header = mcap::records::MessageHeader {
            channel_id: channel,
            sequence: 0,
            log_time: 0,
            publish_time: 0,
        };
        writer.write_to_known_channel(&header, data.as_bytes()).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn another_format_is_refused_with_both_numbers() {
    let path = scratch("format");
    foreign_log(&path, Some("1"), &[]);
    let message = read_error(&path).to_string();
    assert!(message.contains("format.mcap"), "{message}");
    assert!(
        message.contains("format 1") && message.contains("format 2"),
        "{message}"
    );
}

#[test]
fn a_file_without_the_format_record_first_is_refused() {
    let path = scratch("unmarked");
    foreign_log(&path, None, &[]);
    assert!(LogReader::open(&path).is_err());
    foreign_log(&path, None, &[("/imu_gap", "{}")]);
    let message = LogReader::open(&path).unwrap_err().to_string();
    assert!(
        message.contains("unmarked.mcap") && message.contains("strapdown"),
        "{message}"
    );
}

#[test]
fn a_file_that_is_not_mcap_is_refused() {
    let path = scratch("text");
    fs::write(&path, "time,latitude,longitude\n0,45,10\n").unwrap();
    let message = LogReader::open(&path).unwrap_err().to_string();
    assert!(message.contains("text.mcap"), "{message}");
    let message = LogReader::open(&scratch("absent")).unwrap_err().to_string();
    assert!(message.contains("absent.mcap"), "{message}");
}

#[test]
fn an_unknown_channel_is_an_error_that_names_it() {
    let path = scratch("unknown");
    foreign_log(&path, Some("2"), &[("/barometer", "{}")]);
    let message = read_error(&path).to_string();
    assert!(
        message.contains("unknown.mcap") && message.contains("/barometer"),
        "{message}"
    );
}

#[test]
fn a_message_that_cannot_be_read_names_its_channel() {
    let path = scratch("unreadable");
    for data in [
        "not json",
        r#"{"vehicle":3,"measured_at_us":1}"#,
        r#"{"measured_at_us":1,"available_at_us":1,"until_us":2}"#,
        r#"{"vehicle":-1,"measured_at_us":1,"available_at_us":1,"until_us":2}"#,
        r#"{"vehicle":3,"measured_at_us":1,"available_at_us":1,"until_us":1e999}"#,
    ] {
        foreign_log(&path, Some("2"), &[("/imu_gap", data)]);
        let mut reader = LogReader::open(&path).unwrap();
        let message = reader.next().unwrap().unwrap_err().to_string();
        assert!(
            message.contains("unreadable.mcap") && message.contains("/imu_gap"),
            "{message}"
        );
        assert!(reader.next().is_none());
    }
}

#[test]
fn an_attitude_that_is_not_a_unit_quaternion_is_refused() {
    let path = scratch("attitude");
    let data = r#"{"vehicle":3,"time_us":0,"position_ecef_m":[0,0,0],"velocity_ecef_m_s":[0,0,0],
        "attitude_body_to_ecef_wxyz":[0,0,0,0],"sigmas":{"position_m":1,"velocity_m_s":1,
        "tilt_rad":1,"heading_rad":1,"accel_bias_m_s2":1,"gyro_bias_rad_s":1}}"#;
    foreign_log(&path, Some("2"), &[("/start", data)]);
    let message = read_error(&path).to_string();
    assert!(message.contains("/start") && message.contains("unit"), "{message}");
}

/// One message of format 2 on each channel, with every kind of velocity, measurement and outcome,
/// beside the item it stands for. No two numbers of a message are equal, and no matrix is symmetric.
fn format_2() -> Vec<(LogItem, &'static str, &'static str)> {
    let mut messages = format_2_starts();
    messages.extend(format_2_events());
    messages.extend(format_2_other_fixes());
    messages.extend(format_2_results());
    messages.extend(format_2_planar_results());
    messages.extend(format_2_flight());
    messages
}

fn rotation(w: f64, x: f64, y: f64, z: f64) -> Rot<strapdown::Body, strapdown::Ecef> {
    Rot::from_raw(UnitQuaternion::new_unchecked(Quaternion::new(w, x, y, z)))
}

/// A covariance whose rows count up from `first`, in SI units.
fn covariance<Q: Quantity>(first: f64) -> Covariance<Ned, Q> {
    let elements = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0].map(|step| first + step);
    Covariance::from_si(Matrix3::from_row_slice(&elements))
}

fn format_2_starts() -> Vec<(LogItem, &'static str, &'static str)> {
    let start = StartState {
        time: Micros(1),
        position: Vec3::earth_fixed::<length::meter>(2.5, 3.5, 4.5),
        velocity: Vec3::earth_fixed::<velocity::meter_per_second>(5.5, 6.5, 7.5),
        attitude: rotation(0.08, 0.16, 0.44, 0.88),
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(8.5),
            velocity: Velocity::new::<velocity::meter_per_second>(9.5),
            tilt: Angle::new::<angle::radian>(10.5),
            heading: Angle::new::<angle::radian>(11.5),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(12.5),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(13.5),
            baro_bias: Length::default(),
            mag_bias: MagneticFluxDensity::default(),
        },
    };
    // Those of the two biases are in the message only if they are stated.
    let mut with_biases = start;
    with_biases.sigmas.baro_bias = Length::new::<length::meter>(14.5);
    with_biases.sigmas.mag_bias = MagneticFluxDensity::new::<magnetic_flux_density::tesla>(15.5);
    // The biases themselves are there only if the start has any.
    let mut with_all = with_biases;
    with_all.biases = StartBiases {
        accel: Vec3::forward_right_down::<acceleration::meter_per_second_squared>(16.5, 17.5, 18.5),
        gyro: Vec3::forward_right_down::<angular_velocity::radian_per_second>(19.5, 20.5, 21.5),
        baro: Length::new::<length::meter>(22.5),
        mag: Vec3::forward_right_down::<magnetic_flux_density::tesla>(23.5, 24.5, 25.5),
    };
    vec![
        (
            LogItem::Start(start),
            "/start",
            r#"{"vehicle":3,"time_us":1,"position_ecef_m":[2.5,3.5,4.5],"velocity_ecef_m_s":[5.5,6.5,7.5],"attitude_body_to_ecef_wxyz":[0.08,0.16,0.44,0.88],"sigmas":{"position_m":8.5,"velocity_m_s":9.5,"tilt_rad":10.5,"heading_rad":11.5,"accel_bias_m_s2":12.5,"gyro_bias_rad_s":13.5}}"#,
        ),
        (
            LogItem::Start(with_biases),
            "/start",
            r#"{"vehicle":3,"time_us":1,"position_ecef_m":[2.5,3.5,4.5],"velocity_ecef_m_s":[5.5,6.5,7.5],"attitude_body_to_ecef_wxyz":[0.08,0.16,0.44,0.88],"sigmas":{"position_m":8.5,"velocity_m_s":9.5,"tilt_rad":10.5,"heading_rad":11.5,"accel_bias_m_s2":12.5,"gyro_bias_rad_s":13.5,"baro_bias_m":14.5,"mag_bias_t":15.5}}"#,
        ),
        (
            LogItem::Start(with_all),
            "/start",
            r#"{"vehicle":3,"time_us":1,"position_ecef_m":[2.5,3.5,4.5],"velocity_ecef_m_s":[5.5,6.5,7.5],"attitude_body_to_ecef_wxyz":[0.08,0.16,0.44,0.88],"biases":{"accel_m_s2":[16.5,17.5,18.5],"gyro_rad_s":[19.5,20.5,21.5],"baro_m":22.5,"mag_t":[23.5,24.5,25.5]},"sigmas":{"position_m":8.5,"velocity_m_s":9.5,"tilt_rad":10.5,"heading_rad":11.5,"accel_bias_m_s2":12.5,"gyro_bias_rad_s":13.5,"baro_bias_m":14.5,"mag_bias_t":15.5}}"#,
        ),
    ]
}

fn format_2_events() -> Vec<(LogItem, &'static str, &'static str)> {
    let sample = |measured_at, available_at, sample| {
        LogItem::Event(SensorEvent {
            measured_at: Micros(measured_at),
            available_at: Micros(available_at),
            sample,
        })
    };
    let increment = ImuIncrement {
        angle: Vec3::forward_right_down::<angle::radian>(17.5, 18.5, 19.5),
        velocity: Vec3::forward_right_down::<velocity::meter_per_second>(20.5, 21.5, 22.5),
        interval: Micros(16),
    };
    let fix = |velocity| {
        SensorSample::Gnss(GnssFix {
            position: Vec3::earth_fixed::<length::meter>(28.5, 29.5, 30.5),
            position_covariance: covariance(31.0),
            has_height: true,
            velocity,
        })
    };
    let ground = FixVelocity::Ground {
        north: Velocity::new::<velocity::meter_per_second>(40.5),
        east: Velocity::new::<velocity::meter_per_second>(41.5),
        covariance: Covariance::from_si(Matrix2::new(42.0, 43.0, 44.0, 45.0)),
    };
    let full = FixVelocity::Full {
        velocity: Vec3::earth_fixed::<velocity::meter_per_second>(46.5, 47.5, 48.5),
        covariance: covariance(49.0),
    };
    vec![
        (
            sample(14, 15, SensorSample::Imu(increment)),
            "/imu",
            r#"{"vehicle":3,"measured_at_us":14,"available_at_us":15,"interval_us":16,"angle_rad":[17.5,18.5,19.5],"velocity_m_s":[20.5,21.5,22.5]}"#,
        ),
        (
            sample(
                14,
                15,
                SensorSample::SpareImu(SpareImuSample {
                    imu: ImuId(2),
                    increment,
                }),
            ),
            "/spare_imu",
            r#"{"vehicle":3,"imu":2,"measured_at_us":14,"available_at_us":15,"interval_us":16,"angle_rad":[17.5,18.5,19.5],"velocity_m_s":[20.5,21.5,22.5]}"#,
        ),
        (
            sample(23, 24, SensorSample::ImuGap { until: Micros(25) }),
            "/imu_gap",
            r#"{"vehicle":3,"measured_at_us":23,"available_at_us":24,"until_us":25}"#,
        ),
        (
            sample(26, 27, fix(FixVelocity::None)),
            "/gnss",
            r#"{"vehicle":3,"measured_at_us":26,"available_at_us":27,"position_ecef_m":[28.5,29.5,30.5],"position_covariance_ned_m2":[[31.0,32.0,33.0],[34.0,35.0,36.0],[37.0,38.0,39.0]],"velocity":{"kind":"none"}}"#,
        ),
        (
            sample(26, 27, fix(ground)),
            "/gnss",
            r#"{"vehicle":3,"measured_at_us":26,"available_at_us":27,"position_ecef_m":[28.5,29.5,30.5],"position_covariance_ned_m2":[[31.0,32.0,33.0],[34.0,35.0,36.0],[37.0,38.0,39.0]],"velocity":{"kind":"ground","north_east_m_s":[40.5,41.5],"covariance_ne_m2_s2":[[42.0,43.0],[44.0,45.0]]}}"#,
        ),
        (
            sample(26, 27, fix(full)),
            "/gnss",
            r#"{"vehicle":3,"measured_at_us":26,"available_at_us":27,"position_ecef_m":[28.5,29.5,30.5],"position_covariance_ned_m2":[[31.0,32.0,33.0],[34.0,35.0,36.0],[37.0,38.0,39.0]],"velocity":{"kind":"full","velocity_ecef_m_s":[46.5,47.5,48.5],"covariance_ned_m2_s2":[[49.0,50.0,51.0],[52.0,53.0,54.0],[55.0,56.0,57.0]]}}"#,
        ),
        (
            sample(105, 106, baro(107.5, 108.5)),
            "/baro",
            r#"{"vehicle":3,"measured_at_us":105,"available_at_us":106,"pressure_pa":107.5,"sigma_pa":108.5}"#,
        ),
        (
            sample(109, 110, mag([111.5, 112.5, 113.5], 114.5)),
            "/mag",
            r#"{"vehicle":3,"measured_at_us":109,"available_at_us":110,"field_body_t":[111.5,112.5,113.5],"sigma_t":114.5}"#,
        ),
        (
            sample(115, 116, airspeed(117.5, 118.5)),
            "/airspeed",
            r#"{"vehicle":3,"measured_at_us":115,"available_at_us":116,"dynamic_pressure_pa":117.5,"sigma_pa":118.5}"#,
        ),
        (
            sample(119, 120, range(121.5, 122.5)),
            "/range",
            r#"{"vehicle":3,"measured_at_us":119,"available_at_us":120,"distance_m":121.5,"sigma_m":122.5}"#,
        ),
    ]
}

/// Fixes that aren't from GNSS.
fn format_2_other_fixes() -> Vec<(LogItem, &'static str, &'static str)> {
    let sample = |measured_at, available_at, sample| {
        LogItem::Event(SensorEvent {
            measured_at: Micros(measured_at),
            available_at: Micros(available_at),
            sample,
        })
    };
    vec![
        (
            sample(
                123,
                124,
                other_position(
                    7,
                    [125.5, 126.5, 127.5],
                    *covariance::<Position>(128.0).si(),
                    [137.5, 138.5, 139.5],
                ),
            ),
            "/position",
            r#"{"vehicle":3,"measured_at_us":123,"available_at_us":124,"source":7,"position_ecef_m":[125.5,126.5,127.5],"covariance_ned_m2":[[128.0,129.0,130.0],[131.0,132.0,133.0],[134.0,135.0,136.0]],"lever_arm_body_m":[137.5,138.5,139.5],"is_reference":false}"#,
        ),
        // Without a height.
        (
            sample(
                125,
                126,
                other_position(
                    7,
                    [125.5, 126.5, 0.0],
                    Matrix3::from_diagonal(&[4.0, 9.0, f64::INFINITY].into()),
                    [0.0; 3],
                ),
            ),
            "/position",
            r#"{"vehicle":3,"measured_at_us":125,"available_at_us":126,"source":7,"position_ecef_m":[125.5,126.5,0.0],"covariance_ned_m2":[[4.0,0.0,0.0],[0.0,9.0,0.0],[0.0,0.0,0.0]],"has_height":false,"lever_arm_body_m":[0.0,0.0,0.0],"is_reference":false}"#,
        ),
        (
            sample(
                140,
                141,
                other_velocity(
                    8,
                    [142.5, 143.5, 144.5],
                    *covariance::<Position>(145.0).si(),
                    [154.5, 155.5, 156.5],
                ),
            ),
            "/velocity",
            r#"{"vehicle":3,"measured_at_us":140,"available_at_us":141,"source":8,"velocity_ned_m_s":[142.5,143.5,144.5],"covariance_ned_m2_s2":[[145.0,146.0,147.0],[148.0,149.0,150.0],[151.0,152.0,153.0]],"lever_arm_body_m":[154.5,155.5,156.5]}"#,
        ),
        (
            sample(
                157,
                158,
                odometry(9, [Some([159.5, 160.5]), Some([161.5, 162.5]), Some([163.5, 164.5])]),
            ),
            "/odometry",
            r#"{"vehicle":3,"measured_at_us":157,"available_at_us":158,"source":9,"forward_m_s":{"value":159.5,"sigma":160.5},"right_m_s":{"value":161.5,"sigma":162.5},"turn_rate_rad_s":{"value":163.5,"sigma":164.5}}"#,
        ),
        (
            sample(165, 166, odometry(10, [Some([167.5, 168.5]), None, None])),
            "/odometry",
            r#"{"vehicle":3,"measured_at_us":165,"available_at_us":166,"source":10,"forward_m_s":{"value":167.5,"sigma":168.5}}"#,
        ),
        (
            sample(180, 181, water_speed(12, [Some([182.5, 183.5]), Some([184.5, 185.5])])),
            "/water_speed",
            r#"{"vehicle":3,"measured_at_us":180,"available_at_us":181,"source":12,"forward_m_s":{"value":182.5,"sigma":183.5},"right_m_s":{"value":184.5,"sigma":185.5}}"#,
        ),
        (
            sample(169, 170, other_heading(11, 171.5, 172.5)),
            "/heading",
            r#"{"vehicle":3,"measured_at_us":169,"available_at_us":170,"source":11,"heading_rad":171.5,"sigma_rad":172.5}"#,
        ),
    ]
}

fn format_2_results() -> Vec<(LogItem, &'static str, &'static str)> {
    let solution = NavSolution {
        time: Micros(58),
        position: Vec3::earth_fixed::<length::meter>(59.5, 60.5, 61.5),
        velocity: Vec3::earth_fixed::<velocity::meter_per_second>(62.5, 63.5, 64.5),
        attitude: rotation(-0.88, 0.44, -0.16, 0.08),
        accel_bias: Vec3::forward_right_down::<acceleration::meter_per_second_squared>(65.5, 66.5, 67.5),
        gyro_bias: Vec3::forward_right_down::<angular_velocity::radian_per_second>(68.5, 69.5, 70.5),
        position_covariance: covariance(71.0),
        velocity_covariance: covariance(80.0),
        attitude_covariance: covariance(89.0),
    };
    let report = |time, kind, nis, degrees_of_freedom, outcome| LogItem::Report {
        name: "ukf".to_owned(),
        report: MeasurementReport {
            measured_at: Micros(time),
            kind,
            nis,
            degrees_of_freedom,
            outcome,
        },
    };
    let (position, velocity) = (MeasurementKind::GnssPosition, MeasurementKind::GnssVelocity);
    vec![
        (
            LogItem::Solution {
                name: "ekf".to_owned(),
                solution,
            },
            "/solution/ekf",
            r#"{"vehicle":3,"time_us":58,"position_ecef_m":[59.5,60.5,61.5],"velocity_ecef_m_s":[62.5,63.5,64.5],"attitude_body_to_ecef_wxyz":[-0.88,0.44,-0.16,0.08],"accel_bias_m_s2":[65.5,66.5,67.5],"gyro_bias_rad_s":[68.5,69.5,70.5],"position_covariance_ned_m2":[[71.0,72.0,73.0],[74.0,75.0,76.0],[77.0,78.0,79.0]],"velocity_covariance_ned_m2_s2":[[80.0,81.0,82.0],[83.0,84.0,85.0],[86.0,87.0,88.0]],"attitude_covariance_ned_rad2":[[89.0,90.0,91.0],[92.0,93.0,94.0],[95.0,96.0,97.0]]}"#,
        ),
        (
            report(98, position, Some(99.5), 3, Outcome::Accepted),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":98,"kind":"gnss_position","nis":99.5,"degrees_of_freedom":3,"outcome":"accepted"}"#,
        ),
        (
            report(100, velocity, Some(101.5), 2, Outcome::Forced),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":100,"kind":"gnss_velocity","nis":101.5,"degrees_of_freedom":2,"outcome":"forced"}"#,
        ),
        (
            report(102, position, Some(103.5), 3, Outcome::Rejected),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":102,"kind":"gnss_position","nis":103.5,"degrees_of_freedom":3,"outcome":"rejected"}"#,
        ),
        (
            report(104, velocity, None, 2, Outcome::Unused),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":104,"kind":"gnss_velocity","nis":null,"degrees_of_freedom":2,"outcome":"unused"}"#,
        ),
        (
            report(106, MeasurementKind::BaroHeight, Some(107.5), 1, Outcome::Accepted),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":106,"kind":"baro_height","nis":107.5,"degrees_of_freedom":1,"outcome":"accepted"}"#,
        ),
        (
            report(108, MeasurementKind::MagHeading, None, 1, Outcome::Unused),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":108,"kind":"mag_heading","nis":null,"degrees_of_freedom":1,"outcome":"unused"}"#,
        ),
        (
            report(109, MeasurementKind::Airspeed, Some(0.5), 1, Outcome::Accepted),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":109,"kind":"airspeed","nis":0.5,"degrees_of_freedom":1,"outcome":"accepted"}"#,
        ),
        (
            report(109, MeasurementKind::Sideslip, Some(20.5), 1, Outcome::Rejected),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":109,"kind":"sideslip","nis":20.5,"degrees_of_freedom":1,"outcome":"rejected"}"#,
        ),
        (
            report(
                110,
                MeasurementKind::Position(SourceId(7)),
                Some(111.5),
                3,
                Outcome::Accepted,
            ),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":110,"kind":{"position":7},"nis":111.5,"degrees_of_freedom":3,"outcome":"accepted"}"#,
        ),
        (
            report(
                112,
                MeasurementKind::Velocity(SourceId(8)),
                Some(113.5),
                3,
                Outcome::Rejected,
            ),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":112,"kind":{"velocity":8},"nis":113.5,"degrees_of_freedom":3,"outcome":"rejected"}"#,
        ),
        (
            report(114, MeasurementKind::Custom(SourceId(9)), None, 2, Outcome::Unused),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":114,"kind":{"custom":9},"nis":null,"degrees_of_freedom":2,"outcome":"unused"}"#,
        ),
    ]
}

/// Reports on a vehicle that stands, and on what flat ground needs.
fn format_2_planar_results() -> Vec<(LogItem, &'static str, &'static str)> {
    let report = |time, kind, nis, degrees_of_freedom, outcome| LogItem::Report {
        name: "ukf".to_owned(),
        report: MeasurementReport {
            measured_at: Micros(time),
            kind,
            nis,
            degrees_of_freedom,
            outcome,
        },
    };
    vec![
        (
            report(
                116,
                MeasurementKind::Odometry(SourceId(1)),
                Some(117.5),
                2,
                Outcome::Accepted,
            ),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":116,"kind":{"odometry":1},"nis":117.5,"degrees_of_freedom":2,"outcome":"accepted"}"#,
        ),
        (
            report(120, MeasurementKind::StandingStill, Some(121.5), 3, Outcome::Accepted),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":120,"kind":"standing_still","nis":121.5,"degrees_of_freedom":3,"outcome":"accepted"}"#,
        ),
        (
            report(122, MeasurementKind::ImuAtRest, None, 6, Outcome::Unused),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":122,"kind":"imu_at_rest","nis":null,"degrees_of_freedom":6,"outcome":"unused"}"#,
        ),
        (
            report(126, MeasurementKind::Range, Some(127.5), 1, Outcome::Rejected),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":126,"kind":"range","nis":127.5,"degrees_of_freedom":1,"outcome":"rejected"}"#,
        ),
        (
            report(124, MeasurementKind::Gravity, Some(125.5), 3, Outcome::Accepted),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":124,"kind":"gravity","nis":125.5,"degrees_of_freedom":3,"outcome":"accepted"}"#,
        ),
        (
            report(
                118,
                MeasurementKind::Heading(SourceId(2)),
                Some(119.5),
                1,
                Outcome::Forced,
            ),
            "/report/ukf",
            r#"{"vehicle":3,"measured_at_us":118,"kind":{"heading":2},"nis":119.5,"degrees_of_freedom":1,"outcome":"forced"}"#,
        ),
    ]
}

/// What only the log of a simulated flight has.
fn format_2_flight() -> Vec<(LogItem, &'static str, &'static str)> {
    let truth = FlightTruth {
        time: Micros(110),
        state: BodyState {
            position: Vec3::earth_fixed::<length::meter>(111.5, 112.5, 113.5),
            velocity: Vec3::earth_fixed::<velocity::meter_per_second>(114.5, 115.5, 116.5),
            attitude: rotation(0.16, 0.08, 0.88, 0.44),
            rate: Vec3::forward_right_down::<angular_velocity::radian_per_second>(117.5, 118.5, 119.5),
        },
        airspeed: Velocity::new::<velocity::meter_per_second>(120.5),
    };
    vec![
        (
            LogItem::Truth(truth),
            "/truth",
            r#"{"vehicle":3,"time_us":110,"position_ecef_m":[111.5,112.5,113.5],"velocity_ecef_m_s":[114.5,115.5,116.5],"attitude_body_to_ecef_wxyz":[0.16,0.08,0.88,0.44],"rate_rad_s":[117.5,118.5,119.5],"airspeed_m_s":120.5}"#,
        ),
        (
            extra(121),
            "/extra/winch",
            r#"{"vehicle":3,"time_us":121,"is_out":true,"line_m":[122.5,null],"load_n":123.5,"turns":124}"#,
        ),
    ]
}

/// Something at `time` that another program logs, with a field of each kind.
fn extra(time: u64) -> LogItem {
    let fields = r#"{"turns":124,"load_n":123.5,"line_m":[122.5,null],"is_out":true}"#;
    LogItem::Extra {
        name: "winch".to_owned(),
        time: Micros(time),
        fields: serde_json::from_str(fields).unwrap(),
    }
}

/// Every message has these two fields already, and an object with the same field twice can't be read.
#[test]
fn an_extra_item_cannot_have_the_fields_that_every_message_has() {
    let path = scratch("extra_fields");
    let mut writer = LogWriter::create(&path).unwrap();
    for field in ["vehicle", "time_us"] {
        let item = LogItem::Extra {
            name: "winch".to_owned(),
            time: Micros(0),
            fields: std::iter::once((field.to_owned(), 1.into())).collect(),
        };
        let message = writer.write(VehicleId(0), &item).unwrap_err().to_string();
        assert!(message.contains("/extra/winch") && message.contains(field), "{message}");
    }
    writer.finish().unwrap();
    assert_eq!(read_log(&path), []);
}

#[test]
fn messages_of_format_2_read_as_their_items() {
    let path = scratch("format_2_read");
    let messages: Vec<_> = format_2().iter().map(|(_, topic, json)| (*topic, *json)).collect();
    foreign_log(&path, Some("2"), &messages);
    let items: Vec<_> = format_2().into_iter().map(|(item, _, _)| item).collect();
    assert_same_bits(&read_log(&path), &items);
    let mut records = LogReader::open(&path).unwrap();
    assert!(records.all(|record| record.unwrap().vehicle == VehicleId(3)));
}

#[test]
fn items_are_written_as_messages_of_format_2() {
    let path = scratch("format_2_written");
    let items: Vec<_> = format_2().into_iter().map(|(item, _, _)| item).collect();
    write_log_of(VehicleId(3), &path, &items);
    let bytes = fs::read(&path).unwrap();
    let written: Vec<_> = mcap::MessageStream::new(&bytes)
        .unwrap()
        .map(|message| {
            let message = message.unwrap();
            let json = String::from_utf8(message.data.into_owned()).unwrap();
            (message.channel.topic.clone(), json)
        })
        .collect();
    let expected: Vec<_> = format_2()
        .iter()
        .map(|(_, topic, json)| ((*topic).to_owned(), (*json).to_owned()))
        .collect();
    assert_eq!(written, expected);
}
