//! Logs written and read through the public interface.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use strapdown::nalgebra::{Matrix2, Matrix3, UnitQuaternion, Vector2};
use strapdown::{
    FixVelocity, Geodetic, GnssFix, ImuIncrement, MeasurementKind, MeasurementReport, Micros, NavSolution, Outcome,
    Rot, SensorEvent, SensorSample, SensorSource, StartSigmas, StartState, Vec3,
};
use strapdown_cli::log::{LogError, LogItem, LogReader, LogWriter};
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, SimulatedSensors, Weave};

/// A path for one test's log. Each test needs its own name.
fn scratch(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}.mcap"))
}

fn write_log(path: &Path, items: &[LogItem]) {
    let mut writer = LogWriter::create(path).unwrap();
    for item in items {
        writer.write(item).unwrap();
    }
    writer.finish().unwrap();
}

fn read_log(path: &Path) -> Vec<LogItem> {
    LogReader::open(path).unwrap().collect::<Result<_, _>>().unwrap()
}

/// The error of a log that cannot be opened or read to its end.
fn read_error(path: &Path) -> LogError {
    match LogReader::open(path) {
        Err(error) => error,
        Ok(mut reader) => reader.find_map(Result::err).expect("the log was read without an error"),
    }
}

fn start(time: u64) -> StartState {
    let place = Geodetic::from_degrees(45.0, -75.0, 100.0);
    StartState {
        time: Micros(time),
        position: place.to_ecef(),
        velocity: Vec3::new(1.0 / 3.0, -0.0, 5e-324),
        attitude: Rot::from_raw(UnitQuaternion::from_euler_angles(0.1, -0.2, 3.0)),
        sigmas: StartSigmas {
            position: 2.0,
            velocity: 0.2,
            tilt: 0.02,
            heading: 0.05,
            accel_bias: 0.03,
            gyro_bias: 1e-3,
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
        angle: Vec3::new(1e-3, -2e-3, 0.1 + 0.2),
        velocity: Vec3::new(f64::MIN_POSITIVE, -9.81e-2, f64::MAX),
        interval: Micros(10_000),
    };
    event(time, SensorSample::Imu(increment))
}

fn gnss(time: u64, velocity: FixVelocity) -> LogItem {
    let fix = GnssFix {
        position: Geodetic::from_degrees(45.0, -75.0, 100.0).to_ecef(),
        // Not symmetric, so that a transposed matrix would show.
        position_covariance: Matrix3::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0),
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
        accel_bias: Vec3::new(0.01, 0.02, 0.03),
        gyro_bias: Vec3::new(-1e-4, 2e-4, -3e-4),
        position_covariance: Matrix3::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0) / 7.0,
        velocity_covariance: Matrix3::identity() / 3.0,
        attitude_covariance: Matrix3::identity() * 1e-5,
    }
}

fn solution(name: &str, time: u64) -> LogItem {
    LogItem::Solution {
        name: name.to_owned(),
        solution: nav_solution(time),
    }
}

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
        gnss(30_000, FixVelocity::None),
        gnss(
            40_000,
            FixVelocity::Ground {
                north_east: Vector2::new(3.0, -4.0),
                covariance: Matrix2::new(1.0, 2.0, 3.0, 4.0),
            },
        ),
        gnss(
            50_000,
            FixVelocity::Full {
                velocity: Vec3::new(1.0, 2.0, 3.0),
                covariance: Matrix3::identity(),
            },
        ),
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
    let motion = PrescribedMotion::new(Geodetic::from_degrees(45.0, 10.0, 100.0), Weave::default());
    let receiver = GnssErrors {
        position_ned: [1.5, 1.5, 3.0],
        velocity_ned: [0.1, 0.1, 0.2],
        interval: Micros(1_000_000),
        first_at: Micros(1_000_000),
        lever_arm: Vec3::new(0.5, 0.0, -1.0),
    };
    let mut sensors = SimulatedSensors::new(
        motion,
        ImuErrors::BMI088,
        Micros(10_000),
        Some(receiver),
        Micros(60_000_000),
        7,
    )
    .unwrap();
    let truth = sensors.truth();
    let mut items = vec![LogItem::Start(StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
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
            Ok(item) => read.push(item),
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
                        Ok(item) => read.push(item),
                        Err(_) => errors += 1,
                    }
                }
            }
        }
        assert_eq!(errors, 1, "cut to {length} bytes");
        assert_same_bits(&read, &items[..read.len()]);
    }
}

/// Each byte of a log in turn is damaged in a few ways. Nothing wrong is ever read as data.
#[test]
fn a_damaged_byte_never_panics_or_changes_an_item() {
    let items = every_kind();
    let path = scratch("damaged");
    write_log(&path, &items);
    let bytes = fs::read(&path).unwrap();
    for (position, &byte) in bytes.iter().enumerate() {
        for damaged in [0, 0x7f, 0xff, byte ^ 1, byte.wrapping_add(40)] {
            let mut copy = bytes.clone();
            copy[position] = damaged;
            fs::write(&path, &copy).unwrap();
            let Ok(reader) = LogReader::open(&path) else {
                continue;
            };
            let read: Vec<_> = reader.map_while(Result::ok).collect();
            assert!(
                read.len() <= items.len() && read == items[..read.len()],
                "byte {position} as {damaged}"
            );
        }
    }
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
        writer.write(item).unwrap();
    }
    std::mem::forget(writer);
    let whole = scratch("killed_whole");
    write_log(&whole, &items);
    let lost_bytes = fs::metadata(&whole).unwrap().len() - fs::metadata(&path).unwrap().len();

    let mut read = Vec::new();
    let mut failed = false;
    for item in LogReader::open(&path).unwrap() {
        match item {
            Ok(item) => read.push(item),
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
    assert_eq!(reader.next().unwrap().unwrap(), items[1]);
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
    bad_start.sigmas.heading = f64::INFINITY;
    let mut bad_solution = nav_solution(0);
    bad_solution.attitude_covariance[(2, 1)] = f64::NAN;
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
                    north_east: Vector2::new(f64::NEG_INFINITY, 0.0),
                    covariance: Matrix2::identity(),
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
    writer.write(&good[0]).unwrap();
    for (item, channel) in &bad {
        let message = writer.write(item).unwrap_err().to_string();
        assert!(message.contains(channel) && message.contains("finite"), "{message}");
    }
    writer.write(&good[1]).unwrap();
    writer.finish().unwrap();
    assert_eq!(fs::read(&path).unwrap(), fs::read(&without).unwrap());
}

#[test]
fn a_time_too_late_for_nanoseconds_is_refused() {
    let path = scratch("late");
    let mut writer = LogWriter::create(&path).unwrap();
    let message = writer
        .write(&LogItem::Start(start(u64::MAX / 1000 + 1)))
        .unwrap_err()
        .to_string();
    assert!(message.contains("late.mcap") && message.contains("/start"), "{message}");
    writer.write(&LogItem::Start(start(u64::MAX / 1000))).unwrap();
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

#[test]
fn messages_carry_their_channels_and_times_in_nanoseconds() {
    let path = scratch("headers");
    write_log(
        &path,
        &[
            LogItem::Start(start(5)),
            imu(10_000),
            event(20_000, SensorSample::ImuGap { until: Micros(30_000) }),
            gnss(30_000, FixVelocity::None),
            solution("ekf", 60_000),
            report("ekf", 70_000, None, MeasurementKind::GnssPosition, Outcome::Unused),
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
        ("/gnss", 30_007_000, 30_000_000),
        ("/solution/ekf", 60_000_000, 60_000_000),
        ("/report/ekf", 70_000_000, 70_000_000),
    ]
    .map(|(topic, logged, published)| (topic.to_owned(), logged, published));
    assert_eq!(headers, expected);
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
    foreign_log(&path, Some("2"), &[]);
    let message = read_error(&path).to_string();
    assert!(message.contains("format.mcap"), "{message}");
    assert!(
        message.contains("format 2") && message.contains("format 1"),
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
    foreign_log(&path, Some("1"), &[("/barometer", "{}")]);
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
        r#"{"measured_at_us":1}"#,
        r#"{"measured_at_us":1,"available_at_us":1,"until_us":1e999}"#,
    ] {
        foreign_log(&path, Some("1"), &[("/imu_gap", data)]);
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
    let data = r#"{"time_us":0,"position_ecef_m":[0,0,0],"velocity_ecef_m_s":[0,0,0],
        "attitude_body_to_ecef_wxyz":[0,0,0,0],"sigmas":{"position_m":1,"velocity_m_s":1,
        "tilt_rad":1,"heading_rad":1,"accel_bias_m_s2":1,"gyro_bias_rad_s":1}}"#;
    foreign_log(&path, Some("1"), &[("/start", data)]);
    let message = read_error(&path).to_string();
    assert!(message.contains("/start") && message.contains("unit"), "{message}");
}
