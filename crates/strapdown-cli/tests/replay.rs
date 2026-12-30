//! Replays through the public interface.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::cell::RefCell;
use std::fs;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, time, velocity,
};
use strapdown::{
    AccelBiasWalk, AccelNoise, AirspeedSample, BaroBiasWalk, BaroSample, Covariance, Estimator, FixVelocity,
    GateConfig, Geodetic, GnssFix, GyroBiasWalk, GyroNoise, Ins, InsConfig, InsFilter, InsNoise, LastingGnssError,
    LatitudeLongitude, MagBiasWalk, MagSample, MeasurementKind, MeasurementReport, Micros, NavError, NavSolution,
    NavState15, Outcome, Position, RangeSample, RollPitchHeading, SensorEvent, SensorSample, SensorSource, StartBiases,
    StartSigmas, StartState, Vec3, WindWalk,
};
use strapdown_cli::OutcomeCounts;
use strapdown_cli::config::{EstimatorConfig, EstimatorKind, Output, ReplayConfig, Source};
use strapdown_cli::log::{LogItem, LogReader, LogWriter};
use strapdown_cli::replay::{AnyIns, NamedEstimator, ReplayError, Summary, replay_estimators, run, summary_table};
use strapdown_cli::score::{
    ErrorSummary, Track, Withhold, Withholding, horizontal_errors, score_estimator, score_withheld,
};
use strapdown_physics::{
    GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Stationary, Trajectory, VehicleId, Weave,
};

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

/// The time between IMU samples: 10 ms.
const STEP: u64 = 10_000;
const SECOND: u64 = 1_000_000;

/// The uncertainty of every start here.
fn sigmas() -> StartSigmas {
    StartSigmas {
        position: Length::new::<length::meter>(2.0),
        velocity: Velocity::new::<velocity::meter_per_second>(0.2),
        tilt: Angle::new::<angle::radian>(0.02),
        heading: Angle::new::<angle::radian>(0.05),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        baro_bias: Length::default(),
        mag_bias: MagneticFluxDensity::default(),
    }
}

fn origin() -> Geodetic {
    place(45.0, 10.0, 100.0)
}

fn in_metres(length: Length) -> f64 {
    length.get::<length::meter>()
}

/// An empty folder for one test. Each test needs its own name.
fn empty_folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("replay").join(name);
    if folder.exists() {
        fs::remove_dir_all(&folder).unwrap();
    }
    fs::create_dir_all(&folder).unwrap();
    folder
}

/// The names in `folder`, in order.
fn names(folder: &Path) -> Vec<String> {
    let entries = fs::read_dir(folder).unwrap();
    let mut names: Vec<_> = entries
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

fn write_log(path: &Path, items: &[LogItem]) {
    let mut writer = LogWriter::create(path).unwrap();
    for item in items {
        writer.write(VehicleId(0), item).unwrap();
    }
    writer.finish().unwrap();
}

fn read_log(path: &Path) -> Vec<LogItem> {
    LogReader::open(path)
        .unwrap()
        .map(|record| record.unwrap().item)
        .collect()
}

/// The solutions that the estimator called `name` wrote to the log in `folder`.
fn solutions(folder: &Path, name: &str) -> Vec<NavSolution> {
    let of_name = |item| match item {
        LogItem::Solution { name: from, solution } if from == name => Some(solution),
        _ => None,
    };
    read_log(&folder.join("replay.mcap"))
        .into_iter()
        .filter_map(of_name)
        .collect()
}

/// The reports that the estimator called `name` wrote to the log in `folder`.
fn reports(folder: &Path, name: &str) -> Vec<MeasurementReport> {
    let of_name = |item| match item {
        LogItem::Report { name: from, report } if from == name => Some(report),
        _ => None,
    };
    read_log(&folder.join("replay.mcap"))
        .into_iter()
        .filter_map(of_name)
        .collect()
}

/// A replay of `log` into `folder`.
fn config(log: &Path, folder: &Path, estimators: &[EstimatorConfig]) -> ReplayConfig {
    ReplayConfig {
        source: Source::Recording {
            path: log.to_owned(),
            date: None,
            align: false,
        },
        withhold: None,
        corrupt: None,
        estimator: estimators.to_vec(),
        parts: None,
        output: Output::new(folder.to_owned()),
    }
}

const fn ekf() -> EstimatorConfig {
    EstimatorConfig::new(EstimatorKind::Ekf)
}

const fn ukf() -> EstimatorConfig {
    EstimatorConfig::new(EstimatorKind::Ukf)
}

/// A receiver with a fix a second, each 4 ms after an IMU sample.
fn receiver() -> GnssErrors {
    GnssErrors {
        sky: None,
        position_ned: [1.5, 1.5, 3.0].map(Length::new::<length::meter>),
        velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(SECOND),
        first_at: Micros(1_004_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    }
}

/// The true start of `motion`, and what the sensors report along it.
fn record<M: Trajectory>(
    motion: PrescribedMotion<M>,
    imu: ImuErrors,
    receiver: Option<GnssErrors>,
    seconds: u64,
) -> (StartState, Vec<SensorEvent>) {
    let duration = Micros(seconds.saturating_mul(SECOND));
    let mut sensors = SimulatedSensors::new(motion, imu, Micros(STEP), receiver, duration, Seed::single(7)).unwrap();
    let truth = sensors.truth();
    let start = StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: sigmas(),
    };
    let mut events = Vec::new();
    while let Ok(Some(event)) = sensors.next() {
        events.push(event);
    }
    (start, events)
}

/// A drive along a weave, with the errors of a good IMU.
fn drive(seconds: u64) -> (StartState, Vec<SensorEvent>) {
    let motion = PrescribedMotion::new(origin(), Weave::default());
    record(motion, ImuErrors::bmi088(), Some(receiver()), seconds)
}

/// A vehicle at rest at `place` with a perfect IMU and no receiver.
fn at_rest(place: Geodetic, seconds: u64) -> (StartState, Vec<SensorEvent>) {
    let motion = PrescribedMotion::new(
        place,
        Stationary {
            attitude: RollPitchHeading::default(),
        },
    );
    record(motion, ImuErrors::perfect(), None, seconds)
}

/// The run as it would be `by` microseconds later.
fn later((mut start, mut events): (StartState, Vec<SensorEvent>), by: u64) -> (StartState, Vec<SensorEvent>) {
    let delay = |time: &mut Micros| time.0 = time.0.saturating_add(by);
    delay(&mut start.time);
    for event in &mut events {
        delay(&mut event.measured_at);
        delay(&mut event.available_at);
    }
    (start, events)
}

fn items((start, events): &(StartState, Vec<SensorEvent>)) -> Vec<LogItem> {
    let events = events.iter().copied().map(LogItem::Event);
    std::iter::once(LogItem::Start(*start)).chain(events).collect()
}

/// A fix at `time`, `[north, east, down]` metres from `position`, whose position has a standard
/// deviation of `sigma` along every axis.
fn fix_near(position: &Vec3<strapdown::Ecef, Position>, offset: [f64; 3], sigma: f64) -> GnssFix {
    let [north, east, down] = offset;
    let axes = Geodetic::from_ecef(position).unwrap().ned_to_ecef();
    GnssFix {
        position: *position + axes * Vec3::north_east_down::<length::meter>(north, east, down),
        position_covariance: Covariance::from_standard_deviations::<length::meter>([sigma; 3]),
        has_height: true,
        velocity: FixVelocity::None,
    }
}

fn with_velocity(fix: GnssFix) -> GnssFix {
    GnssFix {
        velocity: FixVelocity::Full {
            velocity: Vec3::zeros(),
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
        },
        ..fix
    }
}

fn at(time: u64, sample: SensorSample) -> SensorEvent {
    SensorEvent {
        measured_at: Micros(time),
        available_at: Micros(time),
        sample,
    }
}

/// `Debug` prints every `f64` with the digits that tell it from any other, so equal text means equal
/// bits.
fn bits<T: std::fmt::Debug>(values: &[T]) -> Vec<String> {
    values.iter().map(|value| format!("{value:?}")).collect()
}

fn text(error: &ReplayError) -> String {
    error.to_string()
}

/// What an INS built in code around `filter` gives: its solution after every IMU sample, and its
/// reports.
fn by_hand<F: InsFilter<f64, 0, 15>>(
    filter: F,
    config: InsConfig,
    (start, events): &(StartState, Vec<SensorEvent>),
) -> (Vec<NavSolution>, Vec<MeasurementReport>) {
    let mut ins = Ins::new(filter, start.time, config).unwrap();
    let (mut solutions, mut reports) = (Vec::new(), Vec::new());
    for event in events {
        ins.handle(event, &mut |report| reports.push(report)).unwrap();
        if matches!(event.sample, SensorSample::Imu(_)) {
            solutions.push(ins.solution());
        }
    }
    (solutions, reports)
}

#[test]
fn code_and_config_give_identical_output() {
    let folder = empty_folder("code_and_config");
    let recording = drive(30);
    let log = folder.join("drive.mcap");
    write_log(&log, &items(&recording));
    let settings = "accel_noise_m_s2_per_sqrt_hz = 0.04\ngyro_noise_rad_s_per_sqrt_hz = 2e-3\n\
                    accel_bias_walk_m_s2_per_sqrt_s = 3e-4\ngyro_bias_walk_rad_s_per_sqrt_s = 4e-6\n\
                    gnss_lever_arm_m = [0.5, 0, -1]\ngate_probability = 0.5\ngate_inflation = 1.25\n\
                    gate_forced_after = 3\ngnss_lasting_error_ned_m = [1, 2, 3]\ngnss_unmodeled_velocity_m_s = 0.3\ngnss_timing_error_s = 0.02\nunaided_acceleration_m_s2 = 0.4\nmoves_nose_first = true\n";
    let toml = format!(
        "[source]\nkind = \"recording\"\npath = {log:?}\n\n\
         [[estimator]]\nkind = \"ekf\"\n{settings}\n[[estimator]]\nkind = \"ukf\"\n{settings}\n\
         [output]\nfolder = {folder:?}\nsolution_interval_s = 0\n"
    );
    let path = folder.join("replay.toml");
    fs::write(&path, toml).unwrap();
    run(&ReplayConfig::read(&path).unwrap()).unwrap();

    let noise = InsNoise {
        accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.04),
        gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(2e-3),
        accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(3e-4),
        gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(4e-6),
        baro_bias: BaroBiasWalk::from_si(0.0),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::LIGHT_TURBULENCE,
        blocks: strapdown::BlockNoise::DEFAULT,
    };
    let config = InsConfig {
        gnss_lever_arm: Vec3::forward_right_down::<length::meter>(0.5, 0.0, -1.0),
        gate: Some(GateConfig {
            probability: 0.5,
            inflation: 1.25,
            forced_after: NonZeroU32::new(3),
        }),
        lasting_gnss_error: LastingGnssError::NorthEastDown([1.0, 2.0, 3.0].map(Length::new::<length::meter>)),
        unaided_acceleration: Some(Acceleration::new::<acceleration::meter_per_second_squared>(0.4)),
        moves_nose_first: true,
        gnss_timing_error: Time::new::<time::second>(0.02),
        unmodeled_gnss_velocity: Velocity::new::<velocity::meter_per_second>(0.3),
        ..InsConfig::new(noise)
    };
    let mean: NavState15<f64> = recording.0.mean();
    let covariance = Dense::new(recording.0.covariance().unwrap()).unwrap();
    let ekf = Ekf::new(mean, covariance.clone()).unwrap().with_covariance_reset(true);
    let ukf = Ukf::new(mean, covariance).unwrap().with_covariance_reset(true);
    for (name, (expected, expected_reports)) in [
        ("ekf", by_hand(ekf, config, &recording)),
        ("ukf", by_hand(ukf, config, &recording)),
    ] {
        assert_eq!(expected.len(), 3000);
        assert_eq!(expected_reports.len(), 2 * 29);
        let rejected = |report: &&MeasurementReport| report.outcome == Outcome::Rejected;
        assert!(expected_reports.iter().filter(rejected).count() > 5, "{name}");
        assert_eq!(bits(&solutions(&folder, name)), bits(&expected), "{name}");
        assert_eq!(bits(&reports(&folder, name)), bits(&expected_reports), "{name}");
    }
    assert_ne!(bits(&solutions(&folder, "ekf")), bits(&solutions(&folder, "ukf")));
}

#[test]
fn replaying_twice_gives_the_same_file() {
    let folder = empty_folder("twice");
    let recording = drive(20);
    let log = folder.join("drive.mcap");
    write_log(&log, &items(&recording));
    let [first, second, third] = ["first", "second", "third"].map(|name| folder.join(name));
    run(&config(&log, &first, &[ekf(), ukf()])).unwrap();
    run(&config(&log, &second, &[ekf(), ukf()])).unwrap();
    // The log of a replay holds what the estimators were given, so it can be replayed too.
    run(&config(&first.join("replay.mcap"), &third, &[ekf(), ukf()])).unwrap();
    for name in ["replay.mcap", "track.svg"] {
        let expected = fs::read(first.join(name)).unwrap();
        for other in [&second, &third] {
            assert!(fs::read(other.join(name)).unwrap() == expected, "{name} differs");
        }
    }
    assert_eq!(names(&first), ["replay.mcap", "track.svg"]);

    // Everything that was consumed is there, in its order.
    let consumed: Vec<_> = read_log(&first.join("replay.mcap"))
        .into_iter()
        .filter(|item| matches!(item, LogItem::Start(_) | LogItem::Event(_)))
        .collect();
    assert_eq!(bits(&consumed), bits(&items(&recording)));
}

#[test]
fn unknown_keys_and_parts_stop_before_running() {
    let folder = empty_folder("unknown");
    let log = folder.join("drive.mcap");
    write_log(&log, &items(&at_rest(origin(), 1)));
    let output = folder.join("out");
    let good = format!(
        "[source]\nkind = \"recording\"\npath = {log:?}\n\n[[estimator]]\nkind = \"ekf\"\n\
         accel_noise_m_s2_per_sqrt_hz = 0.05\n\n[output]\nfolder = {output:?}\n"
    );
    let path = folder.join("replay.toml");
    let read = |toml: &str| {
        fs::write(&path, toml).unwrap();
        ReplayConfig::read(&path)
    };
    read(&good).unwrap();

    for (from, to, named) in [
        ("accel_noise", "acel_noise", "acel_noise"),
        ("\"recording\"", "\"simulator\"", "simulator"),
        ("\"ekf\"", "\"akf\"", "akf"),
        ("folder", "solution_interval = 1\nfolder", "solution_interval"),
        ("path =", "speed = 2\npath =", "speed"),
        ("[output]", "[plot]\n[output]", "plot"),
        ("kind = \"ekf\"\n", "", "kind"),
    ] {
        let toml = good.replacen(from, to, 1);
        assert_ne!(toml, good, "{from}");
        let error = text(&read(&toml).unwrap_err());
        assert!(error.contains(named) && error.contains("replay.toml"), "{to}: {error}");
    }
    let missing = text(&ReplayConfig::read(&folder.join("none.toml")).unwrap_err());
    assert!(missing.contains("none.toml"), "{missing}");
    assert!(!output.exists());
}

/// One pair of brackets makes a single section, where a list of them belongs.
#[test]
fn a_single_estimator_section_is_answered_with_what_to_write() {
    let folder = empty_folder("single_section");
    let path = folder.join("replay.toml");
    let toml = "[source]\nkind = \"recording\"\npath = \"drive.mcap\"\n\n[estimator]\nkind = \"ekf\"\n\n\
                [output]\nfolder = \"out\"\n";
    fs::write(&path, toml).unwrap();
    let error = text(&ReplayConfig::read(&path).unwrap_err());
    for part in ["replay.toml", "line 5", "`[[estimator]]`"] {
        assert!(error.contains(part), "no `{part}` in: {error}");
    }
}

/// Two logs joined into one file must not pass for the first.
#[test]
fn a_log_with_another_behind_it_leaves_no_output() {
    let folder = empty_folder("joined_logs");
    let log = folder.join("joined.mcap");
    write_log(&log, &items(&drive(5)));
    let one = fs::read(&log).unwrap();
    fs::write(&log, [one.clone(), one].concat()).unwrap();
    let output = folder.join("out");
    for error in [
        run(&config(&log, &output, &[ekf()])).unwrap_err(),
        score_withheld(&ekf(), &log, Withhold::None).unwrap_err(),
    ] {
        assert!(
            text(&error).contains("joined.mcap") && text(&error).contains("after the end"),
            "{error}"
        );
    }
    assert_eq!(names(&output), [""; 0]);
}

#[test]
fn output_never_overwrites_the_input() {
    let folder = empty_folder("overwrite");
    let log = folder.join("replay.mcap");
    write_log(&log, &items(&at_rest(origin(), 1)));
    let before = fs::read(&log).unwrap();
    let refused = |source: &Path, output: &Path| {
        let error = text(&run(&config(source, output, &[ekf()])).unwrap_err());
        assert!(
            error.contains("replay.mcap") && error.contains("the replay reads"),
            "{error}"
        );
        assert_eq!(fs::read(&log).unwrap(), before);
    };
    refused(&log, &folder);
    refused(&folder.join("../overwrite/replay.mcap"), &folder);
    #[cfg(unix)]
    {
        // A link to the log that would be written over, and one in the place of the output.
        let link = folder.join("link.mcap");
        std::os::unix::fs::symlink(&log, &link).unwrap();
        refused(&link, &folder);
        let other = folder.join("other");
        fs::create_dir(&other).unwrap();
        std::os::unix::fs::symlink(&log, other.join("replay.mcap")).unwrap();
        refused(&log, &other);
        assert_eq!(names(&other), ["replay.mcap"]);
        assert_eq!(names(&folder), ["link.mcap", "other", "replay.mcap"]);
    }
}

#[test]
fn an_output_that_is_a_folder_is_refused_before_the_replay() {
    let folder = empty_folder("output_is_a_folder");
    let log = folder.join("drive.mcap");
    write_log(&log, &items(&at_rest(origin(), 1)));
    let output = folder.join("out");
    fs::create_dir_all(output.join("track.svg")).unwrap();
    let error = text(&run(&config(&log, &output, &[ekf()])).unwrap_err());
    assert!(error.contains("track.svg") && error.contains("folder"), "{error}");
    assert_eq!(names(&output), ["track.svg"]);
}

/// Otherwise the new log would be beside a plot that isn't of it.
#[test]
fn a_plot_that_cannot_be_replaced_keeps_the_older_log() {
    let folder = empty_folder("plot_in_the_way");
    let log = folder.join("drive.mcap");
    write_log(&log, &items(&at_rest(origin(), 1)));
    let output = folder.join("out");
    fs::create_dir(&output).unwrap();
    fs::write(output.join("replay.mcap"), "older").unwrap();
    // A folder that appears during the replay can't be replaced with a file on any system.
    let in_the_way = output.join("track.svg");
    let estimator = NamedEstimator::new("ekf", |start| {
        fs::create_dir(&in_the_way).unwrap();
        Ok(Box::new(AnyIns::new(&ekf(), start, None)?))
    });
    let error = text(&replay_estimators(&log, vec![estimator], &Output::new(output.clone())).unwrap_err());
    assert!(error.contains("track.svg"), "{error}");
    assert_eq!(names(&output), ["replay.mcap", "track.svg"]);
    assert_eq!(fs::read_to_string(output.join("replay.mcap")).unwrap(), "older");
}

/// The places of the chunks in the bytes of a log.
fn chunks(bytes: &[u8]) -> Vec<usize> {
    const MAGIC: usize = 8;
    const HEAD: usize = 9;
    const CHUNK: u8 = 0x06;
    let end = bytes.len().saturating_sub(MAGIC);
    let next = |&place: &usize| {
        let length = bytes[place..].iter().skip(1).take(8);
        let length = length.rev().fold(0, |length, &byte| length << 8 | u64::from(byte));
        Some(
            place
                .saturating_add(HEAD)
                .saturating_add(usize::try_from(length).unwrap()),
        )
    };
    std::iter::successors(Some(MAGIC), next)
        .take_while(|&place| place < end)
        .filter(|&place| bytes[place] == CHUNK)
        .collect()
}

/// The reader passes over a chunk whose opcode is damaged, and says so only at the end of the log.
/// In the middle of the log an estimator stumbles over the hole first, but the damage is what the
/// error must name. After a lost last chunk no estimator notices anything.
#[test]
fn a_damaged_log_leaves_no_output_and_an_older_one_untouched() {
    let folder = empty_folder("damaged");
    let log = folder.join("drive.mcap");
    write_log(&log, &items(&drive(10)));
    let bytes = fs::read(&log).unwrap();
    let chunks = chunks(&bytes);
    assert!(chunks.len() > 4, "{chunks:?}");
    let older = folder.join("older");
    fs::create_dir(&older).unwrap();
    for name in ["replay.mcap", "track.svg", "replay.mcap.partial"] {
        fs::write(older.join(name), name).unwrap();
    }
    for place in [chunks[2], *chunks.last().unwrap()] {
        let mut damaged = bytes.clone();
        damaged[place] = 0x86;
        fs::write(&log, damaged).unwrap();
        let new = folder.join("new");
        for output in [&new, &older] {
            let error = run(&config(&log, output, &[ekf(), ukf()])).unwrap_err();
            assert!(matches!(error, ReplayError::Log(_)), "{error}");
            assert!(text(&error).contains("drive.mcap"), "{error}");
        }
        assert_eq!(names(&new), [""; 0]);
        assert_eq!(names(&older), ["replay.mcap", "replay.mcap.partial", "track.svg"]);
        for name in names(&older) {
            assert_eq!(fs::read_to_string(older.join(&name)).unwrap(), name);
        }
        let error = score_withheld(&ekf(), &log, Withhold::None).unwrap_err();
        assert!(matches!(error, ReplayError::Log(_)), "{error}");
    }
}

#[test]
fn a_log_without_a_run_is_an_error() {
    let folder = empty_folder("no_run");
    let log = folder.join("empty.mcap");
    write_log(&log, &[]);
    let output = folder.join("out");
    for error in [
        run(&config(&log, &output, &[ekf()])).unwrap_err(),
        score_withheld(&ekf(), &log, Withhold::None).unwrap_err(),
    ] {
        assert!(text(&error).contains("empty.mcap"), "{error}");
    }
    assert_eq!(names(&output), [""; 0]);
}

#[test]
fn an_estimator_that_fails_is_named_with_the_time() {
    let folder = empty_folder("estimator_fails");
    let log = folder.join("hole.mcap");
    let (start, mut events) = at_rest(origin(), 2);
    // The sample that ends at 1.05 s, and with it the ones after it, no longer follow on.
    events.retain(|event| !(SECOND + 1..SECOND + 50_000).contains(&event.measured_at.0));
    write_log(&log, &items(&(start, events)));
    let mut estimator = ukf();
    estimator.name = Some("mine".to_owned());
    let output = folder.join("out");
    for error in [
        run(&config(&log, &output, &[estimator.clone()])).unwrap_err(),
        score_withheld(&estimator, &log, Withhold::None).unwrap_err(),
    ] {
        assert!(matches!(error, ReplayError::Estimator { .. }), "{error}");
        let error = text(&error);
        assert!(error.contains("`mine`") && error.contains("1.05"), "{error}");
    }
    assert_eq!(names(&output), [""; 0]);
}

/// A start is read as it was written, so it is the estimator that refuses it.
#[test]
fn a_start_that_cannot_be_used_is_named_with_the_time_and_the_reason() {
    let folder = empty_folder("bad_start");
    let good = at_rest(origin(), 1);
    let mut negative = later(at_rest(origin(), 1), 5 * SECOND);
    negative.0.sigmas.tilt = Angle::new::<angle::radian>(-0.02);
    let mut centre = later(at_rest(origin(), 1), 5 * SECOND);
    centre.0.position = Vec3::earth_fixed::<length::meter>(1.0, 2.0, 3.0);
    for (name, bad, reason) in [
        ("negative", negative, "invalid start tilt sigma"),
        ("centre", centre, "too close to the Earth's centre"),
    ] {
        let log = folder.join(format!("{name}.mcap"));
        write_log(&log, &[items(&good), items(&bad)].concat());
        let output = folder.join(name);
        for error in [
            run(&config(&log, &output, &[ekf()])).unwrap_err(),
            score_withheld(&ekf(), &log, Withhold::None).unwrap_err(),
        ] {
            assert!(matches!(error, ReplayError::Estimator { .. }), "{error}");
            let error = text(&error);
            assert!(
                error.contains("`ekf`, at 5.000000 s") && error.contains(reason),
                "{error}"
            );
        }
        assert_eq!(names(&output), [""; 0]);
    }
}

#[test]
fn fixes_that_still_wait_at_the_end_count_as_unused() {
    let folder = empty_folder("waiting");
    let log = folder.join("rest.mcap");
    let (start, mut events) = at_rest(origin(), 1);
    let fix = fix_near(&start.position, [0.0; 3], 2.0);
    let both = with_velocity(fix);
    // One that is fused, one that comes too late, and two from after the last IMU sample.
    events.insert(50, at(500_000, SensorSample::Gnss(both)));
    events.push(at(200_000, SensorSample::Gnss(both)));
    events.push(at(1_004_000, SensorSample::Gnss(both)));
    events.push(at(1_200_000, SensorSample::Gnss(fix)));
    let first = (start, events);
    // A second run must not get to see the fixes that the first one left waiting.
    let second = later(at_rest(origin(), 2), SECOND);
    write_log(&log, &[items(&first), items(&second)].concat());

    let output = folder.join("out");
    let summaries = run(&config(&log, &output, &[ekf(), ukf()])).unwrap();
    for (summary, name) in summaries.iter().zip(["ekf", "ukf"]) {
        // Positions and velocities count one each: 2 fused, 2 too late, and 2 and 1 left waiting.
        assert_eq!((summary.name.as_str(), summary.segments), (name, 2));
        assert_eq!(summary.counts, counts([2, 0, 0, 5]));
        let outcomes: Vec<_> = reports(&output, name).iter().map(|report| report.outcome).collect();
        assert_eq!(
            outcomes,
            [Outcome::Accepted, Outcome::Accepted, Outcome::Unused, Outcome::Unused]
        );
    }
}

/// How many measurements were accepted, forced, rejected and unused.
fn counts([accepted, forced, rejected, unused]: [usize; 4]) -> OutcomeCounts {
    OutcomeCounts {
        accepted,
        forced,
        rejected,
        unused,
    }
}

/// One sample of each sensor that the estimators of a config don't use.
fn unused_samples() -> [SensorSample; 4] {
    let (pascals, meters) = (Pressure::new::<pressure::pascal>, Length::new::<length::meter>);
    [
        SensorSample::Baro(BaroSample {
            pressure: pascals(100_129.0),
            sigma: pascals(2.0),
        }),
        SensorSample::Mag(MagSample {
            field: Vec3::forward_right_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0),
            sigma: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(0.5),
        }),
        SensorSample::Airspeed(AirspeedSample {
            dynamic_pressure: pascals(380.0),
            sigma: pascals(3.0),
        }),
        SensorSample::Range(RangeSample {
            distance: meters(100.0),
            sigma: meters(0.03),
        }),
    ]
}

/// Whether `report` is on a part of a fix.
fn is_of_a_fix(report: &MeasurementReport) -> bool {
    matches!(
        report.kind,
        MeasurementKind::GnssPosition | MeasurementKind::GnssVelocity
    )
}

#[test]
fn samples_that_no_estimator_uses_are_copied_and_change_nothing() {
    let folder = empty_folder("unused_samples");
    let (start, events) = drive(20);
    let with_samples: Vec<_> = events
        .chunks(50)
        .flat_map(|chunk| {
            let time = chunk[0].measured_at.0;
            let samples = unused_samples().map(|sample| at(time, sample));
            samples.into_iter().chain(chunk.iter().copied())
        })
        .collect();
    let replay = |name: &str, events: &[SensorEvent]| {
        let (log, output) = (folder.join(format!("{name}.mcap")), folder.join(name));
        write_log(&log, &items(&(start, events.to_vec())));
        let summaries = run(&config(&log, &output, &[ekf(), ukf()])).unwrap();
        (summaries, output)
    };
    let (expected, without) = replay("without", &events);
    let (summaries, with) = replay("with", &with_samples);
    assert_eq!(summaries, expected);
    for name in ["ekf", "ukf"] {
        assert_eq!(bits(&solutions(&with, name)), bits(&solutions(&without, name)));
        let (of_fixes, others): (Vec<_>, Vec<_>) = reports(&with, name).into_iter().partition(is_of_a_fix);
        assert_eq!(bits(&of_fixes), bits(&reports(&without, name)));
        // The log says of each height, heading and airspeed that it wasn't used. There are no reports on the others.
        let unused = |sample: &SensorEvent| {
            let kind = match sample.sample {
                SensorSample::Baro(_) => MeasurementKind::BaroHeight,
                SensorSample::Mag(_) => MeasurementKind::MagHeading,
                SensorSample::Airspeed(_) => MeasurementKind::Airspeed,
                _ => return None,
            };
            Some(MeasurementReport {
                measured_at: sample.measured_at,
                kind,
                nis: None,
                degrees_of_freedom: 1,
                outcome: Outcome::Unused,
            })
        };
        let expected: Vec<_> = with_samples.iter().filter_map(unused).collect();
        assert_eq!(expected.len(), 3 * events.len().div_ceil(50));
        assert_eq!(others, expected);
    }
    let plot = |folder: &Path| fs::read(folder.join("track.svg")).unwrap();
    assert!(plot(&with) == plot(&without));
    // Everything else in the log is from the estimators.
    let mut copied = read_log(&with.join("replay.mcap"));
    copied.retain(|item| matches!(item, LogItem::Start(_) | LogItem::Event(_)));
    assert_eq!(copied, items(&(start, with_samples)));
}

/// What the `d` of each path in the plot in `folder` holds: one path per estimator.
fn paths(folder: &Path) -> Vec<String> {
    let svg = fs::read_to_string(folder.join("track.svg")).unwrap();
    let paths = svg.split("<path d=\"").skip(1);
    paths.map(|rest| rest.split('"').next().unwrap().to_owned()).collect()
}

#[test]
fn every_segment_starts_fresh_estimators_and_no_track_joins_them() {
    let folder = empty_folder("segments");
    let first = drive(5);
    // 11 km further north, 95 s after the first one ended.
    let motion = PrescribedMotion::new(place(45.1, 10.0, 100.0), Weave::default());
    let second = later(record(motion, ImuErrors::bmi088(), Some(receiver()), 5), 100 * SECOND);
    let mut with_stray = first.clone();
    // A fix from between the runs, where a joined track would pass 5 km away.
    let stray = fix_near(&first.0.position, [0.0; 3], 2.0);
    with_stray.1.push(at(50 * SECOND, SensorSample::Gnss(stray)));

    let log = folder.join("both.mcap");
    write_log(&log, &[items(&with_stray), items(&second)].concat());
    let alone = folder.join("second.mcap");
    write_log(&alone, &items(&second));
    let (both, only) = (folder.join("both"), folder.join("only"));
    let summaries = run(&config(&log, &both, &[ekf(), ukf()])).unwrap();
    run(&config(&alone, &only, &[ekf(), ukf()])).unwrap();
    for summary in &summaries {
        // 4 fixes in each run, and the position of the stray.
        assert_eq!(
            (summary.segments, summary.counts.accepted, summary.counts.unused),
            (2, 16, 1)
        );
        let after: Vec<_> = solutions(&both, &summary.name)
            .into_iter()
            .filter(|solution| solution.time.0 > 100 * SECOND)
            .collect();
        assert_eq!(bits(&after), bits(&solutions(&only, &summary.name)));
    }

    // Every line lifts its pen between the runs.
    let paths = paths(&both);
    assert_eq!(paths.len(), 2);
    for path in paths {
        assert_eq!(path.matches('M').count(), 2, "{path}");
    }

    // The outage withholds the fixes of 2 and 3 s after each start, and the stray. Joined tracks would
    // score the stray too.
    let outage = Withhold::Outage {
        on: Micros(2 * SECOND),
        off: Micros(2 * SECOND),
    };
    assert!(!Withholding::new(outage).keeps(Micros(50 * SECOND)));
    let score = score_withheld(&ekf(), &log, outage).unwrap();
    assert_eq!(score.errors.count, 4);
    assert!(in_metres(score.errors.max) < 20.0, "{score:?}");
}

/// The fifth position in a row that fails its gate is fused, unless a new run began in between.
#[test]
fn failures_of_the_gate_are_counted_anew_in_every_run() {
    let folder = empty_folder("failures_in_two_runs");
    // Every fix is 5 km off. There is one a second, but none at the start.
    let displaced = |seconds| {
        let mut run = drive(seconds);
        for event in &mut run.1 {
            if let SensorSample::Gnss(fix) = &mut event.sample {
                *fix = fix_near(&fix.position, [5_000.0, 0.0, 0.0], 1.0);
            }
        }
        run
    };
    let one = items(&displaced(6));
    let two = [items(&displaced(5)), items(&later(displaced(5), 100 * SECOND))].concat();
    for (name, log_items, rejected, forced) in [("one", one, 4, 1), ("two", two, 8, 0)] {
        let log = folder.join(format!("{name}.mcap"));
        write_log(&log, &log_items);
        for summary in run(&config(&log, &folder.join(name), &[ekf(), ukf()])).unwrap() {
            assert_eq!(
                (summary.counts.rejected, summary.counts.forced),
                (rejected, forced),
                "{name}: {summary:?}"
            );
        }
    }
}

/// A vehicle at rest, known to a tenth of a millimetre, gets one fix 30 m north of it with a standard
/// deviation of 10 m. The innovation is then 30 m, and its variance all measurement noise: 100 m^2.
/// So the NIS is 9, over 3 numbers. The fix's velocity is 5 m/s off with a deviation of 1 m/s, so its
/// NIS is 25, over as many numbers as the velocity has. The position moves the velocity by next to
/// nothing before that.
#[test]
fn the_gnss_scale_multiplies_the_stated_deviations() {
    let folder = empty_folder("gnss_scale");
    let (mut start, events) = at_rest(origin(), 1);
    start.sigmas = StartSigmas {
        position: Length::new::<length::meter>(1e-4),
        velocity: Velocity::new::<velocity::meter_per_second>(1e-4),
        tilt: Angle::new::<angle::radian>(1e-6),
        heading: Angle::new::<angle::radian>(1e-6),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(1e-6),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-9),
        baro_bias: Length::default(),
        mag_bias: MagneticFluxDensity::default(),
    };
    let scaled = |kind, gnss_scale| EstimatorConfig {
        name: Some(format!("{kind:?} {gnss_scale}")),
        accel_noise_m_s2_per_sqrt_hz: Some(1e-6),
        gyro_noise_rad_s_per_sqrt_hz: Some(1e-9),
        gnss_scale,
        ..EstimatorConfig::new(kind)
    };
    let kinds = [EstimatorKind::Ekf, EstimatorKind::Ukf];
    let estimators: Vec<_> = kinds
        .iter()
        .flat_map(|kind| [1.0, 2.0].map(|scale| scaled(*kind, scale)))
        .collect();

    let axes = Geodetic::from_ecef(&start.position).unwrap().ned_to_ecef();
    let full = FixVelocity::Full {
        velocity: axes * Vec3::north_east_down::<velocity::meter_per_second>(0.0, 5.0, 0.0),
        covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([1.0; 3]),
    };
    let ground = FixVelocity::Ground {
        north: Velocity::new::<velocity::meter_per_second>(0.0),
        east: Velocity::new::<velocity::meter_per_second>(5.0),
        covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([1.0; 2]),
    };
    for (name, velocity, numbers) in [("full", full, 3.0), ("ground", ground, 2.0)] {
        let fix = GnssFix {
            velocity,
            ..fix_near(&start.position, [30.0, 0.0, 0.0], 10.0)
        };
        let fix = at(200_000, SensorSample::Gnss(fix));
        let mut events = events.clone();
        events.insert(20, fix);
        let log = folder.join(format!("{name}.mcap"));
        write_log(&log, &items(&(start, events)));
        let output = folder.join(name);
        let summaries = run(&config(&log, &output, &estimators)).unwrap();
        for (summary, scale) in summaries.iter().zip([1.0, 2.0, 1.0, 2.0]) {
            let (position, velocity) = (9.0 / 3.0 / (scale * scale), 25.0 / numbers / (scale * scale));
            assert!(
                (summary.position_nis_per_degree_of_freedom - position).abs() < 1e-4,
                "{name}: {summary:?}"
            );
            assert!(
                (summary.velocity_nis_per_degree_of_freedom - velocity).abs() < 1e-3,
                "{name}: {summary:?}"
            );
        }
        // The log holds the fix as it came, not as it was scaled.
        assert!(read_log(&output.join("replay.mcap")).contains(&LogItem::Event(fix)));
    }
}

/// The times of the solutions of a replay of 1 s of 100 Hz IMU data that writes one every `interval`
/// seconds, in milliseconds.
fn solution_times(folder: &Path, log: &Path, interval: f64) -> Vec<u64> {
    let mut config = config(log, folder, &[ekf()]);
    config.output.solution_interval_s = interval;
    run(&config).unwrap();
    solutions(folder, "ekf")
        .iter()
        .map(|solution| solution.time.0 / 1000)
        .collect()
}

#[test]
fn solutions_are_written_at_the_interval_and_at_the_end() {
    let folder = empty_folder("interval");
    let log = folder.join("rest.mcap");
    let mut recording = at_rest(origin(), 1);
    write_log(&log, &items(&recording));
    assert!((Output::new(folder.clone()).solution_interval_s - 0.1).abs() < f64::EPSILON);
    assert_eq!(
        solution_times(&folder, &log, 0.1),
        [10, 110, 210, 310, 410, 510, 610, 710, 810, 910, 1000]
    );
    assert_eq!(solution_times(&folder, &log, 0.25), [10, 260, 510, 760, 1000]);
    assert_eq!(solution_times(&folder, &log, 0.99), [10, 1000]);
    assert_eq!(solution_times(&folder, &log, 60.0), [10, 1000]);
    let every = solution_times(&folder, &log, 0.0);
    assert_eq!(every, (1..=100).map(|sample| sample * 10).collect::<Vec<_>>());

    // A fix at the time of the last sample changes the solution once more.
    let fix = fix_near(&recording.0.position, [5.0, 0.0, 0.0], 1.0);
    recording.1.push(at(SECOND, SensorSample::Gnss(fix)));
    write_log(&log, &items(&recording));
    assert_eq!(solution_times(&folder, &log, 0.25), [10, 260, 510, 760, 1000]);
    let moved = *solutions(&folder, "ekf").last().unwrap();
    assert!((moved.position - recording.0.position).norm().get::<length::meter>() > 1.0);
    assert_eq!(solution_times(&folder, &log, 0.0).len(), 101);
}

#[test]
fn settings_for_an_aircraft_that_cannot_be_used_are_refused() {
    let folder = empty_folder("aircraft-settings");
    let log = folder.join("rest.mcap");
    write_log(&log, &items(&at_rest(origin(), 1)));
    let refused = |estimator: EstimatorConfig, named: &str| {
        let error = text(&run(&config(&log, &folder.join("out"), &[estimator])).unwrap_err());
        assert!(error.contains(named), "`{named}` is not in: {error}");
    };
    for number in [-1.0, f64::NAN, f64::INFINITY] {
        let velocity = EstimatorConfig {
            gnss_unmodeled_velocity_m_s: number,
            ..ekf()
        };
        refused(velocity, "gnss_unmodeled_velocity_m_s");
        let timing = EstimatorConfig {
            gnss_timing_error_s: number,
            ..ekf()
        };
        refused(timing, "gnss_timing_error_s");
    }
    for number in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let acceleration = EstimatorConfig {
            unaided_acceleration_m_s2: Some(number),
            ..ekf()
        };
        refused(acceleration, "unaided_acceleration_m_s2");
    }
    let nose_first = EstimatorConfig {
        moves_nose_first: true,
        ..ekf()
    };
    refused(nose_first, "without `unaided_acceleration_m_s2`");
}

#[test]
fn settings_that_cannot_be_used_are_refused_before_any_output() {
    let folder = empty_folder("settings");
    let log = folder.join("rest.mcap");
    write_log(&log, &items(&at_rest(origin(), 1)));
    let output = folder.join("out");
    let refused = |config: &ReplayConfig, named: &str| {
        let error = text(&run(config).unwrap_err());
        assert!(error.contains(named), "`{named}` is not in: {error}");
        assert!(!output.exists(), "{error}");
    };
    let named = |name: &str| EstimatorConfig {
        name: Some(name.to_owned()),
        ..ukf()
    };

    refused(&config(&log, &output, &[]), "no estimator");
    refused(&config(&log, &output, &[ekf(), ukf(), ekf()]), "`ekf`");
    refused(&config(&log, &output, &[ekf(), named("ekf")]), "`ekf`");
    refused(&config(&log, &output, &[ekf(), named("")]), "estimator 2");
    refused(&config(&log, &output, &[named(" ")]), "estimator 1");
    for gnss_scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let estimator = EstimatorConfig {
            gnss_scale,
            ..named("scaled")
        };
        refused(&config(&log, &output, &[ekf(), estimator.clone()]), "gnss_scale");
        let error = text(&score_withheld(&estimator, &log, Withhold::None).unwrap_err());
        assert!(error.contains("`scaled`") && error.contains("gnss_scale"), "{error}");
    }
    for deviation in [-1.0, f64::NAN, f64::INFINITY] {
        let estimator = EstimatorConfig {
            gnss_lasting_error_ned_m: Some([1.0, 1.0, deviation]),
            ..ekf()
        };
        refused(&config(&log, &output, &[estimator]), "gnss_lasting_error_ned_m");
    }
    for density in [-1e-3, f64::NAN] {
        let estimator = EstimatorConfig {
            gyro_noise_rad_s_per_sqrt_hz: Some(density),
            ..ekf()
        };
        refused(&config(&log, &output, &[estimator]), "gyro_noise_rad_s_per_sqrt_hz:");
    }
    for probability in [0.0, 1.0, 1.5, f64::NAN] {
        let estimator = EstimatorConfig {
            gate_probability: Some(probability),
            ..ekf()
        };
        refused(&config(&log, &output, &[estimator]), "gate_probability");
    }
    for inflation in [0.99, -2.0, f64::NAN, f64::INFINITY] {
        let estimator = EstimatorConfig {
            gate_inflation: Some(inflation),
            ..ekf()
        };
        refused(
            &config(&log, &output, &[estimator]),
            "gate_inflation: it must be finite and 1 or more",
        );
    }
    // Settings of a gate that is off.
    for (setting, gate_probability, gate_inflation, gate_forced_after) in [
        ("gate_probability", Some(0.99), None, None),
        ("gate_inflation", None, Some(3.0), None),
        ("gate_forced_after", None, None, Some(5)),
    ] {
        let estimator = EstimatorConfig {
            gate: false,
            gate_probability,
            gate_inflation,
            gate_forced_after,
            ..ekf()
        };
        refused(&config(&log, &output, &[estimator]), setting);
    }
    let crooked = EstimatorConfig {
        gnss_lever_arm_m: [0.0, f64::NAN, 0.0],
        ..ekf()
    };
    refused(&config(&log, &output, &[crooked]), "gnss_lever_arm_m");
    for interval in [-0.1, f64::NAN, f64::INFINITY] {
        let mut config = config(&log, &output, &[ekf()]);
        config.output.solution_interval_s = interval;
        let message = format!("a `solution_interval_s` of {interval} cannot be used: it must be zero or more seconds");
        refused(&config, &message);
    }

    // A config file without an estimator says the same.
    let path = folder.join("replay.toml");
    let toml = format!("[source]\nkind = \"recording\"\npath = {log:?}\n[output]\nfolder = {output:?}\n");
    fs::write(&path, toml).unwrap();
    refused(&ReplayConfig::read(&path).unwrap(), "no estimator");
    let missing = folder.join("missing.mcap");
    refused(&config(&missing, &output, &[ekf()]), "missing.mcap");
}

/// Only a start that doesn't know its heading is searched for it, and only if the config lets it.
#[test]
fn a_heading_that_is_not_known_is_searched_for() {
    let folder = empty_folder("heading_search");
    let log = folder.join("drive.mcap");
    let without = EstimatorConfig {
        heading_search: false,
        ..ekf()
    };
    let replayed = |degrees: f64, estimator: &EstimatorConfig| {
        let mut recording = drive(30);
        recording.0.sigmas.heading = Angle::new::<angle::degree>(degrees);
        write_log(&log, &items(&recording));
        run(&config(&log, &folder, std::slice::from_ref(estimator))).unwrap();
        bits(&solutions(&folder, "ekf"))
    };
    assert_eq!(replayed(3.0, &ekf()), replayed(3.0, &without));
    assert_ne!(replayed(90.0, &ekf()), replayed(90.0, &without));

    let toml = "[source]\nkind = \"recording\"\npath = \"a\"\n[[estimator]]\nkind = \"ekf\"\nheading_search = false\n\
                [output]\nfolder = \"b\"\n";
    let path = folder.join("replay.toml");
    fs::write(&path, toml).unwrap();
    assert_eq!(ReplayConfig::read(&path).unwrap().estimator, [without]);
}

/// The gate must not flatter the estimator that it guards: the NIS of what it rejects counts too.
#[test]
fn a_rejected_fix_counts_towards_the_nis() {
    let folder = empty_folder("rejected");
    let log = folder.join("rest.mcap");
    let (start, mut events) = at_rest(origin(), 1);
    let fix = with_velocity(fix_near(&start.position, [500.0, 0.0, 0.0], 1.0));
    events.push(at(SECOND, SensorSample::Gnss(fix)));
    write_log(&log, &items(&(start, events)));
    let without = EstimatorConfig {
        name: Some("no gate".to_owned()),
        gate: false,
        ..ekf()
    };
    let output = folder.join("out");
    let summaries = run(&config(&log, &output, &[ekf(), without.clone()])).unwrap();
    let counts = summaries
        .iter()
        .map(|summary| (summary.counts.accepted, summary.counts.rejected));
    assert_eq!(counts.collect::<Vec<_>>(), [(1, 1), (2, 0)]);
    let [gated, free] = [&summaries[0], &summaries[1]].map(|summary| summary.position_nis_per_degree_of_freedom);
    assert!(gated > 1_000.0, "{gated}");
    assert_eq!(gated.to_bits(), free.to_bits());
    let rejected = reports(&output, "ekf")[0];
    assert_eq!(
        (rejected.outcome, rejected.nis.map(|nis| nis / 3.0)),
        (Outcome::Rejected, Some(gated))
    );

    for estimator in [ekf(), without] {
        let score = score_withheld(&estimator, &log, Withhold::None).unwrap();
        assert_eq!(score.position_nis_per_degree_of_freedom.to_bits(), gated.to_bits());
    }
}

/// The kind after `kind`. A new kind does not compile until it is listed here, which is the reminder to
/// let the one before it lead to it. Only then is it tested.
const fn next_kind(kind: EstimatorKind) -> Option<EstimatorKind> {
    match kind {
        EstimatorKind::Ekf => Some(EstimatorKind::Ukf),
        EstimatorKind::Ukf => Some(EstimatorKind::FullStateEkf),
        EstimatorKind::FullStateEkf => None,
    }
}

#[test]
fn every_kind_is_read_by_its_name() {
    for kind in std::iter::successors(Some(EstimatorKind::Ekf), |kind| next_kind(*kind)) {
        let read: EstimatorConfig = toml::from_str(&format!("kind = \"{}\"", kind.name())).unwrap();
        assert_eq!(read, EstimatorConfig::new(kind));
    }
}

/// Which of the fixes at `times` (in microseconds since the start) are kept, by their index.
fn kept(withhold: Withhold, times: impl Iterator<Item = u64>) -> Vec<usize> {
    let mut schedule = Withholding::new(withhold);
    times
        .enumerate()
        .filter(|(_, time)| schedule.keeps(Micros(*time)))
        .map(|(index, _)| index)
        .collect()
}

#[test]
fn withholding_follows_the_schedule() {
    let each_second = || (0..600).map(|second| second * SECOND);
    assert_eq!(kept(Withhold::None, each_second()).len(), 600);
    let every_fifth: Vec<_> = (0..600).step_by(5).collect();
    let keep = Withhold::KeepEvery(Micros(5 * SECOND));
    assert_eq!(kept(keep, each_second()), every_fifth);
    let outage = Withhold::Outage {
        on: Micros(120 * SECOND),
        off: Micros(60 * SECOND),
    };
    let expected: Vec<_> = (0..600).filter(|second| second % 180 < 120).collect();
    assert_eq!(kept(outage, each_second()), expected);
    assert!(
        Withholding::new(outage).keeps(Micros(119_999_999)) && !Withholding::new(outage).keeps(Micros(120 * SECOND))
    );
    assert!(
        !Withholding::new(outage).keeps(Micros(179_999_999)) && Withholding::new(outage).keeps(Micros(180 * SECOND))
    );
}

#[test]
fn a_fix_is_given_once_a_period_has_passed_since_the_last() {
    let keep = Withhold::KeepEvery(Micros(5 * SECOND));
    // Whatever the phase of a 1 Hz receiver, one fix in five, evenly spaced.
    for phase in (0..SECOND).step_by(9_973).chain([499_999, 500_000, 999_999]) {
        let kept = kept(keep, (0..500).map(|second| second * SECOND + phase));
        assert!((99..=100).contains(&kept.len()), "phase {phase}: {}", kept.len());
        assert!(
            kept.windows(2).skip(1).all(|pair| pair[1] - pair[0] == 5),
            "phase {phase}"
        );
    }
    // A phone's fixes come a few milliseconds early or late, which must not change which are kept.
    let jittered = (1..100).map(|second| second * SECOND + second * 7_919 % 40_000 - 20_000);
    assert_eq!(kept(keep, jittered), (4..99).step_by(5).collect::<Vec<_>>());
    // Ten fixes a second: one a period, not a burst of them.
    let fast = kept(keep, (0..5000).map(|index| index * SECOND / 10));
    assert_eq!(fast[0], 0);
    assert!(fast.windows(2).all(|pair| pair[1] - pair[0] == 49), "{fast:?}");
}

/// Regression test for <https://github.com/jbrodovsky/strapdown-rs/issues/452>: a receiver with one
/// fix in about 5 s missed every slot of the old grid.
#[test]
fn a_receiver_with_sparse_fixes_gets_one_about_every_period() {
    let keep = Withhold::KeepEvery(Micros(5 * SECOND));
    let sparse = (0..100).map(|index| 2 * SECOND + index * 5_010_000);
    let given = kept(keep, sparse);
    assert_eq!(given, (1..100).collect::<Vec<_>>());
}

#[test]
fn asking_again_about_the_last_fix_given_gets_the_same_answer() {
    let mut schedule = Withholding::new(Withhold::KeepEvery(Micros(5 * SECOND)));
    assert!(schedule.keeps(Micros(10 * SECOND)) && schedule.keeps(Micros(10 * SECOND)));
    assert!(!schedule.keeps(Micros(3 * SECOND)));
    assert!(!schedule.keeps(Micros(14 * SECOND)) && schedule.keeps(Micros(15 * SECOND)));
}

#[test]
fn a_period_of_a_second_or_less_keeps_every_fix_of_a_1_hz_receiver() {
    // Lengths that leave nothing to withhold.
    for all in [
        Withhold::KeepEvery(Micros(0)),
        Withhold::Outage {
            on: Micros(0),
            off: Micros(0),
        },
        Withhold::Outage {
            on: Micros(u64::MAX),
            off: Micros(u64::MAX),
        },
    ] {
        assert_eq!(kept(all, (0..100).map(|index| index * 123_457)).len(), 100, "{all:?}");
    }
    let one_second = Withhold::KeepEvery(Micros(SECOND));
    assert_eq!(kept(one_second, (0..100).map(|second| second * SECOND)).len(), 100);
}

/// A track eastwards at 20 m/s with a point a second, for 10 s from 100 s on.
fn straight_track() -> (Track, impl Fn(f64) -> Vec3<strapdown::Ecef, Position>) {
    let axes = origin().ned_to_ecef();
    let place = move |seconds: f64| {
        origin().to_ecef() + axes * Vec3::north_east_down::<length::meter>(0.0, 20.0 * seconds, 0.0)
    };
    let mut track = Track::default();
    for second in 0..=10_u8 {
        let time = Micros(u64::from(second).saturating_add(100).saturating_mul(SECOND));
        track.push(time, place(f64::from(second)));
    }
    (track, place)
}

#[test]
fn errors_are_measured_at_the_fix_time() {
    let (track, place) = straight_track();
    let exact = (Micros(103_500_000), fix_near(&place(3.5), [0.0; 3], 1.0));
    let errors = horizontal_errors(&track, &[exact]);
    assert_eq!(errors.count, 1);
    assert!(
        in_metres(errors.max) < 1e-6 && in_metres(errors.rms) < 1e-6,
        "{errors:?}"
    );

    // Height does not count. A fix at a point of the track is measured against that point.
    let off = |time, seconds, offset| (Micros(time), fix_near(&place(seconds), offset, 1.0));
    let high = off(103_250_000, 3.25, [3.0, 4.0, -100.0]);
    let at_a_point = off(105_000_000, 5.0, [0.0, -5.0, 0.0]);
    for fix in [high, at_a_point] {
        let errors = horizontal_errors(&track, &[fix]);
        assert!((in_metres(errors.max) - 5.0).abs() < 1e-3, "{errors:?}");
    }

    // The ends of the track count, and nothing beyond them.
    let fixes = [
        off(99_999_999, 0.0, [0.0; 3]),
        off(100_000_000, 0.0, [0.0; 3]),
        off(110_000_000, 10.0, [0.0; 3]),
        off(110_000_001, 10.0, [0.0; 3]),
    ];
    let errors = horizontal_errors(&track, &fixes);
    assert_eq!(errors.count, 2);
    assert!(in_metres(errors.max) < 1e-6, "{errors:?}");
    let ErrorSummary {
        count,
        rms,
        median,
        p95,
        max,
    } = horizontal_errors(&Track::default(), &fixes);
    assert_eq!(count, 0);
    assert!([rms, median, p95, max].iter().all(|value| value.is_nan()));
}

#[test]
fn the_summary_of_errors_is_that_of_their_distances() {
    let (track, place) = straight_track();
    // 20, 19, ... 1 m off, at times inside the track.
    let fixes: Vec<_> = (0..20_u8)
        .map(|index| {
            let seconds = f64::from(index) / 4.0;
            let time = Micros(100 * SECOND + u64::from(index) * 250_000);
            (time, fix_near(&place(seconds), [f64::from(20 - index), 0.0, 0.0], 1.0))
        })
        .collect();
    let errors = horizontal_errors(&track, &fixes);
    assert_eq!(errors.count, 20);
    // The mean of 1, 4, ... 400 is 143.5. The 95th percentile lies 0.95 * 19 = 18.05 steps above the
    // smallest.
    for (value, expected) in [
        (in_metres(errors.rms), 143.5_f64.sqrt()),
        (in_metres(errors.median), 10.5),
        (in_metres(errors.p95), 19.05),
        (in_metres(errors.max), 20.0),
    ] {
        assert!((value - expected).abs() < 1e-3, "{errors:?}: {expected}");
    }
}

#[test]
fn a_track_takes_its_points_in_the_order_of_time() {
    let (mut track, place) = straight_track();
    // An older point is left out. Otherwise the vehicle would seem to have come from there.
    track.push(Micros(104 * SECOND), place(1000.0));
    track.push(Micros(111 * SECOND), place(11.0));
    let fixes = [3.5, 9.5, 10.5].map(|seconds| {
        let time = Micros::from_seconds(100.0 + seconds).unwrap();
        (time, fix_near(&place(seconds), [0.0; 3], 1.0))
    });
    let errors = horizontal_errors(&track, &fixes);
    assert!(errors.count == 3 && in_metres(errors.max) < 1e-6, "{errors:?}");
}

#[test]
fn withheld_fixes_are_scored_and_never_given_to_the_estimator() {
    let folder = empty_folder("withheld");
    let log = folder.join("drive.mcap");
    // The clock of the log is not the time since the start.
    let recording = later(drive(120), 3_333_333);
    write_log(&log, &items(&recording));
    let withhold = Withhold::KeepEvery(Micros(5 * SECOND));
    let score = score_withheld(&ekf(), &log, withhold).unwrap();
    // 119 fixes, from 1.004 s to 119.004 s, of which those near 5, 10, ... 115 s are kept.
    assert_eq!(score.errors.count, 119 - 23);
    assert!(
        in_metres(score.errors.rms) > 1.0 && in_metres(score.errors.rms) < 6.0,
        "{score:?}"
    );

    let mut schedule = Withholding::new(withhold);
    let mut thinned = recording.clone();
    thinned.1.retain(|event| {
        !matches!(event.sample, SensorSample::Gnss(_))
            || schedule.keeps(event.measured_at.since(recording.0.time).unwrap())
    });
    let short = folder.join("thinned.mcap");
    write_log(&short, &items(&thinned));
    let summary = &run(&config(&short, &folder.join("out"), &[ekf()])).unwrap()[0];
    assert_eq!(summary.counts.accepted, 2 * 23);
    assert_eq!(
        score.position_nis_per_degree_of_freedom.to_bits(),
        summary.position_nis_per_degree_of_freedom.to_bits()
    );

    let every = score_withheld(&ekf(), &log, Withhold::None).unwrap();
    assert_eq!(every.errors.count, 0);
    assert!(every.errors.rms.is_nan() && every.position_nis_per_degree_of_freedom.is_finite());
}

/// The fixes are of the antenna, so it is the antenna's track that they are compared with.
#[test]
fn withheld_fixes_are_compared_with_the_antenna() {
    let folder = empty_folder("antenna");
    let log = folder.join("drive.mcap");
    let receiver = GnssErrors {
        position_ned: [0.05, 0.05, 0.05].map(Length::new::<length::meter>),
        lever_arm: Vec3::forward_right_down::<length::meter>(0.0, 8.0, 0.0),
        ..receiver()
    };
    let motion = PrescribedMotion::new(origin(), Weave::default());
    write_log(&log, &items(&record(motion, ImuErrors::bmi088(), Some(receiver), 60)));
    let estimator = EstimatorConfig {
        gnss_lever_arm_m: [0.0, 8.0, 0.0],
        ..ekf()
    };
    let score = score_withheld(&estimator, &log, Withhold::KeepEvery(Micros(2 * SECOND))).unwrap();
    assert!(
        score.errors.count > 20 && in_metres(score.errors.rms) < 1.0,
        "{score:?}"
    );
}

/// An estimator that takes the vehicle to be parked where it started.
struct Parked {
    solution: NavSolution,
    /// The times of the fixes that all of these were given.
    given: Rc<RefCell<Vec<Micros>>>,
    /// The NIS of a fix, by its time.
    nis: fn(Micros) -> f64,
}

impl Parked {
    fn at(start: &StartState, given: &Rc<RefCell<Vec<Micros>>>, nis: fn(Micros) -> f64) -> Box<dyn Estimator> {
        Box::new(Self {
            solution: NavSolution {
                time: start.time,
                position: start.position,
                velocity: start.velocity,
                attitude: start.attitude,
                position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0; 3]),
                velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([1.0; 3]),
                attitude_covariance: Covariance::from_standard_deviations::<angle::radian>([1.0; 3]),
                accel_bias: Vec3::zeros(),
                gyro_bias: Vec3::zeros(),
            },
            given: Rc::clone(given),
            nis,
        })
    }
}

impl Estimator for Parked {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        match event.sample {
            SensorSample::Imu(_) => self.solution.time = event.measured_at,
            SensorSample::Gnss(_) => {
                self.given.borrow_mut().push(event.measured_at);
                report(MeasurementReport {
                    measured_at: event.measured_at,
                    kind: MeasurementKind::GnssPosition,
                    nis: Some((self.nis)(event.measured_at)),
                    degrees_of_freedom: 3,
                    outcome: Outcome::Accepted,
                });
            }
            _ => {
                return Err(NavError::Invalid {
                    what: "a gap, while parked",
                });
            }
        }
        Ok(())
    }

    fn solution(&self) -> NavSolution {
        self.solution
    }
}

/// Two runs in different places. The vehicle rests with its body axes along north, east and down, and
/// every fix is 3 m north and 4 m east of it.
#[test]
fn any_estimator_can_be_scored() {
    let folder = empty_folder("any_estimator");
    let with_fixes = |place| {
        let (start, mut events) = at_rest(place, 4);
        for (second, index) in [(1, 100), (2, 201), (3, 302)] {
            let fix = fix_near(&start.position, [3.0, 4.0, 0.0], 1.0);
            events.insert(index, at(SECOND * second, SensorSample::Gnss(fix)));
        }
        (start, events)
    };
    let first = with_fixes(origin());
    let second = later(with_fixes(place(-30.0, 100.0, 0.0)), 100 * SECOND);
    let log = folder.join("parked.mcap");
    write_log(&log, &[items(&first), items(&second)].concat());

    let given = Rc::new(RefCell::new(Vec::new()));
    let parked = |start: &StartState| Ok(Parked::at(start, &given, |_| 6.0));
    // It gets the fix after 2 s of each run, and is 3 m off if the antenna is 4 m to the right.
    let withhold = Withhold::KeepEvery(Micros(2 * SECOND));
    for (lever_arm, distance) in [([0.0; 3], 5.0), ([0.0, 4.0, 0.0], 3.0)] {
        let [x, y, z] = lever_arm;
        let lever_arm = Vec3::forward_right_down::<length::meter>(x, y, z);
        let score = score_estimator("parked", &log, withhold, Micros(0), lever_arm, parked).unwrap();
        assert_eq!(score.errors.count, 4);
        assert!((in_metres(score.errors.rms) - distance).abs() < 1e-6, "{score:?}");
        assert!((in_metres(score.errors.max) - distance).abs() < 1e-6, "{score:?}");
        assert!(
            (score.position_nis_per_degree_of_freedom - 2.0).abs() < 1e-12,
            "{score:?}"
        );
        assert_eq!(given.take(), [2, 102].map(|second| Micros(SECOND * second)));
    }

    // What goes wrong names the estimator, whether it is while it is made or while it runs.
    let refuse = |_: &StartState| Err(NavError::Invalid { what: "no parking" });
    let error = score_estimator("parked", &log, withhold, Micros(0), Vec3::zeros(), refuse).unwrap_err();
    assert!(
        text(&error).contains("`parked`") && text(&error).contains("no parking"),
        "{error}"
    );
    let gap = SensorSample::ImuGap {
        until: Micros(5 * SECOND),
    };
    let mut with_gap = first;
    with_gap.1.push(at(4 * SECOND, gap));
    write_log(&log, &items(&with_gap));
    let error = score_estimator("parked", &log, withhold, Micros(0), Vec3::zeros(), parked).unwrap_err();
    assert!(
        text(&error).contains("`parked`") && text(&error).contains("a gap"),
        "{error}"
    );
}

/// An estimator that no config names is replayed beside one that a config describes. The latter gives
/// the same bits as in a replay by config, so there is one way through.
#[test]
fn any_estimator_can_be_replayed() {
    let folder = empty_folder("any_estimator_replayed");
    let log = folder.join("drive.mcap");
    let recording = drive(5);
    let second = later(drive(3), 100 * SECOND);
    write_log(&log, &[items(&recording), items(&second)].concat());
    let [by_config, by_makers, both] = ["by_config", "by_makers", "both"].map(|name| folder.join(name));
    let expected = run(&config(&log, &by_config, &[ekf(), ukf()])).unwrap();

    let make = |config: EstimatorConfig| {
        NamedEstimator::new(config.name().to_owned(), move |start| {
            Ok(Box::new(AnyIns::new(&config, start, None)?))
        })
    };
    let summaries = replay_estimators(&log, vec![make(ekf()), make(ukf())], &Output::new(by_makers.clone())).unwrap();
    assert_eq!(bits(&summaries), bits(&expected));
    for name in ["replay.mcap", "track.svg"] {
        let [ours, theirs] = [&by_makers, &by_config].map(|folder| fs::read(folder.join(name)).unwrap());
        assert!(ours == theirs, "{name} differs");
    }

    let given = Rc::new(RefCell::new(Vec::new()));
    let parked = NamedEstimator::new("parked", |start| Ok(Parked::at(start, &given, |_| 6.0)));
    let every_solution = Output {
        solution_interval_s: 0.0,
        ..Output::new(both.clone())
    };
    let summaries = replay_estimators(&log, vec![make(ekf()), parked], &every_solution).unwrap();
    assert_eq!(bits(&summaries[..1]), bits(&expected[..1]));
    // A fix after each second but the last of 5 s and of 3 s.
    let expected = Summary {
        name: "parked".to_owned(),
        segments: 2,
        aligned: 0,
        // It reports nothing of the velocities, which are therefore left waiting.
        counts: counts([6, 0, 0, 6]),
        position_nis_per_degree_of_freedom: 2.0,
        velocity_nis_per_degree_of_freedom: f64::NAN,
        errors_at_recorded_fixes: None,
    };
    assert_eq!(bits(&summaries[1..]), bits(&[expected]));
    assert_eq!(given.take().len(), 6);
    assert_eq!(reports(&both, "parked").len(), 6);
    let solutions = solutions(&both, "parked");
    assert_eq!(solutions.len(), 800);
    assert!(
        solutions[..500]
            .iter()
            .all(|solution| solution.position == recording.0.position)
    );
    let svg = fs::read_to_string(both.join("track.svg")).unwrap();
    assert!(svg.contains("ekf") && svg.contains("parked"));
}

#[test]
fn estimators_need_names_that_differ() {
    let folder = empty_folder("names");
    let log = folder.join("rest.mcap");
    write_log(&log, &items(&at_rest(origin(), 1)));
    let output = Output::new(folder.join("out"));
    let given = Rc::new(RefCell::new(Vec::new()));
    for (names, expected) in [
        (vec![], "no estimator"),
        (vec!["mine", " "], "estimator 2"),
        (vec!["mine", "yours", "mine"], "`mine`"),
    ] {
        let named = |name: &str| NamedEstimator::new(name, |start| Ok(Parked::at(start, &given, |_| 6.0)));
        let estimators = names.into_iter().map(named).collect();
        let error = text(&replay_estimators(&log, estimators, &output).unwrap_err());
        assert!(error.contains(expected), "`{expected}` is not in: {error}");
        assert!(!output.folder.exists());
    }

    // What goes wrong while one is made names it, and leaves no output.
    let refuse = NamedEstimator::new("mine", |_| Err(NavError::Invalid { what: "no parking" }));
    let error = text(&replay_estimators(&log, vec![refuse], &output).unwrap_err());
    assert!(error.contains("`mine`") && error.contains("no parking"), "{error}");
    assert_eq!(self::names(&output.folder), [""; 0]);
}

/// The settings of a config can be given to an INS around a filter of one's own.
#[test]
fn the_ins_settings_of_a_config_are_checked() {
    let config = EstimatorConfig {
        accel_noise_m_s2_per_sqrt_hz: Some(0.2),
        gnss_lever_arm_m: [1.0, 2.0, 3.0],
        ..ekf()
    };
    let settings = config.ins_config().unwrap();
    assert_eq!(settings.noise.accel.si().to_bits(), 0.2_f64.to_bits());
    assert_eq!(settings.gnss_lever_arm, Vec3::imu_axes::<length::meter>(1.0, 2.0, 3.0));
    let negative = EstimatorConfig {
        accel_noise_m_s2_per_sqrt_hz: Some(-0.2),
        ..ekf()
    };
    let error = negative.ins_config().unwrap_err().to_string();
    assert!(error.contains("accel_noise_m_s2_per_sqrt_hz:"), "{error}");
}

/// Two runs of 7 s at rest, in which the fix after n seconds is n metres off and has a NIS of 3 n.
///
/// While an estimator settles it gets every fix and nothing counts. The schedule begins after that.
#[test]
fn the_schedule_and_the_score_of_every_run_begin_when_the_estimator_has_settled() {
    let folder = empty_folder("settling");
    let run_from = |begin: u64| {
        let (start, mut events) = at_rest(origin(), 7);
        for second in (1..=6_u8).rev() {
            let fix = fix_near(&start.position, [f64::from(second), 0.0, 0.0], 1.0);
            let index = usize::from(second) * 100;
            events.insert(index, at(SECOND * u64::from(second), SensorSample::Gnss(fix)));
        }
        items(&later((start, events), begin * SECOND))
    };
    let log = folder.join("parked.mcap");
    write_log(&log, &[run_from(0), run_from(100)].concat());

    let given = Rc::new(RefCell::new(Vec::new()));
    let parked = |start: &StartState| Ok(Parked::at(start, &given, |time| 3.0 * (time.as_seconds() % 100.0)));
    let scored = |withhold, settling, expected: &[u64]| {
        let score = score_estimator("parked", &log, withhold, Micros(settling), Vec3::zeros(), parked).unwrap();
        let both_runs = expected
            .iter()
            .copied()
            .chain(expected.iter().map(|second| 100 + second));
        let expected: Vec<Micros> = both_runs.map(|second| Micros(SECOND * second)).collect();
        assert_eq!(given.take(), expected, "{withhold:?} after {settling}");
        score
    };
    let every_other = Withhold::KeepEvery(Micros(2 * SECOND));
    let outages = Withhold::Outage {
        on: Micros(2 * SECOND),
        off: Micros(2 * SECOND),
    };
    // The schedule, the settling time, the fixes that the estimator gets, how many are withheld in each
    // run, their mean, and the mean of those that it gets once it has settled.
    for (withhold, settling, expected, count, median, nis) in [
        (every_other, 0, [2, 4, 6].as_slice(), 3, 3.0, 4.0),
        (every_other, 2 * SECOND, &[1, 2, 4, 6], 2, 4.0, 4.0),
        (every_other, 2 * SECOND + 1, &[1, 2, 4, 6], 2, 4.0, 5.0),
        (every_other, 3 * SECOND, &[1, 2, 3, 5], 2, 5.0, 4.0),
        (every_other, 3 * SECOND + 1, &[1, 2, 3, 5], 2, 5.0, 5.0),
        (outages, 0, &[1, 4, 5], 3, 3.0, 10.0 / 3.0),
        (outages, 3 * SECOND / 2, &[1, 2, 3, 6], 2, 4.5, 11.0 / 3.0),
    ] {
        let score = scored(withhold, settling, expected);
        let of = format!("{withhold:?} after {settling}: {score:?}");
        assert_eq!(score.errors.count, 2 * count, "{of}");
        assert!((in_metres(score.errors.median) - median).abs() < 1e-6, "{of}");
        assert!((score.position_nis_per_degree_of_freedom - nis).abs() < 1e-12, "{of}");
    }
    // Nothing is left of runs that end before the settling time does.
    let nothing = scored(every_other, 1000 * SECOND, &[1, 2, 3, 4, 5, 6]);
    assert!(
        nothing.errors.count == 0 && nothing.position_nis_per_degree_of_freedom.is_nan(),
        "{nothing:?}"
    );
}

#[test]
fn the_plot_shows_metres_from_the_start_and_never_a_position() {
    let folder = empty_folder("plot");
    let log = folder.join("drive.mcap");
    write_log(&log, &items(&drive(60)));
    let named = EstimatorConfig {
        name: Some("<b> & \"c\"".to_owned()),
        ..ukf()
    };
    let output = folder.join("out");
    run(&config(&log, &output, &[ekf(), named])).unwrap();
    let svg = fs::read_to_string(output.join("track.svg")).unwrap();
    assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
    assert!(svg.contains("&lt;b&gt; &amp; &quot;c&quot;") && !svg.contains("<b>"));
    assert!(svg.contains("ekf") && svg.contains("GNSS fixes") && svg.contains("(m)"));
    assert!(!svg.contains("NaN") && !svg.contains("inf"));
    // A dot for each of the 59 fixes, and about a point a second for each line.
    let dots = svg.matches("<circle").count();
    assert!((59..=60).contains(&dots), "{dots}");
    for path in paths(&output) {
        let points = path.split_whitespace().count();
        assert!((59..=62).contains(&points), "{points}: {path}");
    }
    // Nothing of the latitude, the longitude or the Earth-fixed coordinates.
    let place = origin().to_ecef().get::<length::meter>();
    for value in [45.0, 10.0, place.x, place.y, place.z] {
        let digits = format!("{value:.0}.");
        let shown = |part: &str| part.starts_with(&digits);
        assert!(value < 100.0 || !svg.split(['"', ' ', ',', '>']).any(shown), "{digits}");
    }
}

#[test]
fn the_summary_table_has_a_row_for_each_estimator() {
    let summary = |name: &str, nis| Summary {
        name: name.to_owned(),
        segments: 3,
        aligned: 0,
        counts: counts([12_345, 42, 0, 7]),
        position_nis_per_degree_of_freedom: nis,
        velocity_nis_per_degree_of_freedom: f64::NAN,
        errors_at_recorded_fixes: None,
    };
    let table = summary_table(&[summary("ekf", 0.98765), summary("a longer name", 1.0)]);
    let lines: Vec<_> = table.lines().collect();
    assert_eq!(lines.len(), 3, "{table}");
    let cells: Vec<_> = lines[1].split_whitespace().collect();
    assert_eq!(cells, ["ekf", "3", "12345", "42", "0", "7", "0.988", "-"]);
    assert!(lines[2].starts_with("a longer name"));
    // The columns line up.
    assert!(lines.iter().all(|line| line.len() == lines[0].len()), "{table}");
}

/// A summary with nothing to warn of.
fn good_summary() -> Summary {
    Summary {
        name: "mine".to_owned(),
        segments: 1,
        aligned: 0,
        counts: counts([80, 0, 0, 0]),
        position_nis_per_degree_of_freedom: 1.0,
        velocity_nis_per_degree_of_freedom: 1.0,
        errors_at_recorded_fixes: None,
    }
}

#[test]
fn a_summary_warns_above_its_limits_only() {
    let good = good_summary();
    for silent in [
        good.clone(),
        // Exactly a quarter, of all that were given.
        Summary {
            counts: counts([60, 10, 25, 5]),
            ..good.clone()
        },
        Summary {
            position_nis_per_degree_of_freedom: 10.0,
            velocity_nis_per_degree_of_freedom: 10.0,
            errors_at_recorded_fixes: None,
            ..good.clone()
        },
        // Nothing was measured.
        Summary {
            counts: OutcomeCounts::default(),
            position_nis_per_degree_of_freedom: f64::NAN,
            velocity_nis_per_degree_of_freedom: f64::NAN,
            errors_at_recorded_fixes: None,
            ..good.clone()
        },
    ] {
        assert_eq!(silent.warning(), None, "{silent:?}");
    }
    let rejected = Summary {
        counts: counts([59, 10, 26, 5]),
        ..good.clone()
    };
    let position = Summary {
        position_nis_per_degree_of_freedom: 10.01,
        ..good.clone()
    };
    let velocity = Summary {
        velocity_nis_per_degree_of_freedom: f64::INFINITY,
        errors_at_recorded_fixes: None,
        ..good
    };
    for (summary, reason, others) in [
        (rejected, "26 of its 100 measurements were rejected", "NIS"),
        (position, "its position NIS per degree of freedom is 10.01", "velocity"),
        (velocity, "its velocity NIS per degree of freedom is inf", "position"),
    ] {
        let warning = summary.warning().unwrap();
        let causes = ["rad/s", "m/s²", "degrees", "axes", "time of the fixes"];
        for part in ["`mine`", reason].iter().chain(&causes) {
            assert!(warning.contains(part), "no `{part}` in: {warning}");
        }
        assert!(!warning.contains(others) && !warning.contains('\n'), "{warning}");
    }
}

/// The gyroscope of this log is in degrees per second.
#[test]
fn the_command_warns_when_the_numbers_make_no_sense() {
    let folder = folder_to_replay("warning");
    let (start, mut events) = drive(60);
    for event in &mut events {
        if let SensorSample::Imu(increment) = &mut event.sample {
            increment.angle = increment.angle * 1.0_f64.to_degrees();
        }
    }
    write_log(&folder.join("drive.mcap"), &items(&(start, events)));
    let toml = fs::read_to_string(folder.join("replay.toml")).unwrap();
    fs::write(
        folder.join("replay.toml"),
        format!("{toml}[[estimator]]\nkind = \"ukf\"\n"),
    )
    .unwrap();
    let done = replay_command(&folder, "replay.toml").output().unwrap();
    // The replay itself went as it was asked to.
    assert!(done.status.success());
    let warnings = String::from_utf8(done.stderr).unwrap();
    let names: Vec<_> = warnings.lines().map(|line| line.split('`').nth(1).unwrap()).collect();
    assert_eq!(names, ["ekf", "ukf"], "{warnings}");
    assert!(warnings.lines().all(|line| line.starts_with("warning: ")), "{warnings}");
    assert_eq!(String::from_utf8(done.stdout).unwrap().lines().count(), 3);
}

/// `strapdown replay <config>`, to be run in `folder`.
fn replay_command(folder: &Path, config: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_strapdown"));
    command.args(["replay", config]).current_dir(folder);
    command
}

/// A folder with a short log and `replay.toml`, which replays it into `out`.
fn folder_to_replay(name: &str) -> PathBuf {
    let folder = empty_folder(name);
    write_log(&folder.join("drive.mcap"), &items(&drive(5)));
    let toml = "[source]\nkind = \"recording\"\npath = \"drive.mcap\"\n[[estimator]]\nkind = \"ekf\"\n\
                [output]\nfolder = \"out\"\n";
    fs::write(folder.join("replay.toml"), toml).unwrap();
    folder
}

#[test]
fn the_command_prints_the_summary_or_the_error() {
    let folder = folder_to_replay("command");
    // Paths are relative to the folder in which the command runs, not to the config.
    fs::create_dir(folder.join("configs")).unwrap();
    fs::rename(folder.join("replay.toml"), folder.join("configs/replay.toml")).unwrap();
    let done = replay_command(&folder, "configs/replay.toml").output().unwrap();
    let printed = String::from_utf8(done.stdout).unwrap();
    assert!(
        done.status.success() && done.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&done.stderr)
    );
    assert!(printed.contains("ekf") && printed.contains("NIS"), "{printed}");
    assert_eq!(names(&folder.join("out")), ["replay.mcap", "track.svg"]);

    let failed = replay_command(&folder, "missing.toml").output().unwrap();
    assert_eq!(failed.status.code(), Some(1));
    let message = String::from_utf8(failed.stderr).unwrap();
    assert!(message.starts_with("error: missing.toml"), "{message}");
}

/// The keys of the noise used to have no unit. A config with such a key, or with a number that a new one can't
/// have, says what to write and runs nothing.
#[test]
fn a_noise_key_needs_its_unit_and_a_number_that_noise_can_have() {
    let folder = folder_to_replay("noise_keys");
    let good = fs::read_to_string(folder.join("replay.toml")).unwrap();
    let refusal = |line: &str| {
        let toml = good.replace("kind = \"ekf\"\n", &format!("kind = \"ekf\"\n{line}\n"));
        assert_ne!(toml, good);
        fs::write(folder.join("replay.toml"), toml).unwrap();
        let done = replay_command(&folder, "replay.toml").output().unwrap();
        assert_eq!(done.status.code(), Some(1), "{line}");
        assert!(!folder.join("out").exists(), "{line}");
        String::from_utf8(done.stderr).unwrap()
    };
    for (without_unit, key) in [
        ("accel_noise", "accel_noise_m_s2_per_sqrt_hz"),
        ("gyro_noise", "gyro_noise_rad_s_per_sqrt_hz"),
        ("accel_bias_walk", "accel_bias_walk_m_s2_per_sqrt_s"),
        ("gyro_bias_walk", "gyro_bias_walk_rad_s_per_sqrt_s"),
    ] {
        let message = refusal(&format!("{without_unit} = 0.01"));
        for part in [format!("unknown field `{without_unit}`"), format!("`{key}`")] {
            assert!(message.contains(&part), "no {part} in: {message}");
        }
        let message = refusal(&format!("{key} = -1"));
        assert!(
            message.contains(&format!("{key}: it must be finite and zero or more")),
            "{key}: {message}"
        );
    }
}

/// A pipe that nobody reads any more, as `| head` leaves one behind.
#[cfg(unix)]
fn closed_pipe() -> std::io::PipeWriter {
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    writer
}

/// The results are in place by the time they are printed, so nothing went wrong.
#[cfg(unix)]
#[test]
fn a_closed_pipe_ends_the_command_quietly() {
    let folder = folder_to_replay("closed_pipe");
    let done = replay_command(&folder, "replay.toml")
        .stdout(closed_pipe())
        .output()
        .unwrap();
    assert_eq!(String::from_utf8(done.stderr).unwrap(), "");
    assert_eq!(done.status.code(), Some(0));
    assert_eq!(names(&folder.join("out")), ["replay.mcap", "track.svg"]);

    // An error still shows in the exit code if there is nowhere to print it.
    let failed = replay_command(&folder, "missing.toml")
        .stderr(closed_pipe())
        .output()
        .unwrap();
    assert_eq!(failed.status.code(), Some(1));
}

/// Writing to this device fails as on a full disk.
#[cfg(target_os = "linux")]
#[test]
fn a_summary_that_cannot_be_printed_is_an_error() {
    let folder = folder_to_replay("full_device");
    let full = || fs::File::options().write(true).open("/dev/full").unwrap();
    let done = replay_command(&folder, "replay.toml").stdout(full()).output().unwrap();
    let message = String::from_utf8(done.stderr).unwrap();
    assert!(
        message.starts_with("error: ") && message.contains("No space left on device"),
        "{message}"
    );
    assert_eq!(done.status.code(), Some(1), "{message}");
    assert_eq!(names(&folder.join("out")), ["replay.mcap", "track.svg"]);

    let failed = replay_command(&folder, "missing.toml").stderr(full()).output().unwrap();
    assert_eq!(failed.status.code(), Some(1));
}

/// A limit on the size of files makes writes fail as a full disk does.
#[cfg(unix)]
#[test]
fn a_log_that_cannot_be_written_names_the_reason() {
    let folder = empty_folder("cannot_write");
    let log = folder.join("drive.mcap");
    write_log(&log, &items(&drive(5)));
    let whole = folder.join("whole");
    run(&config(&log, &whole, &[ekf()])).unwrap();
    let size = fs::metadata(whole.join("replay.mcap")).unwrap().len();
    let output = folder.join("out");
    let path = folder.join("replay.toml");
    let toml = format!(
        "[source]\nkind = \"recording\"\npath = {log:?}\n[[estimator]]\nkind = \"ekf\"\n\
         [output]\nfolder = {output:?}\n"
    );
    fs::write(&path, toml).unwrap();
    // The limit is in blocks of 512 bytes. The log fails at its start, in its middle and at its end.
    for blocks in [0, size / 1024, size.saturating_sub(1) / 512] {
        let result = Command::new("sh")
            .args(["-c", "trap '' XFSZ; ulimit -f \"$1\"; exec \"$0\" replay \"$2\""])
            .arg(env!("CARGO_BIN_EXE_strapdown"))
            .arg(blocks.to_string())
            .arg(&path)
            .output()
            .unwrap();
        assert!(!result.status.success(), "{blocks}");
        let error = String::from_utf8(result.stderr).unwrap();
        assert!(
            error.contains("replay.mcap.partial: File too large"),
            "{blocks}: {error}"
        );
        assert_eq!(names(&output), [""; 0], "{blocks}");
    }
}
