//! Replays that fuse a barometer and a magnetometer.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::fs;
use std::path::{Path, PathBuf};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, velocity};
use strapdown::{
    AccelBiasWalk, AccelNoise, AirspeedSample, BaroBiasWalk, BaroSample, Estimator, Geodetic, GyroBiasWalk, GyroNoise,
    ImuIncrement, Ins, InsConfig, InsFilter, InsNoise, LatitudeLongitude, MagBiasWalk, MagSample, MagneticField,
    MeasurementKind, MeasurementReport, Micros, NavSolution, Ned, Outcome, SensorEvent, SensorSample, SensorSource,
    StartBiases, StartSigmas, StartState, Vec3, WindWalk, earth_rate, gravity, standard_atmosphere,
};
use strapdown_cli::config::{Date, EstimatorConfig, EstimatorKind, LateMeasurements, Output, ReplayConfig, Source};
use strapdown_cli::log::{LogItem, LogReader, LogWriter};
use strapdown_cli::magnetic_field::earth_magnetic_field;
use strapdown_cli::replay::{AnyIns, run};
use strapdown_physics::{
    GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Trajectory, VehicleId, Weave,
};

/// The time between IMU samples: 10 ms.
const STEP: Micros = Micros(10_000);
/// The barometer measures after every fourth IMU sample, and the magnetometer after every tenth.
const BARO_STEPS: u64 = 4;
const MAG_STEPS: u64 = 10;
const DATE: Date = Date {
    year: 2026,
    month: 6,
    day: 21,
};

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn microteslas(number: f64) -> MagneticFluxDensity {
    MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(number)
}

fn origin() -> Geodetic {
    let place = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    Geodetic::new(place, meters(100.0)).unwrap()
}

fn earth_field() -> Vec3<Ned, MagneticField> {
    earth_magnetic_field(&origin().to_ecef(), DATE).unwrap()
}

/// The start of a weave of `seconds`, and what an IMU, a GNSS receiver, a barometer and a magnetometer measure in it.
fn drive(seconds: u64) -> (StartState, Vec<SensorEvent>) {
    let motion = PrescribedMotion::new(origin(), Weave::default());
    let receiver = GnssErrors {
        sky: None,
        position_ned: [1.5, 1.5, 3.0].map(meters),
        velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(1_000_000),
        first_at: Micros(1_004_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    };
    let end = Micros(seconds.saturating_mul(1_000_000));
    let mut sensors =
        SimulatedSensors::new(motion, ImuErrors::bmi088(), STEP, Some(receiver), end, Seed::single(7)).unwrap();
    let truth = sensors.truth();
    let start = StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: meters(2.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.2),
            tilt: Angle::new::<angle::radian>(0.02),
            heading: Angle::new::<angle::radian>(0.05),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: meters(42.0),
            mag_bias: microteslas(1.0),
        },
    };
    let mut events = Vec::new();
    while let Some(event) = sensors.next().unwrap() {
        events.push(event);
        if matches!(event.sample, SensorSample::Imu(_)) {
            events.extend(aiding_at(event.measured_at, &motion));
        }
    }
    (start, events)
}

/// What the barometer and the magnetometer measure at `time`, if they do. They have a bias but no noise.
fn aiding_at(time: Micros, motion: &PrescribedMotion<impl Trajectory>) -> Vec<SensorEvent> {
    let state = motion.truth(time);
    let place = Geodetic::from_ecef(&state.position).unwrap();
    let at_time = |sample| SensorEvent {
        measured_at: time,
        available_at: time,
        sample,
    };
    let mut events = Vec::new();
    if time.0.is_multiple_of(STEP.0.saturating_mul(BARO_STEPS)) {
        let pascals = Pressure::new::<pressure::pascal>;
        events.push(at_time(SensorSample::Baro(BaroSample {
            pressure: standard_atmosphere(place.height()).unwrap().pressure + pascals(300.0),
            sigma: pascals(2.0),
        })));
    }
    if time.0.is_multiple_of(STEP.0.saturating_mul(MAG_STEPS)) {
        let bias = Vec3::forward_right_down::<magnetic_flux_density::microtesla>(0.5, -0.5, 0.5);
        events.push(at_time(SensorSample::Mag(MagSample {
            field: state.attitude.inverse() * place.ned_to_ecef() * earth_field() + bias,
            sigma: microteslas(0.5),
        })));
    }
    events
}

/// A new path for the output of one test. Each test needs its own name.
fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("aiding").join(name);
    if folder.exists() {
        fs::remove_dir_all(&folder).unwrap();
    }
    fs::create_dir_all(&folder).unwrap();
    folder
}

fn write_log(path: &Path, start: StartState, events: &[SensorEvent]) {
    let mut writer = LogWriter::create(path).unwrap();
    writer.write(VehicleId(0), &LogItem::Start(start)).unwrap();
    for event in events {
        writer.write(VehicleId(0), &LogItem::Event(*event)).unwrap();
    }
    writer.finish().unwrap();
}

/// An estimator that fuses a barometer if `baro` is true and a magnetometer if `mag` is.
fn aided(kind: EstimatorKind, baro: bool, mag: bool) -> EstimatorConfig {
    EstimatorConfig {
        baro,
        mag,
        ..EstimatorConfig::new(kind)
    }
}

/// A replay of `log` on [`DATE`] that writes a solution after every IMU sample.
fn config(log: &Path, estimator: EstimatorConfig) -> ReplayConfig {
    ReplayConfig {
        source: Source::Recording {
            path: log.to_owned(),
            date: Some(DATE),
            align: false,
        },
        withhold: None,
        corrupt: None,
        estimator: vec![estimator],
        parts: None,
        output: Output {
            solution_interval_s: 0.0,
            ..Output::new(log.with_extension("out"))
        },
    }
}

/// The solutions and reports of a replay.
fn replayed(config: &ReplayConfig) -> (Vec<NavSolution>, Vec<MeasurementReport>) {
    run(config).unwrap();
    let (mut solutions, mut reports) = (Vec::new(), Vec::new());
    for record in LogReader::open(&config.output.folder.join("replay.mcap")).unwrap() {
        match record.unwrap().item {
            LogItem::Solution { solution, .. } => solutions.push(solution),
            LogItem::Report { report, .. } => reports.push(report),
            _ => {}
        }
    }
    (solutions, reports)
}

/// The error of a replay, which has no output.
fn refusal(config: &ReplayConfig) -> String {
    let error = run(config).unwrap_err().to_string();
    assert!(!config.output.folder.join("replay.mcap").exists(), "{error}");
    error
}

/// How many measurements of `kind` were fused, and how many were not used.
fn fused_and_unused(reports: &[MeasurementReport], kind: MeasurementKind) -> (usize, usize) {
    let count = |outcome| {
        let same = |report: &&MeasurementReport| report.kind == kind && report.outcome == outcome;
        reports.iter().filter(same).count()
    };
    (count(Outcome::Accepted), count(Outcome::Unused))
}

#[test]
fn each_sensor_is_fused_if_the_config_asks_for_it() {
    let folder = folder("fused");
    let log = folder.join("drive.mcap");
    let (start, events) = drive(20);
    write_log(&log, start, &events);
    let steps = 20 * 100;
    let (heights, headings) = ((steps / BARO_STEPS) as usize, (steps / MAG_STEPS) as usize);
    let expected = |used: bool, count: usize| if used { (count, 0) } else { (0, count) };
    for kind in [EstimatorKind::Ekf, EstimatorKind::Ukf] {
        for (baro, mag) in [(false, false), (true, false), (false, true), (true, true)] {
            let (_, reports) = replayed(&config(&log, aided(kind, baro, mag)));
            let case = format!("{kind:?}, baro {baro}, mag {mag}");
            let height = fused_and_unused(&reports, MeasurementKind::BaroHeight);
            assert_eq!(height, expected(baro, heights), "{case}");
            let heading = fused_and_unused(&reports, MeasurementKind::MagHeading);
            assert_eq!(heading, expected(mag, headings), "{case}");
        }
    }
}

/// The solutions and reports of an INS that is built in code: a solution after every IMU sample, and the last one.
fn by_hand<F: InsFilter<f64, 4, 19>>(
    filter: F,
    config: InsConfig,
    events: &[SensorEvent],
) -> (Vec<NavSolution>, Vec<MeasurementReport>) {
    let mut ins = Ins::new(filter, Micros(0), config).unwrap();
    let (mut solutions, mut reports) = (Vec::new(), Vec::new());
    for event in events {
        ins.handle(event, &mut |report| reports.push(report)).unwrap();
        if matches!(event.sample, SensorSample::Imu(_)) {
            solutions.push(ins.solution());
        }
    }
    // The barometer and the magnetometer measure once more after the last IMU sample.
    solutions.push(ins.solution());
    (solutions, reports)
}

/// Whether two replays gave the same solutions and reports, bit for bit.
fn are_identical(
    left: &(Vec<NavSolution>, Vec<MeasurementReport>),
    right: &(Vec<NavSolution>, Vec<MeasurementReport>),
) -> bool {
    // `Debug` prints every `f64` with the digits that tell it from any other, so equal text means equal bits.
    format!("{left:?}") == format!("{right:?}")
}

#[test]
fn a_config_gives_what_the_same_filter_in_code_gives() {
    let folder = folder("by_hand");
    let log = folder.join("drive.mcap");
    let (start, events) = drive(20);
    write_log(&log, start, &events);
    let keys = "baro = true\nbaro_bias_walk_m_per_sqrt_h = 12.0\n\
                mag = true\nmag_bias_walk_ut_per_sqrt_h = 0.25\nunmodeled_magnetic_field_ut = 3.0";
    let settings = InsConfig {
        magnetic_field: Some(earth_magnetic_field(&start.position, DATE).unwrap()),
        unmodeled_magnetic_field: microteslas(3.0),
        ..InsConfig::new(InsNoise {
            accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.05),
            gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-3),
            accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
            gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-5),
            baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(12.0),
            mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.25),
            wind: WindWalk::LIGHT_TURBULENCE,
            blocks: strapdown::BlockNoise::DEFAULT,
        })
    };
    let covariance = || Dense::new(start.covariance().unwrap()).unwrap();
    let ekf = Ekf::new(start.mean(), covariance())
        .unwrap()
        .with_covariance_reset(true);
    let ukf = Ukf::new(start.mean(), covariance())
        .unwrap()
        .with_covariance_reset(true);

    let from_file = |kind: &str| toml::from_str(&format!("kind = \"{kind}\"\n{keys}")).unwrap();
    let replayed_ekf = replayed(&config(&log, from_file("ekf")));
    assert!(are_identical(&replayed_ekf, &by_hand(ekf, settings, &events)));
    let replayed_ukf = replayed(&config(&log, from_file("ukf")));
    assert!(are_identical(&replayed_ukf, &by_hand(ukf, settings, &events)));
}

#[test]
fn a_start_without_the_deviation_of_a_bias_is_refused_by_the_name_of_what_is_missing() {
    let folder = folder("missing");
    let (mut start, events) = drive(2);
    start.sigmas.baro_bias = Length::default();
    start.sigmas.mag_bias = MagneticFluxDensity::default();
    let log = folder.join("neither.mcap");
    write_log(&log, start, &events);
    let both = [EstimatorKind::Ekf, EstimatorKind::Ukf];
    for kind in both {
        for (baro, mag, missing) in [(true, false, "`baro_bias_m`"), (false, true, "`mag_bias_t`")] {
            let error = refusal(&config(&log, aided(kind, baro, mag)));
            assert!(error.contains(missing) && error.contains(kind.name()), "{error}");
        }
    }
    // Without the two sensors, the log is as good as ever.
    for kind in both {
        replayed(&config(&log, aided(kind, false, false)));
    }
}

/// The filter has states for both biases, also if only one of the sensors is used.
#[test]
fn what_the_start_says_of_a_sensor_that_is_not_used_changes_nothing() {
    let folder = folder("one_sensor");
    let (start, events) = drive(10);
    let mut without = start;
    without.sigmas.mag_bias = MagneticFluxDensity::default();
    let (stated, missing) = (folder.join("stated.mcap"), folder.join("missing.mcap"));
    write_log(&stated, start, &events);
    write_log(&missing, without, &events);
    for kind in [EstimatorKind::Ekf, EstimatorKind::Ukf] {
        let only_baro = |log: &Path| replayed(&config(log, aided(kind, true, false)));
        assert!(are_identical(&only_baro(&stated), &only_baro(&missing)), "{kind:?}");
    }
}

#[test]
fn a_magnetometer_needs_a_date_that_the_model_has() {
    let folder = folder("date");
    let log = folder.join("drive.mcap");
    let (start, events) = drive(2);
    write_log(&log, start, &events);
    let on = |date| ReplayConfig {
        source: Source::Recording {
            path: log.clone(),
            date,
            align: false,
        },
        ..config(&log, aided(EstimatorKind::Ekf, false, true))
    };
    let error = refusal(&on(None));
    assert!(error.contains("`date`") && error.contains("[source]"), "{error}");
    let new_year = |year| Date { year, month: 1, day: 1 };
    let error = refusal(&on(Some(new_year(2030))));
    assert!(error.contains("2020 to 2029"), "{error}");
    replayed(&on(Some(new_year(2029))));
    // Without a magnetometer, nothing asks for the date.
    let mut without = on(None);
    without.estimator = vec![aided(EstimatorKind::Ekf, true, false)];
    replayed(&without);
}

#[test]
fn settings_that_cannot_be_used_are_refused_by_name() {
    let refused = |keys: &str, reason: &str| {
        let config: EstimatorConfig = toml::from_str(&format!("kind = \"ekf\"\n{keys}")).unwrap();
        let error = AnyIns::new(&config, &drive(1).0, Some(DATE)).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    };
    for (sensor, key) in [
        ("baro", "baro_bias_walk_m_per_sqrt_h"),
        ("mag", "mag_bias_walk_ut_per_sqrt_h"),
        ("mag", "unmodeled_magnetic_field_ut"),
        ("standstill", "standstill_accel_noise_m_s2_per_sqrt_hz"),
        ("standstill", "standstill_gyro_noise_rad_s_per_sqrt_hz"),
    ] {
        refused(
            &format!("{key} = 1.0"),
            &format!("{key}: it has no use without `{sensor} = true`"),
        );
        for number in ["-1.0", "nan", "inf"] {
            let reason = format!("{key}: it must be finite and zero or more");
            refused(&format!("{sensor} = true\n{key} = {number}"), &reason);
        }
    }
}

#[test]
fn the_settings_of_an_airspeed_sensor_are_refused_by_name() {
    let refused = |keys: &str, reason: &str| {
        let config: EstimatorConfig = toml::from_str(&format!("kind = \"ekf\"\n{keys}")).unwrap();
        let error = AnyIns::new(&config, &drive(1).0, None).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    };
    for (key, range) in [
        ("least_airspeed_m_s", "more than zero"),
        ("wind_walk_m_s_per_sqrt_s", "finite and zero or more"),
        ("sideslip_deg", "more than zero"),
    ] {
        let without = format!("{key}: it has no use without `airspeed = true`");
        refused(&format!("{key} = 1.0"), &without);
        for number in ["-1.0", "nan", "inf"] {
            let reason = format!("{key}: it must be {range}");
            refused(&format!("airspeed = true\n{key} = {number}"), &reason);
        }
    }
}

/// `events` with an airspeed of 20 m/s five times a second, each between two IMU samples.
fn with_airspeeds(events: &[SensorEvent]) -> Vec<SensorEvent> {
    let sample = SensorSample::Airspeed(AirspeedSample {
        dynamic_pressure: Pressure::new::<pressure::pascal>(240.0),
        sigma: Pressure::new::<pressure::pascal>(10.0),
    });
    let times = (195_000..).step_by(200_000).map(Micros);
    let last = events.last().unwrap().measured_at;
    let airspeeds = times.take_while(|time| *time <= last).map(|time| SensorEvent {
        measured_at: time,
        available_at: time,
        sample,
    });
    let mut all: Vec<_> = events.iter().copied().chain(airspeeds).collect();
    all.sort_by_key(|event| event.available_at);
    all
}

#[test]
fn an_airspeed_sensor_is_used_if_the_config_asks_for_it() {
    let folder = folder("airspeed");
    let log = folder.join("drive.mcap");
    let (mut start, events) = drive(10);
    // The estimator has states for these biases too, but nobody has to state them for sensors that aren't used.
    start.sigmas.baro_bias = Length::default();
    start.sigmas.mag_bias = MagneticFluxDensity::default();
    write_log(&log, start, &with_airspeeds(&events));
    let slow = "least_airspeed_m_s = 25.0";
    for kind in ["ekf", "ukf"] {
        let fused = |keys: &str| {
            let estimator = toml::from_str(&format!("kind = \"{kind}\"\n{keys}")).unwrap();
            let (_, reports) = replayed(&config(&log, estimator));
            [MeasurementKind::Airspeed, MeasurementKind::Sideslip].map(|kind| fused_and_unused(&reports, kind))
        };
        assert_eq!(fused(""), [(0, 50), (0, 0)]);
        let [airspeed, sideslip] = fused("airspeed = true");
        assert!(airspeed.0 > 40 && sideslip == (0, 0), "{airspeed:?}");
        let [airspeed, sideslip] = fused("airspeed = true\nsideslip_deg = 17.0");
        assert!(airspeed.0 > 40 && sideslip.0 > 40, "{airspeed:?}, {sideslip:?}");
        assert_eq!(fused(&format!("airspeed = true\n{slow}")), [(0, 50), (0, 0)]);
    }
}

/// What an IMU without noise reads for 5 s at the start of [`drive`], if the vehicle stands there.
fn standing() -> (StartState, Vec<SensorEvent>) {
    let mut start = drive(1).0;
    start.velocity = Vec3::zeros();
    let to_body = start.attitude.inverse();
    let sample = SensorSample::Imu(ImuIncrement {
        angle: to_body * earth_rate() * STEP.as_time(),
        velocity: to_body * -gravity(&start.position) * STEP.as_time(),
        interval: STEP,
    });
    let times = (0..=5_000_000).step_by(10_000).skip(1).map(Micros);
    let events = times.map(|time| SensorEvent {
        measured_at: time,
        available_at: time,
        sample,
    });
    (start, events.collect())
}

#[test]
fn a_standstill_is_used_if_the_config_asks_for_it() {
    let folder = folder("standstill");
    let log = folder.join("parked.mcap");
    let (start, events) = standing();
    write_log(&log, start, &events);
    let kinds = [MeasurementKind::StandingStill, MeasurementKind::ImuAtRest];
    // From 2 s on, five times a second. The first time there are no news from the IMU.
    for (keys, expected) in [
        ("", [0, 0]),
        ("standstill = true", [16, 15]),
        (
            "standstill = true\nstandstill_gyro_noise_rad_s_per_sqrt_hz = 1e-3",
            [16, 15],
        ),
    ] {
        let estimator = toml::from_str(&format!("kind = \"ekf\"\n{keys}")).unwrap();
        let (_, reports) = replayed(&config(&log, estimator));
        assert_eq!(kinds.map(|kind| fused_and_unused(&reports, kind).0), expected, "{keys}");
    }
}

/// As after an alignment: the start knows the biases well, and they are far larger than their deviations.
#[test]
fn a_standstill_is_found_although_the_imu_has_biases_that_the_start_knows() {
    let folder = folder("standstill_with_biases");
    let log = folder.join("parked.mcap");
    let (mut start, mut events) = standing();
    let accel = Vec3::imu_axes::<acceleration::meter_per_second_squared>(0.0, 0.0, 0.5);
    let gyro = Vec3::imu_axes::<angular_velocity::radian_per_second>(0.0, 0.02, 0.0);
    start.biases.accel = accel;
    start.biases.gyro = gyro;
    start.sigmas.gyro_bias = AngularVelocity::new::<angular_velocity::radian_per_second>(1e-4);
    start.sigmas.accel_bias = Acceleration::new::<acceleration::meter_per_second_squared>(0.01);
    for event in &mut events {
        if let SensorSample::Imu(increment) = &mut event.sample {
            increment.angle = increment.angle + gyro * STEP.as_time();
            increment.velocity = increment.velocity + accel * STEP.as_time();
        }
    }
    write_log(&log, start, &events);
    let estimator = toml::from_str("kind = \"ekf\"\nstandstill = true").unwrap();
    let (_, reports) = replayed(&config(&log, estimator));
    assert_eq!(fused_and_unused(&reports, MeasurementKind::StandingStill).0, 16);
}

#[test]
fn a_date_is_read_from_a_config_file() {
    let read = |date: &str| {
        let text = format!(
            "[source]\nkind = \"recording\"\npath = \"a.mcap\"\n{date}\n[[estimator]]\nkind = \"ekf\"\n\
             [output]\nfolder = \"out\""
        );
        toml::from_str::<ReplayConfig>(&text)
    };
    let source = |date| Source::Recording {
        path: PathBuf::from("a.mcap"),
        date,
        align: false,
    };
    assert_eq!(read("date = 2026-06-21").unwrap().source, source(Some(DATE)));
    assert_eq!(read("").unwrap().source, source(None));
    let error = read("date = \"2026-06-21\"").unwrap_err().to_string();
    assert!(error.contains("date"), "{error}");
}

/// `events` in the order in which they come if every fix is `delay` microseconds late.
fn with_late_fixes(events: &[SensorEvent], delay: u64) -> Vec<SensorEvent> {
    let mut events = events.to_vec();
    for event in &mut events {
        if matches!(event.sample, SensorSample::Gnss(_)) {
            event.available_at = Micros(event.measured_at.0.saturating_add(delay));
        }
    }
    events.sort_by_key(|event| event.available_at);
    events
}

#[test]
fn late_fixes_are_fused_if_the_config_asks_for_it() {
    let folder = folder("late");
    let (start, events) = drive(20);
    let events = with_late_fixes(&events, 200_000);
    // The last fix is at 19.004 s, and the filter with a delayed horizon gets there.
    let fixes = 19;
    for kind in ["ekf", "ukf"] {
        for (late, fused, unused) in [
            ("unused", 0, fixes),
            ("rollback", fixes, 0),
            ("delayed_horizon", fixes, 0),
        ] {
            for aided in [false, true] {
                let log = folder.join(format!("{kind}_{late}_{aided}.mcap"));
                write_log(&log, start, &events);
                let keys = format!("kind = \"{kind}\"\nlate_measurements = \"{late}\"\nbaro = {aided}\nmag = {aided}");
                let (solutions, reports) = replayed(&config(&log, toml::from_str(&keys).unwrap()));
                for part in [MeasurementKind::GnssPosition, MeasurementKind::GnssVelocity] {
                    assert_eq!(fused_and_unused(&reports, part), (fused, unused), "{keys}\n{part:?}");
                }
                assert_eq!(solutions.last().unwrap().time, Micros(20_000_000), "{keys}");
            }
        }
    }
}

#[test]
fn what_comes_late_is_unused_by_default() {
    let default = EstimatorConfig::new(EstimatorKind::Ekf).late_measurements;
    assert_eq!(default, LateMeasurements::Unused);
}
