//! `strapdown noise` on simulated sensors that lie still.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    AccelBiasWalk, AccelNoise, Geodetic, GyroBiasWalk, GyroNoise, ImuIncrement, LatitudeLongitude, Micros,
    RollPitchHeading, SensorEvent, SensorSample, SensorSource, StartBiases, StartSigmas, StartState,
};
use strapdown_cli::allan::Amount;
use strapdown_cli::log::{LogItem, LogWriter};
use strapdown_cli::noise::{ImuNoise, NoiseError, Stretch};
use strapdown_physics::{ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Stationary, VehicleId};

/// Between two samples of the IMU.
const INTERVAL: Micros = Micros(100_000);
const HALF_AN_HOUR: Micros = Micros(1_800_000_000);
const TWO_DAYS: Micros = Micros(172_800_000_000);

fn place() -> Geodetic {
    let at = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    Geodetic::new(at, Length::new::<length::meter>(100.0)).unwrap()
}

/// An IMU of the kind that a small drone carries.
fn imu() -> ImuErrors {
    ImuErrors {
        accel_noise: AccelNoise::from_si(2e-3),
        gyro_noise: GyroNoise::from_si(2e-4),
        accel_bias_walk: AccelBiasWalk::from_si(1e-4),
        gyro_bias_walk: GyroBiasWalk::from_si(5e-6),
        ..ImuErrors::perfect()
    }
}

/// What it measures in `duration` on a table that isn't level.
fn increments(duration: Micros) -> Vec<ImuIncrement> {
    let attitude = RollPitchHeading {
        roll: Angle::new::<angle::degree>(5.0),
        ..RollPitchHeading::default()
    };
    let motion = PrescribedMotion::new(place(), Stationary { attitude });
    let mut sensors = SimulatedSensors::new(motion, imu(), INTERVAL, None, duration, Seed::single(1)).unwrap();
    let events = std::iter::from_fn(|| sensors.next().unwrap());
    events
        .map(|event| match event.sample {
            SensorSample::Imu(increment) => increment,
            other => panic!("{other:?}"),
        })
        .collect()
}

/// An empty folder for one test.
fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("noise").join(name);
    if folder.exists() {
        fs::remove_dir_all(&folder).unwrap();
    }
    fs::create_dir_all(&folder).unwrap();
    folder
}

fn strapdown_noise(recording: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_strapdown"))
        .arg("noise")
        .arg(recording)
        .output()
        .unwrap()
}

fn text(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes).unwrap()
}

/// Writes the files of the gyroscope and the accelerometer alone, as the Sensor Logger app does.
fn write_folder(folder: &Path, increments: &[ImuIncrement]) {
    let mut gyroscope = String::from("time,z,y,x\n");
    let mut accelerometer = gyroscope.clone();
    let stamps = (1_700_000_000_000_000_000_i64..).step_by(20_000_000);
    for (stamp, increment) in stamps.zip(increments) {
        let seconds = increment.interval.0 as f64 * 1e-6;
        let (rate, force) = (increment.angle.si() / seconds, increment.velocity.si() / seconds);
        writeln!(gyroscope, "{stamp},{},{},{}", rate.z, rate.y, rate.x).unwrap();
        writeln!(accelerometer, "{stamp},{},{},{}", force.z, force.y, force.x).unwrap();
    }
    fs::write(folder.join("Gyroscope.csv"), gyroscope).unwrap();
    fs::write(folder.join("TotalAcceleration.csv"), accelerometer).unwrap();
}

/// Issue 502 asks for 10 %. Two days are enough for that.
#[test]
fn the_noise_that_was_put_in_is_found() {
    let mut stretch = Stretch::default();
    for increment in increments(TWO_DAYS) {
        stretch.push(&increment);
    }
    let noise = ImuNoise::of(&stretch, Path::new("simulated")).unwrap();
    assert_eq!(noise.samples, 1_728_000);
    let put_in = imu();
    let is_close = |amount: Amount, real: f64| {
        let found = amount.found().unwrap();
        assert!((found / real - 1.0).abs() < 0.1, "{found} for {real}");
    };
    for axis in noise.accel {
        is_close(axis.white, put_in.accel_noise.si());
        is_close(axis.walk, put_in.accel_bias_walk.si());
    }
    for axis in noise.gyro {
        is_close(axis.white, put_in.gyro_noise.si());
        is_close(axis.walk, put_in.gyro_bias_walk.si());
    }
    assert_eq!(noise.warning(), None);
}

/// A folder without fixes, orientation or metadata. Its samples come at 50 Hz, so the 6 min have the densities of the
/// simulated IMU, times the root of a fifth.
#[test]
fn a_phone_on_a_table_gives_the_lines_of_a_config() {
    let folder = folder("phone");
    write_folder(&folder, &increments(HALF_AN_HOUR));
    let output = strapdown_noise(&folder);
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert_eq!(text(&output.stderr), "");
    let printed = text(&output.stdout);
    assert!(
        printed.starts_with("The longest stretch without a gap: 360 s at 50.0 Hz\n"),
        "{printed}"
    );
    let (_, lines) = printed.split_once("# For an estimator").unwrap();
    let lines = format!("#{lines}");
    let config: toml::Table = lines.parse().unwrap();
    for (key, real) in [
        ("accel_noise_m_s2_per_sqrt_hz", 2e-3 * 0.2_f64.sqrt()),
        ("gyro_noise_rad_s_per_sqrt_hz", 2e-4 * 0.2_f64.sqrt()),
    ] {
        let found = config[key].as_float().unwrap();
        assert!((found / real - 1.0).abs() < 0.1, "{key}: {found} for {real}");
    }
    // 6 min are too short for this.
    assert!(!config.contains_key("gyro_bias_walk_rad_s_per_sqrt_s"));
    assert!(lines.contains("# gyro_bias_walk_rad_s_per_sqrt_s: under "), "{lines}");
}

/// A log with a gap: 10 min before it, and 20 after it, of which the last 10 shake.
#[test]
fn a_log_is_read_from_gap_to_gap_and_a_sensor_that_moves_is_told() {
    let path = folder("log").join("still.mcap");
    let mut increments = increments(HALF_AN_HOUR);
    for (index, increment) in increments.iter_mut().enumerate().skip(12_000) {
        // Once every 20 s.
        increment.angle = increment.angle * (1.0 + 2e3 * (index as f64 * 0.01 * std::f64::consts::PI).sin());
    }
    let mut log = LogWriter::create(&path).unwrap();
    log.write(VehicleId(0), &LogItem::Start(start())).unwrap();
    let mut time = 0;
    for (index, increment) in increments.into_iter().enumerate() {
        if index == 6_000 {
            let until = Micros(time + 500_000);
            let gap = SensorSample::ImuGap { until };
            log.write(VehicleId(0), &event(Micros(time), until, gap)).unwrap();
            time = until.0;
        }
        time += INTERVAL.0;
        let imu = SensorSample::Imu(increment);
        log.write(VehicleId(0), &event(Micros(time), Micros(time), imu))
            .unwrap();
    }
    log.finish().unwrap();
    let output = strapdown_noise(&path);
    assert!(output.status.success(), "{}", text(&output.stderr));
    let printed = text(&output.stdout);
    assert!(
        printed.starts_with("The longest stretch without a gap: 1200 s at 10.0 Hz\n"),
        "{printed}"
    );
    assert!(!printed.contains("config"), "{printed}");
    assert!(
        text(&output.stderr).starts_with("warning: the sensor moved"),
        "{}",
        text(&output.stderr)
    );
}

fn event(measured_at: Micros, available_at: Micros, sample: SensorSample) -> LogItem {
    LogItem::Event(SensorEvent {
        measured_at,
        available_at,
        sample,
    })
}

fn start() -> StartState {
    StartState {
        time: Micros(0),
        position: place().to_ecef(),
        velocity: strapdown::Vec3::zeros(),
        attitude: place().ned_to_ecef() * strapdown::Rot::level_north(),
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(1.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.1),
            tilt: Angle::new::<angle::degree>(1.0),
            heading: Angle::new::<angle::degree>(1.0),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.1),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(0.01),
            baro_bias: Length::default(),
            mag_bias: MagneticFluxDensity::default(),
        },
    }
}

#[test]
fn a_stretch_that_is_too_short_or_constant_is_an_error() {
    let increments = increments(INTERVAL);
    let mut stretch = Stretch::default();
    stretch.push(&increments[0]);
    let error = ImuNoise::of(&stretch, Path::new("short")).unwrap_err();
    assert!(matches!(error, NoiseError::TooShort { samples: 1, .. }), "{error}");
    for _ in 0..1000 {
        stretch.push(&increments[0]);
    }
    let error = ImuNoise::of(&stretch, Path::new("constant")).unwrap_err();
    assert!(matches!(error, NoiseError::Constant { .. }), "{error}");
}
