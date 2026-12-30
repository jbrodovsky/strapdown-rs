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
use strapdown_cli::allan::{AllanPoint, Amount};
use strapdown_cli::log::{LogItem, LogWriter};
use strapdown_cli::noise::{self, AxisAllan, ImuAllan, ImuNoise, NoiseError, Stretch};
use strapdown_physics::{ImuErrors, ImuModel, PrescribedMotion, Seed, SimulatedSensors, Stationary, VehicleId};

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
    increments_of(imu(), INTERVAL, duration, 1)
}

/// What an IMU with these errors measures there every `interval`.
fn increments_of(errors: ImuErrors, interval: Micros, duration: Micros, seed: u64) -> Vec<ImuIncrement> {
    let attitude = RollPitchHeading {
        roll: Angle::new::<angle::degree>(5.0),
        ..RollPitchHeading::default()
    };
    let motion = PrescribedMotion::new(place(), Stationary { attitude });
    let mut sensors = SimulatedSensors::new(motion, errors, interval, None, duration, Seed::single(seed)).unwrap();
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

fn assert_close(amount: Amount, real: f64) {
    let found = amount.found().unwrap();
    assert!((found / real - 1.0).abs() < 0.1, "{found} for {real}");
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
    for axis in noise.accel {
        assert_close(axis.white.map(AccelNoise::si), put_in.accel_noise.si());
        assert_close(axis.walk.map(AccelBiasWalk::si), put_in.accel_bias_walk.si());
    }
    for axis in noise.gyro {
        assert_close(axis.white.map(GyroNoise::si), put_in.gyro_noise.si());
        assert_close(axis.walk.map(GyroBiasWalk::si), put_in.gyro_bias_walk.si());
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

fn noise_of(increments: &[ImuIncrement]) -> Result<ImuNoise, NoiseError> {
    let mut stretch = Stretch::default();
    for increment in increments {
        stretch.push(increment);
    }
    ImuNoise::of(&stretch, Path::new("simulated"))
}

/// 100 recordings with six axes each, half of them with a bias that walks so fast that it hides the white noise in the
/// long averages. A false alarm in one of a hundred would already be more than it should be.
#[test]
fn a_sensor_that_lies_still_gives_no_warning() {
    let restless = ImuErrors {
        accel_bias_walk: AccelBiasWalk::from_si(1e-3),
        gyro_bias_walk: GyroBiasWalk::from_si(1e-4),
        ..imu()
    };
    for seed in 0..50 {
        for errors in [imu(), restless] {
            let noise = noise_of(&increments_of(errors, INTERVAL, Micros(600_000_000), seed)).unwrap();
            assert_eq!(noise.warning(), None, "seed {seed}");
        }
    }
}

#[test]
fn a_fast_imu_shows_the_same_noise() {
    let noise = noise_of(&increments_of(imu(), Micros(2_500), HALF_AN_HOUR, 1)).unwrap();
    assert_eq!(noise.samples, 720_000);
    assert_eq!(noise.warning(), None);
    for axis in noise.gyro {
        assert_close(axis.white.map(GyroNoise::si), imu().gyro_noise.si());
    }
}

/// An iPhone writes gravity apart from the rest of the force.
#[test]
fn the_folder_of_an_iphone_gives_what_that_of_another_phone_does() {
    let (android, iphone) = (folder("android"), folder("iphone"));
    let increments = increments(HALF_AN_HOUR);
    write_folder(&android, &increments);
    write_folder(&iphone, &increments);
    let whole = fs::read_to_string(iphone.join("TotalAcceleration.csv")).unwrap();
    let mut gravity = String::from("time,z,y,x\n");
    let mut rest = gravity.clone();
    for line in whole.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        let [stamp, z, y, x] = fields[..] else { panic!("{line}") };
        writeln!(gravity, "{stamp},9.75,0,0").unwrap();
        writeln!(rest, "{stamp},{},{y},{x}", z.parse::<f64>().unwrap() - 9.75).unwrap();
    }
    fs::remove_file(iphone.join("TotalAcceleration.csv")).unwrap();
    fs::write(iphone.join("Gravity.csv"), gravity).unwrap();
    fs::write(iphone.join("Accelerometer.csv"), rest).unwrap();
    let [android, iphone] = [android, iphone].map(|folder| strapdown_noise(&folder));
    assert!(iphone.status.success(), "{}", text(&iphone.stderr));
    assert_eq!(text(&iphone.stdout), text(&android.stdout));
}

#[test]
fn a_recording_that_cannot_be_read_is_an_error() {
    let folder = folder("errors");
    let error = noise::read(&folder.join("missing.mcap")).unwrap_err();
    assert!(matches!(error, NoiseError::Log(_)), "{error}");
    let error = noise::read(&folder).unwrap_err();
    assert!(matches!(error, NoiseError::Import(_)), "{error}");
    let path = folder.join("garbage.mcap");
    fs::write(&path, "not a log").unwrap();
    let error = noise::read(&path).unwrap_err();
    assert!(matches!(error, NoiseError::Log(_)), "{error}");
}

/// Two runs in one log, of 100 and of 300 samples.
#[test]
fn the_longest_run_of_a_log_is_taken() {
    let path = folder("runs").join("runs.mcap");
    let increments = increments(HALF_AN_HOUR);
    let mut log = LogWriter::create(&path).unwrap();
    let mut time = 0;
    for run in [&increments[..100], &increments[100..400]] {
        let start = StartState {
            time: Micros(time),
            ..start()
        };
        log.write(VehicleId(0), &LogItem::Start(start)).unwrap();
        for increment in run {
            time += INTERVAL.0;
            let imu = SensorSample::Imu(*increment);
            log.write(VehicleId(0), &event(Micros(time), Micros(time), imu))
                .unwrap();
        }
    }
    log.finish().unwrap();
    assert_eq!(noise::read(&path).unwrap().samples(), 300);
}

#[test]
fn a_sample_that_is_no_number_is_an_error() {
    let mut increments = increments(HALF_AN_HOUR);
    increments[7].angle = increments[7].angle * f64::NAN;
    let error = noise_of(&increments).unwrap_err();
    assert!(
        matches!(
            error,
            NoiseError::NotFinite {
                sensor: "gyroscope",
                axis: "x",
                ..
            }
        ),
        "{error}"
    );
}

/// A log of an IMU that lies still for this long, in a folder of its own.
fn still_log(name: &str, duration: Micros) -> PathBuf {
    let path = folder(name).join("still.mcap");
    let mut log = LogWriter::create(&path).unwrap();
    log.write(VehicleId(0), &LogItem::Start(start())).unwrap();
    let stamps = (INTERVAL.0..).step_by(100_000);
    for (time, increment) in stamps.zip(increments(duration)) {
        let imu = SensorSample::Imu(increment);
        log.write(VehicleId(0), &event(Micros(time), Micros(time), imu))
            .unwrap();
    }
    log.finish().unwrap();
    path
}

fn read_json(path: &Path) -> serde_json::Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn the_curve_and_its_fit_are_written_as_json() {
    let recording = still_log("json", HALF_AN_HOUR);
    let json = recording.with_file_name("noise.json");
    let output = Command::new(env!("CARGO_BIN_EXE_strapdown"))
        .arg("noise")
        .arg(&recording)
        .arg("--json")
        .arg(&json)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert_eq!(text(&output.stdout), text(&strapdown_noise(&recording).stdout));
    let report = read_json(&json);
    assert_eq!(report["duration_s"], 1800.0);
    assert_eq!(report["samples"], 18_000);
    assert!(report["warning"].is_null());
    let axes = report["axes"].as_array().unwrap();
    assert_eq!(axes.len(), 6);
    let gyro = &axes[3];
    assert_eq!(
        (&gyro["sensor"], &gyro["axis"], &gyro["unit"]),
        (&"gyroscope".into(), &"x".into(), &"rad/s".into())
    );
    // 32, 64 and so on up to 4096 samples of 0.1 s.
    let points = gyro["points"].as_array().unwrap();
    assert_eq!(points.len(), 8);
    assert!((points[0]["time_s"].as_f64().unwrap() - 3.2).abs() < 1e-9);
    let first = points[0]["deviation"].as_f64().unwrap() / points[0]["fit"].as_f64().unwrap();
    assert!((first - 1.0).abs() < 0.05, "{first}");
    let white = gyro["white_noise"]["value"].as_f64().unwrap();
    assert!((white / 2e-4 - 1.0).abs() < 0.1, "{white}");
    assert!((gyro["white_noise"]["read_at_s"].as_f64().unwrap() - 3.2).abs() < 1e-9);
    assert_eq!(gyro["bias_walk"]["lacks"], "longer_times");
    assert!(gyro["bias_walk"]["below"].as_f64().unwrap() > 5e-6);
}

fn noise_of_points(name: &str, points: &str) -> (Output, PathBuf) {
    let folder = folder(name);
    let (csv, json) = (folder.join("points.csv"), folder.join("noise.json"));
    fs::write(&csv, points).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_strapdown"))
        .arg("noise")
        .arg("--points")
        .arg(&csv)
        .arg("--json")
        .arg(&json)
        .output()
        .unwrap();
    (output, json)
}

/// A gyroscope of 6 deg/h per root hertz, whose curve ends in its floor of 0.8 deg/h.
#[test]
fn points_of_a_plot_give_the_noise_in_their_unit() {
    let points = "# deg/h\ntime_s, deviation, uncertainty\n1,6.05,\n10,2.06,0.05\n100,1.0,\n1000,0.82,\n3000,0.81,\n";
    let (output, json) = noise_of_points("points", points);
    assert!(output.status.success(), "{}", text(&output.stderr));
    let printed = text(&output.stdout);
    assert!(printed.contains("needs longer averaging times"), "{printed}");
    let report = read_json(&json);
    let number = |term: &str, key: &str| report[term][key].as_f64().unwrap();
    assert!((number("white_noise", "value") / 6.0 - 1.0).abs() < 0.1, "{report}");
    // The floor is 0.66 times the instability.
    assert!(
        (number("bias_instability", "value") * 0.664 / 0.8 - 1.0).abs() < 0.15,
        "{report}"
    );
    // The floor is in the report and the table, since a datasheet and the simulator call it the bias instability.
    let floor = report["floor"].as_f64().unwrap();
    assert!(
        (floor / number("bias_instability", "value") - 0.6643).abs() < 1e-3,
        "{report}"
    );
    assert!(printed.contains("floor of the curve"), "{printed}");
    assert_eq!(report["bias_walk"]["lacks"], "longer_times");
    assert!((report["points"][1]["uncertainty"].as_f64().unwrap() - 0.05).abs() < 1e-12);
}

/// Points at good times that are each uncertain by 90 % show nothing, and shorter times wouldn't help.
#[test]
fn points_that_are_too_uncertain_lack_certainty() {
    let points = "time_s,deviation,uncertainty\n1,6,0.9\n10,2,0.9\n100,1,0.9\n1000,0.8,0.9\n";
    let (output, json) = noise_of_points("uncertain", points);
    assert!(output.status.success(), "{}", text(&output.stderr));
    let report = read_json(&json);
    for term in ["white_noise", "bias_instability", "bias_walk"] {
        assert_eq!(report[term]["lacks"], "certainty", "{report}");
    }
    assert!(!text(&output.stdout).contains("averaging times"));
}

#[test]
fn points_that_cannot_be_used_are_errors() {
    for (name, points, message) in [
        ("few", "time_s,deviation\n1,2\n2,1\n", "there are 2 points"),
        ("zero", "time_s,deviation\n1,2\n2,0\n", "point 2 has a number"),
        ("word", "time_s,deviation\n1,much\n", "line: 2"),
        (
            "percent",
            "time_s,deviation,uncertainty\n1,6,5\n10,2,5\n100,1,5\n1000,0.8,5\n",
            "0.05 for 5 %",
        ),
        ("column", "time_s,sigma\n1,2\n", "missing field `deviation`"),
    ] {
        let (output, json) = noise_of_points(name, points);
        let printed = text(&output.stderr);
        assert!(
            !output.status.success() && printed.contains(message),
            "{name}: {printed}"
        );
        assert!(!json.exists());
    }
}

/// The averaging times and the Allan deviations of three axes together, where they are known to 3 %.
fn together(axes: &[AxisAllan; 3]) -> Vec<(strapdown::uom::si::f64::Time, f64)> {
    let [x, y, z] = axes.each_ref().map(|axis| axis.points.iter());
    let mean = |((x, y), z): ((&AllanPoint, &AllanPoint), &AllanPoint)| {
        let deviation = ((x.variance + y.variance + z.variance) / 3.0).sqrt();
        (x.uncertainty() < 0.03 * 3.0_f64.sqrt()).then_some((x.time, deviation))
    };
    x.zip(y).zip(z).filter_map(mean).collect()
}

/// Issue 606 asks for 10 %. Each lies still for half a day.
#[test]
fn every_imu_of_the_catalogue_has_the_curve_that_its_numbers_predict() {
    std::thread::scope(|scope| {
        for model in ImuModel::ALL {
            scope.spawn(move || check_the_curve(model));
        }
    });
}

fn check_the_curve(model: ImuModel) {
    const HALF_A_DAY: Micros = Micros(43_200_000_000);
    let errors = model.errors();
    let mut stretch = Stretch::default();
    for increment in increments_of(errors, INTERVAL, HALF_A_DAY, 3) {
        stretch.push(&increment);
    }
    let measured = ImuAllan::of(&stretch, Path::new(model.name())).unwrap();
    let (accel, gyro) = (together(&measured.accel), together(&measured.gyro));
    assert!(accel.len() >= 5, "{}", accel.len());
    for ((time, accel), (_, gyro)) in accel.into_iter().zip(gyro) {
        let predicted = errors.allan_deviation(time);
        for (what, ratio) in [
            ("accelerometer", accel / predicted.accel.value),
            ("gyroscope", gyro / predicted.gyro.value),
        ] {
            let seconds = time.value;
            assert!(
                (ratio - 1.0).abs() < 0.1,
                "{}, {what}, {seconds} s: {ratio}",
                model.name()
            );
        }
    }
}

/// The points of a plot whose curve falls from 6 at 1 s to a floor of 0.8.
const PLOT: &str = "time_s, deviation, uncertainty\n1,6.05,\n10,2.06,0.05\n100,1.0,\n1000,0.82,\n3000,0.81,\n";

/// The lines that `--unit` adds for the points of `PLOT`, which are in `unit`.
fn settings(unit: &str) -> String {
    let folder = folder(&format!("unit-{}", unit.replace('/', "-")));
    let csv = folder.join("points.csv");
    fs::write(&csv, PLOT).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_strapdown"))
        .args(["noise", "--unit", unit, "--points"])
        .arg(&csv)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", text(&output.stderr));
    text(&output.stdout).to_owned()
}

/// 6 deg/h per root hertz are 0.1 deg per root hour, and the bias instability of a part is the floor.
#[test]
fn a_unit_gives_the_lines_for_a_config_and_for_a_part() {
    let gyro = settings("deg/h");
    for line in [
        "gyro_noise_rad_s_per_sqrt_hz = 2.91e-5",
        "# gyro_bias_walk_rad_s_per_sqrt_s: the points don't show it. It is below ",
        "`[imu.gyro]` of an `[[imu]]`",
        "angular_random_walk_deg_per_sqrt_h = 1.00e-1",
        "bias_instability_deg_h = 7.98e-1",
    ] {
        assert!(gyro.contains(line), "{line}\n{gyro}");
    }
    // The same numbers as micro-g: 6 ug per root hertz are 5.88e-5 m/s² per root hertz.
    let accel = settings("ug");
    for line in [
        "accel_noise_m_s2_per_sqrt_hz = 5.89e-5",
        "`[imu.accel]` of an `[[imu]]`",
        "velocity_random_walk_m_s_per_sqrt_h = 3.53e-3",
        "bias_instability_ug = 7.98e-1",
    ] {
        assert!(accel.contains(line), "{line}\n{accel}");
    }
    // A thousand times as much in milli-g, and the same number in rad/s as in m/s².
    assert!(settings("mg").contains("bias_instability_ug = 7.98e2"));
    assert!(settings("rad/s").contains("gyro_noise_rad_s_per_sqrt_hz = 6.00e0"));
    assert!(settings("m/s^2").contains("accel_noise_m_s2_per_sqrt_hz = 6.00e0"));
    assert!(settings("deg/s").contains("angular_random_walk_deg_per_sqrt_h = 3.60e2"));
}

#[test]
fn the_json_of_points_says_their_unit_if_one_was_given() {
    let folder = folder("unit-json");
    let (csv, json) = (folder.join("points.csv"), folder.join("points.json"));
    fs::write(&csv, PLOT).unwrap();
    let run = |unit: &[&str]| {
        let command = &mut Command::new(env!("CARGO_BIN_EXE_strapdown"));
        let output = command
            .args(["noise", "--points"])
            .arg(&csv)
            .arg("--json")
            .arg(&json)
            .args(unit)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", text(&output.stderr));
        read_json(&json)
    };
    assert_eq!(run(&["--unit", "ug"])["unit"], "ug");
    assert!(run(&[]).get("unit").is_none());
}

#[test]
fn a_unit_without_points_is_refused() {
    let output = Command::new(env!("CARGO_BIN_EXE_strapdown"))
        .args(["noise", "nowhere", "--unit", "deg/h"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(text(&output.stderr).contains("--unit is for the points"));
}
