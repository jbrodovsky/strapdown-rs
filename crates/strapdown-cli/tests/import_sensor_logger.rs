//! Folders written as the Sensor Logger app writes them, from simulated sensors, and imported.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{Matrix2, Matrix3, UnitQuaternion, Vector2, Vector3};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Time, Velocity};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, time, velocity,
};
use strapdown::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, BaroSample, Body, Covariance, Estimator, FixVelocity, Geodetic, GnssFix,
    GyroBiasWalk, GyroNoise, ImuIncrement, Ins, InsConfig, InsNoise, LatitudeLongitude, Ltp, MagBiasWalk, MagSample,
    MeasurementKind, Micros, NavState15, Ned, Outcome, RollPitchHeading, Rot, SensorEvent, SensorSample, SensorSource,
    StartSigmas, StartState, Vec3, WindWalk, standard_atmosphere,
};
use strapdown_cli::config::{Date, EstimatorConfig, EstimatorKind};
use strapdown_cli::import::{self, ImportError, ImportSummary, SensorLoggerOptions};
use strapdown_cli::log::{LogItem, LogReader, LogWriter};
use strapdown_cli::magnetic_field::earth_magnetic_field;
use strapdown_cli::replay::AnyIns;
use strapdown_physics::{
    GnssErrors, ImuErrors, LocalMotion, PrescribedMotion, Seed, SimulatedSensors, Trajectory, Weave,
};

/// When the simulated run starts, in nanoseconds since 1970.
const EPOCH: i64 = 1_700_000_000_123_456_000;
/// The first gyro stamp, in microseconds of the simulated run. It is time zero of the log.
const FIRST_GYRO: i64 = 10_000;
/// The time between two samples of a sensor, in microseconds.
const SAMPLE: i64 = 10_000;
/// How long the simulated run is, in microseconds.
const RUN: i64 = 120_000_000;
/// The number of gyro samples in it.
const GYRO_SAMPLES: usize = 11_999;
/// The number of fixes in it: one at each whole second.
const FIXES: usize = 120;

/// A weave that travels in another direction than north.
#[derive(Clone, Copy, Debug)]
struct Turned {
    weave: Weave,
    /// The direction of travel, in radians from north towards east.
    heading: f64,
}

impl Trajectory for Turned {
    fn at(&self, time: Time) -> LocalMotion {
        let motion = self.weave.at(time);
        let heading = Angle::new::<angle::radian>(self.heading);
        let turn = Rot::<Body, Ltp>::from_roll_pitch_heading(RollPitchHeading {
            heading,
            ..RollPitchHeading::default()
        });
        let turn = turn.raw();
        LocalMotion {
            position: Vec3::from_si(turn * motion.position.si()),
            velocity: Vec3::from_si(turn * motion.velocity.si()),
            acceleration: Vec3::from_si(turn * motion.acceleration.si()),
            attitude: RollPitchHeading {
                heading: motion.attitude.heading + heading,
                ..motion.attitude
            },
            attitude_rate: motion.attitude_rate,
        }
    }
}

/// South-east at first, so that north and east, and their signs, all differ.
fn motion() -> PrescribedMotion<Turned> {
    let weave = Weave::default();
    PrescribedMotion::new(
        Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(45.0),
                longitude: Angle::new::<angle::degree>(10.0),
            },
            Length::new::<length::meter>(100.0),
        )
        .unwrap(),
        Turned { weave, heading: 2.0 },
    )
}

/// The rotation from the vehicle's axes to the phone's: tilted in every direction.
fn mount() -> UnitQuaternion<f64> {
    let angles = RollPitchHeading {
        roll: Angle::new::<angle::radian>(0.5),
        pitch: Angle::new::<angle::radian>(-0.7),
        heading: Angle::new::<angle::radian>(2.4),
    };
    *Rot::<Body, Ned>::from_roll_pitch_heading(angles).raw()
}

/// The rotation from north, east, down to east, north, up, which an Android phone's quaternions refer
/// to. It is written out apart from the importer's.
fn ned_to_enu() -> UnitQuaternion<f64> {
    let matrix = Matrix3::new(0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0);
    UnitQuaternion::from_matrix(&matrix)
}

/// The rotation from north, east, down to north, west, up, which an iPhone's quaternions refer to.
fn ned_to_nwu() -> UnitQuaternion<f64> {
    let matrix = Matrix3::from_diagonal(&Vector3::new(1.0, -1.0, -1.0));
    UnitQuaternion::from_matrix(&matrix)
}

/// The rotation from the phone's axes to north, east, down on the ground below, at `time` in
/// microseconds of the simulated run.
fn phone_to_ned(time: i64) -> UnitQuaternion<f64> {
    let truth = motion().truth(Micros(time.unsigned_abs()));
    let ned_to_ecef = Geodetic::from_ecef(&truth.position).unwrap().ned_to_ecef();
    ned_to_ecef.raw().inverse() * truth.attitude.raw() * mount().inverse()
}

/// A CSV file: its columns and, for each row, the cells in the same order.
#[derive(Clone, Debug)]
struct Table {
    columns: Vec<&'static str>,
    rows: Vec<Vec<String>>,
}

impl Table {
    fn column(&self, name: &str) -> usize {
        self.columns.iter().position(|column| *column == name).unwrap()
    }

    fn set(&mut self, row: usize, column: &str, value: &(impl ToString + ?Sized)) {
        let column = self.column(column);
        self.rows[row][column] = value.to_string();
    }

    fn number(&self, row: usize, column: &str) -> f64 {
        self.rows[row][self.column(column)].parse().unwrap()
    }

    /// The time of a row, in microseconds of the simulated run.
    fn time(row: &[String]) -> i64 {
        row[0].parse::<i64>().unwrap().saturating_sub(EPOCH).div_euclid(1000)
    }

    /// Removes the rows after `from` and before `to`, in seconds of the simulated run.
    fn cut(&mut self, from: f64, to: f64) {
        self.rows.retain(|row| {
            let time = Self::time(row) as f64 / 1e6;
            time <= from || time >= to
        });
    }

    /// The row whose time is `seconds` of the simulated run.
    fn row_at(&self, seconds: f64) -> usize {
        self.rows
            .iter()
            .position(|row| (Self::time(row) as f64 / 1e6 - seconds).abs() < 1e-9)
            .unwrap()
    }

    /// Changes the sign of the x, y and z of the rows from `from`, in seconds of the simulated run.
    fn negate_from(&mut self, from: f64) {
        for row in 0..self.rows.len() {
            if Self::time(&self.rows[row]) as f64 / 1e6 >= from {
                for axis in ["x", "y", "z"] {
                    self.set(row, axis, &-self.number(row, axis));
                }
            }
        }
    }

    /// The same table with its columns in the order of `columns`. A new column holds `-1000`.
    fn reordered(&self, columns: &[&'static str]) -> Self {
        let cell = |row: &Vec<String>, name: &str| {
            let index = self.columns.iter().position(|column| *column == name);
            index.map_or_else(|| "-1000".to_owned(), |index| row[index].clone())
        };
        Self {
            columns: columns.to_vec(),
            rows: self
                .rows
                .iter()
                .map(|row| columns.iter().map(|name| cell(row, name)).collect())
                .collect(),
        }
    }

    fn text(&self) -> String {
        let mut text = self.columns.join(",");
        text.push('\n');
        for row in &self.rows {
            writeln!(text, "{}", row.join(",")).unwrap();
        }
        text
    }
}

/// What the app writes for one recording. `None` is a file that the phone does not have.
#[derive(Clone, Debug)]
struct Recording {
    /// The text of `Metadata.csv`.
    metadata: String,
    gyroscope: Table,
    total: Option<Table>,
    accelerometer: Option<Table>,
    gravity: Option<Table>,
    orientation: Table,
    location: Table,
    location_gps: Option<Table>,
    barometer: Option<Table>,
    magnetometer: Option<Table>,
}

/// The stamp of `time`, which is in microseconds of the simulated run.
fn stamp(time: i64) -> i64 {
    EPOCH.saturating_add(time.saturating_mul(1000))
}

/// The cells `time` and `seconds_elapsed`, then `numbers`. `f64` prints with enough digits to read
/// back the same.
fn cells(time: i64, numbers: &[f64]) -> Vec<String> {
    let mut cells = vec![stamp(time).to_string(), (time as f64 / 1e6).to_string()];
    cells.extend(numbers.iter().map(ToString::to_string));
    cells
}

fn vector_table() -> Table {
    Table {
        columns: vec!["time", "seconds_elapsed", "z", "y", "x"],
        rows: Vec::new(),
    }
}

fn push_vector(table: &mut Table, time: i64, vector: &Vector3<f64>) {
    table.rows.push(cells(time, &[vector.z, vector.y, vector.x]));
}

const ORIENTATION: [&str; 9] = [
    "time",
    "seconds_elapsed",
    "qz",
    "qy",
    "qx",
    "qw",
    "roll",
    "pitch",
    "yaw",
];
const LOCATION: [&str; 11] = [
    "time",
    "seconds_elapsed",
    "bearingAccuracy",
    "speedAccuracy",
    "verticalAccuracy",
    "horizontalAccuracy",
    "speed",
    "bearing",
    "altitude",
    "longitude",
    "latitude",
];

/// The `Metadata.csv` of app version `version`, as versions since 1.29 write it.
fn metadata(platform: &str, version: &str, standardisation: &str) -> String {
    format!(
        "version,device name,recording epoch time,platform,appVersion,sensors,sampleRateMs,standardisation\n\
         3,A phone,1700000000123,{platform},{version},Accelerometer|Gyroscope,10|10,{standardisation}\n"
    )
}

/// The rows of `Orientation.csv`: `ned_to_world` is the rotation to the axes that the platform's
/// quaternions refer to. The orientation has its own stamps, and starts before the gyro.
fn orientation(ned_to_world: UnitQuaternion<f64>) -> Table {
    let row = |time| {
        let q = ned_to_world * phone_to_ned(time);
        // The app writes NaN for a pitch of 90 degrees. Nothing needs it.
        let pitch = if time == 3_000 { f64::NAN } else { 0.0 };
        cells(time, &[q.k, q.j, q.i, q.w, 0.0, pitch, 0.0])
    };
    Table {
        columns: ORIENTATION.to_vec(),
        rows: (3_000..RUN).step_by(10_000).map(row).collect(),
    }
}

/// The row of `Location.csv` for `fix`.
fn location_cells(time: i64, fix: &GnssFix) -> Vec<String> {
    let place = Geodetic::from_ecef(&fix.position).unwrap();
    let FixVelocity::Full { velocity, .. } = fix.velocity else {
        panic!("the simulated receiver reports every component of the velocity");
    };
    let along_ned = (place.ned_to_ecef().inverse() * velocity).get::<velocity::meter_per_second>();
    let (north, east) = (along_ned.x, along_ned.y);
    let numbers = [
        5.0,
        0.1,
        3.0,
        1.5,
        north.hypot(east),
        east.atan2(north).to_degrees().rem_euclid(360.0),
        place.height().get::<length::meter>(),
        place.longitude().get::<angle::degree>(),
        place.latitude().get::<angle::degree>(),
    ];
    cells(time, &numbers)
}

/// 120 s of a phone in a vehicle, as an Android phone records it, with the files that only an
/// iPhone needs as well.
///
/// The simulated IMU runs at 200 Hz. Each reading is the mean over the 10 ms around its stamp. The
/// gyro stamps are 10, 20, ... ms, and the accelerometer's are 5, 15, ... ms.
fn simulate(errors: ImuErrors) -> Recording {
    let receiver = GnssErrors {
        sky: None,
        position_ned: [1.5, 1.5, 3.0].map(Length::new::<length::meter>),
        velocity_ned: [0.1, 0.1, 0.1].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(1_000_000),
        first_at: Micros(1_000_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    };
    let (interval, duration) = (Micros(5_000), Micros(RUN.unsigned_abs()));
    let mut sensors =
        SimulatedSensors::new(motion(), errors, interval, Some(receiver), duration, Seed::single(11)).unwrap();

    let mut recording = Recording {
        // This version did not have the setting yet.
        metadata: "version,platform,appVersion\n3,android,1.18.0\n".to_owned(),
        gyroscope: vector_table(),
        total: None,
        accelerometer: None,
        gravity: None,
        orientation: orientation(ned_to_enu()),
        location: Table {
            columns: LOCATION.to_vec(),
            rows: Vec::new(),
        },
        location_gps: None,
        barometer: None,
        magnetometer: None,
    };
    let (mut total, mut accelerometer, mut gravity) = (vector_table(), vector_table(), vector_table());
    let mut before: Option<(i64, ImuIncrement)> = None;
    while let Ok(Some(event)) = sensors.next() {
        let time = i64::try_from(event.measured_at.0).unwrap();
        match event.sample {
            SensorSample::Imu(increment) => {
                if let Some((middle, first)) = before {
                    if middle % SAMPLE == 0 {
                        let rate = mount() * (first.angle + increment.angle).get::<angle::radian>() / 0.01;
                        push_vector(&mut recording.gyroscope, middle, &rate);
                    } else {
                        let force =
                            mount() * (first.velocity + increment.velocity).get::<velocity::meter_per_second>() / 0.01;
                        // What the phone takes for gravity, pointing up as the app reports it.
                        let up = phone_to_ned(middle).inverse() * Vector3::new(0.0, 0.0, -9.806_65);
                        push_vector(&mut total, middle, &force);
                        push_vector(&mut accelerometer, middle, &(force - up));
                        push_vector(&mut gravity, middle, &up);
                    }
                }
                before = Some((time, increment));
            }
            SensorSample::Gnss(fix) => recording.location.rows.push(location_cells(time, &fix)),
            _ => panic!("the simulated sensors have no gaps"),
        }
    }
    recording.total = Some(total);
    recording.accelerometer = Some(accelerometer);
    recording.gravity = Some(gravity);
    recording
}

/// The recording of an Android phone, for a test to change.
fn android() -> Recording {
    static RECORDING: OnceLock<Recording> = OnceLock::new();
    let errors = ImuErrors {
        accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_turn_on: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        ..ImuErrors::bmi088().with_vibration(3.0)
    };
    RECORDING.get_or_init(|| simulate(errors)).clone()
}

/// The same run as an iPhone records it: no `TotalAcceleration.csv`, quaternions that refer to other
/// axes, and other column orders.
fn iphone() -> Recording {
    let mut recording = android();
    recording.metadata = metadata("ios", "1.44", "true");
    recording.total = None;
    recording.orientation = orientation(ned_to_nwu());
    in_iphone_order(recording)
}

/// `recording` with the columns of its orientation and fixes in the order of an iPhone's files.
fn in_iphone_order(mut recording: Recording) -> Recording {
    recording.orientation = recording.orientation.reordered(&[
        "time",
        "seconds_elapsed",
        "yaw",
        "qx",
        "qz",
        "roll",
        "qw",
        "qy",
        "pitch",
    ]);
    recording.location = recording.location.reordered(&[
        "time",
        "seconds_elapsed",
        "altitude",
        "speedAccuracy",
        "bearingAccuracy",
        "latitude",
        "altitudeAboveMeanSeaLevel",
        "bearing",
        "horizontalAccuracy",
        "verticalAccuracy",
        "longitude",
        "speed",
    ]);
    recording
}

/// How much higher than it is the barometer puts the phone, in metres, as it does in a high.
const BARO_BIAS: f64 = 80.0;
/// The field of the iron in the vehicle along the phone's axes, in microteslas.
const IRON: [f64; 3] = [60.0, -40.0, 30.0];
/// The day of [`EPOCH`].
const DAY: Date = Date {
    year: 2023,
    month: 11,
    day: 14,
};

/// The recording of an Android phone that has a barometer, with a sample every 25 ms, and a magnetometer, with one every
/// 20 ms. Both start before the gyro and have stamps of their own.
fn with_aiding() -> Recording {
    let field = earth_magnetic_field(&motion().truth(Micros(0)).position, DAY).unwrap();
    let field = field.get::<magnetic_flux_density::microtesla>();
    let mut magnetometer = vector_table();
    for time in (4_000..RUN).step_by(20_000) {
        let read = phone_to_ned(time).inverse() * field + Vector3::from(IRON);
        push_vector(&mut magnetometer, time, &read);
    }
    let pressure = |time: i64| {
        let truth = motion().truth(Micros(time.unsigned_abs()));
        let height = Geodetic::from_ecef(&truth.position).unwrap().height() + Length::new::<length::meter>(BARO_BIAS);
        let pressure = standard_atmosphere(height).unwrap().pressure;
        cells(time, &[0.0, pressure.get::<pressure::hectopascal>()])
    };
    Recording {
        barometer: Some(Table {
            columns: vec!["time", "seconds_elapsed", "relativeAltitude", "pressure"],
            rows: (2_000..RUN).step_by(25_000).map(pressure).collect(),
        }),
        magnetometer: Some(magnetometer),
        ..android()
    }
}

/// An empty folder for one test. Each needs its own name.
fn empty_folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("sensor_logger").join(name);
    if folder.exists() {
        fs::remove_dir_all(&folder).unwrap();
    }
    fs::create_dir_all(&folder).unwrap();
    folder
}

/// Writes `recording` to the folder `recording` inside the test's own folder.
fn write_folder(name: &str, recording: &Recording) -> PathBuf {
    let folder = empty_folder(name).join("recording");
    fs::create_dir(&folder).unwrap();
    let write = |file: &str, table: Option<&Table>| {
        if let Some(table) = table {
            fs::write(folder.join(file), table.text()).unwrap();
        }
    };
    fs::write(folder.join("Metadata.csv"), &recording.metadata).unwrap();
    write("Gyroscope.csv", Some(&recording.gyroscope));
    write("TotalAcceleration.csv", recording.total.as_ref());
    write("Accelerometer.csv", recording.accelerometer.as_ref());
    write("Gravity.csv", recording.gravity.as_ref());
    write("Orientation.csv", Some(&recording.orientation));
    write("Location.csv", Some(&recording.location));
    write("LocationGps.csv", recording.location_gps.as_ref());
    write("Barometer.csv", recording.barometer.as_ref());
    write("Magnetometer.csv", recording.magnetometer.as_ref());
    folder
}

/// Imports a folder into a log beside it.
fn import_folder(folder: &Path) -> Result<ImportSummary, ImportError> {
    import_folder_with(folder, SensorLoggerOptions::default())
}

fn import_folder_with(folder: &Path, options: SensorLoggerOptions) -> Result<ImportSummary, ImportError> {
    let mut writer = LogWriter::create(&folder.with_extension("mcap")).unwrap();
    let summary = import::sensor_logger(folder, options, &mut writer);
    writer.finish().unwrap();
    summary
}

/// A run read back from a log.
struct Run {
    start: StartState,
    events: Vec<SensorEvent>,
}

impl Run {
    fn increments(&self) -> Vec<(Micros, ImuIncrement)> {
        let increment = |event: &SensorEvent| match event.sample {
            SensorSample::Imu(increment) => Some((event.measured_at, increment)),
            _ => None,
        };
        self.events.iter().filter_map(increment).collect()
    }

    fn fixes(&self) -> Vec<(Micros, GnssFix)> {
        let fix = |event: &SensorEvent| match event.sample {
            SensorSample::Gnss(fix) => Some((event.measured_at, fix)),
            _ => None,
        };
        self.events.iter().filter_map(fix).collect()
    }

    fn pressures(&self) -> Vec<(Micros, BaroSample)> {
        let pressure = |event: &SensorEvent| match event.sample {
            SensorSample::Baro(sample) => Some((event.measured_at, sample)),
            _ => None,
        };
        self.events.iter().filter_map(pressure).collect()
    }

    fn fields(&self) -> Vec<(Micros, MagSample)> {
        let field = |event: &SensorEvent| match event.sample {
            SensorSample::Mag(sample) => Some((event.measured_at, sample)),
            _ => None,
        };
        self.events.iter().filter_map(field).collect()
    }

    /// The start and the end of each gap.
    fn gaps(&self) -> Vec<(u64, u64)> {
        let gap = |event: &SensorEvent| match event.sample {
            SensorSample::ImuGap { until } => Some((event.measured_at.0, until.0)),
            _ => None,
        };
        self.events.iter().filter_map(gap).collect()
    }
}

fn read_runs(log: &Path) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for record in LogReader::open(log).unwrap() {
        match record.unwrap().item {
            LogItem::Start(start) => runs.push(Run {
                start,
                events: Vec::new(),
            }),
            LogItem::Event(event) => runs.last_mut().unwrap().events.push(event),
            other => panic!("an import writes no {other:?}"),
        }
    }
    runs
}

/// Writes, imports and reads back a recording that can be imported.
fn import(name: &str, recording: &Recording) -> (ImportSummary, Vec<Run>) {
    import_with(name, recording, SensorLoggerOptions::default())
}

/// [`import`] with other options than the default ones.
fn import_with(name: &str, recording: &Recording, options: SensorLoggerOptions) -> (ImportSummary, Vec<Run>) {
    let folder = write_folder(name, recording);
    let summary = import_folder_with(&folder, options).unwrap();
    let runs = read_runs(&folder.with_extension("mcap"));
    // Every run must be one that an INS takes from its start to its end.
    for run in &runs {
        replay(run);
    }
    assert_eq!(summary.segments, runs.len());
    let count = |of: fn(&Run) -> usize| runs.iter().map(of).sum::<usize>();
    assert_eq!(summary.imu_samples, count(|run| run.increments().len()));
    assert_eq!(summary.fixes, count(|run| run.fixes().len()));
    assert_eq!(summary.gaps, count(|run| run.gaps().len()));
    assert_eq!(summary.baro_samples, count(|run| run.pressures().len()));
    assert_eq!(summary.mag_samples, count(|run| run.fields().len()));
    (summary, runs)
}

/// The message of a recording that cannot be imported.
fn import_error(name: &str, recording: &Recording) -> String {
    import_folder(&write_folder(name, recording)).unwrap_err().to_string()
}

type EkfIns = Ins<Ekf<NavState15<f64>>, f64, 0, 15>;

/// Runs an EKF over a run. Every event must be taken without an error.
fn replay(run: &Run) -> EkfIns {
    let start = &run.start;
    let noise = InsNoise {
        accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.05),
        gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-3),
        accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
        gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-5),
        baro_bias: BaroBiasWalk::from_si(0.0),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::LIGHT_TURBULENCE,
        blocks: strapdown::BlockNoise::DEFAULT,
    };
    let filter: Ekf<NavState15<f64>> = Ekf::new(start.mean(), Dense::new(start.covariance().unwrap()).unwrap())
        .unwrap()
        .with_covariance_reset(true);
    let mut ins = Ins::new(filter, start.time, InsConfig::new(noise)).unwrap();
    for event in &run.events {
        ins.handle(event, &mut |_| ()).unwrap();
    }
    ins
}

/// The time in the log of `seconds` of the simulated run.
fn log_time(seconds: f64) -> u64 {
    Micros::from_seconds(seconds)
        .unwrap()
        .0
        .abs_diff(FIRST_GYRO.unsigned_abs())
}

/// The largest difference between the increments of two runs, which must have the same times.
fn largest_difference(first: &Run, second: &Run) -> f64 {
    let (first, second) = (first.increments(), second.increments());
    assert_eq!(first.len(), second.len());
    first.iter().zip(&second).fold(0.0, |largest, ((time, a), (at, b))| {
        assert_eq!((time, a.interval), (at, b.interval));
        let angle = (a.angle - b.angle).norm().get::<angle::radian>();
        let velocity = (a.velocity - b.velocity).norm().get::<velocity::meter_per_second>();
        let difference = angle.max(velocity);
        largest.max(difference)
    })
}

/// The rotation from the axes of the ground at the start of `run` to those of the Earth.
fn ned_at_start(run: &Run) -> UnitQuaternion<f64> {
    *Geodetic::from_ecef(&run.start.position).unwrap().ned_to_ecef().raw()
}

/// Checks that `run` starts with the phone's orientation and without a vertical speed, which a phone
/// does not report, and that an EKF which replays it ends near the truth.
fn check_start_and_end(run: &Run) {
    let vertical = (ned_at_start(run).inverse() * run.start.velocity.si()).z;
    assert!(vertical.abs() < 1e-9, "{vertical}");
    let truth = motion().truth(Micros(1_000_000));
    // The nearest orientation is 3 ms away.
    let phone_to_ecef = truth.attitude.raw() * mount().inverse();
    let start_error = run.start.attitude.raw().angle_to(&phone_to_ecef);
    assert!(start_error < 0.005, "{start_error}");

    let ins = replay(run);
    let solution = ins.solution();
    let end = Micros(solution.time.0.saturating_add(FIRST_GYRO.unsigned_abs()));
    let truth = motion().truth(end);
    let phone_to_ecef = truth.attitude.raw() * mount().inverse();
    let position_error = (solution.position - truth.position).norm().get::<length::meter>();
    let velocity_error = (solution.velocity - truth.velocity)
        .norm()
        .get::<velocity::meter_per_second>();
    let attitude_error = solution.attitude.raw().angle_to(&phone_to_ecef);
    println!("at the end: {position_error:.2} m, {velocity_error:.3} m/s, {attitude_error:.4} rad");
    assert!(position_error < 5.0);
    assert!(velocity_error < 0.5);
    assert!(attitude_error < 0.05);
}

#[test]
fn an_android_folder_imports() {
    let (summary, runs) = import("android", &android());
    // The accelerometer starts before the gyro, and the run starts at the gyro stamp of the first
    // fix, 1 s into the simulated run.
    let expected = ImportSummary {
        imu_samples: GYRO_SAMPLES - 100,
        fixes: FIXES - 1 - 1,
        segments: 1,
        // The last fix comes at 120 s, after the last gyro stamp.
        dropped_fixes: 1,
        ..ImportSummary::default()
    };
    assert_eq!(summary, expected);

    let run = &runs[0];
    let truth = motion().truth(Micros(1_000_000));
    assert_eq!(run.start.time, Micros(log_time(1.0)));
    assert!((run.start.position - truth.position).norm().get::<length::meter>() < 8.0);
    let velocity_error = run.start.velocity - truth.velocity;
    assert!(velocity_error.norm().get::<velocity::meter_per_second>() < 0.5);
    check_start_and_end(run);
}

/// Each increment is the integral of what the sensors read, with the accelerometer interpolated to
/// the gyro stamps. Without sensor errors, only what lies between the samples is left.
#[test]
fn increments_match_the_true_motion() {
    let (_, runs) = import("increments", &simulate(ImuErrors::perfect()));
    let to_vehicle = mount().inverse();
    let mut errors = Vector2::zeros();
    let increments = runs[0].increments();
    for (end, increment) in &increments {
        let end = Micros(end.0 + FIRST_GYRO.unsigned_abs());
        let ideal = motion().increment(Micros(end.0 - 10_000), end);
        errors.x += (to_vehicle * increment.angle.si() - ideal.angle.si()).norm_squared();
        errors.y += (to_vehicle * increment.velocity.si() - ideal.velocity.si()).norm_squared();
    }
    let rms = (errors / increments.len() as f64).map(f64::sqrt);
    println!("RMS error of an increment: {:.2e} rad, {:.2e} m/s", rms.x, rms.y);
    // The roll rate changes by 5.3 rad/s^2 RMS, so a lag of 5 ms, half a sample, would give 2.7e-4
    // rad. The force changes by 5 m/s^3 RMS, which would give 2.5e-4 m/s.
    assert!(rms.x < 3e-5, "{}", rms.x);
    assert!(rms.y < 3e-5, "{}", rms.y);
}

#[test]
fn an_iphone_folder_imports() {
    let (expected, android) = import("iphone_reference", &android());
    let (summary, iphone) = import("iphone", &iphone());
    assert_eq!(summary, expected);
    assert!(largest_difference(&android[0], &iphone[0]) < 1e-9);
    check_start_and_end(&iphone[0]);
}

/// Without the platform, nothing says which axes the quaternions refer to.
#[test]
fn a_recording_from_an_unknown_platform_is_an_error() {
    let folder = write_folder("no_metadata", &android());
    fs::remove_file(folder.join("Metadata.csv")).unwrap();
    let message = import_folder(&folder).unwrap_err().to_string();
    assert!(message.contains("Metadata.csv"), "{message}");

    for (name, text, reason) in [
        ("no_bytes", String::new(), "`platform`"),
        ("no_platform", "version,appVersion\n3,1.18.0\n".to_owned(), "`platform`"),
        ("no_row", "version,platform,appVersion\n".to_owned(), "no rows"),
        ("blank_platform", metadata("", "1.44", "true"), "``"),
        ("other_platform", metadata("windows", "1.44", "true"), "`windows`"),
        ("cut_metadata", "version,appVersion,platform\n3,1.18.0".to_owned(), "``"),
    ] {
        let mut recording = android();
        recording.metadata = text;
        let message = import_error(&format!("metadata_{name}"), &recording);
        assert!(
            message.contains("Metadata.csv") && message.contains(reason),
            "{message}"
        );
    }
}

/// From version 1.51 on, the app changes an iPhone's quaternions if it standardises them.
#[test]
fn iphone_quaternions_that_the_app_changed_are_refused() {
    let with = |text: String| {
        let mut recording = iphone();
        recording.metadata = text;
        recording
    };
    let without_the_setting = |version| format!("platform,appVersion\nios,{version}\n");
    for (index, text) in [
        metadata("ios", "1.51", "true"),
        metadata("ios", "1.51.0", "true"),
        metadata("ios", "1.100", "true"),
        metadata("ios", "2.0", "true"),
        metadata("ios", "", "true"),
        metadata("ios", "1.x", "true"),
        // It is not known to be off.
        metadata("ios", "1.51", ""),
        without_the_setting("1.51"),
        "platform,standardisation\nios,true\n".to_owned(),
    ]
    .into_iter()
    .enumerate()
    {
        let message = import_error(&format!("changed_{index}"), &with(text.clone()));
        assert!(
            message.contains("Metadata.csv") && message.contains("1.51"),
            "{text}{message}"
        );
    }
    for (index, text) in [
        metadata("ios", "1.50.9", "true"),
        metadata("ios", "1.9", "true"),
        metadata("ios", "1.43.3", "false"),
        metadata("ios", "1.51", "false"),
        metadata("ios", "1.x", "false"),
        without_the_setting("1.18.0"),
    ]
    .into_iter()
    .enumerate()
    {
        let (_, runs) = import(&format!("unchanged_{index}"), &with(text));
        check_start_and_end(&runs[0]);
    }
    let mut recording = android();
    recording.metadata = metadata("android", "1.51", "true");
    let (_, runs) = import("standardised_android", &recording);
    check_start_and_end(&runs[0]);
}

/// The iPhone's columns come in another order, and it adds the height above mean sea level.
#[test]
fn columns_are_found_by_name() {
    let mut reordered = in_iphone_order(android());
    let gyroscope = &mut reordered.gyroscope;
    *gyroscope = gyroscope.reordered(&["y", "x", "seconds_elapsed", "time", "z"]);
    let (first, second) = (
        write_folder("order_android", &android()),
        write_folder("order_iphone", &reordered),
    );
    assert_eq!(import_folder(&first).unwrap(), import_folder(&second).unwrap());
    let bytes = |folder: &Path| fs::read(folder.with_extension("mcap")).unwrap();
    assert!(bytes(&first) == bytes(&second));
}

#[test]
fn reversed_gravity_is_corrected() {
    let (_, expected) = import("sign_reference", &android());
    let mut reversed = android();
    reversed.total.as_mut().unwrap().negate_from(0.0);
    let (summary, runs) = import("sign_android", &reversed);
    assert!(summary.force_sign_flipped);
    assert!(largest_difference(&runs[0], &expected[0]) < 1e-12);

    let mut reversed = iphone();
    reversed.accelerometer.as_mut().unwrap().negate_from(0.0);
    reversed.gravity.as_mut().unwrap().negate_from(0.0);
    let (summary, runs) = import("sign_iphone", &reversed);
    assert!(summary.force_sign_flipped);
    assert!(largest_difference(&runs[0], &expected[0]) < 1e-9);
}

/// The sign comes from the first 400 samples of the recording, and holds for all of it.
#[test]
fn the_sign_is_checked_once() {
    let mut recording = android();
    recording.gyroscope.cut(50.0, 70.0);
    recording.total.as_mut().unwrap().negate_from(60.0);
    let folder = write_folder("sign_once", &recording);
    let summary = import_folder(&folder).unwrap();
    assert_eq!((summary.segments, summary.force_sign_flipped), (2, false));
    let runs = read_runs(&folder.with_extension("mcap"));
    let force = |run: &Run| {
        let (_, increment) = run.increments()[0];
        let force = run.start.attitude * increment.velocity / increment.interval.as_time();
        force.si().dot(run.start.position.si()) / run.start.position.si().norm()
    };
    assert!(force(&runs[0]) > 5.0 && force(&runs[1]) < -5.0);
}

/// The first 400 samples end at 4 s. Fewer or more would give the other sign here.
#[test]
fn the_sign_comes_from_the_first_400_samples() {
    let mut recording = android();
    let total = recording.total.as_mut().unwrap();
    // Reversed up to 0.5 s and from 4.1 s.
    for from in [0.0, 0.5, 4.1] {
        total.negate_from(from);
    }
    let summary = import_folder(&write_folder("sign_400", &recording)).unwrap();
    assert!(!summary.force_sign_flipped);
}

#[test]
fn less_than_half_of_gravity_is_an_error() {
    let scaled = |by: f64| {
        let mut recording = android();
        let total = recording.total.as_mut().unwrap();
        for row in 0..total.rows.len() {
            for axis in ["x", "y", "z"] {
                total.set(row, axis, &(total.number(row, axis) * by));
            }
        }
        recording
    };
    let message = import_error("weightless", &scaled(0.48));
    assert!(
        message.contains("TotalAcceleration.csv") && message.contains("gravity"),
        "{message}"
    );
    assert!(import_folder(&write_folder("light", &scaled(0.52))).is_ok());
}

#[test]
fn negative_speed_or_bearing_is_missing() {
    let mut recording = android();
    for (seconds, column, value) in [
        (10.0, "speed", "-1"),
        (20.0, "bearing", "-1.0"),
        (30.0, "speed", ""),
        (40.0, "bearing", "NaN"),
    ] {
        let row = recording.location.row_at(seconds);
        recording.location.set(row, column, value);
    }
    let (summary, runs) = import("no_velocity", &recording);
    let (reference, expected) = import("no_velocity_reference", &android());
    assert_eq!(summary, reference);
    let without: Vec<_> = [10.0, 20.0, 30.0, 40.0].map(log_time).to_vec();
    for ((time, fix), (_, whole)) in runs[0].fixes().iter().zip(expected[0].fixes()) {
        assert_eq!(fix.position, whole.position);
        assert_eq!(fix.position_covariance, whole.position_covariance);
        if without.contains(&time.0) {
            assert_eq!(fix.velocity, FixVelocity::None);
        } else {
            assert_eq!(fix.velocity, whole.velocity);
        }
    }
}

#[test]
fn a_fix_has_the_reported_accuracies() {
    let mut recording = android();
    let location = &mut recording.location;
    let columns = ["horizontalAccuracy", "verticalAccuracy", "speedAccuracy"];
    let mut set = |seconds, values: [&str; 3]| {
        let row = location.row_at(seconds);
        location.set(row, "speed", "10");
        location.set(row, "bearing", "120");
        for (column, value) in columns.iter().zip(values) {
            location.set(row, column, value);
        }
    };
    set(10.0, ["4", "6", "0.5"]);
    set(20.0, ["NaN", "-1", ""]);
    set(30.0, ["", "NaN", "inf"]);
    // Android writes 0 where it has none.
    set(40.0, ["0", "0", "0"]);
    set(50.0, ["1e-9", "1e-9", "1e-9"]);
    let (_, runs) = import("accuracies", &recording);
    let fixes = runs[0].fixes();
    for (seconds, [horizontal, vertical, speed]) in [
        (10.0, [4.0, 6.0, 0.5]),
        (20.0, [15.0, 1000.0, 100.0]),
        (30.0, [15.0, 1000.0, 100.0]),
        (40.0, [15.0, 1000.0, 100.0]),
        (50.0, [1e-3, 1e-3, 0.1]),
    ] {
        let time = Micros(log_time(seconds));
        let (_, fix) = fixes.iter().find(|(at, _)| *at == time).unwrap();
        let variances = Vector3::new(horizontal, horizontal, vertical).map(|sigma: f64| sigma * sigma);
        let expected = Matrix3::from_diagonal(&variances);
        assert!((fix.position_covariance.si() - expected).amax() < 1e-9 * expected.amax());
        // Only the negative accuracy says that the height is invalid.
        assert_eq!(fix.has_height, time != Micros(log_time(20.0)));
        let FixVelocity::Ground {
            north,
            east,
            covariance,
        } = fix.velocity
        else {
            panic!("no velocity at {seconds} s");
        };
        let north_east = Vector2::new(north, east).map(|speed| speed.get::<velocity::meter_per_second>());
        assert!((north_east - Vector2::new(-5.0, 75.0_f64.sqrt())).norm() < 1e-12);
        let expected = Matrix2::from_diagonal_element(speed * speed);
        assert!((covariance.si() - expected).amax() < 1e-9 * expected.amax());
    }
}

/// An iPhone writes an altitude of 0 with a good accuracy for a fix from a car's receiver, which has none.
#[test]
fn an_iphones_altitude_of_zero_is_no_height() {
    let has_height = |name: &str, mut recording: Recording| {
        for (row, altitude) in [(10, "0"), (11, "0.0"), (12, "0.5")] {
            recording.location.set(row, "altitude", altitude);
            recording.location.set(row, "verticalAccuracy", "9.5");
        }
        let (_, runs) = import(name, &recording);
        let fixes = runs[0].fixes();
        [11.0, 12.0, 13.0].map(|seconds| {
            let time = Micros(log_time(seconds));
            let (_, fix) = fixes.iter().find(|(at, _)| *at == time).unwrap();
            assert!(fix.has_height || fix.position_covariance.si().m33.sqrt() > 999.0);
            fix.has_height
        })
    };
    assert_eq!(has_height("altitude_iphone", iphone()), [false, false, true]);
    assert_eq!(has_height("altitude_android", android()), [true; 3]);
}

/// An iPhone writes a negative accuracy when the value itself is invalid.
#[test]
fn a_negative_accuracy_marks_an_invalid_value() {
    let mut recording = android();
    let location = &mut recording.location;
    // A place that is far away would show if it were used.
    for (row, column, value) in [
        (0, "latitude", "0"),
        (0, "longitude", "0"),
        (0, "horizontalAccuracy", "-1"),
        (1, "speedAccuracy", "-1"),
        (20, "horizontalAccuracy", "-0.5"),
        (30, "speedAccuracy", "-1"),
    ] {
        location.set(row, column, value);
    }
    let (summary, runs) = import("invalid", &recording);
    // The fix at 1 s has no position and the one at 2 s no velocity, so the run starts at 3 s.
    assert_eq!(runs[0].start.time, Micros(log_time(3.0)));
    let truth = motion().truth(Micros(3_000_000));
    assert!((runs[0].start.position - truth.position).norm().get::<length::meter>() < 8.0);
    // Those two, the one at 21 s and the one after the last gyro stamp.
    assert_eq!(summary.dropped_fixes, 4);
    assert_eq!(summary.fixes, FIXES - 4 - 1);
    for (time, fix) in runs[0].fixes() {
        assert_ne!(time, Micros(log_time(21.0)));
        assert_eq!(fix.velocity == FixVelocity::None, time == Micros(log_time(31.0)));
    }
}

/// One number stands for the position's uncertainty in every direction, the height included.
#[test]
fn the_start_has_the_stated_uncertainty() {
    let sigmas = |name: &str, horizontal: &str, vertical: &str| {
        let mut recording = android();
        recording.location.set(0, "horizontalAccuracy", horizontal);
        recording.location.set(0, "verticalAccuracy", vertical);
        import(name, &recording).1[0].start.sigmas
    };
    for (name, horizontal, vertical, expected) in [
        ("sigmas_vertical", "7.5", "20", 20.0),
        ("sigmas_no_vertical", "7.5", "", 1000.0),
        ("sigmas_bad_vertical", "7.5", "-1", 1000.0),
        ("sigmas_no_horizontal", "", "3", 15.0),
    ] {
        let sigma = sigmas(name, horizontal, vertical).position.get::<length::meter>();
        assert!((sigma - expected).abs() < 1e-9, "{name}: {sigma}");
    }
    let sigmas = sigmas("sigmas_horizontal", "7.5", "3");
    assert!((sigmas.position.get::<length::meter>() - 7.5).abs() < 1e-12);
    let expected = StartSigmas {
        position: sigmas.position,
        velocity: Velocity::new::<velocity::meter_per_second>(1.0),
        tilt: Angle::new::<angle::radian>(0.3),
        heading: Angle::new::<angle::radian>(1.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.1),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(3.2e-3),
        baro_bias: Length::default(),
        mag_bias: MagneticFluxDensity::default(),
    };
    assert_eq!(sigmas, expected);
}

#[test]
fn the_gps_only_file_is_preferred() {
    let mut recording = android();
    let mut gps = recording.location.clone();
    gps.rows.truncate(50);
    for row in 0..50 {
        gps.set(row, "horizontalAccuracy", "2.5");
    }
    recording.location_gps = Some(gps);
    let (summary, runs) = import("gps_only", &recording);
    assert_eq!((summary.fixes, summary.dropped_fixes), (49, 0));
    assert!((runs[0].fixes()[0].1.position_covariance.si()[(0, 0)] - 6.25).abs() < 1e-12);
}

/// Cuts a hole of `length` seconds that starts at 50 s of the simulated run in both sensors.
fn with_hole(length: f64) -> Recording {
    let mut recording = android();
    recording.gyroscope.cut(50.0, 50.0 + length);
    recording.total.as_mut().unwrap().cut(50.0, 50.0 + length);
    recording
}

#[test]
fn holes_become_gaps_and_long_ones_restart() {
    // The accelerometer's stamps lie between the gyro's, so its last sample before the hole is at
    // 49.995 s and its first after a hole of 0.8 s is at 50.805 s.
    let (summary, runs) = import("hole_short", &with_hole(0.8));
    assert_eq!((summary.gaps, summary.segments, summary.dropped_fixes), (1, 1, 1));
    assert_eq!(runs[0].gaps(), [(log_time(49.99), log_time(50.81))]);
    assert_eq!(summary.fixes, FIXES - 2);

    // 1.2 s: the fix at 51 s is inside. The one at 50 s is after the last sample. The next, at 52 s,
    // starts the second run.
    let (summary, runs) = import("hole_long", &with_hole(1.2));
    assert_eq!((summary.gaps, summary.segments), (0, 2));
    assert_eq!(summary.dropped_fixes, 1 + 2);
    assert_eq!(summary.fixes, FIXES - 3 - 2);
    assert_eq!(runs[0].events.last().unwrap().measured_at, Micros(log_time(49.99)));
    assert_eq!(runs[1].start.time, Micros(log_time(52.0)));

    // 20 s: the fixes from 50 to 70 s are inside. The gyro resumes at 70 s and the accelerometer
    // at 70.005 s.
    let (summary, runs) = import("hole_very_long", &with_hole(20.0));
    assert_eq!((summary.gaps, summary.segments), (0, 2));
    assert_eq!(summary.dropped_fixes, 1 + 21);
    assert_eq!(runs[1].start.time, Micros(log_time(71.0)));
}

/// A spacing of exactly 0.1 s is no hole, and one of exactly 1 s is still a gap.
#[test]
fn the_limits_of_a_hole_are_exact() {
    // The accelerometer has a sample at each gyro stamp, so that only the gyro has the holes.
    let together = || {
        let mut recording = android();
        let total = recording.total.as_mut().unwrap();
        for row in &mut total.rows {
            row[0] = (row[0].parse::<i64>().unwrap() + 5_000_000).to_string();
        }
        recording
    };
    let hole = |name: &str, end: f64| {
        let mut recording = together();
        recording.gyroscope.cut(50.0, end);
        let (summary, _) = import(name, &recording);
        (summary.gaps, summary.segments)
    };
    assert_eq!(hole("limit_sample", 50.1), (0, 1));
    assert_eq!(hole("limit_gap", 50.11), (1, 1));
    assert_eq!(hole("limit_long_gap", 51.0), (1, 1));
    assert_eq!(hole("limit_restart", 51.01), (0, 2));

    // The accelerometer's samples at both ends of its hole are at gyro stamps, and count.
    let mut recording = together();
    recording.total.as_mut().unwrap().cut(50.0, 50.6);
    let (_, runs) = import("limit_edges", &recording);
    assert_eq!(runs[0].gaps(), [(log_time(50.0), log_time(50.6))]);
}

#[test]
fn a_hole_in_the_accelerometer_alone_is_a_hole() {
    let mut recording = android();
    recording.total.as_mut().unwrap().cut(50.0, 50.6);
    let (summary, runs) = import("hole_force", &recording);
    assert_eq!((summary.gaps, summary.segments), (1, 1));
    // The gyro has every sample. The IMU is missing from the last one that the accelerometer covers
    // to the next that it covers.
    assert_eq!(runs[0].gaps(), [(log_time(49.99), log_time(50.61))]);

    recording.total.as_mut().unwrap().cut(80.0, 82.0);
    let (summary, runs) = import("hole_force_long", &recording);
    assert_eq!((summary.gaps, summary.segments), (1, 2));
    assert_eq!(runs[0].events.last().unwrap().measured_at, Micros(log_time(79.99)));
}

#[test]
fn a_hole_in_either_iphone_file_is_a_hole() {
    let mut recording = iphone();
    recording.accelerometer.as_mut().unwrap().cut(50.0, 50.6);
    recording.gravity.as_mut().unwrap().cut(50.3, 50.9);
    recording.gravity.as_mut().unwrap().cut(80.0, 82.0);
    let (summary, runs) = import("hole_iphone", &recording);
    assert_eq!((summary.gaps, summary.segments), (1, 2));
    // The two holes overlap, so they are one.
    assert_eq!(runs[0].gaps(), [(log_time(49.99), log_time(50.91))]);
}

#[test]
fn a_missing_or_empty_folder_names_the_file() {
    let folder = empty_folder("empty");
    let missing = folder.join("missing");
    for folder in [folder, missing] {
        let mut writer = LogWriter::create(&empty_folder("empty_log").join("log.mcap")).unwrap();
        let message = import::sensor_logger(&folder, SensorLoggerOptions::default(), &mut writer)
            .unwrap_err()
            .to_string();
        assert!(message.contains("Gyroscope.csv"), "{message}");
    }
}

#[test]
fn a_missing_sensor_is_named() {
    for file in ["Gyroscope.csv", "Metadata.csv", "Orientation.csv", "Location.csv"] {
        let folder = write_folder("no_sensor", &android());
        fs::remove_file(folder.join(file)).unwrap();
        let message = import_folder(&folder).unwrap_err().to_string();
        assert!(message.contains(file), "{message}");
    }
    for file in ["Accelerometer.csv", "Gravity.csv"] {
        let folder = write_folder("no_iphone_sensor", &iphone());
        fs::remove_file(folder.join(file)).unwrap();
        let message = import_folder(&folder).unwrap_err().to_string();
        assert!(message.contains(file), "{message}");
    }
}

#[test]
fn fixes_after_the_imu_stops_are_counted() {
    let mut recording = android();
    recording.gyroscope.cut(80.005, 200.0);
    recording.total.as_mut().unwrap().cut(80.005, 200.0);
    let (summary, _) = import("imu_stops", &recording);
    // The accelerometer's last sample is at 80.005 s, so the gyro's at 80 s is the last to count.
    assert_eq!(summary.dropped_fixes, 40);
    assert_eq!((summary.fixes, summary.segments), (79, 1));
}

#[test]
fn a_row_out_of_order_is_skipped() {
    let (reference, expected) = import("order_reference", &android());
    let mut recording = android();
    let gyroscope = &mut recording.gyroscope;
    // A row that repeats a stamp, and one from the past, each with numbers that would show.
    for (after, copied) in [(300, 300), (500, 450)] {
        let mut row = gyroscope.rows[copied].clone();
        row[2] = "1000".to_owned();
        gyroscope.rows.insert(after + 1, row);
    }
    let total = recording.total.as_mut().unwrap();
    let mut row = total.rows[600].clone();
    row[3] = "1000".to_owned();
    total.rows.insert(700, row);
    let (summary, runs) = import("out_of_order", &recording);
    let skipped = ImportSummary {
        skipped_samples: 3,
        ..reference
    };
    assert_eq!(summary, skipped);
    assert!(largest_difference(&runs[0], &expected[0]) < 1e-300);

    // An iPhone has two files for the force.
    let mut recording = iphone();
    for (table, copies) in [(&mut recording.accelerometer, 1), (&mut recording.gravity, 2)] {
        let rows = &mut table.as_mut().unwrap().rows;
        for _ in 0..copies {
            rows.insert(700, rows[600].clone());
        }
    }
    let (summary, _) = import("out_of_order_iphone", &recording);
    assert_eq!(summary, skipped);
}

/// The rows of one sensor in a recording.
type Rows = fn(&mut Recording) -> &mut Table;

/// Every file whose rows are skipped if they are out of order, with the recording of a phone that
/// writes it.
fn files_in_order() -> [(&'static str, Recording, Rows); 4] {
    [
        ("Gyroscope.csv", android(), |recording| &mut recording.gyroscope),
        ("TotalAcceleration.csv", android(), |recording| {
            recording.total.as_mut().unwrap()
        }),
        ("Accelerometer.csv", iphone(), |recording| {
            recording.accelerometer.as_mut().unwrap()
        }),
        ("Gravity.csv", iphone(), |recording| recording.gravity.as_mut().unwrap()),
    ]
}

/// One stamp that is too far ahead would cost every row up to its time.
#[test]
fn a_stamp_an_hour_ahead_is_refused() {
    const HOUR: i64 = 3_600_000_000_000;
    for (file, mut recording, rows) in files_in_order() {
        let table = rows(&mut recording);
        let (row, count) = (5000, table.rows.len());
        let stamp: i64 = table.rows[row][0].parse().unwrap();
        table.set(row, "time", &(stamp + HOUR));
        let message = import_error(&format!("ahead_{file}"), &recording);
        // The header is line 1, so row 0 is on line 2.
        let expected = [
            format!("{file}: line 5002: time jumps ahead"),
            format!("{} of its {count} rows", count - row - 1),
        ];
        for part in expected {
            assert!(message.contains(&part), "no `{part}` in: {message}");
        }
    }
}

/// Stamps in milliseconds, 10 apart, are taken for nanoseconds and fall into the same microseconds.
#[test]
fn stamps_in_milliseconds_are_refused() {
    for (file, mut recording, rows) in files_in_order() {
        let table = rows(&mut recording);
        for row in 0..table.rows.len() {
            let stamp: i64 = table.rows[row][0].parse().unwrap();
            table.set(row, "time", &(stamp / 1_000_000));
        }
        let message = import_error(&format!("milliseconds_{file}"), &recording);
        let expected = [
            format!("{file}: line 3: this row is not later"),
            "nanoseconds".to_owned(),
        ];
        for part in expected {
            assert!(message.contains(&part), "no `{part}` in: {message}");
        }
    }
}

/// Two stamps can differ and still be the same microsecond, which leaves no interval between them.
#[test]
fn times_are_rounded_to_microseconds() {
    let mut recording = android();
    let gyroscope = &mut recording.gyroscope;
    let shift = |table: &mut Table, row: usize, nanoseconds: i64| {
        let stamp: i64 = table.rows[row][0].parse().unwrap();
        table.set(row, "time", &(stamp + nanoseconds));
    };
    shift(gyroscope, 200, 1_501);
    shift(gyroscope, 201, -1_499);
    let mut twin = gyroscope.rows[300].clone();
    twin[0] = (twin[0].parse::<i64>().unwrap() + 499).to_string();
    gyroscope.rows.insert(301, twin);
    // The stamps count from the first gyro stamp, before they are rounded.
    for row in 0..gyroscope.rows.len() {
        shift(gyroscope, row, 700);
    }
    for row in 0..recording.location.rows.len() {
        shift(&mut recording.location, row, 700);
    }
    let (summary, runs) = import("rounding", &recording);
    assert_eq!(summary.skipped_samples, 1);
    let ends: Vec<_> = runs[0].increments().iter().map(|(end, _)| end.0).collect();
    assert!(ends.contains(&2_000_002) && ends.contains(&2_009_999));
    assert!(ends.contains(&3_000_000) && ends.contains(&3_010_000));
}

#[test]
fn a_bad_imu_cell_is_an_error_that_names_the_line() {
    for (name, value) in [("blank", ""), ("nan", "NaN"), ("infinite", "inf"), ("text", "none")] {
        let mut recording = android();
        recording.gyroscope.set(40, "y", value);
        let message = import_error(&format!("bad_gyro_{name}"), &recording);
        // The header is line 1.
        assert!(
            message.contains("Gyroscope.csv") && message.contains("line 42") && message.contains('y'),
            "{message}"
        );
    }
    let mut recording = android();
    recording.gyroscope.set(7, "time", "");
    let message = import_error("bad_time", &recording);
    assert!(message.contains("line 9") && message.contains("time"), "{message}");

    let mut recording = android();
    recording.total.as_mut().unwrap().set(40, "x", "");
    let message = import_error("bad_force", &recording);
    assert!(
        message.contains("TotalAcceleration.csv") && message.contains("line 42"),
        "{message}"
    );

    let mut recording = android();
    recording.orientation.set(40, "qw", "NaN");
    let message = import_error("bad_orientation", &recording);
    assert!(
        message.contains("Orientation.csv") && message.contains("line 42") && message.contains("qw"),
        "{message}"
    );
}

#[test]
fn a_quaternion_without_a_direction_is_an_error() {
    let mut recording = android();
    for column in ["qw", "qx", "qy", "qz"] {
        recording.orientation.set(40, column, "0");
    }
    let message = import_error("no_direction", &recording);
    assert!(
        message.contains("Orientation.csv") && message.contains("line 42"),
        "{message}"
    );
}

/// As when the app is killed in the middle of a line.
#[test]
fn a_line_that_was_cut_short_is_an_error() {
    let folder = write_folder("cut_line", &android());
    let path = folder.join("Gyroscope.csv");
    let mut text = fs::read_to_string(&path).unwrap();
    text.truncate(text.rfind(',').unwrap());
    fs::write(&path, text).unwrap();
    let message = import_folder(&folder).unwrap_err().to_string();
    let line = format!("line {}", GYRO_SAMPLES + 1);
    assert!(
        message.contains("Gyroscope.csv") && message.contains(&line),
        "{message}"
    );
}

#[test]
fn a_missing_column_or_an_empty_file_is_named() {
    let mut recording = android();
    recording.gyroscope.columns[3] = "w";
    let message = import_error("no_column", &recording);
    assert!(
        message.contains("Gyroscope.csv") && message.contains("`y`"),
        "{message}"
    );

    let mut recording = android();
    recording.orientation.rows.clear();
    let message = import_error("no_rows", &recording);
    assert!(message.contains("Orientation.csv"), "{message}");

    let folder = write_folder("no_bytes", &android());
    fs::write(folder.join("Gyroscope.csv"), "").unwrap();
    let message = import_folder(&folder).unwrap_err().to_string();
    assert!(message.contains("Gyroscope.csv"), "{message}");
}

#[test]
fn a_fix_without_a_usable_place_is_dropped() {
    let mut recording = android();
    let bad = [
        ("latitude", ""),
        ("longitude", "NaN"),
        ("altitude", "inf"),
        // 37 km from the Earth's centre.
        ("altitude", "-6330000"),
        ("latitude", "90.5"),
        ("longitude", "-180.5"),
        ("time", ""),
    ];
    for (row, (column, value)) in bad.iter().enumerate() {
        recording.location.set(row + 10, column, value);
    }
    let (summary, _) = import("no_place", &recording);
    assert_eq!(summary.dropped_fixes, 1 + bad.len());
    assert_eq!(summary.fixes, FIXES - 2 - bad.len());
}

/// The run starts at the first fix that has a velocity and an orientation, not before.
#[test]
fn a_run_starts_at_its_first_usable_fix() {
    let mut recording = android();
    recording.location.set(0, "bearing", "-1");
    recording.location.set(1, "latitude", "");
    // The orientation starts at 5.503 s, too far from the fixes at 3 and 4 s.
    recording.orientation.cut(0.0, 5.5);
    let early = location_cells(-2_000_000, &fix_at_start());
    recording.location.rows.insert(0, early);
    let (summary, runs) = import("late_start", &recording);
    assert_eq!(runs[0].start.time, Micros(log_time(5.0)));
    assert_eq!(summary.dropped_fixes, 1 + 4 + 1);
    let truth = motion().truth(Micros(5_000_000));
    assert!((runs[0].start.position - truth.position).norm().get::<length::meter>() < 8.0);
    assert_eq!(runs[0].fixes()[0].0, Micros(log_time(6.0)));
}

/// The orientation's stamps are 3, 13, 23, ... ms.
#[test]
fn a_run_starts_with_the_orientation_nearest_to_its_start() {
    let check = |name: &str, recording: &Recording, start: i64, expected: i64| {
        let (_, runs) = import(name, recording);
        assert_eq!(runs[0].start.time, Micros(log_time(start as f64 / 1e6)));
        let orientation = ned_at_start(&runs[0]).inverse() * runs[0].start.attitude.raw();
        let error = orientation.angle_to(&phone_to_ned(expected));
        assert!(error < 1e-6, "{name}: {error}");
    };
    check("nearest_after", &android(), 1_000_000, 1_003_000);

    let mut recording = android();
    recording.orientation.cut(0.994, 1.9);
    check("nearest_before", &recording, 1_000_000, 993_000);

    // The fix comes 8 ms before the start. Another orientation is nearer to the fix.
    let mut recording = android();
    recording.location.set(0, "time", &stamp(1_002_000));
    check("nearest_to_start", &recording, 1_010_000, 1_013_000);

    let mut recording = android();
    recording.orientation.rows.reverse();
    check("nearest_unsorted", &recording, 1_000_000, 1_003_000);
}

/// The limit counts from the start, not from the fix before it.
#[test]
fn an_orientation_a_second_from_the_start_is_near_enough() {
    let start = |name: &str, first_orientation: i64| {
        let mut recording = android();
        // The run would start at 1.01 s.
        recording.location.set(0, "time", &stamp(1_002_000));
        recording.orientation.cut(0.0, 2.0);
        recording.orientation.set(0, "time", &stamp(first_orientation));
        import(name, &recording).1[0].start.time
    };
    assert_eq!(start("reach_inside", 2_010_000), Micros(log_time(1.01)));
    assert_eq!(start("reach_outside", 2_011_000), Micros(log_time(2.0)));
}

/// A fix at the simulated run's start.
fn fix_at_start() -> GnssFix {
    let truth = motion().truth(Micros(0));
    GnssFix {
        position: truth.position,
        position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0; 3]),
        has_height: true,
        velocity: FixVelocity::Full {
            velocity: truth.velocity,
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([1.0; 3]),
        },
    }
}

/// The position of a fix inside a gap is up to a second old when the IMU data resume.
#[test]
fn a_run_does_not_start_inside_a_gap() {
    let mut recording = android();
    recording.gyroscope.cut(0.8, 1.5);
    let (summary, runs) = import("start_in_gap", &recording);
    assert_eq!(runs[0].start.time, Micros(log_time(2.0)));
    assert_eq!((summary.dropped_fixes, summary.gaps), (2, 0));
}

#[test]
fn a_fix_between_the_start_fix_and_the_start_is_dropped() {
    let mut recording = android();
    let move_to = |table: &mut Table, row: usize, time: i64| table.set(row, "time", &stamp(time));
    move_to(&mut recording.location, 0, 1_002_000);
    move_to(&mut recording.location, 1, 1_006_000);
    let (summary, runs) = import("start_between", &recording);
    assert_eq!(runs[0].start.time, Micros(log_time(1.01)));
    assert_eq!(summary.dropped_fixes, 2);
    assert_eq!(runs[0].fixes()[0].0, Micros(log_time(3.0)));
}

#[test]
fn a_segment_without_a_usable_fix_is_left_out() {
    let mut recording = android();
    // Three stretches of IMU data: up to 40 s, from 60 to 70 s and from 90 s.
    recording.gyroscope.cut(40.0, 60.0);
    recording.gyroscope.cut(70.0, 90.0);
    for row in 0..recording.location.rows.len() {
        let time = Table::time(&recording.location.rows[row]);
        if (55_000_000..75_000_000).contains(&time) {
            recording.location.set(row, "speed", "-1");
        }
    }
    let (summary, runs) = import("left_out", &recording);
    assert_eq!(summary.segments, 2);
    assert_eq!(runs[1].start.time, Micros(log_time(90.0)));
    // Those from 41 to 89 s, and the one at 120 s.
    assert_eq!(summary.dropped_fixes, 49 + 1);
    assert_eq!(summary.fixes, FIXES - 50 - 2);
}

#[test]
fn a_recording_without_a_usable_fix_says_why() {
    let mut recording = android();
    for row in 0..FIXES {
        recording.location.set(row, "bearing", "-1");
    }
    recording.location.set(5, "latitude", "");
    recording.location.set(6, "latitude", "");
    let message = import_error("no_start", &recording);
    println!("{message}");
    assert!(message.contains("Location.csv"), "{message}");
    // The last fix is after the last gyro sample.
    for part in ["120 fixes", "2 have no position", "1 lie", "117 have no speed"] {
        assert!(message.contains(part), "{part}: {message}");
    }

    let mut recording = android();
    recording.location.set(5, "latitude", "");
    for row in 7..10 {
        recording.location.set(row, "bearing", "-1");
    }
    // The orientation starts long after the last fix.
    for row in &mut recording.orientation.rows {
        row[0] = (row[0].parse::<i64>().unwrap() + 500_000_000_000).to_string();
    }
    let message = import_error("no_orientation", &recording);
    for part in [
        "1 have no position",
        "1 lie",
        "3 have no speed",
        "115 have no orientation",
    ] {
        assert!(message.contains(part), "{part}: {message}");
    }

    let mut recording = android();
    recording.location.rows.clear();
    let message = import_error("no_fixes", &recording);
    assert!(message.contains("Location.csv"), "{message}");
}

#[test]
fn an_accelerometer_from_another_time_is_an_error() {
    let mut recording = android();
    recording.total.as_mut().unwrap().cut(0.0, 200.0);
    let mut late = android().total.unwrap();
    for row in &mut late.rows {
        row[0] = (row[0].parse::<i64>().unwrap() + 500_000_000_000).to_string();
    }
    recording.total = Some(late);
    let message = import_error("other_time", &recording);
    assert!(message.contains("TotalAcceleration.csv"), "{message}");
}

#[test]
fn events_come_in_the_order_they_became_available() {
    let mut recording = with_hole(0.8);
    let move_to = |table: &mut Table, row: usize, time: i64| table.set(row, "time", &stamp(time));
    let location = &mut recording.location;
    // Row 49 is the fix of 50 s. One fix inside the gap, one when the data resume, and two that are
    // written in the wrong order.
    move_to(location, 49, 50_300_000);
    move_to(location, 50, 50_810_000);
    location.rows.swap(60, 61);
    let (_, runs) = import("events", &recording);
    let events = &runs[0].events;
    for pair in events.windows(2) {
        assert!(pair[0].available_at <= pair[1].available_at);
        if pair[0].available_at == pair[1].available_at {
            let samples = (pair[0].sample, pair[1].sample);
            assert!(matches!(
                samples,
                (
                    SensorSample::Imu(_) | SensorSample::ImuGap { .. },
                    SensorSample::Gnss(_)
                )
            ));
        }
    }
    let gap = events
        .iter()
        .position(|event| matches!(event.sample, SensorSample::ImuGap { .. }))
        .unwrap();
    assert_eq!(events[gap].measured_at, Micros(log_time(49.99)));
    assert_eq!(events[gap].available_at, Micros(log_time(50.81)));
    let around = [events[gap - 1], events[gap + 1]].map(|event| (event.measured_at.0, event.available_at.0));
    let (inside, resumed) = (log_time(50.3), log_time(50.81));
    assert_eq!(around, [(inside, inside), (resumed, resumed)]);
    for event in events {
        if !matches!(event.sample, SensorSample::ImuGap { .. }) {
            assert_eq!(event.measured_at, event.available_at);
        }
    }
}

/// Every file below `folder` with its bytes.
fn contents(folder: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut files: Vec<_> = fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .map(|path| (path.clone(), fs::read(&path).unwrap_or_default()))
        .collect();
    files.sort();
    files
}

/// Runs `strapdown import --from sensor-logger <folder> -o <output>`.
fn run_command(folder: &Path, output: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_strapdown"))
        .args(["import", "--from", "sensor-logger"])
        .arg(folder)
        .arg("-o")
        .arg(output)
        .output()
        .unwrap()
}

#[test]
fn the_command_imports_a_folder_and_prints_the_counts() {
    let folder = write_folder("command", &android());
    let before = contents(&folder);
    let output = folder.with_file_name("command.mcap");
    fs::write(&output, "an older file").unwrap();
    let result = run_command(&folder, &output);
    let text = String::from_utf8(result.stdout).unwrap();
    assert!(result.status.success() && result.stderr.is_empty());
    let lines: Vec<_> = text.lines().collect();
    let expected = [
        "segments: 1",
        "IMU samples: 11899",
        "gaps: 0",
        "GNSS fixes: 118",
        "dropped fixes: 1",
        "barometer samples: 0",
        "magnetometer samples: 0",
        "unreadable samples: 0",
        "skipped samples: 0",
        "force sign flipped: no",
    ];
    assert_eq!(lines, expected);
    assert_eq!(read_runs(&output).len(), 1);
    assert_eq!(contents(&folder), before);
    // Nothing else is left beside the log.
    assert_eq!(fs::read_dir(folder.parent().unwrap()).unwrap().count(), 2);
}

#[test]
fn a_failed_import_leaves_an_older_output_untouched() {
    let mut recording = android();
    let last = recording.location.rows.len() - 1;
    recording.gyroscope.set(GYRO_SAMPLES - 1, "x", "");
    recording.location.set(last, "speed", "-1");
    let folder = write_folder("failed", &recording);
    let output = folder.with_file_name("failed.mcap");
    let old = write_folder("failed_older", &android());
    import_folder(&old).unwrap();
    fs::copy(old.with_extension("mcap"), &output).unwrap();
    let older = fs::read(&output).unwrap();

    let result = run_command(&folder, &output);
    assert!(!result.status.success() && result.stdout.is_empty());
    let message = String::from_utf8(result.stderr).unwrap();
    assert!(message.contains("Gyroscope.csv"), "{message}");
    assert!(fs::read(&output).unwrap() == older);
    assert_eq!(fs::read_dir(folder.parent().unwrap()).unwrap().count(), 2);
}

/// An error while the log is being written, when part of it is already in the file.
#[test]
fn an_error_in_the_middle_of_writing_leaves_no_log() {
    let folder = empty_folder("half_written");
    let output = folder.join("half.mcap");
    let half = write_folder("half_written_source", &android());
    let result = import::to_file(&half, &output, |out| {
        import::sensor_logger(&half, SensorLoggerOptions::default(), out)?;
        Err(ImportError::Empty { path: half.clone() })
    });
    assert!(result.is_err());
    assert_eq!(fs::read_dir(&folder).unwrap().count(), 0);
}

#[test]
fn an_output_inside_the_recording_is_refused() {
    let folder = write_folder("inside", &android());
    fs::create_dir(folder.join("deeper")).unwrap();
    let before = contents(&folder);
    let beside = folder.parent().unwrap().to_owned();
    let mut outputs = vec![
        folder.join("log.mcap"),
        folder.join("deeper").join("log.mcap"),
        folder.join("Gyroscope.csv"),
        beside.join("recording").join("..").join("recording").join("log.mcap"),
        folder.join("deeper").join("..").join("log.mcap"),
    ];
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&folder, beside.join("link")).unwrap();
        outputs.push(beside.join("link").join("log.mcap"));
        std::os::unix::fs::symlink(folder.join("Gyroscope.csv"), beside.join("file_link")).unwrap();
        outputs.push(beside.join("file_link"));
        fs::write(folder.join("deeper").join("notes"), "notes").unwrap();
        std::os::unix::fs::symlink(folder.join("deeper").join("notes"), beside.join("deep_link")).unwrap();
        outputs.push(beside.join("deep_link"));
    }
    for output in outputs {
        let result = run_command(&folder, &output);
        assert!(!result.status.success(), "{}", output.display());
        let message = String::from_utf8(result.stderr).unwrap();
        assert!(message.contains("inside the recording"), "{message}");
        assert_eq!(contents(&folder), before);
    }
    // The recording can also be named through a link.
    #[cfg(unix)]
    assert!(
        !run_command(&beside.join("link"), &folder.join("log.mcap"))
            .status
            .success()
    );
    assert_eq!(contents(&folder), before);
    // A folder whose name only starts the same is another folder.
    fs::create_dir(beside.join("recording_logs")).unwrap();
    let output = beside.join("recording_logs").join("log.mcap");
    assert!(run_command(&folder, &output).status.success());
}

/// The names of the entries of `folder`, in order.
fn names(folder: &Path) -> Vec<String> {
    let mut names: Vec<_> = fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// An import that was killed leaves its temporary file. It may also be a recording, or anything else.
#[test]
fn files_with_the_name_of_the_temporary_file_are_left_alone() {
    let good = write_folder("leftover", &android());
    let mut recording = android();
    recording.gyroscope.set(40, "x", "");
    let bad = write_folder("leftover_bad", &recording);
    let beside = good.parent().unwrap();
    let output = beside.join("log.mcap");
    let leftovers = [("log.mcap.partial", "half a log"), ("log.mcap.partial-1", "another")];
    for (name, text) in leftovers {
        fs::write(beside.join(name), text).unwrap();
    }
    for (folder, imports) in [(&bad, false), (&good, true)] {
        assert_eq!(run_command(folder, &output).status.success(), imports);
        assert_eq!(output.exists(), imports);
        for (name, text) in leftovers {
            assert_eq!(fs::read_to_string(beside.join(name)).unwrap(), text);
        }
    }
    assert_eq!(read_runs(&output).len(), 1);
    assert_eq!(
        names(beside),
        ["log.mcap", "log.mcap.partial", "log.mcap.partial-1", "recording"]
    );

    // With every name taken, nothing is written.
    for number in 2..=9 {
        fs::write(beside.join(format!("log.mcap.partial-{number}")), "more").unwrap();
    }
    let before = contents(beside);
    let result = run_command(&good, &output);
    assert!(!result.status.success());
    let message = String::from_utf8(result.stderr).unwrap();
    assert!(message.contains("log.mcap.partial"), "{message}");
    assert_eq!(contents(beside), before);
}

/// The recording can have the name that the temporary file would get.
#[test]
fn a_recording_named_like_the_temporary_file_survives() {
    let folder = write_folder("named_partial", &android());
    let beside = folder.parent().unwrap();
    let file = beside.join("y.partial");
    fs::write(&file, "a recording").unwrap();
    assert!(!run_command(&file, &beside.join("y")).status.success());
    assert_eq!(fs::read_to_string(&file).unwrap(), "a recording");
    assert_eq!(names(beside), ["recording", "y.partial"]);

    let renamed = beside.join("z.partial");
    fs::rename(&folder, &renamed).unwrap();
    let before = contents(&renamed);
    assert!(run_command(&renamed, &beside.join("z")).status.success());
    assert_eq!(contents(&renamed), before);
    assert_eq!(names(beside), ["y.partial", "z", "z.partial"]);
}

/// A link in place of the temporary file is neither written through nor removed.
#[cfg(unix)]
#[test]
fn a_link_named_like_the_temporary_file_survives() {
    let folder = write_folder("partial_link", &android());
    let before = contents(&folder);
    let partial = folder.with_file_name("log.mcap.partial");
    for target in [folder.clone(), folder.join("Gyroscope.csv"), folder.join("missing")] {
        std::os::unix::fs::symlink(&target, &partial).unwrap();
        // The first link leads to the recording, and can stand for it.
        let recording = if target == folder { &partial } else { &folder };
        assert!(
            run_command(recording, &folder.with_file_name("log.mcap"))
                .status
                .success()
        );
        assert_eq!(fs::read_link(&partial).unwrap(), target);
        assert_eq!(contents(&folder), before);
        assert_eq!(
            names(folder.parent().unwrap()),
            ["log.mcap", "log.mcap.partial", "recording"]
        );
        fs::remove_file(&partial).unwrap();
    }
}

#[test]
fn an_output_that_is_a_folder_is_refused() {
    let folder = write_folder("folder_output", &android());
    let beside = folder.parent().unwrap();
    fs::create_dir(beside.join("logs")).unwrap();
    let mut outputs = vec![
        beside.join("logs"),
        beside.join("logs/"),
        beside.join("new.mcap/"),
        beside.join("logs").join(".."),
    ];
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(beside.join("logs"), beside.join("logs_link")).unwrap();
        outputs.push(beside.join("logs_link"));
    }
    let before = names(beside);
    for output in outputs {
        let result = import::to_file(&folder, &output, |_| panic!("the import has started"));
        let message = result.unwrap_err().to_string();
        assert!(message.contains("folder, not a file"), "{message}");
        assert_eq!(names(beside), before);
        assert_eq!(fs::read_dir(beside.join("logs")).unwrap().count(), 0);
    }
}

/// Other importers read a file, not a folder.
#[test]
fn a_recording_can_be_a_file() {
    let folder = write_folder("file_recording", &android());
    let file = folder.join("Location.csv");
    let output = folder.with_file_name("log.mcap");
    fs::write(&output, "an older file").unwrap();
    import::to_file(&file, &output, |out| {
        import::sensor_logger(&folder, SensorLoggerOptions::default(), out)
    })
    .unwrap();
    assert_eq!(read_runs(&output).len(), 1);

    let before = contents(&folder);
    let result = import::to_file(&file, &file, |_| panic!("the import has started"));
    let message = result.unwrap_err().to_string();
    assert!(message.contains("inside the recording"), "{message}");
    assert_eq!(contents(&folder), before);
}

/// Replacing the file that a link leads to would change the recording.
#[cfg(unix)]
#[test]
fn an_output_that_the_recording_links_to_is_refused() {
    let files = write_folder("linked_files", &android());
    let recording = files.with_file_name("links");
    fs::create_dir(&recording).unwrap();
    for name in names(&files) {
        std::os::unix::fs::symlink(files.join(&name), recording.join(&name)).unwrap();
    }
    std::os::unix::fs::symlink(files.join("nowhere"), recording.join("dangling")).unwrap();
    let before = contents(&files);
    for name in names(&files) {
        let result = run_command(&recording, &files.join(&name));
        assert!(!result.status.success());
        let message = String::from_utf8(result.stderr).unwrap();
        assert!(
            message.contains("the recording") && message.contains(&name),
            "{message}"
        );
        assert_eq!(contents(&files), before);
    }
    let output = files.join("log.mcap");
    assert!(run_command(&recording, &output).status.success());
    assert_eq!(read_runs(&output).len(), 1);
}

/// A phone lying still has no bearing to speak of, but reports a speed of zero, which is a
/// velocity.
#[test]
fn a_speed_of_zero_is_a_velocity() {
    let mut recording = android();
    recording.location.set(9, "speed", "0");
    recording.location.set(9, "bearing", "0");
    let (_, runs) = import("zero_speed", &recording);
    let (_, fix) = runs[0].fixes()[8];
    let FixVelocity::Ground { north, east, .. } = fix.velocity else {
        panic!("no velocity");
    };
    assert_eq!(
        [north, east].map(|speed| speed.get::<velocity::meter_per_second>()),
        [0.0; 2]
    );
}

fn offset(seconds: f64) -> SensorLoggerOptions {
    SensorLoggerOptions {
        fix_offset: Time::new::<time::second>(seconds),
    }
}

/// Events come in the order in which they became available.
fn check_order(run: &Run) {
    assert!(
        run.events
            .windows(2)
            .all(|pair| pair[0].available_at <= pair[1].available_at)
    );
}

#[test]
fn the_fix_offset_moves_only_fixes() {
    let (reference, plain) = import("offset_none", &android());
    // The first fix is at the run's first stamp. 4 ms earlier, it gives the same start.
    for (name, seconds, moved) in [("offset_early", -0.004, -4_000), ("offset_late", 0.25, 250_000)] {
        let (summary, runs) = import_with(name, &android(), offset(seconds));
        let run = &runs[0];
        check_order(run);
        assert_eq!(run.start.time.0, log_time(if moved < 0 { 1.0 } else { 1.25 }));
        assert_eq!(run.start.position, plain[0].start.position);
        let skipped = reference.imu_samples - summary.imu_samples;
        assert_eq!(run.increments(), plain[0].increments()[skipped..]);
        // Every fix moved by the offset. The one of 120 s is still after the IMU data.
        let expected: Vec<_> = plain[0]
            .fixes()
            .iter()
            .map(|(time, fix)| (Micros(time.0.checked_add_signed(moved).unwrap()), *fix))
            .collect();
        assert_eq!(run.fixes(), expected);
        for event in &run.events {
            assert_eq!(event.measured_at, event.available_at);
        }
    }
}

/// A fix that moves to before the IMU data is dropped. Its time is neither cut off at the first stamp
/// nor mirrored about it.
#[test]
fn a_negative_fix_offset_can_change_the_start() {
    let (_, plain) = import("start_offset_none", &android());
    let (summary, runs) = import_with("start_offset", &android(), offset(-1.5));
    let run = &runs[0];
    check_order(run);
    // The fix of 1 s is now at -0.5 s, and the one of 2 s at 0.5 s.
    assert_eq!(run.start.time, Micros(log_time(0.5)));
    let (time, second) = plain[0].fixes()[0];
    assert_eq!(time, Micros(log_time(2.0)));
    assert_eq!(run.start.position, second.position);
    let orientation = ned_at_start(run).inverse() * run.start.attitude.raw();
    let error = orientation.angle_to(&phone_to_ned(503_000));
    assert!(error < 1e-6, "{error}");
    assert_eq!(run.fixes()[0].0, Micros(log_time(1.5)));
    assert_eq!((summary.fixes, summary.dropped_fixes), (FIXES - 2, 1));
}

#[test]
fn no_offset_changes_nothing() {
    let log = |name: &str, options| {
        let folder = write_folder(name, &android());
        import_folder_with(&folder, options).unwrap();
        fs::read(folder.with_extension("mcap")).unwrap()
    };
    assert!(log("offset_default", SensorLoggerOptions::default()) == log("offset_zero", offset(0.0)));
}

/// So two logs of one recording can be told apart. Without an offset there is no such record.
#[test]
fn the_log_notes_the_fix_offset() {
    let noted = |name: &str, seconds| {
        let folder = write_folder(name, &android());
        import_folder_with(&folder, offset(seconds)).unwrap();
        let bytes = fs::read(folder.with_extension("mcap")).unwrap();
        mcap::read::LinearReader::new(&bytes)
            .unwrap()
            .filter_map(|record| match record.unwrap() {
                mcap::records::Record::Metadata(record) if record.name == "import" => Some(record.metadata),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(noted("offset_noted_none", 0.0), []);
    for (name, seconds, microseconds) in [
        ("offset_noted_early", -0.65, "-650000"),
        ("offset_noted_late", 0.25, "250000"),
    ] {
        let expected = BTreeMap::from([("fix_offset_us".to_owned(), microseconds.to_owned())]);
        assert_eq!(noted(name, seconds), [expected]);
    }
}

#[test]
fn too_large_an_offset_is_refused() {
    let folder = write_folder("offset_limit", &android());
    for seconds in [10.0, -10.0] {
        import_folder_with(&folder, offset(seconds)).unwrap();
    }
    for seconds in [10.000_001, -10.000_001, 650.0, f64::NAN] {
        let message = import_folder_with(&folder, offset(seconds)).unwrap_err().to_string();
        assert!(
            message.contains(&folder.display().to_string())
                && message.contains(&format!("{seconds} s"))
                && message.contains("at most 10 either way"),
            "{message}"
        );
    }
}

#[test]
fn the_command_takes_a_fix_offset_and_refuses_stamps() {
    let folder = write_folder("command_offset", &android());
    let run = |option: [&str; 2], output: &Path| {
        Command::new(env!("CARGO_BIN_EXE_strapdown"))
            .args(["import", "--from", "sensor-logger"])
            .args(option)
            .arg(&folder)
            .arg("-o")
            .arg(output)
            .output()
            .unwrap()
    };
    let output = folder.with_file_name("offset.mcap");
    let done = run(["--fix-offset-s", "-0.65"], &output);
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
    assert_eq!(read_runs(&output)[0].start.time, Micros(log_time(0.35)));

    let refused = folder.with_file_name("stamps.mcap");
    let done = run(["--stamps", "start"], &refused);
    assert!(!done.status.success() && !refused.exists());
    let message = String::from_utf8(done.stderr).unwrap();
    assert!(
        message.contains("--stamps") && message.contains("sensor-logger") && !message.contains("--fix-offset"),
        "{message}"
    );
}

/// Both sensors keep their own stamps, and only the samples from the run's start to its last IMU stamp are written.
#[test]
fn the_barometer_and_the_magnetometer_keep_their_rates() {
    let recording = with_aiding();
    let (summary, runs) = import("aiding", &recording);
    let (without, reference) = import("aiding_reference", &android());
    let run = &runs[0];
    let of_run = |first: i64, spacing: usize| {
        (first..RUN)
            .step_by(spacing)
            .filter(|time| (1_000_000..RUN - 10_000).contains(time))
    };
    let stamps = |first, spacing| {
        of_run(first, spacing)
            .map(|time| Micros(time.abs_diff(FIRST_GYRO)))
            .collect::<Vec<_>>()
    };
    let pressures = run.pressures();
    assert_eq!(
        pressures.iter().map(|(time, _)| *time).collect::<Vec<_>>(),
        stamps(2_000, 25_000)
    );
    let fields = run.fields();
    assert_eq!(
        fields.iter().map(|(time, _)| *time).collect::<Vec<_>>(),
        stamps(4_000, 20_000)
    );

    // The values of the first ones, whose units and axes differ from those in the files.
    let barometer = recording.barometer.as_ref().unwrap();
    let hectopascals = barometer.number(barometer.row_at(1.002), "pressure");
    assert!((pressures[0].1.pressure.get::<pressure::pascal>() - 100.0 * hectopascals).abs() < 1e-6);
    let magnetometer = recording.magnetometer.as_ref().unwrap();
    let row = magnetometer.row_at(1.004);
    let expected = Vector3::from(["x", "y", "z"].map(|axis| magnetometer.number(row, axis)));
    let read = fields[0].1.field.get::<magnetic_flux_density::microtesla>();
    assert!((read - expected).norm() < 1e-9);

    // Nothing else changes but what the start says of the two biases.
    let others = ImportSummary {
        baro_samples: 0,
        mag_samples: 0,
        ..summary
    };
    assert_eq!(others, without);
    assert!(largest_difference(run, &reference[0]) < 1e-300);
    assert_eq!(run.fixes(), reference[0].fixes());
    let sigmas = run.start.sigmas;
    assert_eq!(sigmas.baro_bias, Length::new::<length::meter>(100.0));
    let mag_bias = sigmas.mag_bias.get::<magnetic_flux_density::microtesla>();
    assert!((mag_bias - 100.0).abs() < 1e-9);
    let without = reference[0].start.sigmas;
    assert_eq!((without.baro_bias, without.mag_bias), Default::default());
}

/// An INS that uses both finds their biases, so their units, axes and signs are right.
#[test]
fn an_ins_can_use_the_barometer_and_the_magnetometer() {
    let (_, runs) = import("aided_ins", &with_aiding());
    let start = runs[0].start;
    let config = EstimatorConfig {
        baro: true,
        mag: true,
        ..EstimatorConfig::new(EstimatorKind::Ekf)
    };
    let mut ins = AnyIns::new(&config, &start, Some(DAY)).unwrap();
    let (mut accepted, mut rejected) = (0_u32, 0_u32);
    for event in &runs[0].events {
        ins.handle(event, &mut |report| {
            if matches!(report.kind, MeasurementKind::BaroHeight | MeasurementKind::MagHeading) {
                *(if report.outcome == Outcome::Accepted {
                    &mut accepted
                } else {
                    &mut rejected
                }) += 1;
            }
        })
        .unwrap();
    }
    assert_eq!(rejected, 0);
    assert!(accepted > 10_000, "{accepted}");
    let solution = ins.solution();
    let end = Micros(solution.time.0.saturating_add(FIRST_GYRO.unsigned_abs()));
    let truth = motion().truth(end).attitude.raw() * mount().inverse();
    let error = solution.attitude.raw().angle_to(&truth);
    assert!(error < 0.03, "{error}");
}

/// Not every phone has these sensors, and the app writes an empty file for one that gave nothing.
#[test]
fn a_missing_or_empty_barometer_is_no_error() {
    let (reference, _) = import("no_aiding", &android());
    let folder = write_folder("empty_aiding", &android());
    for file in ["Barometer.csv", "Magnetometer.csv"] {
        fs::write(folder.join(file), "").unwrap();
    }
    assert_eq!(import_folder(&folder).unwrap(), reference);
}

/// One bad row costs that row, and rows out of order are sorted. A file that has other columns is an error.
#[test]
fn unreadable_rows_of_the_barometer_and_the_magnetometer_are_counted() {
    let (reference, _) = import("aiding_complete", &with_aiding());
    let mut recording = with_aiding();
    let barometer = recording.barometer.as_mut().unwrap();
    let row = barometer.row_at(20.002);
    barometer.set(row, "pressure", "");
    barometer.rows.swap(2000, 2001);
    let magnetometer = recording.magnetometer.as_mut().unwrap();
    for (row, column) in [
        (magnetometer.row_at(30.004), "y"),
        (magnetometer.row_at(40.004), "time"),
    ] {
        magnetometer.set(row, column, "NaN");
    }
    let (summary, runs) = import("aiding_unreadable", &recording);
    let expected = ImportSummary {
        baro_samples: reference.baro_samples - 1,
        mag_samples: reference.mag_samples - 2,
        unreadable_samples: 3,
        ..reference
    };
    assert_eq!(summary, expected);
    assert!(runs[0].pressures().is_sorted_by_key(|(time, _)| *time));

    for (file, column) in [("Barometer.csv", "pressure"), ("Magnetometer.csv", "x")] {
        let folder = write_folder("aiding_columns", &with_aiding());
        fs::write(folder.join(file), "time,other\n1,2\n").unwrap();
        let message = import_folder(&folder).unwrap_err().to_string();
        assert!(message.contains(file) && message.contains(column), "{message}");
    }
}
