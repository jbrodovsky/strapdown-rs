//! Folders of the Sensor Logger phone app: one CSV file per sensor, each with its own stamps.

use std::fs::File;
use std::iter;
use std::path::{Path, PathBuf};
use std::str::{self, FromStr};

use csv::{ByteRecord, Position, Reader, ReaderBuilder};
use strapdown::nalgebra::{Quaternion, UnitQuaternion};
use strapdown::{Body, Frame, GnssFix, ImuIncrement, Ned, Rot, Vec3};

use super::error::io_error;
use super::{
    FixReport, ImportError, ImportSummary, ImuPiece, Recording, Timed, force_is_reversed, micros, nearest, write_runs,
};
use crate::log::LogWriter;

/// The longest time between two samples of a sensor that is not a hole, in microseconds.
const LONGEST_SPACING: i64 = 100_000;
/// A quaternion shorter than this has no direction.
const LEAST_QUATERNION: f64 = 1e-3;
/// The column of the stamps, in nanoseconds since 1970.
const TIME: &str = "time";
/// The columns of a sensor with three axes.
const AXES: [&str; 3] = ["x", "y", "z"];
/// The first version of the app that changes the quaternions of an iPhone if it standardises them.
const QUATERNIONS_CHANGE: [u32; 2] = [1, 51];

/// Imports the recording in `folder`, as the Sensor Logger app exports it, into `out`. The files are
/// only read.
///
/// It reads these files, whose columns may be in any order:
///
/// | File | Used for |
/// |---|---|
/// | `Gyroscope.csv` | Angular rate, and the times of the IMU samples |
/// | `TotalAcceleration.csv` | Specific force |
/// | `Accelerometer.csv` and `Gravity.csv` | Specific force, as their sum, if there is no `TotalAcceleration.csv`, as from an iPhone |
/// | `Orientation.csv` | The orientation at the start of each run, and which way is up |
/// | `Metadata.csv` | The axes that the orientation refers to |
/// | `LocationGps.csv` | Fixes |
/// | `Location.csv` | Fixes, if there is no `LocationGps.csv` |
///
/// The body axes of the log are the phone's own axes. Time zero is the first gyroscope stamp, and
/// times are rounded to microseconds.
///
/// The orientation is taken as the phone reports it. On Android it is a rotation to east, north, up,
/// from magnetic north, and on an iPhone one to north, west, up, from true north. That difference
/// between the norths is ignored. The heading comes from a compass, which can be far off in a vehicle.
///
/// From version 1.51 on, the app changes an iPhone's quaternions if its setting "Standardise Units &
/// Frames" is on, and does not say how. Such a recording is refused. So is one that may be such a
/// recording, because its version or the setting cannot be read.
///
/// The accelerometer is interpolated linearly to the gyroscope's stamps. An increment is the mean
/// of the readings at the two ends of its interval, times the length of the interval. A spacing over
/// 0.1 s between the samples of either sensor is a hole, which lasts from the last gyroscope stamp
/// before it that the accelerometer covers to the first one after it.
///
/// Rows of the gyroscope and the accelerometer that are not later than the row before them are
/// skipped and counted. See the [module](super) for the rules on fixes, runs and gaps.
///
/// Nothing is written to `out` if a file cannot be read.
///
/// # Errors
///
/// Returns an [`ImportError`] that names the file if one is missing, has no rows or lacks a column,
/// if a number of the gyroscope, accelerometer or orientation cannot be read, if it is not known
/// which axes the orientation refers to, if the force at the start is not about that of gravity, if
/// no fix can start a run, or if the log cannot be written.
pub fn sensor_logger(folder: &Path, out: &mut LogWriter) -> Result<ImportSummary, ImportError> {
    let gyroscope = imu_rows(&folder.join("Gyroscope.csv"), AXES)?;
    let origin = gyroscope.first().map_or(0, |row| row.stamp);
    let gyroscope = Stream::new(gyroscope, origin);
    let accelerometer = Accelerometer::read(folder, origin)?;
    let platform = Platform::read(&folder.join("Metadata.csv"))?;
    let attitudes = read_attitudes(&folder.join("Orientation.csv"), platform, origin)?;
    let fix_path = first_that_exists(folder, "LocationGps.csv", "Location.csv")?;
    let fixes = read_fixes(&fix_path, origin)?;

    let mut readings = accelerometer.at_the_stamps_of(&gyroscope);
    if readings.is_empty() {
        return Err(ImportError::NoForce {
            path: accelerometer.path,
        });
    }
    let oriented = readings
        .iter()
        .filter_map(|reading| Some((reading.value.force, nearest(&attitudes, reading.time)?.value)));
    let force_sign_flipped = force_is_reversed(&accelerometer.path, oriented)?;
    if force_sign_flipped {
        for reading in &mut readings {
            reading.value.force = -reading.value.force;
        }
    }

    let recording = Recording {
        imu: pieces(&readings),
        attitudes,
        fix_path,
        fixes_without_position: fixes.iter().filter(|fix| fix.is_none()).count(),
        fixes: in_order(fixes.into_iter().flatten().collect()),
    };
    Ok(ImportSummary {
        skipped_samples: gyroscope.skipped.saturating_add(accelerometer.skipped()),
        force_sign_flipped,
        ..write_runs(&recording, out)?
    })
}

/// The path of the file `preferred` in `folder` if there is one, and else that of `other`.
fn first_that_exists(folder: &Path, preferred: &str, other: &str) -> Result<PathBuf, ImportError> {
    let path = folder.join(preferred);
    let exists = path.try_exists().map_err(io_error(&path))?;
    Ok(if exists { path } else { folder.join(other) })
}

/// A row of a CSV file.
struct Row<const N: usize> {
    /// Its line in the file, counted from 1.
    line: u64,
    /// In nanoseconds since 1970. `None` if the cell is not a whole number.
    stamp: Option<i64>,
    /// The numbers of the columns that were asked for. NaN if a cell is not a finite number.
    numbers: [f64; N],
}

/// Makes an [`ImportError::Csv`] about `path`.
fn csv_error(path: &Path) -> impl FnOnce(csv::Error) -> ImportError {
    let path = path.to_owned();
    move |cause| ImportError::Csv { path, cause }
}

/// Opens the CSV file at `path`, and reads its header.
fn open_csv(path: &Path) -> Result<(Reader<File>, ByteRecord), ImportError> {
    let file = File::open(path).map_err(io_error(path))?;
    // A row may be cut short. Its missing cells are found when they are needed.
    let mut reader = ReaderBuilder::new().flexible(true).from_reader(file);
    let header = reader.byte_headers().map_err(csv_error(path))?.clone();
    Ok((reader, header))
}

/// The place of `column` in the `header` of the file at `path`.
fn place_of(path: &Path, header: &ByteRecord, column: &'static str) -> Result<usize, ImportError> {
    let place = header.iter().position(|name| name == column.as_bytes());
    place.ok_or_else(|| ImportError::MissingColumn {
        path: path.to_owned(),
        column,
    })
}

/// The rows of the CSV file at `path`, with the numbers in `columns`.
fn rows<const N: usize>(
    path: &Path,
    columns: [&'static str; N],
) -> Result<impl Iterator<Item = Result<Row<N>, ImportError>>, ImportError> {
    let (mut reader, header) = open_csv(path)?;
    let stamp_place = place_of(path, &header, TIME)?;
    let mut places = [0; N];
    for (place, column) in places.iter_mut().zip(columns) {
        *place = place_of(path, &header, column)?;
    }
    let mut record = ByteRecord::new();
    Ok(iter::from_fn(move || match reader.read_byte_record(&mut record) {
        Ok(false) => None,
        Ok(true) => Some(Ok(Row {
            line: record.position().map_or(0, Position::line),
            stamp: parse_cell(&record, stamp_place),
            numbers: places.map(|place| {
                let number = parse_cell(&record, place).filter(|number: &f64| number.is_finite());
                number.unwrap_or(f64::NAN)
            }),
        })),
        Err(cause) => Some(Err(csv_error(path)(cause))),
    }))
}

fn parse_cell<T: FromStr>(record: &ByteRecord, place: usize) -> Option<T> {
    str::from_utf8(record.get(place)?).ok()?.parse().ok()
}

/// A row in which every number is finite.
struct ImuRow<const N: usize> {
    line: u64,
    stamp: i64,
    numbers: [f64; N],
}

/// The rows of a file in which every number is needed. There is at least one.
fn imu_rows<const N: usize>(path: &Path, columns: [&'static str; N]) -> Result<Vec<ImuRow<N>>, ImportError> {
    let complete = |row: Result<Row<N>, ImportError>| {
        let Row { line, stamp, numbers } = row?;
        let unusable = |column| ImportError::Number {
            path: path.to_owned(),
            line,
            column,
        };
        let stamp = stamp.ok_or_else(|| unusable(TIME))?;
        match columns.iter().zip(numbers).find(|(_, number)| number.is_nan()) {
            Some((column, _)) => Err(unusable(column)),
            None => Ok(ImuRow { line, stamp, numbers }),
        }
    };
    let rows = rows(path, columns)?.map(complete).collect::<Result<Vec<_>, _>>()?;
    if rows.is_empty() {
        return Err(ImportError::Empty { path: path.to_owned() });
    }
    Ok(rows)
}

/// The time from `origin` to `stamp`, both in nanoseconds, to the nearest microsecond.
const fn since(stamp: i64, origin: i64) -> i64 {
    stamp.saturating_sub(origin).saturating_add(500).div_euclid(1000)
}

/// What one sensor measured along the phone's three axes.
struct Stream {
    /// Each later than the one before it.
    samples: Vec<Timed<Vec3<Body>>>,
    /// How many rows were not later than the row before them.
    skipped: usize,
}

impl Stream {
    fn read(path: &Path, origin: i64) -> Result<Self, ImportError> {
        Ok(Self::new(imu_rows(path, AXES)?, origin))
    }

    fn new(rows: Vec<ImuRow<3>>, origin: i64) -> Self {
        let count = rows.len();
        let mut samples: Vec<Timed<Vec3<Body>>> = Vec::with_capacity(count);
        for row in rows {
            let time = since(row.stamp, origin);
            if samples.last().is_none_or(|last| last.time < time) {
                let [x, y, z] = row.numbers;
                samples.push(Timed {
                    time,
                    value: Vec3::new(x, y, z),
                });
            }
        }
        Self {
            skipped: count.saturating_sub(samples.len()),
            samples,
        }
    }

    /// The value at `time`, on a straight line between the samples around it. `None` before the
    /// first sample, after the last one and inside a hole.
    fn at(&self, time: i64) -> Option<Vec3<Body>> {
        let place = self.samples.partition_point(|sample| sample.time < time);
        let after = self.samples.get(place)?;
        if after.time == time {
            return Some(after.value);
        }
        let before = self.samples.get(place.checked_sub(1)?)?;
        let spacing = after.time.saturating_sub(before.time);
        if spacing > LONGEST_SPACING {
            return None;
        }
        let fraction = time.saturating_sub(before.time) as f64 / spacing as f64;
        Some(before.value + (after.value - before.value) * fraction)
    }
}

/// The specific force that the phone measured.
struct Accelerometer {
    /// The file to name if the force is wrong.
    path: PathBuf,
    /// The force is the sum of these. An iPhone writes gravity apart from the rest.
    parts: Vec<Stream>,
}

impl Accelerometer {
    fn read(folder: &Path, origin: i64) -> Result<Self, ImportError> {
        let path = first_that_exists(folder, "TotalAcceleration.csv", "Accelerometer.csv")?;
        let mut parts = vec![Stream::read(&path, origin)?];
        if path.ends_with("Accelerometer.csv") {
            parts.push(Stream::read(&folder.join("Gravity.csv"), origin)?);
        }
        Ok(Self { path, parts })
    }

    fn skipped(&self) -> usize {
        self.parts.iter().map(|part| part.skipped).sum()
    }

    fn at(&self, time: i64) -> Option<Vec3<Body>> {
        self.parts
            .iter()
            .try_fold(Vec3::zeros(), |sum, part| Some(sum + part.at(time)?))
    }

    /// The readings of both sensors at the stamps of `gyroscope`, without those at which the force is
    /// not known. So a hole in the accelerometer leaves one here.
    fn at_the_stamps_of(&self, gyroscope: &Stream) -> Vec<Timed<Reading>> {
        let reading = |sample: &Timed<Vec3<Body>>| {
            Some(Timed {
                time: sample.time,
                value: Reading {
                    rate: sample.value,
                    force: self.at(sample.time)?,
                },
            })
        };
        gyroscope.samples.iter().filter_map(reading).collect()
    }
}

/// What the IMU read at one time.
#[derive(Clone, Copy)]
struct Reading {
    /// In rad/s.
    rate: Vec3<Body>,
    /// In m/s^2.
    force: Vec3<Body>,
}

/// The increments and the holes between `readings`.
fn pieces(readings: &[Timed<Reading>]) -> Vec<ImuPiece> {
    let between = |(start, end): (&Timed<Reading>, &Timed<Reading>)| {
        let interval = micros(end.time.saturating_sub(start.time));
        let half = interval.as_seconds() / 2.0;
        let increment = ImuIncrement {
            angle: (start.value.rate + end.value.rate) * half,
            velocity: (start.value.force + end.value.force) * half,
            interval,
        };
        ImuPiece {
            start: start.time,
            end: end.time,
            increment: (interval <= micros(LONGEST_SPACING)).then_some(increment),
        }
    };
    readings.iter().zip(readings.iter().skip(1)).map(between).collect()
}

/// Axes that point east, north and up.
struct EastNorthUp;

impl Frame for EastNorthUp {}

/// Axes that point north, west and up.
struct NorthWestUp;

impl Frame for NorthWestUp {}

/// Half a turn about the line to the north-east swaps north with east, and up with down.
fn east_north_up_to_ned() -> Rot<EastNorthUp, Ned> {
    Rot::from_raw(UnitQuaternion::from_quaternion(Quaternion::new(0.0, 1.0, 1.0, 0.0)))
}

/// Half a turn about the line to the north swaps west with east, and up with down.
fn north_west_up_to_ned() -> Rot<NorthWestUp, Ned> {
    Rot::from_raw(UnitQuaternion::from_quaternion(Quaternion::new(0.0, 1.0, 0.0, 0.0)))
}

/// The kind of phone, which decides the axes that its quaternions turn the phone's axes into.
#[derive(Clone, Copy)]
enum Platform {
    Android,
    Iphone,
}

impl Platform {
    /// The platform in the `Metadata.csv` at `path`, if its quaternions can be used.
    fn read(path: &Path) -> Result<Self, ImportError> {
        let (mut reader, header) = open_csv(path)?;
        let platform = place_of(path, &header, "platform")?;
        let mut record = ByteRecord::new();
        if !reader.read_byte_record(&mut record).map_err(csv_error(path))? {
            return Err(ImportError::Empty { path: path.to_owned() });
        }
        let cell = |place: usize| String::from_utf8_lossy(record.get(place).unwrap_or_default()).into_owned();
        // Early versions of the app do not write every column.
        let optional = |column| place_of(path, &header, column).map_or_default(cell);
        match cell(platform).as_str() {
            "android" => Ok(Self::Android),
            "ios" => {
                let (version, standardisation) = (optional("appVersion"), optional("standardisation"));
                if quaternions_may_be_changed(&version, &standardisation) {
                    return Err(ImportError::ChangedOrientation {
                        path: path.to_owned(),
                        version,
                        standardisation,
                    });
                }
                Ok(Self::Iphone)
            }
            other => Err(ImportError::Platform {
                path: path.to_owned(),
                platform: other.to_owned(),
            }),
        }
    }

    /// The orientation that `quaternion` stands for on this platform.
    fn attitude(self, quaternion: UnitQuaternion<f64>) -> Rot<Body, Ned> {
        match self {
            Self::Android => east_north_up_to_ned() * Rot::<Body, EastNorthUp>::from_raw(quaternion),
            Self::Iphone => north_west_up_to_ned() * Rot::<Body, NorthWestUp>::from_raw(quaternion),
        }
    }
}

/// Whether the app may have changed the quaternions of an iPhone, going by its `version`, such as
/// `1.43.3`, and the setting `standardisation`. What cannot be read counts as a yes.
fn quaternions_may_be_changed(version: &str, standardisation: &str) -> bool {
    let numbers: Option<Vec<u32>> = version.split('.').map(|number| number.parse().ok()).collect();
    let recent = numbers.is_none_or(|numbers| numbers.as_slice() >= QUATERNIONS_CHANGE.as_slice());
    recent && standardisation != "false"
}

fn read_attitudes(path: &Path, platform: Platform, origin: i64) -> Result<Vec<Timed<Rot<Body, Ned>>>, ImportError> {
    let attitude = |row: ImuRow<4>| {
        let [w, x, y, z] = row.numbers;
        let quaternion = UnitQuaternion::try_new(Quaternion::new(w, x, y, z), LEAST_QUATERNION);
        let quaternion = quaternion.ok_or_else(|| ImportError::Orientation {
            path: path.to_owned(),
            line: row.line,
        })?;
        Ok(Timed {
            time: since(row.stamp, origin),
            value: platform.attitude(quaternion),
        })
    };
    let rows = imu_rows(path, ["qw", "qx", "qy", "qz"])?;
    let attitudes = rows.into_iter().map(attitude).collect::<Result<_, ImportError>>()?;
    Ok(in_order(attitudes))
}

/// The fixes in the file at `path`. A row without a usable time or position is `None`.
fn read_fixes(path: &Path, origin: i64) -> Result<Vec<Option<Timed<GnssFix>>>, ImportError> {
    let columns = [
        "latitude",
        "longitude",
        "altitude",
        "horizontalAccuracy",
        "verticalAccuracy",
        "speed",
        "bearing",
        "speedAccuracy",
    ];
    let fix = |row: Result<Row<8>, ImportError>| {
        let Row { stamp, numbers, .. } = row?;
        let [
            latitude,
            longitude,
            height,
            horizontal_accuracy,
            vertical_accuracy,
            speed,
            bearing,
            speed_accuracy,
        ] = numbers;
        let report = FixReport {
            latitude,
            longitude,
            height,
            horizontal_accuracy,
            vertical_accuracy,
            speed,
            bearing,
            speed_accuracy,
        };
        let time = stamp.map(|stamp| since(stamp, origin));
        Ok(time.zip(report.to_fix()).map(|(time, value)| Timed { time, value }))
    };
    rows(path, columns)?.map(fix).collect()
}

/// `values` in the order of their times. Those with the same time keep their order.
fn in_order<S>(mut values: Vec<Timed<S>>) -> Vec<Timed<S>> {
    values.sort_by_key(|value| value.time);
    values
}
