//! Folders of the Sensor Logger phone app: one CSV file per sensor, each with its own stamps.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use csv::ByteRecord;
use strapdown::nalgebra::{Quaternion, UnitQuaternion};
use strapdown::uom::si::f64::{MagneticFluxDensity, Pressure, Time};
use strapdown::uom::si::{acceleration, angular_velocity, magnetic_flux_density, pressure};
use strapdown::{
    AngularRate, BaroSample, Body, Frame, GnssFix, ImuIncrement, LinearAcceleration, MagSample, Ned, Quantity, Rot,
    UnitOf, Vec3,
};

use super::csv_file::{
    EastNorthUp, FIX_COLUMNS, Row, TIME, csv_error, east_north_up_to_ned, in_order, open_csv, place_of, quaternion,
    rows,
};
use super::order::TimeOrder;
use super::{
    Aiding, FixReport, ImportError, ImportSummary, ImuPiece, Recording, Timed, force_is_reversed, micros, nearest,
    offset_in_microseconds, write_runs,
};
use crate::files::io_error;
use crate::log::LogWriter;

/// The longest time between two samples of a sensor that is not a hole, in microseconds.
const LONGEST_SPACING: i64 = 100_000;
/// The standard deviation that is stated for a pressure, in pascals.
const PRESSURE_SIGMA: f64 = 30.0;
/// The standard deviation that is stated for a magnetic field, in microteslas along each axis.
const FIELD_SIGMA: f64 = 1.0;
/// The columns of a sensor with three axes.
const AXES: [&str; 3] = ["x", "y", "z"];
/// The first version of the app that changes the quaternions of an iPhone if it standardises them.
const QUATERNIONS_CHANGE: [u32; 2] = [1, 51];

/// How to read a folder of the Sensor Logger app. By default, its stamps are taken as they are.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SensorLoggerOptions {
    /// How long after its stamp each fix was measured. It is negative for a fix that was measured
    /// before its stamp, and at most 10 s either way.
    pub fix_offset: Time,
}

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
/// | `Barometer.csv` | Pressure, if there is one |
/// | `Magnetometer.csv` | Magnetic field, if there is one |
///
/// The body axes of the log are the phone's own axes. Time zero is the first gyroscope stamp, and
/// times are rounded to microseconds. A fix counts as measured at its stamp plus
/// [`fix_offset`](SensorLoggerOptions::fix_offset).
///
/// The orientation is taken as the phone reports it. On Android it is a rotation to east, north, up,
/// from magnetic north, and on an iPhone one to north, west, up, from true north. That difference
/// between the norths is ignored. The heading comes from a compass, which can be far off in a vehicle.
///
/// **An iPhone's altitude of exactly 0 is taken as missing**, whatever accuracy it states. The fixes that it gets from a
/// car's receiver have no altitude, and the phone writes 0 and an accuracy of some 10 m. Such a fix is written at a height
/// of 0 with the standard deviation of a missing accuracy, which is 1000 m. On Android 0 is a height as any other.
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
/// skipped and counted, and a file that would lose more than 1 % of its rows in this way is refused. See the [module](super) for the rules on fixes, runs and gaps.
///
/// **The barometer and the magnetometer** keep their own rates. Not every phone has them, so either file may be missing or
/// empty. Their rows are put in the order of time, and those with a time or a number that cannot be read are left out and
/// counted. The app doesn't say how good these sensors are, so the log gets numbers that suit a phone in a car:
///
/// | | Noise of a sample | Bias at the start of a run |
/// |---|---|---|
/// | Barometer | 30 Pa, which is 2.5 m of height | 100 m |
/// | Magnetometer | 1 µT along each axis | 100 µT along each axis |
///
/// The field is the one that the phone has corrected for the iron in itself, but not for that in the vehicle.
///
/// Nothing is written to `out` if a file cannot be read.
///
/// # Errors
///
/// Returns an [`ImportError`] that names the folder if the fix offset is not within 10 s. Otherwise
/// it returns one that names the file if one is missing, has no rows or lacks a column, if a number
/// of the gyroscope, accelerometer or orientation cannot be read, if more than 1 % of the rows of the
/// gyroscope or the accelerometer are not later than the row before them, if it is not known which axes the
/// orientation refers to, if the force at the start is not about that of gravity, if no fix can start
/// a run, or if the log cannot be written.
pub fn sensor_logger(
    folder: &Path,
    options: SensorLoggerOptions,
    out: &mut LogWriter,
) -> Result<ImportSummary, ImportError> {
    let fix_offset = offset_in_microseconds(folder, options.fix_offset)?;
    let ImuFiles {
        mut readings,
        origin,
        skipped,
        accelerometer_path,
    } = ImuFiles::read(folder)?;
    let platform = Platform::read(&folder.join("Metadata.csv"))?;
    let attitudes = read_attitudes(&folder.join("Orientation.csv"), platform, origin)?;
    let fix_path = first_that_exists(folder, "LocationGps.csv", "Location.csv")?;
    let fixes = read_fixes(&fix_path, platform, origin, fix_offset)?;

    let (aiding, unreadable_samples) = read_aiding(folder, origin)?;
    let oriented = readings
        .iter()
        .filter_map(|reading| Some((reading.value.force, nearest(&attitudes, reading.time)?.value)));
    let force_sign_flipped = force_is_reversed(&accelerometer_path, oriented)?;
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
        fix_offset,
        aiding,
    };
    Ok(ImportSummary {
        skipped_samples: skipped,
        force_sign_flipped,
        unreadable_samples,
        ..write_runs(&recording, out)?
    })
}

/// The samples of the IMU in `folder`, and the holes between them, without anything that a run needs besides. So this also
/// reads a recording without a single fix, such as that of a phone on a table.
pub(super) fn imu(folder: &Path) -> Result<Vec<ImuPiece>, ImportError> {
    Ok(pieces(&ImuFiles::read(folder)?.readings))
}

/// The path of the file `preferred` in `folder` if there is one, and else that of `other`.
fn first_that_exists(folder: &Path, preferred: &str, other: &str) -> Result<PathBuf, ImportError> {
    let path = folder.join(preferred);
    let exists = path.try_exists().map_err(io_error(&path))?;
    Ok(if exists { path } else { folder.join(other) })
}

/// A row in which every number is finite.
struct ImuRow<const N: usize> {
    line: u64,
    stamp: i64,
    numbers: [f64; N],
}

/// The rows of a file in which every number is needed. There is at least one.
fn imu_rows<const N: usize>(path: &Path, columns: [&'static str; N]) -> Result<Vec<ImuRow<N>>, ImportError> {
    // In nanoseconds since 1970.
    let complete = |row: Result<Row<i64, N>, ImportError>| {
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
struct Stream<Q: Quantity> {
    /// Each later than the one before it.
    samples: Vec<Timed<Vec3<Body, Q>>>,
    /// How many rows were not later than the row before them.
    skipped: usize,
}

impl<Q: Quantity> Stream<Q> {
    /// The samples in the file at `path`, whose numbers are in the unit `U`.
    fn read<U: UnitOf<Q>>(path: &Path, origin: i64) -> Result<Self, ImportError> {
        Self::new::<U>(path, imu_rows(path, AXES)?, origin)
    }

    /// The samples in `rows`, which are those of the file at `path`, in the unit `U`. It is an error if too
    /// many of them are out of order.
    fn new<U: UnitOf<Q>>(path: &Path, rows: Vec<ImuRow<3>>, origin: i64) -> Result<Self, ImportError> {
        let mut order = TimeOrder::new(path);
        let mut samples = Vec::with_capacity(rows.len());
        for row in rows {
            let time = since(row.stamp, origin);
            if order.keeps(row.line, time) {
                let [x, y, z] = row.numbers;
                samples.push(Timed {
                    time,
                    value: Vec3::imu_axes::<U>(x, y, z),
                });
            }
        }
        Ok(Self {
            samples,
            skipped: order.finish()?,
        })
    }

    /// The value at `time`, on a straight line between the samples around it. `None` before the
    /// first sample, after the last one and inside a hole.
    fn at(&self, time: i64) -> Option<Vec3<Body, Q>> {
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
    parts: Vec<Stream<LinearAcceleration>>,
}

impl Accelerometer {
    fn read(folder: &Path, origin: i64) -> Result<Self, ImportError> {
        let path = first_that_exists(folder, "TotalAcceleration.csv", "Accelerometer.csv")?;
        let read = Stream::read::<acceleration::meter_per_second_squared>;
        let mut parts = vec![read(&path, origin)?];
        if path.ends_with("Accelerometer.csv") {
            parts.push(read(&folder.join("Gravity.csv"), origin)?);
        }
        Ok(Self { path, parts })
    }

    fn skipped(&self) -> usize {
        self.parts.iter().map(|part| part.skipped).sum()
    }

    fn at(&self, time: i64) -> Option<Vec3<Body, LinearAcceleration>> {
        self.parts
            .iter()
            .try_fold(Vec3::zeros(), |sum, part| Some(sum + part.at(time)?))
    }

    /// The readings of both sensors at the stamps of `gyroscope`, without those at which the force is
    /// not known. So a hole in the accelerometer leaves one here.
    fn at_the_stamps_of(&self, gyroscope: &Stream<AngularRate>) -> Vec<Timed<Reading>> {
        let reading = |sample: &Timed<Vec3<Body, AngularRate>>| {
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

/// What the files of the gyroscope and the accelerometer hold.
struct ImuFiles {
    /// At the stamps of the gyroscope. There is at least one.
    readings: Vec<Timed<Reading>>,
    /// The stamp of the gyroscope's first row, from which all times count.
    origin: i64,
    /// How many rows were left out.
    skipped: usize,
    /// The file to name if the force is wrong.
    accelerometer_path: PathBuf,
}

impl ImuFiles {
    fn read(folder: &Path) -> Result<Self, ImportError> {
        let gyroscope_path = folder.join("Gyroscope.csv");
        let rows = imu_rows(&gyroscope_path, AXES)?;
        let origin = rows.first().map_or(0, |row| row.stamp);
        let gyroscope = Stream::new::<angular_velocity::radian_per_second>(&gyroscope_path, rows, origin)?;
        let accelerometer = Accelerometer::read(folder, origin)?;
        let readings = accelerometer.at_the_stamps_of(&gyroscope);
        let skipped = gyroscope.skipped.saturating_add(accelerometer.skipped());
        let accelerometer_path = accelerometer.path;
        if readings.is_empty() {
            return Err(ImportError::NoForce {
                path: accelerometer_path,
            });
        }
        Ok(Self {
            readings,
            origin,
            skipped,
            accelerometer_path,
        })
    }
}

/// What the IMU read at one time.
#[derive(Clone, Copy)]
struct Reading {
    rate: Vec3<Body, AngularRate>,
    force: Vec3<Body, LinearAcceleration>,
}

/// The increments and the holes between `readings`.
fn pieces(readings: &[Timed<Reading>]) -> Vec<ImuPiece> {
    let between = |(start, end): (&Timed<Reading>, &Timed<Reading>)| {
        let interval = micros(end.time.saturating_sub(start.time));
        let half = interval.as_time() / 2.0;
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

/// Axes that point north, west and up.
struct NorthWestUp;

impl Frame for NorthWestUp {}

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

    /// Whether a receiver measured this `height`, in metres. An iPhone writes exactly 0 for one that it wasn't given, as
    /// by a car's receiver, and states an accuracy all the same. On Android heights can be whole metres, so 0 is one.
    fn measured(self, height: f64) -> bool {
        match self {
            Self::Android => true,
            Self::Iphone => height != 0.0,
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
        Ok(Timed {
            time: since(row.stamp, origin),
            value: platform.attitude(quaternion(path, row.line, row.numbers)?),
        })
    };
    let rows = imu_rows(path, ["qw", "qx", "qy", "qz"])?;
    let attitudes = rows.into_iter().map(attitude).collect::<Result<_, ImportError>>()?;
    Ok(in_order(attitudes))
}

/// The fixes in the file at `path`, each at its stamp plus `offset` microseconds. A row without a
/// usable time or position is `None`.
fn read_fixes(
    path: &Path,
    platform: Platform,
    origin: i64,
    offset: i64,
) -> Result<Vec<Option<Timed<GnssFix>>>, ImportError> {
    let fix = |row: Result<Row<i64, 8>, ImportError>| {
        let Row { stamp, numbers, .. } = row?;
        let mut report = FixReport::from_numbers(numbers);
        if !platform.measured(report.height) {
            report.vertical_accuracy = f64::NAN;
        }
        let time = stamp.map(|stamp| since(stamp, origin).saturating_add(offset));
        Ok(time.zip(report.to_fix()).map(|(time, value)| Timed { time, value }))
    };
    rows(path, FIX_COLUMNS)?.map(fix).collect()
}

/// What the barometer and the magnetometer in `folder` measured, and how many of their rows cannot be used.
fn read_aiding(folder: &Path, origin: i64) -> Result<(Aiding, usize), ImportError> {
    let (baro, bad_pressures) = read_optional(&folder.join("Barometer.csv"), ["pressure"], origin, |[pressure]| {
        BaroSample {
            pressure: Pressure::new::<pressure::hectopascal>(pressure),
            sigma: Pressure::new::<pressure::pascal>(PRESSURE_SIGMA),
        }
    })?;
    let (mag, bad_fields) = read_optional(&folder.join("Magnetometer.csv"), AXES, origin, |[x, y, z]| MagSample {
        field: Vec3::imu_axes::<magnetic_flux_density::microtesla>(x, y, z),
        sigma: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(FIELD_SIGMA),
    })?;
    Ok((Aiding { baro, mag }, bad_pressures.saturating_add(bad_fields)))
}

/// The samples in the file at `path` of a sensor that a phone may not have, in the order of time, and how many of its rows
/// cannot be used. There are none if there is no file, or if it is empty.
fn read_optional<S, const N: usize>(
    path: &Path,
    columns: [&'static str; N],
    origin: i64,
    sample: impl Fn([f64; N]) -> S,
) -> Result<(Vec<Timed<S>>, usize), ImportError> {
    let size = match fs::metadata(path) {
        Ok(file) => file.len(),
        Err(cause) if cause.kind() == ErrorKind::NotFound => 0,
        Err(cause) => return Err(io_error(path)(cause).into()),
    };
    if size == 0 {
        return Ok((Vec::new(), 0));
    }
    let (mut samples, mut unusable) = (Vec::new(), 0_usize);
    for row in rows::<i64, N>(path, columns)? {
        let Row { stamp, numbers, .. } = row?;
        match stamp {
            Some(stamp) if numbers.iter().all(|number| number.is_finite()) => samples.push(Timed {
                time: since(stamp, origin),
                value: sample(numbers),
            }),
            _ => unusable = unusable.saturating_add(1),
        }
    }
    Ok((in_order(samples), unusable))
}
