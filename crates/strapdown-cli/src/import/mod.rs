//! Importers: recordings turned into [logs](crate::log).
//!
//! An importer reads a recording and writes it as one or more runs. Each run is a start state and
//! the sensor events after it: IMU increments, gaps and GNSS fixes.
//!
//! # Rules that every importer shares
//!
//! - **Holes in the IMU data:** one of up to 1 s becomes a gap. A longer one ends the run, and a new
//!   one starts after it.
//! - **Start:** a run starts from its first fix that has a position, a ground velocity and an
//!   orientation within 1 s, and that has IMU data around it. It starts at the first IMU stamp at or
//!   after that fix. IMU data without such a fix are left out. The standard deviation of the start's
//!   position, in every direction, is the larger of the fix's two accuracies.
//! - **Dropped fixes:** those that no run can use, because they have no position or come before a
//!   run's start, after its last IMU stamp or inside a hole that ends it.
//! - **Velocity:** a negative speed or bearing means that the receiver had none.
//! - **Accuracy:** taken as one standard deviation. A missing one counts as 15 m horizontally, 1000 m
//!   vertically and 100 m/s. So does one of exactly 0, which is what Android gives where it has none.
//!   Nothing is taken to be better than 1 mm and 0.1 m/s.
//! - **Invalid values:** a negative accuracy says that the value itself is invalid. With a negative
//!   horizontal accuracy the fix has no position, and with a negative accuracy of the speed it has no
//!   velocity. A negative vertical accuracy counts as 1000 m.
//! - **Invalid places:** a fix has no position either if its latitude is beyond 90 degrees or its
//!   longitude beyond 180 either way, if one of its coordinates is not finite, or if its height puts it
//!   within 50 km of the Earth's centre.
//! - **Sign of the force:** if the accelerometer reads gravity upside down at the start, every force
//!   is negated.
//! - **Order:** events come in the order in which they became available, the IMU's first when two
//!   come at once. A gap is available when the data resume.
//! - **Rows out of order:** of the gyroscope and the accelerometer, or of a table, a row that is not
//!   later than the one before it is skipped and counted. If that would cost more than 1 % of a file's
//!   rows, the import is refused: one stamp that is too far ahead can cost most of a recording. So no
//!   row may be out of order in a file of fewer than 100.
//! - **Fix offset:** some receivers stamp their fixes late. An offset of at most 10 s either way, 0
//!   by default, is added to the stamp of each fix before any of these rules. The log notes one that
//!   isn't 0.

mod csv_file;
mod error;
mod order;
mod output;
mod sensor_logger;
mod table;

use std::fmt;
use std::path::{Path, PathBuf};

use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Time, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, time, velocity};
use strapdown::{
    Body, Covariance, FixVelocity, Geodetic, GnssFix, ImuIncrement, LatitudeLongitude, LinearAcceleration,
    LinearVelocity, Micros, Ned, Rot, SensorEvent, SensorSample, StartBiases, StartSigmas, StartState, Vec3,
};
use strapdown_physics::VehicleId;

use crate::log::{LogItem, LogWriter};

pub use error::ImportError;
pub use output::to_file;
pub use sensor_logger::{SensorLoggerOptions, sensor_logger};
pub use table::{Stamps, TableOptions, table};

/// What the IMU measured in a `folder` of the Sensor Logger app, from one sample to the next. `None` is a hole. It needs
/// only the files of the gyroscope and the accelerometer.
///
/// # Errors
///
/// Returns an [`ImportError`] as [`sensor_logger()`] does for these files.
pub(crate) fn imu_of_sensor_logger(
    folder: &Path,
) -> Result<impl Iterator<Item = Option<ImuIncrement>> + use<>, ImportError> {
    Ok(sensor_logger::imu(folder)?.into_iter().map(|piece| piece.increment))
}

/// The longest hole in the IMU data that becomes a gap, in microseconds.
const LONGEST_GAP: i64 = 1_000_000;
/// How far from a run's start its orientation may have been measured, in microseconds.
const ORIENTATION_REACH: i64 = 1_000_000;
/// The standard deviation of a run's starting heading, in rad.
///
/// The heading comes from the phone's compass, which is inside a vehicle. On 28 phone recordings, the
/// first five minutes of IMU data against GNSS put its error at 40 degrees RMS on iPhones and 62 to 66
/// on Android phones, which is 0.7 to 1.15 rad.
const HEADING_SIGMA: f64 = 1.0;
/// How many samples the sign of the force is taken from.
const SIGN_SAMPLES: usize = 400;
/// The least vertical force that can be gravity, in m/s^2: half of standard gravity.
const LEAST_GRAVITY: f64 = 0.5 * 9.806_65;
/// The longest time that a fix can be from its stamp, in seconds. A longer one is a mistake, such as
/// an offset in milliseconds.
const LONGEST_FIX_OFFSET: f64 = 10.0;

/// What stands in for an accuracy that a receiver did not give, and the best one believed.
struct AccuracyLimits {
    missing: f64,
    floor: f64,
}

const HORIZONTAL: AccuracyLimits = AccuracyLimits {
    missing: 15.0,
    floor: 1e-3,
};
const VERTICAL: AccuracyLimits = AccuracyLimits {
    missing: 1000.0,
    floor: 1e-3,
};
const SPEED: AccuracyLimits = AccuracyLimits {
    missing: 100.0,
    floor: 0.1,
};

/// What an import wrote, and what it left out.
///
/// It prints as one line per count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImportSummary {
    /// IMU increments written. Those outside every run are not counted.
    pub imu_samples: usize,
    /// Fixes written as events. The fix that a run starts from is not one of them.
    pub fixes: usize,
    /// Gaps written.
    pub gaps: usize,
    /// Runs written.
    pub segments: usize,
    /// Fixes that no run could use.
    pub dropped_fixes: usize,
    /// Rows passed over because they were not later than the row before them: of the gyroscope and
    /// the accelerometer, or of a table.
    pub skipped_samples: usize,
    /// Whether the accelerometer read gravity upside down, so that every force was negated.
    pub force_sign_flipped: bool,
}

impl fmt::Display for ImportSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "segments: {}", self.segments)?;
        writeln!(f, "IMU samples: {}", self.imu_samples)?;
        writeln!(f, "gaps: {}", self.gaps)?;
        writeln!(f, "GNSS fixes: {}", self.fixes)?;
        writeln!(f, "dropped fixes: {}", self.dropped_fixes)?;
        writeln!(f, "skipped samples: {}", self.skipped_samples)?;
        let flipped = if self.force_sign_flipped { "yes" } else { "no" };
        write!(f, "force sign flipped: {flipped}")
    }
}

/// The IMU data between two stamps that follow each other. Times are in microseconds from the
/// recording's first IMU stamp.
struct ImuPiece {
    start: i64,
    end: i64,
    /// What the IMU measured, or `None` if this is a hole.
    increment: Option<ImuIncrement>,
}

impl ImuPiece {
    /// Whether this is a hole that no run may cross.
    const fn ends_the_run(&self) -> bool {
        self.increment.is_none() && self.end.saturating_sub(self.start) > LONGEST_GAP
    }

    /// This piece as an event.
    fn event(&self) -> SensorEvent {
        let (start, end) = (micros(self.start), micros(self.end));
        let (measured_at, sample) = self
            .increment
            .map_or((start, SensorSample::ImuGap { until: end }), |increment| {
                (end, SensorSample::Imu(increment))
            });
        SensorEvent {
            measured_at,
            available_at: end,
            sample,
        }
    }
}

/// `fix_offset` in microseconds, to the nearest one. `path` is the recording, which the error names.
fn offset_in_microseconds(path: &Path, fix_offset: Time) -> Result<i64, ImportError> {
    let seconds = fix_offset.get::<time::second>();
    // Not true of a NaN.
    let within = seconds.abs() <= LONGEST_FIX_OFFSET;
    let size = Micros::from_seconds(seconds.abs()).and_then(|size| i64::try_from(size.0).ok());
    let offset = size.map(|size| if seconds < 0.0 { size.saturating_neg() } else { size });
    offset.filter(|_| within).ok_or_else(|| ImportError::FixOffset {
        path: path.to_owned(),
        fix_offset,
    })
}

/// `time`, which is not before the first IMU stamp, as a time of the log.
const fn micros(time: i64) -> Micros {
    Micros(time.unsigned_abs())
}

/// Something measured at a time, in microseconds from the recording's first IMU stamp. The time is
/// negative if it was measured before that.
#[derive(Clone, Copy)]
struct Timed<S> {
    time: i64,
    value: S,
}

/// The value measured closest to `time`. `values` must be in the order of their times.
fn nearest<S>(values: &[Timed<S>], time: i64) -> Option<&Timed<S>> {
    let (before, after) = values.split_at_checked(values.partition_point(|value| value.time < time))?;
    [before.last(), after.first()]
        .into_iter()
        .flatten()
        .min_by_key(|value| value.time.abs_diff(time))
}

/// What a receiver reports with a fix. A number that it left out is NaN.
struct FixReport {
    /// In degrees.
    latitude: f64,
    /// In degrees.
    longitude: f64,
    /// Above the ellipsoid, in metres.
    height: f64,
    /// In metres.
    horizontal_accuracy: f64,
    /// In metres.
    vertical_accuracy: f64,
    /// In m/s.
    speed: f64,
    /// The direction of travel, in degrees from north towards east.
    bearing: f64,
    /// In m/s.
    speed_accuracy: f64,
}

impl FixReport {
    /// The fix, or `None` if it has no usable position.
    fn to_fix(&self) -> Option<GnssFix> {
        // The first does not hold for a NaN. A missing accuracy is NaN, and does not make the position
        // invalid.
        let on_earth = self.longitude.abs() <= 180.0;
        if !on_earth || self.horizontal_accuracy < 0.0 {
            return None;
        }
        // Fails if the latitude is beyond 90 degrees, or if one of the three is not finite.
        let place = Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(self.latitude),
                longitude: Angle::new::<angle::degree>(self.longitude),
            },
            Length::new::<length::meter>(self.height),
        );
        let position = place.ok()?.to_ecef();
        // Fails within 50 km of the Earth's centre, which only a height far below the ground gives.
        Geodetic::from_ecef(&position).ok()?;
        let horizontal = deviation(self.horizontal_accuracy, &HORIZONTAL);
        let vertical = deviation(self.vertical_accuracy, &VERTICAL);
        let deviations = [horizontal, horizontal, vertical];
        Some(GnssFix {
            position,
            position_covariance: Covariance::from_standard_deviations::<length::meter>(deviations),
            velocity: self.velocity(),
        })
    }

    fn velocity(&self) -> FixVelocity {
        let (Some(speed), Some(bearing)) = (reported(self.speed), reported(self.bearing)) else {
            return FixVelocity::None;
        };
        if self.speed_accuracy < 0.0 {
            return FixVelocity::None;
        }
        let (east, north) = bearing.to_radians().sin_cos();
        let deviation = deviation(self.speed_accuracy, &SPEED);
        FixVelocity::Ground {
            north: Velocity::new::<velocity::meter_per_second>(north * speed),
            east: Velocity::new::<velocity::meter_per_second>(east * speed),
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([deviation; 2]),
        }
    }
}

/// A number that a receiver gave. It writes a negative one, or none, if it has none that is valid.
fn reported(number: f64) -> Option<f64> {
    Some(number).filter(|number| number.is_finite() && *number >= 0.0)
}

/// The standard deviation that an `accuracy` stands for. One of exactly 0 is missing: Android gives that
/// where it has none.
fn deviation(accuracy: f64, limits: &AccuracyLimits) -> f64 {
    reported(accuracy)
        .filter(|sigma| *sigma > 0.0)
        .unwrap_or(limits.missing)
        .max(limits.floor)
}

/// Whether the accelerometer whose file is `path` reads gravity upside down: at rest it should read
/// a force upwards. `samples` are forces with the orientation at the time, from the start of the
/// recording. The mean of the first 400 decides.
fn force_is_reversed(
    path: &Path,
    samples: impl Iterator<Item = (Vec3<Body, LinearAcceleration>, Rot<Body, Ned>)>,
) -> Result<bool, ImportError> {
    let upwards: Vec<f64> = samples
        .take(SIGN_SAMPLES)
        .map(|(force, attitude)| -(attitude * force).get::<acceleration::meter_per_second_squared>().z)
        .collect();
    let up = upwards.iter().sum::<f64>() / upwards.len() as f64;
    // Not true of a NaN.
    if up.abs() >= LEAST_GRAVITY {
        Ok(up < 0.0)
    } else {
        Err(ImportError::NoGravity {
            path: path.to_owned(),
            up: Acceleration::new::<acceleration::meter_per_second_squared>(up),
        })
    }
}

/// A recording as an importer has read it. [`write_runs`] writes it to a log.
struct Recording {
    /// The IMU data. Each piece starts where the one before it ends, and the first one at zero or
    /// later.
    imu: Vec<ImuPiece>,
    /// The orientation, in the order of time.
    attitudes: Vec<Timed<Rot<Body, Ned>>>,
    /// The file that the fixes are from.
    fix_path: PathBuf,
    /// The fixes that have a position, in the order of time.
    fixes: Vec<Timed<GnssFix>>,
    /// How many fixes have no position.
    fixes_without_position: usize,
    /// What was added to the time of each fix, in microseconds.
    fix_offset: i64,
}

/// Why fixes could not start a run.
#[derive(Default)]
struct Refused {
    without_velocity: usize,
    without_orientation: usize,
}

/// Where a run starts.
struct RunStart {
    state: StartState,
    /// The index of the first piece of IMU data after the start.
    piece: usize,
    /// The index of the fix that the run starts from.
    fix: usize,
}

/// The only vehicle of a recording.
const VEHICLE: VehicleId = VehicleId(0);

/// Divides `recording` into runs and writes them. The fields of the summary that are not about runs
/// are left for the caller.
fn write_runs(recording: &Recording, out: &mut LogWriter) -> Result<ImportSummary, ImportError> {
    if recording.fix_offset != 0 {
        out.note_fix_offset(recording.fix_offset)?;
    }
    let mut summary = ImportSummary::default();
    let mut refused = Refused::default();
    for pieces in recording.imu.split(ImuPiece::ends_the_run) {
        if let Some(start) = find_start(recording, pieces, &mut refused) {
            write_run(recording, pieces, &start, out, &mut summary)?;
        }
    }
    let fixes = recording.fixes.len().saturating_add(recording.fixes_without_position);
    let used = summary.fixes.saturating_add(summary.segments);
    summary.dropped_fixes = fixes.saturating_sub(used);
    if summary.segments > 0 {
        return Ok(summary);
    }
    let Refused {
        without_velocity,
        without_orientation,
    } = refused;
    Err(ImportError::NoStart {
        path: recording.fix_path.clone(),
        fixes,
        without_position: recording.fixes_without_position,
        outside_imu: recording
            .fixes
            .len()
            .saturating_sub(without_velocity)
            .saturating_sub(without_orientation),
        without_velocity,
        without_orientation,
    })
}

/// The start of the run over `pieces`: its first fix that can start one.
fn find_start(recording: &Recording, pieces: &[ImuPiece], refused: &mut Refused) -> Option<RunStart> {
    let first_stamp = pieces.first()?.start;
    let from = recording.fixes.partition_point(|fix| fix.time < first_stamp);
    for (index, fix) in recording.fixes.iter().enumerate().skip(from) {
        // The run starts at the first stamp that is not before the fix. The last stamp is no start,
        // since no IMU data follow it.
        let piece = pieces.partition_point(|piece| piece.start < fix.time);
        let time = pieces.get(piece)?.start;
        // The fix is inside the piece before that stamp, unless it is at the stamp. The position of
        // one inside a gap would be out of date by the time the data resume.
        let around = piece.checked_sub(1).and_then(|before| pieces.get(before));
        if fix.time < time && around.is_some_and(|piece| piece.increment.is_none()) {
            continue;
        }
        let FixVelocity::Ground { north, east, .. } = fix.value.velocity else {
            refused.without_velocity = refused.without_velocity.saturating_add(1);
            continue;
        };
        let attitude = nearest(&recording.attitudes, time)
            .filter(|attitude| attitude.time.abs_diff(time) <= ORIENTATION_REACH.unsigned_abs());
        let Some(attitude) = attitude else {
            refused.without_orientation = refused.without_orientation.saturating_add(1);
            continue;
        };
        // A phone reports no vertical speed.
        let velocity = Vec3::north_east_down::<velocity::meter_per_second>(
            north.get::<velocity::meter_per_second>(),
            east.get::<velocity::meter_per_second>(),
            0.0,
        );
        let state = start_state(micros(time), &fix.value, velocity, attitude.value)?;
        return Some(RunStart {
            state,
            piece,
            fix: index,
        });
    }
    None
}

/// The state at `time` of a run that starts from `fix` with this velocity and attitude. `None` if the fix has
/// no latitude, which [`FixReport::to_fix`] rules out.
fn start_state(
    time: Micros,
    fix: &GnssFix,
    velocity: Vec3<Ned, LinearVelocity>,
    attitude: Rot<Body, Ned>,
) -> Option<StartState> {
    let ned_to_ecef = Geodetic::from_ecef(&fix.position).ok()?.ned_to_ecef();
    // One number holds for every direction, so it must cover the worst one.
    let variance = fix.position_covariance.si().diagonal().max();
    Some(StartState {
        time,
        position: fix.position,
        velocity: ned_to_ecef * velocity,
        attitude: ned_to_ecef * attitude,
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(variance.sqrt()),
            velocity: Velocity::new::<velocity::meter_per_second>(1.0),
            tilt: Angle::new::<angle::radian>(0.3),
            heading: Angle::new::<angle::radian>(HEADING_SIGMA),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.1),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(3.2e-3),
            // A recording doesn't say how good its barometer and its magnetometer are. The log leaves these out.
            baro_bias: Length::default(),
            mag_bias: MagneticFluxDensity::default(),
        },
    })
}

/// Writes the run over `pieces` from `start`, and adds what it wrote to `summary`.
fn write_run(
    recording: &Recording,
    pieces: &[ImuPiece],
    start: &RunStart,
    out: &mut LogWriter,
    summary: &mut ImportSummary,
) -> Result<(), ImportError> {
    out.write(VEHICLE, &LogItem::Start(start.state))?;
    summary.segments = summary.segments.saturating_add(1);
    let mut fixes = recording
        .fixes
        .iter()
        .skip(start.fix.saturating_add(1))
        .skip_while(|fix| micros(fix.time) < start.state.time)
        .peekable();
    let mut write_fix = |fix: &Timed<GnssFix>, out: &mut LogWriter| {
        summary.fixes = summary.fixes.saturating_add(1);
        let time = micros(fix.time);
        out.write(
            VEHICLE,
            &LogItem::Event(SensorEvent {
                measured_at: time,
                available_at: time,
                sample: SensorSample::Gnss(fix.value),
            }),
        )
    };
    let mut last_stamp = 0;
    for piece in pieces.iter().skip(start.piece) {
        while let Some(fix) = fixes.next_if(|fix| fix.time < piece.end) {
            write_fix(fix, out)?;
        }
        out.write(VEHICLE, &LogItem::Event(piece.event()))?;
        if piece.increment.is_some() {
            summary.imu_samples = summary.imu_samples.saturating_add(1);
        } else {
            summary.gaps = summary.gaps.saturating_add(1);
        }
        last_stamp = piece.end;
    }
    while let Some(fix) = fixes.next_if(|fix| fix.time <= last_stamp) {
        write_fix(fix, out)?;
    }
    Ok(())
}
