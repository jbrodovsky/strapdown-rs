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
//!   after that fix. IMU data without such a fix are left out.
//! - **Dropped fixes:** those that no run can use, because they have no position or come before a
//!   run's start, after its last IMU stamp or inside a hole that ends it.
//! - **Velocity:** a negative speed or bearing means that the receiver had none.
//! - **Accuracy:** taken as one standard deviation. A missing one, which can also be written as a
//!   negative number, counts as 15 m horizontally, 1000 m vertically and 100 m/s. Nothing is taken to
//!   be better than 1 mm and 0.1 m/s.
//! - **Sign of the force:** if the accelerometer reads gravity upside down at the start, every force
//!   is negated.
//! - **Order:** events come in the order in which they became available, the IMU's first when two
//!   come at once. A gap is available when the data resume.

mod sensor_logger;

use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use strapdown::nalgebra::{Matrix2, Matrix3, Vector2, Vector3};
use strapdown::{
    Body, FixVelocity, Geodetic, GnssFix, ImuIncrement, Micros, Ned, Rot, SensorEvent, SensorSample, StartSigmas,
    StartState, Vec3,
};

use crate::log::{LogError, LogItem, LogWriter};

pub use sensor_logger::sensor_logger;

/// The longest hole in the IMU data that becomes a gap, in microseconds.
const LONGEST_GAP: i64 = 1_000_000;
/// How far from a run's start its orientation may have been measured, in microseconds.
const ORIENTATION_REACH: i64 = 1_000_000;
/// How many samples the sign of the force is taken from.
const SIGN_SAMPLES: usize = 400;
/// The least vertical force that can be gravity, in m/s^2: half of standard gravity.
const LEAST_GRAVITY: f64 = 0.5 * 9.806_65;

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
    /// Gyroscope and accelerometer rows passed over because they were not later than the row before
    /// them.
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

/// Why a recording could not be imported. Every message names the file.
#[derive(Debug, thiserror::Error)]
pub enum ImportError {
    /// A file or folder could not be opened, read, renamed or removed.
    #[error("{}: {cause}", path.display())]
    Io {
        /// The file or folder.
        path: PathBuf,
        /// What the operating system said.
        cause: std::io::Error,
    },
    /// A file could not be read as CSV.
    #[error("{}: cannot read it as CSV: {cause}", path.display())]
    Csv {
        /// The file.
        path: PathBuf,
        /// What the CSV library said.
        cause: csv::Error,
    },
    /// A CSV file lacks a column.
    #[error("{}: it has no column `{column}`", path.display())]
    MissingColumn {
        /// The file.
        path: PathBuf,
        /// The column's name.
        column: &'static str,
    },
    /// A CSV file has no rows.
    #[error("{}: it has no rows", path.display())]
    Empty {
        /// The file.
        path: PathBuf,
    },
    /// A cell that is needed is empty or not a finite number.
    #[error("{}: line {line}: `{column}` is not a finite number", path.display())]
    Number {
        /// The file.
        path: PathBuf,
        /// The line, counted from 1.
        line: u64,
        /// The column's name.
        column: &'static str,
    },
    /// The four numbers of a quaternion are all about zero.
    #[error("{}: line {line}: the quaternion is zero, which is no orientation", path.display())]
    Orientation {
        /// The file.
        path: PathBuf,
        /// The line, counted from 1.
        line: u64,
    },
    /// The accelerometer and the gyroscope were never recorded at the same time.
    #[error("{}: no gyroscope sample falls between two of its samples at most 0.1 s apart", path.display())]
    NoForce {
        /// The accelerometer's file.
        path: PathBuf,
    },
    /// The vertical force at the start of the recording is too small to tell which way it points.
    #[error("{}: the mean vertical force at the start is {up:.2} m/s^2, which is not gravity", path.display())]
    NoGravity {
        /// The accelerometer's file.
        path: PathBuf,
        /// The mean force upwards, in m/s^2.
        up: f64,
    },
    /// No fix could start a run.
    #[error(
        "{}: no run can start: of {fixes} fixes, {without_position} have no position, {outside_imu} lie outside \
         the IMU data or in a gap, {without_velocity} have no speed and bearing, and {without_orientation} have \
         no orientation within 1 s",
        path.display()
    )]
    NoStart {
        /// The file of the fixes.
        path: PathBuf,
        /// How many fixes it has.
        fixes: usize,
        /// Fixes whose time, latitude, longitude or altitude cannot be used.
        without_position: usize,
        /// Of the others, those with no IMU data around them.
        outside_imu: usize,
        /// Of the others, those without a speed or without a bearing.
        without_velocity: usize,
        /// Of the others, those without an orientation close enough in time.
        without_orientation: usize,
    },
    /// The log would be written into the recording.
    #[error("{}: this is inside the recording {}, where nothing may be written", output.display(), recording.display())]
    OutputInside {
        /// The log that was asked for.
        output: PathBuf,
        /// The recording.
        recording: PathBuf,
    },
    /// The output is a path that names no file, such as `..`.
    #[error("{}: this does not name a file", path.display())]
    NotAFile {
        /// The path.
        path: PathBuf,
    },
    /// The log could not be written.
    #[error(transparent)]
    Log(#[from] LogError),
}

/// Makes an [`ImportError::Io`] about `path`.
fn io_error(path: &Path) -> impl FnOnce(std::io::Error) -> ImportError {
    let path = path.to_owned();
    move |cause| ImportError::Io { path, cause }
}

/// Runs `import` and puts the log it writes at `output`, replacing any file there. The log appears
/// there only once it is complete.
///
/// Until then it is in a file beside `output`, called `<output>.partial`. If the import fails, that
/// file is removed and `output` is left as it was. A process that is killed leaves the partial file
/// behind, and the next import to the same output replaces it.
///
/// `recording` is the file or folder that `import` reads. An `output` that is inside it, also by way
/// of `..` or a symbolic link, is refused before anything is written.
///
/// # Errors
///
/// Returns an [`ImportError`] if `output` is inside `recording`, if its folder does not exist, if the
/// log cannot be written, or if `import` fails.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown_cli::import;
///
/// let folder = Path::new("2025-06-08_20-39-13");
/// let summary = import::to_file(folder, Path::new("drive.mcap"), |out| import::sensor_logger(folder, out))?;
/// println!("{summary}");
/// # Ok::<(), import::ImportError>(())
/// ```
pub fn to_file(
    recording: &Path,
    output: &Path,
    import: impl FnOnce(&mut LogWriter) -> Result<ImportSummary, ImportError>,
) -> Result<ImportSummary, ImportError> {
    refuse_inside(recording, output)?;
    let mut partial = OsString::from(output);
    partial.push(".partial");
    let partial = PathBuf::from(partial);
    // Creating a file writes through a link, which could lead into the recording. Removing it does
    // not.
    match fs::remove_file(&partial) {
        Err(cause) if cause.kind() != ErrorKind::NotFound => return Err(io_error(&partial)(cause)),
        _ => {}
    }
    let imported = write_log(&partial, import).and_then(|summary| {
        fs::rename(&partial, output).map_err(io_error(output))?;
        Ok(summary)
    });
    if imported.is_err() {
        // There may be nothing to remove, and the first error is the one to report.
        fs::remove_file(&partial).ok();
    }
    imported
}

/// Runs `import` on a new log at `path`, and closes the log.
fn write_log(
    path: &Path,
    import: impl FnOnce(&mut LogWriter) -> Result<ImportSummary, ImportError>,
) -> Result<ImportSummary, ImportError> {
    let mut writer = LogWriter::create(path)?;
    let summary = import(&mut writer)?;
    writer.finish()?;
    Ok(summary)
}

/// Fails if `output` is `recording` or anything inside it.
fn refuse_inside(recording: &Path, output: &Path) -> Result<(), ImportError> {
    let name = output.file_name().ok_or_else(|| ImportError::NotAFile {
        path: output.to_owned(),
    })?;
    let folder = match output.parent() {
        Some(parent) if parent != Path::new("") => parent,
        _ => Path::new("."),
    };
    let real_folder = folder.canonicalize().map_err(io_error(folder))?;
    let real_recording = match recording.canonicalize() {
        Ok(real) => real,
        // Nothing can be inside it, and the importer says better what is missing.
        Err(cause) if cause.kind() == ErrorKind::NotFound => return Ok(()),
        Err(cause) => return Err(io_error(recording)(cause)),
    };
    // The output itself can be a link that leads into the recording.
    let linked = output
        .canonicalize()
        .is_ok_and(|real| real.starts_with(&real_recording));
    if linked || real_folder.join(name).starts_with(&real_recording) {
        return Err(ImportError::OutputInside {
            output: output.to_owned(),
            recording: recording.to_owned(),
        });
    }
    Ok(())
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
        // Neither holds for a NaN.
        if !(self.latitude.abs() <= 90.0 && self.longitude.abs() <= 180.0) {
            return None;
        }
        let position = Geodetic::from_degrees(self.latitude, self.longitude, self.height).to_ecef();
        // Fails if the height is not finite, or at the Earth's centre.
        Geodetic::from_ecef(&position).ok()?;
        let horizontal = variance(self.horizontal_accuracy, &HORIZONTAL);
        let vertical = variance(self.vertical_accuracy, &VERTICAL);
        Some(GnssFix {
            position,
            position_covariance: Matrix3::from_diagonal(&Vector3::new(horizontal, horizontal, vertical)),
            velocity: self.velocity(),
        })
    }

    fn velocity(&self) -> FixVelocity {
        let (Some(speed), Some(bearing)) = (reported(self.speed), reported(self.bearing)) else {
            return FixVelocity::None;
        };
        let (east, north) = bearing.to_radians().sin_cos();
        FixVelocity::Ground {
            north_east: Vector2::new(north, east) * speed,
            covariance: Matrix2::from_diagonal_element(variance(self.speed_accuracy, &SPEED)),
        }
    }
}

/// A number that a receiver gave. It writes a negative one, or none, for one that it does not have.
fn reported(number: f64) -> Option<f64> {
    Some(number).filter(|number| number.is_finite() && *number >= 0.0)
}

fn variance(accuracy: f64, limits: &AccuracyLimits) -> f64 {
    let sigma = reported(accuracy).unwrap_or(limits.missing).max(limits.floor);
    sigma * sigma
}

/// Whether the accelerometer whose file is `path` reads gravity upside down: at rest it should read
/// a force upwards. `samples` are forces with the orientation at the time, from the start of the
/// recording. The mean of the first 400 decides.
fn force_is_reversed(
    path: &Path,
    samples: impl Iterator<Item = (Vec3<Body>, Rot<Body, Ned>)>,
) -> Result<bool, ImportError> {
    let upwards: Vec<f64> = samples
        .take(SIGN_SAMPLES)
        .map(|(force, attitude)| -(attitude * force).raw().z)
        .collect();
    let up = upwards.iter().sum::<f64>() / upwards.len() as f64;
    // Not true of a NaN.
    if up.abs() >= LEAST_GRAVITY {
        Ok(up < 0.0)
    } else {
        Err(ImportError::NoGravity {
            path: path.to_owned(),
            up,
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

/// Divides `recording` into runs and writes them. The fields of the summary that are not about runs
/// are left for the caller.
fn write_runs(recording: &Recording, out: &mut LogWriter) -> Result<ImportSummary, ImportError> {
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
        let FixVelocity::Ground { north_east, .. } = fix.value.velocity else {
            refused.without_velocity = refused.without_velocity.saturating_add(1);
            continue;
        };
        let attitude = nearest(&recording.attitudes, time)
            .filter(|attitude| attitude.time.abs_diff(time) <= ORIENTATION_REACH.unsigned_abs());
        let Some(attitude) = attitude else {
            refused.without_orientation = refused.without_orientation.saturating_add(1);
            continue;
        };
        let state = start_state(micros(time), &fix.value, north_east, attitude.value)?;
        return Some(RunStart {
            state,
            piece,
            fix: index,
        });
    }
    None
}

/// The state at `time` of a run that starts from `fix`. `None` if the fix has no latitude, which
/// [`FixReport::to_fix`] rules out.
fn start_state(time: Micros, fix: &GnssFix, north_east: Vector2<f64>, attitude: Rot<Body, Ned>) -> Option<StartState> {
    let ned_to_ecef = Geodetic::from_ecef(&fix.position).ok()?.ned_to_ecef();
    Some(StartState {
        time,
        position: fix.position,
        // A phone reports no vertical speed.
        velocity: ned_to_ecef * Vec3::new(north_east.x, north_east.y, 0.0),
        attitude: ned_to_ecef * attitude,
        sigmas: StartSigmas {
            position: fix.position_covariance.m11.sqrt(),
            velocity: 1.0,
            tilt: 0.3,
            heading: 0.3,
            accel_bias: 0.1,
            gyro_bias: 3.2e-3,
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
    out.write(&LogItem::Start(start.state))?;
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
        out.write(&LogItem::Event(SensorEvent {
            measured_at: time,
            available_at: time,
            sample: SensorSample::Gnss(fix.value),
        }))
    };
    let mut last_stamp = 0;
    for piece in pieces.iter().skip(start.piece) {
        while let Some(fix) = fixes.next_if(|fix| fix.time < piece.end) {
            write_fix(fix, out)?;
        }
        out.write(&LogItem::Event(piece.event()))?;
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
