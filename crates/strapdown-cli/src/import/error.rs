//! What can go wrong in an import.

use std::path::PathBuf;

use strapdown::uom::si::f64::{Acceleration, Time};
use strapdown::uom::si::{acceleration, time};

use super::LONGEST_FIX_OFFSET;
use super::table::SHORTEST_QUATERNION;
use crate::files::FileError;
use crate::log::LogError;

/// Why a recording could not be imported. Every message names the file.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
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
    /// A table lacks a column.
    #[error(
        "{}: it has no column `{column}`; a folder of raw Sensor Logger files needs `--from sensor-logger`",
        path.display()
    )]
    MissingTableColumn {
        /// The file.
        path: PathBuf,
        /// The column's name.
        column: &'static str,
    },
    /// Every row of a table lacks an orientation.
    #[error(
        "{}: no row has an orientation: each quaternion is blank, not finite or shorter than {}",
        path.display(),
        SHORTEST_QUATERNION
    )]
    NoOrientation {
        /// The file.
        path: PathBuf,
    },
    /// A table has too few rows to tell how far apart they are.
    #[error("{}: a table needs at least two rows, each later than the one before it", path.display())]
    TooFewRows {
        /// The file.
        path: PathBuf,
    },
    /// The time of a table's row cannot be read.
    #[error(
        "{}: line {line}: `time` is not a date and time with its offset from UTC, such as `2025-03-01 16:46:41+00:00`",
        path.display()
    )]
    Time {
        /// The file.
        path: PathBuf,
        /// The line, counted from 1.
        line: u64,
    },
    /// A stamp is too far ahead, and more than 1 % of the file's rows would be skipped for it, because
    /// they are not later.
    #[error(
        "{}: line {line}: time jumps ahead here, and {skipped} of its {rows} rows would be lost because they are not \
         later than one before them; correct the stamps that are ahead, or remove their rows, and import it again",
        path.display()
    )]
    TimeJumpsAhead {
        /// The file.
        path: PathBuf,
        /// The line of the jump that is named, counted from 1.
        line: u64,
        /// How many rows would be skipped.
        skipped: usize,
        /// How many rows the file has.
        rows: usize,
    },
    /// More than 1 % of the file's rows would be skipped, because they go back in time or share a stamp.
    #[error(
        "{}: line {line}: this row is not later than the one before it, and {skipped} of its {rows} rows would be \
         lost for that reason; put them in the order of time, each with a stamp of its own, and import it again (the \
         stamps of raw Sensor Logger files are in nanoseconds)",
        path.display()
    )]
    NotInOrder {
        /// The file.
        path: PathBuf,
        /// The line at which the fault begins that is named, counted from 1.
        line: u64,
        /// How many rows would be skipped.
        skipped: usize,
        /// How many rows the file has.
        rows: usize,
    },
    /// The fix offset is not a time that a fix can be from its stamp.
    #[error(
        "{}: a fix offset of {} s cannot be used: it is in seconds, and at most {} either way",
        path.display(),
        fix_offset.get::<time::second>(),
        LONGEST_FIX_OFFSET
    )]
    FixOffset {
        /// The table, or the folder of a Sensor Logger recording.
        path: PathBuf,
        /// The offset that was asked for.
        fix_offset: Time,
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
    /// The recording is not from a phone whose orientation can be read.
    #[error(
        "{}: `platform` is `{platform}`, but only for `android` and `ios` is it known which axes the orientation \
         refers to",
        path.display()
    )]
    Platform {
        /// The file.
        path: PathBuf,
        /// What it says.
        platform: String,
    },
    /// The app may have changed the quaternions of an iPhone.
    #[error(
        "{}: from version 1.51 on, the app changes an iPhone's quaternions if `standardisation` is on, and does not \
         say how; here `appVersion` is `{version}` and `standardisation` is `{standardisation}`",
        path.display()
    )]
    ChangedOrientation {
        /// The file.
        path: PathBuf,
        /// The version of the app, as the file has it.
        version: String,
        /// Whether the setting was on, as the file has it.
        standardisation: String,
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
    #[error(
        "{}: the mean vertical force at the start is {:.2} m/s^2, which is not gravity",
        path.display(),
        up.get::<acceleration::meter_per_second_squared>()
    )]
    NoGravity {
        /// The accelerometer's file.
        path: PathBuf,
        /// The mean force upwards.
        up: Acceleration,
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
        /// Fixes whose time, latitude, longitude or altitude cannot be used, or whose horizontal
        /// accuracy is negative, which marks the position as invalid.
        without_position: usize,
        /// Of the others, those with no IMU data around them.
        outside_imu: usize,
        /// Of the others, those without a valid speed or without a bearing.
        without_velocity: usize,
        /// Of the others, those without an orientation close enough in time.
        without_orientation: usize,
    },
    /// The log would be written into the recording, or over a file that one of its links leads to.
    #[error(
        "{}: this is inside the recording {}, or a link in it leads there, so it may not be written",
        output.display(),
        recording.display()
    )]
    OutputInside {
        /// The log that was asked for.
        output: PathBuf,
        /// The recording.
        recording: PathBuf,
    },
    /// The output is a folder, or a path that can only name one, such as `..`.
    #[error("{}: this names a folder, not a file", path.display())]
    NotAFile {
        /// The path.
        path: PathBuf,
    },
    /// Every name that the unfinished log could have is taken.
    #[error(
        "{}: this file and {others} more like it exist; remove those that imports left when they were killed",
        path.display()
    )]
    NoFreeName {
        /// The first of the names.
        path: PathBuf,
        /// How many others were tried.
        others: u32,
    },
    /// The log could not be written.
    #[error(transparent)]
    Log(#[from] LogError),
}

impl From<FileError> for ImportError {
    fn from(error: FileError) -> Self {
        match error {
            FileError::Io { path, cause } => Self::Io { path, cause },
            FileError::NotAFile { path } => Self::NotAFile { path },
            FileError::NoFreeName { path, others } => Self::NoFreeName { path, others },
        }
    }
}
