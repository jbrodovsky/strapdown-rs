//! Tables of the kind that v1 replayed: a phone recording resampled into one CSV file, with a fixed
//! spacing between its rows.

use std::iter;
use std::path::Path;

use jiff::Timestamp;
use strapdown::{Body, ImuIncrement, Micros, Ned, Rot, Vec3};

use super::csv_file::{EastNorthUp, FIX_COLUMNS, Row, east_north_up_to_ned, in_order, quaternion, rows};
use super::{FixReport, ImportError, ImportSummary, ImuPiece, Recording, Timed, force_is_reversed, micros, write_runs};
use crate::log::LogWriter;

/// The columns of the IMU and the orientation, in every row.
const IMU_COLUMNS: [&str; 10] = [
    "gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z", "qw", "qx", "qy", "qz",
];
/// How many columns are read besides the time.
const COLUMNS: usize = IMU_COLUMNS.len() + FIX_COLUMNS.len();
/// A spacing over this many times the median one is a hole.
const HOLE: i64 = 3;

/// Which end of its interval a row's stamp is at.
///
/// Each row of a table holds averages over an interval, and the table does not say which. The files
/// that came with v1 are stamped at the start. Files that the `memsnav` package made since
/// 2026-12-22 are stamped at the end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stamps {
    /// A row covers from its stamp to the next row's.
    Start,
    /// A row covers from the previous row's stamp to its own.
    End,
}

/// How to read a table. It says neither by itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TableOptions {
    /// Which end of its interval each row's stamp is at.
    pub stamps: Stamps,
    /// How long after its row's stamp each fix was measured, in seconds. It may be negative.
    pub fix_offset: f64,
}

/// What one row says.
struct TableRow {
    /// In microseconds since 1970.
    stamp: i64,
    /// The mean rate over the row's interval, in rad/s.
    rate: Vec3<Body>,
    /// The mean specific force over the row's interval, in m/s^2.
    force: Vec3<Body>,
    attitude: Rot<Body, Ned>,
    /// The fix, if the row has one. It need not be usable.
    fix: Option<FixReport>,
}

/// The time that a row covers, in microseconds from the start of the first row's interval.
#[derive(Clone, Copy)]
struct Interval {
    start: i64,
    end: i64,
}

/// Imports the table in the file `csv` into `out`. The file is only read.
///
/// The columns may be in any order, and others are ignored:
///
/// | Column | Used for |
/// |---|---|
/// | `time` | A date and time with its offset from UTC, such as `2025-03-01 16:46:41+00:00`, with or without a fraction of a second |
/// | `gyro_x`, `gyro_y`, `gyro_z` | The mean angular rate over the row, in rad/s |
/// | `acc_x`, `acc_y`, `acc_z` | The mean specific force over the row, gravity included, in m/s^2 |
/// | `qw`, `qx`, `qy`, `qz` | The orientation, as a rotation to east, north, up |
/// | `latitude`, `longitude`, `altitude` | The fix, in degrees and metres above the ellipsoid |
/// | `horizontalAccuracy`, `verticalAccuracy` | Its accuracy, in metres |
/// | `speed`, `bearing`, `speedAccuracy` | Its velocity over the ground, in m/s and degrees |
///
/// The `roll`, `pitch` and `yaw` columns of v1's tables are not read: they use another convention.
///
/// **The quaternion is read as Android reports it**, since a table does not say which phone made it.
/// An iPhone's quaternions turn into north, west, up, so a table made from an iPhone recording must
/// not be imported this way. Its raw recording can be, with [`sensor_logger`](super::sensor_logger).
///
/// # Times
///
/// Each row's increment is its mean rate and force times the length of its interval. With
/// [`Stamps::Start`] that is from its stamp to the next row's, and with [`Stamps::End`] from the
/// previous row's stamp to its own. Where the spacing of two rows is over 3 times the median one (of
/// an even number, the lower of the two in the middle), there is a hole: the row beside it on the
/// open side covers one median spacing, as the last row does, or with [`Stamps::End`] the first. What
/// is left is a gap, or ends the run if it is over 1 s.
///
/// Time zero is the start of the first row's interval. A row's orientation counts as measured at
/// the middle of its interval, and its fix at its stamp plus
/// [`fix_offset`](TableOptions::fix_offset). Times are whole microseconds.
///
/// A row that is not later than the row before it is skipped and counted. A row has no fix if its
/// latitude, longitude or altitude is blank or not finite, and no dropped fix is counted for it. See
/// the [module](super) for the rules on fixes, runs and gaps.
///
/// A table that was made by averaging the quaternions of the samples in each row, as v1's were, has a
/// poor orientation in a row where their sign changes. One that comes out as zero is refused, and any
/// other is taken as it is, although it can be far off. It matters at the start of a run.
///
/// Nothing is written to `out` if the file cannot be read.
///
/// # Errors
///
/// Returns an [`ImportError`] that names the file if the fix offset is not finite, if the file cannot
/// be read, lacks a column or has fewer than two rows, if a cell of the time, the gyroscope, the
/// accelerometer or the orientation cannot be read, if a quaternion is zero, if the force at the
/// start is not about that of gravity, if no fix can start a run, or if the log cannot be written.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown_cli::import::{self, Stamps, TableOptions};
///
/// let csv = Path::new("2025-03-01_16-46-39.csv");
/// let options = TableOptions { stamps: Stamps::Start, fix_offset: 0.0 };
/// let summary = import::to_file(csv, Path::new("drive.mcap"), |out| import::table(csv, options, out))?;
/// println!("{summary}");
/// # Ok::<(), import::ImportError>(())
/// ```
pub fn table(csv: &Path, options: TableOptions, out: &mut LogWriter) -> Result<ImportSummary, ImportError> {
    let fix_offset = offset_in_microseconds(csv, options.fix_offset)?;
    let (mut table, skipped_samples) = read_rows(csv)?;
    let too_few = || ImportError::TooFewRows { path: csv.to_owned() };
    let spacing = median_spacing(&table).ok_or_else(too_few)?;
    let intervals = intervals(&table, options.stamps, spacing);

    let oriented = table.iter().map(|row| (row.force, row.attitude));
    let force_sign_flipped = force_is_reversed(csv, oriented)?;
    if force_sign_flipped {
        for row in &mut table {
            row.force = -row.force;
        }
    }

    // The stamps, on the clock of the intervals.
    let first_stamp = table.first().map_or(0, |row| row.stamp);
    let first_interval_from_stamp = match options.stamps {
        Stamps::Start => 0,
        Stamps::End => spacing,
    };
    let zero = first_stamp.saturating_sub(first_interval_from_stamp);
    let mut fixes = Vec::new();
    let mut fixes_without_position: usize = 0;
    for row in &table {
        let Some(report) = &row.fix else { continue };
        match report.to_fix() {
            Some(value) => fixes.push(Timed {
                time: row.stamp.saturating_sub(zero).saturating_add(fix_offset),
                value,
            }),
            None => fixes_without_position = fixes_without_position.saturating_add(1),
        }
    }

    let attitude = |(row, interval): (&TableRow, &Interval)| Timed {
        time: interval.start.midpoint(interval.end),
        value: row.attitude,
    };
    let recording = Recording {
        imu: pieces(&table, &intervals),
        attitudes: in_order(table.iter().zip(&intervals).map(attitude).collect()),
        fix_path: csv.to_owned(),
        fixes: in_order(fixes),
        fixes_without_position,
    };
    Ok(ImportSummary {
        skipped_samples,
        force_sign_flipped,
        ..write_runs(&recording, out)?
    })
}

/// The fix offset of `seconds`, to the nearest microsecond.
fn offset_in_microseconds(path: &Path, seconds: f64) -> Result<i64, ImportError> {
    let size = Micros::from_seconds(seconds.abs()).and_then(|size| i64::try_from(size.0).ok());
    let offset = size.map(|size| if seconds < 0.0 { size.saturating_neg() } else { size });
    offset.ok_or_else(|| ImportError::FixOffset {
        path: path.to_owned(),
        seconds,
    })
}

/// The rows of the table at `path`, each later than the one before it, and how many rows were not.
fn read_rows(path: &Path) -> Result<(Vec<TableRow>, usize), ImportError> {
    let mut columns = [""; COLUMNS];
    for (place, column) in columns.iter_mut().zip(IMU_COLUMNS.into_iter().chain(FIX_COLUMNS)) {
        *place = column;
    }
    let mut table: Vec<TableRow> = Vec::new();
    let mut skipped: usize = 0;
    for row in rows::<Timestamp, COLUMNS>(path, columns)? {
        let row = table_row(path, &row?)?;
        if table.last().is_none_or(|last| last.stamp < row.stamp) {
            table.push(row);
        } else {
            skipped = skipped.saturating_add(1);
        }
    }
    Ok((table, skipped))
}

/// What the cells of a row say.
fn table_row(path: &Path, row: &Row<Timestamp, COLUMNS>) -> Result<TableRow, ImportError> {
    let &Row { line, stamp, numbers } = row;
    let stamp = stamp.ok_or_else(|| ImportError::Time {
        path: path.to_owned(),
        line,
    })?;
    let [gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z, qw, qx, qy, qz, report @ ..] = numbers;
    let needed = [gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z, qw, qx, qy, qz];
    if let Some((column, _)) = IMU_COLUMNS.into_iter().zip(needed).find(|(_, number)| number.is_nan()) {
        return Err(ImportError::Number {
            path: path.to_owned(),
            line,
            column,
        });
    }
    let orientation = quaternion(path, line, [qw, qx, qy, qz])?;
    let report = FixReport::from_numbers(report);
    // A blank cell is NaN. Without a place, nothing was measured.
    let measured = [report.latitude, report.longitude, report.height]
        .iter()
        .all(|number| !number.is_nan());
    Ok(TableRow {
        stamp: stamp.as_microsecond(),
        rate: Vec3::new(gyro_x, gyro_y, gyro_z),
        force: Vec3::new(acc_x, acc_y, acc_z),
        attitude: east_north_up_to_ned() * Rot::<Body, EastNorthUp>::from_raw(orientation),
        fix: measured.then_some(report),
    })
}

/// The median time between two rows, in microseconds, or `None` if there are fewer than two. Of an
/// even number of spacings it is the lower of the two in the middle.
fn median_spacing(table: &[TableRow]) -> Option<i64> {
    let mut spacings: Vec<i64> = table
        .iter()
        .zip(table.iter().skip(1))
        .map(|(row, next)| next.stamp.saturating_sub(row.stamp))
        .collect();
    spacings.sort_unstable();
    spacings.get(spacings.len().checked_sub(1)? / 2).copied()
}

/// The interval that each row covers, if the median spacing of the rows is `median`.
fn intervals(table: &[TableRow], stamps: Stamps, median: i64) -> Vec<Interval> {
    let longest = median.saturating_mul(HOLE);
    // The stamp on the other side of a row's interval, unless a hole or the table's end is there.
    let neighbour = |stamp: i64, other: Option<&TableRow>| {
        other
            .map(|row| row.stamp)
            .filter(|other| other.abs_diff(stamp) <= longest.unsigned_abs())
    };
    let before = iter::once(None).chain(table.iter().map(Some));
    let after = table.iter().skip(1).map(Some).chain(iter::once(None));
    let mut intervals: Vec<Interval> = table
        .iter()
        .zip(before.zip(after))
        .map(|(row, (before, after))| {
            let stamp = row.stamp;
            match stamps {
                Stamps::Start => Interval {
                    start: stamp,
                    end: neighbour(stamp, after).unwrap_or_else(|| stamp.saturating_add(median)),
                },
                Stamps::End => Interval {
                    start: neighbour(stamp, before).unwrap_or_else(|| stamp.saturating_sub(median)),
                    end: stamp,
                },
            }
        })
        .collect();
    let zero = intervals.first().map_or(0, |first| first.start);
    for interval in &mut intervals {
        interval.start = interval.start.saturating_sub(zero);
        interval.end = interval.end.saturating_sub(zero);
    }
    intervals
}

/// The increment of each row, and the holes between their intervals.
fn pieces(table: &[TableRow], intervals: &[Interval]) -> Vec<ImuPiece> {
    let mut pieces: Vec<ImuPiece> = Vec::with_capacity(table.len());
    for (row, &Interval { start, end }) in table.iter().zip(intervals) {
        if let Some(covered) = pieces.last().map(|piece| piece.end).filter(|covered| *covered < start) {
            pieces.push(ImuPiece {
                start: covered,
                end: start,
                increment: None,
            });
        }
        let interval = micros(end.saturating_sub(start));
        let seconds = interval.as_seconds();
        pieces.push(ImuPiece {
            start,
            end,
            increment: Some(ImuIncrement {
                angle: row.rate * seconds,
                velocity: row.force * seconds,
                interval,
            }),
        });
    }
    pieces
}
