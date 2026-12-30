//! Tables of the kind that v1 replayed: a phone recording resampled into one CSV file, with a fixed
//! spacing between its rows.

use std::iter;
use std::path::Path;

use jiff::Timestamp;
use strapdown::nalgebra::{Quaternion, UnitQuaternion};
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::{acceleration, angular_velocity};
use strapdown::{AngularRate, Body, ImuIncrement, LinearAcceleration, Ned, Rot, Vec3};

use super::csv_file::{EastNorthUp, FIX_COLUMNS, Row, east_north_up_to_ned, in_order, rows};
use super::order::TimeOrder;
use super::{
    Aiding, FixReport, ImportError, ImportSummary, ImuPiece, Recording, Timed, force_is_reversed, micros,
    offset_in_microseconds, write_runs,
};
use crate::log::LogWriter;

/// The columns of the IMU, which every row needs.
const IMU_COLUMNS: [&str; 6] = ["gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z"];
/// The columns of the orientation's quaternion.
const ORIENTATION_COLUMNS: [&str; 4] = ["qw", "qx", "qy", "qz"];
/// How many columns are read besides the time.
const COLUMNS: usize = IMU_COLUMNS.len() + ORIENTATION_COLUMNS.len() + FIX_COLUMNS.len();
/// A quaternion shorter than this is no orientation. A row's is the mean of its samples', and q and -q
/// stand for the same orientation: a fraction `f` of samples with the other sign leaves a length of
/// about `|1 - 2f|`, and a direction that is off by about `f / (1 - 2f)` times half the turn within the
/// row. At 0.5, where `f` is 1/4, that is a quarter of the turn.
pub(super) const SHORTEST_QUATERNION: f64 = 0.5;
/// A spacing over this many times the median one is a hole.
const HOLE: i64 = 3;

/// Which end of its interval a row's stamp is at.
///
/// Each row of a table holds averages over an interval, and the table does not encode which end
/// its timestamp labels. The files that came with v1 are stamped at the start. For other files,
/// check the writer's convention; a file's date does not establish it. A fix's measurement time
/// is independent of this choice; see [`TableOptions::fix_offset`].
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
    /// How long after its row's stamp each fix was measured. It may be negative, and at most 10 s
    /// either way.
    pub fix_offset: Time,
}

/// What one row says.
struct TableRow {
    /// In microseconds since 1970.
    stamp: i64,
    /// The mean rate over the row's interval.
    rate: Vec3<Body, AngularRate>,
    /// The mean specific force over the row's interval.
    force: Vec3<Body, LinearAcceleration>,
    /// The orientation, if the row has one.
    attitude: Option<Rot<Body, Ned>>,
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
/// is left is a gap, or ends the run if it is over 1 s. A spacing of up to 3 times the median is no
/// hole, so one or two missing rows are covered by the row beside them.
///
/// Time zero is the start of the first row's interval. A row's orientation counts as measured at
/// the middle of its interval, and its fix at its stamp plus
/// [`fix_offset`](TableOptions::fix_offset). Times are whole microseconds.
///
/// A row that is not later than the row before it is skipped and counted, and a table that would lose
/// more than 1 % of its rows in this way is refused. A row has no fix if its latitude, longitude or
/// altitude is blank or not finite, and no dropped fix is counted for it. A latitude beyond 90 degrees
/// or a longitude beyond 180, either way, makes a fix without a position, which is counted as dropped.
/// See the [module](super) for the rules on fixes, runs and gaps.
///
/// A table that was made by averaging the quaternions of the samples in each row, as v1's were, has a
/// poor orientation in a row where their sign changes. One that comes out shorter than 0.5 is left
/// out, and any other is taken as it is, although it can be off.
///
/// A row has no orientation if a cell of its quaternion is blank or not finite, or if the quaternion
/// is shorter than 0.5. That is no error: its IMU data and fix are used as those of any row. Only the
/// start of a run and the check of the force's sign need an orientation, and they take it from the rows
/// that have one. A run starts with that of the nearest such row, if the row's middle is within 1 s of
/// the start; if none is, the run starts at a later fix. So a table whose rows are more than 2 s apart
/// cannot start a run.
///
/// Nothing is written to `out` if the file cannot be read.
///
/// # Errors
///
/// Returns an [`ImportError`] that names the file if the fix offset is not within 10 s, if the file cannot
/// be read, lacks a column or has fewer than two rows, if a cell of the time, the gyroscope or the
/// accelerometer cannot be read, if more than 1 % of the rows are not later than the row before them, if
/// no row has an orientation, if the force at the start is not about
/// that of gravity, if no fix can start a run, or if the log cannot be written.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown::uom::si::f64::Time;
/// use strapdown::uom::si::time;
/// use strapdown_cli::import::{self, Stamps, TableOptions};
///
/// let csv = Path::new("2025-03-01_16-46-39.csv");
/// let options = TableOptions {
///     stamps: Stamps::Start,
///     fix_offset: Time::new::<time::second>(0.0),
/// };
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

    let mut oriented = table
        .iter()
        .filter_map(|row| Some((row.force, row.attitude?)))
        .peekable();
    if oriented.peek().is_none() {
        return Err(ImportError::NoOrientation { path: csv.to_owned() });
    }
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

    let attitude = |(row, interval): (&TableRow, &Interval)| {
        Some(Timed {
            time: interval.start.midpoint(interval.end),
            value: row.attitude?,
        })
    };
    let recording = Recording {
        imu: pieces(&table, &intervals),
        attitudes: in_order(table.iter().zip(&intervals).filter_map(attitude).collect()),
        fix_path: csv.to_owned(),
        fixes: in_order(fixes),
        fixes_without_position,
        fix_offset,
        aiding: Aiding::default(),
    };
    Ok(ImportSummary {
        skipped_samples,
        force_sign_flipped,
        ..write_runs(&recording, out)?
    })
}

/// The rows of the table at `path`, each later than the one before it, and how many rows were not. It
/// is an error if those are too many.
fn read_rows(path: &Path) -> Result<(Vec<TableRow>, usize), ImportError> {
    let mut columns = [""; COLUMNS];
    let names = IMU_COLUMNS.into_iter().chain(ORIENTATION_COLUMNS).chain(FIX_COLUMNS);
    for (place, column) in columns.iter_mut().zip(names) {
        *place = column;
    }
    let mut table: Vec<TableRow> = Vec::new();
    let mut order = TimeOrder::new(path);
    let with_hint = |error| match error {
        ImportError::MissingColumn { path, column } => ImportError::MissingTableColumn { path, column },
        other => other,
    };
    for row in rows::<Timestamp, COLUMNS>(path, columns).map_err(with_hint)? {
        let row = row?;
        let line = row.line;
        let row = table_row(path, &row)?;
        if order.keeps(line, row.stamp) {
            table.push(row);
        }
    }
    Ok((table, order.finish()?))
}

/// What the cells of a row say.
fn table_row(path: &Path, row: &Row<Timestamp, COLUMNS>) -> Result<TableRow, ImportError> {
    let &Row { line, stamp, numbers } = row;
    let stamp = stamp.ok_or_else(|| ImportError::Time {
        path: path.to_owned(),
        line,
    })?;
    let [gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z, qw, qx, qy, qz, report @ ..] = numbers;
    let needed = [gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z];
    if let Some((column, _)) = IMU_COLUMNS.into_iter().zip(needed).find(|(_, number)| number.is_nan()) {
        return Err(ImportError::Number {
            path: path.to_owned(),
            line,
            column,
        });
    }
    let report = FixReport::from_numbers(report);
    // A blank cell is NaN. Without a place, nothing was measured.
    let measured = [report.latitude, report.longitude, report.height]
        .iter()
        .all(|number| !number.is_nan());
    Ok(TableRow {
        stamp: stamp.as_microsecond(),
        rate: Vec3::imu_axes::<angular_velocity::radian_per_second>(gyro_x, gyro_y, gyro_z),
        force: Vec3::imu_axes::<acceleration::meter_per_second_squared>(acc_x, acc_y, acc_z),
        attitude: orientation([qw, qx, qy, qz]),
        fix: measured.then_some(report),
    })
}

/// The orientation that a row's quaternion, its w, x, y and z, stands for. `None` if a number is NaN
/// or the quaternion is shorter than [`SHORTEST_QUATERNION`].
fn orientation([w, x, y, z]: [f64; 4]) -> Option<Rot<Body, Ned>> {
    let quaternion = Quaternion::new(w, x, y, z);
    // Not true of a NaN.
    (quaternion.norm() >= SHORTEST_QUATERNION).then(|| {
        let turn = UnitQuaternion::new_normalize(quaternion);
        east_north_up_to_ned() * Rot::<Body, EastNorthUp>::from_raw(turn)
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
        let duration = interval.as_time();
        pieces.push(ImuPiece {
            start,
            end,
            increment: Some(ImuIncrement {
                angle: row.rate * duration,
                velocity: row.force * duration,
                interval,
            }),
        });
    }
    pieces
}
