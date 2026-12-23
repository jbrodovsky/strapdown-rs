//! What the importers of CSV files share: reading cells by the names of their columns, and what the
//! cells stand for.

use std::fs::File;
use std::iter;
use std::path::Path;
use std::str::{self, FromStr};

use csv::{ByteRecord, Position, Reader, ReaderBuilder};
use strapdown::nalgebra::{Quaternion, UnitQuaternion};
use strapdown::{Frame, Ned, Rot};

use super::{FixReport, ImportError, Timed};
use crate::files::io_error;

/// A quaternion shorter than this has no direction.
const LEAST_QUATERNION: f64 = 1e-3;
/// The column of the stamps.
pub(super) const TIME: &str = "time";
/// The columns of a fix, in the order in which [`FixReport::from_numbers`] takes their numbers.
pub(super) const FIX_COLUMNS: [&str; 8] = [
    "latitude",
    "longitude",
    "altitude",
    "horizontalAccuracy",
    "verticalAccuracy",
    "speed",
    "bearing",
    "speedAccuracy",
];

impl FixReport {
    /// What a receiver reports, from the numbers in [`FIX_COLUMNS`].
    pub(super) const fn from_numbers(numbers: [f64; 8]) -> Self {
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
        Self {
            latitude,
            longitude,
            height,
            horizontal_accuracy,
            vertical_accuracy,
            speed,
            bearing,
            speed_accuracy,
        }
    }
}

/// A row of a CSV file.
pub(super) struct Row<T, const N: usize> {
    /// Its line in the file, counted from 1.
    pub(super) line: u64,
    /// The cell of [`TIME`]. `None` if it cannot be read as a `T`.
    pub(super) stamp: Option<T>,
    /// The numbers of the columns that were asked for. NaN if a cell is not a finite number.
    pub(super) numbers: [f64; N],
}

/// Makes an [`ImportError::Csv`] about `path`.
pub(super) fn csv_error(path: &Path) -> impl FnOnce(csv::Error) -> ImportError {
    let path = path.to_owned();
    move |cause| ImportError::Csv { path, cause }
}

/// Opens the CSV file at `path`, and reads its header.
pub(super) fn open_csv(path: &Path) -> Result<(Reader<File>, ByteRecord), ImportError> {
    let file = File::open(path).map_err(io_error(path))?;
    // A row may be cut short. Its missing cells are found when they are needed.
    let mut reader = ReaderBuilder::new().flexible(true).from_reader(file);
    let header = reader.byte_headers().map_err(csv_error(path))?.clone();
    Ok((reader, header))
}

/// The place of `column` in the `header` of the file at `path`.
pub(super) fn place_of(path: &Path, header: &ByteRecord, column: &'static str) -> Result<usize, ImportError> {
    let place = header.iter().position(|name| name == column.as_bytes());
    place.ok_or_else(|| ImportError::MissingColumn {
        path: path.to_owned(),
        column,
    })
}

/// The rows of the CSV file at `path`, with the numbers in `columns`.
pub(super) fn rows<T: FromStr, const N: usize>(
    path: &Path,
    columns: [&'static str; N],
) -> Result<impl Iterator<Item = Result<Row<T, N>, ImportError>>, ImportError> {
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

pub(super) fn parse_cell<T: FromStr>(record: &ByteRecord, place: usize) -> Option<T> {
    str::from_utf8(record.get(place)?).ok()?.parse().ok()
}

/// The quaternion of `numbers`, which are its w, x, y and z on line `line` of the file at `path`.
pub(super) fn quaternion(path: &Path, line: u64, numbers: [f64; 4]) -> Result<UnitQuaternion<f64>, ImportError> {
    let [w, x, y, z] = numbers;
    let quaternion = UnitQuaternion::try_new(Quaternion::new(w, x, y, z), LEAST_QUATERNION);
    quaternion.ok_or_else(|| ImportError::Orientation {
        path: path.to_owned(),
        line,
    })
}

/// Axes that point east, north and up.
pub(super) struct EastNorthUp;

impl Frame for EastNorthUp {}

/// Half a turn about the line to the north-east swaps north with east, and up with down.
pub(super) fn east_north_up_to_ned() -> Rot<EastNorthUp, Ned> {
    Rot::from_raw(UnitQuaternion::from_quaternion(Quaternion::new(0.0, 1.0, 1.0, 0.0)))
}

/// `values` in the order of their times. Those with the same time keep their order.
pub(super) fn in_order<S>(mut values: Vec<Timed<S>>) -> Vec<Timed<S>> {
    values.sort_by_key(|value| value.time);
    values
}
