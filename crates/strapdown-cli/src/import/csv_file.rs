//! What the importers of CSV files share: reading cells by the names of their columns, and what the
//! cells stand for.

use std::fs::File;
use std::io::{Cursor, Read};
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

/// A reader that has the whole file at hand, so that the line of a row can be found.
type CsvReader = Reader<Cursor<Vec<u8>>>;

/// Opens the CSV file at `path`, and reads its header.
pub(super) fn open_csv(path: &Path) -> Result<(CsvReader, ByteRecord), ImportError> {
    let mut file = File::open(path).map_err(io_error(path))?;
    let mut text = Vec::new();
    // What opens but cannot be read, such as a folder, is a file that cannot be read as CSV.
    file.read_to_end(&mut text)
        .map_err(|cause| csv_error(path)(cause.into()))?;
    // A row may be cut short. Its missing cells are found when they are needed.
    let mut reader = ReaderBuilder::new().flexible(true).from_reader(Cursor::new(text));
    let header = reader.byte_headers().map_err(csv_error(path))?.clone();
    Ok((reader, header))
}

/// The line on which the row begins that `csv` found at `place` in `text`, counted from 1.
///
/// `csv` gives the place where it stopped before the row, which can be ahead of line breaks: of the second
/// half of a Windows one, and of blank lines.
fn line_of(text: &[u8], place: &Position) -> u64 {
    let rest = usize::try_from(place.byte())
        .ok()
        .and_then(|byte| text.get(byte..))
        .unwrap_or_default();
    let breaks = rest.iter().take_while(|byte| matches!(byte, b'\r' | b'\n'));
    let lines = breaks.filter(|byte| **byte == b'\n').count();
    place.line().saturating_add(lines as u64)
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
            line: record
                .position()
                .map_or(0, |place| line_of(reader.get_ref().get_ref(), place)),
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

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;
    use crate::files::FileError;

    /// A new folder for the files of the test `name`.
    fn scratch(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("strapdown_{name}_{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        folder
    }

    #[test]
    fn a_row_is_on_the_line_that_an_editor_shows() {
        let folder = scratch("lines");
        let path = folder.join("a.csv");
        for (text, lines) in [
            ("time,x\n1,1\n2,2\n", vec![2, 3]),
            ("time,x\r\n1,1\r\n2,2\r\n", vec![2, 3]),
            ("time,x\r\n1,1\r\n\r\n2,2\r\n", vec![2, 4]),
            ("time,x\n1,1\n\n2,2\n", vec![2, 4]),
            ("time,x\r\n1,1\n2,2\r\n3,3\n", vec![2, 3, 4]),
            ("time,x,note\r\n1,1,\"a\r\nb\"\r\n2,2,c\r\n", vec![2, 4]),
            ("time,x,note\n1,1,\"a\nb\"\n2,2,c\n", vec![2, 4]),
            // Spreadsheets put a byte order mark first, which the places that `csv` gives count.
            ("\u{feff}time,x\r\n1,1\r\n\r\n2,2\r\n", vec![2, 4]),
        ] {
            fs::write(&path, text).unwrap();
            let found: Vec<_> = rows::<f64, 1>(&path, ["x"])
                .unwrap()
                .map(|row| row.unwrap().line)
                .collect();
            assert_eq!(found, lines, "{text:?}");
        }
        fs::remove_dir_all(&folder).unwrap();
    }

    /// A folder can be opened, and only reading it fails.
    #[test]
    fn a_file_that_cannot_be_opened_or_read_is_named() {
        let folder = scratch("unreadable");
        let missing = open_csv(&folder.join("missing.csv")).err().unwrap();
        assert!(matches!(missing, ImportError::File(FileError::Io { .. })), "{missing}");
        let unread = open_csv(&folder).err().unwrap();
        assert!(matches!(unread, ImportError::Csv { .. }), "{unread}");
        for (error, path) in [(missing, folder.join("missing.csv")), (unread, folder.clone())] {
            let message = error.to_string();
            assert!(message.starts_with(&path.display().to_string()), "{message}");
        }
        fs::remove_dir_all(&folder).unwrap();
    }
}
