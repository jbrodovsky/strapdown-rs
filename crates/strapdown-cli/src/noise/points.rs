//! Points of an Allan deviation that somebody read off the plot in a datasheet.

use std::fmt;
use std::path::Path;

use serde::Deserialize;
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::time;

use super::{AxisAllan, NoiseError, cell};
use crate::allan::{self, AllanPoint, Kind, Lack, fit};
use crate::table::table;

/// How well a point can be read off a plot, as a share of it, if its row doesn't say.
pub const READING_UNCERTAINTY: f64 = 0.1;

/// A row of the file.
#[derive(Clone, Copy, Debug, Deserialize)]
struct Row {
    /// The time that is averaged over.
    time_s: f64,
    /// The Allan deviation there, in whatever unit.
    deviation: f64,
    /// Its standard deviation, as a share of it.
    uncertainty: Option<f64>,
}

/// Reads the points in a CSV file with the columns `time_s` and `deviation`, and finds the noise that they show.
///
/// The deviations can be in any unit, and the noise is then in the same. A column `uncertainty` can say how well each point
/// could be read, as a share of it. Where it is blank or missing, that is [`READING_UNCERTAINTY`].
///
/// # Errors
///
/// Returns [`NoiseError::Points`] if the file can't be read, [`NoiseError::NoPoint`] for a number that isn't finite and more than
/// zero, [`NoiseError::UncertaintyNotAShare`] for an uncertainty of 1 or more, [`NoiseError::TooFewPoints`] for fewer than [`allan::LEAST_POINTS`], and [`NoiseError::NoFit`] if nothing explains them.
pub fn read(file: &Path) -> Result<AxisAllan, NoiseError> {
    let error = |cause| NoiseError::Points {
        path: file.to_owned(),
        cause,
    };
    let mut reader = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .comment(Some(b'#'))
        .from_path(file)
        .map_err(error)?;
    let mut points = Vec::new();
    for (number, row) in (1..).zip(reader.deserialize()) {
        let row: Row = row.map_err(error)?;
        if row.uncertainty.is_some_and(|uncertainty| uncertainty >= 1.0) {
            return Err(NoiseError::UncertaintyNotAShare {
                path: file.to_owned(),
                point: number,
            });
        }
        points.push(point(row).ok_or_else(|| NoiseError::NoPoint {
            path: file.to_owned(),
            point: number,
        })?);
    }
    if points.len() < allan::LEAST_POINTS {
        return Err(NoiseError::TooFewPoints {
            path: file.to_owned(),
            points: points.len(),
        });
    }
    points.sort_by(|one, other| one.time.value.total_cmp(&other.time.value));
    let fit = fit(&points).ok_or_else(|| NoiseError::NoFit { path: file.to_owned() })?;
    Ok(AxisAllan { points, fit })
}

/// The point in `row`, if all of its numbers can be used.
fn point(row: Row) -> Option<AllanPoint> {
    let uncertainty = row.uncertainty.unwrap_or(READING_UNCERTAINTY);
    let usable = |number: f64| number.is_finite() && number > 0.0;
    [row.time_s, row.deviation, uncertainty]
        .into_iter()
        .all(usable)
        .then(|| AllanPoint::from_deviation(Time::new::<time::second>(row.time_s), row.deviation, uncertainty))
}

/// What a kind of noise is called in a table.
const fn name(kind: Kind) -> &'static str {
    match kind {
        Kind::White => "noise, 1/sqrt(Hz)",
        Kind::Instability => "bias instability",
        Kind::Walk => "bias walk, 1/sqrt(s)",
    }
}

/// Like `at 10 s`, or what the points lack.
fn remark(axis: &AxisAllan, kind: Kind) -> String {
    let found = axis.fit.read_at(kind);
    let read = found.map(|time| format!("read at {} s", time.get::<time::second>()));
    read.unwrap_or_else(|| {
        match axis.fit.lacks(kind) {
            Some(Lack::LongerTimes) => "needs longer averaging times",
            Some(Lack::ShorterTimes) => "needs shorter averaging times",
            _ if axis.fit.amount(Kind::White).found().is_some() => "hidden between the other two",
            _ => "needs more certain points",
        }
        .to_owned()
    })
}

/// It prints as a table, in the unit of the points.
impl fmt::Display for AxisAllan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut rows = Kind::ALL
            .map(|kind| [name(kind).to_owned(), cell(self.fit.amount(kind)), remark(self, kind)])
            .to_vec();
        if let Some(floor) = self.fit.floor() {
            let remark = "0.664 of the instability: a datasheet's number";
            rows.push([
                "floor of the curve".to_owned(),
                format!("{floor:.2e}"),
                remark.to_owned(),
            ]);
        }
        write!(f, "{}", table(["in the unit of the points", "amount", "where"], &rows))
    }
}
