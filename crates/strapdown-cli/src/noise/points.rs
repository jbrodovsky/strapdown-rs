//! Points of an Allan deviation that somebody read off the plot in a datasheet.

use std::fmt;
use std::path::Path;

use serde::Deserialize;
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::time;

use super::{AxisAllan, NoiseError, cell};
use crate::allan::{self, AllanPoint, Amount, Kind, Lack, fit, floor_of};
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

/// Standard gravity, by which a datasheet's g is defined, in m/s².
const STANDARD_GRAVITY: f64 = 9.806_65;

/// The unit of the deviations in a file of points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointsUnit {
    /// Degrees per hour, of a gyroscope.
    DegreesPerHour,
    /// Degrees per second, of a gyroscope.
    DegreesPerSecond,
    /// Radians per second, of a gyroscope.
    RadiansPerSecond,
    /// Millionths of standard gravity, of an accelerometer.
    MicroG,
    /// Thousandths of standard gravity, of an accelerometer.
    MilliG,
    /// Metres per second squared, of an accelerometer.
    MetersPerSecondSquared,
}

impl PointsUnit {
    /// Whether it is a unit of a gyroscope. The others are of an accelerometer.
    pub const fn is_of_a_gyroscope(self) -> bool {
        matches!(
            self,
            Self::DegreesPerHour | Self::DegreesPerSecond | Self::RadiansPerSecond
        )
    }

    /// As it is written after `--unit`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::DegreesPerHour => "deg/h",
            Self::DegreesPerSecond => "deg/s",
            Self::RadiansPerSecond => "rad/s",
            Self::MicroG => "ug",
            Self::MilliG => "mg",
            Self::MetersPerSecondSquared => "m/s^2",
        }
    }

    /// How many rad/s or m/s² one of it is.
    fn in_si(self) -> f64 {
        match self {
            Self::DegreesPerHour => 1.0_f64.to_radians() / 3600.0,
            Self::DegreesPerSecond => 1.0_f64.to_radians(),
            Self::RadiansPerSecond | Self::MetersPerSecondSquared => 1.0,
            Self::MicroG => 1e-6 * STANDARD_GRAVITY,
            Self::MilliG => 1e-3 * STANDARD_GRAVITY,
        }
    }
}

/// The names of the numbers of one sensor, and how many of a datasheet's unit one rad/s or m/s² is.
struct Keys {
    /// The table of a parts file.
    section: &'static str,
    /// For an estimator: the noise and the bias walk, in SI units.
    estimator: [&'static str; 2],
    /// For a part: the noise as a random walk, the bias instability and the bias walk, in a datasheet's units.
    part: [(&'static str, f64); 3],
}

impl Keys {
    fn of(unit: PointsUnit) -> Self {
        if unit.is_of_a_gyroscope() {
            let per_hour = 3600.0_f64.to_degrees();
            Self {
                section: "imu.gyro",
                estimator: ["gyro_noise_rad_s_per_sqrt_hz", "gyro_bias_walk_rad_s_per_sqrt_s"],
                part: [
                    ("angular_random_walk_deg_per_sqrt_h", 60.0_f64.to_degrees()),
                    ("bias_instability_deg_h", per_hour),
                    ("bias_walk_deg_h_per_sqrt_s", per_hour),
                ],
            }
        } else {
            let micro_g = 1e6 / STANDARD_GRAVITY;
            Self {
                section: "imu.accel",
                estimator: ["accel_noise_m_s2_per_sqrt_hz", "accel_bias_walk_m_s2_per_sqrt_s"],
                // 1 m/s/sqrt(h) is 1/60 m/s²/sqrt(Hz).
                part: [
                    ("velocity_random_walk_m_s_per_sqrt_h", 60.0),
                    ("bias_instability_ug", micro_g),
                    ("bias_walk_ug_per_sqrt_s", micro_g),
                ],
            }
        }
    }
}

/// `key = value`, or a comment that says that the points don't show it, and below what it then is.
fn line(key: &str, amount: Amount) -> String {
    match amount {
        Amount::Found { value, .. } => format!("{key} = {value:.2e}"),
        Amount::Below(limit) => format!("# {key}: the points don't show it. It is below {limit:.2e}"),
    }
}

impl AxisAllan {
    /// The lines for a config and for a [parts file](crate::parts) that the points give, if their deviations are in
    /// `unit`.
    ///
    /// The bias instability of a part is the [floor of the curve](allan::AllanFit::floor), as on a datasheet.
    pub fn settings(&self, unit: PointsUnit) -> String {
        let keys = Keys::of(unit);
        let in_si = |kind| self.fit.amount(kind).map(|value| value * unit.in_si());
        let (white, walk) = (in_si(Kind::White), in_si(Kind::Walk));
        let floor = in_si(Kind::Instability).map(floor_of);
        let [noise_key, walk_key] = keys.estimator;
        let part_lines = keys
            .part
            .iter()
            .zip([white, floor, walk])
            .map(|((key, factor), amount)| line(key, amount.map(|value| value * factor)));
        let mut lines = vec![
            "# For an estimator in a config file, in SI units.".to_owned(),
            line(noise_key, white),
            line(walk_key, walk),
            format!(
                "\n# For `[{}]` of an `[[imu]]` in a parts file, as a datasheet states them.",
                keys.section
            ),
        ];
        lines.extend(part_lines);
        lines.join("\n") + "\n"
    }
}
