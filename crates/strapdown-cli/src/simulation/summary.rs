//! What many runs say together, as tables.

use std::fmt;

use strapdown::uom::si::{angle, length, velocity};

use super::percentiles::percentile;
use super::{Batch, ErrorsAt, Failure, Percentiles, RunErrors, RunResult};
use crate::table::table;

/// An error of a run: what the table calls it, and its number.
pub(super) type NamedError = (&'static str, fn(&RunErrors) -> f64);

pub(super) const ERRORS: [NamedError; 7] = [
    ("horizontal, RMS, m", |errors| {
        errors.horizontal.rms.get::<length::meter>()
    }),
    ("horizontal, largest, m", |errors| {
        errors.horizontal.largest.get::<length::meter>()
    }),
    ("height, RMS, m", |errors| errors.height.rms.get::<length::meter>()),
    ("height, largest, m", |errors| {
        errors.height.largest.get::<length::meter>()
    }),
    ("velocity, RMS, m/s", |errors| {
        errors.velocity.rms.get::<velocity::meter_per_second>()
    }),
    ("tilt, RMS, deg", |errors| errors.tilt.rms.get::<angle::degree>()),
    ("heading, RMS, deg", |errors| errors.heading.rms.get::<angle::degree>()),
];

/// How an error is spread over the runs.
pub(super) struct OverRuns {
    pub(super) percentiles: Percentiles,
    /// The largest, and the seed of its run.
    pub(super) largest: (f64, u64),
}

impl Batch {
    /// How the estimator with this `index` did in each run, with the seed of the run.
    pub(super) fn of_estimator(&self, index: usize) -> impl Iterator<Item = (u64, &Result<RunResult, Failure>)> {
        self.runs
            .iter()
            .filter_map(move |run| Some((run.seed, run.results.get(index)?)))
    }

    /// One line on the runs that the estimator with this `index` didn't finish.
    fn failures(&self, index: usize) -> String {
        let failures: Vec<_> = self
            .of_estimator(index)
            .filter_map(|(seed, result)| Some((seed, result.as_ref().err()?)))
            .collect();
        let runs = self.runs.len();
        match failures.as_slice() {
            [] => "no run failed".to_owned(),
            [(seed, Failure { time, cause }), ..] => format!(
                "{} of {runs} runs failed, the first with seed {seed} at {:.3} s: {cause}",
                failures.len(),
                time.as_seconds()
            ),
        }
    }

    /// How this `error` of the estimator with this `index` is spread over the runs.
    pub(super) fn over_runs(&self, index: usize, error: fn(&RunErrors) -> f64) -> OverRuns {
        // A run that failed has no error, and counts as worse than any that didn't.
        let mut errors: Vec<_> = self
            .of_estimator(index)
            .map(|(seed, result)| (result.as_ref().map_or(f64::INFINITY, |run| error(&run.errors)), seed))
            .collect();
        errors.sort_by(|(one, _), (other, _)| one.total_cmp(other));
        let at = |share| percentile(&errors, share).unwrap_or((f64::NAN, 0));
        OverRuns {
            percentiles: Percentiles {
                median: at(0.5).0,
                most: at(0.9).0,
                nearly_all: at(0.99).0,
            },
            largest: at(1.0),
        }
    }

    fn error_table(&self, index: usize) -> String {
        let rows = ERRORS.map(|(name, error)| {
            let OverRuns {
                percentiles,
                largest: (largest, seed),
            } = self.over_runs(index, error);
            let [median, most, nearly_all] = cells(&percentiles);
            [
                name.to_owned(),
                median,
                most,
                nearly_all,
                show(largest),
                seed.to_string(),
            ]
        });
        table(
            ["error over a run", "median", "90 %", "99 %", "largest", "seed of it"],
            &rows,
        )
    }

    /// The errors over time. The units are in the headings.
    fn table_over_time(&self, index: usize) -> String {
        let row = |errors: &ErrorsAt| {
            let [position, velocity, attitude] =
                [&errors.position, &errors.velocity, &errors.attitude].map(|one| cells(one).join(" / "));
            [format!("{:.1}", errors.time.as_seconds()), position, velocity, attitude]
        };
        let rows: Vec<_> = self.errors_over_time(index).iter().map(row).collect();
        table(["error at, s", "position, m", "velocity, m/s", "attitude, deg"], &rows)
    }
}

fn cells(percentiles: &Percentiles) -> [String; 3] {
    [percentiles.median, percentiles.most, percentiles.nearly_all].map(show)
}

/// `error` with three digits, as far as they are before or just after the point.
fn show(error: f64) -> String {
    if error.is_infinite() {
        "failed".to_owned()
    } else if error >= 100.0 {
        format!("{error:.0}")
    } else if error >= 10.0 {
        format!("{error:.1}")
    } else if error >= 1.0 {
        format!("{error:.2}")
    } else {
        format!("{error:.3}")
    }
}

impl fmt::Display for Batch {
    /// Prints, for each estimator, how large its errors were and whether it was as wrong as it said.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let seconds = self.duration.as_seconds();
        match self.runs.as_slice() {
            [] => return writeln!(f, "no runs"),
            [run] => writeln!(f, "1 run of {seconds} s, with seed {}", run.seed)?,
            [first, .., last] => {
                let count = self.runs.len();
                writeln!(
                    f,
                    "{count} runs of {seconds} s, with seeds {} to {}",
                    first.seed, last.seed
                )?;
            }
        }
        for (index, name) in self.estimators.iter().enumerate() {
            writeln!(f, "\n{name}: {}\n", self.failures(index))?;
            writeln!(f, "{}", self.error_table(index))?;
            f.write_str(&self.table_over_time(index))?;
            writeln!(f, "Each cell has the median, 90 % and 99 % of the runs.")?;
            if let Some(consistency) = self.consistency(index) {
                write!(f, "\n{consistency}")?;
            }
        }
        Ok(())
    }
}
