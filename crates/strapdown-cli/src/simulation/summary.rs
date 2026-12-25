//! What many runs say together.

use std::fmt;

use strapdown::Micros;
use strapdown::estimate::consistency::chi_squared_bounds;
use strapdown::uom::si::{angle, length, velocity};

use super::{Batch, Failure, Nees, RunErrors, RunResult};
use crate::table::table;

/// The degrees of freedom of each number in a [`Nees`].
const DEGREES_OF_FREEDOM: u32 = 3;
/// How often an estimator that is as wrong as it says is called something else.
const FALSE_ALARM: f64 = 0.05;

/// Whether an estimator was as wrong as it said, over the runs that it finished.
///
/// All numbers are the normalised estimation error squared (NEES) **per degree of freedom**, averaged over the runs. One that
/// is as wrong as it says has 1. Above that, it is too sure of itself, and below, it is more careful than it need be.
#[derive(Clone, Debug, PartialEq)]
pub struct Consistency {
    /// The average at each moment. One that a run has no numbers for is left out.
    pub moments: Vec<MeanNees>,
    /// The least and the most that chance leaves. An estimator that is as wrong as it says has all of its numbers in here in
    /// 95 % of the cases.
    pub range: (f64, f64),
}

/// The averages at one moment of the runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanNees {
    /// The time from the start.
    pub time: Micros,
    /// The averages, per degree of freedom.
    pub nees: Nees,
}

impl Consistency {
    /// Whether no number is beyond what chance explains.
    pub fn is_consistent(&self) -> bool {
        let is_inside = |number: f64| (self.range.0..=self.range.1).contains(&number);
        self.moments
            .iter()
            .flat_map(|moment| parts(&moment.nees))
            .all(is_inside)
    }

    /// `number`, with a sign if chance doesn't explain it.
    fn mark(&self, number: f64) -> String {
        let (least, most) = self.range;
        // A NaN is no number to trust.
        let sign = if (least..=most).contains(&number) {
            ' '
        } else if number < least {
            '-'
        } else {
            '+'
        };
        format!("{number:.2} {sign}")
    }
}

const fn parts(nees: &Nees) -> [f64; 3] {
    [nees.position, nees.velocity, nees.attitude]
}

impl Batch {
    /// How the estimator with this `index` did in each run, with the seed of the run.
    fn of_estimator(&self, index: usize) -> impl Iterator<Item = (u64, &Result<RunResult, Failure>)> {
        self.runs
            .iter()
            .filter_map(move |run| Some((run.seed, run.results.get(index)?)))
    }

    /// Whether the estimator with this `index` was as wrong as it said. `None` if it finished no run, or if there is none.
    pub fn consistency(&self, index: usize) -> Option<Consistency> {
        let finished: Vec<_> = self
            .of_estimator(index)
            .filter_map(|(_, result)| result.as_ref().ok())
            .collect();
        let runs = u32::try_from(finished.len()).ok()?;
        let share = |number: f64| number / f64::from(runs) / f64::from(DEGREES_OF_FREEDOM);
        let mean_at = |(moment, time): (usize, &Micros)| {
            let nees: Vec<_> = finished.iter().map(|run| run.nees.get(moment)).collect::<Option<_>>()?;
            let mean = |part: fn(&Nees) -> f64| share(nees.iter().map(|nees| part(nees)).sum());
            Some(MeanNees {
                time: *time,
                nees: Nees {
                    position: mean(|nees| nees.position),
                    velocity: mean(|nees| nees.velocity),
                    attitude: mean(|nees| nees.attitude),
                },
            })
        };
        // Each number has its part of the false alarms, so that all of them together have no more.
        let numbers = self.moments.len().saturating_mul(3);
        let probability = 1.0 - FALSE_ALARM / numbers as f64;
        let (least, most) = chi_squared_bounds(runs, DEGREES_OF_FREEDOM, probability).ok()?;
        let per_degree = |bound: f64| bound / f64::from(DEGREES_OF_FREEDOM);
        Some(Consistency {
            moments: self.moments.iter().enumerate().filter_map(mean_at).collect(),
            range: (per_degree(least), per_degree(most)),
        })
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

    fn error_table(&self, index: usize) -> String {
        let rows = ERRORS.map(|(name, error)| {
            // A run that failed has no error, and counts as worse than any that didn't.
            let mut errors: Vec<_> = self
                .of_estimator(index)
                .map(|(seed, result)| (result.as_ref().map_or(f64::INFINITY, |run| error(&run.errors)), seed))
                .collect();
            errors.sort_by(|(one, _), (other, _)| one.total_cmp(other));
            let [median, most, nearly_all, worst] = [0.5, 0.9, 0.99, 1.0].map(|share| percentile(&errors, share));
            [
                name.to_owned(),
                show(median.0),
                show(most.0),
                show(nearly_all.0),
                show(worst.0),
                worst.1.to_string(),
            ]
        });
        table(
            ["error over a run", "median", "90 %", "99 %", "largest", "seed of it"],
            &rows,
        )
    }
}

/// An error of a run: what the table calls it, and its number.
type NamedError = (&'static str, fn(&RunErrors) -> f64);

const ERRORS: [NamedError; 7] = [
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

/// The least of the `sorted` numbers that this `share` of them doesn't exceed.
fn percentile(sorted: &[(f64, u64)], share: f64) -> (f64, u64) {
    let is_enough = |number: usize| number as f64 >= share * sorted.len() as f64;
    let found = sorted.iter().zip(1_usize..).find(|(_, number)| is_enough(*number));
    found.map_or((f64::NAN, 0), |(entry, _)| *entry)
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

impl fmt::Display for Consistency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rows: Vec<_> = self
            .moments
            .iter()
            .map(|MeanNees { time, nees }| {
                let [position, velocity, attitude] = parts(nees).map(|number| self.mark(number));
                [format!("{:.1}", time.as_seconds()), position, velocity, attitude]
            })
            .collect();
        f.write_str(&table(["NEES at, s", "position  ", "velocity  ", "attitude  "], &rows))?;
        let (least, most) = self.range;
        let verdict = if self.is_consistent() {
            "It is as wrong as it says."
        } else {
            "It is not as wrong as it says: + is too sure of itself, and - too careful."
        };
        writeln!(f, "{verdict} Chance explains {least:.2} to {most:.2}.")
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
            f.write_str(&self.error_table(index))?;
            if let Some(consistency) = self.consistency(index) {
                write!(f, "\n{consistency}")?;
            }
        }
        Ok(())
    }
}
