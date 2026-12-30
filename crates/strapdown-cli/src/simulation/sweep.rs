//! The error budgets of a scenario for several values of one number.

use std::fmt;
use std::num::NonZeroUsize;
use std::path::Path;

use serde::Serialize;

use super::{BudgetAt, BudgetReport, SimulationError, error_budget, first_error_or_all};
use crate::config::ConfigError;
use crate::scenario::Scenario;
use crate::table::table;

/// The columns for the errors in the table of a [`Sweep`].
const ERRORS: [&str; 5] = ["horizontal m", "height m", "velocity m/s", "tilt deg", "heading deg"];

/// The error budgets of a scenario, with one number of it changed. [`Display`](fmt::Display) prints the errors at the end of the run.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Sweep {
    /// Which number it is, as in [`Scenario::read_with`].
    pub key: String,
    /// What came out for each value, in the order in which they were given.
    pub points: Vec<SweepPoint>,
}

/// The error budgets for one value.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SweepPoint {
    /// The value.
    pub number: f64,
    /// The budget of each estimator.
    pub estimators: Vec<BudgetReport>,
}

/// Why a sweep could not be made.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SweepError {
    /// The scenario can't be read with one of the values.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// There is no budget for one of the values.
    #[error("{key} = {number}: {cause}")]
    Budget {
        /// Which number was changed.
        key: String,
        /// Its value.
        number: f64,
        /// What went wrong.
        cause: SimulationError,
    },
}

/// Works out the [error budgets](error_budget) of the scenario in the file at `path` for each of these `numbers` under `key`, on so many `threads`.
///
/// So `estimator.imu_noise_scale` finds out how much it costs to tell an estimator too little noise, or too much.
///
/// # Errors
///
/// Returns a [`SweepError`] if the scenario can't be used with one of the numbers.
pub fn sweep_budget(path: &Path, key: &str, numbers: &[f64], threads: NonZeroUsize) -> Result<Sweep, SweepError> {
    let count = u32::try_from(numbers.len()).unwrap_or(u32::MAX);
    let points = first_error_or_all(count, threads, |index| {
        let number = usize::try_from(index).ok().and_then(|index| numbers.get(index));
        let number = number.copied().unwrap_or(f64::NAN);
        let scenario = Scenario::read_with(path, key, number)?;
        let estimators = error_budget(&scenario).map_err(|cause| SweepError::Budget {
            key: key.to_owned(),
            number,
            cause,
        })?;
        Ok::<_, SweepError>(SweepPoint { number, estimators })
    })?;
    Ok(Sweep {
        key: key.to_owned(),
        points,
    })
}

impl Sweep {
    /// Each number, with the name of the estimator at `index` and its budget at the end of the run.
    fn ends(&self, index: usize) -> impl Iterator<Item = (f64, &str, &BudgetAt)> {
        self.points.iter().filter_map(move |point| {
            let report = point.estimators.get(index)?;
            Some((point.number, report.name.as_str(), report.moments.last()?))
        })
    }
}

impl fmt::Display for Sweep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.points.first().map_or(0, |point| point.estimators.len());
        for index in 0..count {
            let ends: Vec<_> = self.ends(index).collect();
            let Some((_, name, first)) = ends.first() else {
                continue;
            };
            // A sweep may be over how long the run is.
            let is_same = ends
                .iter()
                .all(|(_, _, end)| end.time_s.total_cmp(&first.time_s).is_eq());
            let when = if is_same {
                format!("{} s", first.time_s)
            } else {
                "the end of each run".to_owned()
            };
            let gap = if index > 0 { "\n" } else { "" };
            writeln!(
                f,
                "{gap}{name}: one standard deviation of each error at {when}, and in brackets what it says itself\n"
            )?;
            let rows = ends
                .iter()
                .map(|(number, _, end)| (number.to_string(), end.time_s, end.cells()));
            if is_same {
                let rows: Vec<_> = rows
                    .map(|(number, _, [_, a, b, c, d, e])| [number, a, b, c, d, e])
                    .collect();
                let [horizontal, height, velocity, tilt, heading] = ERRORS;
                write!(
                    f,
                    "{}",
                    table([&self.key, horizontal, height, velocity, tilt, heading], &rows)
                )?;
            } else {
                let rows: Vec<_> = rows
                    .map(|(number, time, [_, a, b, c, d, e])| [number, time.to_string(), a, b, c, d, e])
                    .collect();
                let [horizontal, height, velocity, tilt, heading] = ERRORS;
                write!(
                    f,
                    "{}",
                    table([&self.key, "end s", horizontal, height, velocity, tilt, heading], &rows)
                )?;
            }
        }
        Ok(())
    }
}
