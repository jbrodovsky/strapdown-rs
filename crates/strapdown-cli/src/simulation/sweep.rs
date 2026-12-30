//! The error budgets of a scenario for several values of one number.

use std::fmt;
use std::num::NonZeroUsize;
use std::path::Path;

use serde::Serialize;

use super::{BudgetReport, SimulationError, error_budget, first_error_or_all};
use crate::config::ConfigError;
use crate::scenario::Scenario;
use crate::table::table;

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

impl fmt::Display for Sweep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.points.first().map_or(0, |point| point.estimators.len());
        for index in 0..count {
            let mut rows = Vec::new();
            let of_this_one = |point: &'_ SweepPoint| Some((point.number, point.estimators.get(index)?.clone()));
            for (number, report) in self.points.iter().filter_map(of_this_one) {
                let Some(end) = report.moments.last() else {
                    continue;
                };
                if rows.is_empty() {
                    let (gap, name, time) = (if index > 0 { "\n" } else { "" }, &report.name, end.time_s);
                    writeln!(
                        f,
                        "{gap}{name}: one standard deviation of each error at {time} s, and in brackets what it says itself\n"
                    )?;
                }
                let [_, horizontal, height, velocity, tilt, heading] = end.cells();
                rows.push([number.to_string(), horizontal, height, velocity, tilt, heading]);
            }
            let headings = [
                self.key.as_str(),
                "horizontal m",
                "height m",
                "velocity m/s",
                "tilt deg",
                "heading deg",
            ];
            write!(f, "{}", table(headings, &rows))?;
        }
        Ok(())
    }
}
