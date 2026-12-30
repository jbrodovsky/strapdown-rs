//! How the errors of many runs are spread.

use serde::Serialize;
use strapdown::Micros;
use strapdown::uom::si::{angle, length, velocity};

use super::{Batch, ErrorSizes};

/// What an error doesn't exceed in half of the runs, in 90 % and in 99 % of them. A run that failed counts as infinitely wrong.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Percentiles {
    /// In half of the runs. `p50` in a JSON file.
    #[serde(rename = "p50")]
    pub median: f64,
    /// In 90 % of the runs. `p90` in a JSON file.
    #[serde(rename = "p90")]
    pub most: f64,
    /// In 99 % of the runs. `p99` in a JSON file.
    #[serde(rename = "p99")]
    pub nearly_all: f64,
}

/// The errors of an estimator at one moment of the runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorsAt {
    /// The time from the start.
    pub time: Micros,
    /// The distance from the true position, in metres.
    pub position: Percentiles,
    /// The difference to the true velocity, in m/s.
    pub velocity: Percentiles,
    /// The angle to the true attitude, in degrees.
    pub attitude: Percentiles,
}

/// The least of the `sorted` numbers that this `share` of them doesn't exceed, or `None` if there are none.
pub(super) fn percentile<T: Copy>(sorted: &[T], share: f64) -> Option<T> {
    let is_enough = |number: usize| number as f64 >= share * sorted.len() as f64;
    let mut numbered = sorted.iter().zip(1_usize..);
    numbered.find(|(_, number)| is_enough(*number)).map(|(entry, _)| *entry)
}

impl Percentiles {
    fn of(mut errors: Vec<f64>) -> Self {
        errors.sort_by(f64::total_cmp);
        let at = |share| percentile(&errors, share).unwrap_or(f64::NAN);
        Self {
            median: at(0.5),
            most: at(0.9),
            nearly_all: at(0.99),
        }
    }
}

impl Batch {
    /// How the errors of the estimator with this `index` were spread over the runs, at each of the [`moments`](Self::moments).
    pub fn errors_over_time(&self, index: usize) -> Vec<ErrorsAt> {
        let at = |(moment, time): (usize, &Micros)| {
            let spread = |size: fn(&ErrorSizes) -> f64| {
                let of_run = |result: Result<&super::RunResult, _>| {
                    let sizes = result.ok().and_then(|run: &super::RunResult| run.sizes.get(moment));
                    sizes.map_or(f64::INFINITY, size)
                };
                Percentiles::of(
                    self.of_estimator(index)
                        .map(|(_, result)| of_run(result.as_ref()))
                        .collect(),
                )
            };
            ErrorsAt {
                time: *time,
                position: spread(|sizes| sizes.position.get::<length::meter>()),
                velocity: spread(|sizes| sizes.velocity.get::<velocity::meter_per_second>()),
                attitude: spread(|sizes| sizes.attitude.get::<angle::degree>()),
            }
        };
        self.moments.iter().enumerate().map(at).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::Percentiles;

    #[test]
    fn a_failed_run_is_worse_than_any_other() {
        let mut errors: Vec<_> = (1..=99_u32).map(f64::from).rev().collect();
        errors.push(f64::INFINITY);
        let spread = Percentiles::of(errors.clone());
        assert_eq!([spread.median, spread.most, spread.nearly_all], [50.0, 90.0, 99.0]);
        errors.push(f64::INFINITY);
        assert_eq!(Percentiles::of(errors).nearly_all, f64::INFINITY);
    }
}
