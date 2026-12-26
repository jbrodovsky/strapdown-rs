//! Chooses the noise settings of each contender by the same search on the same recordings.
//!
//! Every contender gets the same 64 sets of five factors on its own documented settings. The first set is
//! all ones, so the tuner never chooses anything that does worse on the tuning recordings than what the
//! authors document. The others are drawn between 0.1 and 10, evenly in their logarithm.
//!
//! A set is judged by the median horizontal error at the withheld fixes, on each recording and under each
//! schedule. The geometric mean of these numbers decides: the errors in outages are some ten times those at
//! a fix every 5 s, and in a plain mean they would decide alone.

use std::num::NonZeroUsize;

use rand_chacha::ChaCha12Rng;
use rand_core::{Rng, SeedableRng};

use crate::comparison::Drive;
use crate::contenders::{Contender, Tuning};
use crate::harness::{SCHEDULES, in_parallel, score};
use crate::recordings::{Logs, Use};

/// How many sets of factors each contender is tried with.
pub const SAMPLES: usize = 64;
/// The seed of the sets of factors in the published comparison. It is the first that was tried.
pub const SEED: u64 = 1;
/// The largest factor. The smallest is its inverse.
pub const RANGE: f64 = 10.0;

/// What the five numbers of a [`Tuning`] are multiplied by, in the order of its fields.
pub type Factors = [f64; 5];

/// The sets of factors that `seed` gives, the first of which is all ones.
pub fn factors(seed: u64) -> Vec<Factors> {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    let mut factor = |_| {
        // The upper 53 bits fill a number from 0 up to 1.
        let share = (rng.next_u64() >> 11) as f64 / (1_u64 << 53) as f64;
        RANGE.powf(2.0 * share - 1.0)
    };
    let mut sets = vec![[1.0; 5]];
    sets.resize_with(SAMPLES, || std::array::from_fn(&mut factor));
    sets
}

/// `tuning` with each of its numbers multiplied by its factor.
pub fn scaled(tuning: &Tuning, factors: &Factors) -> Tuning {
    let [accel_noise, gyro_noise, accel_bias_walk, gyro_bias_walk, gnss_scale] = factors;
    Tuning {
        accel_noise: tuning.accel_noise * accel_noise,
        gyro_noise: tuning.gyro_noise * gyro_noise,
        accel_bias_walk: tuning.accel_bias_walk * accel_bias_walk,
        gyro_bias_walk: tuning.gyro_bias_walk * gyro_bias_walk,
        gnss_scale: tuning.gnss_scale * gnss_scale,
        ..*tuning
    }
}

/// One set of factors, and how a contender did with it.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    /// Its place among the [`factors`]. 0 is what the authors document.
    pub number: usize,
    /// What the documented settings were multiplied by.
    pub factors: Factors,
    /// The settings that this gave.
    pub tuning: Tuning,
    /// The geometric mean of the median errors in metres, or why this set is out: the filter failed on one
    /// of the recordings.
    pub error: Result<f64, String>,
}

/// Every set of factors that one contender was tried with.
#[derive(Clone, Debug, PartialEq)]
pub struct Search {
    /// The name of the contender.
    pub contender: &'static str,
    /// The best first, and those that are out last.
    pub samples: Vec<Sample>,
}

impl Search {
    /// The set that did best.
    pub fn chosen(&self) -> &Sample {
        &self.samples[0]
    }

    /// The best five sets, how far the factors of the first are from the edges of the range, and why each set
    /// that is out is.
    pub fn report(&self) -> String {
        let row = |label: &str, factors: &Factors| {
            let numbers: String = factors.iter().map(|factor| format!("{factor:>9.3}")).collect();
            format!("  {label:<26}{numbers}\n")
        };
        let out = self.samples.iter().filter(|sample| sample.error.is_err()).count();
        let mut report = format!(
            "{}: {out} of {} are out\n  {:<26}{:>9}{:>9}{:>9}{:>9}{:>9}\n",
            self.contender,
            self.samples.len(),
            "set: error, m",
            "accel",
            "gyro",
            "accel b.",
            "gyro b.",
            "GNSS"
        );
        for sample in self.samples.iter().take(5) {
            if let Ok(error) = sample.error {
                report += &row(&format!("{}: {error:.3}", sample.number), &sample.factors);
            }
        }
        report += &row("room to an edge, times", &self.chosen().factors.map(room));
        for sample in &self.samples {
            if let Err(reason) = &sample.error {
                report += &format!("  {} is out: {reason}\n", sample.number);
            }
        }
        report
    }
}

/// By how much `factor` could still grow or shrink, whichever is less, before it leaves the range. 1 is at
/// the edge.
pub fn room(factor: f64) -> f64 {
    (RANGE / factor).min(factor * RANGE)
}

/// The recordings that `logs` has for tuning. It opens no others.
///
/// # Errors
///
/// Returns that a log is missing or cannot be read.
pub fn tuning_drives(logs: &Logs) -> Result<Vec<Drive>, String> {
    let recordings = logs.of(Use::Tune)?.into_iter();
    recordings
        .map(|(recording, log)| Drive::new(&recording.name, log))
        .collect()
}

/// Tries `contender` with each of `sets` on `drives`, on at most `threads` threads.
///
/// Every contender is to get the same sets: those that [`factors`] gives, or the first few of them.
///
/// # Errors
///
/// Returns why the first set is out if they all are, or that the schedules withhold nothing in any drive.
pub fn tune(
    contender: &Contender,
    drives: &[Drive],
    sets: &[Factors],
    threads: NonZeroUsize,
) -> Result<Search, String> {
    let mut runs = Vec::new();
    for drive in drives {
        for (schedule, withheld) in SCHEDULES.iter().zip(drive.withheld) {
            if withheld > 0 {
                runs.push((drive, schedule));
            }
        }
    }
    if runs.is_empty() {
        return Err("no fix is withheld in any recording to tune on".to_owned());
    }
    let tunings: Vec<Tuning> = sets
        .iter()
        .map(|factors| scaled(&contender.documented_defaults, factors))
        .collect();
    let jobs: Vec<_> = tunings
        .iter()
        .flat_map(|tuning| runs.iter().map(move |run| (tuning, run)))
        .collect();
    let errors = in_parallel(&jobs, threads, |(tuning, (drive, schedule))| {
        let score = score(contender, tuning, &drive.log, schedule.withhold)
            .map_err(|error| format!("{}, {}: {error}", drive.name, schedule.name))?;
        let median = score.errors.median;
        if median.is_finite() {
            Ok(median)
        } else {
            Err(format!(
                "{}, {}: a median error of {median} m",
                drive.name, schedule.name
            ))
        }
    });
    let mut samples: Vec<Sample> = sets
        .iter()
        .zip(tunings)
        .zip(errors.chunks(runs.len()))
        .enumerate()
        .map(|(number, ((factors, tuning), errors))| Sample {
            number,
            factors: *factors,
            tuning,
            error: geometric_mean(errors),
        })
        .collect();
    if let Some(Err(error)) = samples.first().map(|sample| &sample.error)
        && samples.iter().all(|sample| sample.error.is_err())
    {
        return Err(format!("{} runs with no settings: {error}", contender.name));
    }
    // Of equals the first stays first, so the documented settings are left only for better ones.
    let error = |sample: &Sample| sample.error.as_ref().map_or(f64::INFINITY, |error| *error);
    samples.sort_by(|a, b| error(a).total_cmp(&error(b)));
    Ok(Search {
        contender: contender.name,
        samples,
    })
}

/// The geometric mean of `errors`, or the first failure among them.
fn geometric_mean(errors: &[Result<f64, String>]) -> Result<f64, String> {
    let logarithms = errors.iter().cloned().map(|error| error.map(f64::ln));
    let sum = logarithms.sum::<Result<f64, String>>()?;
    Ok((sum / errors.len() as f64).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contenders::CONTENDERS;
    use crate::degradation::Degradation;

    #[test]
    fn the_same_seed_gives_the_same_factors_and_the_first_are_all_1() {
        let first = factors(1);
        assert_eq!(first, factors(1));
        assert_ne!(first, factors(2));
        assert_eq!((first.len(), first[0]), (SAMPLES, [1.0; 5]));
        assert_ne!(first[1], first[2]);
    }

    #[test]
    fn the_factors_are_spread_evenly_over_the_range_in_their_logarithm() {
        let logarithms: Vec<f64> = (0..200)
            .flat_map(|seed| factors(seed).into_iter().skip(1).flatten())
            .map(f64::log10)
            .collect();
        assert!(logarithms.iter().all(|logarithm| logarithm.abs() <= 1.0));
        for (from, to) in [(-1.0, -0.5), (-0.5, 0.0), (0.0, 0.5), (0.5, 1.0)] {
            let inside = logarithms
                .iter()
                .filter(|logarithm| (from..to).contains(*logarithm))
                .count();
            let share = inside as f64 / logarithms.len() as f64;
            assert!((share - 0.25).abs() < 0.01, "{share} from {from} to {to}");
        }
    }

    #[test]
    fn each_factor_goes_to_its_own_setting() {
        let tuning = scaled(&CONTENDERS[1].documented_defaults, &[2.0, 3.0, 4.0, 5.0, 6.0]);
        let expected = Tuning {
            accel_noise: 0.35 * 2.0,
            gyro_noise: 1.5e-2 * 3.0,
            accel_bias_walk: 2.2e-3 * 4.0,
            gyro_bias_walk: 1.1e-4 * 5.0,
            gnss_scale: 6.0,
            degradation: Degradation::NONE,
            moves_nose_first: false,
        };
        assert_eq!(tuning, expected);
    }

    #[test]
    fn the_room_is_that_to_the_nearer_edge() {
        let close = |factor: f64, expected: f64| assert!((room(factor) - expected).abs() < 1e-12, "{factor}");
        close(1.0, 10.0);
        close(5.0, 2.0);
        close(0.2, 2.0);
        close(10.0, 1.0);
        close(0.1, 1.0);
    }

    #[test]
    fn a_report_has_the_best_five_the_room_of_the_chosen_factors_and_why_sets_are_out() {
        let sample = |number, factor, error| Sample {
            number,
            factors: [1.0, factor, 1.0, 1.0, 1.0],
            tuning: CONTENDERS[0].documented_defaults,
            error,
        };
        let mut samples: Vec<Sample> = (0..6)
            .map(|number| sample(number, 8.0, Ok(2.0 + number as f64)))
            .collect();
        samples.push(sample(6, 1.0, Err("lost".to_owned())));
        let report = Search {
            contender: "it",
            samples,
        }
        .report();
        println!("{report}");
        assert!(report.contains("6.000") && !report.contains("7.000"), "{report}");
        assert!(report.contains("1 of 7 are out"), "{report}");
        assert!(report.contains("6 is out: lost"), "{report}");
        // 8 times could become 10 times: 1.25 times as much.
        assert!(report.contains("1.25"), "{report}");
    }
}
