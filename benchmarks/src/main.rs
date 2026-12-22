//! Runs the contenders over recordings and prints how each did.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use strapdown::Micros;
use strapdown_benchmarks::contenders::CONTENDERS;
use strapdown_benchmarks::harness::{SETTLING, Score, score};
use strapdown_cli::score::Withhold;

/// Compares strapdown with other published filters on the same recordings.
///
/// Each gets the noise that its authors document, and is compared with the GNSS fixes that it wasn't
/// given. These are the same receiver's as the fixes that it was given, so the errors are distances
/// from GNSS, not from the truth. For the first 120 s of each run they all get every fix and nothing
/// counts.
#[derive(Debug, Parser)]
struct Arguments {
    /// Logs that `strapdown import` wrote.
    #[arg(required = true)]
    logs: Vec<PathBuf>,
    /// Give them one fix in this many seconds, and withhold the others.
    #[arg(long, value_name = "SECONDS", default_value = "5", value_parser = seconds)]
    keep_every: Micros,
    /// Instead, give them every fix for ON seconds, then none for OFF seconds, and so on.
    #[arg(long, num_args = 2, value_names = ["ON", "OFF"], value_parser = seconds, conflicts_with = "keep_every")]
    outage: Option<Vec<Micros>>,
}

fn seconds(text: &str) -> Result<Micros, String> {
    let seconds = text.parse().map_err(|error| format!("{error}"))?;
    Micros::from_seconds(seconds).ok_or_else(|| "it must be zero or more".to_owned())
}

impl Arguments {
    fn withhold(&self) -> Withhold {
        match self.outage.as_deref() {
            Some(&[on, off]) => Withhold::Outage { on, off },
            _ => Withhold::KeepEvery(self.keep_every),
        }
    }
}

fn main() -> ExitCode {
    let arguments = Arguments::parse();
    let mut failed = false;
    for log in &arguments.logs {
        println!("{}", log.display());
        println!(
            "  {:<14}{:>8}{:>10}{:>10}{:>10}{:>10}{:>9}{:>12}",
            "", "fixes", "median m", "rms m", "p95 m", "max m", "NIS/DOF", "not valid"
        );
        for contender in &CONTENDERS {
            let scored = score(contender, &contender.documented_defaults, log, arguments.withhold());
            failed |= scored.is_err();
            let result = scored.map_or_else(|error| format!("  failed: {error}"), |score| row(&score));
            println!("  {:<14}{result}", contender.name);
        }
    }
    if failed { ExitCode::FAILURE } else { ExitCode::SUCCESS }
}

/// The numbers of `score`, under the headings that [`main`] prints.
fn row(score: &Score) -> String {
    let errors = &score.errors;
    if errors.count == 0 {
        let settling = SETTLING.as_seconds();
        return format!("  nothing was scored: no fix was withheld after the first {settling} s of a run");
    }
    let not_valid = 100.0 * score.not_valid as f64 / score.solutions as f64;
    format!(
        "{:>8}{:>10.2}{:>10.2}{:>10.2}{:>10.2}{:>9.3}{:>10.1} %",
        errors.count, errors.median, errors.rms, errors.p95, errors.max, score.nis_per_degree, not_valid
    )
}

#[cfg(test)]
mod tests {
    use strapdown_cli::score::ErrorSummary;

    use super::*;

    fn score_of(errors: Vec<f64>, solutions: usize) -> Score {
        Score {
            errors: ErrorSummary::new(errors),
            nis_per_degree: 1.0,
            solutions,
            not_valid: solutions / 4,
        }
    }

    #[test]
    fn a_row_has_the_errors_and_how_often_the_filter_said_not_to_use_it() {
        let row = row(&score_of(vec![1.0, 2.0, 3.0], 200));
        let numbers: Vec<&str> = row.split_whitespace().collect();
        assert_eq!(numbers, ["3", "2.00", "2.16", "2.90", "3.00", "1.000", "25.0", "%"]);
    }

    /// A run can be shorter than the settling time, and a schedule can withhold nothing of a longer one.
    #[test]
    fn a_row_without_errors_says_that_nothing_was_scored() {
        for solutions in [0, 200] {
            let row = row(&score_of(Vec::new(), solutions));
            assert!(row.contains("nothing was scored") && !row.contains("NaN"), "{row}");
        }
    }
}
