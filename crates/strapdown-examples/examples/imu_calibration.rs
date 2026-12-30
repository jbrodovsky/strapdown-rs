//! `examples/simulate-calibration.toml` with an industrial and with a consumer IMU: a filter that learns the scale errors and
//! the misalignment of its IMU, and one that doesn't know of them.

use std::io::{Write, stdout};
use std::num::NonZeroUsize;
use std::path::Path;
use std::thread;

use strapdown::uom::si::length;
use strapdown_cli::scenario::Scenario;
use strapdown_cli::simulation::{Batch, Consistency, simulate};
use strapdown_examples::figure::{Color, Corner, Figure, save_panels};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::ImuModel;

const GRADES: [&str; 2] = ["industrial", "consumer"];
const FILTERS: [(&str, Color); 2] = [("without", Color::Red), ("with", Color::Blue)];

/// The runs of the scenario with an IMU of this grade.
fn runs(grade: &str) -> Result<Batch, Box<dyn std::error::Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/simulate-calibration.toml");
    let mut scenario = Scenario::read(&path)?;
    let imu = ImuModel::from_name(grade).ok_or("no such IMU")?;
    scenario.sensors.imu = imu.into();
    for estimator in &mut scenario.estimator {
        estimator.imu = Some(imu.into());
    }
    let threads = thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
    Ok(simulate(&scenario, threads)?)
}

/// The largest horizontal error of each run in metres, from the smallest to the largest, and the share of the runs in which
/// it was no larger. An error if the estimator with this `index` failed in one.
fn shares(batch: &Batch, index: usize) -> Result<Vec<(f64, f64)>, &'static str> {
    let error = |run: &strapdown_cli::simulation::Run| {
        let result = run.results.get(index)?.as_ref().ok()?;
        Some(result.errors.horizontal.largest.get::<length::meter>())
    };
    let errors: Option<Vec<_>> = batch.runs.iter().map(error).collect();
    let mut errors = errors.ok_or("a run failed")?;
    errors.sort_by(f64::total_cmp);
    let count = errors.len() as f64;
    let numbers = (1_u32..).map(f64::from);
    let shares = errors.into_iter().zip(numbers);
    Ok(shares.map(|(error, number)| (error, 100.0 * number / count)).collect())
}

/// The error that half of the runs stay below, in metres.
fn median(shares: &[(f64, f64)]) -> f64 {
    shares
        .iter()
        .find(|(_, share)| *share >= 50.0)
        .map_or(f64::NAN, |(error, _)| *error)
}

/// The NEES of the attitude at each moment, per degree of freedom, as a power of ten.
fn attitude(consistency: &Consistency) -> Vec<(f64, f64)> {
    consistency
        .moments
        .iter()
        .map(|moment| (moment.time.as_seconds(), moment.nees.attitude.log10()))
        .collect()
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    writeln!(
        out,
        "{:<12}{:<10}{:>12}{:>18}{:>18}",
        "IMU", "states", "off by", "attitude, 180 s", "attitude, 240 s"
    )?;
    let mut sizes =
        Figure::new("largest error over the ground (m)", "runs with no more than that (%)").legend(Corner::LowerRight);
    // Its lines are those of the figure above it.
    let mut nees = Figure::new("time (s)", "NEES of the attitude (power of ten, 0 is right)");
    for grade in GRADES {
        let batch = runs(grade)?;
        for (index, (name, color)) in FILTERS.into_iter().enumerate() {
            let shares = shares(&batch, index)?;
            let consistency = batch.consistency(index).ok_or("no run was finished")?;
            let at = |seconds: f64| {
                let moment = consistency
                    .moments
                    .iter()
                    .find(|moment| moment.time.as_seconds() >= seconds);
                moment.map_or(f64::NAN, |moment| moment.nees.attitude)
            };
            writeln!(
                out,
                "{grade:<12}{name:<10}{:>12}{:>18.2}{:>18.2}",
                format!("{:.1} m", median(&shares)),
                at(180.0),
                at(240.0)
            )?;
            let label = format!("{grade}, {name}");
            let nees_of_attitude = attitude(&consistency);
            (sizes, nees) = if grade == "industrial" {
                (
                    sizes.line(&label, color, shares),
                    nees.line("", color, nees_of_attitude),
                )
            } else {
                (
                    sizes.dashed(&label, color, shares),
                    nees.dashed("", color, nees_of_attitude),
                )
            };
        }
    }
    if wants_figure() {
        writeln!(
            out,
            "wrote {}",
            save_panels("imu_calibration", &[sizes, nees])?.display()
        )?;
    }
    Ok(())
}
