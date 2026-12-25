//! A thousand runs of `examples/simulate.toml`, with a filter that knows how noisy its IMU is and one that doesn't.

use std::io::{Write, stdout};
use std::num::NonZeroUsize;
use std::path::Path;
use std::thread;

use strapdown::uom::si::length;
use strapdown_cli::scenario::Scenario;
use strapdown_cli::simulation::{Batch, Consistency, simulate};
use strapdown_examples::figure::{Color, Corner, Figure, save_panels};
use strapdown_examples::{ExampleResult, wants_figure};

/// The largest horizontal error of each run in metres, from the smallest to the largest, and the share of the runs in which
/// it was no larger. The run is left out if the estimator with this `index` failed.
fn shares(batch: &Batch, index: usize) -> Vec<(f64, f64)> {
    let error = |run: &strapdown_cli::simulation::Run| {
        let result = run.results.get(index)?.as_ref().ok()?;
        Some(result.errors.horizontal.largest.get::<length::meter>())
    };
    let mut errors: Vec<_> = batch.runs.iter().filter_map(error).collect();
    errors.sort_by(f64::total_cmp);
    let count = batch.runs.len() as f64;
    let numbers = (1_u32..).map(f64::from);
    errors
        .into_iter()
        .zip(numbers)
        .map(|(error, number)| (error, 100.0 * number / count))
        .collect()
}

/// The NEES of the attitude at each moment, per degree of freedom.
fn attitude(consistency: &Consistency) -> Vec<(f64, f64)> {
    consistency
        .moments
        .iter()
        .map(|moment| (moment.time.as_seconds(), moment.nees.attitude))
        .collect()
}

fn main() -> ExampleResult {
    // --8<-- [start:simulate]
    let scenario = Scenario::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/simulate.toml"))?;
    let threads = thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
    let batch = simulate(&scenario, threads)?;
    // --8<-- [end:simulate]
    let mut out = stdout().lock();
    write!(out, "{batch}")?;

    if wants_figure() {
        let consistencies = [0, 1].map(|index| batch.consistency(index).ok_or("no run was finished"));
        let [knows, believes] = consistencies;
        let (knows, believes) = (knows?, believes?);
        let (least, most) = knows.range;
        let chance = knows
            .moments
            .iter()
            .map(|moment| (moment.time.as_seconds(), least, most));
        let sizes = Figure::new("largest error over the ground (m)", "runs with no more than that (%)")
            .legend(Corner::LowerRight)
            .line("told of the vibration", Color::Blue, shares(&batch, 0))
            .line("believes the datasheet", Color::Red, shares(&batch, 1));
        let nees = Figure::new("time (s)", "NEES of the attitude (1 is right)")
            .legend(Corner::UpperLeft)
            .band("chance", Color::Grey, chance)
            .line("told of the vibration", Color::Blue, attitude(&knows))
            .line("believes the datasheet", Color::Red, attitude(&believes));
        writeln!(out, "wrote {}", save_panels("many_runs", &[sizes, nees])?.display())?;
    }
    Ok(())
}
