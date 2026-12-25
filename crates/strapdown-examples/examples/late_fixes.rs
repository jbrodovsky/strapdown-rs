//! Fixes that come 200 ms late: what they cost if they are taken for new, and what is left of that with a rollback or a
//! delayed horizon.

use std::collections::VecDeque;
use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::{
    Estimator, Ins, Micros, NavSolution, NavState15, Outcome, SensorEvent, SensorSample, SensorSource, StartState,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{IMU_INTERVAL, gnss_errors, ground_error, imu_errors, ins_config, place, start_near};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Weave};

type Filter = Ekf<NavState15<f64>>;

const DURATION: Micros = Micros(120_000_000);
/// The errors count from here on.
const SETTLED: Micros = Micros(30_000_000);
const DELAY: u64 = 200_000;
const SEED: u64 = 1;

/// A flight: its start, and its events in the order in which they come, each with the true state then.
struct Flight {
    start: StartState,
    events: Vec<(SensorEvent, NavState15<f64>)>,
}

/// The time in seconds and the horizontal error in metres.
type Errors = Vec<(f64, f64)>;

/// Simulates a weave whose fixes come `delay` microseconds late.
fn fly(delay: u64) -> ExampleResult<Flight> {
    let motion = PrescribedMotion::new(place()?, Weave::default());
    let gnss = Some(gnss_errors());
    let mut sensors = SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, Seed::single(SEED))?;
    let start = start_near(&sensors.truth(), Micros(0))?;
    let (mut events, mut on_the_way) = (Vec::new(), VecDeque::<SensorEvent>::new());
    while let Some(mut event) = sensors.next()? {
        if matches!(event.sample, SensorSample::Gnss(_)) {
            event.available_at = Micros(event.measured_at.0.saturating_add(delay));
            on_the_way.push_back(event);
            continue;
        }
        // A fix comes before the IMU sample that ends after it.
        while let Some(fix) = on_the_way.pop_front_if(|fix| fix.available_at < event.measured_at) {
            events.push((fix, sensors.truth()));
        }
        events.push((event, sensors.truth()));
    }
    Ok(Flight { start, events })
}

/// The same flight, with fixes that have the time at which they came as their stamp.
fn taken_for_new(mut flight: Flight) -> Flight {
    for (event, _) in &mut flight.events {
        event.measured_at = event.available_at;
    }
    flight
}

/// Gives `flight` to `ins`, and returns its errors and how many measurements it used.
fn navigate(flight: &Flight, mut ins: impl Estimator) -> ExampleResult<(Errors, usize)> {
    let mut used = 0_usize;
    let mut count = |report: strapdown::MeasurementReport| {
        used = used.saturating_add(usize::from(report.outcome != Outcome::Unused));
    };
    let mut errors = Vec::new();
    for (event, truth) in &flight.events {
        ins.handle(event, &mut count)?;
        let solution: NavSolution = ins.solution();
        if matches!(event.sample, SensorSample::Imu(_)) && solution.time >= SETTLED {
            errors.push((solution.time.as_seconds(), ground_error(&solution, truth)?));
        }
    }
    // --8<-- [start:finish]
    ins.finish(&mut count)?;
    // --8<-- [end:finish]
    Ok((errors, used))
}

fn root_mean_square(errors: &Errors) -> f64 {
    let (sum, count) = errors.iter().fold((0.0, 0.0), |(sum, count), (_, error)| {
        (sum + error * error, count + 1.0)
    });
    f64::sqrt(sum / count)
}

fn main() -> ExampleResult {
    let (on_time, late) = (fly(0)?, fly(DELAY)?);
    let start = &late.start;
    let filter: Filter = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
    let ins = Ins::new(filter, start.time, ins_config())?;

    // --8<-- [start:late]
    // Room for 200 ms, with a fix or two that split a step.
    let rollback = ins.clone().with_rollback::<24>();
    let delayed = ins.clone().with_delayed_horizon::<24, 4>()?;
    // --8<-- [end:late]

    let runs = [
        ("on time", navigate(&on_time, ins.clone())?),
        ("rollback", navigate(&late, rollback)?),
        ("delayed horizon", navigate(&late, delayed)?),
        ("not used", navigate(&late, ins.clone())?),
        ("taken for new", navigate(&taken_for_new(late), ins)?),
    ];
    let mut out = stdout().lock();
    writeln!(out, "{:<16}{:>12}{:>18}", "fixes", "used", "error, RMS (m)")?;
    for (name, (errors, used)) in &runs {
        writeln!(out, "{name:<16}{used:>12}{:>18.2}", root_mean_square(errors))?;
    }

    if wants_figure() {
        let [(_, on_time), (_, rollback), _, _, (_, new)] = runs;
        let figure = Figure::new("time (s)", "error over the ground (m)")
            // Room for the legend above the data.
            .line("", Color::Grey, [(SETTLED.as_seconds(), 11.0)])
            .line("200 ms late, taken for new", Color::Red, new.0)
            .line("200 ms late, with a rollback", Color::Blue, rollback.0)
            .dashed("on time", Color::Grey, on_time.0);
        writeln!(out, "wrote {}", figure.save("late_fixes")?.display())?;
    }
    Ok(())
}
