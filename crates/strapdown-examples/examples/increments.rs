//! What the coning and sculling corrections are worth, on the increments of a perfect IMU.

use std::io::{Write, stdout};

use strapdown::uom::si::length;
use strapdown::{ImuIncrement, Micros, Motion, mechanize};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{IMU_INTERVAL, place};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Weave};

const DURATION: Micros = Micros(60_000_000);

/// How an increment becomes the motion that is mechanized.
type Correction = fn(Option<&ImuIncrement>, &ImuIncrement) -> Motion;

// --8<-- [start:corrections]
/// The increments as they are.
fn raw(_previous: Option<&ImuIncrement>, current: &ImuIncrement) -> Motion {
    Motion {
        rotation: current.angle,
        velocity: current.velocity,
        duration: current.interval.as_time(),
    }
}

/// The force turns with the body during the sample.
fn within_the_sample(_previous: Option<&ImuIncrement>, current: &ImuIncrement) -> Motion {
    Motion::corrected(None, current)
}

/// Coning and sculling too, for which the sample before is needed.
fn with_the_one_before(previous: Option<&ImuIncrement>, current: &ImuIncrement) -> Motion {
    Motion::corrected(previous, current)
}
// --8<-- [end:corrections]

/// How far the mechanization is from the truth after each second, in metres.
fn errors(flight: &PrescribedMotion<Weave>, correct: Correction) -> Vec<(f64, f64)> {
    let mut state = flight.truth(Micros(0));
    let mut previous = None;
    let mut errors = vec![(0.0, 0.0)];
    let mut time = Micros(0);
    while time < DURATION {
        let end = Micros(time.0.saturating_add(IMU_INTERVAL.0));
        let sample = flight.increment(time, end);
        state = mechanize(&state, &correct(previous.as_ref(), &sample));
        previous = Some(sample);
        time = end;
        if time.0.is_multiple_of(500_000) {
            let error = (state.position - flight.truth(time).position).norm();
            errors.push((time.as_seconds(), error.get::<length::meter>()));
        }
    }
    errors
}

fn main() -> ExampleResult {
    let flight = PrescribedMotion::new(place()?, Weave::default());
    let runs = [
        ("raw increments", Color::Orange, errors(&flight, raw)),
        (
            "rotation within the sample",
            Color::Blue,
            errors(&flight, within_the_sample),
        ),
        (
            "coning and sculling too",
            Color::Green,
            errors(&flight, with_the_one_before),
        ),
    ];

    let mut out = stdout().lock();
    writeln!(out, "{:<28}{:>22}", "", "off after 60 s (m)")?;
    for (name, _, errors) in &runs {
        let last = errors.last().map_or(0.0, |(_, error)| *error);
        writeln!(out, "{name:<28}{last:>22.4}")?;
    }

    if wants_figure() {
        let empty = Figure::new("time (s)", "position error (m)");
        let figure = runs
            .into_iter()
            .fold(empty, |figure, (name, color, errors)| figure.line(name, color, errors));
        writeln!(out, "wrote {}", figure.save("increments")?.display())?;
    }
    Ok(())
}
