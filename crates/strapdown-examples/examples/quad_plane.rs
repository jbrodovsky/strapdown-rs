//! An aircraft takes off on four rotors, flies on its wing, and lands on its rotors again.

use std::io::{Write, stdout};

use strapdown_examples::figure::{Color, Figure, save_panels};
use strapdown_examples::quad_plane::{Moment, fly};
use strapdown_examples::{ExampleResult, wants_figure};

fn main() -> ExampleResult {
    let flight = fly()?;
    let mut out = stdout().lock();
    writeln!(
        out,
        "{:>5}{:>9}{:>11}{:>9}{:>13}",
        "time", "height", "airspeed", "nose up", "on rotors"
    )?;
    for at in [19.0, 23.0, 26.0, 30.0, 55.0, 62.0, 66.0, 72.0, 85.0, 105.0, 134.0] {
        let now = flight.iter().find(|now| now.seconds >= at).ok_or("too short")?;
        writeln!(
            out,
            "{at:>3.0} s{:>7.1} m{:>7.1} m/s{:>8.1}°{:>11.0} %",
            now.height,
            now.airspeed,
            now.pitch,
            100.0 * now.on_rotors
        )?;
    }
    let in_flight = flight.iter().filter(|now| !now.is_on_ground && now.seconds > 1.0);
    let jump = in_flight.map(|now| now.jump).fold(0.0, f64::max);
    writeln!(
        out,
        "in the air, a step of 1 ms never changed the force by more than {jump:.4} g"
    )?;
    if wants_figure() {
        let line = |of: fn(&Moment) -> f64| flight.iter().step_by(200).map(move |now| (now.seconds, of(now)));
        let height = Figure::new("time (s)", "height (m)").line("height", Color::Blue, line(|now| now.height));
        let speed = Figure::new("time (s)", "airspeed (m/s)").line("airspeed", Color::Blue, line(|now| now.airspeed));
        let share = Figure::new("time (s)", "weight on the rotors (%)").line(
            "on the rotors",
            Color::Orange,
            line(|now| 100.0 * now.on_rotors),
        );
        writeln!(
            out,
            "wrote {}",
            save_panels("quad_plane", &[height, speed, share])?.display()
        )?;
    }
    Ok(())
}
