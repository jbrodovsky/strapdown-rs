//! An autopilot from its parts: a simulated x500 flies along a line and then round an orbit.

use std::io::{Write, stdout};

use strapdown::uom::si::length;
use strapdown::{Micros, Plant, SensorSource};
use strapdown_autopilot::{Autopilot, AutopilotConfig, Leg, Multirotor, PathFollower, PathPoint, Turn, x500};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{meters, meters_per_second};
use strapdown_examples::x500::{SAMPLE, hovering, navigation, plane, point, position};
use strapdown_examples::{ExampleResult, wants_figure};

const SEED: u64 = 1;

fn main() -> ExampleResult {
    // --8<-- [start:parts]
    let mut world = hovering(SEED)?;
    let speed = meters_per_second(5.0);
    let config = AutopilotConfig {
        plane: plane()?,
        start_actuators: [x500::hover_speed(); 4],
        samples_per_command: 5,
    };
    let mut autopilot = Autopilot::new(
        navigation(&world)?,
        PathFollower::new(x500::path_laws(speed)?.vector_field),
        x500::geometric()?,
        Multirotor::new(&x500::properties(), &x500::response())?,
        config,
    )?;
    // --8<-- [end:parts]

    let corner = point(100.0, 0.0, 160.0);
    let line = Leg::Line {
        from: point(0.0, 0.0, 150.0),
        to: corner,
    };
    let orbit = Leg::Orbit {
        center: point(100.0, 30.0, 160.0),
        radius: meters(30.0),
        direction: Turn::Right,
        turns: Some(1.0),
    };

    let mut out = stdout().lock();
    let mut track = Vec::new();
    for (name, leg) in [("line", line), ("orbit", orbit)] {
        // --8<-- [start:loop]
        autopilot.follow(leg, speed)?;
        loop {
            let mut events = Vec::new();
            while let Some(event) = world.next()? {
                events.push(event);
            }
            let output = autopilot.step(world.time(), &events, &mut |_report| {});
            world.command(&output.actuators)?;
            world.advance(Micros(world.time().0.saturating_add(SAMPLE.0)))?;
            track.push(position(&world)?);

            let remaining = output.status.setpoint.and_then(|setpoint| setpoint.remaining);
            if remaining.is_some_and(|way| way <= meters(0.0)) {
                break;
            }
        }
        // --8<-- [end:loop]
        let PathPoint { north, east, height } = position(&world)?;
        writeln!(
            out,
            "{:.1} s: at the end of the {name}, {:.1} m north, {:.1} m east, {:.1} m high",
            world.time().as_seconds(),
            north.get::<length::meter>(),
            east.get::<length::meter>(),
            height.get::<length::meter>(),
        )?;
    }

    if wants_figure() {
        let flown = track.iter().step_by(25).map(|point| {
            let (east, north) = (point.east, point.north);
            (east.get::<length::meter>(), north.get::<length::meter>())
        });
        let around = (0..=72_u32).map(|step| {
            let angle = (f64::from(step) * 5.0).to_radians();
            (30.0 * angle.sin() + 30.0, 30.0 * angle.cos() + 100.0)
        });
        let figure = Figure::new("east (m)", "north (m)")
            .dashed("the legs", Color::Orange, [(0.0, 0.0), (0.0, 100.0)])
            .dashed("", Color::Orange, around)
            .line("flown", Color::Blue, flown)
            .equal_axes();
        writeln!(out, "wrote {}", figure.save("autopilot")?.display())?;
    }
    Ok(())
}
