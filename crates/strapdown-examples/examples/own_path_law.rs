//! A path law of one's own, flown by the autopilot in the place of the usual one.

use std::f64::consts::FRAC_PI_4;
use std::io::{Write, stdout};

use strapdown::uom::si::length;
use strapdown::{Micros, Plant, SensorSource};
use strapdown_autopilot::orientate::vehicle::path::{CourseSetpoint, PathState};
use strapdown_autopilot::orientate::{Guidance, GuidanceError};
use strapdown_autopilot::{Autopilot, AutopilotConfig, CourseLaw, Leg, Multirotor, PathFollower, x500};
use strapdown_examples::figure::{Color, Corner, Figure};
use strapdown_examples::setup::meters_per_second;
use strapdown_examples::x500::{SAMPLE, hovering, navigation, plane, point, position};
use strapdown_examples::{ExampleResult, wants_figure};

const DURATION: Micros = Micros(40_000_000);
const SEED: u64 = 1;

// --8<-- [start:law]
/// Flies towards the leg at an angle that grows with the distance, up to 45 degrees.
struct Proportional {
    /// In rad for each metre.
    gain: f64,
}

impl Guidance for Proportional {
    type Scalar = f64;
    type State = PathState<f64>;
    type Setpoint = CourseSetpoint<f64>;

    fn update(&mut self, place: &PathState<f64>, _time_step: f64) -> Result<CourseSetpoint<f64>, GuidanceError> {
        let angle = (self.gain * place.cross_track_error()).clamp(-FRAC_PI_4, FRAC_PI_4);
        Ok(CourseSetpoint::new(
            place.path_course() - angle,
            place.path_course_rate(),
        ))
    }

    fn reset(&mut self) {}
}
// --8<-- [end:law]

/// Flies north from 20 m beside the line, and returns the way along it and the distance from it, in metres.
fn fly(law: impl CourseLaw) -> Result<Vec<(f64, f64)>, Box<dyn std::error::Error>> {
    let mut world = hovering(SEED)?;
    let config = AutopilotConfig {
        plane: plane()?,
        start_actuators: [x500::hover_speed(); 4],
        samples_per_command: 5,
    };
    // --8<-- [start:swap]
    let mut autopilot = Autopilot::new(
        navigation(&world)?,
        PathFollower::new(law),
        x500::geometric()?,
        Multirotor::new(&x500::properties(), &x500::response())?,
        config,
    )?;
    // --8<-- [end:swap]
    let line = Leg::Line {
        from: point(0.0, 20.0, 150.0),
        to: point(400.0, 20.0, 150.0),
    };
    autopilot.follow(line, meters_per_second(5.0))?;
    let mut way = Vec::new();
    while world.time() < DURATION {
        let mut events = Vec::new();
        while let Some(event) = world.next()? {
            events.push(event);
        }
        let output = autopilot.step(world.time(), &events, &mut |_report| {});
        world.command(&output.actuators)?;
        world.advance(Micros(world.time().0.saturating_add(SAMPLE.0)))?;
        if world.time().0.is_multiple_of(100_000) {
            let place = position(&world)?;
            way.push((
                place.north.get::<length::meter>(),
                place.east.get::<length::meter>() - 20.0,
            ));
        }
    }
    Ok(way)
}

/// The largest distance from the line over the last 10 s, in metres.
fn largest_at_the_end(way: &[(f64, f64)]) -> f64 {
    let last = way.iter().rev().take(100);
    last.map(|(_, beside)| beside.abs()).fold(0.0, f64::max)
}

fn main() -> ExampleResult {
    let own = fly(Proportional { gain: 0.1 })?;
    let usual = fly(x500::path_laws(meters_per_second(5.0))?.line_of_sight)?;

    let mut out = stdout().lock();
    writeln!(out, "Largest distance from the line over the last 10 s:")?;
    writeln!(out, "  own law:       {:.2} m", largest_at_the_end(&own))?;
    writeln!(out, "  line of sight: {:.2} m", largest_at_the_end(&usual))?;

    if wants_figure() {
        let figure = Figure::new("way along the line (m)", "beside the line (m)")
            .legend(Corner::LowerRight)
            .line("own law", Color::Orange, own)
            .line("line of sight", Color::Blue, usual);
        writeln!(out, "wrote {}", figure.save("own_path_law")?.display())?;
    }
    Ok(())
}
