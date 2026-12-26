//! A small car that steers by the same angle at three speeds. The fastest asks for more than its tyres can hold.

use std::io::{Write, stdout};

use strapdown::nalgebra::{SVector, Vector2};
use strapdown::uom::si::f64::{Angle, Force, Length};
use strapdown::uom::si::{acceleration, force, length};
use strapdown::{LatitudeLongitude, Micros, NavError, Vec3, gravity};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{degrees, place};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{Car, CarActuators, Earth, Environment, FlightDynamics, Ground, Wind};

const STEP: Micros = Micros(1_000);
/// When the car starts to turn, after it got up to its speed.
const TURNS_AT: Micros = Micros(4_000_000);
const END: Micros = Micros(12_000_000);

/// What a car did.
struct Drive {
    /// Where it went from the start of the turn on, as east and north in metres.
    path: Vec<(f64, f64)>,
    /// How far it was from the middle of its circle at the end.
    radius: f64,
    /// How hard it turned at the end, in g.
    across: f64,
}

/// Drives at `speed`, in m/s, and then steers by `steering`.
fn drive(speed: f64, steering: Angle) -> Result<Drive, NavError> {
    let start = place()?;
    let below = LatitudeLongitude {
        latitude: start.latitude(),
        longitude: start.longitude(),
    };
    // --8<-- [start:car]
    let floor = Ground {
        height: start.height(),
        friction: 1.0489,
    };
    let calm = Environment {
        earth: Earth::wgs84(),
        wind: Wind::Calm,
        magnetic_field: Vec3::zeros(),
    };
    let (north, at_rest) = (Angle::default(), SVector::zeros());
    let mut car = FlightDynamics::on_ground(Car::f1tenth()?, calm, floor, below, north, at_rest, Micros(0))?;
    // --8<-- [end:car]

    let to_ned = start.ned_to_ecef().inverse();
    let mut turned_at = Vector2::zeros();
    let mut path = Vec::new();
    while car.time() < END {
        let forward = (car.state().attitude.inverse() * car.state().velocity).si().x;
        let turns = car.time() >= TURNS_AT;
        // --8<-- [start:step]
        let command = CarActuators {
            steering: if turns { steering } else { Angle::default() },
            drive: Force::new::<force::newton>(40.0 * (speed - forward)),
            brake: Force::default(),
        };
        car.step(&command, STEP)?;
        // --8<-- [end:step]
        let place = (to_ned * (car.state().position - start.to_ecef())).si().xy();
        if !turns {
            turned_at = place;
        } else if car.time().0.is_multiple_of(20_000) {
            path.push((place.y - turned_at.y, place.x - turned_at.x));
        }
    }
    let speed = car.state().velocity.norm();
    let turn = car.conditions()?.ground.map_or(0.0, |ground| ground.rate.si().z);
    let g = gravity(&car.state().position)
        .norm()
        .get::<acceleration::meter_per_second_squared>();
    Ok(Drive {
        path,
        radius: speed.value / turn,
        across: speed.value * turn / g,
    })
}

fn main() -> ExampleResult {
    let steering = degrees(10.0);
    let rolls: Length = Car::f1tenth()?.turning_radius(steering);
    let mut out = stdout().lock();
    writeln!(
        out,
        "Its wheels point round a circle of {:.2} m.",
        rolls.get::<length::meter>()
    )?;
    writeln!(out, "{:<10}{:>12}{:>14}", "speed", "radius", "across")?;
    let mut figure = Figure::new("east (m)", "north (m)").equal_axes();
    for (speed, color) in [(1.0, Color::Blue), (3.0, Color::Green), (6.0, Color::Orange)] {
        let Drive { path, radius, across } = drive(speed, steering)?;
        writeln!(out, "{:<10}{radius:>10.2} m{across:>12.2} g", format!("{speed} m/s"))?;
        figure = figure.line(&format!("{speed} m/s"), color, path);
    }
    if wants_figure() {
        writeln!(out, "wrote {}", figure.save("car")?.display())?;
    }
    Ok(())
}
