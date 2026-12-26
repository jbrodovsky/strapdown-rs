//! A boat that goes round in circles: in still water, beside the published model, and in a current.

use std::io::{Write, stdout};

use strapdown::nalgebra::SVector;
use strapdown::uom::si::f64::{Angle, AngularVelocity};
use strapdown::uom::si::{angular_velocity, velocity};
use strapdown::{LatitudeLongitude, LinearVelocity, Micros, Ned, Vec3};
use strapdown_examples::figure::{Color, Corner, Figure};
use strapdown_examples::setup::place;
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{Boat, BoatActuators, Earth, Environment, FlightDynamics, Water, Wind};

const STEP: Micros = Micros(1_000);
const END: Micros = Micros(40_000_000);
/// What the published model does with the same propellers: seconds, north, east, and more.
const PUBLISHED: &str = include_str!("../../strapdown-physics/tests/fixtures/otter/turn.csv");

/// Goes round in water that flows with `current`. Returns the way of the middle of the hulls, as east and north in metres,
/// ten times a second.
fn turn(current: Vec3<Ned, LinearVelocity>) -> ExampleResult<Vec<(f64, f64)>> {
    let start = place()?;
    let below = LatitudeLongitude {
        latitude: start.latitude(),
        longitude: start.longitude(),
    };
    // --8<-- [start:boat]
    let water = Water {
        current,
        ..Water::sea(start.height())
    };
    let calm = Environment {
        earth: Earth::wgs84(),
        wind: Wind::Calm,
        magnetic_field: Vec3::zeros(),
    };
    let (north, stopped) = (Angle::default(), SVector::zeros());
    let mut boat = FlightDynamics::afloat(Boat::otter()?, calm, water, below, north, stopped, Micros(0))?;
    // --8<-- [end:boat]

    let to_ned = start.ned_to_ecef().inverse();
    let middle = Boat::otter()?.middle;
    let from = boat.state().position + boat.state().attitude * middle;
    let mut path = Vec::new();
    while boat.time() < END {
        if boat.time().0.is_multiple_of(100_000) {
            let went = to_ned * (boat.state().position + boat.state().attitude * middle - from);
            path.push((went.si().y, went.si().x));
        }
        // --8<-- [start:step]
        let speed = AngularVelocity::new::<angular_velocity::radian_per_second>;
        let command = BoatActuators {
            left: speed(100.0),
            right: speed(60.0),
        };
        boat.step(&command, STEP)?;
        // --8<-- [end:step]
    }
    Ok(path)
}

/// The way of the published model, once a second.
fn published() -> ExampleResult<Vec<(f64, f64)>> {
    let mut path = Vec::new();
    for line in PUBLISHED.lines().skip(1) {
        let mut numbers = line.split(',').skip(1).map(str::parse::<f64>);
        let north = numbers.next().ok_or("no north")??;
        let east = numbers.next().ok_or("no east")??;
        path.push((east, north));
    }
    Ok(path)
}

fn main() -> ExampleResult {
    let still = turn(Vec3::zeros())?;
    let carried = turn(Vec3::north_east_down::<velocity::meter_per_second>(0.0, 0.5, 0.0))?;
    let published = published()?;

    let away = |one: &(f64, f64), other: &(f64, f64)| (one.0 - other.0).hypot(one.1 - other.1);
    let once_a_second = still.iter().step_by(10);
    let off = once_a_second.zip(&published).map(|(ours, theirs)| away(ours, theirs));
    let mut out = stdout().lock();
    writeln!(
        out,
        "in 40 s, it was never more than {:.1} cm from the published model",
        100.0 * off.fold(0.0, f64::max)
    )?;
    if let (Some(still), Some(carried)) = (still.last(), carried.last()) {
        writeln!(
            out,
            "a current of 0.5 m/s to the east took it {:.1} m along",
            away(still, carried)
        )?;
    }
    if wants_figure() {
        let figure = Figure::new("east (m)", "north (m)")
            .equal_axes()
            .legend(Corner::LowerRight)
            .line("still water", Color::Blue, still)
            .line("current of 0.5 m/s to the east", Color::Orange, carried)
            .dots("published model", Color::Black, published);
        writeln!(out, "wrote {}", figure.save("boat")?.display())?;
    }
    Ok(())
}
