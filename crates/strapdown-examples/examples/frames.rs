//! Vectors and angles with their frames and units, and a direction seen from the vehicle.

use std::io::{Write, stdout};

// --8<-- [start:imports]
use strapdown::uom::si::f64::{Angle, Length};
use strapdown::uom::si::{angle, length, velocity};
use strapdown::{Body, Geodetic, Ned, RollPitchHeading, Rot, Vec3};
// --8<-- [end:imports]
use strapdown_examples::ExampleResult;
use strapdown_examples::setup::place;

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    let place = place()?;

    // --8<-- [start:units]
    let heading = Angle::new::<angle::degree>(90.0);
    let height = Length::new::<length::meter>(100.0);
    let wind: Vec3<Ned, _> = Vec3::north_east_down::<velocity::meter_per_second>(3.0, -4.0, 0.0);

    // In another unit: north, east and down in km/h.
    let [north, east, _down]: [f64; 3] = wind.get::<velocity::kilometer_per_hour>().into();
    // --8<-- [end:units]
    writeln!(
        out,
        "at {:.0} m, the air moves {north:.1} km/h north and {east:.1} east",
        height.get::<length::meter>()
    )?;

    // --8<-- [start:turn]
    let attitude: Rot<Body, Ned> = Rot::from_roll_pitch_heading(RollPitchHeading {
        heading,
        ..RollPitchHeading::default()
    });
    // North, east and down become forward, right and down.
    let seen_from_the_vehicle: Vec3<Body, _> = attitude.inverse() * wind;
    // --8<-- [end:turn]
    let [forward, right, _]: [f64; 3] = seen_from_the_vehicle.get::<velocity::meter_per_second>().into();
    writeln!(
        out,
        "seen from a vehicle that heads east: {forward:.1} m/s forward and {right:.1} to the right"
    )?;

    let solution_attitude = place.ned_to_ecef() * attitude;
    let position = place.to_ecef();
    // --8<-- [start:attitude]
    let axes = Geodetic::from_ecef(&position)?.ned_to_ecef();
    let angles = (axes.inverse() * solution_attitude).roll_pitch_heading();
    // --8<-- [end:attitude]
    writeln!(out, "its heading: {:.0} degrees", angles.heading.get::<angle::degree>())?;
    Ok(())
}
