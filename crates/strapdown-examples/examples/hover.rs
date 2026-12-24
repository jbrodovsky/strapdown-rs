//! A closed loop: a simulated x500 holds its place in the wind, on the state that an INS estimates.

use std::io::{Write, stdout};

use strapdown::Micros;
use strapdown::uom::si::length;
use strapdown_examples::ExampleResult;
use strapdown_examples::hover::{distance, hover, world};

const SEED: u64 = 1;
const SECOND: u64 = 1_000_000;

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    let mut world = world(SEED)?;
    hover(&mut world, Micros(60 * SECOND), |world| {
        if world.time().0.is_multiple_of(15 * SECOND) {
            let off = distance(world)?.get::<length::meter>();
            writeln!(out, "{:.0} s: {off:.2} m from its place", world.time().as_seconds())?;
        }
        Ok(())
    })
}
