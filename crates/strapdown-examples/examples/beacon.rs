//! Two minutes without GNSS, with positions from a map or with the distances to three beacons in its place.

use std::io::{Write, stdout};

use strapdown_examples::beacon::{Aid, fly};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::{ExampleResult, wants_figure};

const SEED: u64 = 1;

fn main() -> ExampleResult {
    let flights = [Aid::None, Aid::Map, Aid::Beacons].map(|aid| fly(aid, SEED));
    let [nothing, map, beacons] = flights;
    let (nothing, map, beacons) = (nothing?.moments, map?.moments, beacons?.moments);

    let mut out = stdout().lock();
    writeln!(out, "Error over the ground, and what the INS stated for it, in metres:")?;
    writeln!(out, "{:>8}{:>18}{:>18}{:>18}", "time (s)", "nothing", "map", "beacons")?;
    for ((nothing, map), beacons) in nothing.iter().zip(&map).zip(&beacons) {
        if nothing.time >= 60.0 && nothing.time % 20.0 == 0.0 {
            write!(out, "{:>8.0}", nothing.time)?;
            for moment in [nothing, map, beacons] {
                write!(out, "{:>9.1} ({:>6.1})", moment.error, moment.stated)?;
            }
            writeln!(out)?;
        }
    }

    if wants_figure() {
        let errors = |moments: &[strapdown_examples::beacon::Moment]| -> Vec<_> {
            let late = moments.iter().filter(|moment| moment.time >= 40.0);
            late.map(|moment| (moment.time, moment.error)).collect()
        };
        let figure = Figure::new("time (s)", "error over the ground (m)")
            .line("positions from a map", Color::Orange, errors(&map))
            .line("distances to beacons", Color::Blue, errors(&beacons));
        writeln!(out, "wrote {}", figure.save("beacon")?.display())?;
    }
    Ok(())
}
