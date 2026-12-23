//! The x500 on the ground, before it takes off.

use super::{Knowledge, SEEDS, Trip, for_seeds, up};
use strapdown_autopilot::x500;

/// Its motors idle for a minute. The wind and the updrafts of its gusts must neither move nor tip it.
#[test]
fn it_stands_still_while_its_motors_idle() {
    let moved = for_seeds(SEEDS, |seed| {
        let mut trip = Trip::disarmed(Knowledge::True, seed, &up(10.0));
        trip.go_on_with_motors_at(&[x500::manoeuvres().idle_speed; 4], 60.0);
        let farthest = trip
            .moments
            .iter()
            .map(|moment| moment.place.norm())
            .fold(0.0, f64::max);
        let most_tilt = trip.moments.iter().map(|moment| moment.tilt).fold(0.0, f64::max);
        (farthest, most_tilt)
    });
    for (seed, (farthest, most_tilt)) in (1..).zip(&moved) {
        assert!(
            *farthest < 0.01 && *most_tilt < 0.5,
            "seed {seed}: {farthest} m, {most_tilt} degrees"
        );
    }
    let farthest = moved.iter().map(|(farthest, _)| farthest).copied().fold(0.0, f64::max);
    println!("in a minute, it moved by at most {:.2} mm", 1e3 * farthest);
}
