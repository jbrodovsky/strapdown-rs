//! The two examples fly, and stay at their legs.

use std::path::Path;
use std::time::{Duration, Instant};

use strapdown::uom::si::f64::Length;
use strapdown::uom::si::length;
use strapdown_cli::config::FlightConfig;
use strapdown_cli::fly;

use crate::common::folder;

/// Flies `examples/<name>.toml`, but into a folder of the test. The vehicle must stay within `limit` metres RMS of each
/// leg over the ground, and within 2 m of its height, as the design says.
fn check(name: &str, limit: f64) {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let mut config = FlightConfig::read(&examples.join(format!("{name}.toml"))).unwrap();
    config.output.folder = folder(name);
    let begin = Instant::now();
    let summary = fly::run(&config).unwrap();
    assert!(begin.elapsed() < Duration::from_secs(60));
    println!("{summary}");
    let meters = |number| Length::new::<length::meter>(number);
    for leg in &summary.legs {
        assert!(leg.distance.rms < meters(limit), "{summary}");
        assert!(leg.height.rms < meters(2.0), "{summary}");
    }
    assert!(summary.failures.is_empty(), "{summary}");
}

#[test]
fn the_multirotor_flies() {
    check("multirotor", 2.0);
}

#[test]
fn the_fixed_wing_flies() {
    check("fixed-wing", 3.0);
}
