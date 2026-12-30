//! Vehicles that drive off with a heading that is wrong by anything from 0 to 350 degrees, with one filter and with a
//! search.

use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::UnitQuaternion;
use strapdown::{
    Estimator, Geodetic, HeadingSearch, Ins, Micros, NavError, NavState15, Ned, Rot, SensorSample, SensorSource,
    StartState,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{
    IMU_INTERVAL, degrees, gnss_errors, ground_error, heading_error, imu_errors, ins_config, place, start_near,
};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Weave};

const DRIVES: u32 = 36;
const END: Micros = Micros(300_000_000);
/// From when on the errors count.
const SETTLED: Micros = Micros(60_000_000);

/// How one drive went.
struct Drive {
    /// How wrong the heading at the start was, in degrees.
    off: f64,
    /// How wrong it was at [`SETTLED`], in degrees.
    settled: f64,
    /// The largest error over the ground from then on, in metres.
    largest: f64,
    /// When only one estimator was left, in seconds.
    found: f64,
}

/// A start whose heading is `off` by this many degrees, and that says that it isn't known.
fn wrong_start(truth: &NavState15<f64>, off: f64) -> Result<StartState, NavError> {
    let mut start = start_near(truth, Micros(0))?;
    let axes = Geodetic::from_ecef(&truth.position)?.ned_to_ecef();
    let turn: Rot<Ned, Ned> = Rot::from_raw(UnitQuaternion::from_euler_angles(0.0, 0.0, off.to_radians()));
    start.attitude = axes * (turn * (axes.inverse() * start.attitude));
    start.sigmas.heading = degrees(180.0);
    Ok(start)
}

type Navigation = Ins<Ekf<NavState15<f64>>, f64, 0, 15>;

// --8<-- [start:navigation]
fn navigation(start: &StartState) -> Result<Navigation, NavError> {
    let filter = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?.with_covariance_reset(true);
    Ins::new(filter, start.time, ins_config())
}
// --8<-- [end:navigation]

fn drive(searches: bool, number: u32) -> Result<Drive, Box<dyn std::error::Error>> {
    let motion = PrescribedMotion::new(place()?, Weave::default());
    let seed = Seed::single(u64::from(number));
    let mut sensors = SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, Some(gnss_errors()), END, seed)?;
    let off = f64::from(number) * 360.0 / f64::from(DRIVES);
    let start = wrong_start(&sensors.truth(), off)?;
    // --8<-- [start:search]
    let mut navigator: HeadingSearch<_> = if searches {
        HeadingSearch::new(&start, navigation)?
    } else {
        HeadingSearch::without_search(navigation(&start)?)
    };
    // --8<-- [end:search]
    let (mut settled, mut largest, mut found) = (0.0, 0.0_f64, 0.0);
    while let Some(event) = sensors.next()? {
        navigator.handle(&event, &mut |_| {})?;
        if navigator.is_searching() {
            found = event.measured_at.as_seconds();
        }
        if event.measured_at < SETTLED || !matches!(event.sample, SensorSample::Imu(_)) {
            continue;
        }
        let (solution, truth) = (navigator.solution(), sensors.truth());
        if event.measured_at == SETTLED {
            settled = heading_error(&solution, &truth).abs();
        }
        largest = largest.max(ground_error(&solution, &truth)?);
    }
    Ok(Drive {
        off,
        settled,
        largest,
        found,
    })
}

/// The median and the largest of the numbers.
fn spread(numbers: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut sorted: Vec<f64> = numbers.collect();
    sorted.sort_by(f64::total_cmp);
    let at = |index: usize| sorted.get(index).copied().unwrap_or(f64::NAN);
    (at(sorted.len() / 2), at(sorted.len().saturating_sub(1)))
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    let drives = |searches| {
        (0..DRIVES)
            .map(|number| drive(searches, number))
            .collect::<Result<Vec<_>, _>>()
    };
    let (one, search) = (drives(false)?, drives(true)?);
    writeln!(out, "{:<25} {:>6} {:>6}", format!("{DRIVES} drives"), "median", "worst")?;
    for (name, drives) in [("one filter", &one), ("search", &search)] {
        let (median, worst) = spread(drives.iter().map(|drive| drive.settled));
        writeln!(out, "{name:<11} heading (deg) {median:>6.1} {worst:>6.1}")?;
        let (median, worst) = spread(drives.iter().map(|drive| drive.largest));
        writeln!(out, "{name:<11} position (m)  {median:>6.1} {worst:>6.1}")?;
    }
    let (median, worst) = spread(search.iter().map(|drive| drive.found));
    writeln!(
        out,
        "the search ended after {median:.0} s in the median, {worst:.0} s at the latest"
    )?;

    if wants_figure() {
        let points = |drives: &[Drive]| {
            drives
                .iter()
                .map(|drive| (drive.off, drive.largest))
                .collect::<Vec<_>>()
        };
        let figure = Figure::new(
            "heading at the start, off by (deg)",
            "largest error after the first minute (m)",
        )
        .dots("one filter", Color::Orange, points(&one))
        .dots("search", Color::Blue, points(&search));
        writeln!(out, "wrote {}", figure.save("unknown_heading")?.display())?;
    }
    Ok(())
}
