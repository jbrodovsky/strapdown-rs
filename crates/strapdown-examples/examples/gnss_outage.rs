//! A minute without GNSS: how far an INS drifts, and how far it says that it may be off.

use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::{Estimator, Ins, Micros, NavState15, SensorSample, SensorSource};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{
    IMU_INTERVAL, gnss_errors, ground_error, imu_errors, ins_config, place, start_near, stated_ground_error,
};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Weave};

const DURATION: Micros = Micros(180_000_000);
const SEED: u64 = 1;

fn main() -> ExampleResult {
    let motion = PrescribedMotion::new(place()?, Weave::default());
    let mut sensors = SimulatedSensors::new(
        motion,
        imu_errors(),
        IMU_INTERVAL,
        Some(gnss_errors()),
        DURATION,
        Seed::single(SEED),
    )?;
    let start = start_near(&sensors.truth(), Micros(0))?;
    let filter: Ekf<NavState15<f64>> = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
    let mut ins = Ins::new(filter, start.time, ins_config())?;

    let (mut errors, mut stated) = (Vec::new(), Vec::new());
    let mut out = stdout().lock();
    writeln!(out, "{:>8}{:>12}{:>14}", "time (s)", "off (m)", "stated (m)")?;
    // --8<-- [start:outage]
    let outage = Micros(90_000_000)..Micros(150_000_000);
    while let Some(event) = sensors.next()? {
        let is_fix = matches!(event.sample, SensorSample::Gnss(_));
        if is_fix && outage.contains(&event.measured_at) {
            continue;
        }
        ins.handle(&event, &mut |_report| {})?;
        // --8<-- [end:outage]
        let time = event.measured_at;
        if is_fix || !time.0.is_multiple_of(200_000) {
            continue;
        }
        let solution = ins.solution();
        let (error, sigma) = (
            ground_error(&solution, &sensors.truth())?,
            stated_ground_error(&solution),
        );
        errors.push((time.as_seconds(), error));
        stated.push((time.as_seconds(), 0.0, sigma));
        if time.0.is_multiple_of(15_000_000) && time >= Micros(75_000_000) {
            writeln!(out, "{:>8.0}{error:>12.2}{sigma:>14.2}", time.as_seconds())?;
        }
    }

    if wants_figure() {
        let figure = Figure::new("time (s)", "error over the ground (m)")
            .band("stated standard deviation", Color::Purple, stated)
            .line("true error", Color::Blue, errors);
        writeln!(out, "wrote {}", figure.save("gnss_outage")?.display())?;
    }
    Ok(())
}
