//! Four minutes without GNSS in a car that waits at traffic lights: what an INS makes of the stops.

use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::time;
use strapdown::{BiasSigmas, Estimator, Ins, InsConfig, Micros, Movement, NavState15, SensorSample, SensorSource};
use strapdown_examples::figure::{Color, Figure, save_panels};
use strapdown_examples::setup::{
    IMU_INTERVAL, gnss_errors, ground_error, imu_errors, ins_config, meters_per_second, place, start_near,
    start_sigmas, stated_ground_error,
};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, StopAndGo};

const DURATION: Micros = Micros(300_000_000);
const LAST_FIX: Micros = Micros(60_000_000);
const SEED: u64 = 1;

/// At each time in seconds, how far the position is off and how far it is stated to be, in metres.
type Errors = Vec<(f64, f64, f64)>;

/// The settings of an INS for a car, which makes use of its stops.
fn config_with_stops() -> InsConfig {
    // --8<-- [start:config]
    let sigmas = start_sigmas();
    let biases = BiasSigmas {
        accel: sigmas.accel_bias,
        gyro: sigmas.gyro_bias,
        baro: sigmas.baro_bias,
        mag: sigmas.mag_bias,
    };
    // The noise of an IMU in a car that stands. The simulated one is as noisy on the way.
    let noise_at_rest = ins_config().noise;
    let config = InsConfig {
        standstill: Some(Movement::limits(&noise_at_rest, &biases)),
        ..ins_config()
    };
    // --8<-- [end:config]
    config
}

/// Drives for five minutes, of which only the first has fixes. The car waits for 15 s in every minute.
fn drive(config: InsConfig) -> ExampleResult<Errors> {
    let seconds = Time::new::<time::second>;
    let car = StopAndGo::new(meters_per_second(12.0), seconds(8.0), seconds(29.0), seconds(15.0))?;
    let mut sensors = SimulatedSensors::new(
        PrescribedMotion::new(place()?, car),
        imu_errors(),
        IMU_INTERVAL,
        Some(gnss_errors()),
        DURATION,
        Seed::single(SEED),
    )?;
    let start = start_near(&sensors.truth(), Micros(0))?;
    let filter: Ekf<NavState15<f64>> = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
    let mut ins = Ins::new(filter, start.time, config)?;
    let mut errors = Errors::new();
    while let Some(event) = sensors.next()? {
        let is_fix = matches!(event.sample, SensorSample::Gnss(_));
        if is_fix && event.measured_at > LAST_FIX {
            continue;
        }
        ins.handle(&event, &mut |_report| {})?;
        if !is_fix && event.measured_at.0.is_multiple_of(500_000) {
            let solution = ins.solution();
            let error = ground_error(&solution, &sensors.truth())?;
            errors.push((event.measured_at.as_seconds(), error, stated_ground_error(&solution)));
        }
    }
    Ok(errors)
}

fn panel(errors: &Errors, what: &str) -> Figure {
    Figure::new("time (s)", what)
        .band(
            "stated standard deviation",
            Color::Purple,
            errors.iter().map(|(time, _, stated)| (*time, 0.0, *stated)),
        )
        .line(
            "true error",
            Color::Blue,
            errors.iter().map(|(time, error, _)| (*time, *error)),
        )
}

fn main() -> ExampleResult {
    let (without, with) = (drive(ins_config())?, drive(config_with_stops())?);
    let mut out = stdout().lock();
    writeln!(out, "{:>8}{:>24}{:>24}", "", "without the stops", "with the stops")?;
    writeln!(
        out,
        "{:>8}{:>10}{:>14}{:>10}{:>14}",
        "time (s)", "off (m)", "stated (m)", "off (m)", "stated (m)"
    )?;
    for ((time, error, stated), (_, error_with, stated_with)) in without.iter().zip(&with) {
        if time % 60.0 == 0.0 {
            writeln!(
                out,
                "{time:>8.0}{error:>10.1}{stated:>14.1}{error_with:>10.1}{stated_with:>14.1}"
            )?;
        }
    }
    if wants_figure() {
        let panels = [
            panel(&without, "without the stops (m)"),
            panel(&with, "with the stops (m)"),
        ];
        writeln!(out, "wrote {}", save_panels("traffic_lights", &panels)?.display())?;
    }
    Ok(())
}
