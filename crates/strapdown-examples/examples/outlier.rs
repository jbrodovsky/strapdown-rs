//! Three wrong fixes in a row, for a filter with a gate and for one without.

use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::uom::si::length;
use strapdown::{
    Estimator, Geodetic, Ins, InsConfig, MeasurementKind, Micros, NavState15, SensorSample, SensorSource, Vec3,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{IMU_INTERVAL, gnss_errors, ground_error, imu_errors, ins_config, place, start_near};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Weave};

const DURATION: Micros = Micros(90_000_000);
const SEED: u64 = 1;

/// The error over the ground at each time, with `config`. What was done with the wrong fixes is written to `out`.
fn fly(config: InsConfig, out: &mut impl Write) -> Result<Vec<(f64, f64)>, Box<dyn std::error::Error>> {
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
    let mut ins = Ins::new(filter, start.time, config)?;
    let mut errors = Vec::new();
    // --8<-- [start:reports]
    let wrong = Micros(60_000_000)..Micros(63_000_000);
    while let Some(mut event) = sensors.next()? {
        let is_wrong = wrong.contains(&event.measured_at);
        if let SensorSample::Gnss(fix) = &mut event.sample
            && is_wrong
        {
            let axes = Geodetic::from_ecef(&fix.position)?.ned_to_ecef();
            fix.position = fix.position + axes * Vec3::north_east_down::<length::meter>(0.0, 40.0, 0.0);
        }
        let mut reports = Vec::new();
        ins.handle(&event, &mut |report| reports.push(report))?;
        for report in reports {
            if is_wrong && report.kind == MeasurementKind::GnssPosition {
                let (time, nis) = (report.measured_at.as_seconds(), report.nis.unwrap_or(f64::NAN));
                writeln!(out, "{time:.0} s: {:?}, with a NIS of {nis:.0}", report.outcome)?;
            }
        }
        // --8<-- [end:reports]
        if event.measured_at.0.is_multiple_of(200_000) {
            let error = ground_error(&ins.solution(), &sensors.truth())?;
            errors.push((event.measured_at.as_seconds(), error));
        }
    }
    let since_then = errors.iter().filter(|(time, _)| *time >= 60.0);
    let largest = since_then.map(|(_, error)| *error).fold(0.0, f64::max);
    writeln!(out, "largest error from 60 s on: {largest:.1} m")?;
    Ok(errors)
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    writeln!(out, "With the default gate:")?;
    let gated = fly(ins_config(), &mut out)?;
    writeln!(out, "Without a gate:")?;
    let without = InsConfig {
        gate: None,
        ..ins_config()
    };
    let open = fly(without, &mut out)?;

    if wants_figure() {
        let late = |errors: Vec<(f64, f64)>| errors.into_iter().filter(|(time, _)| *time >= 40.0);
        let figure = Figure::new("time (s)", "error over the ground (m)")
            .line("without a gate", Color::Orange, late(open))
            .line("with the default gate", Color::Blue, late(gated));
        writeln!(out, "wrote {}", figure.save("outlier")?.display())?;
    }
    Ok(())
}
