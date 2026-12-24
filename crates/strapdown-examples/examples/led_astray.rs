//! GNSS leads a filter astray for a minute. Then a source that is trusted more takes over, once as a reference and once not.

use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::uom::si::length;
use strapdown::{
    Covariance, Estimator, Geodetic, Ins, MeasurementKind, Micros, NavError, NavState15, Outcome, PositionFix,
    SensorEvent, SensorSample, SensorSource, SourceId, Vec3,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{
    IMU_INTERVAL, gnss_errors, ground_error, imu_errors, ins_config, meters, place, start_near,
};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{GnssErrors, PrescribedMotion, Seed, SimulatedSensors, Weave};

const SEEDS: u64 = 20;
/// From when on the fixes of GNSS move away.
const ASTRAY: Micros = Micros(30_000_000);
/// When the other source takes over from GNSS.
const BACK: Micros = Micros(90_000_000);
/// When a filter that comes over has done so.
const SETTLED: Micros = Micros(100_000_000);
const END: Micros = Micros(180_000_000);
/// How fast the fixes move away, in m/s to the east.
const DRIFT: f64 = 0.5;
/// How good the other source is along each axis, in metres.
const SIGMA: f64 = 2.0;

fn sensors(gnss: GnssErrors, seed: u64) -> Result<SimulatedSensors<Weave>, NavError> {
    let motion = PrescribedMotion::new(place()?, Weave::default());
    SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, Some(gnss), END, Seed::single(seed))
}

/// What the other source says once a second from [`BACK`] on. It has the errors of a second receiver.
fn trusted_fixes(is_reference: bool, seed: u64) -> Result<Vec<SensorEvent>, Box<dyn std::error::Error>> {
    let errors = GnssErrors {
        position_ned: [SIGMA; 3].map(meters),
        ..gnss_errors()
    };
    let mut receiver = sensors(errors, seed.wrapping_add(1_000_000))?;
    let mut fixes = Vec::new();
    while let Some(event) = receiver.next()? {
        if let SensorSample::Gnss(fix) = event.sample
            && event.measured_at >= BACK
        {
            // --8<-- [start:reference]
            let sample = SensorSample::Position(PositionFix {
                source: SourceId(1),
                position: fix.position,
                covariance: Covariance::from_standard_deviations::<length::meter>([SIGMA; 3]),
                lever_arm: Vec3::zeros(),
                is_reference,
            });
            // --8<-- [end:reference]
            fixes.push(SensorEvent { sample, ..event });
        }
    }
    Ok(fixes)
}

/// The error over the ground at each time.
type Errors = Vec<(f64, f64)>;

/// Flies with the noise of `seed`, and also says how many fixes of the other source were rejected.
fn fly(is_reference: bool, seed: u64) -> Result<(Errors, usize), Box<dyn std::error::Error>> {
    let mut sensors = sensors(gnss_errors(), seed)?;
    let mut fixes = trusted_fixes(is_reference, seed)?.into_iter().peekable();
    let start = start_near(&sensors.truth(), Micros(0))?;
    let filter: Ekf<NavState15<f64>> = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
    let mut ins = Ins::new(filter, start.time, ins_config())?;
    let (mut errors, mut outcomes) = (Vec::new(), Vec::new());
    while let Some(mut event) = sensors.next()? {
        let time = event.measured_at;
        if let SensorSample::Gnss(fix) = &mut event.sample {
            if time >= BACK {
                continue;
            }
            let off = DRIFT * (time.as_seconds() - ASTRAY.as_seconds()).max(0.0);
            let axes = Geodetic::from_ecef(&fix.position)?.ned_to_ecef();
            fix.position = fix.position + axes * Vec3::north_east_down::<length::meter>(0.0, off, 0.0);
        }
        while let Some(fix) = fixes.next_if(|fix| fix.measured_at <= time) {
            ins.handle(&fix, &mut |report| {
                if matches!(report.kind, MeasurementKind::Position(_)) {
                    outcomes.push(report.outcome);
                }
            })?;
        }
        let is_imu = matches!(event.sample, SensorSample::Imu(_));
        ins.handle(&event, &mut |report| {
            if matches!(report.kind, MeasurementKind::Position(_)) {
                outcomes.push(report.outcome);
            }
        })?;
        if is_imu && time.0.is_multiple_of(200_000) {
            errors.push((time.as_seconds(), ground_error(&ins.solution(), &sensors.truth())?));
        }
    }
    let rejected = outcomes.iter().filter(|outcome| **outcome == Outcome::Rejected).count();
    Ok((errors, rejected))
}

/// The largest error from [`SETTLED`] on.
fn largest(errors: &Errors) -> f64 {
    let late = errors.iter().filter(|(time, _)| *time >= SETTLED.as_seconds());
    late.map(|(_, error)| *error).fold(0.0, f64::max)
}

/// Flies with each seed, and gives the errors of the first flight.
fn fly_all(is_reference: bool, out: &mut impl Write) -> Result<Errors, Box<dyn std::error::Error>> {
    let flights = (1..=SEEDS)
        .map(|seed| fly(is_reference, seed))
        .collect::<Result<Vec<_>, _>>()?;
    let mut worst: Vec<f64> = flights.iter().map(|(errors, _)| largest(errors)).collect();
    worst.sort_by(f64::total_cmp);
    let most_rejected = flights.iter().map(|(_, rejected)| *rejected).max().unwrap_or(0);
    write!(out, "  largest error from 10 s after the change on:")?;
    for (name, place) in [
        ("best", 0),
        ("median", worst.len() / 2),
        ("worst", worst.len().saturating_sub(1)),
    ] {
        write!(out, " {:.1} m ({name})", worst.get(place).unwrap_or(&f64::NAN))?;
    }
    writeln!(out)?;
    writeln!(out, "  fixes rejected: {most_rejected} of 91 at most")?;
    Ok(flights.into_iter().next().map_or_else(Vec::new, |(errors, _)| errors))
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    writeln!(out, "{SEEDS} flights, as a reference:")?;
    let reference = fly_all(true, &mut out)?;
    writeln!(out, "{SEEDS} flights, as any other source:")?;
    let other = fly_all(false, &mut out)?;

    if wants_figure() {
        let highest = other.iter().map(|(_, error)| *error).fold(0.0, f64::max);
        let figure = Figure::new("time (s)", "error over the ground (m)")
            .line("as any other source", Color::Orange, other)
            .line("as a reference", Color::Blue, reference)
            .dashed("it takes over", Color::Grey, [(90.0, 0.0), (90.0, highest)]);
        writeln!(out, "wrote {}", figure.save("led_astray")?.display())?;
    }
    Ok(())
}
