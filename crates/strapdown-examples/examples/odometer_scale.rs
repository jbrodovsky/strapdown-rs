//! Wheels whose size is known to 2 % only, two minutes without GNSS, and a filter that has learned how far they are off.

use std::io::{Write, stdout};

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::uom::si::f64::Velocity;
use strapdown::uom::si::velocity::meter_per_second;
use strapdown::{
    BlockSigmas, Estimator, Ins, InsFilter, Micros, NavError, NavState, NavState15, OdometrySample, Reading,
    SensorEvent, SensorSample, SensorSource, SourceId, StartState, blocks,
};
use strapdown_examples::ExampleResult;
use strapdown_examples::setup::{
    IMU_INTERVAL, gnss_errors, ground_error, imu_errors, ins_config, place, start_near, stated_ground_error,
};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Weave};

const DURATION: Micros = Micros(180_000_000);
const OUTAGE_FROM: Micros = Micros(60_000_000);
const DRIVES: u32 = 20;
/// The noise of each speed of the wheels, in m/s.
const NOISE: f64 = 0.1;
/// The standard deviation of the scale error of the wheels.
const SCALE: f64 = 0.02;

// --8<-- [start:filter]
const LIST: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::ODOMETER_SCALE;
type WithScale = NavState<f64, 1, 16, LIST>;

/// A filter that also estimates the scale error of the wheels, which is about 2 %.
fn with_scale(start: &StartState) -> Result<Ekf<WithScale>, NavError> {
    let sigmas = BlockSigmas {
        odometer_scale: SCALE,
        ..BlockSigmas::default()
    };
    let covariance = start.covariance_with_blocks::<f64, 16, LIST>(&sigmas)?;
    Ok(Ekf::new(start.mean_with_blocks(), Dense::new(covariance)?)?)
}
// --8<-- [end:filter]

fn without_scale(start: &StartState) -> Result<Ekf<NavState15<f64>>, NavError> {
    Ok(Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?)
}

/// What the wheels of a vehicle say that moves ahead with `speed`, in m/s, and can't slide sideways.
fn wheels(at: Micros, speed: f64) -> SensorEvent {
    let reading = |speed| Reading {
        value: Velocity::new::<meter_per_second>(speed),
        sigma: Velocity::new::<meter_per_second>(NOISE),
    };
    SensorEvent {
        measured_at: at,
        available_at: at,
        sample: SensorSample::Odometry(OdometrySample {
            source: SourceId(1),
            forward: Some(reading(speed)),
            right: Some(reading(0.0)),
            turn_rate: None,
        }),
    }
}

/// How far off the position over the ground is at the end and how far the filter says that it may be, both in metres, and what
/// is left of the scale error.
fn drive<F, const E: usize, const N: usize, const B: u32>(
    filter: impl Fn(&StartState) -> Result<F, NavError>,
    seed: u64,
) -> Result<[f64; 3], NavError>
where
    F: InsFilter<f64, E, N, B> + strapdown::estimate::filter::Filter<State = NavState<f64, E, N, B>>,
{
    let motion = PrescribedMotion::new(place()?, Weave::default());
    let gnss = Some(gnss_errors());
    let mut sensors = SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, Seed::single(seed))?;
    let start = start_near(&sensors.truth(), Micros(0))?;
    let mut ins = Ins::new(filter(&start)?, start.time, ins_config())?;
    let mut random = ChaCha12Rng::seed_from_u64(seed);
    // The sensors use the first streams of the seed.
    random.set_stream(100);
    let mut normal = || -> f64 { StandardNormal.sample(&mut random) };
    let scale_error = SCALE * normal();
    while let Some(event) = sensors.next().unwrap_or(None) {
        let is_fix = matches!(event.sample, SensorSample::Gnss(_));
        if is_fix && event.measured_at >= OUTAGE_FROM {
            continue;
        }
        ins.handle(&event, &mut |_report| {})?;
        if !is_fix && event.measured_at.0.is_multiple_of(200_000) {
            let truth = sensors.truth();
            let speed = (truth.attitude.inverse() * truth.velocity).si().x;
            let measured = (1.0 + scale_error) * speed + NOISE * normal();
            ins.handle(&wheels(event.measured_at, measured), &mut |_report| {})?;
        }
    }
    let solution = ins.solution();
    let learned = ins.state().odometer_scale().unwrap_or(0.0);
    Ok([
        ground_error(&solution, &sensors.truth())?,
        stated_ground_error(&solution),
        scale_error - learned,
    ])
}

/// The RMS over all drives of what [`drive`] gives.
fn mean_square_root(drive: impl Fn(u64) -> Result<[f64; 3], NavError>) -> Result<[f64; 3], NavError> {
    let mut sums = [0.0; 3];
    for seed in 1..=u64::from(DRIVES) {
        for (sum, one) in sums.iter_mut().zip(drive(seed)?) {
            *sum += one * one;
        }
    }
    Ok(sums.map(|sum: f64| (sum / f64::from(DRIVES)).sqrt()))
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    writeln!(
        out,
        "{:<22}{:>10}{:>12}{:>18}",
        "after 120 s", "off (m)", "stated (m)", "scale off by (%)"
    )?;
    let rows = [
        ("15 states", mean_square_root(|seed| drive(without_scale, seed))?),
        (
            "and the wheels' scale",
            mean_square_root(|seed| drive(with_scale, seed))?,
        ),
    ];
    for (name, [error, stated, scale]) in rows {
        writeln!(out, "{name:<22}{error:>10.1}{stated:>12.1}{:>18.2}", 100.0 * scale)?;
    }
    Ok(())
}
