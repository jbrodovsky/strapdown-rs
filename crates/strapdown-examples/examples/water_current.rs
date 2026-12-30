//! A boat in a current, five minutes without GNSS, and a sensor that measures how the boat moves through the water.

use std::io::{Write, stdout};

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Frequency, Time, Velocity};
use strapdown::uom::si::velocity::meter_per_second;
use strapdown::uom::si::{acceleration, angular_velocity, frequency, time};
use strapdown::{
    BlockSigmas, Estimator, Geodetic, Ins, InsFilter, Micros, NavError, NavState, NavState15, Reading, SensorEvent,
    SensorSample, SensorSource, SourceId, StartState, Vec3, WaterSpeedSample, blocks,
};
use strapdown_examples::ExampleResult;
use strapdown_examples::setup::{
    IMU_INTERVAL, gnss_errors, ground_error, imu_errors, ins_config, place, start_near, stated_ground_error,
};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Weave};

const DURATION: Micros = Micros(420_000_000);
const OUTAGE_FROM: Micros = Micros(120_000_000);
const RUNS: u32 = 20;
/// The noise of each speed, in m/s.
const NOISE: f64 = 0.05;
/// The standard deviation of the current along north and east, in m/s.
const CURRENT: f64 = 0.5;

// --8<-- [start:filter]
const LIST: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::WATER_CURRENT;
type Afloat = NavState<f64, 2, 17, LIST>;

/// A filter that also estimates the current, which is about half a metre per second along north and along east.
fn with_current(start: &StartState) -> Result<Ekf<Afloat>, NavError> {
    let sigmas = BlockSigmas {
        water_current: Velocity::new::<meter_per_second>(CURRENT),
        ..BlockSigmas::default()
    };
    let covariance = start.covariance_with_blocks::<f64, 17, LIST>(&sigmas)?;
    Ok(Ekf::new(start.mean_with_blocks(), Dense::new(covariance)?)?)
}

/// What a sensor in the hull reads that moves through the water with `speed`, in m/s along the axes of the boat.
fn through_the_water(at: Micros, speed: Vector3<f64>) -> SensorEvent {
    let reading = |speed| Reading {
        value: Velocity::new::<meter_per_second>(speed),
        sigma: Velocity::new::<meter_per_second>(NOISE),
    };
    SensorEvent {
        measured_at: at,
        available_at: at,
        sample: SensorSample::WaterSpeed(WaterSpeedSample {
            source: SourceId(1),
            forward: Some(reading(speed.x)),
            right: Some(reading(speed.y)),
        }),
    }
}
// --8<-- [end:filter]

fn without_current(start: &StartState) -> Result<Ekf<NavState15<f64>>, NavError> {
    Ok(Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?)
}

/// A boat that goes north with 3 m/s and swings to both sides, and rolls a little.
fn boat() -> Result<Weave, NavError> {
    Weave::new(
        Velocity::new::<meter_per_second>(3.0),
        Acceleration::new::<acceleration::meter_per_second_squared>(0.2),
        Time::new::<time::second>(60.0),
        AngularVelocity::new::<angular_velocity::degree_per_second>(3.0),
        Frequency::new::<frequency::hertz>(0.2),
    )
}

/// How far off the position over the ground is at the end and how far the filter says that it may be, both in metres, and how
/// far off the current of the filter is, in m/s.
fn drive<F, const E: usize, const N: usize, const B: u32>(
    filter: impl Fn(&StartState) -> Result<F, NavError>,
    seed: u64,
) -> Result<[f64; 3], NavError>
where
    F: InsFilter<f64, E, N, B> + strapdown::estimate::filter::Filter<State = NavState<f64, E, N, B>>,
{
    let motion = PrescribedMotion::new(place()?, boat()?);
    let gnss = Some(gnss_errors());
    let mut sensors = SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, Seed::single(seed))?;
    let start = start_near(&sensors.truth(), Micros(0))?;
    let mut ins = Ins::new(filter(&start)?, start.time, ins_config())?;
    let mut random = ChaCha12Rng::seed_from_u64(seed);
    // The sensors use the first streams of the seed.
    random.set_stream(100);
    let mut normal = || -> f64 { StandardNormal.sample(&mut random) };
    let current = Vec3::north_east_down::<meter_per_second>(CURRENT * normal(), CURRENT * normal(), 0.0);
    while let Some(event) = sensors.next().unwrap_or(None) {
        let is_fix = matches!(event.sample, SensorSample::Gnss(_));
        if is_fix && event.measured_at >= OUTAGE_FROM {
            continue;
        }
        ins.handle(&event, &mut |_report| {})?;
        if !is_fix && event.measured_at.0.is_multiple_of(200_000) {
            let truth = sensors.truth();
            let to_ecef = Geodetic::from_ecef(&truth.position)?.ned_to_ecef();
            let moving = truth.attitude.inverse() * (truth.velocity - to_ecef * current);
            let measured = moving.si() + Vector3::new(normal(), normal(), 0.0) * NOISE;
            ins.handle(&through_the_water(event.measured_at, measured), &mut |_report| {})?;
        }
    }
    let solution = ins.solution();
    let learned = ins.state().water_current().unwrap_or_else(Vec3::zeros);
    Ok([
        ground_error(&solution, &sensors.truth())?,
        stated_ground_error(&solution),
        (current - learned).si().norm(),
    ])
}

/// The RMS over all runs of what [`drive`] gives.
fn mean_square_root(drive: impl Fn(u64) -> Result<[f64; 3], NavError>) -> Result<[f64; 3], NavError> {
    let mut sums = [0.0; 3];
    for seed in 1..=u64::from(RUNS) {
        for (sum, one) in sums.iter_mut().zip(drive(seed)?) {
            *sum += one * one;
        }
    }
    Ok(sums.map(|sum: f64| (sum / f64::from(RUNS)).sqrt()))
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    writeln!(
        out,
        "{:<17}{:>10}{:>12}{:>22}",
        "after 5 minutes", "off (m)", "stated (m)", "current off by (m/s)"
    )?;
    let rows = [
        ("15 states", mean_square_root(|seed| drive(without_current, seed))?),
        ("and the current", mean_square_root(|seed| drive(with_current, seed))?),
    ];
    for (name, [error, stated, current]) in rows {
        writeln!(out, "{name:<17}{error:>10.0}{stated:>12.0}{current:>22.2}")?;
    }
    Ok(())
}
