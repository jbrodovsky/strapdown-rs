//! A receiver whose error lasts from fix to fix, and a filter with states for that error.
//!
//! Many runs of a simulated weave with fixes whose errors are a white part and a Gauss-Markov part. A filter that takes
//! every fix for independent becomes far too sure of its position. One with the three states of
//! [`blocks::GNSS_ERROR`] is as unsure as it is wrong, and its fixes are as far off as it expects.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::consistency::chi_squared_bounds;
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{SMatrix, Vector3};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Time, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, time, velocity};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, BlockNoise, BlockSigmas, Estimator, GaussMarkov, Geodetic, GyroBiasWalk, Ins,
    InsConfig, InsFilter, InsNoise, LastingGnssError, LatitudeLongitude, MagBiasWalk, MeasurementKind,
    MeasurementReport, Micros, NavState, NavState15, SensorSample, SensorSource, StartBiases, StartSigmas, StartState,
    Vec3, WindWalk, blocks,
};
use strapdown_physics::{GnssErrors, GnssLastingErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Weave};

const RUNS: u32 = 60;
const DURATION: Micros = Micros(300_000_000);
const IMU_INTERVAL: Micros = Micros(10_000);
/// The part of the receiver's error that lasts, along each axis, in metres.
const LASTING: f64 = 3.0;
/// How long it lasts, in seconds.
const LASTS: f64 = 100.0;

const WITH_GNSS_ERROR: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::GNSS_ERROR;
type WithGnssError = NavState<f64, 3, 18, WITH_GNSS_ERROR>;

fn start_sigmas() -> StartSigmas {
    StartSigmas {
        position: Length::new::<length::meter>(2.0),
        velocity: Velocity::new::<velocity::meter_per_second>(0.2),
        tilt: Angle::new::<angle::degree>(1.0),
        heading: Angle::new::<angle::degree>(2.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        baro_bias: Length::default(),
        mag_bias: MagneticFluxDensity::default(),
    }
}

fn origin() -> Geodetic {
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    Geodetic::new(below, Length::new::<length::meter>(100.0)).unwrap()
}

fn imu_errors() -> ImuErrors {
    ImuErrors {
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        accel_turn_on: start_sigmas().accel_bias,
        gyro_turn_on: start_sigmas().gyro_bias,
        ..ImuErrors::bmi088().with_vibration(5.0)
    }
}

/// A fix a second, with a metre of error that is new in each and three that last.
fn gnss_errors() -> GnssErrors {
    GnssErrors {
        sky: None,
        position_ned: [1.0, 1.0, 1.5].map(Length::new::<length::meter>),
        velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(1_000_000),
        first_at: Micros(1_004_000),
        lever_arm: Vec3::zeros(),
        lasting: Some(GnssLastingErrors {
            position_ned: [LASTING; 3].map(Length::new::<length::meter>),
            position_time_constant: Time::new::<time::second>(LASTS),
            velocity_ned: [Velocity::default(); 3],
            velocity_time_constant: Time::new::<time::second>(10.0),
        }),
        gaps: None,
    }
}

/// The filter's settings: what was simulated, and what it is told of the lasting error.
fn config(lasting_gnss_error: LastingGnssError) -> InsConfig {
    let imu = imu_errors();
    InsConfig {
        gate: None,
        lasting_gnss_error,
        ..InsConfig::new(InsNoise {
            accel: imu.accel_noise,
            gyro: imu.gyro_noise,
            accel_bias: imu.accel_bias_walk,
            gyro_bias: imu.gyro_bias_walk,
            baro_bias: BaroBiasWalk::from_si(0.0),
            mag_bias: MagBiasWalk::from_si(0.0),
            wind: WindWalk::LIGHT_TURBULENCE,
            blocks: BlockNoise {
                gnss_error: GaussMarkov {
                    deviation: Length::new::<length::meter>(LASTING),
                    time_constant: Time::new::<time::second>(LASTS),
                },
                ..BlockNoise::DEFAULT
            },
        })
    }
}

/// The true state at the start, with a position and a velocity that are off as [`start_sigmas`] say.
fn start(truth: &NavState15<f64>, seed: u64) -> StartState {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    // The simulation uses streams 0 to 2 and 4 to 7 of the same seed, and leaves this one to the start.
    rng.set_stream(3);
    let mut draw = || Vector3::from_fn(|_, _| StandardNormal.sample(&mut rng));
    let sigmas = start_sigmas();
    StartState {
        time: Micros(0),
        position: truth.position + Vec3::from_si(draw() * sigmas.position.value),
        velocity: truth.velocity + Vec3::from_si(draw() * sigmas.velocity.value),
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas,
    }
}

/// What one run gives.
struct Run {
    /// The error of the position at the end, squared and over the filter's own covariance: 3 if the filter is right.
    position_nees: f64,
    /// The NIS of every position after the first minute.
    position_nis: Vec<f64>,
}

/// One run of an INS with the filter that `filter` makes for the start, and these settings.
fn run<F, const E: usize, const N: usize, const B: u32>(
    seed: u64,
    filter: impl Fn(&StartState) -> F,
    config: InsConfig,
) -> Run
where
    F: InsFilter<f64, E, N, B> + strapdown::estimate::filter::Filter<State = NavState<f64, E, N, B>>,
{
    let motion = PrescribedMotion::new(origin(), Weave::default());
    let gnss = Some(gnss_errors());
    let mut sensors =
        SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, Seed::single(seed)).unwrap();
    let start = start(&sensors.truth(), seed);
    let mut ins = Ins::new(filter(&start), start.time, config).unwrap();
    let mut position_nis = Vec::new();
    loop {
        let Ok(next) = sensors.next();
        let Some(event) = next else { break };
        let late = event.measured_at.0 > 60_000_000;
        let mut report = |report: MeasurementReport| {
            if late && report.kind == MeasurementKind::GnssPosition {
                position_nis.push(report.nis.unwrap());
            }
        };
        ins.handle(&event, &mut report).unwrap();
    }
    let error = *(sensors.truth().position - ins.state().position).si();
    let covariance = ins.covariance().fixed_view::<3, 3>(0, 0).into_owned();
    Run {
        position_nees: error.dot(&(covariance.try_inverse().unwrap() * error)),
        position_nis,
    }
}

/// One run that starts from the first fix of the receiver, and ends ten fixes later. `is_told` says whether the filter knows
/// where its start is from.
fn run_from_a_fix(seed: u64, is_told: bool) -> Run {
    let motion = PrescribedMotion::new(origin(), Weave::default());
    let new_in_each = Length::new::<length::meter>(1.0);
    let gnss = GnssErrors {
        position_ned: [new_in_each; 3],
        first_at: Micros(1_000_000),
        ..gnss_errors()
    };
    let end = Micros(11_000_000);
    let mut sensors =
        SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, Some(gnss), end, Seed::single(seed)).unwrap();
    let mut ins = None;
    let mut position_nis = Vec::new();
    loop {
        let Ok(next) = sensors.next();
        let Some(event) = next else { break };
        let Some(ins) = &mut ins else {
            if let SensorSample::Gnss(fix) = event.sample {
                let mut start = start(&sensors.truth(), seed);
                start.time = event.measured_at;
                start.position = fix.position;
                start.sigmas.position = Length::new::<length::meter>(LASTING.hypot(1.0));
                let filter = with_gnss_error_from(&start, is_told);
                ins = Some(Ins::new(filter, start.time, config(LastingGnssError::NONE)).unwrap());
            }
            continue;
        };
        let mut report = |report: MeasurementReport| {
            if report.kind == MeasurementKind::GnssPosition {
                position_nis.push(report.nis.unwrap());
            }
        };
        ins.handle(&event, &mut report).unwrap();
    }
    let ins = ins.unwrap();
    let error = *(sensors.truth().position - ins.state().position).si();
    let covariance = ins.covariance().fixed_view::<3, 3>(0, 0).into_owned();
    Run {
        position_nees: error.dot(&(covariance.try_inverse().unwrap() * error)),
        position_nis,
    }
}

/// The means of the NEES of the position and of the NIS of the positions over all seeds, on as many threads as the
/// machine has.
fn means(run: impl Fn(u64) -> Run + Sync) -> (f64, f64) {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let run = &run;
    let runs: Vec<Run> = thread::scope(|scope| {
        let mut workers = Vec::new();
        for first in 0..threads {
            workers.push(scope.spawn(move || {
                (0..u64::from(RUNS))
                    .skip(first)
                    .step_by(threads)
                    .map(run)
                    .collect::<Vec<_>>()
            }));
        }
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    });
    let mean = |values: Vec<f64>| values.iter().sum::<f64>() / f64::from(u32::try_from(values.len()).unwrap());
    let nees = mean(runs.iter().map(|run| run.position_nees).collect());
    let nis = mean(runs.iter().flat_map(|run| run.position_nis.iter().copied()).collect());
    (nees, nis)
}

fn fifteen(start: &StartState) -> Ekf<NavState15<f64>> {
    Ekf::new(start.mean(), Dense::new(start.covariance().unwrap()).unwrap()).unwrap()
}

fn with_gnss_error(start: &StartState) -> Ekf<WithGnssError> {
    with_gnss_error_from(start, false)
}

fn with_gnss_error_from(start: &StartState, starts_from_a_fix: bool) -> Ekf<WithGnssError> {
    let sigmas = BlockSigmas {
        gnss_error: Length::new::<length::meter>(LASTING),
        starts_from_a_fix,
        ..BlockSigmas::default()
    };
    let covariance: SMatrix<f64, 18, 18> = start
        .covariance_with_blocks::<f64, 18, WITH_GNSS_ERROR>(&sigmas)
        .unwrap();
    Ekf::new(start.mean_with_blocks(), Dense::new(covariance).unwrap()).unwrap()
}

#[test]
fn a_filter_with_states_for_the_lasting_error_is_as_unsure_as_it_is_wrong() {
    let (low, high) = chi_squared_bounds(RUNS, 3, 0.95).unwrap();
    let (nees, nis) = means(|seed| run(seed, with_gnss_error, config(LastingGnssError::NONE)));
    println!("with states: NEES of the position {nees:.2} (band {low:.2} to {high:.2}), NIS {nis:.2}");
    assert!((low..=high).contains(&nees), "{nees}");
    assert!((2.7..3.3).contains(&nis), "{nis}");
}

#[test]
fn a_filter_that_takes_the_fixes_for_independent_is_far_too_sure() {
    let (_, high) = chi_squared_bounds(RUNS, 3, 0.95).unwrap();
    let (nees, nis) = means(|seed| run(seed, fifteen, config(LastingGnssError::NONE)));
    println!("without: NEES of the position {nees:.2}, NIS {nis:.2}");
    assert!(nees > 5.0 * high, "{nees}");
    // It expects each fix to be off by all that the receiver states, and they are off by the part that is new.
    assert!(nis < 1.5, "{nis}");
}

#[test]
fn a_filter_that_knows_that_its_start_is_a_fix_expects_the_next_ones_close_to_it() {
    let (low, high) = chi_squared_bounds(RUNS, 3, 0.95).unwrap();
    let (nees, nis) = means(|seed| run_from_a_fix(seed, true));
    println!("told: NEES of the position {nees:.2} (band {low:.2} to {high:.2}), NIS of the first ten fixes {nis:.2}");
    assert!((low..=high).contains(&nees), "{nees}");
    assert!((2.7..3.3).contains(&nis), "{nis}");
    let (nees, nis) = means(|seed| run_from_a_fix(seed, false));
    println!("not told: NEES of the position {nees:.2}, NIS of the first ten fixes {nis:.2}");
    assert!(nees > high, "{nees}");
    assert!(nis < 2.7, "{nis}");
}
