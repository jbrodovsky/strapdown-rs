//! The filter's stated uncertainty, checked against its real error over many simulated runs.
//!
//! Each run flies the default weave with simulated sensors whose noise the filter is told exactly,
//! from a starting error drawn from the uncertainty the filter is given. The normalised estimation
//! error squared (NEES) at the end of the run and the normalised innovation squared (NIS) of the
//! positions then follow chi-squared distributions, if the whole navigation chain is right.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::estimate::manifold::Manifold;
use strapdown::nalgebra::{self, RealField, SMatrix, UnitQuaternion, Vector3};
use strapdown::{
    Estimator, Geodetic, Ins, InsConfig, InsFilter, InsNoise, MeasurementKind, MeasurementReport, Micros, NavState15,
    Outcome, Rot, SensorEvent, SensorSample, SensorSource, StartSigmas, StartState, Vec3,
};
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, SimulatedSensors, Weave};

const RUNS: u64 = 100;
/// The 95% chi-squared band for the mean of 100 runs of 15 states.
const NEES_BAND: (f64, f64) = (13.946, 16.092);
/// Three degrees of freedom, about 12,000 fixes.
const NIS_POSITION: core::ops::Range<f64> = 2.85..3.15;

const DURATION: Micros = Micros(120_000_000);
const IMU_INTERVAL: Micros = Micros(10_000);
/// The gap in the IMU data of the last case.
const GAP: (Micros, Micros) = (Micros(60_000_000), Micros(70_000_000));

/// The uncertainty of the starting state, from which its errors are drawn.
const START_SIGMAS: StartSigmas = StartSigmas {
    position: 2.0,
    velocity: 0.2,
    tilt: 1.0_f64.to_radians(),
    heading: 2.0_f64.to_radians(),
    accel_bias: 0.03,
    gyro_bias: 1e-3,
};

const fn origin() -> Geodetic {
    Geodetic::from_degrees(45.0, 10.0, 100.0)
}

const fn imu_errors() -> ImuErrors {
    ImuErrors {
        accel_bias_walk: 1e-4,
        gyro_bias_walk: 1e-6,
        accel_turn_on: START_SIGMAS.accel_bias,
        gyro_turn_on: START_SIGMAS.gyro_bias,
        ..ImuErrors::BMI088.with_vibration(5.0)
    }
}

/// A fix a second, between IMU samples.
const fn gnss_errors() -> GnssErrors {
    GnssErrors {
        position_ned: [1.5, 1.5, 3.0],
        velocity_ned: [0.1, 0.1, 0.2],
        interval: Micros(1_000_000),
        first_at: Micros(1_004_000),
        lever_arm: Vec3::new(0.3, 0.1, -0.2),
    }
}

/// The filter's settings: what was simulated.
fn config() -> InsConfig<0> {
    let imu = imu_errors();
    InsConfig {
        gnss_lever_arm: gnss_errors().lever_arm,
        ..InsConfig::new(InsNoise {
            accel: imu.accel_noise,
            gyro: imu.gyro_noise,
            accel_bias: imu.accel_bias_walk,
            gyro_bias: imu.gyro_bias_walk,
            extra: [],
        })
    }
}

/// The true state at the start, moved by errors with the deviations of [`START_SIGMAS`].
fn start(truth: &NavState15<f64>, seed: u64) -> StartState {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    // The simulated sensors use streams 1 and 2 of the same seed.
    rng.set_stream(3);
    let mut draw = || Vector3::from_fn(|_, _| StandardNormal.sample(&mut rng));
    let sigmas = START_SIGMAS;
    let position = truth.position + Vec3::from_raw(draw() * sigmas.position);
    let velocity = truth.velocity + Vec3::from_raw(draw() * sigmas.velocity);
    let about_ned = draw().component_mul(&Vector3::new(sigmas.tilt, sigmas.tilt, sigmas.heading));
    let turn = origin().ned_to_ecef().raw() * about_ned;
    StartState {
        time: Micros(0),
        position,
        velocity,
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(turn) * truth.attitude.raw()),
        sigmas,
    }
}

/// What one run gives.
struct Run {
    /// At the end of the run.
    nees: f64,
    /// Of every position that was fused.
    position_nis: Vec<f64>,
}

/// What the filter is given for `event` when the IMU data have `gap`. The events inside the gap
/// are dropped, but for the first, in whose place the filter is told of the gap.
fn across_gap(event: SensorEvent, gap: Option<(Micros, Micros)>, announced: &mut bool) -> Option<SensorEvent> {
    let Some((from, until)) = gap.filter(|(from, until)| event.measured_at > *from && event.measured_at <= *until)
    else {
        return Some(event);
    };
    let announcement = SensorEvent {
        measured_at: from,
        available_at: from,
        sample: SensorSample::ImuGap { until },
    };
    (!core::mem::replace(announced, true)).then_some(announcement)
}

/// One run of the filter that `filter` makes from a starting mean and covariance.
fn run<T, F>(seed: u64, filter: fn(NavState15<T>, SMatrix<T, 15, 15>) -> F, gap: Option<(Micros, Micros)>) -> Run
where
    T: RealField + Copy,
    F: InsFilter<T, 0, 15>,
{
    let motion = PrescribedMotion::new(origin(), Weave::default());
    let gnss = Some(gnss_errors());
    let mut sensors = SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, seed).unwrap();
    let start = start(&sensors.truth(), seed);
    let mut ins = Ins::new(filter(start.mean(), start.covariance([])), start.time, config()).unwrap();

    let mut position_nis = Vec::new();
    let mut report = |report: MeasurementReport| {
        assert_eq!(report.outcome, Outcome::Accepted, "seed {seed}: {report:?}");
        if report.kind == MeasurementKind::GnssPosition {
            position_nis.push(report.nis.unwrap());
        }
    };
    let mut announced = false;
    let mut last = start.time;
    loop {
        let Ok(next) = sensors.next();
        let Some(event) = next else { break };
        last = event.measured_at;
        if let Some(event) = across_gap(event, gap, &mut announced) {
            ins.handle(&event, &mut report).unwrap();
        }
    }

    assert_eq!(ins.filter_time(), last, "seed {seed}: the filter is behind the truth");
    let error = sensors.truth().boxminus(&ins.state().cast());
    let covariance = ins.covariance().map(nalgebra::convert_unchecked::<T, f64>);
    let nees = error.dot(&covariance.cholesky().unwrap().solve(&error));
    Run { nees, position_nis }
}

/// The result of `run` for every seed, on as many threads as the machine has.
fn every_seed(run: impl Fn(u64) -> Run + Sync) -> Vec<Run> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let run = &run;
    thread::scope(|scope| {
        // Every worker is started before the first is waited for.
        let mut workers = Vec::new();
        for first in 0..threads {
            workers.push(scope.spawn(move || (0..RUNS).skip(first).step_by(threads).map(run).collect::<Vec<_>>()));
        }
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    })
}

/// The mean NEES at the end of the runs, and the mean NIS over all their positions.
fn means<T, F>(filter: fn(NavState15<T>, SMatrix<T, 15, 15>) -> F, gap: Option<(Micros, Micros)>) -> (f64, f64)
where
    T: RealField + Copy,
    F: InsFilter<T, 0, 15>,
{
    let runs = every_seed(|seed| run(seed, filter, gap));
    let nees = runs.iter().map(|run| run.nees).sum::<f64>() / runs.len() as f64;
    let position_nis: Vec<f64> = runs.iter().flat_map(|run| &run.position_nis).copied().collect();
    let nis = position_nis.iter().sum::<f64>() / position_nis.len() as f64;
    (nees, nis)
}

fn ekf<T: RealField + Copy>(mean: NavState15<T>, covariance: SMatrix<T, 15, 15>) -> Ekf<NavState15<T>> {
    Ekf::new(mean, Dense::new(covariance).unwrap()).unwrap()
}

fn ukf<T: RealField + Copy>(mean: NavState15<T>, covariance: SMatrix<T, 15, 15>) -> Ukf<NavState15<T>> {
    Ukf::new(mean, Dense::new(covariance).unwrap()).unwrap()
}

fn assert_consistent((nees, nis): (f64, f64)) {
    let (low, high) = NEES_BAND;
    assert!(
        (low..=high).contains(&nees) && NIS_POSITION.contains(&nis),
        "mean NEES {nees:.3}, mean position NIS {nis:.3}"
    );
}

#[test]
fn ekf_in_double_precision() {
    assert_consistent(means(ekf::<f64>, None));
}

#[test]
fn ekf_in_single_precision() {
    assert_consistent(means(ekf::<f32>, None));
}

#[test]
fn ukf_in_double_precision() {
    assert_consistent(means(ukf::<f64>, None));
}

#[test]
fn ekf_across_a_gap_in_the_imu_data() {
    // The NIS band is for runs without a gap: coasting adds far more noise than the motion needs.
    let (nees, nis) = means(ekf::<f64>, Some(GAP));
    let (low, high) = NEES_BAND;
    assert!(
        (low..=high).contains(&nees),
        "mean NEES {nees:.3}, mean position NIS {nis:.3}"
    );
}
