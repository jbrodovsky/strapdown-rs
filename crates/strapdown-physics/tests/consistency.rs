//! The filter's stated uncertainty, checked against its real error over many simulated runs.
//!
//! Each run flies the default weave with simulated sensors whose noise the filter is told exactly,
//! from a starting error drawn from the uncertainty the filter is given. The normalised estimation
//! error squared (NEES) at the end of the run and the normalised innovation squared (NIS) of the
//! positions and velocities then follow chi-squared distributions, if the whole navigation chain is
//! right. All of this must hold without a gate and with the default one, which rejects one good
//! measurement in a thousand.
//!
//! The test cannot see everything. These pass all of its cases: no Coriolis term, no Earth
//! rotation in the attitude, no coning or sculling correction (`tests/mechanization.rs` is there
//! for those), accelerometer noise of 0.7 times the true one, zero bias walks, and a start whose
//! deviations are 0.9 times those from which its errors are drawn. From 0.85 to 0.7 times, only cases
//! with a gap fail.
//!
//! It only flies the weave, which turns and accelerates all the time. So it cannot see that a filter
//! at rest becomes sure of a heading that it can't know. The documentation of `strapdown::Ins` says
//! more about that.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::consistency::{self, chi_squared_bounds};
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::nalgebra::{self, RealField, SMatrix, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, Estimator, GateConfig, Geodetic, GyroBiasWalk, Ins, InsConfig, InsFilter, InsNoise,
    LastingGnssError, LatitudeLongitude, MagBiasWalk, MeasurementKind, MeasurementReport, Micros, NavState15, Outcome,
    Rot, SensorEvent, SensorSample, SensorSource, StartBiases, StartSigmas, StartState, Vec3, WindWalk,
};
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Weave};

const RUNS: u32 = 100;
/// Three degrees of freedom, about 12,000 fixes.
const NIS_POSITION: core::ops::Range<f64> = 2.85..3.15;
/// A velocity has three degrees of freedom too.
const NIS_VELOCITY: core::ops::Range<f64> = NIS_POSITION;
/// The share of all measurements that the default gate rejects: 1 in 1,000, or about 24 in 24,000,
/// with room for chance.
const REJECTED: core::ops::Range<f64> = 0.0005..0.002;

const DURATION: Micros = Micros(120_000_000);
const IMU_INTERVAL: Micros = Micros(10_000);
/// How long after the end of a gap the NEES is also taken: as soon as the filter has two samples, after the third fix
/// and later.
const AFTER_GAP: [Micros; 3] = [Micros(20_000), Micros(3_000_000), Micros(10_000_000)];

/// The uncertainty of the starting state, from which its errors are drawn.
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
    Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(45.0),
            longitude: Angle::new::<angle::degree>(10.0),
        },
        Length::new::<length::meter>(100.0),
    )
    .unwrap()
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

/// A fix a second, between IMU samples.
fn gnss_errors() -> GnssErrors {
    GnssErrors {
        sky: None,
        position_ned: [1.5, 1.5, 3.0].map(Length::new::<length::meter>),
        velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(1_000_000),
        first_at: Micros(1_004_000),
        lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.1, -0.2),
        lasting: None,
        gaps: None,
    }
}

/// The filter's settings: what was simulated, and `gate`.
fn config(gate: Option<GateConfig>) -> InsConfig {
    let imu = imu_errors();
    InsConfig {
        gnss_lever_arm: gnss_errors().lever_arm,
        gate,
        lasting_gnss_error: LastingGnssError::NONE,
        ..InsConfig::new(InsNoise {
            accel: imu.accel_noise,
            gyro: imu.gyro_noise,
            accel_bias: imu.accel_bias_walk,
            gyro_bias: imu.gyro_bias_walk,
            baro_bias: BaroBiasWalk::from_si(0.0),
            mag_bias: MagBiasWalk::from_si(0.0),
            wind: WindWalk::LIGHT_TURBULENCE,
            blocks: strapdown::BlockNoise::DEFAULT,
        })
    }
}

/// The true state at the start, moved by errors with the deviations of [`start_sigmas`].
fn start(truth: &NavState15<f64>, seed: u64) -> StartState {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    // The simulation uses streams 0 to 2 and 4 to 7 of the same seed, and leaves this one to the start.
    rng.set_stream(3);
    let mut draw = || Vector3::from_fn(|_, _| StandardNormal.sample(&mut rng));
    let sigmas = start_sigmas();
    let position = truth.position + Vec3::from_si(draw() * sigmas.position.value);
    let velocity = truth.velocity + Vec3::from_si(draw() * sigmas.velocity.value);
    let about_ned = draw().component_mul(&Vector3::new(
        sigmas.tilt.value,
        sigmas.tilt.value,
        sigmas.heading.value,
    ));
    let turn = origin().ned_to_ecef().raw() * about_ned;
    StartState {
        time: Micros(0),
        position,
        velocity,
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(turn) * truth.attitude.raw()),
        biases: StartBiases::default(),
        sigmas,
    }
}

/// What one run gives.
struct Run {
    /// At the end of the run.
    nees: f64,
    /// At each of [`AFTER_GAP`], in a run with a gap.
    nees_after_gap: Vec<f64>,
    /// Of every position, rejected or not.
    position_nis: Vec<f64>,
    /// Of every velocity, rejected or not.
    velocity_nis: Vec<f64>,
    /// For every measurement, 1 if it was rejected and 0 if not.
    rejected: Vec<f64>,
}

/// The gap of this `length` in the IMU data of the run with `seed`. It starts 0.12 s later with each seed,
/// so that the runs cover one period of the weave.
const fn gap_of(seed: u64, length: Micros) -> (Micros, Micros) {
    let from = 54_000_000_u64.saturating_add(seed.saturating_mul(120_000));
    (Micros(from), Micros(from.saturating_add(length.0)))
}

/// The NEES of `ins` against `truth`.
fn nees<T, F>(ins: &Ins<F, T, 0, 15>, truth: &NavState15<f64>) -> f64
where
    T: RealField + Copy,
    F: InsFilter<T, 0, 15>,
{
    let covariance = ins.covariance().map(nalgebra::convert_unchecked::<T, f64>);
    consistency::nees(&ins.state().cast(), &covariance, truth).unwrap()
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

/// One run of the filter that `filter` makes from a starting mean and covariance, behind `gate`.
fn run<T, F>(
    seed: u64,
    filter: fn(NavState15<T>, SMatrix<T, 15, 15>) -> F,
    gate: Option<GateConfig>,
    gap: Option<(Micros, Micros)>,
) -> Run
where
    T: RealField + Copy,
    F: InsFilter<T, 0, 15>,
{
    let motion = PrescribedMotion::new(origin(), Weave::default());
    let gnss = Some(gnss_errors());
    let mut sensors =
        SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, Seed::single(seed)).unwrap();
    let start = start(&sensors.truth(), seed);
    let mut ins = Ins::new(
        filter(start.mean(), start.covariance().unwrap()),
        start.time,
        config(gate),
    )
    .unwrap();

    let (mut position_nis, mut velocity_nis) = (Vec::new(), Vec::new());
    let mut rejected = Vec::new();
    let mut report = |report: MeasurementReport| {
        rejected.push(match report.outcome {
            Outcome::Accepted => 0.0,
            Outcome::Rejected => 1.0,
            Outcome::Forced | Outcome::Unused => panic!("seed {seed}: {report:?}"),
        });
        let nis = report.nis.unwrap();
        match report.kind {
            MeasurementKind::GnssPosition => position_nis.push(nis),
            MeasurementKind::GnssVelocity => velocity_nis.push(nis),
            _ => panic!("seed {seed}: {report:?}"),
        }
    };
    let moments = gap.map_or_else(Vec::new, |(_, until)| {
        AFTER_GAP.map(|after| Micros(until.0.saturating_add(after.0))).to_vec()
    });
    let mut nees_after_gap = Vec::new();
    let mut announced = false;
    let mut last = start.time;
    loop {
        let Ok(next) = sensors.next();
        let Some(event) = next else { break };
        last = event.measured_at;
        let Some(event) = across_gap(event, gap, &mut announced) else {
            continue;
        };
        ins.handle(&event, &mut report).unwrap();
        if matches!(event.sample, SensorSample::Imu(_)) && moments.contains(&event.measured_at) {
            assert_eq!(ins.filter_time(), event.measured_at, "seed {seed}");
            nees_after_gap.push(nees(&ins, &sensors.truth()));
        }
    }

    assert_eq!(ins.filter_time(), last, "seed {seed}: the filter is behind the truth");
    assert_eq!(nees_after_gap.len(), moments.len(), "seed {seed}");
    Run {
        nees: nees(&ins, &sensors.truth()),
        nees_after_gap,
        position_nis,
        velocity_nis,
        rejected,
    }
}

/// The result of `run` for every seed, on as many threads as the machine has.
fn every_seed(run: impl Fn(u64) -> Run + Sync) -> Vec<Run> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let run = &run;
    thread::scope(|scope| {
        // Every worker is started before the first is waited for.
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
    })
}

/// The means over all the runs of one case.
#[derive(Debug)]
struct Means {
    /// Of the NEES at the end.
    nees: f64,
    /// Of the NEES at each of [`AFTER_GAP`]; empty without a gap.
    nees_after_gap: Vec<f64>,
    /// Of the NIS of all the positions.
    position_nis: f64,
    /// Of the NIS of all the velocities.
    velocity_nis: f64,
    /// The share of the measurements that were rejected.
    rejected: f64,
}

fn mean(values: impl IntoIterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.into_iter().collect();
    values.iter().sum::<f64>() / values.len() as f64
}

/// The means of the runs of the filter that `filter` makes, behind `gate`. With the length of a `gap`, each run has
/// one at the time of its seed.
fn means<T, F>(
    filter: fn(NavState15<T>, SMatrix<T, 15, 15>) -> F,
    gate: Option<GateConfig>,
    gap: Option<Micros>,
) -> Means
where
    T: RealField + Copy,
    F: InsFilter<T, 0, 15>,
{
    let runs = every_seed(|seed| run(seed, filter, gate, gap.map(|length| gap_of(seed, length))));
    let moments = runs.first().map_or(0, |run| run.nees_after_gap.len());
    Means {
        nees: mean(runs.iter().map(|run| run.nees)),
        nees_after_gap: (0..moments)
            .map(|moment| mean(runs.iter().map(|run| run.nees_after_gap[moment])))
            .collect(),
        position_nis: mean(runs.iter().flat_map(|run| run.position_nis.iter().copied())),
        velocity_nis: mean(runs.iter().flat_map(|run| run.velocity_nis.iter().copied())),
        rejected: mean(runs.iter().flat_map(|run| run.rejected.iter().copied())),
    }
}

fn ekf<T: RealField + Copy>(mean: NavState15<T>, covariance: SMatrix<T, 15, 15>) -> Ekf<NavState15<T>> {
    Ekf::new(mean, Dense::new(covariance).unwrap()).unwrap()
}

fn ukf<T: RealField + Copy>(mean: NavState15<T>, covariance: SMatrix<T, 15, 15>) -> Ukf<NavState15<T>> {
    Ukf::new(mean, Dense::new(covariance).unwrap()).unwrap()
}

/// Where the mean NEES of all the runs lies with a probability of 95%, if the filter is consistent.
fn nees_band() -> (f64, f64) {
    chi_squared_bounds(RUNS, 15, 0.95).unwrap()
}

/// Checks the filter that `filter` makes without a gate and with the default one, and returns the
/// means of both cases.
fn assert_consistent<T, F>(filter: fn(NavState15<T>, SMatrix<T, 15, 15>) -> F, gap: Option<Micros>) -> [Means; 2]
where
    T: RealField + Copy,
    F: InsFilter<T, 0, 15>,
{
    let (low, high) = nees_band();
    [None, Some(GateConfig::default())].map(|gate| {
        let means = means(filter, gate, gap);
        let rejected = means.rejected;
        assert!(
            (low..=high).contains(&means.nees)
                && NIS_POSITION.contains(&means.position_nis)
                && NIS_VELOCITY.contains(&means.velocity_nis)
                && gate.map_or(rejected == 0.0, |_| REJECTED.contains(&rejected)),
            "{gate:?}: {means:?}"
        );
        means
    })
}

#[test]
fn ekf_in_double_precision() {
    assert_consistent(ekf::<f64>, None);
}

#[test]
fn ekf_in_single_precision() {
    assert_consistent(ekf::<f32>, None);
}

#[test]
fn ukf_in_double_precision() {
    assert_consistent(ukf::<f64>, None);
}

/// Checks the filter that `filter` makes after a gap of this `length`: it is never too sure, and if `soon_right`, it is
/// as wrong as it says from the third fix on.
fn assert_consistent_after<F>(filter: fn(NavState15<f64>, SMatrix<f64, 15, 15>) -> F, length: Micros, soon_right: bool)
where
    F: InsFilter<f64, 0, 15>,
{
    let (low, high) = nees_band();
    for means in assert_consistent(filter, Some(length)) {
        let [at_once, later @ ..] = means.nees_after_gap.as_slice() else {
            panic!("{length:?}: {means:?}");
        };
        let least = if soon_right { low } else { 0.0 };
        assert!(
            *at_once <= high && later.iter().all(|nees| (least..=high).contains(nees)),
            "{length:?}: {means:?}"
        );
    }
}

#[test]
fn ekf_after_gaps_at_every_phase_of_the_weave() {
    // The weave accelerates all the time, but smoothly. After about 40 to 200 ms, the filter allows for more than that,
    // and it is too careful for some seconds: over 500 runs, the NEES was 0.87 to 0.93 of what it should be after three
    // fixes.
    assert_consistent_after(ekf::<f64>, Micros(100_000), false);
    assert_consistent_after(ekf::<f64>, Micros(300_000), true);
    assert_consistent_after(ekf::<f64>, Micros(1_000_000), true);
}

#[test]
fn ukf_after_gaps_at_every_phase_of_the_weave() {
    assert_consistent_after(ukf::<f64>, Micros(1_000_000), true);
}
