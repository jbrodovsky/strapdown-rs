//! Fixes that arrive after they were measured, and what an INS makes of them.
//!
//! The same simulated flights are navigated four times: with every fix on time, with each one 200 ms late and taken in by
//! a rollback or by a delayed horizon, and late but taken for new.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::collections::VecDeque;
use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::consistency::{self, chi_squared_bounds};
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::nalgebra::{UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, Estimator, Geodetic, GyroBiasWalk, History, Ins, InsConfig, InsFilter, InsNoise,
    LastingGnssError, LatitudeLongitude, MagBiasWalk, MeasurementReport, Micros, NavState15, NoCustom, Outcome, Rot,
    SensorEvent, SensorSample, SensorSource, StartBiases, StartSigmas, StartState, Vec3, WindWalk,
};
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Weave};

type State = NavState15<f64>;

const RUNS: u32 = 100;
const DURATION: Micros = Micros(60_000_000);
/// From then on, the errors count. The start's have gone by then.
const SETTLED: Micros = Micros(20_000_000);
const IMU_INTERVAL: Micros = Micros(10_000);
const DELAY: u64 = 200_000;
/// Room for 200 ms of steps, and for two fixes that split one.
const STEPS: usize = 24;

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

fn sigmas() -> StartSigmas {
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

fn imu_errors() -> ImuErrors {
    ImuErrors {
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        accel_turn_on: sigmas().accel_bias,
        gyro_turn_on: sigmas().gyro_bias,
        ..ImuErrors::bmi088()
    }
}

/// Five fixes a second, each between two IMU samples.
fn gnss_errors() -> GnssErrors {
    GnssErrors {
        sky: None,
        position_ned: [1.5, 1.5, 3.0].map(Length::new::<length::meter>),
        velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(200_000),
        first_at: Micros(104_000),
        lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.1, -0.2),
        lasting: None,
        gaps: None,
    }
}

fn config() -> InsConfig {
    let imu = imu_errors();
    InsConfig {
        gnss_lever_arm: gnss_errors().lever_arm,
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

/// The true state at the start, moved by errors with the deviations of [`sigmas`].
fn start(truth: &State, seed: u64) -> StartState {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    // The simulation uses streams 0 to 2 and 4 to 7 of the same seed, and leaves this one to the start.
    rng.set_stream(3);
    let mut draw = || Vector3::from_fn(|_, _| StandardNormal.sample(&mut rng));
    let sigmas = sigmas();
    let position = truth.position + Vec3::from_si(draw() * sigmas.position.value);
    let velocity = truth.velocity + Vec3::from_si(draw() * sigmas.velocity.value);
    let (tilt, heading) = (sigmas.tilt.value, sigmas.heading.value);
    let turn = origin().ned_to_ecef().raw() * draw().component_mul(&Vector3::new(tilt, tilt, heading));
    StartState {
        time: Micros(0),
        position,
        velocity,
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(turn) * truth.attitude.raw()),
        biases: StartBiases::default(),
        sigmas,
    }
}

/// When the fixes come, and what their stamps say.
#[derive(Clone, Copy, Debug)]
enum Fixes {
    OnTime,
    Late,
    /// Late, with the time at which they came for a stamp.
    TakenForNew,
}

/// One flight's events in the order in which they come, with the true state after each IMU sample.
struct Flight {
    events: Vec<SensorEvent>,
    truth: Vec<(Micros, State)>,
    start: StartState,
}

impl Flight {
    fn new(seed: u64, fixes: Fixes) -> Self {
        let motion = PrescribedMotion::new(origin(), Weave::default());
        let gnss = Some(gnss_errors());
        let mut sensors =
            SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, Seed::single(seed)).unwrap();
        let start = start(&sensors.truth(), seed);
        let (mut events, mut truth, mut late) = (Vec::new(), Vec::new(), VecDeque::<SensorEvent>::new());
        loop {
            let Ok(next) = sensors.next();
            let Some(mut event) = next else { break };
            if matches!(event.sample, SensorSample::Imu(_)) {
                while let Some(fix) = late.pop_front_if(|fix| fix.available_at < event.measured_at) {
                    events.push(fix);
                }
                events.push(event);
                truth.push((event.measured_at, sensors.truth()));
                continue;
            }
            match fixes {
                Fixes::OnTime => events.push(event),
                Fixes::Late | Fixes::TakenForNew => {
                    event.available_at = Micros(event.measured_at.0.saturating_add(DELAY));
                    if matches!(fixes, Fixes::TakenForNew) {
                        event.measured_at = event.available_at;
                    }
                    late.push_back(event);
                }
            }
        }
        Self { events, truth, start }
    }
}

/// What one flight gives.
struct Run {
    /// The mean squares of the errors of the present position, velocity and attitude, in SI units.
    errors: [f64; 3],
    /// Of the filter's state at its own time, at the end.
    nees: f64,
    reports: Vec<MeasurementReport>,
}

fn navigate<F, H>(flight: &Flight, mut ins: Ins<F, f64, 0, 15, NoCustom, H>) -> Run
where
    F: InsFilter<f64, 0, 15>,
    H: History<F, f64, 0, 15, NoCustom>,
{
    let mut reports = Vec::new();
    let mut errors = Vec::new();
    let mut truth = flight.truth.iter();
    for event in &flight.events {
        ins.handle(event, &mut |report| reports.push(report)).unwrap();
        if matches!(event.sample, SensorSample::Imu(_)) {
            let (time, truth) = truth.next().unwrap();
            let solution = ins.solution();
            assert_eq!(solution.time, *time);
            if *time >= SETTLED {
                errors.push([
                    (solution.position - truth.position).si().norm_squared(),
                    (solution.velocity - truth.velocity).si().norm_squared(),
                    (solution.attitude.raw().inverse() * truth.attitude.raw())
                        .angle()
                        .powi(2),
                ]);
            }
        }
    }
    ins.finish(&mut |report| reports.push(report)).unwrap();
    let (_, truth) = flight
        .truth
        .iter()
        .find(|(time, _)| *time == ins.filter_time())
        .unwrap();
    Run {
        errors: core::array::from_fn(|index| {
            errors.iter().map(|errors| errors[index]).sum::<f64>() / errors.len() as f64
        }),
        nees: consistency::nees(&ins.state(), &ins.covariance(), truth).unwrap(),
        reports,
    }
}

fn ekf(start: &StartState) -> Ekf<State> {
    Ekf::new(start.mean(), Dense::new(start.covariance().unwrap()).unwrap()).unwrap()
}

fn ukf(start: &StartState) -> Ukf<State> {
    Ukf::new(start.mean(), Dense::new(start.covariance().unwrap()).unwrap()).unwrap()
}

/// How an INS deals with what comes late.
#[derive(Clone, Copy, Debug)]
enum Way {
    None,
    Rollback,
    DelayedHorizon,
}

fn fly<F: InsFilter<f64, 0, 15>>(seed: u64, fixes: Fixes, way: Way, filter: fn(&StartState) -> F) -> Run {
    let flight = Flight::new(seed, fixes);
    let start = &flight.start;
    let filter = filter(start);
    let ins = Ins::new(filter, start.time, config()).unwrap();
    match way {
        Way::None => navigate(&flight, ins),
        Way::Rollback => navigate(&flight, ins.with_rollback::<STEPS>()),
        Way::DelayedHorizon => navigate(&flight, ins.with_delayed_horizon::<STEPS, 4>().unwrap()),
    }
}

/// The result of `run` for every seed, on as many threads as the machine has.
fn every_seed(run: impl Fn(u64) -> Run + Sync) -> Vec<Run> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let run = &run;
    let seeds = |first: usize| (0..u64::from(RUNS)).skip(first).step_by(threads);
    thread::scope(|scope| {
        // Every worker is started before the first is waited for.
        let mut workers = Vec::new();
        for first in 0..threads {
            workers.push(scope.spawn(move || seeds(first).map(run).collect::<Vec<_>>()));
        }
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    })
}

/// The root mean squares of the errors over all runs: of the position in m, the velocity in m/s and the attitude in rad.
fn rms(runs: &[Run]) -> [f64; 3] {
    core::array::from_fn(|index| {
        let squares = runs.iter().map(|run| run.errors[index]);
        (squares.sum::<f64>() / runs.len() as f64).sqrt()
    })
}

fn mean(numbers: impl IntoIterator<Item = f64>) -> f64 {
    let numbers: Vec<_> = numbers.into_iter().collect();
    numbers.iter().sum::<f64>() / numbers.len() as f64
}

/// Checks that the errors are at most 10% larger than with fixes on time, and that the filter is as wrong as it says.
fn assert_as_good_as_on_time(on_time: &[Run], late: &[Run], way: Way) {
    for (late, on_time) in rms(late).into_iter().zip(rms(on_time)) {
        assert!(
            (on_time..1.1 * on_time).contains(&late),
            "{way:?}: {late}, and {on_time} on time"
        );
    }
    let (low, high) = chi_squared_bounds(RUNS, 15, 0.95).unwrap();
    let nees = mean(late.iter().map(|run| run.nees));
    assert!((low..=high).contains(&nees), "{way:?}: {nees}");
    let nis = mean(
        late.iter()
            .flat_map(|run| &run.reports)
            .map(|report| report.nis.unwrap()),
    );
    assert!((2.95..3.05).contains(&nis), "{way:?}: {nis}");
}

fn check<F: InsFilter<f64, 0, 15>>(filter: fn(&StartState) -> F) {
    let on_time = every_seed(|seed| fly(seed, Fixes::OnTime, Way::None, filter));
    for way in [Way::Rollback, Way::DelayedHorizon] {
        let late = every_seed(|seed| fly(seed, Fixes::Late, way, filter));
        assert_as_good_as_on_time(&on_time, &late, way);
    }
}

#[test]
fn an_ekf_makes_as_much_of_late_fixes() {
    check(ekf);
}

#[test]
fn a_ukf_makes_as_much_of_late_fixes() {
    check(ukf);
}

#[test]
fn late_fixes_that_are_taken_for_new_make_the_position_ten_times_as_wrong() {
    let on_time = every_seed(|seed| fly(seed, Fixes::OnTime, Way::None, ekf));
    let taken_for_new = every_seed(|seed| fly(seed, Fixes::TakenForNew, Way::None, ekf));
    assert!(rms(&taken_for_new)[0] > 10.0 * rms(&on_time)[0]);
}

/// A rollback changes nothing if nothing is late. Each report is the same too, but comes later.
#[test]
fn a_rollback_gives_the_same_bits_if_nothing_is_late() {
    let [without, with] = [Way::None, Way::Rollback].map(|way| fly(1, Fixes::OnTime, way, ekf));
    assert_eq!(without.errors, with.errors);
    assert_eq!(without.nees.to_bits(), with.nees.to_bits());
    assert_eq!(without.reports, with.reports);
}

/// But for those of the last fixes, for which the filter with a delayed horizon still waits when the flight ends.
#[test]
fn every_measurement_is_reported_once() {
    let flight = Flight::new(1, Fixes::Late);
    let stamps: Vec<_> = flight
        .events
        .iter()
        .filter(|event| matches!(event.sample, SensorSample::Gnss(_)))
        .flat_map(|event| [event.measured_at; 2])
        .collect();
    let reported = |way| -> Vec<_> {
        let run = fly(1, Fixes::Late, way, ekf);
        assert!(run.reports.iter().all(|report| report.outcome != Outcome::Unused));
        run.reports.iter().map(|report| report.measured_at).collect()
    };
    assert_eq!(reported(Way::Rollback), stamps);
    let by_the_horizon = reported(Way::DelayedHorizon);
    assert!(stamps.starts_with(&by_the_horizon) && stamps.len() - by_the_horizon.len() <= 4);
}
