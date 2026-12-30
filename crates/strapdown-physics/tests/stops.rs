//! Cars that wait at traffic lights, with fixes and without, and what an INS makes of the stops.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::nalgebra::{Matrix3, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Time, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, time, velocity};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, BiasSigmas, Estimator, Geodetic, GyroBiasWalk, ImuIncrement, Ins, InsConfig,
    InsFilter, InsNoise, LastingGnssError, LatitudeLongitude, MagBiasWalk, MeasurementKind, Micros, Movement,
    NavState15, Rot, SensorSample, SensorSource, StartBiases, StartSigmas, StartState, Vec3, WindWalk,
};
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, StopAndGo};

type State = NavState15<f64>;

const RUNS: u64 = 40;
/// Four drives of a minute each, every one with a stop at its end. The last ends in a stop.
const DURATION: Micros = Micros(238_000_000);
/// After the second stop.
const LAST_FIX: Micros = Micros(120_000_000);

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

/// A car at 12 m/s that takes `ramp` seconds to pull off and to brake, and waits for 15 s in each minute.
fn car(ramp: f64) -> StopAndGo {
    let seconds = Time::new::<time::second>;
    let speed = Velocity::new::<velocity::meter_per_second>(12.0);
    StopAndGo::new(speed, seconds(ramp), seconds(45.0 - 2.0 * ramp), seconds(15.0)).unwrap()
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

/// How a car shakes its IMU.
#[derive(Clone, Copy, Debug)]
enum Road {
    /// It shakes the IMU while the car moves, to five times the noise at rest.
    Rough,
    /// The IMU has the same noise on the way and at a stop. This is the worst case: nothing but the speed that the filter
    /// has in mind tells a steady drive from a stop.
    Smooth,
}

/// How much more noise the IMU has on a rough road than at rest.
const SHAKING: f64 = 5.0;

/// The IMU at rest.
fn imu_errors() -> ImuErrors {
    ImuErrors {
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        accel_turn_on: sigmas().accel_bias,
        gyro_turn_on: sigmas().gyro_bias,
        ..ImuErrors::bmi088()
    }
}

fn gnss_errors() -> GnssErrors {
    GnssErrors {
        sky: None,
        position_ned: [1.5, 1.5, 3.0].map(Length::new::<length::meter>),
        velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(1_000_000),
        first_at: Micros(1_004_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    }
}

/// The filter is told the noise on the way, and the standstill that at rest.
fn config(road: Road, uses_stops: bool) -> InsConfig {
    let sigmas = sigmas();
    let noise = noise_of(match road {
        Road::Rough => imu_errors().with_vibration(SHAKING),
        Road::Smooth => imu_errors(),
    });
    let biases = BiasSigmas {
        accel: sigmas.accel_bias,
        gyro: sigmas.gyro_bias,
        baro: sigmas.baro_bias,
        mag: sigmas.mag_bias,
    };
    InsConfig {
        standstill: uses_stops.then(|| Movement::limits(&noise_of(imu_errors()), &biases)),
        lasting_gnss_error: LastingGnssError::NONE,
        ..InsConfig::new(noise)
    }
}

fn noise_of(imu: ImuErrors) -> InsNoise {
    InsNoise {
        accel: imu.accel_noise,
        gyro: imu.gyro_noise,
        accel_bias: imu.accel_bias_walk,
        gyro_bias: imu.gyro_bias_walk,
        baro_bias: BaroBiasWalk::from_si(0.0),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::LIGHT_TURBULENCE,
        blocks: strapdown::BlockNoise::DEFAULT,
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

/// The squares of an error, and of what was stated for it.
#[derive(Clone, Copy, Debug, Default)]
struct Square {
    real: f64,
    stated: f64,
}

/// What the car knows at the end: its place over the ground, its velocity, its tilt and its heading, in SI units.
type AtTheEnd = [Square; 4];

const NAMES: [&str; 4] = ["ground", "velocity", "tilt", "heading"];

/// Adds the noise to `sample` that a rough road has on top of that at rest.
fn shake(sample: &mut ImuIncrement, rng: &mut ChaCha12Rng) {
    let root = sample.interval.as_seconds().sqrt() * (SHAKING * SHAKING - 1.0).sqrt();
    let mut draw = |density: f64| Vector3::from_fn(|_, _| StandardNormal.sample(rng)) * density * root;
    let imu = imu_errors();
    sample.velocity = sample.velocity + Vec3::from_si(draw(imu.accel_noise.si()));
    sample.angle = sample.angle + Vec3::from_si(draw(imu.gyro_noise.si()));
}

/// Drives until `last_fix` with fixes and then without. Also returns how fast the car was at most when the INS took it to
/// stand, in m/s.
fn drive<F: InsFilter<f64, 0, 15>>(
    road: Road,
    ramp: f64,
    last_fix: Micros,
    uses_stops: bool,
    seed: u64,
    filter: impl Fn(&StartState) -> F,
) -> (AtTheEnd, f64) {
    let motion = PrescribedMotion::new(origin(), car(ramp));
    let (imu, gnss) = (imu_errors(), Some(gnss_errors()));
    let mut sensors = SimulatedSensors::new(motion, imu, Micros(10_000), gnss, DURATION, Seed::single(seed)).unwrap();
    let start = start(&sensors.truth(), seed);
    let mut ins = Ins::new(filter(&start), start.time, config(road, uses_stops)).unwrap();
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    rng.set_stream(8);
    let mut fastest: f64 = 0.0;
    loop {
        let Ok(next) = sensors.next();
        let Some(mut event) = next else { break };
        if matches!(event.sample, SensorSample::Gnss(_)) && event.measured_at > last_fix {
            continue;
        }
        let speed = sensors.truth().velocity.norm().get::<velocity::meter_per_second>();
        if let (Road::Rough, SensorSample::Imu(sample)) = (road, &mut event.sample)
            && speed > 0.0
        {
            shake(sample, &mut rng);
        }
        let mut look = |kind| {
            if kind == MeasurementKind::StandingStill {
                fastest = fastest.max(speed);
            }
        };
        ins.handle(&event, &mut |report| look(report.kind)).unwrap();
    }
    (at_the_end(&ins, &sensors.truth()), fastest)
}

fn at_the_end(ins: &impl Estimator, truth: &State) -> AtTheEnd {
    let solution = ins.solution();
    let to_ned = origin().ned_to_ecef().inverse();
    let position = *(to_ned * (solution.position - truth.position)).si();
    let velocity = *(to_ned * (solution.velocity - truth.velocity)).si();
    let turn = to_ned.raw() * (solution.attitude.raw() * truth.attitude.raw().inverse()).scaled_axis();
    let level = |error: Vector3<f64>, covariance: &Matrix3<f64>| Square {
        real: error.xy().norm_squared(),
        stated: covariance.m11 + covariance.m22,
    };
    let velocity_covariance = solution.velocity_covariance;
    [
        level(position, solution.position_covariance.si()),
        Square {
            real: velocity.norm_squared(),
            stated: velocity_covariance.si().trace(),
        },
        level(turn, solution.attitude_covariance.si()),
        Square {
            real: turn.z * turn.z,
            stated: solution.attitude_covariance.si().m33,
        },
    ]
}

/// The mean over [`RUNS`] cars, and the fastest of the speeds.
fn mean(drive: impl Fn(u64) -> (AtTheEnd, f64) + Sync) -> (AtTheEnd, f64) {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let drive = &drive;
    let seeds = |first: usize| (0..RUNS).skip(first).step_by(threads);
    let runs: Vec<_> = thread::scope(|scope| {
        // Every worker is started before the first is waited for.
        let mut workers = Vec::new();
        for first in 0..threads {
            workers.push(scope.spawn(move || seeds(first).map(drive).collect::<Vec<_>>()));
        }
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    });
    let mut mean = AtTheEnd::default();
    let mut fastest: f64 = 0.0;
    for (run, speed) in &runs {
        fastest = fastest.max(*speed);
        for (sum, square) in mean.iter_mut().zip(run) {
            sum.real += square.real / RUNS as f64;
            sum.stated += square.stated / RUNS as f64;
        }
    }
    (mean, fastest)
}

fn ekf(start: &StartState) -> Ekf<State> {
    Ekf::new(start.mean(), Dense::new(start.covariance().unwrap()).unwrap()).unwrap()
}

fn ukf(start: &StartState) -> Ukf<State> {
    Ukf::new(start.mean(), Dense::new(start.covariance().unwrap()).unwrap()).unwrap()
}

/// Checks that no real error is much larger than the stated one. 40 runs of one number scatter by 22%, and the stated
/// ones have to be right to within half of them.
fn assert_honest(name: &str, mean: &AtTheEnd) {
    for (what, square) in NAMES.iter().zip(mean) {
        let ratio = square.real / square.stated;
        println!(
            "{name}, {what}: {:.4} with {:.4} stated",
            square.real.sqrt(),
            square.stated.sqrt()
        );
        assert!(
            ratio < 1.5,
            "{name}, {what}: the square is {ratio} times the stated one"
        );
    }
}

fn ground_error(mean: &AtTheEnd) -> f64 {
    mean[0].real.sqrt()
}

#[test]
fn stops_keep_a_car_without_fixes_on_its_way() {
    let without = mean(|seed| drive(Road::Rough, 8.0, LAST_FIX, false, seed, ekf)).0;
    assert!(ground_error(&without) > 300.0, "{} m", ground_error(&without));
    let with_ekf = mean(|seed| drive(Road::Rough, 8.0, LAST_FIX, true, seed, ekf));
    let with_ukf = mean(|seed| drive(Road::Rough, 8.0, LAST_FIX, true, seed, ukf));
    println!("without the stops: {:.0} m", ground_error(&without));
    for (name, (mean, fastest)) in [("EKF", with_ekf), ("UKF", with_ukf)] {
        assert_honest(name, &mean);
        assert!(fastest < 0.3, "{name}: taken to stand at {fastest} m/s");
        assert!(ground_error(&mean) < 30.0, "{name}: {} m", ground_error(&mean));
    }
}

#[test]
fn stops_help_a_car_with_fixes_too() {
    let without = mean(|seed| drive(Road::Rough, 8.0, DURATION, false, seed, ekf)).0;
    let (with, _) = mean(|seed| drive(Road::Rough, 8.0, DURATION, true, seed, ekf));
    assert_honest("EKF with fixes", &with);
    for (index, name) in NAMES.iter().enumerate() {
        let [with, without] = [with[index].real, without[index].real].map(f64::sqrt);
        assert!(with < without, "{name}: {with} with the stops and {without} without");
    }
}

/// The more gently a car brakes, the more it looks like one that stands, once its speed isn't known well.
#[test]
fn gentle_braking_is_no_stop() {
    for ramp in [12.0, 15.0, 18.0, 22.0] {
        let (mean, fastest) = mean(|seed| drive(Road::Rough, ramp, LAST_FIX, true, seed, ekf));
        assert_honest("EKF, gentle", &mean);
        assert!(fastest < 0.3, "taken to stand at {fastest} m/s with ramps of {ramp} s");
        assert!(ground_error(&mean) < 30.0, "{} m", ground_error(&mean));
    }
}

/// Nothing shakes the IMU of this car, but its filter knows from the fixes that it moves.
#[test]
fn a_smooth_road_is_no_stop_while_there_are_fixes() {
    let (mean, fastest) = mean(|seed| drive(Road::Smooth, 8.0, DURATION, true, seed, ekf));
    assert_honest("EKF, smooth", &mean);
    assert!(fastest < 0.3, "taken to stand at {fastest} m/s");
}
