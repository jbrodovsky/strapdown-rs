//! The small vehicle that `aiding.rs`, `airspeed.rs` and `alignment.rs` simulate: the errors of its sensors, what its filter is told of
//! them, and how such a filter is made.

use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::nalgebra::{SMatrix, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, time, velocity,
};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, Geodetic, GyroBiasWalk, InsConfig, InsNoise, LastingGnssError, LatitudeLongitude,
    MagBiasWalk, MagneticField, Micros, NavState, Ned, Rot, StartBiases, StartSigmas, StartState, Vec3, WindWalk,
    pressure_height, standard_atmosphere,
};
use strapdown_physics::{BaroErrors, GnssErrors, ImuErrors, MagErrors, SensorErrors};

/// The time between two looks at the sensors. The IMU measures at every second one, and the others between them.
pub(crate) const TICK: Micros = Micros(5_000);
pub(crate) const IMU_INTERVAL: Micros = Micros(10_000);

pub(crate) fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

pub(crate) fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

pub(crate) fn microteslas(number: f64) -> MagneticFluxDensity {
    MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(number)
}

fn pascals(number: f64) -> Pressure {
    Pressure::new::<pressure::pascal>(number)
}

pub(crate) fn origin() -> Geodetic {
    let below = LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    };
    Geodetic::new(below, meters(100.0)).unwrap()
}

/// The Earth's field at [`origin`], about: 21 uT along the ground, and a dip of 64 degrees.
pub(crate) fn earth_field() -> Vec3<Ned, MagneticField> {
    Vec3::north_east_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0)
}

/// The uncertainty of the start of a flight. The errors of its navigation states are drawn from this, and those of its
/// biases from [`sensor_errors`], which has the same numbers.
///
/// The bias of the magnetometer is what a calibration leaves of the field on board. Across the Earth's field it turns
/// the heading by 2.7 degrees. The filter is told of it.
pub(crate) fn start_sigmas() -> StartSigmas {
    StartSigmas {
        position: meters(2.0),
        velocity: Velocity::new::<velocity::meter_per_second>(0.2),
        tilt: degrees(1.0),
        heading: degrees(2.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        baro_bias: height_bias(&origin(), -baro_errors().bias),
        mag_bias: microteslas(1.0),
    }
}

/// A barometer that is off by the weather: by 5 hPa, which are 42 m, with a day in which it changes.
fn baro_errors() -> BaroErrors {
    BaroErrors {
        noise: pascals(2.0),
        bias: pascals(500.0),
        bias_time_constant: Time::new::<time::hour>(24.0),
        limit: pascals(125_000.0),
        interval: Micros(40_000),
        first_at: TICK,
        delay: Micros(0),
    }
}

pub(crate) fn sensor_errors() -> SensorErrors {
    SensorErrors {
        gnss: Some(GnssErrors {
            sky: None,
            position_ned: [1.5, 1.5, 3.0].map(meters),
            velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
            interval: Micros(1_000_000),
            first_at: Micros(1_005_000),
            lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.1, -0.2),
            lasting: None,
            gaps: None,
        }),
        baro: Some(baro_errors()),
        // Its bias stays the same throughout a flight.
        mag: Some(MagErrors {
            noise: microteslas(0.5),
            bias: start_sigmas().mag_bias,
            bias_time_constant: Time::new::<time::hour>(1_000.0),
            limit: microteslas(4_900.0),
            interval: Micros(100_000),
            first_at: Micros(15_000),
            delay: Micros(0),
        }),
        ..SensorErrors::new(ImuErrors {
            accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
            gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
            accel_turn_on: start_sigmas().accel_bias,
            gyro_turn_on: start_sigmas().gyro_bias,
            ..ImuErrors::bmi088().with_vibration(5.0)
        })
    }
}

/// How far the height that a barometer gives at `place` is off if its pressure is off by `bias`. A pressure that is too
/// high gives a height that is too low.
pub(crate) fn height_bias(place: &Geodetic, bias: Pressure) -> Length {
    let truth = standard_atmosphere(place.height()).unwrap().pressure;
    pressure_height(truth + bias).unwrap() - place.height()
}

/// The filter's settings: what was simulated, and the defaults for the rest.
pub(crate) fn config() -> InsConfig {
    let SensorErrors { imu, gnss, .. } = sensor_errors();
    // What the documentation of `ReadingErrors` says about a bias that a filter takes for a random walk.
    let per_root_second = (2.0 / baro_errors().bias_time_constant.get::<time::second>()).sqrt();
    let baro_walk = start_sigmas().baro_bias.get::<length::meter>() * per_root_second;
    InsConfig {
        gnss_lever_arm: gnss.unwrap().lever_arm,
        magnetic_field: Some(earth_field()),
        lasting_gnss_error: LastingGnssError::NONE,
        ..InsConfig::new(InsNoise {
            accel: imu.accel_noise,
            gyro: imu.gyro_noise,
            accel_bias: imu.accel_bias_walk,
            gyro_bias: imu.gyro_bias_walk,
            baro_bias: BaroBiasWalk::per_root_second::<length::meter>(baro_walk),
            // Nothing changes the bias of the magnetometer in these flights.
            mag_bias: MagBiasWalk::from_si(0.0),
            wind: WindWalk::LIGHT_TURBULENCE,
            blocks: strapdown::BlockNoise::DEFAULT,
        })
    }
}

/// The state `truth` at `time`, moved by errors with the deviations of [`start_sigmas`]. Nothing is known of the biases.
pub(crate) fn start_near<const E: usize, const N: usize>(
    truth: &NavState<f64, E, N>,
    time: Micros,
    seed: u64,
) -> StartState {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    // The simulation uses streams 0 to 2 and 4 to 7 of the same seed, and leaves this one to the start.
    rng.set_stream(3);
    let mut draw = || Vector3::from_fn(|_, _| -> f64 { StandardNormal.sample(&mut rng) });
    let sigmas = start_sigmas();
    let position = truth.position + Vec3::from_si(draw() * sigmas.position.value);
    let velocity = truth.velocity + Vec3::from_si(draw() * sigmas.velocity.value);
    let deviations = Vector3::new(sigmas.tilt.value, sigmas.tilt.value, sigmas.heading.value);
    let turn = origin().ned_to_ecef().raw() * draw().component_mul(&deviations);
    StartState {
        time,
        position,
        velocity,
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(turn) * truth.attitude.raw()),
        biases: StartBiases::default(),
        sigmas,
    }
}

/// The covariance of a filter with `N` states.
pub(crate) type Square<const N: usize> = SMatrix<f64, N, N>;

pub(crate) fn ekf<const E: usize, const N: usize>(
    mean: NavState<f64, E, N>,
    covariance: &Square<N>,
) -> Ekf<NavState<f64, E, N>> {
    Ekf::new(mean, Dense::new(*covariance).unwrap()).unwrap()
}

pub(crate) fn ukf<const E: usize, const N: usize>(
    mean: NavState<f64, E, N>,
    covariance: &Square<N>,
) -> Ukf<NavState<f64, E, N>> {
    Ukf::new(mean, Dense::new(*covariance).unwrap()).unwrap()
}

/// How many flights a test looks at that compares errors with their deviations.
pub(crate) const RUNS: u32 = 100;

/// The result of `run` for each seed below `runs`, on as many threads as the machine has.
pub(crate) fn every_seed<R: Send>(runs: u32, run: impl Fn(u64) -> R + Sync) -> Vec<R> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let run = &run;
    thread::scope(|scope| {
        // Every worker is started before the first is waited for.
        let mut workers = Vec::new();
        for first in 0..threads {
            let seeds = (0..u64::from(runs)).skip(first).step_by(threads);
            workers.push(scope.spawn(move || seeds.map(run).collect::<Vec<_>>()));
        }
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    })
}

pub(crate) fn mean(values: impl IntoIterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.into_iter().collect();
    values.iter().sum::<f64>() / values.len() as f64
}
