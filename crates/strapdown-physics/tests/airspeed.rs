//! An airspeed sensor in the filter, checked against the truth of simulated flights in wind.
//!
//! An aircraft weaves through the air, and the wind carries it along. Its nose points to where it flies through the air. On top
//! of the steady wind come gusts, too quick to carry the aircraft along: it feels them as a sideslip and as an airspeed that
//! changes.
//!
//! All flights have GNSS for a minute, and none after it.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

mod common;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::consistency::{self, chi_squared_bounds};
use strapdown::nalgebra::{SMatrix, Vector2};
use strapdown::uom::si::f64::{Pressure, Time};
use strapdown::uom::si::{pressure, time, velocity};
use strapdown::{
    Estimator, Geodetic, Ins, InsConfig, InsFilter, LinearVelocity, Micros, NavState21, Ned, SensorSample, Vec3,
    WindWalk, standard_atmosphere,
};
use strapdown_physics::{
    AirRelative, AirspeedErrors, BodyState, LocalMotion, PrescribedMotion, Seed, SensorErrors, SensorSuite, Trajectory,
    Truth, Weave,
};

use common::{
    IMU_INTERVAL, RUNS, Square, TICK, config, degrees, earth_field, ekf, every_seed, height_bias, mean, origin,
    sensor_errors, start_near, ukf,
};

const ONE_MINUTE: Micros = Micros(60_000_000);
const TWO_MINUTES: Micros = Micros(120_000_000);

fn north_east(wind: Vector2<f64>) -> Vec3<Ned, LinearVelocity> {
    Vec3::north_east_down::<velocity::meter_per_second>(wind.x, wind.y, 0.0)
}

/// The steady wind: 8.5 m/s to the south-east, a third of the airspeed.
fn steady_wind() -> Vec3<Ned, LinearVelocity> {
    north_east(Vector2::new(-6.0, 6.0))
}

/// The default weave, in air that moves with the [`steady_wind`].
#[derive(Clone, Copy)]
struct Carried;

impl Trajectory for Carried {
    fn at(&self, time: Time) -> LocalMotion {
        let through_air = Weave::default().at(time);
        LocalMotion {
            position: through_air.position + Vec3::from_si(steady_wind().si() * time.get::<time::second>()),
            velocity: through_air.velocity + Vec3::from_si(*steady_wind().si()),
            ..through_air
        }
    }
}

/// Gusts along north and east with a deviation of 1 m/s, each of which lasts for 12.5 s, as in a light turbulence.
struct Gusts {
    now: Vector2<f64>,
    random: ChaCha12Rng,
}

impl Gusts {
    const DEVIATION: f64 = 1.0;
    const LASTING: f64 = 12.5;

    fn new(seed: u64) -> Self {
        let mut random = ChaCha12Rng::seed_from_u64(seed);
        // The simulation and the start use streams 0 to 7.
        random.set_stream(20);
        let now = Self::draw(&mut random) * Self::DEVIATION;
        Self { now, random }
    }

    fn draw(random: &mut ChaCha12Rng) -> Vector2<f64> {
        Vector2::from_fn(|_, _| StandardNormal.sample(random))
    }

    /// The gust one [`TICK`] later.
    fn step(&mut self) -> Vector2<f64> {
        let kept = (-TICK.as_seconds() / Self::LASTING).exp();
        self.now = self.now * kept + Self::draw(&mut self.random) * (Self::DEVIATION * (1.0 - kept * kept).sqrt());
        self.now
    }
}

/// The sensors of the other tests, and an airspeed sensor that is good to 0.3 m/s at 25 m/s.
fn with_airspeed(sensors: &SensorErrors) -> SensorErrors {
    SensorErrors {
        airspeed: Some(AirspeedErrors {
            noise: Pressure::new::<pressure::pascal>(10.0),
            bias: Pressure::new::<pressure::pascal>(0.0),
            bias_time_constant: Time::new::<time::hour>(1.0),
            limit: Pressure::new::<pressure::pascal>(1_500.0),
            interval: Micros(100_000),
            first_at: Micros(25_000),
            delay: Micros(0),
        }),
        ..*sensors
    }
}

/// How a filter ends a flight.
struct End {
    /// How far the position is off along the ground, in metres.
    distance: f64,
    /// The normalised squared error of the velocity, attitude and wind.
    nees: f64,
}

/// Flies for two minutes, the second of which has no GNSS, with the filter that `filter` makes. It gets the samples of the
/// airspeed sensor if `airspeed` says so.
fn fly<F: InsFilter<f64, 6, 21>>(
    seed: u64,
    sensors: &SensorErrors,
    config: InsConfig,
    airspeed: bool,
    filter: fn(NavState21<f64>, &Square<21>) -> F,
) -> End {
    let motion = PrescribedMotion::new(origin(), Carried);
    let mut suite = SensorSuite::new(with_airspeed(sensors), Seed::single(seed)).unwrap();
    let mut gusts = Gusts::new(seed);
    let start = start_near(&motion.truth(Micros(0)), Micros(0), seed);
    let mut ins: Ins<F, f64, 6, 21> =
        Ins::new(filter(start.mean(), &start.covariance().unwrap()), start.time, config).unwrap();
    let mut gust = gusts.now;
    for time in (0..=TWO_MINUTES.0).step_by(5_000).skip(1).map(Micros) {
        gust = gusts.step();
        let from = time
            .since(IMU_INTERVAL)
            .filter(|_| time.0.is_multiple_of(IMU_INTERVAL.0));
        let increment = from.map(|from| motion.increment(from, time));
        suite.sample(time, &seen(&motion, time, gust), increment).unwrap();
        for event in &mut suite {
            let is_left_out = match event.sample {
                SensorSample::Gnss(_) => event.measured_at > ONE_MINUTE,
                SensorSample::Airspeed(_) => !airspeed,
                _ => false,
            };
            if !is_left_out {
                ins.handle(&event, &mut |_| {}).unwrap();
            }
        }
    }
    let truth = motion.truth(TWO_MINUTES);
    let place = Geodetic::from_ecef(&truth.position).unwrap();
    let error = place.ned_to_ecef().inverse() * (ins.solution().position - truth.position);
    let (accel_bias, gyro_bias) = suite.imu_biases();
    let truth = NavState21::new(truth.position, truth.velocity, truth.attitude)
        .with_biases(accel_bias, gyro_bias)
        .with_baro_bias(height_bias(&origin(), suite.baro_bias().unwrap()))
        .with_mag_bias(suite.mag_bias().unwrap())
        .with_wind(steady_wind() + north_east(gust));
    let mut shown = SMatrix::<f64, 8, 21>::zeros();
    shown.fixed_view_mut::<6, 6>(0, 3).fill_with_identity();
    shown.fixed_view_mut::<2, 2>(6, 19).fill_with_identity();
    End {
        distance: error.si().xy().norm(),
        nees: consistency::projected_nees(&shown, &ins.state(), &ins.covariance(), &truth).unwrap(),
    }
}

/// What the sensors see at `time`, with this gust on top of the steady wind.
fn seen(motion: &PrescribedMotion<Carried>, time: Micros, gust: Vector2<f64>) -> Truth {
    let state = motion.truth(time);
    let place = Geodetic::from_ecef(&state.position).unwrap();
    let wind = place.ned_to_ecef() * (steady_wind() + north_east(gust));
    Truth {
        state: BodyState {
            position: state.position,
            velocity: state.velocity,
            attitude: state.attitude,
            rate: motion.angular_rate(time),
        },
        air: AirRelative {
            velocity: state.attitude.inverse() * (state.velocity - wind),
            air: standard_atmosphere(place.height()).unwrap(),
        },
        magnetic_field: earth_field(),
        height_above_ground: place.height(),
        is_local: false,
    }
}

/// The settings for an aircraft that flies on its wings.
fn on_wings() -> InsConfig {
    InsConfig {
        sideslip: Some(degrees(5.0)),
        ..config()
    }
}

/// The sensors of the other tests, or those with an IMU that is shaken five times as much.
fn sensors(is_shaken: bool) -> SensorErrors {
    let sensors = sensor_errors();
    SensorErrors {
        imu: sensors.imu.with_vibration(if is_shaken { 5.0 } else { 1.0 }),
        ..sensors
    }
}

/// `config` for a filter that is told of the noise of these sensors.
fn told_of(sensors: &SensorErrors, mut config: InsConfig) -> InsConfig {
    config.noise.accel = sensors.imu.accel_noise;
    config.noise.gyro = sensors.imu.gyro_noise;
    config
}

/// The RMS distance at the end of so many flights.
fn distance<F: InsFilter<f64, 6, 21>>(
    flights: u32,
    is_shaken: bool,
    airspeed: Option<InsConfig>,
    filter: fn(NavState21<f64>, &Square<21>) -> F,
) -> f64 {
    let sensors = sensors(is_shaken);
    let told = told_of(&sensors, airspeed.unwrap_or_else(config));
    let ends = every_seed(flights, |seed| fly(seed, &sensors, told, airspeed.is_some(), filter));
    mean(ends.iter().map(|end| end.distance.powi(2))).sqrt()
}

/// In 40 flights the RMS without it was 128 m, and 302 m with the IMU that is shaken more. With it, it was 57 m and 71 m.
#[test]
fn an_airspeed_halves_the_drift_of_a_minute_without_gnss() {
    for (is_shaken, most) in [(false, 0.6), (true, 0.35)] {
        let without = distance(24, is_shaken, None, ekf);
        for config in [config(), on_wings()] {
            let with = distance(24, is_shaken, Some(config), ekf);
            assert!(with < most * without, "{with} m, and {without} m without it");
        }
    }
    let [without, with] = [None, Some(on_wings())].map(|airspeed| distance(8, true, airspeed, ukf));
    assert!(with < 0.35 * without, "UKF: {with} m, and {without} m without it");
}

/// The mean over [`RUNS`] flights of the normalised squared error of the velocity, attitude and wind.
fn nees(mut config: InsConfig, wind: WindWalk) -> f64 {
    let sensors = sensors(false);
    config.noise.wind = wind;
    mean(
        every_seed(RUNS, |seed| fly(seed, &sensors, told_of(&sensors, config), true, ekf))
            .iter()
            .map(|end| end.nees),
    )
}

/// The walk of the wind goes on, and gusts don't, so a filter may be less sure than it could be. But it must not be surer.
#[test]
fn the_filter_knows_how_wrong_it_is() {
    let (_, high) = chi_squared_bounds(RUNS, 8, 0.95).unwrap();
    for config in [config(), on_wings()] {
        let nees = nees(config, WindWalk::LIGHT_TURBULENCE);
        assert!(nees < high, "{nees}, more than {high}");
    }
}

/// The documentation of `InsNoise::wind` says so.
#[test]
fn a_wind_that_is_told_to_change_too_little_makes_the_filter_too_sure() {
    let nees = nees(config(), WindWalk::per_root_second::<velocity::meter_per_second>(0.05));
    assert!(nees > 5.0 * 8.0, "{nees}");
}
