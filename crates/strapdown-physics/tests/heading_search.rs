//! A drive that starts with a wrong heading, as a phone's recording does, with one filter and with a search.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, Estimator, Geodetic, GyroBiasWalk, HeadingSearch, Ins, InsConfig, InsNoise,
    LastingGnssError, LatitudeLongitude, MagBiasWalk, Micros, NavError, NavState15, Rot, SensorSample, SensorSource,
    StartBiases, StartSigmas, StartState, Vec3, WindWalk,
};
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Weave};

const DURATION: Micros = Micros(180_000_000);
/// From when on the errors count.
const SETTLED: Micros = Micros(60_000_000);
/// The largest error allowed over the ground, in metres. The receiver's own is 1.5 m along each axis.
const LARGEST: f64 = 4.0;

fn imu_errors() -> ImuErrors {
    ImuErrors {
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_turn_on: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        ..ImuErrors::bmi088().with_vibration(5.0)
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

fn origin() -> Geodetic {
    let place = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    Geodetic::new(place, Length::new::<length::meter>(100.0)).unwrap()
}

/// The true state, but for a heading that is `off` by this many degrees. It says that the heading isn't known.
fn start(truth: &NavState15<f64>, off: f64) -> StartState {
    let about_down = origin().ned_to_ecef().raw() * Vector3::new(0.0, 0.0, off.to_radians());
    StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(about_down) * truth.attitude.raw()),
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(2.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.2),
            tilt: Angle::new::<angle::degree>(1.0),
            heading: Angle::new::<angle::degree>(180.0),
            accel_bias: imu_errors().accel_turn_on,
            gyro_bias: imu_errors().gyro_turn_on,
            baro_bias: Length::default(),
            mag_bias: MagneticFluxDensity::default(),
        },
    }
}

type Navigation = Ins<Ekf<NavState15<f64>>, f64, 0, 15>;

fn navigation(start: &StartState) -> Result<Navigation, NavError> {
    let imu = imu_errors();
    let config = InsConfig {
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
    };
    let filter = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?.with_covariance_reset(true);
    Ins::new(filter, start.time, config)
}

/// The largest error over the ground after [`SETTLED`], in metres, and whether one estimator was left at the end.
/// Counts the reports too: there must be two for each fix, however many estimators run.
fn drive(off: f64, searches: bool) -> (f64, bool) {
    let motion = PrescribedMotion::new(origin(), Weave::default());
    let gnss = Some(gnss_errors());
    let imu_interval = Micros(10_000);
    let mut sensors =
        SimulatedSensors::new(motion, imu_errors(), imu_interval, gnss, DURATION, Seed::single(1)).unwrap();
    let start = start(&sensors.truth(), off);
    let mut navigator: HeadingSearch<_> = if searches {
        HeadingSearch::new(&start, navigation).unwrap()
    } else {
        HeadingSearch::without_search(navigation(&start).unwrap())
    };
    let to_ned = origin().ned_to_ecef().inverse();
    let mut largest = 0.0_f64;
    // Two are due for each fix, and one is taken off for each that comes.
    let mut due = 0_i32;
    loop {
        let Ok(next) = sensors.next();
        let Some(event) = next else { break };
        if matches!(event.sample, SensorSample::Gnss(_)) {
            due = due.saturating_add(2);
        }
        navigator.handle(&event, &mut |_| due = due.saturating_sub(1)).unwrap();
        if event.measured_at >= SETTLED && matches!(event.sample, SensorSample::Imu(_)) {
            let error = to_ned * (navigator.solution().position - sensors.truth().position);
            largest = largest.max(error.get::<length::meter>().xy().norm());
        }
    }
    assert_eq!(due, 0);
    (largest, !navigator.is_searching())
}

#[test]
fn a_search_finds_any_heading_and_one_filter_does_not() {
    let mut largest_alone = 0.0_f64;
    for number in 0..12 {
        let off = f64::from(number) * 30.0;
        let (alone, _) = drive(off, false);
        let (searched, has_ended) = drive(off, true);
        println!("{off} degrees off: {alone} m alone, {searched} m with a search");
        assert!(has_ended, "still searching with a heading {off} degrees off");
        assert!(searched < LARGEST, "{searched} m with a heading {off} degrees off");
        largest_alone = largest_alone.max(alone);
    }
    // Otherwise this shows nothing.
    assert!(
        largest_alone > 10.0 * LARGEST,
        "one filter is never lost: {largest_alone} m"
    );
}
