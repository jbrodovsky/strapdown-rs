//! An inertial navigation system from its parts, on simulated sensors.
//!
//! The first program of the user guide. It uses nothing from this crate, so it can be copied into another one.

// --8<-- [start:program]
use std::error::Error;
use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, Estimator, Geodetic, GyroBiasWalk, Ins, InsConfig, InsNoise, LatitudeLongitude,
    MagBiasWalk, Micros, NavState15, SensorSample, SensorSource, StartBiases, StartSigmas, StartState, Vec3, WindWalk,
};
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Weave};

fn main() -> Result<(), Box<dyn Error>> {
    // A vehicle that weaves northwards at 25 m/s, with an IMU and a GNSS receiver on board.
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    let place = Geodetic::new(below, Length::new::<length::meter>(100.0))?;
    let imu = ImuErrors::bmi088();
    let gnss = GnssErrors {
        sky: None,
        position_ned: [1.5, 1.5, 3.0].map(Length::new::<length::meter>),
        velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(1_000_000),
        first_at: Micros(1_000_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    };
    let motion = PrescribedMotion::new(place, Weave::default());
    let (imu_interval, duration, seed) = (Micros(10_000), Micros(60_000_000), 1);
    let mut sensors = SimulatedSensors::new(motion, imu, imu_interval, Some(gnss), duration, Seed::single(seed))?;

    // Where the navigation starts, and how sure it is of that.
    let truth = sensors.truth();
    let start = StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(2.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.2),
            tilt: Angle::new::<angle::degree>(1.0),
            heading: Angle::new::<angle::degree>(2.0),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            // This filter has no barometer and no magnetometer, and ignores these two.
            baro_bias: Length::new::<length::meter>(100.0),
            mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
        },
    };

    // The navigation system: a filter from `estimate`, and the noise of the sensors.
    let filter: Ekf<NavState15<f64>> = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
    let noise = InsNoise {
        accel: imu.accel_noise,
        gyro: imu.gyro_noise,
        accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
        mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.0),
        wind: WindWalk::LIGHT_TURBULENCE,
        blocks: strapdown::BlockNoise::DEFAULT,
    };
    // The defaults are for a real receiver, whose errors last. Those simulated here are new in every fix, so the uncertainty of
    // the position comes out too large. `LastingGnssError::NONE` would make it right.
    let mut ins = Ins::new(filter, start.time, InsConfig::new(noise))?;

    // Sensor events in, a solution out.
    let mut out = stdout().lock();
    while let Some(event) = sensors.next()? {
        ins.handle(&event, &mut |_report| {})?;
        let is_fix = matches!(event.sample, SensorSample::Gnss(_));
        if is_fix && event.measured_at.0.is_multiple_of(15_000_000) {
            let solution = ins.solution();
            let error = (solution.position - sensors.truth().position).norm();
            let [north, east, down] = solution.position_covariance.standard_deviations::<length::meter>();
            writeln!(
                out,
                "{:4.0} s: {:.2} m off, and sure to {north:.2} m north, {east:.2} m east, {down:.2} m down",
                solution.time.as_seconds(),
                error.get::<length::meter>(),
            )?;
        }
    }
    Ok(())
}
// --8<-- [end:program]
