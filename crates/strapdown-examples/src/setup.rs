//! The place, the sensors and the start that the programs share.

use strapdown::nalgebra::UnitQuaternion;
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, Geodetic, GyroBiasWalk, InsConfig, InsNoise, LastingGnssError, LatitudeLongitude,
    MagBiasWalk, Micros, NavError, NavSolution, NavState15, Ned, Rot, StartBiases, StartSigmas, StartState, Vec3,
    WindWalk,
};
use strapdown_physics::{GnssErrors, ImuErrors};

/// The time from one IMU sample to the next.
pub const IMU_INTERVAL: Micros = Micros(10_000);

/// A length in metres.
pub fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// A velocity in m/s.
pub fn meters_per_second(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

/// An angle in degrees.
pub fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

/// Where all programs start: 45 degrees north, 10 degrees east, 100 m above the ellipsoid.
///
/// # Errors
///
/// None in practice: the numbers are good.
pub fn place() -> Result<Geodetic, NavError> {
    let below = LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    };
    Geodetic::new(below, meters(100.0))
}

/// How uncertain the start is, and how large the biases of the simulated IMU are.
pub fn start_sigmas() -> StartSigmas {
    StartSigmas {
        position: meters(2.0),
        velocity: meters_per_second(0.2),
        tilt: degrees(1.0),
        heading: degrees(2.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        // The filters of these programs have no states for these two, and ignore them.
        baro_bias: meters(100.0),
        mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
    }
}

/// A Bosch BMI088 on a vehicle that shakes it, with biases.
pub fn imu_errors() -> ImuErrors {
    ImuErrors {
        accel_turn_on: start_sigmas().accel_bias,
        gyro_turn_on: start_sigmas().gyro_bias,
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        ..ImuErrors::bmi088().with_vibration(5.0)
    }
}

/// A receiver with a fix every second.
pub fn gnss_errors() -> GnssErrors {
    GnssErrors {
        sky: None,
        position_ned: [1.5, 1.5, 3.0].map(meters),
        velocity_ned: [0.1, 0.1, 0.2].map(meters_per_second),
        interval: Micros(1_000_000),
        first_at: Micros(1_000_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    }
}

/// The settings of an INS that knows how much noise the simulated IMU makes, and that the errors of the simulated
/// receiver are new in every fix.
pub fn ins_config() -> InsConfig {
    let imu = imu_errors();
    InsConfig {
        lasting_gnss_error: LastingGnssError::NONE,
        ..InsConfig::new(InsNoise {
            accel: imu.accel_noise,
            gyro: imu.gyro_noise,
            accel_bias: imu.accel_bias_walk,
            gyro_bias: imu.gyro_bias_walk,
            baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
            mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.0),
            wind: WindWalk::LIGHT_TURBULENCE,
            blocks: strapdown::BlockNoise::DEFAULT,
        })
    }
}

/// A start that is one standard deviation away from the true state `truth` in position, velocity, tilt and heading.
///
/// # Errors
///
/// Returns [`NavError::NonFinite`] or [`NavError::NearEarthCentre`] if `truth` has no latitude.
pub fn start_near(truth: &NavState15<f64>, time: Micros) -> Result<StartState, NavError> {
    let sigmas = start_sigmas();
    let axes = Geodetic::from_ecef(&truth.position)?.ned_to_ecef();
    let offset = Vec3::north_east_down::<length::meter>(2.0, -2.0, 2.0);
    let drift = Vec3::north_east_down::<velocity::meter_per_second>(-0.2, 0.2, 0.2);
    let (tilt, heading) = (sigmas.tilt.value, sigmas.heading.value);
    let turn: Rot<Ned, Ned> = Rot::from_raw(UnitQuaternion::from_euler_angles(tilt, -tilt, heading));
    Ok(StartState {
        time,
        position: truth.position + axes * offset,
        velocity: truth.velocity + axes * drift,
        attitude: axes * (turn * (axes.inverse() * truth.attitude)),
        biases: StartBiases::default(),
        sigmas,
    })
}

/// How far the position of `solution` is from the true one over the ground, in metres.
///
/// # Errors
///
/// Returns [`NavError::NonFinite`] or [`NavError::NearEarthCentre`] if `truth` has no latitude.
pub fn ground_error(solution: &NavSolution, truth: &NavState15<f64>) -> Result<f64, NavError> {
    let to_ned = Geodetic::from_ecef(&truth.position)?.ned_to_ecef().inverse();
    let error = (to_ned * (solution.position - truth.position)).get::<length::meter>();
    Ok(error.xy().norm())
}

/// The standard deviation that `solution` states for the same distance, in metres.
pub fn stated_ground_error(solution: &NavSolution) -> f64 {
    let [north, east, _] = solution.position_covariance.standard_deviations::<length::meter>();
    north.hypot(east)
}

/// By how many degrees the heading of `solution` is off.
pub fn heading_error(solution: &NavSolution, truth: &NavState15<f64>) -> f64 {
    let error: UnitQuaternion<f64> = solution.attitude.raw() * truth.attitude.raw().inverse();
    let down = -truth.position.si().normalize();
    error.scaled_axis().dot(&down).to_degrees()
}
