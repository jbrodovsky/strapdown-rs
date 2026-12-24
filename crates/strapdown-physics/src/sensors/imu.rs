//! The IMU, which adds noise and biases to the increments of an ideal one.

use rand_chacha::ChaCha12Rng;
use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Time};
use strapdown::uom::si::{acceleration, angular_velocity};
use strapdown::{
    AccelBiasWalk, AccelNoise, AngularRate, Body, GyroBiasWalk, GyroNoise, ImuIncrement, LinearAcceleration, NavError,
    Vec3,
};

use super::{IMU_STREAM, check_magnitudes, gauss_markov_step, normals};
use crate::Seed;

/// The errors of a simulated IMU. Every axis of each sensor has the same, independently of the
/// others.
///
/// [`SimulatedSensors::new`](super::SimulatedSensors::new) and [`SensorSuite::new`](super::SensorSuite::new)
/// refuse numbers that are negative or not finite.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Acceleration, AngularVelocity};
/// use strapdown::uom::si::{acceleration, angular_velocity};
/// use strapdown_physics::ImuErrors;
///
/// let imu = ImuErrors {
///     accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
///     gyro_turn_on: AngularVelocity::new::<angular_velocity::degree_per_second>(0.05),
///     ..ImuErrors::bmi088().with_vibration(5.0)
/// };
/// assert_eq!(imu.gyro_noise, ImuErrors::bmi088().gyro_noise * 5.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuErrors {
    /// The noise of the accelerometer.
    pub accel_noise: AccelNoise,
    /// The noise of the gyroscope.
    pub gyro_noise: GyroNoise,
    /// The random walk that drives the accelerometer bias.
    pub accel_bias_walk: AccelBiasWalk,
    /// The random walk that drives the gyroscope bias.
    pub gyro_bias_walk: GyroBiasWalk,
    /// The standard deviation of the accelerometer bias at the start of a run.
    pub accel_turn_on: Acceleration,
    /// The standard deviation of the gyroscope bias at the start of a run.
    pub gyro_turn_on: AngularVelocity,
    /// The time constant with which the biases fall back towards zero: each is then a first-order
    /// Gauss-Markov process. With `None` each is a random walk.
    pub bias_time_constant: Option<Time>,
    /// The largest specific force the accelerometer can read on an axis.
    pub accel_limit: Acceleration,
    /// The largest angular rate the gyroscope can read on an axis.
    pub gyro_limit: AngularVelocity,
}

impl ImuErrors {
    /// An IMU with no errors and no limit that any motion reaches.
    pub fn perfect() -> Self {
        Self {
            accel_noise: AccelNoise::from_si(0.0),
            gyro_noise: GyroNoise::from_si(0.0),
            accel_bias_walk: AccelBiasWalk::from_si(0.0),
            gyro_bias_walk: GyroBiasWalk::from_si(0.0),
            accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.0),
            gyro_turn_on: AngularVelocity::new::<angular_velocity::radian_per_second>(0.0),
            bias_time_constant: None,
            // The largest numbers there are. They are in SI units because as many g would overflow.
            accel_limit: Acceleration::new::<acceleration::meter_per_second_squared>(f64::MAX),
            gyro_limit: AngularVelocity::new::<angular_velocity::radian_per_second>(f64::MAX),
        }
    }

    /// The Bosch BMI088 as its datasheet has it: noise of 175 ug and 14 mdps per root hertz, and ranges of
    /// 24 g and 2000 deg/s. It has no biases; set the walks and turn-on deviations for those.
    pub fn bmi088() -> Self {
        Self {
            accel_noise: AccelNoise::per_root_hertz::<acceleration::standard_gravity>(175e-6),
            gyro_noise: GyroNoise::per_root_hertz::<angular_velocity::degree_per_second>(14e-3),
            accel_limit: Acceleration::new::<acceleration::standard_gravity>(24.0),
            gyro_limit: AngularVelocity::new::<angular_velocity::degree_per_second>(2000.0),
            ..Self::perfect()
        }
    }

    /// These errors with both noise densities multiplied by `factor`, for an IMU on a vehicle
    /// that shakes it.
    #[must_use]
    pub fn with_vibration(self, factor: f64) -> Self {
        Self {
            accel_noise: self.accel_noise * factor,
            gyro_noise: self.gyro_noise * factor,
            ..self
        }
    }

    /// Checks that every number is finite and not negative. The error names the first that isn't.
    fn check(&self) -> Result<(), NavError> {
        let time_constant = self.bias_time_constant.map_or(0.0, |time_constant| time_constant.value);
        for (what, number) in [
            ("imu accelerometer noise", self.accel_noise.si()),
            ("imu gyroscope noise", self.gyro_noise.si()),
            ("imu accelerometer bias walk", self.accel_bias_walk.si()),
            ("imu gyroscope bias walk", self.gyro_bias_walk.si()),
            ("imu accelerometer turn-on bias", self.accel_turn_on.value),
            ("imu gyroscope turn-on bias", self.gyro_turn_on.value),
            ("imu bias time constant", time_constant),
            ("imu accelerometer limit", self.accel_limit.value),
            ("imu gyroscope limit", self.gyro_limit.value),
        ] {
            check_magnitudes(what, &[number])?;
        }
        Ok(())
    }
}

/// Checks that every number of an ideal increment is finite. An infinite one would be cut to the limits of the IMU,
/// and look like a sample that saturated.
pub(super) fn check_increment(ideal: &ImuIncrement) -> Result<(), NavError> {
    let mut components = ideal.angle.si().iter().chain(ideal.velocity.si());
    if !components.all(|component| component.is_finite()) {
        return Err(NavError::NonFinite { what: "imu increment" });
    }
    Ok(())
}

/// The IMU as it runs: its errors, its random numbers and where its biases have got to.
#[derive(Clone, Debug)]
pub(super) struct Imu {
    errors: ImuErrors,
    rng: ChaCha12Rng,
    /// In m/s^2.
    accel_bias: Vector3<f64>,
    /// In rad/s.
    gyro_bias: Vector3<f64>,
}

impl Imu {
    /// An IMU that has just been turned on, if its errors can be used.
    pub(super) fn new(errors: ImuErrors, seed: Seed) -> Result<Self, NavError> {
        errors.check()?;
        let mut rng = seed.generator(IMU_STREAM);
        let accel_bias = normals(&mut rng) * errors.accel_turn_on.value;
        let gyro_bias = normals(&mut rng) * errors.gyro_turn_on.value;
        Ok(Self {
            errors,
            rng,
            accel_bias,
            gyro_bias,
        })
    }

    /// The biases of the accelerometer and the gyroscope at the last sample, or those of turning it on before the
    /// first.
    pub(super) const fn biases(&self) -> (Vec3<Body, LinearAcceleration>, Vec3<Body, AngularRate>) {
        (Vec3::from_si(self.accel_bias), Vec3::from_si(self.gyro_bias))
    }

    /// What this IMU reports for an interval over which a perfect one would report `ideal`. The
    /// biases take one step first.
    pub(super) fn measure(&mut self, ideal: ImuIncrement) -> ImuIncrement {
        let errors = self.errors;
        let seconds = ideal.interval.as_seconds();
        self.accel_bias = self.step_bias(self.accel_bias, errors.accel_bias_walk.si(), seconds);
        self.gyro_bias = self.step_bias(self.gyro_bias, errors.gyro_bias_walk.si(), seconds);
        let root = libm::sqrt(seconds);
        let velocity =
            ideal.velocity.si() + self.accel_bias * seconds + normals(&mut self.rng) * (errors.accel_noise.si() * root);
        let angle =
            ideal.angle.si() + self.gyro_bias * seconds + normals(&mut self.rng) * (errors.gyro_noise.si() * root);
        let saturate = |reading: Vector3<f64>, limit: f64| {
            let most = limit * seconds;
            reading.map(|component| component.clamp(-most, most))
        };
        ImuIncrement {
            angle: Vec3::from_si(saturate(angle, errors.gyro_limit.value)),
            velocity: Vec3::from_si(saturate(velocity, errors.accel_limit.value)),
            interval: ideal.interval,
        }
    }

    /// `bias` after `seconds`, driven by a random walk of density `walk`, all in SI units. With a time
    /// constant, this is the exact step of the first-order Gauss-Markov process, whatever the interval.
    fn step_bias(&mut self, bias: Vector3<f64>, walk: f64, seconds: f64) -> Vector3<f64> {
        let (kept, variance) = self.errors.bias_time_constant.map_or((1.0, seconds), |time_constant| {
            let (kept, renewed) = gauss_markov_step(seconds, time_constant.value);
            // In the long run, the variance is the square of the walk times half the time constant.
            (kept, time_constant.value / 2.0 * renewed)
        });
        bias * kept + normals(&mut self.rng) * (walk * libm::sqrt(variance))
    }
}
