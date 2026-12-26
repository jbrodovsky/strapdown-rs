//! The IMU, which adds noise and biases to the increments of an ideal one.

use rand_chacha::ChaCha12Rng;
use strapdown::nalgebra::{Matrix3, Vector3};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Ratio, Time};
use strapdown::uom::si::{acceleration, angular_velocity};
use strapdown::{
    AccelBiasWalk, AccelNoise, AngularRate, Body, CalibrationSigmas, GyroBiasWalk, GyroNoise, ImuIncrement,
    LinearAcceleration, NavError, Vec3,
};

use super::flicker::{self, Flicker};
use super::{ImuStreams, check_magnitudes, gauss_markov_step, normals};
use crate::Seed;

/// The errors of a simulated IMU. Every axis of each sensor has the same, independently of the
/// others.
///
/// [`SimulatedSensors::new`](super::SimulatedSensors::new) and [`SensorSuite::new`](super::SensorSuite::new)
/// refuse numbers that are negative or not finite.
///
/// On each axis, a reading is
///
/// ```text
/// (1 + scale error) * truth + misalignment * the other axes      (and for the gyroscope, + g sensitivity * specific force)
///     + turn-on bias + random walk + bias instability
///     + white noise
/// ```
///
/// which is then cut to the [limits](Self::accel_limit) and rounded to the [resolution](Self::accel_resolution). The first
/// line is drawn once for a run. [`ImuModel`](super::ImuModel) has the numbers of real parts and of typical grades.
///
/// **Not simulated:** the temperature, and a bias that vibration causes.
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
    /// The bias instability of the accelerometer: the lowest point of its Allan deviation, which is what a datasheet calls the
    /// in-run bias stability. The bias then wanders as [flicker noise](Self#the-bias-instability) does.
    pub accel_bias_instability: Acceleration,
    /// The bias instability of the gyroscope, as that of the accelerometer.
    pub gyro_bias_instability: AngularVelocity,
    /// The standard deviation of the accelerometer's scale error on each axis.
    pub accel_scale: Ratio,
    /// The standard deviation of the gyroscope's scale error on each axis.
    pub gyro_scale: Ratio,
    /// The standard deviation of the angle by which each axis of the accelerometer leans towards each of the other two.
    pub accel_misalignment: Angle,
    /// The standard deviation of the angle by which each axis of the gyroscope leans towards each of the other two.
    pub gyro_misalignment: Angle,
    /// The standard deviation of what 1 g of specific force along any axis adds to the rate on each axis.
    pub gyro_per_g: AngularVelocity,
    /// The step between two numbers that the accelerometer can report. Zero is one without steps.
    pub accel_resolution: Acceleration,
    /// The step between two numbers that the gyroscope can report. Zero is one without steps.
    pub gyro_resolution: AngularVelocity,
    /// The largest specific force the accelerometer can read on an axis.
    pub accel_limit: Acceleration,
    /// The largest angular rate the gyroscope can read on an axis.
    pub gyro_limit: AngularVelocity,
}

/// What a filter should be told of an IMU: see [`ImuErrors::filter_noise`].
///
/// The first four are the first four of [`InsNoise`](strapdown::InsNoise), and the next two those of
/// [`StartSigmas`](strapdown::StartSigmas). The last is for
/// [`StartState::covariance_with`](strapdown::StartState::covariance_with).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuFilterNoise {
    /// The noise of the accelerometer.
    pub accel: AccelNoise,
    /// The noise of the gyroscope.
    pub gyro: GyroNoise,
    /// The random walk of the accelerometer's bias.
    pub accel_bias_walk: AccelBiasWalk,
    /// The random walk of the gyroscope's bias.
    pub gyro_bias_walk: GyroBiasWalk,
    /// How uncertain the accelerometer's bias is at the start, as a standard deviation on each axis.
    pub accel_bias: Acceleration,
    /// How uncertain the gyroscope's bias is at the start, as a standard deviation on each axis.
    pub gyro_bias: AngularVelocity,
    /// How large the scale errors and the misalignment are, for a filter with
    /// [states](strapdown::NavState#extra-states) for them.
    pub calibration: CalibrationSigmas,
}

/// # The bias instability
///
/// The spectrum of flicker noise rises towards low frequencies as 1/f, and its Allan deviation is flat. One Gauss-Markov
/// process can't do that: its Allan deviation has a single hump. So the bias here is the sum of eight, whose
/// time constants are 1 s, 4 s, 16 s and so on up to 4.6 hours. The Allan deviation of the sum stays within 5 % of the
/// number that you give, from 10 s to 1 hour.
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
            accel_bias_instability: Acceleration::default(),
            gyro_bias_instability: AngularVelocity::default(),
            accel_scale: Ratio::default(),
            gyro_scale: Ratio::default(),
            accel_misalignment: Angle::default(),
            gyro_misalignment: Angle::default(),
            gyro_per_g: AngularVelocity::default(),
            accel_resolution: Acceleration::default(),
            gyro_resolution: AngularVelocity::default(),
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

    /// What a filter should be told of this IMU, if its states are the biases and each is a random walk, as those of
    /// [`Ins`](strapdown::Ins) are.
    ///
    /// The noise is that of the IMU. The rest has no exact counterpart in such a filter:
    ///
    /// - **The walks** also have to cover the bias instability. They let a bias change by as much in 100 s as it really does. A
    ///   shorter time would give larger walks, and a longer one smaller ones.
    /// - **The biases at the start** also have to cover what looks like a bias to a vehicle that is nearly level and doesn't
    ///   turn: the scale and the misalignment of the accelerometer times 1 g, and what 1 g does to the gyroscope.
    ///
    /// **A filter with [states](strapdown::NavState#extra-states) for the calibration then has the scale and the misalignment of
    /// the accelerometer twice**, in these states and in the bias. That makes it a little too careful at the start, on purpose,
    /// so that filters with and without the states can have the same start. In 300 simulated flights with a consumer and
    /// 300 with an industrial IMU, a filter without the second one was as far off after an outage, within 0.2 %, and its NEES
    /// changed by at most 5 %. If you want it exact, take [`accel_turn_on`](Self::accel_turn_on) for the deviation of the bias.
    ///
    /// Only a filter with such states knows of the scale and the
    /// misalignment of the gyroscope in a turn. **Neither does it know of
    /// vibration**, unless you have called [`with_vibration`](Self::with_vibration).
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown_physics::{ImuGrade, ImuModel};
    ///
    /// let noise = ImuModel::Typical(ImuGrade::Tactical).errors().filter_noise();
    /// assert!(noise.gyro_bias_walk.si() > 0.0);
    /// ```
    pub fn filter_noise(&self) -> ImuFilterNoise {
        let gravity = Acceleration::new::<acceleration::standard_gravity>(1.0);
        let accel_flicker = self.accel_bias_instability.value;
        let gyro_flicker = self.gyro_bias_instability.value;
        let accel_bias = root_sum_square(&[
            self.accel_turn_on.value,
            flicker::deviation(accel_flicker),
            (gravity * self.accel_scale).value,
            gravity.value * self.accel_misalignment.value,
        ]);
        let gyro_bias = root_sum_square(&[
            self.gyro_turn_on.value,
            flicker::deviation(gyro_flicker),
            self.gyro_per_g.value,
        ]);
        ImuFilterNoise {
            accel: self.accel_noise,
            gyro: self.gyro_noise,
            accel_bias_walk: AccelBiasWalk::from_si(libm::hypot(
                self.accel_bias_walk.si(),
                flicker::equivalent_walk(accel_flicker),
            )),
            gyro_bias_walk: GyroBiasWalk::from_si(libm::hypot(
                self.gyro_bias_walk.si(),
                flicker::equivalent_walk(gyro_flicker),
            )),
            calibration: CalibrationSigmas {
                accel_scale: self.accel_scale,
                accel_misalignment: self.accel_misalignment,
                gyro_scale: self.gyro_scale,
                gyro_misalignment: self.gyro_misalignment,
            },
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(accel_bias),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(gyro_bias),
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
            ("imu accelerometer bias instability", self.accel_bias_instability.value),
            ("imu gyroscope bias instability", self.gyro_bias_instability.value),
            ("imu accelerometer scale error", self.accel_scale.value),
            ("imu gyroscope scale error", self.gyro_scale.value),
            ("imu accelerometer misalignment", self.accel_misalignment.value),
            ("imu gyroscope misalignment", self.gyro_misalignment.value),
            ("imu gyroscope g sensitivity", self.gyro_per_g.value),
            ("imu accelerometer resolution", self.accel_resolution.value),
            ("imu gyroscope resolution", self.gyro_resolution.value),
            ("imu accelerometer limit", self.accel_limit.value),
            ("imu gyroscope limit", self.gyro_limit.value),
        ] {
            check_magnitudes(what, &[number])?;
        }
        Ok(())
    }
}

fn root_sum_square(numbers: &[f64]) -> f64 {
    libm::sqrt(numbers.iter().map(|number| number * number).sum())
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

/// What the calibration of an IMU has left, which stays the same for a run.
#[derive(Clone, Debug)]
struct Calibration {
    /// What each axis of the true specific force adds to each reading of the accelerometer.
    accel: Matrix3<f64>,
    /// The same for the rate and the gyroscope.
    gyro: Matrix3<f64>,
    /// What each axis of the specific force, in m/s^2, adds to each reading of the gyroscope, in rad/s.
    gyro_from_force: Matrix3<f64>,
}

impl Calibration {
    fn new(errors: &ImuErrors, rng: &mut ChaCha12Rng) -> Self {
        let gravity = Acceleration::new::<acceleration::standard_gravity>(1.0).value;
        Self {
            accel: linear_error(rng, errors.accel_scale.value, errors.accel_misalignment.value),
            gyro: linear_error(rng, errors.gyro_scale.value, errors.gyro_misalignment.value),
            gyro_from_force: Matrix3::from_diagonal_element(errors.gyro_per_g.value / gravity) * nine_normals(rng),
        }
    }
}

/// A matrix with scale errors on its diagonal and misalignments elsewhere, of these standard deviations.
fn linear_error(rng: &mut ChaCha12Rng, scale: f64, misalignment: f64) -> Matrix3<f64> {
    let deviations = Matrix3::from_fn(|row, column| if row == column { scale } else { misalignment });
    nine_normals(rng).component_mul(&deviations)
}

fn nine_normals(rng: &mut ChaCha12Rng) -> Matrix3<f64> {
    Matrix3::from_columns(&[normals(rng), normals(rng), normals(rng)])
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
    calibration: Calibration,
    /// The bias instability of the accelerometer, in m/s^2, and of the gyroscope, in rad/s.
    flicker: [Flicker; 2],
    /// It draws from a stream of its own, so the noise is the same with it and without.
    flicker_rng: ChaCha12Rng,
}

impl Imu {
    /// An IMU that has just been turned on, if its errors can be used. Its random numbers are those of `streams`.
    pub(super) fn new(errors: ImuErrors, seed: Seed, streams: ImuStreams) -> Result<Self, NavError> {
        errors.check()?;
        let mut rng = seed.generator(streams.noise);
        let accel_bias = normals(&mut rng) * errors.accel_turn_on.value;
        let gyro_bias = normals(&mut rng) * errors.gyro_turn_on.value;
        let mut flicker_rng = seed.generator(streams.flicker);
        Ok(Self {
            errors,
            rng,
            accel_bias,
            gyro_bias,
            calibration: Calibration::new(&errors, &mut seed.generator(streams.calibration)),
            flicker: [
                Flicker::new(errors.accel_bias_instability.value, &mut flicker_rng),
                Flicker::new(errors.gyro_bias_instability.value, &mut flicker_rng),
            ],
            flicker_rng,
        })
    }

    /// The biases of the accelerometer and the gyroscope at the last sample, or those of turning it on before the
    /// first. They include the bias instability, but nothing that depends on the motion.
    pub(super) fn biases(&self) -> (Vec3<Body, LinearAcceleration>, Vec3<Body, AngularRate>) {
        let [accel, gyro] = &self.flicker;
        (
            Vec3::from_si(self.accel_bias + accel.now()),
            Vec3::from_si(self.gyro_bias + gyro.now()),
        )
    }

    /// What this IMU reports for an interval over which a perfect one would report `ideal`. The
    /// biases take one step first.
    pub(super) fn measure(&mut self, ideal: ImuIncrement) -> ImuIncrement {
        let errors = self.errors;
        let seconds = ideal.interval.as_seconds();
        self.accel_bias = self.step_bias(self.accel_bias, errors.accel_bias_walk.si(), seconds);
        self.gyro_bias = self.step_bias(self.gyro_bias, errors.gyro_bias_walk.si(), seconds);
        for flicker in &mut self.flicker {
            flicker.step(seconds, &mut self.flicker_rng);
        }
        let (accel_bias, gyro_bias) = self.biases();
        let (true_velocity, true_angle) = (ideal.velocity.si(), ideal.angle.si());
        let calibration = &self.calibration;
        let distorted_velocity = true_velocity + calibration.accel * true_velocity;
        let distorted_angle = true_angle + calibration.gyro * true_angle + calibration.gyro_from_force * true_velocity;
        let root = libm::sqrt(seconds);
        let velocity =
            distorted_velocity + accel_bias.si() * seconds + normals(&mut self.rng) * (errors.accel_noise.si() * root);
        let angle =
            distorted_angle + gyro_bias.si() * seconds + normals(&mut self.rng) * (errors.gyro_noise.si() * root);
        ImuIncrement {
            angle: Vec3::from_si(reported(
                angle,
                errors.gyro_limit.value * seconds,
                errors.gyro_resolution.value * seconds,
            )),
            velocity: Vec3::from_si(reported(
                velocity,
                errors.accel_limit.value * seconds,
                errors.accel_resolution.value * seconds,
            )),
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

/// `reading` cut to `limit` and then rounded to a whole number of `steps`, unless those are zero.
fn reported(reading: Vector3<f64>, limit: f64, steps: f64) -> Vector3<f64> {
    reading.map(|component| {
        let within = component.clamp(-limit, limit);
        if steps > 0.0 {
            libm::round(within / steps) * steps
        } else {
            within
        }
    })
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use strapdown::nalgebra::Vector3;
    use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Ratio};
    use strapdown::uom::si::{acceleration, angle, angular_velocity, ratio};
    use strapdown::{ImuIncrement, Micros, Vec3};

    use super::super::FIRST_IMU;
    use super::{Imu, ImuErrors};
    use crate::{ImuGrade, ImuModel, Seed};

    /// An increment over 10 ms at this rate and this specific force.
    fn increment(rate: [f64; 3], force: [f64; 3]) -> ImuIncrement {
        ImuIncrement {
            angle: Vec3::from_si(Vector3::from(rate) * 0.01),
            velocity: Vec3::from_si(Vector3::from(force) * 0.01),
            interval: Micros(10_000),
        }
    }

    fn rate_of(reading: &ImuIncrement) -> Vector3<f64> {
        reading.angle.si() / 0.01
    }

    fn deviation(numbers: &[f64]) -> f64 {
        (numbers.iter().map(|number| number * number).sum::<f64>() / numbers.len() as f64).sqrt()
    }

    #[test]
    fn scale_and_misalignment_have_the_given_deviations_over_many_sensors() {
        let errors = ImuErrors {
            gyro_scale: Ratio::new::<ratio::part_per_million>(5_000.0),
            gyro_misalignment: Angle::new::<angle::radian>(2e-3),
            gyro_per_g: AngularVelocity::new::<angular_velocity::radian_per_second>(3e-4),
            ..ImuErrors::perfect()
        };
        let error_of = |motion: ImuIncrement, axis: usize| -> Vec<f64> {
            let error = |seed| {
                let reading = Imu::new(errors, Seed::single(seed), FIRST_IMU).unwrap().measure(motion);
                (rate_of(&reading) - rate_of(&motion))[axis]
            };
            (0..4_000).map(error).collect()
        };
        // A rate of 2 rad/s about x, and then 1 g along z.
        let turning = increment([2.0, 0.0, 0.0], [0.0; 3]);
        let pressed = increment([0.0; 3], [0.0, 0.0, 9.806_65]);
        for (motion, axis, expected) in [
            (turning, 0, 1e-2),
            (turning, 1, 4e-3),
            (pressed, 2, 3e-4),
            (pressed, 0, 3e-4),
        ] {
            let found = deviation(&error_of(motion, axis));
            assert!(
                (found / expected - 1.0).abs() < 0.04,
                "axis {axis}: {found} and not {expected}"
            );
        }
    }

    #[test]
    fn a_reading_is_a_whole_number_of_steps_within_the_limits() {
        let errors = ImuErrors {
            accel_resolution: Acceleration::new::<acceleration::meter_per_second_squared>(0.5),
            accel_limit: Acceleration::new::<acceleration::meter_per_second_squared>(20.0),
            ..ImuErrors::perfect()
        };
        let mut imu = Imu::new(errors, Seed::single(1), FIRST_IMU).unwrap();
        let reading = imu.measure(increment([0.0; 3], [1.3, -0.2, 90.0]));
        let force = reading.velocity.si() / 0.01;
        assert!((force - Vector3::new(1.5, 0.0, 20.0)).norm() < 1e-9, "{force}");
    }

    #[test]
    fn new_errors_change_nothing_about_the_noise() {
        let plain = ImuErrors::bmi088();
        let still = increment([0.0; 3], [0.0; 3]);
        let with = ImuErrors {
            gyro_bias_instability: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            gyro_scale: Ratio::new::<ratio::part_per_million>(5_000.0),
            ..plain
        };
        let mut plain = Imu::new(plain, Seed::single(5), FIRST_IMU).unwrap();
        let mut with = Imu::new(with, Seed::single(5), FIRST_IMU).unwrap();
        for _ in 0..100 {
            let noise = rate_of(&plain.measure(still));
            let both = rate_of(&with.measure(still));
            assert!((both - with.biases().1.si() - noise).norm() < 1e-12);
        }
    }

    #[test]
    fn a_filter_is_told_of_everything_that_looks_like_a_bias_at_rest() {
        let errors = ImuModel::Typical(ImuGrade::Industrial).errors();
        let told = errors.filter_noise();
        let biases: Vec<f64> = (0..3_000)
            .map(|seed| {
                let mut imu = Imu::new(errors.without_noise(), Seed::single(seed), FIRST_IMU).unwrap();
                rate_of(&imu.measure(increment([0.0; 3], [0.0, 0.0, -9.806_65])))[1]
            })
            .collect();
        assert!((deviation(&biases) / told.gyro_bias.value - 1.0).abs() < 0.05);
    }

    impl ImuErrors {
        fn without_noise(self) -> Self {
            self.with_vibration(0.0)
        }
    }

    #[test]
    fn numbers_that_cannot_be_used_are_refused() {
        let negative = ImuErrors {
            accel_scale: Ratio::new::<ratio::ratio>(-1e-3),
            ..ImuErrors::perfect()
        };
        let endless = ImuErrors {
            gyro_bias_instability: AngularVelocity::new::<angular_velocity::radian_per_second>(f64::INFINITY),
            ..ImuErrors::perfect()
        };
        for errors in [negative, endless] {
            assert!(Imu::new(errors, Seed::single(1), FIRST_IMU).is_err());
        }
    }
}
