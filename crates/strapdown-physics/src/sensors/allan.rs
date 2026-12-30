//! The Allan deviation that the numbers of an IMU stand for.
//!
//! Laid over the curve of a recording at rest, it shows where the numbers are wrong. `strapdown-cli` has the other direction,
//! from a recording to the numbers.

use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Time};
use strapdown::uom::si::{acceleration, angular_velocity};

use super::flicker;
use super::{ImuErrors, ImuFilterNoise, ImuModel};

/// The Allan deviation of each axis of an IMU, for one averaging time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuAllanDeviation {
    /// That of the accelerometer.
    pub accel: Acceleration,
    /// That of the gyroscope.
    pub gyro: AngularVelocity,
}

impl ImuAllanDeviation {
    /// The roots of these variances in SI units.
    fn from_variances(accel: f64, gyro: f64) -> Self {
        Self {
            accel: Acceleration::new::<acceleration::meter_per_second_squared>(libm::sqrt(accel)),
            gyro: AngularVelocity::new::<angular_velocity::radian_per_second>(libm::sqrt(gyro)),
        }
    }
}

/// A number of an IMU that shows in the Allan deviation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AllanTerm {
    /// [`ImuErrors::accel_noise`].
    AccelNoise,
    /// [`ImuErrors::accel_bias_instability`].
    AccelBiasInstability,
    /// [`ImuErrors::accel_bias_walk`].
    AccelBiasWalk,
    /// [`ImuErrors::gyro_noise`].
    GyroNoise,
    /// [`ImuErrors::gyro_bias_instability`].
    GyroBiasInstability,
    /// [`ImuErrors::gyro_bias_walk`].
    GyroBiasWalk,
}

impl AllanTerm {
    /// All of them.
    pub const ALL: [Self; 6] = [
        Self::AccelNoise,
        Self::AccelBiasInstability,
        Self::AccelBiasWalk,
        Self::GyroNoise,
        Self::GyroBiasInstability,
        Self::GyroBiasWalk,
    ];

    /// The number in `errors`, in SI units.
    #[cfg(test)]
    const fn of(self, errors: &ImuErrors) -> f64 {
        match self {
            Self::AccelNoise => errors.accel_noise.si(),
            Self::AccelBiasInstability => errors.accel_bias_instability.value,
            Self::AccelBiasWalk => errors.accel_bias_walk.si(),
            Self::GyroNoise => errors.gyro_noise.si(),
            Self::GyroBiasInstability => errors.gyro_bias_instability.value,
            Self::GyroBiasWalk => errors.gyro_bias_walk.si(),
        }
    }
}

impl ImuErrors {
    /// The Allan deviation that this IMU has at rest, for averages over `time`.
    ///
    /// It has the noise, the bias instability and the walk of the bias. With a
    /// [time constant](Self::bias_time_constant), the walk is that of an IMU that has been on for much longer than that.
    ///
    /// **The [resolution](Self::accel_resolution) isn't in it.** It adds little as long as the noise of a sample is larger than a step.
    /// The scale errors and the bias at the start don't show at rest. A time of zero or less has no deviation, and gives NaN or infinity.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::uom::si::f64::Time;
    /// use strapdown::uom::si::time;
    /// use strapdown_physics::{ImuGrade, ImuModel};
    ///
    /// let tactical = ImuModel::Typical(ImuGrade::Tactical).errors();
    /// let after = |seconds| tactical.allan_deviation(Time::new::<time::second>(seconds)).gyro;
    /// // The noise averages out, down to the bias instability.
    /// assert!(after(1.0) > after(100.0));
    /// assert!(after(1000.0) > tactical.gyro_bias_instability);
    /// ```
    pub fn allan_deviation(&self, time: Time) -> ImuAllanDeviation {
        let seconds = time.value;
        let time_constant = self.bias_time_constant.map(|time_constant| time_constant.value);
        let variance = |noise: f64, instability: f64, walk: f64| {
            white(noise, seconds)
                + flicker::allan_variance(instability, seconds)
                + wandering(walk, time_constant, seconds)
        };
        ImuAllanDeviation::from_variances(
            variance(
                self.accel_noise.si(),
                self.accel_bias_instability.value,
                self.accel_bias_walk.si(),
            ),
            variance(
                self.gyro_noise.si(),
                self.gyro_bias_instability.value,
                self.gyro_bias_walk.si(),
            ),
        )
    }
}

impl ImuFilterNoise {
    /// The Allan deviation at rest of the IMU that a filter with these numbers believes in, for averages over `time`.
    ///
    /// Such a filter knows of noise and of a bias that walks. Its curve can't be flat as that of a bias instability is, so it is
    /// below the [real one](ImuErrors::allan_deviation) at some times and above it at others.
    pub fn allan_deviation(&self, time: Time) -> ImuAllanDeviation {
        let seconds = time.value;
        let variance = |noise: f64, walk: f64| white(noise, seconds) + wandering(walk, None, seconds);
        ImuAllanDeviation::from_variances(
            variance(self.accel.si(), self.accel_bias_walk.si()),
            variance(self.gyro.si(), self.gyro_bias_walk.si()),
        )
    }
}

impl ImuModel {
    /// Whether the datasheet of this model states `term`. A typical IMU of a grade has them all.
    ///
    /// This is said for each model, and not read from its [errors](Self::errors), where a number that isn't stated is
    /// zero: a datasheet may state a zero, too. `strapdown parts` lists the same from the file of the catalogue.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown_physics::{AllanTerm, ImuModel};
    ///
    /// assert!(ImuModel::Bmi088.states(AllanTerm::GyroNoise));
    /// assert!(!ImuModel::Bmi088.states(AllanTerm::GyroBiasInstability));
    /// assert!(ImuModel::Adis16470.states(AllanTerm::GyroBiasInstability));
    /// ```
    pub const fn states(self, term: AllanTerm) -> bool {
        let is_noise = matches!(term, AllanTerm::AccelNoise | AllanTerm::GyroNoise);
        let is_walk = matches!(term, AllanTerm::AccelBiasWalk | AllanTerm::GyroBiasWalk);
        match self {
            Self::Typical(_) => true,
            Self::Adis16448 | Self::Adis16470 | Self::Adis16495 => !is_walk,
            Self::Lsm6dso
            | Self::Icm20602
            | Self::Icm20649
            | Self::Icm20689
            | Self::Icm42688p
            | Self::Bmi055
            | Self::Bmi088 => is_noise,
        }
    }

    /// The numbers that this model's datasheet [doesn't state](Self::states). They are zero in its
    /// [errors](Self::errors), so a recording of the real part lies above the [curve](ImuErrors::allan_deviation) of
    /// the model where they count.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown_physics::{AllanTerm, ImuGrade, ImuModel};
    ///
    /// let missing = |model: ImuModel| model.unstated_terms().count();
    /// // Neither how stable its biases are, nor how they walk.
    /// assert_eq!(missing(ImuModel::Bmi088), 4);
    /// assert!(ImuModel::Adis16470.unstated_terms().eq([AllanTerm::AccelBiasWalk, AllanTerm::GyroBiasWalk]));
    /// assert_eq!(missing(ImuModel::Typical(ImuGrade::Consumer)), 0);
    /// ```
    pub fn unstated_terms(self) -> impl Iterator<Item = AllanTerm> {
        AllanTerm::ALL.into_iter().filter(move |term| !self.states(*term))
    }
}

/// The Allan variance of white noise with this density.
fn white(density: f64, seconds: f64) -> f64 {
    density * density / seconds
}

/// The Allan variance of a bias that is driven by a random walk of this density, and that falls back with this time constant if
/// there is one.
fn wandering(walk: f64, time_constant: Option<f64>, seconds: f64) -> f64 {
    let square = walk * walk;
    match time_constant {
        Some(time_constant) if time_constant > 0.0 => {
            let variance = square * time_constant / 2.0;
            variance * gauss_markov_allan_variance(seconds / time_constant)
        }
        // With a time constant of zero, the bias is always zero.
        Some(_) => 0.0,
        None => square * seconds / 3.0,
    }
}

/// The Allan variance of a first-order Gauss-Markov process with a standard deviation of 1, over averages of `ratio` time constants.
pub(super) fn gauss_markov_allan_variance(ratio: f64) -> f64 {
    if ratio < 1e-2 {
        // The terms of the exact formula cancel. These are the first ones of its series.
        return ratio * (2.0 / 3.0 - ratio * (0.5 - ratio * (7.0 / 30.0)));
    }
    (2.0 * ratio - 3.0 + 4.0 * libm::exp(-ratio) - libm::exp(-2.0 * ratio)) / (ratio * ratio)
}

#[cfg(test)]
mod tests {
    use strapdown::uom::si::f64::Time;
    use strapdown::uom::si::time;
    use strapdown::{AccelBiasWalk, AccelNoise, GyroBiasWalk, GyroNoise};

    use super::{AllanTerm, ImuErrors, gauss_markov_allan_variance};
    use crate::ImuModel;

    /// If a datasheet ever states a zero, leave its model out here.
    #[test]
    fn what_a_model_states_is_in_its_errors_and_nothing_else() {
        for model in ImuModel::ALL {
            let errors = model.errors();
            for term in AllanTerm::ALL {
                assert_eq!(model.states(term), term.of(&errors) > 0.0, "{} {term:?}", model.name());
            }
        }
    }

    fn seconds(seconds: f64) -> Time {
        Time::new::<time::second>(seconds)
    }

    fn errors() -> ImuErrors {
        ImuErrors {
            accel_noise: AccelNoise::from_si(2e-3),
            gyro_noise: GyroNoise::from_si(2e-4),
            accel_bias_walk: AccelBiasWalk::from_si(1e-4),
            gyro_bias_walk: GyroBiasWalk::from_si(5e-6),
            ..ImuErrors::perfect()
        }
    }

    /// IEEE Std 952: `N / sqrt(t)` and `K sqrt(t / 3)`.
    #[test]
    fn noise_and_walk_have_the_lines_of_the_textbook() {
        let deviation = errors().allan_deviation(seconds(1e-4));
        assert!((deviation.accel.value / 0.2 - 1.0).abs() < 1e-6);
        assert!((deviation.gyro.value / 0.02 - 1.0).abs() < 1e-6);
        let deviation = errors().allan_deviation(seconds(3e8));
        assert!((deviation.accel.value / 1.0 - 1.0).abs() < 1e-6);
        assert!((deviation.gyro.value / 0.05 - 1.0).abs() < 1e-6);
        // A filter that is told of these numbers believes in the same curve.
        let (real, told) = (errors(), errors().filter_noise());
        for time in [0.1, 10.0, 1e3].map(seconds) {
            let (real, told) = (real.allan_deviation(time), told.allan_deviation(time));
            assert!((real.gyro.value / told.gyro.value - 1.0).abs() < 1e-12);
            assert!((real.accel.value / told.accel.value - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn a_bias_that_falls_back_walks_at_first_and_averages_out_in_the_end() {
        let walking = errors();
        let falling = ImuErrors {
            bias_time_constant: Some(seconds(1e4)),
            ..walking
        };
        let of = |errors: &ImuErrors, time| errors.allan_deviation(seconds(time)).accel.value;
        assert!((of(&falling, 10.0) / of(&walking, 10.0) - 1.0).abs() < 1e-3);
        // Its standard deviation is 7.07e-3. After 1000 time constants, the variance is that times 2 / 1000.
        let expected = 0.5e-4 * 2.0 / 1e3 * (1.0 - 1.5e-3);
        let noise = 4e-6 / 1e7;
        assert!((of(&falling, 1e7).powi(2) / (expected + noise) - 1.0).abs() < 1e-6);
        let none = ImuErrors {
            bias_time_constant: Some(seconds(0.0)),
            ..walking
        };
        assert!((of(&none, 1e6) / 2e-6 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn the_series_goes_over_into_the_formula() {
        let (below, above) = (0.01 - 1e-9, 0.01 + 1e-9);
        let jump = gauss_markov_allan_variance(above) / gauss_markov_allan_variance(below) - 1.0;
        assert!(jump.abs() < 1e-6, "{jump}");
    }
}
