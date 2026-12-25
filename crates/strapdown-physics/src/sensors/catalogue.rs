//! Sensors that can be bought, with the numbers of their datasheets.
//!
//! **A number that isn't in the datasheet isn't here either.** Above all, that is how the bias of an IMU moves while it
//! runs. It has to be measured on a recording at rest, and `bias_walk` is 0 until you set it.
//!
//! All numbers are typical ones at room temperature, for a sensor on a board that doesn't shake.

use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity};
use strapdown::uom::si::{acceleration, angular_velocity, length, magnetic_flux_density, pressure, time, velocity};
use strapdown::{AccelNoise, GyroNoise, Micros, Vec3};

use super::{BaroErrors, GnssErrors, ImuErrors, MagErrors};

/// An IMU that can be bought.
///
/// | Model | Grade | Where it is found | Accelerometer | Gyroscope |
/// |---|---|---|---|---|
/// | [`Lsm6dso`](Self::Lsm6dso) | phone | phones and watches | 80 µg/√Hz | 3.8 mdps/√Hz |
/// | [`Icm42688p`](Self::Icm42688p) | drone | autopilots | 70 µg/√Hz | 2.8 mdps/√Hz |
/// | [`Bmi088`](Self::Bmi088) | drone | autopilots, for its resistance to vibration | 175 µg/√Hz | 14 mdps/√Hz |
/// | [`Adis16495`](Self::Adis16495) | tactical | survey and defence | 17 µg/√Hz | 2.2 mdps/√Hz |
///
/// The noise alone doesn't tell the grades apart: the tactical one stands out by its bias.
///
/// # Examples
///
/// A phone's IMU before any calibration, on a vehicle that shakes it, with a bias that you measured:
///
/// ```
/// use strapdown::GyroBiasWalk;
/// use strapdown::uom::si::angular_velocity;
/// use strapdown_physics::{ImuErrors, ImuModel};
///
/// let phone = ImuModel::from_name("lsm6dso").unwrap();
/// let errors = ImuErrors {
///     gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(2e-6),
///     ..phone.uncalibrated().with_vibration(5.0)
/// };
/// assert_eq!(errors.gyro_noise, phone.errors().gyro_noise * 5.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImuModel {
    /// ST LSM6DSO, at ±8 g and ±2000 °/s in its high-performance mode.
    ///
    /// ST DS12140 rev. 3 (June 2024), table 2, at 1.8 V and 25 °C: 80 µg/√Hz and 3.8 mdps/√Hz. The offsets are
    /// ±20 mg and ±1 °/s, and change by 0.1 mg and 0.01 °/s per °C.
    Lsm6dso,
    /// TDK InvenSense ICM-42688-P, at ±16 g and ±2000 °/s.
    ///
    /// TDK DS-000347 rev. 1.2 (April 2020), tables 1 and 2, at 10 Hz and 25 °C: 2.8 mdps/√Hz, and 65 µg/√Hz along x and
    /// y and 70 along z, of which this takes the larger. The offsets are ±20 mg and ±0.5 °/s on a board.
    Icm42688p,
    /// Bosch BMI088, at ±24 g and ±2000 °/s.
    ///
    /// The noise is that of [`ImuErrors::bmi088`]: 175 µg/√Hz lies between the 160 along x and y and the 190 along z of
    /// Bosch BST-BMI088-DS001 rev. 1.3 (May 2018), tables 4 and 5, at 25 °C and ±3 g. The offsets there are ±20 mg and ±1 °/s.
    Bmi088,
    /// Analog Devices ADIS16495-2, at ±8 g and ±450 °/s.
    ///
    /// Analog Devices, ADIS16495 data sheet rev. C, table 1, at 25 °C: 17 µg/√Hz and 0.0022 °/s/√Hz from 10 to 40 Hz. The biases
    /// repeat to 1 mg and 0.07 °/s (one standard deviation, over -40 to 85 °C and the sensor's life). In a run, they are
    /// stable to 3.2 µg and 1.6 °/h, which [`errors`](Self::errors) leaves out.
    Adis16495,
}

/// What a datasheet says of an IMU, in its own units. The offsets are taken as standard deviations.
struct Datasheet {
    accel_noise_ug: f64,
    gyro_noise_mdps: f64,
    accel_limit_g: f64,
    gyro_limit_dps: f64,
}

impl ImuModel {
    /// Every model that is here.
    pub const ALL: [Self; 4] = [Self::Lsm6dso, Self::Icm42688p, Self::Bmi088, Self::Adis16495];

    /// The name of the model in a config file: its part number in small letters, without dashes.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lsm6dso => "lsm6dso",
            Self::Icm42688p => "icm42688p",
            Self::Bmi088 => "bmi088",
            Self::Adis16495 => "adis16495",
        }
    }

    /// The model with this [name](Self::name), or `None` if there is none.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|model| model.name() == name)
    }

    /// Its noise and its range, without any bias: as after a perfect calibration.
    pub fn errors(self) -> ImuErrors {
        match self {
            Self::Lsm6dso => from_datasheet(&Datasheet {
                accel_noise_ug: 80.0,
                gyro_noise_mdps: 3.8,
                accel_limit_g: 8.0,
                gyro_limit_dps: 2000.0,
            }),
            Self::Icm42688p => from_datasheet(&Datasheet {
                accel_noise_ug: 70.0,
                gyro_noise_mdps: 2.8,
                accel_limit_g: 16.0,
                gyro_limit_dps: 2000.0,
            }),
            Self::Bmi088 => ImuErrors::bmi088(),
            Self::Adis16495 => from_datasheet(&Datasheet {
                accel_noise_ug: 17.0,
                gyro_noise_mdps: 2.2,
                accel_limit_g: 8.0,
                gyro_limit_dps: 450.0,
            }),
        }
    }

    /// [`errors`](Self::errors), and biases at the start as large as the offsets in the datasheet, which are taken as
    /// standard deviations. That is the sensor as it comes from the shop.
    ///
    /// A filter has to be told of them: they are far more than the biases that a calibration leaves.
    pub fn uncalibrated(self) -> ImuErrors {
        let (accel_mg, gyro_dps) = match self {
            Self::Lsm6dso | Self::Bmi088 => (20.0, 1.0),
            Self::Icm42688p => (20.0, 0.5),
            Self::Adis16495 => (1.0, 0.07),
        };
        ImuErrors {
            accel_turn_on: Acceleration::new::<acceleration::standard_gravity>(accel_mg * 1e-3),
            gyro_turn_on: AngularVelocity::new::<angular_velocity::degree_per_second>(gyro_dps),
            ..self.errors()
        }
    }
}

fn from_datasheet(datasheet: &Datasheet) -> ImuErrors {
    ImuErrors {
        accel_noise: AccelNoise::per_root_hertz::<acceleration::standard_gravity>(datasheet.accel_noise_ug * 1e-6),
        gyro_noise: GyroNoise::per_root_hertz::<angular_velocity::degree_per_second>(datasheet.gyro_noise_mdps * 1e-3),
        accel_limit: Acceleration::new::<acceleration::standard_gravity>(datasheet.accel_limit_g),
        gyro_limit: AngularVelocity::new::<angular_velocity::degree_per_second>(datasheet.gyro_limit_dps),
        ..ImuErrors::perfect()
    }
}

impl GnssErrors {
    /// A u-blox ZED-F9P with an RTK fix, 8 times a second, with its antenna at the point that is navigated.
    ///
    /// u-blox UBX-21023276 (ZED-F9P-02B), tables 1 to 3, with four constellations: 0.01 m + 1 ppm CEP horizontally and
    /// R50 vertically, over a baseline of 1 km with a good ground plane, and a velocity to 0.05 m/s for half of the time, at
    /// 30 m/s. These are medians, so the standard deviations are larger: by 1/1.177 of a CEP in two directions, and by 1/0.674 of an
    /// R50 in one. The part that grows with the baseline is left out.
    ///
    /// The datasheet gives one number for the velocity, and doesn't say in how many directions. It is taken for each of
    /// north, east and down by itself. So the error of the whole velocity has a median of 0.11 m/s, which is on the safe side.
    ///
    /// **Every fix here has a new error.** Those of a real receiver last for minutes, and near buildings they are far
    /// larger. So it is the best that this receiver does, not what it does in a city. The datasheet doesn't say how long
    /// they last: set [`lasting`](Self::lasting) for that.
    pub fn zed_f9p_rtk() -> Self {
        let meters = Length::new::<length::meter>;
        let speed = Velocity::new::<velocity::meter_per_second>(0.05 / MEDIAN_OF_ONE);
        let horizontal = meters(0.01 / MEDIAN_OF_TWO);
        Self {
            position_ned: [horizontal, horizontal, meters(0.01 / MEDIAN_OF_ONE)],
            velocity_ned: [speed; 3],
            lasting: None,
            gaps: None,
            interval: Micros(125_000),
            first_at: Micros(125_000),
            lever_arm: Vec3::zeros(),
        }
    }
}

/// The median size of a normal error, in standard deviations.
const MEDIAN_OF_ONE: f64 = 0.674_489_750_196_081_7;
/// The median length of an error with two independent normal parts, in standard deviations of each: the root of 2 ln 2.
const MEDIAN_OF_TWO: f64 = 1.177_410_022_515_474_7;

impl BaroErrors {
    /// A Bosch BMP388 with the settings that Bosch recommends for a drone: 50 readings a second, 8 samples in each, and a filter
    /// coefficient of 2.
    ///
    /// Bosch BST-BMP388-DS001, tables 2, 7 and 9: noise of 1.3 Pa, which is 11 cm, an absolute accuracy of ±50 Pa from
    /// 300 to 1100 hPa, taken as the standard deviation of the bias, and a drift of 33 Pa in 12 months. So the bias hardly
    /// changes in a flight. The weather does, and is no error of the sensor.
    pub fn bmp388() -> Self {
        Self {
            noise: Pressure::new::<pressure::pascal>(1.3),
            bias: Pressure::new::<pressure::pascal>(50.0),
            bias_time_constant: Time::new::<time::day>(365.0),
            limit: Pressure::new::<pressure::hectopascal>(1250.0),
            interval: Micros(20_000),
            first_at: Micros(0),
            delay: Micros(0),
        }
    }
}

impl MagErrors {
    /// A PNI RM3100 at its default of 200 cycles, 100 times a second, without a bias.
    ///
    /// The manual of PNI's RM3100 sensor suite, table 3-1, at room temperature and 3 V: noise of 15 nT, a range of ±800 µT, and at most
    /// 440/3 readings a second of all three axes.
    ///
    /// **Set `bias` to what a calibration of your vehicle leaves.** Its motors and its steel disturb the field a hundred
    /// times more than this sensor's noise.
    pub fn rm3100() -> Self {
        Self {
            noise: MagneticFluxDensity::new::<magnetic_flux_density::nanotesla>(15.0),
            bias: MagneticFluxDensity::default(),
            bias_time_constant: Time::new::<time::day>(365.0),
            limit: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(800.0),
            interval: Micros(10_000),
            first_at: Micros(0),
            delay: Micros(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Seed, SensorErrors, SensorSuite};

    #[test]
    fn a_model_is_found_by_its_name_and_no_other() {
        for model in ImuModel::ALL {
            assert_eq!(ImuModel::from_name(model.name()), Some(model));
        }
        assert_eq!(ImuModel::from_name("LSM6DSO"), None);
        assert_eq!(ImuModel::from_name(""), None);
    }

    /// The numbers of the datasheets, worked out by hand in SI units.
    #[test]
    fn the_noise_is_that_of_the_datasheet() {
        for (model, accel, gyro) in [
            (ImuModel::Lsm6dso, 7.845e-4, 6.632e-5),
            (ImuModel::Icm42688p, 6.865e-4, 4.887e-5),
            (ImuModel::Bmi088, 1.716e-3, 2.443e-4),
            (ImuModel::Adis16495, 1.667e-4, 3.840e-5),
        ] {
            let errors = model.errors();
            assert!((errors.accel_noise.si() / accel - 1.0).abs() < 1e-3, "{model:?}");
            assert!((errors.gyro_noise.si() / gyro - 1.0).abs() < 1e-3, "{model:?}");
            assert_eq!(errors.accel_turn_on, Acceleration::default());
        }
        let tactical = ImuModel::Adis16495.uncalibrated();
        assert!((tactical.accel_turn_on.value - 9.806_65e-3).abs() < 1e-12);
        assert!((tactical.gyro_turn_on.value - 0.07_f64.to_radians()).abs() < 1e-12);
    }

    #[test]
    fn every_sensor_can_be_simulated() {
        for model in ImuModel::ALL {
            let errors = SensorErrors {
                gnss: Some(GnssErrors::zed_f9p_rtk()),
                baro: Some(BaroErrors::bmp388()),
                mag: Some(MagErrors::rm3100()),
                ..SensorErrors::new(model.uncalibrated())
            };
            assert!(SensorSuite::new(errors, Seed::single(1)).is_ok());
        }
    }
}
