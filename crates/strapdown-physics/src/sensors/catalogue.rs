//! Sensors that can be bought, with the numbers of their datasheets.
//!
//! **A number that isn't in the datasheet isn't here either.** Above all, that is how the bias of a cheap IMU moves while it
//! runs. It has to be measured on a recording at rest, and the walks and the instabilities are 0 until you set them.
//!
//! All numbers are typical ones at room temperature, for a sensor on a board that doesn't shake.

use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Ratio, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, ratio, time, velocity,
};
use strapdown::{AccelNoise, GyroNoise, Micros, Vec3, units};

use super::{BaroErrors, GnssErrors, ImuErrors, ImuFilterNoise, ImuGrade, MagErrors};

/// An IMU that can be bought, or a [typical one](Self::Typical) of a grade.
///
/// | Model | Grade | Where it is found | Accelerometer | Gyroscope |
/// |---|---|---|---|---|
/// | [`Lsm6dso`](Self::Lsm6dso) | consumer | phones and watches | 80 µg/√Hz | 3.8 mdps/√Hz |
/// | [`Icm20602`](Self::Icm20602) | consumer | autopilots | 100 µg/√Hz | 4 mdps/√Hz |
/// | [`Icm20649`](Self::Icm20649) | consumer | autopilots, for its range | 285 µg/√Hz | 17.5 mdps/√Hz |
/// | [`Icm20689`](Self::Icm20689) | consumer | autopilots | 150 µg/√Hz | 6 mdps/√Hz |
/// | [`Icm42688p`](Self::Icm42688p) | consumer | autopilots | 70 µg/√Hz | 2.8 mdps/√Hz |
/// | [`Bmi055`](Self::Bmi055) | consumer | autopilots | 150 µg/√Hz | 14 mdps/√Hz |
/// | [`Bmi088`](Self::Bmi088) | consumer | autopilots, for its resistance to vibration | 175 µg/√Hz | 14 mdps/√Hz |
/// | [`Adis16448`](Self::Adis16448) | industrial | robots and autopilots | 187 µg/√Hz | 11 mdps/√Hz |
/// | [`Adis16470`](Self::Adis16470) | industrial | autopilots | 63 µg/√Hz | 5.7 mdps/√Hz |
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
    /// stable to 3.2 µg and 1.6 °/h.
    Adis16495,
    /// TDK InvenSense ICM-20602, at ±16 g and ±2000 °/s.
    ///
    /// TDK DS-000176 rev. 1.1 (June 2018), tables 1 and 2, at 10 Hz and 25 °C: 100 µg/√Hz and 4 mdps/√Hz. The offsets are ±40 mg on a
    /// board and ±1 °/s, the scales are good to 1 %, and the cross-axis sensitivity is ±1 %.
    Icm20602,
    /// TDK InvenSense ICM-20649, at ±30 g and ±4000 °/s.
    ///
    /// TDK DS-000192 rev. 1.0 (December 2016), tables 1 and 2, at 10 Hz and 25 °C: 285 µg/√Hz and 17.5 mdps/√Hz. The offsets are ±65 mg and
    /// ±5 °/s, the scales are good to 0.5 %, and the cross-axis sensitivity is ±2 %.
    Icm20649,
    /// TDK InvenSense ICM-20689, at ±16 g and ±2000 °/s.
    ///
    /// TDK DS-000143 rev. 1.1 (2021), tables 1 and 2, at 25 °C: 150 µg/√Hz and 6 mdps/√Hz. The offsets are ±20 mg and ±5 °/s, the
    /// scales are good to 2 %, and the cross-axis sensitivity is ±2 %.
    Icm20689,
    /// Bosch BMI055, at ±16 g and ±2000 °/s.
    ///
    /// Bosch's product flyer BST-BMI055-FL000-02 (September 2012): 150 µg/√Hz and 14 mdps/√Hz, with offsets of ±70 mg and ±1 °/s.
    Bmi055,
    /// Analog Devices ADIS16448, at ±18 g and ±1000 °/s.
    ///
    /// Analog Devices, ADIS16448 data sheet rev. H, table 1: random walks of 0.11 m/s/√h and 0.66 °/√h, and biases that are
    /// stable to 0.25 mg and 14.5 °/h in a run. They repeat to 20 mg and 0.5 °/s, and the scales to 1 %. The axes are out of line by 0.2° in
    /// the accelerometer and by 0.05° in the gyroscope, to which 1 g adds 0.015 °/s.
    Adis16448,
    /// Analog Devices ADIS16470, at ±40 g and ±2000 °/s.
    ///
    /// Analog Devices, ADIS16470 data sheet rev. A, table 1, at 25 °C: random walks of 0.037 m/s/√h and 0.34 °/√h, and biases that are
    /// stable to 13 µg and 8 °/h in a run. Over the temperature, they change by 4 mg and 0.2 °/s, and the scales by 0.1 % and 0.25 %. The axes
    /// are out of line by 0.1°, and 1 g adds 0.015 °/s.
    Adis16470,
    /// A typical IMU of a grade. In a config file, its name is that of the [grade](ImuGrade::name).
    Typical(ImuGrade),
}

/// What a datasheet says of an IMU, in its own units. The tolerances are taken as standard deviations. What it doesn't say is zero.
#[derive(Default)]
struct Datasheet {
    accel: SensorSheet,
    gyro: SensorSheet,
    /// What 1 g adds to the rate, in °/s.
    gyro_dps_per_g: f64,
}

/// The numbers of one of the two sensors. The first five are in µg/√Hz, g, µg, mg for an accelerometer, and in mdps/√Hz, °/s, °/h, °/s
/// for a gyroscope.
#[derive(Default)]
struct SensorSheet {
    noise: f64,
    limit: f64,
    instability: f64,
    offset: f64,
    scale_percent: f64,
    /// How far an axis leans towards another, in percent, as a cross-axis sensitivity is given.
    cross_axis_percent: f64,
}

/// A density in m/s^2 or °/s per root hertz, times 1000, of a random walk per root hour.
const fn per_root_hour(walk: f64) -> f64 {
    walk / 60.0 * 1e3
}

/// A velocity random walk in m/s per root hour, as a density in µg per root hertz.
const fn accel_walk(walk: f64) -> f64 {
    per_root_hour(walk) * 1e3 / 9.806_65
}

/// An angle in degrees, as the percentage by which an axis then leans towards another.
const fn degrees_in_percent(degrees: f64) -> f64 {
    degrees.to_radians() * 100.0
}

impl ImuModel {
    /// Every model that is here.
    pub const ALL: [Self; 15] = [
        Self::Lsm6dso,
        Self::Icm20602,
        Self::Icm20649,
        Self::Icm20689,
        Self::Icm42688p,
        Self::Bmi055,
        Self::Bmi088,
        Self::Adis16448,
        Self::Adis16470,
        Self::Adis16495,
        Self::Typical(ImuGrade::Consumer),
        Self::Typical(ImuGrade::Industrial),
        Self::Typical(ImuGrade::Tactical),
        Self::Typical(ImuGrade::Navigation),
        Self::Typical(ImuGrade::Strategic),
    ];

    /// The name of the model in a config file: its part number in small letters, without dashes, or the name of its grade.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lsm6dso => "lsm6dso",
            Self::Icm20602 => "icm20602",
            Self::Icm20649 => "icm20649",
            Self::Icm20689 => "icm20689",
            Self::Icm42688p => "icm42688p",
            Self::Bmi055 => "bmi055",
            Self::Bmi088 => "bmi088",
            Self::Adis16448 => "adis16448",
            Self::Adis16470 => "adis16470",
            Self::Adis16495 => "adis16495",
            Self::Typical(grade) => grade.name(),
        }
    }

    /// The model with this [name](Self::name), or `None` if there is none.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|model| model.name() == name)
    }

    /// The grade that it belongs to.
    pub const fn grade(self) -> ImuGrade {
        match self {
            Self::Adis16448 | Self::Adis16470 => ImuGrade::Industrial,
            Self::Adis16495 => ImuGrade::Tactical,
            Self::Typical(grade) => grade,
            _ => ImuGrade::Consumer,
        }
    }

    /// Its noise, its range and how its bias wanders in a run, as after a perfect calibration.
    ///
    /// For a [typical](Self::Typical) IMU, these are the [errors of its grade](ImuGrade::errors), which have what a usual
    /// calibration leaves, too.
    pub fn errors(self) -> ImuErrors {
        if let Self::Typical(grade) = self {
            return grade.errors();
        }
        let sheet = self.datasheet();
        ImuErrors {
            accel_noise: AccelNoise::per_root_hertz::<acceleration::standard_gravity>(sheet.accel.noise * 1e-6),
            gyro_noise: GyroNoise::per_root_hertz::<angular_velocity::degree_per_second>(sheet.gyro.noise * 1e-3),
            accel_limit: Acceleration::new::<acceleration::standard_gravity>(sheet.accel.limit),
            gyro_limit: AngularVelocity::new::<angular_velocity::degree_per_second>(sheet.gyro.limit),
            accel_bias_instability: Acceleration::new::<units::micro_standard_gravity>(sheet.accel.instability),
            gyro_bias_instability: AngularVelocity::new::<units::degree_per_hour>(sheet.gyro.instability),
            ..ImuErrors::perfect()
        }
    }

    /// [`errors`](Self::errors), and offsets, scale errors and misalignments as large as the tolerances in the datasheet, which are
    /// taken as standard deviations. That is the sensor as it comes from the shop. A [typical](Self::Typical) one has no
    /// datasheet, and stays as it is.
    ///
    /// A filter has to be told of them: they are far more than the biases that a calibration leaves.
    pub fn uncalibrated(self) -> ImuErrors {
        if let Self::Typical(grade) = self {
            return grade.errors();
        }
        let Datasheet {
            accel,
            gyro,
            gyro_dps_per_g,
        } = self.datasheet();
        let percent = Ratio::new::<ratio::percent>;
        let lean = |percent: f64| Angle::new::<angle::radian>(percent * 1e-2);
        let rate = AngularVelocity::new::<angular_velocity::degree_per_second>;
        ImuErrors {
            accel_turn_on: Acceleration::new::<acceleration::standard_gravity>(accel.offset * 1e-3),
            gyro_turn_on: rate(gyro.offset),
            accel_scale: percent(accel.scale_percent),
            gyro_scale: percent(gyro.scale_percent),
            accel_misalignment: lean(accel.cross_axis_percent),
            gyro_misalignment: lean(gyro.cross_axis_percent),
            gyro_per_g: rate(gyro_dps_per_g),
            ..self.errors()
        }
    }

    /// What a filter should be told of this IMU after a usual calibration, on a mount that doesn't shake.
    ///
    /// The noise is that of the part. The walks are too, if its datasheet says how stable the bias is in a run. Otherwise they are those of its
    /// [grade](Self::grade), and so are the biases at the start, because no datasheet knows what a calibration leaves.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown_physics::{ImuGrade, ImuModel};
    ///
    /// let part = ImuModel::Icm20602.filter_noise();
    /// let grade = ImuGrade::Consumer.errors().filter_noise();
    /// assert_eq!(part.gyro, ImuModel::Icm20602.errors().gyro_noise);
    /// assert_eq!(part.gyro_bias_walk, grade.gyro_bias_walk);
    /// ```
    pub fn filter_noise(self) -> ImuFilterNoise {
        self.errors().filter_noise().completed_by(self.grade())
    }

    /// The numbers of the datasheet that the documentation of the part names.
    fn datasheet(self) -> Datasheet {
        match self {
            Self::Lsm6dso => consumer([80.0, 8.0, 20.0], [3.8, 2000.0, 1.0], [0.0; 2]),
            Self::Icm20602 => consumer([100.0, 16.0, 40.0], [4.0, 2000.0, 1.0], [1.0, 1.0]),
            Self::Icm20649 => consumer([285.0, 30.0, 65.0], [17.5, 4000.0, 5.0], [0.5, 2.0]),
            Self::Icm20689 => consumer([150.0, 16.0, 20.0], [6.0, 2000.0, 5.0], [2.0, 2.0]),
            Self::Icm42688p => consumer([70.0, 16.0, 20.0], [2.8, 2000.0, 0.5], [0.0; 2]),
            Self::Bmi055 => consumer([150.0, 16.0, 70.0], [14.0, 2000.0, 1.0], [0.0; 2]),
            Self::Bmi088 => consumer([175.0, 24.0, 20.0], [14.0, 2000.0, 1.0], [0.0; 2]),
            Self::Adis16448 => adis16448(),
            Self::Adis16470 => adis16470(),
            Self::Adis16495 => adis16495(),
            // It has no datasheet, and no caller asks for one.
            Self::Typical(_) => Datasheet::default(),
        }
    }
}

impl ImuFilterNoise {
    /// This noise of a part, with what its datasheet doesn't say taken from the `grade` that it belongs to.
    ///
    /// The noise stays that of the part. So do the walks, if there is one of the gyroscope. The rest is that of the grade, because no
    /// datasheet knows what a calibration leaves.
    #[must_use]
    pub fn completed_by(self, grade: ImuGrade) -> Self {
        let grade = grade.errors().filter_noise();
        let is_known = self.gyro_bias_walk.si() > 0.0;
        let walks = if is_known { self } else { grade };
        Self {
            accel: self.accel,
            gyro: self.gyro,
            accel_bias_walk: walks.accel_bias_walk,
            gyro_bias_walk: walks.gyro_bias_walk,
            ..grade
        }
    }
}

/// The noise, the limit and the offset of the accelerometer and of the gyroscope, and then the tolerance of the scale and
/// the cross-axis sensitivity of both, in percent.
fn consumer(accel: [f64; 3], gyro: [f64; 3], [scale_percent, cross_axis_percent]: [f64; 2]) -> Datasheet {
    let sensor = |[noise, limit, offset]: [f64; 3]| SensorSheet {
        noise,
        limit,
        offset,
        scale_percent,
        cross_axis_percent,
        instability: 0.0,
    };
    Datasheet {
        accel: sensor(accel),
        gyro: sensor(gyro),
        gyro_dps_per_g: 0.0,
    }
}

const fn adis16448() -> Datasheet {
    Datasheet {
        accel: SensorSheet {
            noise: accel_walk(0.11),
            limit: 18.0,
            instability: 250.0,
            offset: 20.0,
            scale_percent: 1.0,
            cross_axis_percent: degrees_in_percent(0.2),
        },
        gyro: SensorSheet {
            noise: per_root_hour(0.66),
            limit: 1000.0,
            instability: 14.5,
            offset: 0.5,
            scale_percent: 1.0,
            cross_axis_percent: degrees_in_percent(0.05),
        },
        gyro_dps_per_g: 0.015,
    }
}

const fn adis16470() -> Datasheet {
    Datasheet {
        accel: SensorSheet {
            noise: accel_walk(0.037),
            limit: 40.0,
            instability: 13.0,
            offset: 4.0,
            scale_percent: 0.1,
            cross_axis_percent: degrees_in_percent(0.1),
        },
        gyro: SensorSheet {
            noise: per_root_hour(0.34),
            limit: 2000.0,
            instability: 8.0,
            offset: 0.2,
            scale_percent: 0.25,
            cross_axis_percent: degrees_in_percent(0.1),
        },
        gyro_dps_per_g: 0.015,
    }
}

const fn adis16495() -> Datasheet {
    Datasheet {
        accel: SensorSheet {
            noise: 17.0,
            limit: 8.0,
            instability: 3.2,
            offset: 1.0,
            scale_percent: 0.0,
            cross_axis_percent: 0.0,
        },
        gyro: SensorSheet {
            noise: 2.2,
            limit: 450.0,
            instability: 1.6,
            offset: 0.07,
            scale_percent: 0.0,
            cross_axis_percent: 0.0,
        },
        gyro_dps_per_g: 0.0,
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
            sky: None,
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
            (ImuModel::Icm20602, 9.807e-4, 6.981e-5),
            (ImuModel::Adis16470, 6.167e-4, 9.890e-5),
        ] {
            let errors = model.errors();
            assert!((errors.accel_noise.si() / accel - 1.0).abs() < 1e-3, "{model:?}");
            assert!((errors.gyro_noise.si() / gyro - 1.0).abs() < 1e-3, "{model:?}");
            assert_eq!(errors.accel_turn_on, Acceleration::default());
        }
        assert_eq!(ImuModel::Bmi088.errors(), ImuErrors::bmi088());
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
