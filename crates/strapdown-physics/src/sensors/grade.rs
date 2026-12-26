//! Typical IMUs of each grade, for comparing vehicles and filters without choosing a part.

use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Ratio};
use strapdown::uom::si::{acceleration, angle, angular_velocity, ratio, velocity};
use strapdown::{AccelBiasWalk, AccelNoise, GyroBiasWalk, GyroNoise, units};

use super::ImuErrors;

/// How good an IMU is, in the five classes that the trade uses.
///
/// Each stands for a typical IMU of its class after the calibration that is usual there, on a mount that doesn't shake:
///
/// | | Consumer | Industrial | Tactical | Navigation | Strategic |
/// |---|---|---|---|---|---|
/// | Found in | phones, most drones | robots, survey drones | missiles, large drones | airliners | submarines |
/// | **Gyroscope** | | | | | |
/// | Angular random walk, °/√h | 0.3 | 0.2 | 0.1 | 0.002 | 0.0005 |
/// | Bias instability, °/h | 10 | 5 | 0.5 | 0.001 | 0.0001 |
/// | Bias at the start, °/h | 720 | 180 | 1 | 0.003 | 0.0003 |
/// | Scale error, ppm | 5 000 | 2 500 | 150 | 5 | 2 |
/// | Misalignment, mrad | 5 | 1.7 | 0.2\* | 0.01\* | 0.002\* |
/// | Added by 1 g, °/h | 360\* | 54 | 1\* | 0 | 0 |
/// | **Accelerometer** | | | | | |
/// | Velocity random walk, m/s/√h | 0.06 | 0.04 | 0.03 | 0.005\* | 0.001\* |
/// | Bias instability, µg | 60\* | 30 | 20 | 5\* | 0.1\* |
/// | Bias at the start, µg | 5 000\* | 3 000 | 1 000 | 25 | 1 |
/// | Scale error, ppm | 3 000\* | 1 000 | 300 | 100 | 1\* |
/// | Misalignment, mrad | 3\* | 1.7 | 0.2\* | 0.01\* | 0.002\* |
///
/// All but the noise and the instability are standard deviations.
///
/// **The grades have no standard**, and authors draw the lines in different places. Sources also differ by a factor of ten within a
/// grade. The numbers marked with \* are our own choice, because we found no source for them. The others are of the size of these:
///
/// - Consumer: the datasheets of TDK's ICM-20602, ICM-20689 and ICM-42688-P. Their offsets of 1 °/s and more are before any
///   calibration. What is left here is a guess at what the temperature does after one. They give the scales a tolerance of 0.5 to 2 %.
/// - Industrial: the datasheet of Analog Devices' ADIS16470, rev. A. Its angular random walk is 0.34 °/√h.
/// - Tactical: `NovAtel`'s tables for the HG1700, LN-200, STIM300 and HG4930. Their angular random walks are 0.06 to 0.15 °/√h
///   for a bias of 1 °/h or an instability of 0.3 to 0.45 °/h.
/// - Navigation: Honeywell's HG9900, whose bounds are 0.003 °/h, 0.002 °/√h, 25 µg, 5 ppm and 100 ppm.
/// - Strategic: Emcore's CIRUS-A for the gyroscope (0.0001 °/h, 0.0005 °/√h, 2 ppm), and table 1 of Barbour, *Inertial Navigation
///   Sensors* (NATO RTO-EN-SET-116, 2011) for the 1 µg.
///
/// Hardly any source has a random walk of the bias. Here, it is the bias instability divided by the root of 1000 s, in every grade. So
/// the Allan deviation begins to rise after about an hour.
///
/// The limits are 16 g and 2000 °/s for a consumer IMU, 40 g and 2000 °/s for an industrial one, and 40 g and 1000 °/s for all others.
/// **Real ones of the best grades may measure less**, such as 45 °/s. The limits here let the same flight be flown with every grade.
///
/// # Examples
///
/// ```
/// use strapdown_physics::{ImuGrade, ImuModel};
///
/// let tactical = ImuGrade::Tactical.errors();
/// assert_eq!(ImuModel::from_name("tactical").map(ImuModel::errors), Some(tactical));
/// assert!(tactical.gyro_noise < ImuGrade::Consumer.errors().gyro_noise);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImuGrade {
    /// As in phones and in most drones: without any other sensor, an INS is off by more than a kilometre after a minute.
    Consumer,
    /// Calibrated at the factory over the temperature.
    Industrial,
    /// The best that MEMS do, and the smaller fibre-optic gyroscopes.
    Tactical,
    /// It finds north by the turning of the Earth, and an INS drifts by less than a nautical mile an hour with it.
    Navigation,
    /// The best there is.
    Strategic,
}

/// The numbers of a grade, in the units of the table.
struct Typical {
    gyro_walk_deg_per_root_h: f64,
    gyro_instability_deg_h: f64,
    gyro_start_deg_h: f64,
    gyro_scale_ppm: f64,
    gyro_misalignment_mrad: f64,
    gyro_deg_h_per_g: f64,
    gyro_limit_deg_s: f64,
    accel_walk_m_s_per_root_h: f64,
    accel_instability_ug: f64,
    accel_start_ug: f64,
    accel_scale_ppm: f64,
    accel_misalignment_mrad: f64,
    accel_limit_g: f64,
}

const CONSUMER: Typical = Typical {
    gyro_walk_deg_per_root_h: 0.3,
    gyro_instability_deg_h: 10.0,
    gyro_start_deg_h: 720.0,
    gyro_scale_ppm: 5000.0,
    gyro_misalignment_mrad: 5.0,
    gyro_deg_h_per_g: 360.0,
    gyro_limit_deg_s: 2000.0,
    accel_walk_m_s_per_root_h: 0.06,
    accel_instability_ug: 60.0,
    accel_start_ug: 5000.0,
    accel_scale_ppm: 3000.0,
    accel_misalignment_mrad: 3.0,
    accel_limit_g: 16.0,
};

const INDUSTRIAL: Typical = Typical {
    gyro_walk_deg_per_root_h: 0.2,
    gyro_instability_deg_h: 5.0,
    gyro_start_deg_h: 180.0,
    gyro_scale_ppm: 2500.0,
    gyro_misalignment_mrad: 1.7,
    gyro_deg_h_per_g: 54.0,
    gyro_limit_deg_s: 2000.0,
    accel_walk_m_s_per_root_h: 0.04,
    accel_instability_ug: 30.0,
    accel_start_ug: 3000.0,
    accel_scale_ppm: 1000.0,
    accel_misalignment_mrad: 1.7,
    accel_limit_g: 40.0,
};

const TACTICAL: Typical = Typical {
    gyro_walk_deg_per_root_h: 0.1,
    gyro_instability_deg_h: 0.5,
    gyro_start_deg_h: 1.0,
    gyro_scale_ppm: 150.0,
    gyro_misalignment_mrad: 0.2,
    gyro_deg_h_per_g: 1.0,
    gyro_limit_deg_s: 1000.0,
    accel_walk_m_s_per_root_h: 0.03,
    accel_instability_ug: 20.0,
    accel_start_ug: 1000.0,
    accel_scale_ppm: 300.0,
    accel_misalignment_mrad: 0.2,
    accel_limit_g: 40.0,
};

const NAVIGATION: Typical = Typical {
    gyro_walk_deg_per_root_h: 0.002,
    gyro_instability_deg_h: 0.001,
    gyro_start_deg_h: 0.003,
    gyro_scale_ppm: 5.0,
    gyro_misalignment_mrad: 0.01,
    gyro_deg_h_per_g: 0.0,
    gyro_limit_deg_s: 1000.0,
    accel_walk_m_s_per_root_h: 0.005,
    accel_instability_ug: 5.0,
    accel_start_ug: 25.0,
    accel_scale_ppm: 100.0,
    accel_misalignment_mrad: 0.01,
    accel_limit_g: 40.0,
};

const STRATEGIC: Typical = Typical {
    gyro_walk_deg_per_root_h: 0.0005,
    gyro_instability_deg_h: 0.0001,
    gyro_start_deg_h: 0.0003,
    gyro_scale_ppm: 2.0,
    gyro_misalignment_mrad: 0.002,
    gyro_deg_h_per_g: 0.0,
    gyro_limit_deg_s: 1000.0,
    accel_walk_m_s_per_root_h: 0.001,
    accel_instability_ug: 0.1,
    accel_start_ug: 1.0,
    accel_scale_ppm: 1.0,
    accel_misalignment_mrad: 0.002,
    accel_limit_g: 40.0,
};

/// The time over which a bias walks by its instability, in seconds.
const WALK_TIME: f64 = 1000.0;

impl ImuGrade {
    /// Every grade, from the worst to the best.
    pub const ALL: [Self; 5] = [
        Self::Consumer,
        Self::Industrial,
        Self::Tactical,
        Self::Navigation,
        Self::Strategic,
    ];

    /// Its name in a config file.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Consumer => "consumer",
            Self::Industrial => "industrial",
            Self::Tactical => "tactical",
            Self::Navigation => "navigation",
            Self::Strategic => "strategic",
        }
    }

    const fn typical(self) -> &'static Typical {
        match self {
            Self::Consumer => &CONSUMER,
            Self::Industrial => &INDUSTRIAL,
            Self::Tactical => &TACTICAL,
            Self::Navigation => &NAVIGATION,
            Self::Strategic => &STRATEGIC,
        }
    }

    /// The errors of a typical IMU of this grade, as the [table](Self) has them.
    pub fn errors(self) -> ImuErrors {
        let typical = self.typical();
        let micro_g = Acceleration::new::<units::micro_standard_gravity>;
        let degrees_per_hour = AngularVelocity::new::<units::degree_per_hour>;
        let ppm = Ratio::new::<ratio::part_per_million>;
        let milliradians = |number: f64| Angle::new::<angle::radian>(number * 1e-3);
        let accel_instability = micro_g(typical.accel_instability_ug);
        let gyro_instability = degrees_per_hour(typical.gyro_instability_deg_h);
        let walk_time = libm::sqrt(WALK_TIME);
        ImuErrors {
            accel_noise: AccelNoise::per_root_hour::<velocity::meter_per_second>(typical.accel_walk_m_s_per_root_h),
            gyro_noise: GyroNoise::per_root_hour::<angle::degree>(typical.gyro_walk_deg_per_root_h),
            accel_bias_walk: AccelBiasWalk::from_si(accel_instability.value / walk_time),
            gyro_bias_walk: GyroBiasWalk::from_si(gyro_instability.value / walk_time),
            accel_turn_on: micro_g(typical.accel_start_ug),
            gyro_turn_on: degrees_per_hour(typical.gyro_start_deg_h),
            accel_bias_instability: accel_instability,
            gyro_bias_instability: gyro_instability,
            accel_scale: ppm(typical.accel_scale_ppm),
            gyro_scale: ppm(typical.gyro_scale_ppm),
            accel_misalignment: milliradians(typical.accel_misalignment_mrad),
            gyro_misalignment: milliradians(typical.gyro_misalignment_mrad),
            gyro_per_g: degrees_per_hour(typical.gyro_deg_h_per_g),
            accel_limit: Acceleration::new::<acceleration::standard_gravity>(typical.accel_limit_g),
            gyro_limit: AngularVelocity::new::<angular_velocity::degree_per_second>(typical.gyro_limit_deg_s),
            ..ImuErrors::perfect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ImuErrors, ImuGrade};

    /// What makes one IMU better than another, in SI units.
    fn numbers(errors: &ImuErrors) -> [f64; 12] {
        [
            errors.gyro_noise.si(),
            errors.gyro_bias_instability.value,
            errors.gyro_bias_walk.si(),
            errors.gyro_turn_on.value,
            errors.gyro_scale.value,
            errors.gyro_misalignment.value,
            errors.accel_noise.si(),
            errors.accel_bias_instability.value,
            errors.accel_bias_walk.si(),
            errors.accel_turn_on.value,
            errors.accel_scale.value,
            errors.accel_misalignment.value,
        ]
    }

    #[test]
    fn each_grade_is_better_than_the_one_before_in_every_number() {
        for pair in ImuGrade::ALL.windows(2) {
            let [worse, better] = [pair[0], pair[1]].map(|grade| numbers(&grade.errors()));
            for (index, (worse, better)) in worse.iter().zip(&better).enumerate() {
                assert!(better < worse, "{pair:?}, number {index}");
            }
        }
    }

    /// Two of the numbers of the table, worked out by hand in SI units.
    #[test]
    fn the_units_are_right() {
        let consumer = ImuGrade::Consumer.errors();
        assert!((consumer.gyro_noise.si() - 8.7266e-5).abs() < 1e-8);
        assert!((consumer.accel_bias_instability.value - 5.8840e-4).abs() < 1e-8);
        assert!((consumer.gyro_turn_on.value - 0.2_f64.to_radians()).abs() < 1e-12);
    }
}
