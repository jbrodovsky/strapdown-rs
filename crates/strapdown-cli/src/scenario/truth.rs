//! What the errors of simulated sensors really are, for the covariance of the error that an estimator makes.

use std::f64::consts::SQRT_2;

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Angle, Length, MagneticFluxDensity, Ratio, Time, Velocity};
use strapdown::uom::si::{length, magnetic_flux_density};
use strapdown::{
    BaroBiasWalk, BlockNoise, GaussMarkov, InsNoise, MagBiasWalk, MagneticField, NavError, Ned, Vec3, WindWalk,
};
use strapdown_physics::{ImuErrors, ImuFilterNoise, SensorErrors};

use super::Scenario;

/// The errors that simulated sensors have, as far as a covariance can hold them.
#[derive(Clone, Debug)]
pub(crate) struct TrueErrors {
    /// Of the IMU. Its scale errors and its misalignment aren't in the biases.
    pub(crate) imu: ImuFilterNoise,
    /// The deviation of the barometer's bias.
    pub(crate) baro_bias: Length,
    /// The deviation of the magnetometer's bias.
    pub(crate) mag_bias: MagneticFluxDensity,
    /// How the biases and the lasting error of the fixes change.
    pub(crate) noise: InsNoise,
    /// The magnetic field, and the deviation of the magnetometer's noise.
    pub(crate) field: (Vec3<Ned, MagneticField>, f64),
    /// The variances of the position and of the velocity along north, east and down that are new in each fix. `None` if only the receiver
    /// knows them, because they depend on the satellites.
    pub(crate) fix: Option<[Vector3<f64>; 2]>,
    /// The variances of the lasting error of a position along north, east and down.
    pub(crate) lasting: Vector3<f64>,
}

impl TrueErrors {
    /// Whether the IMU has scale errors or a misalignment, or the fixes an error that lasts.
    pub(crate) fn has_more_than_biases(&self) -> bool {
        let calibration = &self.imu.calibration;
        let sizes = [
            calibration.accel_scale.value,
            calibration.gyro_scale.value,
            calibration.accel_misalignment.value,
            calibration.gyro_misalignment.value,
            self.lasting.amax(),
        ];
        sizes.iter().any(|size| *size > 0.0)
    }
}

/// The density of the random walk that does for a short run what a bias of this `deviation` does, if it is forgotten after `time_constant`.
fn walk(deviation: f64, time_constant: Time) -> f64 {
    if time_constant.value > 0.0 {
        deviation * SQRT_2 / time_constant.value.sqrt()
    } else {
        0.0
    }
}

/// What a sensor with a bias adds, in the units of the filter.
struct BiasedSensor {
    /// The deviation of the bias.
    bias: f64,
    time_constant: Time,
}

impl TrueErrors {
    /// The `errors` of the sensors on board, whose barometer reads `pascals_per_meter` less for each metre of height. The magnetic field is
    /// `field`.
    pub(crate) fn new(errors: &SensorErrors, pascals_per_meter: f64, field: Vec3<Ned, MagneticField>) -> Self {
        let imu = errors.imu;
        let calibration = imu.filter_noise().calibration;
        let without_calibration = ImuErrors {
            accel_scale: Ratio::default(),
            accel_misalignment: Angle::default(),
            ..imu
        };
        let imu = ImuFilterNoise {
            calibration,
            ..without_calibration.filter_noise()
        };
        let (baro, mag, gnss) = (errors.baro, errors.mag, errors.gnss);
        let baro = baro.map(|baro| BiasedSensor {
            bias: baro.bias.value / pascals_per_meter,
            time_constant: baro.bias_time_constant,
        });
        let baro_bias = baro.as_ref().map_or(0.0, |baro| baro.bias);
        let mag_bias = mag.as_ref().map_or(0.0, |mag| mag.bias.value);
        let lasting = gnss.and_then(|gnss| gnss.lasting);
        let squares = |deviations: [f64; 3]| Vector3::from(deviations.map(|deviation| deviation * deviation));
        Self {
            imu,
            baro_bias: Length::new::<length::meter>(baro_bias),
            mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::tesla>(mag_bias),
            noise: InsNoise {
                accel: imu.accel,
                gyro: imu.gyro,
                accel_bias: imu.accel_bias_walk,
                gyro_bias: imu.gyro_bias_walk,
                baro_bias: BaroBiasWalk::from_si(baro.map_or(0.0, |baro| walk(baro.bias, baro.time_constant))),
                mag_bias: MagBiasWalk::from_si(mag.map_or(0.0, |mag| walk(mag_bias, mag.bias_time_constant))),
                wind: WindWalk::from_si(0.0),
                blocks: BlockNoise {
                    // The deviations differ along the axes, so they come in later.
                    gnss_error: GaussMarkov {
                        deviation: Length::new::<length::meter>(1.0),
                        time_constant: lasting.map_or_else(Time::default, |lasting| lasting.position_time_constant),
                    },
                    water_current: GaussMarkov {
                        deviation: Velocity::default(),
                        ..BlockNoise::DEFAULT.water_current
                    },
                },
            },
            field: (field, mag.map_or(0.0, |mag| mag.noise.value)),
            fix: gnss.filter(|gnss| gnss.sky.is_none()).map(|gnss| {
                [
                    squares(gnss.position_ned.map(|deviation| deviation.value)),
                    squares(gnss.velocity_ned.map(|deviation| deviation.value)),
                ]
            }),
            lasting: lasting.map_or_else(Vector3::zeros, |lasting| {
                squares(lasting.position_ned.map(|deviation| deviation.value))
            }),
        }
    }
}

/// What sensors with these `errors` do that a covariance doesn't hold, a line for each.
pub(crate) fn beyond_a_covariance(errors: &SensorErrors) -> Vec<String> {
    let gnss = errors.gnss;
    let has_sky = gnss.is_some_and(|gnss| gnss.sky.is_some());
    let lasting = gnss.and_then(|gnss| gnss.lasting);
    let velocity_lasts = lasting.is_some_and(|lasting| lasting.velocity_ned.iter().any(|sigma| sigma.value > 0.0));
    let lines = [
        (
            has_sky,
            "sensors.gnss.sky: its errors count as new in every fix, and as large as the receiver states, but they last",
        ),
        (
            velocity_lasts,
            "sensors.gnss.lasting: the errors of the velocity are left out",
        ),
        (
            errors.imu.gyro_per_g.value > 0.0,
            "sensors.imu: what the gyroscope feels of acceleration counts as a part of its bias",
        ),
    ];
    let lines = lines.into_iter().filter(|(applies, _)| *applies);
    lines.map(|(_, line)| line.to_owned()).collect()
}

impl Scenario {
    /// The errors of the sensors on board that a covariance knows of.
    pub(crate) fn main_errors(&self) -> Result<SensorErrors, NavError> {
        Ok(SensorErrors {
            gnss: self.gnss_errors()?,
            baro: self.baro_errors()?,
            mag: self.mag_errors()?,
            ..SensorErrors::new(self.imu_errors()?)
        })
    }

    /// The errors of the sensors on board.
    pub(crate) fn true_errors(&self) -> Result<TrueErrors, NavError> {
        Ok(TrueErrors::new(
            &self.main_errors()?,
            self.pascals_per_meter()?,
            self.magnetic_field()?,
        ))
    }
}
