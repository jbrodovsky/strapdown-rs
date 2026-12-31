//! The sensors of a scenario, as `strapdown-physics` simulates them.

use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity};
use strapdown::uom::si::{acceleration, angular_velocity, length, magnetic_flux_density, pressure, time};
use strapdown::{AccelBiasWalk, GyroBiasWalk, Micros, NavError, Vec3, standard_atmosphere};
use strapdown_physics::{
    BaroErrors, GnssErrors, GnssGaps, GnssLastingErrors, GnssSky, GnssSystems, ImuErrors, ImuModel, MagErrors, Seed,
    SensorErrors, SensorSuite, Street,
};

use crate::parts::ImuPart;

use super::physics::{degrees, interval, meters, meters_per_second};
use super::{Gaps, GnssLasting, GnssSensor, MOST_RECEIVERS, Scenario, SkySensor, SkySystems};

/// The pressure of the air falls by this times its density with each metre, in m/s^2.
const STANDARD_GRAVITY: f64 = 9.806_65;

/// The bias of a barometer whose accuracy isn't known, in metres.
const BARO_BIAS_M: f64 = 4.0;

/// By how much the pressure falls with each metre at this `height`.
pub(crate) fn pascals_per_meter(height: Length) -> Result<f64, NavError> {
    let density = standard_atmosphere(height)?.density.value;
    Ok(density * STANDARD_GRAVITY)
}

/// `lasting` with its units.
pub(crate) fn lasting_errors(lasting: GnssLasting) -> GnssLastingErrors {
    GnssLastingErrors {
        position_ned: lasting.position_ned_m.map(meters),
        position_time_constant: Time::new::<time::second>(lasting.position_time_constant_s),
        velocity_ned: lasting.velocity_ned_m_s.map(meters_per_second),
        velocity_time_constant: Time::new::<time::second>(lasting.velocity_time_constant_s),
    }
}

/// `gaps` in microseconds.
fn gnss_gaps(gaps: Gaps) -> Result<GnssGaps, NavError> {
    let time = |seconds| {
        Micros::from_seconds(seconds).ok_or(NavError::Invalid {
            what: "sensors.gnss.gaps: each time must be zero or more seconds",
        })
    };
    Ok(GnssGaps {
        first_at: time(gaps.first_at_s)?,
        lasts: time(gaps.lasts_s)?,
        every: time(gaps.every_s)?,
    })
}

fn acceleration(number: f64) -> Acceleration {
    Acceleration::new::<acceleration::meter_per_second_squared>(number)
}

fn rate(number: f64) -> AngularVelocity {
    AngularVelocity::new::<angular_velocity::radian_per_second>(number)
}

/// The errors of `model` with biases at the start. The errors of a grade have them, and those of a part don't: it gets what
/// a phone has.
fn with_usual_biases(imu: ImuPart) -> ImuErrors {
    match imu {
        ImuPart::Model(ImuModel::Typical(grade)) => grade.errors(),
        part => ImuErrors {
            accel_turn_on: acceleration(0.03),
            gyro_turn_on: rate(1e-3),
            ..part.errors()
        },
    }
}

/// `sky` with its units.
fn gnss_sky(sky: SkySensor) -> GnssSky {
    let open = GnssSky::open(match sky.systems {
        SkySystems::Gps => GnssSystems::Gps,
        SkySystems::GpsAndGalileo => GnssSystems::GpsAndGalileo,
        SkySystems::All => GnssSystems::All,
    });
    let seconds = Time::new::<time::second>;
    GnssSky {
        mask: sky.mask_deg.map_or(open.mask, degrees),
        multipath: sky.multipath.unwrap_or(open.multipath),
        multipath_time_constant: sky
            .multipath_time_constant_s
            .map_or(open.multipath_time_constant, seconds),
        ionosphere: sky.ionosphere_m.map_or(open.ionosphere, meters),
        starts_at: sky.starts_at_h.map(Time::new::<time::hour>),
        street: sky.street.map(|street| Street {
            direction: degrees(street.direction_deg),
            width: meters(street.width_m),
            height: meters(street.height_m),
        }),
        ..open
    }
}

/// The noise of the position and of the velocity that a receiver has unless its keys say otherwise.
fn usual_gnss_noise(gnss: &GnssSensor) -> ([Length; 3], [Velocity; 3]) {
    match (gnss.model, gnss.sky) {
        (Some(model), _) => (model.position_ned, model.velocity_ned),
        (None, None) => ([1.5, 1.5, 3.0].map(meters), [0.1, 0.1, 0.2].map(meters_per_second)),
        (None, Some(_)) => ([Length::default(); 3], [Velocity::default(); 3]),
    }
}

impl Scenario {
    /// The time from one sample of the IMU to the next.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the scenario's number can't be used.
    pub fn imu_interval(&self) -> Result<Micros, NavError> {
        let what = "sensors.imu_interval_s: it must be more than zero, in seconds";
        interval(self.sensors.imu_interval_s, what)
    }

    /// How many GNSS receivers its settings ask for, if it has any.
    pub(crate) fn receivers(&self) -> u8 {
        self.sensors.gnss.and_then(|gnss| gnss.receivers).unwrap_or(1)
    }

    /// The sensors on board in the run with this `seed`, just turned on.
    ///
    /// # Errors
    ///
    /// Returns a [`NavError`] if one of their numbers can't be used.
    pub fn sensor_suite(&self, seed: Seed) -> Result<SensorSuite, NavError> {
        let gnss = self.gnss_errors()?;
        let receivers = self.receivers();
        if receivers == 0 || receivers > MOST_RECEIVERS {
            return Err(NavError::Invalid {
                what: "sensors.gnss.receivers: it must be from 1 to 3",
            });
        }
        let errors = SensorErrors {
            gnss,
            more_gnss: [1, 2].map(|others| gnss.filter(|_| receivers > others)),
            gnss_delay: self.gnss_delay()?,
            baro: self.baro_errors()?,
            mag: self.mag_errors()?,
            ..SensorErrors::new(self.imu_errors()?)
        };
        SensorSuite::new(errors, seed)
    }

    /// The `interval` of a sensor. All of them measure at the end of an interval of the IMU, so one that is shorter would be
    /// passed over.
    fn not_faster_than_the_imu(&self, interval: Micros) -> Result<Micros, NavError> {
        if interval < self.imu_interval()? {
            return Err(NavError::Invalid {
                what: "sensors: the `interval_s` of each must be at least the `imu_interval_s`",
            });
        }
        Ok(interval)
    }

    pub(super) fn imu_errors(&self) -> Result<ImuErrors, NavError> {
        let (sensors, start) = (&self.sensors, &self.start);
        let scale = sensors.imu_noise_scale;
        if !(scale.is_finite() && scale > 0.0) {
            return Err(NavError::Invalid {
                what: "sensors.imu_noise_scale: it must be more than zero",
            });
        }
        let errors = sensors.imu.errors().with_vibration(scale);
        let usual = with_usual_biases(sensors.imu);
        Ok(ImuErrors {
            accel_bias_walk: sensors.accel_bias_walk_m_s2_per_sqrt_s.map_or(
                errors.accel_bias_walk,
                AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>,
            ),
            gyro_bias_walk: sensors.gyro_bias_walk_rad_s_per_sqrt_s.map_or(
                errors.gyro_bias_walk,
                GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>,
            ),
            accel_turn_on: start.accel_bias_m_s2.map_or(usual.accel_turn_on, acceleration),
            gyro_turn_on: start.gyro_bias_rad_s.map_or(usual.gyro_turn_on, rate),
            ..errors
        })
    }

    /// How uncertain the biases of the accelerometer and of the gyroscope are at the start.
    pub(super) fn bias_deviations(&self) -> (Acceleration, AngularVelocity) {
        let told = with_usual_biases(self.sensors.imu).filter_noise();
        (
            self.start.accel_bias_m_s2.map_or(told.accel_bias, acceleration),
            self.start.gyro_bias_rad_s.map_or(told.gyro_bias, rate),
        )
    }

    pub(super) fn gnss_errors(&self) -> Result<Option<GnssErrors>, NavError> {
        let Some(gnss) = self.sensors.gnss else {
            return Ok(None);
        };
        if gnss.model.is_some() && gnss.sky.is_some() {
            return Err(NavError::Invalid {
                what: "sensors.gnss: `model` and `sky` both say how large the errors are, so keep only one of them",
            });
        }
        let what = "sensors.gnss.interval_s: it must be more than zero, in seconds";
        let interval = match (gnss.interval_s, gnss.model) {
            (None, Some(model)) => model.interval,
            (seconds, _) => interval(seconds.unwrap_or(1.0), what)?,
        };
        let interval = self.not_faster_than_the_imu(interval)?;
        let [forward, right, down] = gnss.lever_arm_m;
        let (position, velocity) = usual_gnss_noise(&gnss);
        Ok(Some(GnssErrors {
            position_ned: gnss.position_ned_m.map_or(position, |sigmas| sigmas.map(meters)),
            velocity_ned: gnss
                .velocity_ned_m_s
                .map_or(velocity, |sigmas| sigmas.map(meters_per_second)),
            sky: gnss.sky.map(gnss_sky),
            interval,
            first_at: interval,
            lever_arm: Vec3::forward_right_down::<length::meter>(forward, right, down),
            lasting: gnss.lasting.map(lasting_errors),
            gaps: gnss.gaps.map(gnss_gaps).transpose()?,
        }))
    }

    fn gnss_delay(&self) -> Result<Micros, NavError> {
        let delay = self.sensors.gnss.map_or(0.0, |gnss| gnss.delay_s);
        Micros::from_seconds(delay).ok_or(NavError::Invalid {
            what: "sensors.gnss.delay_s: it must be zero or more seconds",
        })
    }

    pub(super) fn baro_errors(&self) -> Result<Option<BaroErrors>, NavError> {
        let Some(baro) = self.sensors.baro else {
            return Ok(None);
        };
        let model = baro.model.unwrap_or_else(BaroErrors::bmp388);
        let what = "sensors.baro.interval_s: it must be more than zero, in seconds";
        let interval = baro
            .interval_s
            .map_or(Ok(model.interval), |seconds| interval(seconds, what))?;
        Ok(Some(BaroErrors {
            noise: baro.noise_pa.map_or(model.noise, Pressure::new::<pressure::pascal>),
            bias: Pressure::new::<pressure::pascal>(self.baro_bias_m()? * self.pascals_per_meter()?),
            interval: self.not_faster_than_the_imu(interval)?,
            ..model
        }))
    }

    /// By how much the pressure falls with each metre at the start.
    pub(super) fn pascals_per_meter(&self) -> Result<f64, NavError> {
        pascals_per_meter(meters(self.place.height_m))
    }

    /// The standard deviation of the barometer's bias, in metres.
    pub(super) fn baro_bias_m(&self) -> Result<f64, NavError> {
        if let Some(bias) = self.start.baro_bias_m {
            return Ok(bias);
        }
        let model = self.sensors.baro.and_then(|baro| baro.model);
        match model.map(|model| model.bias.value).filter(|bias| *bias > 0.0) {
            Some(bias) => Ok(bias / self.pascals_per_meter()?),
            None => Ok(BARO_BIAS_M),
        }
    }

    pub(super) fn mag_errors(&self) -> Result<Option<MagErrors>, NavError> {
        let Some(mag) = self.sensors.mag else {
            return Ok(None);
        };
        let model = mag.model.unwrap_or_else(MagErrors::rm3100);
        let what = "sensors.mag.interval_s: it must be more than zero, in seconds";
        let interval = mag
            .interval_s
            .map_or(Ok(model.interval), |seconds| interval(seconds, what))?;
        let microteslas = MagneticFluxDensity::new::<magnetic_flux_density::microtesla>;
        Ok(Some(MagErrors {
            noise: mag.noise_ut.map_or(model.noise, microteslas),
            bias: microteslas(self.start.mag_bias_ut),
            interval: self.not_faster_than_the_imu(interval)?,
            ..model
        }))
    }
}
