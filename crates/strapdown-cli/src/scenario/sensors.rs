//! The sensors of a scenario, as `strapdown-physics` simulates them.

use strapdown::uom::si::f64::{Acceleration, AngularVelocity, MagneticFluxDensity, Pressure, Time};
use strapdown::uom::si::{acceleration, angular_velocity, length, magnetic_flux_density, pressure, time};
use strapdown::{AccelBiasWalk, GyroBiasWalk, Micros, NavError, Vec3, standard_atmosphere};
use strapdown_physics::{
    BaroErrors, GnssErrors, GnssGaps, GnssLastingErrors, GnssSky, GnssSystems, ImuErrors, ImuModel, MagErrors, Seed,
    SensorErrors, SensorSuite, Street,
};

use super::physics::{degrees, interval, meters, meters_per_second};
use super::{Gaps, GnssLasting, Scenario, SkySensor, SkySystems};

/// The pressure of the air falls by this times its density with each metre, in m/s^2.
const STANDARD_GRAVITY: f64 = 9.806_65;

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
fn with_usual_biases(model: ImuModel) -> ImuErrors {
    match model {
        ImuModel::Typical(grade) => grade.errors(),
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

    /// The sensors on board in the run with this `seed`, just turned on.
    ///
    /// # Errors
    ///
    /// Returns a [`NavError`] if one of their numbers can't be used.
    pub fn sensor_suite(&self, seed: Seed) -> Result<SensorSuite, NavError> {
        let errors = SensorErrors {
            gnss: self.gnss_errors()?,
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

    fn imu_errors(&self) -> Result<ImuErrors, NavError> {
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

    fn gnss_errors(&self) -> Result<Option<GnssErrors>, NavError> {
        let Some(gnss) = self.sensors.gnss else {
            return Ok(None);
        };
        let what = "sensors.gnss.interval_s: it must be more than zero, in seconds";
        let interval = self.not_faster_than_the_imu(interval(gnss.interval_s, what)?)?;
        let [forward, right, down] = gnss.lever_arm_m;
        let (position, velocity) = match gnss.sky {
            None => ([1.5, 1.5, 3.0], [0.1, 0.1, 0.2]),
            Some(_) => ([0.0; 3], [0.0; 3]),
        };
        let position = gnss.position_ned_m.unwrap_or(position);
        let velocity = gnss.velocity_ned_m_s.unwrap_or(velocity);
        Ok(Some(GnssErrors {
            position_ned: position.map(meters),
            velocity_ned: velocity.map(meters_per_second),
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

    fn baro_errors(&self) -> Result<Option<BaroErrors>, NavError> {
        let Some(baro) = self.sensors.baro else {
            return Ok(None);
        };
        let density = standard_atmosphere(meters(self.place.height_m))?.density.value;
        let bias = self.start.baro_bias_m * density * STANDARD_GRAVITY;
        let what = "sensors.baro.interval_s: it must be more than zero, in seconds";
        Ok(Some(BaroErrors {
            noise: Pressure::new::<pressure::pascal>(baro.noise_pa),
            bias: Pressure::new::<pressure::pascal>(bias),
            interval: self.not_faster_than_the_imu(interval(baro.interval_s, what)?)?,
            ..BaroErrors::bmp388()
        }))
    }

    fn mag_errors(&self) -> Result<Option<MagErrors>, NavError> {
        let Some(mag) = self.sensors.mag else {
            return Ok(None);
        };
        let what = "sensors.mag.interval_s: it must be more than zero, in seconds";
        Ok(Some(MagErrors {
            noise: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(mag.noise_ut),
            bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(self.start.mag_bias_ut),
            interval: self.not_faster_than_the_imu(interval(mag.interval_s, what)?)?,
            ..MagErrors::rm3100()
        }))
    }
}
