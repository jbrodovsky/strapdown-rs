//! The sensors of a scenario, as `strapdown-physics` simulates them.

use strapdown::uom::si::f64::{Acceleration, AngularVelocity, MagneticFluxDensity, Pressure, Time};
use strapdown::uom::si::{acceleration, angular_velocity, length, magnetic_flux_density, pressure, time};
use strapdown::{AccelBiasWalk, GyroBiasWalk, Micros, NavError, Vec3, standard_atmosphere};
use strapdown_physics::{
    BaroErrors, GnssErrors, GnssGaps, GnssLastingErrors, ImuErrors, MagErrors, Seed, SensorErrors, SensorSuite,
};

use super::physics::{interval, meters, meters_per_second};
use super::{Gaps, GnssLasting, Scenario};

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
        Ok(ImuErrors {
            accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(
                sensors.accel_bias_walk_m_s2_per_sqrt_s,
            ),
            gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(
                sensors.gyro_bias_walk_rad_s_per_sqrt_s,
            ),
            accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(start.accel_bias_m_s2),
            gyro_turn_on: AngularVelocity::new::<angular_velocity::radian_per_second>(start.gyro_bias_rad_s),
            ..sensors.imu.errors().with_vibration(scale)
        })
    }

    fn gnss_errors(&self) -> Result<Option<GnssErrors>, NavError> {
        let Some(gnss) = self.sensors.gnss else {
            return Ok(None);
        };
        let what = "sensors.gnss.interval_s: it must be more than zero, in seconds";
        let interval = self.not_faster_than_the_imu(interval(gnss.interval_s, what)?)?;
        let [forward, right, down] = gnss.lever_arm_m;
        Ok(Some(GnssErrors {
            position_ned: gnss.position_ned_m.map(meters),
            velocity_ned: gnss.velocity_ned_m_s.map(meters_per_second),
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
