//! What several filters know in common, told to each of them as less.

use crate::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, BaroSample, CalibrationSigmas, Covariance, FixVelocity, GnssFix,
    GyroBiasWalk, GyroNoise, InsConfig, InsNoise, MagBiasWalk, NavError, Ned, Quantity, Reading, SensorSample,
    StartSigmas, WindWalk,
};

/// How many times the standard deviation is that each of `locals` filters is told.
fn factor(locals: u8) -> f64 {
    libm::sqrt(f64::from(locals.max(1)))
}

impl StartSigmas {
    /// The deviations to start each of this many filters of a [`FederatedIns`](crate::FederatedIns) with, if these are
    /// those of the start that all of them have in common: larger by the root of `locals`.
    #[must_use]
    pub fn shared_among(&self, locals: u8) -> Self {
        let factor = factor(locals);
        Self {
            position: self.position * factor,
            velocity: self.velocity * factor,
            tilt: self.tilt * factor,
            heading: self.heading * factor,
            accel_bias: self.accel_bias * factor,
            gyro_bias: self.gyro_bias * factor,
            baro_bias: self.baro_bias * factor,
            mag_bias: self.mag_bias * factor,
        }
    }
}

impl CalibrationSigmas {
    /// The same for the calibration of the IMU: see [`StartSigmas::shared_among`].
    #[must_use]
    pub fn shared_among(&self, locals: u8) -> Self {
        let factor = factor(locals);
        Self {
            accel_scale: self.accel_scale * factor,
            accel_misalignment: self.accel_misalignment * factor,
            gyro_scale: self.gyro_scale * factor,
            gyro_misalignment: self.gyro_misalignment * factor,
        }
    }
}

impl InsNoise {
    /// The noise to tell each of this many filters of a [`FederatedIns`](crate::FederatedIns), if all of them go by the
    /// IMU that has this one: larger by the root of `locals`.
    ///
    /// The [`blocks`](Self::blocks) stay as they are, because each is about a sensor that one filter has for itself.
    #[must_use]
    pub fn shared_among(&self, locals: u8) -> Self {
        let factor = factor(locals);
        Self {
            accel: AccelNoise::from_si(self.accel.si() * factor),
            gyro: GyroNoise::from_si(self.gyro.si() * factor),
            accel_bias: AccelBiasWalk::from_si(self.accel_bias.si() * factor),
            gyro_bias: GyroBiasWalk::from_si(self.gyro_bias.si() * factor),
            baro_bias: BaroBiasWalk::from_si(self.baro_bias.si() * factor),
            mag_bias: MagBiasWalk::from_si(self.mag_bias.si() * factor),
            wind: WindWalk::from_si(self.wind.si() * factor),
            blocks: self.blocks,
        }
    }
}

impl InsConfig {
    /// The settings for each of this many filters of a [`FederatedIns`](crate::FederatedIns), if these are those of a
    /// filter that is alone. The [noise](InsNoise::shared_among) and whatever else the filters assume in common are larger
    /// by the root of `locals`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the settings [look for a standstill](Self::standstill). Each filter would find the
    /// same one in the same IMU data, and it would count as often as there are filters.
    pub fn shared_among(&self, locals: u8) -> Result<Self, NavError> {
        if self.standstill.is_some() {
            return Err(NavError::Invalid {
                what: "standstill in the settings of a federated ins",
            });
        }
        let factor = factor(locals);
        Ok(Self {
            noise: self.noise.shared_among(locals),
            unmodeled_magnetic_field: self.unmodeled_magnetic_field * factor,
            unaided_acceleration: self.unaided_acceleration.map(|acceleration| acceleration * factor),
            sideslip: self.sideslip.map(|angle| angle * factor),
            ..*self
        })
    }
}

/// The sample as each of this many filters gets it: with standard deviations that are larger by the root of `locals`.
pub(super) fn sample_shared_among(sample: &SensorSample, locals: u8) -> SensorSample {
    let factor = factor(locals);
    let mut shared = *sample;
    match &mut shared {
        // Nobody here knows which numbers of a custom sample are deviations.
        SensorSample::Imu(_) | SensorSample::SpareImu(_) | SensorSample::ImuGap { .. } | SensorSample::Custom(_) => {}
        SensorSample::Gnss(fix) => share_fix(fix, factor),
        SensorSample::Baro(BaroSample { sigma, .. }) => *sigma *= factor,
        SensorSample::Mag(sample) => sample.sigma *= factor,
        SensorSample::Airspeed(sample) => sample.sigma *= factor,
        SensorSample::Range(sample) => sample.sigma *= factor,
        SensorSample::Position(fix) => fix.covariance = larger(&fix.covariance, factor),
        SensorSample::Velocity(fix) => fix.covariance = larger(&fix.covariance, factor),
        SensorSample::Odometry(sample) => {
            share_readings([&mut sample.forward, &mut sample.right], factor);
            if let Some(Reading { sigma, .. }) = &mut sample.turn_rate {
                *sigma *= factor;
            }
        }
        SensorSample::WaterSpeed(sample) => share_readings([&mut sample.forward, &mut sample.right], factor),
        SensorSample::Heading(fix) => fix.sigma *= factor,
    }
    shared
}

fn share_fix(fix: &mut GnssFix, factor: f64) {
    fix.position_covariance = larger(&fix.position_covariance, factor);
    match &mut fix.velocity {
        FixVelocity::None => {}
        FixVelocity::Ground { covariance, .. } => *covariance = larger(covariance, factor),
        FixVelocity::Full { covariance, .. } => *covariance = larger(covariance, factor),
    }
}

fn share_readings(readings: [&mut Option<Reading<uom::si::f64::Velocity>>; 2], factor: f64) {
    for reading in readings.into_iter().flatten() {
        reading.sigma *= factor;
    }
}

/// The covariance of deviations that are `factor` times as large.
fn larger<Q: Quantity, const D: usize>(covariance: &Covariance<Ned, Q, D>, factor: f64) -> Covariance<Ned, Q, D> {
    Covariance::from_si(covariance.si() * (factor * factor))
}
