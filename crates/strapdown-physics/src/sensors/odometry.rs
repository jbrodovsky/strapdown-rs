//! Odometry: wheel encoders, visual odometry or anything else that shows how the vehicle moves along its own axes. Only the
//! result is simulated, and no ticks or images. The encoders of a [`DifferentialRover`](crate::DifferentialRover) count ticks.

use rand_chacha::ChaCha12Rng;
use strapdown::uom::si::angular_velocity::radian_per_second;
use strapdown::uom::si::f64::{AngularVelocity, Velocity};
use strapdown::uom::si::velocity::meter_per_second;
use strapdown::{Micros, NavError, OdometrySample, Reading, SensorSample, SourceId, earth_rate};

use super::suite::{Scheduled, Sensor};
use super::{Truth, check_interval, check_magnitudes, normals};
use crate::Seed;

/// The errors of simulated odometry, and when it measures.
///
/// It reads the velocity relative to the ground along the forward and right axes of the vehicle, and how fast that
/// turns to the right. What it doesn't measure is `None`: a wheel has no turn rate, and a gyroscope of its own nothing
/// else.
///
/// Two of the errors stay the same for a whole run: that of the scale of the speeds and that of the turn rate. Wheels have
/// them if they are a little larger than stated, or further apart. **They aren't in the standard deviations that a sample
/// states**, so a filter has to allow for them.
///
/// [`SensorSuite::new`](super::SensorSuite::new) refuses numbers that are negative or not finite and an interval of zero.
/// A noise of zero gives samples that an estimator refuses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OdometryErrors {
    /// Which sensor its samples say that they are from.
    pub source: SourceId,
    /// The standard deviation of the noise of the speed ahead.
    pub forward: Option<Velocity>,
    /// The standard deviation of the noise of the speed to the right.
    pub right: Option<Velocity>,
    /// The standard deviation of the noise of the turn rate.
    pub turn_rate: Option<AngularVelocity>,
    /// The standard deviation of the scale error of both speeds: 0.01 is one percent.
    pub speed_scale: f64,
    /// The standard deviation of the scale error of the turn rate.
    pub turn_scale: f64,
    /// The time from one sample to the next.
    pub interval: Micros,
    /// The time of the first sample.
    pub first_at: Micros,
    /// How long after it was measured a sample is available.
    pub delay: Micros,
}

impl OdometryErrors {
    fn check(&self) -> Result<(), NavError> {
        check_interval("odometry interval", self.interval)?;
        let speed = |noise: Option<Velocity>| noise.map_or(0.0, |noise| noise.value);
        let numbers = [
            speed(self.forward),
            speed(self.right),
            self.turn_rate.map_or(0.0, |noise| noise.value),
            self.speed_scale,
            self.turn_scale,
        ];
        check_magnitudes("odometry errors", &numbers)
    }
}

/// The odometry as it runs.
#[derive(Clone, Debug)]
pub(super) struct Odometer {
    errors: OdometryErrors,
    rng: ChaCha12Rng,
    /// The factors on the speeds and the turn rate in this run.
    speed_factor: f64,
    turn_factor: f64,
}

impl Odometer {
    /// Odometry that has just been turned on, if its errors can be used.
    pub(super) fn scheduled(errors: OdometryErrors, seed: Seed, stream: u32) -> Result<Scheduled<Self>, NavError> {
        errors.check()?;
        let mut rng = seed.generator(stream);
        let [[speed, turn]] = normals::<2>(&mut rng).data.0;
        Ok(Scheduled {
            sensor: Self {
                errors,
                rng,
                speed_factor: 1.0 + speed * errors.speed_scale,
                turn_factor: 1.0 + turn * errors.turn_scale,
            },
            next: Some(errors.first_at),
            interval: errors.interval,
            delay: errors.delay,
        })
    }
}

impl Sensor for Odometer {
    fn measure(&mut self, _time: Micros, truth: &Truth) -> Option<SensorSample> {
        let to_body = truth.state.attitude.inverse();
        let velocity = *(to_body * truth.state.velocity).si() * self.speed_factor;
        let turn_rate = (truth.state.rate - to_body * earth_rate()).si().z * self.turn_factor;
        // Drawn even for what it doesn't measure, so that leaving one out changes nothing for the others.
        let [noise] = normals::<3>(&mut self.rng).data.0;
        let speed = |value: f64, noise: f64, sigma: Velocity| Reading {
            value: Velocity::new::<meter_per_second>(value) + sigma * noise,
            sigma,
        };
        let errors = &self.errors;
        Some(SensorSample::Odometry(OdometrySample {
            source: errors.source,
            forward: errors.forward.map(|sigma| speed(velocity.x, noise[0], sigma)),
            right: errors.right.map(|sigma| speed(velocity.y, noise[1], sigma)),
            turn_rate: errors.turn_rate.map(|sigma| Reading {
                value: AngularVelocity::new::<radian_per_second>(turn_rate) + sigma * noise[2],
                sigma,
            }),
        }))
    }
}
