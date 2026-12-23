//! The GNSS receiver, which measures the position and the velocity of its antenna.

use rand_chacha::ChaCha12Rng;
use strapdown::nalgebra::{Matrix3, Vector3};
use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::uom::si::{length, velocity};
use strapdown::{
    Body, Covariance, Ecef, FixVelocity, Geodetic, GnssFix, LinearVelocity, Micros, NavError, Position, SensorSample,
    Vec3, earth_rate,
};

use super::suite::{Scheduled, Sensor};
use super::{GNSS_STREAM, Truth, check_interval, check_magnitudes, generator, normals};
use crate::BodyState;

/// The errors of a simulated GNSS receiver, and when and where it measures.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GnssErrors {
    /// The standard deviations of the position noise along north, east and down.
    pub position_ned: [Length; 3],
    /// The standard deviations of the velocity noise along north, east and down.
    pub velocity_ned: [Velocity; 3],
    /// The time from one fix to the next.
    pub interval: Micros,
    /// The time of the first fix.
    pub first_at: Micros,
    /// From the point the navigation state describes to the antenna, along the body axes: forward, right and
    /// down.
    pub lever_arm: Vec3<Body, Position>,
}

impl GnssErrors {
    /// Checks that the interval is not zero and that the numbers can be used.
    fn check(&self) -> Result<(), NavError> {
        check_interval("gnss interval", self.interval)?;
        if !self.lever_arm.si().iter().all(|component| component.is_finite()) {
            return Err(NavError::NonFinite { what: "gnss lever arm" });
        }
        check_magnitudes("gnss position noise", &self.position_deviations())?;
        check_magnitudes("gnss velocity noise", &self.velocity_deviations())
    }

    /// The standard deviations of the position noise, in metres.
    fn position_deviations(&self) -> [f64; 3] {
        self.position_ned.map(|deviation| deviation.value)
    }

    /// The standard deviations of the velocity noise, in m/s.
    fn velocity_deviations(&self) -> [f64; 3] {
        self.velocity_ned.map(|deviation| deviation.value)
    }
}

/// The GNSS receiver as it runs.
#[derive(Clone, Debug)]
pub(super) struct Receiver {
    errors: GnssErrors,
    rng: ChaCha12Rng,
}

impl Receiver {
    /// A receiver that has just been turned on, if its errors can be used. Each of its fixes is available `delay`
    /// after it was measured.
    pub(super) fn scheduled(errors: GnssErrors, delay: Micros, seed: u64) -> Result<Scheduled<Self>, NavError> {
        errors.check()?;
        Ok(Scheduled {
            sensor: Self {
                errors,
                rng: generator(seed, GNSS_STREAM),
            },
            next: Some(errors.first_at),
            interval: errors.interval,
            delay,
        })
    }

    /// The fix of a receiver on a body in this state.
    pub(super) fn fix(&mut self, body: &BodyState) -> GnssFix {
        let lever_arm = self.errors.lever_arm;
        // The antenna also moves as the body turns relative to the Earth.
        let turn_rate = body.rate - body.attitude.inverse() * earth_rate();
        let position = body.position + body.attitude * lever_arm;
        let velocity = body.velocity + body.attitude * turn_rate.cross(lever_arm);
        self.fix_at(position, velocity)
    }

    /// A fix of an antenna whose true position and velocity are `position` and `velocity`, with
    /// noise along north, east and down there.
    ///
    /// A position within 50 km of the Earth's centre, or not finite, has no north, east and down.
    /// The fix is then NaN, which an estimator refuses.
    fn fix_at(&mut self, position: Vec3<Ecef, Position>, velocity: Vec3<Ecef, LinearVelocity>) -> GnssFix {
        let ned_to_ecef = Geodetic::from_ecef(&position).map_or_else(
            |_| Matrix3::repeat(f64::NAN),
            |place| place.ned_to_ecef().raw().to_rotation_matrix().into_inner(),
        );
        let (position_deviations, velocity_deviations) =
            (self.errors.position_deviations(), self.errors.velocity_deviations());
        let mut noise =
            |deviations: [f64; 3]| ned_to_ecef * normals::<3>(&mut self.rng).component_mul(&Vector3::from(deviations));
        GnssFix {
            position: position + Vec3::from_si(noise(position_deviations)),
            position_covariance: Covariance::from_standard_deviations::<length::meter>(position_deviations),
            velocity: FixVelocity::Full {
                velocity: velocity + Vec3::from_si(noise(velocity_deviations)),
                covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>(velocity_deviations),
            },
        }
    }
}

impl Sensor for Receiver {
    fn measure(&mut self, _time: Micros, truth: &Truth) -> Option<SensorSample> {
        Some(SensorSample::Gnss(self.fix(&truth.state)))
    }
}
