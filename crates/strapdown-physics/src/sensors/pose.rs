//! What sees where the vehicle is and where it points: motion capture, or a camera that looks at tags of known place.

use rand_chacha::ChaCha12Rng;
use strapdown::nalgebra::{Matrix3, Vector3};
use strapdown::uom::si::angle::radian;
use strapdown::uom::si::f64::{Angle, Length};
use strapdown::{Body, Covariance, HeadingFix, Micros, NavError, Position, PositionFix, SensorSample, SourceId, Vec3};

use super::suite::{Scheduled, Sensor};
use super::{HEADING_STREAM, POSITION_STREAM, Truth, check_interval, check_magnitudes, normals};
use crate::Seed;

/// The errors of a simulated pose tracker, and when and where it measures.
///
/// Each time, it gives a position and then a heading from the same moment, as two events with the same
/// [`SourceId`].
///
/// [`SensorSuite::new`](super::SensorSuite::new) refuses numbers that are negative or not finite and an interval of zero.
/// A noise of zero gives fixes that an estimator refuses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseErrors {
    /// Which sensor its fixes say that they are from.
    pub source: SourceId,
    /// The standard deviation of the position noise along every axis.
    pub position: Length,
    /// The standard deviation of the heading noise. `None` if it only sees positions.
    pub heading: Option<Angle>,
    /// From the point that the navigation state describes to the one whose position is seen, along the body axes.
    pub lever_arm: Vec3<Body, Position>,
    /// The time from one pose to the next.
    pub interval: Micros,
    /// The time of the first pose.
    pub first_at: Micros,
    /// How long after it was measured a pose is available.
    pub delay: Micros,
}

impl PoseErrors {
    fn check(&self) -> Result<(), NavError> {
        check_interval("pose interval", self.interval)?;
        if !self.lever_arm.si().iter().all(|component| component.is_finite()) {
            return Err(NavError::NonFinite { what: "pose lever arm" });
        }
        let heading = self.heading.map_or(0.0, |noise| noise.value);
        check_magnitudes("pose errors", &[self.position.value, heading])
    }

    const fn schedule<S>(&self, sensor: S) -> Scheduled<S> {
        Scheduled {
            sensor,
            next: Some(self.first_at),
            interval: self.interval,
            delay: self.delay,
        }
    }
}

/// The part that sees positions.
#[derive(Clone, Debug)]
pub(super) struct PositionTracker {
    errors: PoseErrors,
    rng: ChaCha12Rng,
}

impl PositionTracker {
    pub(super) fn scheduled(errors: PoseErrors, seed: Seed) -> Result<Scheduled<Self>, NavError> {
        errors.check()?;
        let rng = seed.generator(POSITION_STREAM);
        Ok(errors.schedule(Self { errors, rng }))
    }
}

impl Sensor for PositionTracker {
    fn measure(&mut self, _time: Micros, truth: &Truth) -> Option<SensorSample> {
        let sigma = self.errors.position.value;
        // The noise is the same along every axis, so it doesn't matter along which it is drawn.
        let noise: Vector3<f64> = normals::<3>(&mut self.rng) * sigma;
        let seen = truth.state.position + truth.state.attitude * self.errors.lever_arm;
        Some(SensorSample::Position(PositionFix {
            source: self.errors.source,
            position: seen + Vec3::from_si(noise),
            covariance: Covariance::from_si(Matrix3::identity() * (sigma * sigma)),
            lever_arm: self.errors.lever_arm,
            is_reference: false,
        }))
    }
}

/// The part that sees headings.
#[derive(Clone, Debug)]
pub(super) struct HeadingTracker {
    source: SourceId,
    sigma: Angle,
    rng: ChaCha12Rng,
}

impl HeadingTracker {
    /// `None` if the tracker only sees positions.
    pub(super) fn scheduled(errors: PoseErrors, seed: Seed) -> Option<Result<Scheduled<Self>, NavError>> {
        let sigma = errors.heading?;
        let sensor = Self {
            source: errors.source,
            sigma,
            rng: seed.generator(HEADING_STREAM),
        };
        Some(errors.check().map(|()| errors.schedule(sensor)))
    }
}

impl Sensor for HeadingTracker {
    fn measure(&mut self, _time: Micros, truth: &Truth) -> Option<SensorSample> {
        let heading = truth.body_to_ned()?.roll_pitch_heading().heading;
        let [[noise]] = normals::<1>(&mut self.rng).data.0;
        let seen = heading + self.sigma * noise;
        Some(SensorSample::Heading(HeadingFix {
            source: self.source,
            heading: Angle::new::<radian>(seen.value),
            sigma: self.sigma,
        }))
    }
}
