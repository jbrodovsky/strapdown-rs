//! What shows a robot in a room where it is: motion capture, and tags on the walls.

pub(crate) mod motion_capture;
mod tag_pose;
pub(crate) mod tags;

use std::collections::VecDeque;

use strapdown::nalgebra::{Matrix2, Matrix3, Vector2, Vector3};
use strapdown::uom::si::angle::radian;
use strapdown::uom::si::f64::Angle;
use strapdown::{
    Covariance, HeadingFix, Micros, PlanarPose, PositionFix, SensorEvent, SensorSample, SourceId, TangentPlane, Vec3,
};

use crate::geometry::Place;

/// Where something on the robot was seen, and where the robot's forward axis pointed then. In metres and radians.
#[derive(Clone, Copy, Debug)]
struct SeenPose {
    source: SourceId,
    /// North and east on the plane.
    position: Vector2<f64>,
    covariance: Matrix2<f64>,
    heading: f64,
    heading_variance: f64,
    /// Where that thing is on the robot.
    mounting: Place,
}

impl SeenPose {
    /// The same as a position and a heading.
    fn fixes(&self, plane: &TangentPlane) -> [SensorSample; 2] {
        let Self { position, mounting, .. } = self;
        let mut covariance = Matrix3::identity() * (self.covariance.trace() / 2.0);
        covariance.fixed_view_mut::<2, 2>(0, 0).copy_from(&self.covariance);
        let position = SensorSample::Position(PositionFix {
            source: self.source,
            position: plane.to_ecef(&Vec3::from_si(Vector3::new(position.x, position.y, 0.0))),
            covariance: Covariance::from_si(covariance),
            lever_arm: Vec3::from_si(Vector3::new(mounting.position.x, mounting.position.y, 0.0)),
            is_reference: false,
        });
        let heading = SensorSample::Heading(HeadingFix {
            source: self.source,
            heading: Angle::new::<radian>(libm::remainder(self.heading, std::f64::consts::TAU)),
            sigma: Angle::new::<radian>(self.heading_variance.sqrt()),
        });
        [position, heading]
    }
}

/// When something looks, and what it has seen that isn't available yet.
#[derive(Clone, Debug)]
struct Watch {
    interval: Micros,
    delay: Micros,
    /// The time of the last call.
    now: Option<Micros>,
    /// When it looks next. `None` before the first call.
    next: Option<Micros>,
    /// What hasn't been taken, the oldest first.
    seen: VecDeque<SensorEvent>,
}

impl Watch {
    const fn new(interval: Micros, delay: Micros) -> Self {
        Self {
            interval,
            delay,
            now: None,
            next: None,
            seen: VecDeque::new(),
        }
    }

    /// Whether it looks `now`. It does at the first call, and from then on at the first call after each interval.
    fn is_due(&mut self, now: Micros) -> bool {
        self.now = Some(now);
        let due = self.next.unwrap_or(now);
        if now < due {
            return false;
        }
        let next = Micros(due.0.saturating_add(self.interval.0));
        // Without catching up on what was missed.
        self.next = Some(if next > now {
            next
        } else {
            Micros(now.0.saturating_add(self.interval.0))
        });
        true
    }

    fn put(&mut self, now: Micros, pose: &SeenPose, plane: &TangentPlane) {
        let available_at = Micros(now.0.saturating_add(self.delay.0));
        self.seen.extend(pose.fixes(plane).map(|sample| SensorEvent {
            measured_at: now,
            available_at,
            sample,
        }));
    }

    fn take(&mut self) -> Option<SensorEvent> {
        let now = self.now?;
        let is_available = self.seen.front()?.available_at <= now;
        is_available.then(|| self.seen.pop_front()).flatten()
    }
}

/// Where on the plane something is that is mounted at `mounting` on a robot at `robot`.
fn mounted(robot: &PlanarPose, mounting: &PlanarPose) -> Place {
    Place::new(robot).of_mounted(&Place::new(mounting))
}
