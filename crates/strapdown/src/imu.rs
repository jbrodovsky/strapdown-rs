//! Raw IMU increments and their coning and sculling corrections.
//!
//! An IMU reports the integral of its angular rate and specific force over each sample interval.
//! Adding those integrals up is wrong when the body turns during the interval, so each pair is
//! first corrected into a [`Motion`], which [`mechanize`](crate::mechanize) applies.

use nalgebra::UnitQuaternion;
use uom::si::f64::Time;

use crate::gnss::is_finite;
use crate::{Body, LinearVelocity, Micros, NavError, Rot, RotationVector, Vec3};

/// One sample of raw IMU output: increments over an interval that ends at the sample.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::{angle, velocity};
/// use strapdown::{ImuIncrement, Micros, Motion, Vec3};
///
/// let sample = ImuIncrement {
///     angle: Vec3::forward_right_down::<angle::radian>(0.001, 0.0, 0.0),
///     velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 0.0, -0.098),
///     interval: Micros(10_000),
/// };
/// let motion = Motion::corrected(None, &sample);
/// assert_eq!(motion.duration, Micros(10_000).as_time());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuIncrement {
    /// The integral of the angular rate relative to inertial space.
    pub angle: Vec3<Body, RotationVector>,
    /// The integral of the specific force.
    pub velocity: Vec3<Body, LinearVelocity>,
    /// The length of the interval.
    pub interval: Micros,
}

impl ImuIncrement {
    /// Checks that the numbers are finite and that the interval isn't empty.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        if !is_finite(self.angle.si()) || !is_finite(self.velocity.si()) {
            return Err(NavError::NonFinite { what: "imu" });
        }
        if self.interval == Micros(0) {
            return Err(NavError::Invalid { what: "imu interval" });
        }
        Ok(())
    }
}

/// The motion over an interval, corrected for coning and sculling and resolved in the body axes
/// at the start of the interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Motion {
    /// The rotation vector from the body axes at the start to those at the end, relative to
    /// inertial space.
    pub rotation: Vec3<Body, RotationVector>,
    /// The integral of the specific force.
    pub velocity: Vec3<Body, LinearVelocity>,
    /// The length of the interval.
    pub duration: Time,
}

impl Motion {
    /// The motion over the interval of `current`.
    ///
    /// The angular rate and specific force are taken to vary linearly in time, which is what
    /// `previous`, the sample just before `current`, is used for. The two intervals need not be
    /// equal. With no previous sample, or if either interval is zero, the terms that need one are
    /// left out.
    pub fn corrected(previous: Option<&ImuIncrement>, current: &ImuIncrement) -> Self {
        let duration = current.interval.as_time();
        let (angle, velocity) = (current.angle, current.velocity);
        // What this interval needs on its own: the force turns with the body during it, taken to
        // second order in the angle turned.
        let turned = angle.cross(velocity);
        let mut motion = Self {
            rotation: angle,
            velocity: velocity + turned * 0.5 + angle.cross(turned) / 6.0,
            duration,
        };
        if let Some(previous) = previous.filter(|sample| sample.interval > Micros(0)) {
            let (seconds, before) = (current.interval.as_seconds(), previous.interval.as_seconds());
            // 1/12 when the intervals are equal, and zero when this one is empty.
            let weight = seconds * seconds / (6.0 * before * (seconds + before));
            // Coning.
            motion.rotation = motion.rotation + previous.angle.cross(angle) * weight;
            // Sculling.
            motion.velocity =
                motion.velocity + (previous.angle.cross(velocity) + previous.velocity.cross(angle)) * weight;
        }
        motion
    }

    /// The motion over this interval followed by the interval of `next`.
    ///
    /// Mechanizing the joined motion takes the velocity to change linearly over the whole of it, so
    /// the position is off by about `T^2 / 12` times the change in acceleration over its length `T`.
    #[must_use]
    pub fn then(&self, next: &Self) -> Self {
        let first = turn(self.rotation);
        Self {
            rotation: Vec3::from_si((first * turn(next.rotation)).raw().scaled_axis()),
            velocity: self.velocity + first * next.velocity,
            duration: self.duration + next.duration,
        }
    }

    /// Cuts the interval in two, the first part being `fraction` of it, with the angular rate and
    /// specific force held constant. Joining the parts with [`then`](Self::then) gives back this
    /// motion.
    ///
    /// `fraction` is between 0 and 1. Nothing checks or clamps it.
    pub(crate) fn split(&self, fraction: f64) -> (Self, Self) {
        let rest = 1.0 - fraction;
        let first = Self {
            rotation: self.rotation * fraction,
            velocity: self.velocity * fraction,
            duration: self.duration * fraction,
        };
        // The second part is resolved in the body axes at its own start.
        let back = turn(-first.rotation);
        let second = Self {
            rotation: self.rotation * rest,
            velocity: back * (self.velocity * rest),
            duration: self.duration * rest,
        };
        (first, second)
    }
}

/// The rotation by the rotation vector `rotation`: from the body axes after it to those before it.
pub(crate) fn turn(rotation: Vec3<Body, RotationVector>) -> Rot<Body, Body> {
    Rot::from_raw(UnitQuaternion::from_scaled_axis(*rotation.si()))
}

#[cfg(test)]
mod tests {
    use super::{ImuIncrement, Motion};
    use crate::{Micros, Vec3};
    use nalgebra::{UnitQuaternion, Vector3};
    use uom::si::f64::Time;
    use uom::si::{angle, time, velocity};

    fn micros(seconds: f64) -> Micros {
        Micros::from_seconds(seconds).unwrap()
    }

    /// An angular rate of `a + b t` and a specific force of `c + d t`, sampled over
    /// `[-previous, 0]` and `[0, h]`: the corrected motion of the second interval, and a
    /// reference that integrates it in 20,000 small steps by the midpoint rule.
    fn linear_signal_case(h: f64, previous: f64) -> (Motion, Motion) {
        let (a, b) = (Vector3::new(0.5, -1.0, 0.7), Vector3::new(20.0, 5.0, -30.0));
        let (c, d) = (Vector3::new(1.0, 2.0, -9.8), Vector3::new(50.0, -80.0, 30.0));
        let increment = |start: f64, end: f64| {
            let (length, half_square) = (end - start, (end * end - start * start) / 2.0);
            ImuIncrement {
                angle: Vec3::from_si(a * length + b * half_square),
                velocity: Vec3::from_si(c * length + d * half_square),
                interval: micros(length),
            }
        };
        let motion = Motion::corrected(Some(&increment(-previous, 0.0)), &increment(0.0, h));

        let steps = 20_000_u32;
        let step = h / f64::from(steps);
        let mut attitude = UnitQuaternion::identity();
        let mut velocity = Vector3::zeros();
        for index in 0..steps {
            let middle = (f64::from(index) + 0.5) * step;
            let rate = a + b * middle;
            let midway = attitude * UnitQuaternion::from_scaled_axis(rate * (step / 2.0));
            velocity += midway * ((c + d * middle) * step);
            attitude *= UnitQuaternion::from_scaled_axis(rate * step);
        }
        let reference = Motion {
            rotation: Vec3::from_si(attitude.scaled_axis()),
            velocity: Vec3::from_si(velocity),
            duration: Time::new::<time::second>(h),
        };
        (motion, reference)
    }

    fn sample_motion() -> Motion {
        Motion {
            rotation: Vec3::forward_right_down::<angle::radian>(0.02, -0.05, 0.01),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.1, 0.3, -0.98),
            duration: Time::new::<time::second>(0.01),
        }
    }

    #[test]
    fn split_then_join_gives_back_the_same_motion() {
        let m = sample_motion();
        let (a, b) = m.split(0.37);
        let joined = a.then(&b);
        assert!((joined.rotation - m.rotation).norm().get::<angle::radian>() < 1e-15);
        assert!(
            (joined.velocity - m.velocity)
                .norm()
                .get::<velocity::meter_per_second>()
                < 1e-15
        );
        assert!((joined.duration - m.duration).get::<time::second>().abs() < 1e-17);
        assert!((a.duration.get::<time::second>() - 0.0037).abs() < 1e-17);
    }

    #[test]
    fn corrections_hold_for_unequal_intervals() {
        for (h, previous) in [(0.01, 0.01), (0.01, 0.02), (0.004, 0.01)] {
            let (motion, reference) = linear_signal_case(h, previous);
            assert!((motion.rotation - reference.rotation).norm().get::<angle::radian>() < 5e-9);
            assert!(
                (motion.velocity - reference.velocity)
                    .norm()
                    .get::<velocity::meter_per_second>()
                    < 5e-7
            );
            assert!((motion.duration.get::<time::second>() - h).abs() < 1e-15);
        }
    }

    #[test]
    fn a_missing_or_empty_interval_adds_no_previous_terms() {
        let sample = |interval| ImuIncrement {
            angle: Vec3::forward_right_down::<angle::radian>(0.02, -0.05, 0.01),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.1, 0.3, -0.98),
            interval,
        };
        let now = sample(Micros(10_000));
        let alone = Motion::corrected(None, &now);
        assert_eq!(Motion::corrected(Some(&sample(Micros(0))), &now), alone);
        let empty = sample(Micros(0));
        for previous in [Micros(0), Micros(10_000)] {
            let motion = Motion::corrected(Some(&sample(previous)), &empty);
            assert_eq!(motion, Motion::corrected(None, &empty));
            assert!(motion.rotation.norm().is_finite() && motion.velocity.norm().is_finite());
        }
    }
}
