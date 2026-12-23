//! Path following: how to get onto a line or an orbit, and stay on it.
//!
//! A [`PathFollower`] holds one [`Leg`]. At each moment it says what a vehicle should do to follow the leg: that
//! is a [`PathSetpoint`], and each class of vehicle makes a command of its own from it with [`FromPath`].
//!
//! Seen from above, `orientate` steers. Its laws can be swapped for each other, and for any other [`CourseLaw`]:
//!
//! | Law | Is made with | Good to know |
//! |---|---|---|
//! | [`LineOfSight`](orientate::vehicle::path::LineOfSight) | how far ahead it aims, in m | |
//! | [`IntegralLineOfSight`](orientate::vehicle::path::IntegralLineOfSight) | the same, and a gain | gets rid of a steady offset, over time |
//! | [`VectorField`](orientate::vehicle::path::VectorField) | the angle at which it approaches, in rad, and a gain in 1/m | |
//! | [`PurePursuit`](orientate::vehicle::path::PurePursuit) | how far ahead it aims, in m: more than it can be off | steers through [`PathSetpoint::course_rate`] alone, and nothing in it removes a steady offset |
//!
//! `orientate`'s paths are flat and have no end. The height along a leg and the way that is left are added here.

use orientate::vehicle::VehicleState;
use orientate::vehicle::path::{
    CourseRateLimiter, CourseSetpoint, Line, Orbit, Path, PathPoint as GroundPoint, PathState,
};
use orientate::{Guidance, GuidanceError};
use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, length, time, velocity};

use crate::{ControlFault, FlightState};

/// A vehicle counts as standing still below this part of the speed that it should have.
///
/// The direction of so slow a motion is mostly noise. `PurePursuit` would take it for the course, and send a
/// multirotor away from its leg as it sets off.
const STANDSTILL: f64 = 0.1;

/// Any `orientate` law from a place beside a path to a course.
///
/// This is a short name for the bound below. A [`Guidance`] law with these three types has it already, so there
/// is nothing to implement. The law works in metres, seconds and radians: [`PathFollower`] calls it with values
/// that have their units in the type.
pub trait CourseLaw: Guidance<Scalar = f64, State = PathState<f64>, Setpoint = CourseSetpoint<f64>> {}

impl<L> CourseLaw for L where L: Guidance<Scalar = f64, State = PathState<f64>, Setpoint = CourseSetpoint<f64>> {}

/// A point of a path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathPoint {
    /// How far north it is on the tangent plane, as in [`FlightState::position`].
    pub north: Length,
    /// How far east it is on the tangent plane.
    pub east: Length,
    /// The height above the ellipsoid, as in [`FlightState::height`]. It isn't measured from the plane.
    pub height: Length,
}

impl PathPoint {
    /// The point seen from above: north and east, in metres.
    fn ground(&self) -> Vector2<f64> {
        Vector2::new(self.north.get::<length::meter>(), self.east.get::<length::meter>())
    }
}

/// Which way an orbit is flown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turn {
    /// To the right: clockwise, seen from above.
    Right,
    /// To the left: anticlockwise, seen from above.
    Left,
}

/// A part of a path that is followed at a time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Leg {
    /// Straight from one point to another. The height changes evenly on the way.
    ///
    /// The line goes on before its start and past its end, level and at the height that it has there.
    Line {
        /// Where the leg starts.
        from: PathPoint,
        /// Where the leg ends.
        to: PathPoint,
    },
    /// Round and round a centre, at its height.
    Orbit {
        /// The centre.
        center: PathPoint,
        /// The distance from the centre.
        radius: Length,
        /// Which way round.
        turn: Turn,
    },
}

impl Leg {
    /// Refuses a leg that cannot be flown at `speed`.
    fn check(&self, speed: Velocity) -> Result<(), ControlFault> {
        let reason = match self {
            Self::Line { from, to } if from.ground() == to.ground() => "the leg has no length over the ground",
            Self::Orbit { radius, .. } if *radius <= Length::default() => "the radius of the orbit is not positive",
            _ if speed <= Velocity::default() => "the speed is not positive",
            _ => return self.check_finite(speed).map_err(ControlFault::Guidance),
        };
        Err(ControlFault::Path(reason))
    }

    /// Refuses a NaN and an infinity.
    fn check_finite(&self, speed: Velocity) -> Result<(), GuidanceError> {
        // This checks all numbers of the leg but its heights.
        self.project(&Vector2::zeros())?;
        let heights_are_finite = match self {
            Self::Line { from, to } => from.height.is_finite() && to.height.is_finite(),
            Self::Orbit { center, .. } => center.height.is_finite(),
        };
        if heights_are_finite && speed.is_finite() {
            Ok(())
        } else {
            Err(GuidanceError::NonFinite)
        }
    }

    /// The height at `place`, which is a point of this leg, and the way that is left from there.
    fn profile(&self, place: &GroundPoint<f64>) -> Profile {
        match self {
            Self::Line { from, to } => line_profile(from, to, place),
            Self::Orbit { center, .. } => Profile {
                height: center.height,
                slope: 0.0,
                remaining: None,
            },
        }
    }
}

/// The height at a point of a leg, and the way that is left from there.
struct Profile {
    height: Length,
    /// How much the leg climbs, in metres per metre over the ground.
    slope: f64,
    remaining: Option<Length>,
}

/// The profile at `place` of the line between two points. Before the first and past the second, it is level.
fn line_profile(from: &PathPoint, to: &PathPoint, place: &GroundPoint<f64>) -> Profile {
    let ahead = |point: &PathPoint| (point.ground() - place.point()).dot(place.tangent());
    let (flown, remaining) = (-ahead(from), ahead(to));
    let (height, slope) = if flown < 0.0 {
        (from.height, 0.0)
    } else if remaining <= 0.0 {
        (to.height, 0.0)
    } else {
        let slope = (to.height - from.height).get::<length::meter>() / (flown + remaining);
        (from.height + Length::new::<length::meter>(slope * flown), slope)
    };
    Profile {
        height,
        slope,
        remaining: Some(Length::new::<length::meter>(remaining)),
    }
}

impl Path for Leg {
    type Scalar = f64;

    /// The point of the leg that is closest to `position`, both seen from above, in metres.
    fn project(&self, position: &Vector2<f64>) -> Result<GroundPoint<f64>, GuidanceError> {
        match self {
            Self::Line { from, to } => Line::new(from.ground(), to.ground())?.project(position),
            Self::Orbit { center, radius, turn } => {
                let turn = match turn {
                    // `orientate` counts angles from north to east, so this is clockwise.
                    Turn::Right => orientate::vehicle::Turn::Positive,
                    Turn::Left => orientate::vehicle::Turn::Negative,
                };
                Orbit::new(center.ground(), radius.get::<length::meter>(), turn)?.project(position)
            }
        }
    }
}

/// What a path asks for at one moment, before a vehicle makes a command of its own from it.
///
/// A vehicle must follow both [`course`](Self::course) and [`course_rate`](Self::course_rate). `PurePursuit` steers
/// through the rate alone: its course is the one that the vehicle has already. The other laws steer through the
/// course, and their rate says how that turns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathSetpoint {
    /// The point of the leg that is closest to the vehicle, seen from above, with the height of the leg there.
    pub closest: PathPoint,
    /// How far the vehicle is to the right of the leg, looking along it. Negative on the left.
    pub cross_track: Length,
    /// How far it is over the ground from [`closest`](Self::closest) to the end of the leg. Negative past the end.
    /// `None` on an orbit, which has no end.
    pub remaining: Option<Length>,
    /// The compass course to steer over the ground, clockwise from north, from -180 to 180 degrees.
    pub course: Angle,
    /// How fast the course should turn. Positive to the right.
    pub course_rate: AngularVelocity,
    /// The speed over the ground that was given to [`PathFollower::start`].
    pub speed: Velocity,
    /// How fast the leg climbs under a vehicle that moves along it at [`speed`](Self::speed). Negative downwards.
    pub climb_rate: Velocity,
}

/// A vehicle's command that can be made from a [`PathSetpoint`].
///
/// A vehicle that holds a position takes [`closest`](PathSetpoint::closest), and its velocity and acceleration from
/// the speed, the course and the course's rate. The position that it has would not do. The course of `PurePursuit`
/// is the vehicle's own, so a steady push across the leg shows in no error of the velocity: only the position
/// holds against it.
pub trait FromPath {
    /// The command with which a vehicle in the state `now` follows `setpoint`.
    fn from_path(setpoint: &PathSetpoint, now: &FlightState) -> Self;
}

/// Follows one [`Leg`] at a time with the law `L`.
///
/// # Examples
///
/// A vehicle flies north, 20 m to the right of a line to the north that climbs from 100 m to 150 m:
///
/// ```
/// use strapdown_autopilot::orientate::vehicle::path::LineOfSight;
/// use strapdown_autopilot::strapdown::uom::si::f64::{AngularVelocity, Length, Time, Velocity};
/// use strapdown_autopilot::strapdown::uom::si::{angle, angular_velocity, length, time, velocity};
/// use strapdown_autopilot::strapdown::{Micros, Rot, Vec3};
/// use strapdown_autopilot::{FlightState, Leg, PathFollower, PathPoint};
///
/// let north = |north, height| PathPoint {
///     north: Length::new::<length::meter>(north),
///     east: Length::new::<length::meter>(0.0),
///     height: Length::new::<length::meter>(height),
/// };
/// let leg = Leg::Line { from: north(0.0, 100.0), to: north(1000.0, 150.0) };
/// let now = FlightState {
///     time: Micros(0),
///     position: Vec3::new::<length::meter>(400.0, 20.0, -110.0),
///     velocity: Vec3::new::<velocity::meter_per_second>(15.0, 0.0, 0.0),
///     attitude: Rot::identity(),
///     rate: Vec3::zeros(),
///     height: Length::new::<length::meter>(110.0),
///     dynamic_pressure: None,
/// };
///
/// // The law aims 20 m ahead.
/// let law = LineOfSight::new(20.0)?;
/// let max_course_rate = AngularVelocity::new::<angular_velocity::degree_per_second>(30.0);
/// let mut follower = PathFollower::new(law, max_course_rate)?;
/// follower.start(leg, Velocity::new::<velocity::meter_per_second>(15.0))?;
/// let setpoint = follower.update(&now, Time::new::<time::second>(0.02))?;
///
/// // Back to the left by 45 degrees, up to the 120 m that the line has there.
/// assert!((setpoint.course.get::<angle::degree>() + 45.0).abs() < 1e-12);
/// assert_eq!(setpoint.closest.height, Length::new::<length::meter>(120.0));
/// assert_eq!(setpoint.remaining, Some(Length::new::<length::meter>(600.0)));
/// # Ok::<(), strapdown_autopilot::ControlFault>(())
/// ```
///
/// A law that doesn't steer along a path doesn't fit. This one only limits a course:
///
/// ```compile_fail,E0271
/// use strapdown_autopilot::PathFollower;
/// use strapdown_autopilot::orientate::vehicle::path::CourseRateLimiter;
/// use strapdown_autopilot::strapdown::uom::si::angular_velocity::degree_per_second;
/// use strapdown_autopilot::strapdown::uom::si::f64::AngularVelocity;
///
/// let max_course_rate = AngularVelocity::new::<degree_per_second>(30.0);
/// let follower = PathFollower::new(CourseRateLimiter::new(0.5)?, max_course_rate)?;
/// # Ok::<(), strapdown_autopilot::ControlFault>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathFollower<L> {
    law: L,
    limiter: CourseRateLimiter<f64>,
    /// The leg and the speed on it. `None` before the first leg.
    current: Option<(Leg, Velocity)>,
}

impl<L: CourseLaw> PathFollower<L> {
    /// A follower that steers with `law`. It never asks a vehicle that moves to turn faster than `max_course_rate`.
    ///
    /// It has no leg yet: [`start`](Self::start) gives it one.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault::Guidance`] if `max_course_rate` is not positive or not finite.
    pub fn new(law: L, max_course_rate: AngularVelocity) -> Result<Self, ControlFault> {
        let limiter = CourseRateLimiter::new(max_course_rate.get::<angular_velocity::radian_per_second>())?;
        Ok(Self {
            law,
            limiter,
            current: None,
        })
    }

    /// Follows `leg` from now on, at `speed` over the ground.
    ///
    /// The law starts afresh, but the course of a vehicle that moves doesn't jump: it turns from the last one
    /// towards the new leg.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault::Path`] if the leg has no length over the ground, as one that goes straight up, if
    /// its radius is not positive, or if the speed isn't. Returns a [`ControlFault::Guidance`] if a number is a
    /// NaN or an infinity. The follower then stays on the leg that it has.
    pub fn start(&mut self, leg: Leg, speed: Velocity) -> Result<(), ControlFault> {
        leg.check(speed)?;
        self.law.reset();
        self.current = Some((leg, speed));
        Ok(())
    }

    /// What the vehicle should do `now`. `elapsed` is the time since the last call.
    ///
    /// Below a tenth of its speed over the ground, a vehicle counts as standing still. Each law then gives it a
    /// course back to the leg, and that course may jump.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault::Path`] before the first leg, and a [`ControlFault::Guidance`] if the position or
    /// the velocity is not finite or `elapsed` is not positive.
    pub fn update(&mut self, now: &FlightState, elapsed: Time) -> Result<PathSetpoint, ControlFault> {
        let (leg, speed) = self.current.ok_or(ControlFault::Path("there is no leg to follow"))?;
        let mut over_ground = now.velocity.si().xy();
        if over_ground.norm() < STANDSTILL * speed.get::<velocity::meter_per_second>() {
            over_ground = Vector2::zeros();
            // It can set off in any direction at once.
            self.limiter.reset();
        }
        let vehicle = VehicleState::new(now.position.si().xy(), over_ground);
        let state = PathState::new(&vehicle, &leg)?;
        let steering = self.steer(&state, elapsed.get::<time::second>())?;
        let closest = state.path_point();
        let profile = leg.profile(closest);
        Ok(PathSetpoint {
            closest: PathPoint {
                north: Length::new::<length::meter>(closest.point().x),
                east: Length::new::<length::meter>(closest.point().y),
                height: profile.height,
            },
            cross_track: Length::new::<length::meter>(state.cross_track_error()),
            remaining: profile.remaining,
            course: Angle::new::<angle::radian>(steering.course),
            course_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(steering.course_rate),
            speed,
            climb_rate: speed * profile.slope,
        })
    }

    /// What the law asks for, with both the course and the rate within the limit.
    fn steer(&mut self, state: &PathState<f64>, elapsed: f64) -> Result<CourseSetpoint<f64>, GuidanceError> {
        let wanted = self.law.update(state, elapsed)?;
        let course = self.limiter.update(&wanted, elapsed)?.course;
        // The rate is the law's own. The limiter's is the one at which its course catches up with the law's, and
        // for `PurePursuit` that is the vehicle's own course: a gust would then steer the vehicle on the way it
        // was pushed.
        let limit = self.limiter.max_course_rate();
        Ok(CourseSetpoint::new(course, wanted.course_rate.clamp(-limit, limit)))
    }
}

#[cfg(test)]
mod tests {
    use super::{Leg, PathFollower, PathPoint, Turn};
    use crate::{ControlFault, FlightState};
    use orientate::GuidanceError;
    use orientate::vehicle::path::{IntegralLineOfSight, LineOfSight};
    use std::string::ToString;
    use strapdown::uom::si::f64::{AngularVelocity, Length, Time, Velocity};
    use strapdown::uom::si::{angle, angular_velocity, length, time, velocity};
    use strapdown::{Micros, Rot, Vec3};

    fn meters(number: f64) -> Length {
        Length::new::<length::meter>(number)
    }

    fn point(north: f64, east: f64, height: f64) -> PathPoint {
        PathPoint {
            north: meters(north),
            east: meters(east),
            height: meters(height),
        }
    }

    fn line(from: PathPoint, to: PathPoint) -> Leg {
        Leg::Line { from, to }
    }

    fn orbit(center: PathPoint, radius: f64) -> Leg {
        Leg::Orbit {
            center,
            radius: meters(radius),
            turn: Turn::Right,
        }
    }

    fn north() -> Leg {
        line(point(0.0, 0.0, 100.0), point(1000.0, 0.0, 100.0))
    }

    fn east() -> Leg {
        line(point(0.0, 0.0, 100.0), point(0.0, 1000.0, 100.0))
    }

    fn speed(number: f64) -> Velocity {
        Velocity::new::<velocity::meter_per_second>(number)
    }

    fn seconds(number: f64) -> Time {
        Time::new::<time::second>(number)
    }

    /// At 100 m, flying north at 10 m/s.
    fn at(north: f64, east: f64) -> FlightState {
        FlightState {
            time: Micros(0),
            position: Vec3::new::<length::meter>(north, east, -100.0),
            velocity: Vec3::new::<velocity::meter_per_second>(10.0, 0.0, 0.0),
            attitude: Rot::identity(),
            rate: Vec3::zeros(),
            height: meters(100.0),
            dynamic_pressure: None,
        }
    }

    /// Its course turns by up to 0.5 rad/s.
    fn follower() -> PathFollower<IntegralLineOfSight<f64>> {
        let max_course_rate = AngularVelocity::new::<angular_velocity::radian_per_second>(0.5);
        PathFollower::new(IntegralLineOfSight::new(20.0, 1.0).unwrap(), max_course_rate).unwrap()
    }

    #[test]
    fn without_a_leg_there_is_nothing_to_follow() {
        let fault = follower().update(&at(0.0, 0.0), seconds(0.1)).unwrap_err();
        assert_eq!(fault.to_string(), "path: there is no leg to follow");
    }

    #[test]
    fn a_leg_that_cannot_be_flown_is_refused_with_a_reason() {
        let start = point(10.0, 20.0, 100.0);
        let above = point(10.0, 20.0, 200.0);
        let cases = [
            (line(start, start), 10.0, "path: the leg has no length over the ground"),
            (line(start, above), 10.0, "path: the leg has no length over the ground"),
            (orbit(start, 0.0), 10.0, "path: the radius of the orbit is not positive"),
            (
                orbit(start, -50.0),
                10.0,
                "path: the radius of the orbit is not positive",
            ),
            (north(), 0.0, "path: the speed is not positive"),
            (orbit(start, 50.0), -10.0, "path: the speed is not positive"),
        ];
        for (leg, metres_per_second, reason) in cases {
            let fault = follower().start(leg, speed(metres_per_second)).unwrap_err();
            assert_eq!(fault.to_string(), reason, "{leg:?}");
        }
    }

    #[test]
    fn numbers_that_are_not_finite_are_refused() {
        let good = point(10.0, 20.0, 100.0);
        for bad in [f64::NAN, f64::INFINITY] {
            let cases = [
                (line(point(bad, 0.0, 100.0), good), 10.0),
                (line(good, point(0.0, bad, 100.0)), 10.0),
                (line(good, point(0.0, 0.0, bad)), 10.0),
                (orbit(point(0.0, 0.0, bad), 50.0), 10.0),
                (orbit(point(bad, 0.0, 100.0), 50.0), 10.0),
                (orbit(good, bad), 10.0),
                (north(), bad),
            ];
            for (leg, metres_per_second) in cases {
                let refused = follower().start(leg, speed(metres_per_second));
                assert_eq!(
                    refused,
                    Err(ControlFault::Guidance(GuidanceError::NonFinite)),
                    "{leg:?}"
                );
            }
            let mut follower = follower();
            follower.start(north(), speed(10.0)).unwrap();
            let refused = follower.update(&at(bad, 0.0), seconds(0.1));
            assert_eq!(refused, Err(ControlFault::Guidance(GuidanceError::NonFinite)));
        }
    }

    #[test]
    fn a_refused_leg_changes_nothing() {
        let mut follower = follower();
        follower.start(north(), speed(10.0)).unwrap();
        follower.update(&at(0.0, 5.0), seconds(0.1)).unwrap();
        let before = follower;
        follower
            .start(orbit(point(0.0, 0.0, 100.0), 0.0), speed(10.0))
            .unwrap_err();
        assert_eq!(follower, before);
    }

    #[test]
    fn a_new_leg_resets_the_law_but_the_course_does_not_jump() {
        let mut follower = follower();
        follower.start(north(), speed(10.0)).unwrap();
        for _ in 0..10 {
            follower.update(&at(0.0, 5.0), seconds(0.1)).unwrap();
        }
        assert!(follower.law.cross_track_integral() > 0.0);
        let north_course = follower.update(&at(0.0, 0.0), seconds(0.1)).unwrap().course;
        follower.start(east(), speed(10.0)).unwrap();
        assert_eq!(follower.law.cross_track_integral(), 0.0);
        // The new leg goes 90 degrees to the right, and the course turns by 0.5 rad/s for 0.1 s.
        let turned = follower.update(&at(0.0, 0.0), seconds(0.1)).unwrap().course - north_course;
        assert!((turned.get::<angle::radian>() - 0.05).abs() < 1e-12, "{turned:?}");
    }

    /// It turns round on the spot instead of setting off the wrong way and flying a curve.
    #[test]
    fn from_a_standstill_the_course_can_jump() {
        let mut follower = follower();
        follower.start(east(), speed(10.0)).unwrap();
        follower.update(&at(0.0, 0.0), seconds(0.1)).unwrap();
        let west = line(point(0.0, 0.0, 100.0), point(0.0, -1000.0, 100.0));
        follower.start(west, speed(10.0)).unwrap();
        let mut waiting = at(0.0, 0.0);
        waiting.velocity = Vec3::zeros();
        let course = follower.update(&waiting, seconds(0.1)).unwrap().course;
        assert!((course.get::<angle::degree>() + 90.0).abs() < 1e-12, "{course:?}");
    }

    /// A vehicle flies north over a line at 10 m/s, and its law aims 1 m ahead. At right angles to the line, that
    /// asks for a turn of 10 rad/s: to the right if the line goes east, and to the left if it goes west.
    #[test]
    fn the_course_rate_stays_within_the_limit() {
        let max_course_rate = AngularVelocity::new::<angular_velocity::radian_per_second>(0.5);
        let west = line(point(0.0, 0.0, 100.0), point(0.0, -1000.0, 100.0));
        for (leg, course_rate) in [(east(), max_course_rate), (west, -max_course_rate)] {
            let mut follower = PathFollower::new(LineOfSight::new(1.0).unwrap(), max_course_rate).unwrap();
            follower.start(leg, speed(10.0)).unwrap();
            let setpoint = follower.update(&at(0.0, 0.0), seconds(0.1)).unwrap();
            assert_eq!(setpoint.course_rate, course_rate, "{leg:?}");
        }
    }
}
