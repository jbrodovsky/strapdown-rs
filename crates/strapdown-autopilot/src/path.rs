//! Path following: how to get onto a line or an orbit, and stay on it.
//!
//! A [`PathFollower`] holds one [`Leg`]. At each moment it says what a vehicle should do to follow the leg: that
//! is a [`PathSetpoint`], and each class of vehicle makes a command of its own from it with [`FromPath`].
//!
//! Seen from above, `orientate` steers. Its laws can be swapped for each other, and for any other [`CourseLaw`]:
//!
//! | Law | Is made with | Good to know |
//! |---|---|---|
//! | [`LineOfSight`] | how far ahead it aims, in m | |
//! | [`IntegralLineOfSight`] | the same, and a gain | gets rid of a steady offset, over time |
//! | [`VectorField`] | the angle at which it approaches, in rad, and a gain in 1/m | |
//! | [`PurePursuit`] | how far ahead it aims, in m: more than it can be off | steers through [`PathSetpoint::course_rate`] alone, and nothing in it removes a steady offset |
//!
//! Which law it is matters for a fixed-wing, which gets to its leg by its course alone. A multirotor
//! [holds its leg with its position control](crate::TrajectoryPoint#method.from_path), and there it matters little.
//!
//! `orientate`'s paths are flat and have no end. The height along a leg and the way that is left are added here.

use core::f64::consts::TAU;

use orientate::vehicle::VehicleState;
use orientate::vehicle::path::{
    CourseRateLimiter, CourseSetpoint, IntegralLineOfSight, Line, LineOfSight, Loiter, LoiterLimit, Orbit,
    PathPoint as GroundPoint, PathState, PurePursuit, VectorField,
};
use orientate::{Guidance, GuidanceError};
use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, length, time, velocity};
use strapdown::{Ltp, Position, Vec3};

use crate::{ControlFault, FlightState};

/// A vehicle counts as standing still below this part of the speed that it should have.
///
/// The direction of so slow a motion is mostly noise. `PurePursuit` would take it for the course, and send a
/// multirotor away from its leg as it sets off.
const STANDSTILL: f64 = 0.1;

/// The shortest line that is followed, in metres over the ground.
///
/// Two points straight above each other are not quite so on the plane, because the Earth is round: 10 km from the
/// plane's origin, 100 m of height moves a point by 0.16 m. Such a line has no direction worth following, and it
/// would ask for a climb rate of hundreds of times the speed.
const SHORTEST_LINE: f64 = 1.0;

/// Any `orientate` law from a place beside a path to a course.
///
/// This is a short name for the bound below. A [`Guidance`] law with these three types has it already, so there
/// is nothing to implement. The law works in metres, seconds and radians: [`PathFollower`] calls it with values
/// that have their units in the type.
///
/// **Beside the course, a law must say how fast it turns.** That is at least the [rate of the
/// path](PathState::path_course_rate), as in the example, because a vehicle that steers by its course turns with it.
/// With a rate of zero, an Aerosonde flew 26 m beside an orbit instead of 2 m, and no part failed.
///
/// # Examples
///
/// A law that flies towards the leg at an angle that grows with the distance, up to 45 degrees:
///
/// ```
/// use std::f64::consts::FRAC_PI_4;
///
/// use strapdown_autopilot::PathFollower;
/// use strapdown_autopilot::orientate::vehicle::path::{CourseSetpoint, PathState};
/// use strapdown_autopilot::orientate::{Guidance, GuidanceError};
///
/// struct Proportional {
///     /// In rad for each metre.
///     gain: f64,
/// }
///
/// impl Guidance for Proportional {
///     type Scalar = f64;
///     type State = PathState<f64>;
///     type Setpoint = CourseSetpoint<f64>;
///
///     fn update(&mut self, place: &PathState<f64>, _time_step: f64) -> Result<CourseSetpoint<f64>, GuidanceError> {
///         let angle = (self.gain * place.cross_track_error()).clamp(-FRAC_PI_4, FRAC_PI_4);
///         Ok(CourseSetpoint::new(place.path_course() - angle, place.path_course_rate()))
///     }
///
///     fn reset(&mut self) {}
/// }
///
/// let follower = PathFollower::new(Proportional { gain: 0.1 });
/// ```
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
    /// Where the plane touches the Earth, at this height above the ellipsoid.
    pub(crate) fn start(height: Length) -> Self {
        let zero = Length::new::<length::meter>(0.0);
        Self {
            north: zero,
            east: zero,
            height,
        }
    }

    /// Where the vehicle is.
    pub(crate) fn of(state: &FlightState) -> Self {
        let position = state.position.si();
        Self {
            north: Length::new::<length::meter>(position.x),
            east: Length::new::<length::meter>(position.y),
            height: state.height,
        }
    }

    /// The point seen from above: north and east, in metres.
    pub(crate) fn ground(&self) -> Vector2<f64> {
        Vector2::new(self.north.get::<length::meter>(), self.east.get::<length::meter>())
    }

    fn is_finite(&self) -> bool {
        self.north.is_finite() && self.east.is_finite() && self.height.is_finite()
    }

    /// Whether `other` is so close over the ground that no line can be followed from one to the other.
    pub(crate) fn is_beside(&self, other: &Self) -> bool {
        (other.ground() - self.ground()).norm() < SHORTEST_LINE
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
    /// Round a centre, at its height.
    Orbit {
        /// The centre.
        center: PathPoint,
        /// The distance from the centre.
        radius: Length,
        /// Which way round.
        direction: Turn,
        /// How many times round, such as 1.5. `None` is for ever.
        ///
        /// They count from where the vehicle is when it starts on the leg. If that is far outside, the leg can be over
        /// before the vehicle has reached the orbit. Going round the wrong way takes some back, and closer to the
        /// centre than half the radius nothing counts.
        ///
        /// The count is as good as the position. On that of an INS with GNSS, 3 turns were truly 3.02 at a radius of
        /// 20 m, 3.1 at 5 m and 3.3 at 2 m. At 1 m, the count is of no use.
        turns: Option<f64>,
    },
}

/// How far a vehicle is from its leg, as [`Leg::distance`] says.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LegDistance {
    /// How far the vehicle is to the right of the leg over the ground, looking along it. Negative on the left.
    pub cross_track: Length,
    /// How far it is above the height that the leg has there. Negative below.
    pub above: Length,
}

impl Leg {
    /// How far a vehicle at `position` on the plane, and at `height` above the ellipsoid, is from this leg.
    ///
    /// A [`PathFollower`] measures the same from the state that it is given. With this, a test or a simulator can
    /// measure it from the true position.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault::Guidance`] if a number is not finite, or if the leg has no length or no radius.
    pub fn distance(&self, position: &Vec3<Ltp, Position>, height: Length) -> Result<LegDistance, ControlFault> {
        if !height.is_finite() {
            return Err(GuidanceError::NonFinite.into());
        }
        let state = self.locate(&VehicleState::new(position.si().xy(), Vector2::zeros()))?;
        Ok(LegDistance {
            cross_track: Length::new::<length::meter>(state.cross_track_error()),
            above: height - self.profile(state.path_point(), 0.0).height,
        })
    }

    /// The height of its highest point, where the air is thinnest.
    pub(crate) fn highest(&self) -> Length {
        match self {
            Self::Line { from, to } => from.height.max(to.height),
            Self::Orbit { center, .. } => center.height,
        }
    }

    /// Refuses a leg that cannot be flown at `speed` with a course that turns by up to `max_course_rate`, in rad/s.
    fn check(&self, speed: Velocity, max_course_rate: f64) -> Result<(), ControlFault> {
        if !self.is_finite() || !speed.is_finite() || max_course_rate.is_nan() {
            return Err(GuidanceError::NonFinite.into());
        }
        let speed = speed.get::<velocity::meter_per_second>();
        let reason = match self {
            _ if speed <= 0.0 => "the speed is not positive",
            _ if max_course_rate <= 0.0 => "the vehicle can't turn at this speed",
            Self::Line { from, to } if from.is_beside(to) => "the leg is shorter than 1 m over the ground",
            Self::Orbit { radius, .. } if radius.get::<length::meter>() <= 0.0 => {
                "the radius of the orbit is not positive"
            }
            Self::Orbit { radius, .. } if speed / radius.get::<length::meter>() > max_course_rate => {
                "the orbit is tighter than the course rate allows"
            }
            Self::Orbit { turns: Some(turns), .. } if *turns <= 0.0 => "the number of turns is not positive",
            Self::Orbit {
                turns: Some(turns),
                radius,
                ..
            } if !(TAU * turns * radius.get::<length::meter>()).is_finite() => "the orbit has too many turns",
            _ => return Ok(()),
        };
        Err(ControlFault::Path(reason))
    }

    fn is_finite(&self) -> bool {
        match self {
            Self::Line { from, to } => from.is_finite() && to.is_finite(),
            Self::Orbit {
                center, radius, turns, ..
            } => center.is_finite() && radius.is_finite() && turns.is_none_or(f64::is_finite),
        }
    }

    /// Where `vehicle` is beside this leg, both seen from above.
    fn locate(&self, vehicle: &VehicleState<f64, 2>) -> Result<PathState<f64>, GuidanceError> {
        match self {
            Self::Line { from, to } => PathState::new(vehicle, &Line::new(from.ground(), to.ground())?),
            Self::Orbit {
                center,
                radius,
                direction,
                ..
            } => PathState::new(vehicle, &circle(center, *radius, *direction)?),
        }
    }

    /// What counts the turns of an orbit that ends.
    fn turn_counter(&self) -> Result<Option<Loiter<f64>>, GuidanceError> {
        let Self::Orbit {
            center,
            radius,
            direction,
            turns: Some(turns),
        } = self
        else {
            return Ok(None);
        };
        Loiter::new(circle(center, *radius, *direction)?, LoiterLimit::Turns(*turns)).map(Some)
    }

    /// The height at `place`, which is a point of this leg, and the way that is left from there. On an orbit, the place
    /// doesn't say that alone, so `turns_flown` says how often the vehicle has been round.
    fn profile(&self, place: &GroundPoint<f64>, turns_flown: f64) -> Profile {
        match self {
            Self::Line { from, to } => line_profile(from, to, place),
            Self::Orbit {
                center, radius, turns, ..
            } => Profile {
                height: center.height,
                slope: 0.0,
                remaining: turns.map(|turns| *radius * TAU * (turns - turns_flown)),
            },
        }
    }
}

/// An orbit seen from above.
fn circle(center: &PathPoint, radius: Length, direction: Turn) -> Result<Orbit<f64>, GuidanceError> {
    let turn = match direction {
        // `orientate` counts angles from north to east, so this is clockwise.
        Turn::Right => orientate::vehicle::Turn::Positive,
        Turn::Left => orientate::vehicle::Turn::Negative,
    };
    Orbit::new(center.ground(), radius.get::<length::meter>(), turn)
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

/// One of each path law, with settings that suit the same vehicle at the same speed.
///
/// [`x500::path_laws`](crate::x500::path_laws) and [`aerosonde::path_laws`](crate::aerosonde::path_laws) make them for
/// those two vehicles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathLaws {
    /// Aims at a point of the leg ahead of the vehicle.
    pub line_of_sight: LineOfSight<f64>,
    /// The same with an integral, which takes out a steady distance from the leg.
    pub integral_line_of_sight: IntegralLineOfSight<f64>,
    /// Crosses towards the leg at an angle that gets smaller the closer the vehicle is.
    pub vector_field: VectorField<f64>,
    /// Flies an arc to a point of the leg that is a fixed distance away.
    pub pure_pursuit: PurePursuit<f64>,
}

/// What a path asks for at one moment, before a vehicle makes a command of its own from it.
///
/// A vehicle that steers by its course, such as a fixed-wing, must follow both [`course`](Self::course) and
/// [`course_rate`](Self::course_rate): it turns at the rate, and faster or slower by as much as its own course is off.
/// The rate alone would not do, because it doesn't say how far the course still has to turn after a jump. The course
/// alone would not do with `PurePursuit`, which gives the one that the vehicle has already and steers through the rate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathSetpoint {
    /// The point of the leg that is closest to the vehicle, seen from above, with the height of the leg there.
    pub closest: PathPoint,
    /// How far the vehicle is to the right of the leg, looking along it. Negative on the left.
    pub cross_track: Length,
    /// How far it is over the ground from [`closest`](Self::closest) to the end of the leg. Negative past the end.
    /// `None` on an orbit for ever.
    pub remaining: Option<Length>,
    /// The compass course of the leg itself at [`closest`](Self::closest), clockwise from north, from -180 to 180
    /// degrees. The law has no part in it.
    pub leg_course: Angle,
    /// The compass course that the law steers over the ground, from -180 to 180 degrees.
    ///
    /// Where the law's course jumps, as at a corner between two legs, this one turns as fast as the limit allows
    /// until it has caught up.
    pub course: Angle,
    /// How fast the law's course turns, up to the limit. Positive to the right.
    ///
    /// While [`course`](Self::course) catches up with that of the law, this is not the rate of `course`.
    pub course_rate: AngularVelocity,
    /// The speed that was given to [`PathFollower::start`]: over the ground for a multirotor, and through the air for a
    /// fixed-wing.
    pub speed: Velocity,
    /// How fast the leg climbs under a vehicle that moves along it at [`speed`](Self::speed) over the ground. Negative
    /// downwards. One that is faster along the leg, as with the wind from behind, has to climb faster too.
    pub climb_rate: Velocity,
}

/// A vehicle's command that can be made from a [`PathSetpoint`].
///
/// A vehicle that holds a position takes [`closest`](PathSetpoint::closest), and goes on from there along the
/// [`leg_course`](PathSetpoint::leg_course). The position that it has would not do, and neither would the course of the
/// law for its velocity. With `PurePursuit` that is the vehicle's own, so neither a steady push nor a swing across the
/// leg shows as an error.
///
/// Far from the leg, the vehicle must limit how hard the position pulls. Otherwise it gets much faster than the
/// speed of the setpoint, and overshoots the leg.
#[diagnostic::on_unimplemented(
    message = "a vehicle whose command is `{Self}` can't follow a path",
    note = "implement `FromPath` for the `Command` of the `Vehicle`"
)]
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
///     position: Vec3::north_east_down::<length::meter>(400.0, 20.0, -110.0),
///     velocity: Vec3::north_east_down::<velocity::meter_per_second>(15.0, 0.0, 0.0),
///     attitude: Rot::level_north(),
///     rate: Vec3::zeros(),
///     height: Length::new::<length::meter>(110.0),
///     dynamic_pressure: None,
/// };
///
/// // The law aims 20 m ahead.
/// let law = LineOfSight::new(20.0)?;
/// let mut follower = PathFollower::new(law);
/// let max_course_rate = AngularVelocity::new::<angular_velocity::degree_per_second>(30.0);
/// follower.start(leg, Velocity::new::<velocity::meter_per_second>(15.0), max_course_rate)?;
/// let setpoint = follower.update(&now, Time::new::<time::second>(0.02))?;
///
/// // Back to the left by 45 degrees, up to the 120 m that the line has there.
/// assert!((setpoint.course.get::<angle::degree>() + 45.0).abs() < 1e-12);
/// assert_eq!(setpoint.closest.height, Length::new::<length::meter>(120.0));
/// assert_eq!(setpoint.remaining, Some(Length::new::<length::meter>(600.0)));
/// # Ok::<(), strapdown_autopilot::ControlFault>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathFollower<L> {
    law: L,
    /// The course that it asked for last, in rad. `None` if there is none that the next one has to go on from.
    last_course: Option<f64>,
    /// `None` before the first leg.
    current: Option<CurrentLeg>,
}

/// The leg that a [`PathFollower`] is on.
#[derive(Debug, Clone, Copy, PartialEq)]
struct CurrentLeg {
    leg: Leg,
    speed: Velocity,
    limiter: CourseRateLimiter<f64>,
    /// `None` if the leg isn't an orbit that ends.
    turn_counter: Option<Loiter<f64>>,
}

impl<L: CourseLaw> PathFollower<L> {
    /// A follower that steers with `law`. It has no leg yet: [`start`](Self::start) gives it one.
    pub const fn new(law: L) -> Self {
        Self {
            law,
            last_course: None,
            current: None,
        }
    }

    /// Follows `leg` from now on, at `speed`.
    ///
    /// **That is the speed over the ground for a multirotor, and the true airspeed for a fixed-wing**, since the
    /// airspeed is what keeps it flying. Another vehicle's [`FromPath`] says which one it takes.
    ///
    /// The law starts afresh, but the course of a vehicle that moves doesn't jump: it turns from the last one
    /// towards the new leg. After a [`stop`](Self::stop), there is no last one.
    ///
    /// **A vehicle that moves is never asked to turn faster than `max_course_rate`.** An
    /// [`Autopilot`](crate::Autopilot) takes [`Vehicle::max_course_rate`](crate::Vehicle::max_course_rate) at this
    /// speed. It may be infinite, for a vehicle that turns on the spot. For any other, it should be below what the
    /// vehicle can turn: one that can turn no faster may circle the wrong way for good if it starts inside a tight
    /// orbit and against it. In simulation, 20 % to spare was enough for the three laws that steer through the course.
    /// `PurePursuit` may still do it, the more so the longer its lookahead.
    ///
    /// **An orbit is checked for still air**, since the follower doesn't know the wind. Where the wind comes from
    /// behind, a fixed-wing is faster over the ground, so its course has to turn faster than the check says: by a
    /// factor of (speed + wind) / speed. Its heading has to turn faster than its course by the same factor. So in a
    /// wind of a quarter of its airspeed, it needs 1.25^2 = 1.6 times the radius that it needs in still air.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault::Path`] if
    ///
    /// - a line is shorter than 1 m over the ground, as one that goes straight up;
    /// - the radius of an orbit is not positive, or so small that the course would have to turn faster than
    ///   `max_course_rate`;
    /// - an orbit has a number of turns that is not positive, or so large that its length is not a finite number;
    /// - the speed or `max_course_rate` is not positive.
    ///
    /// Returns a [`ControlFault::Guidance`] if a number is a NaN, or an infinity other than that of `max_course_rate`.
    /// The follower then stays on the leg that it has.
    pub fn start(&mut self, leg: Leg, speed: Velocity, max_course_rate: AngularVelocity) -> Result<(), ControlFault> {
        let max_course_rate = max_course_rate.get::<angular_velocity::radian_per_second>();
        leg.check(speed, max_course_rate)?;
        let turn_counter = leg.turn_counter()?;
        // The limiter wants a finite number.
        let mut limiter = CourseRateLimiter::new(max_course_rate.min(f64::MAX))?;
        if let Some(course) = self.last_course {
            // A new limiter lets the first course through, and goes on from there.
            limiter.update(&CourseSetpoint::new(course, 0.0), 1.0)?;
        }
        self.law.reset();
        self.current = Some(CurrentLeg {
            leg,
            speed,
            limiter,
            turn_counter,
        });
        Ok(())
    }

    /// Leaves the leg. Without one, [`update`](Self::update) fails.
    ///
    /// The next leg then begins like the first one: the vehicle has done something else in between, so the last
    /// course and the integral of the law are old.
    pub fn stop(&mut self) {
        self.law.reset();
        self.last_course = None;
        self.current = None;
    }

    /// What the vehicle should do `now`.
    ///
    /// `elapsed` is the time since the last call. For the first call, pass the usual time between two calls. If the
    /// vehicle does something else for a while, [`stop`](Self::stop) this and start it again. Otherwise it would turn
    /// from the old course, and `IntegralLineOfSight` would count the pause as time off the leg.
    ///
    /// Below a tenth of the speed given to [`start`](Self::start), a vehicle counts as standing still. Each law then
    /// gives it a course back to the leg, and that course may jump.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault::Path`] before the first leg, and a [`ControlFault::Guidance`] if the position, the
    /// velocity or the height is not finite or `elapsed` is not positive.
    pub fn update(&mut self, now: &FlightState, elapsed: Time) -> Result<PathSetpoint, ControlFault> {
        let CurrentLeg {
            leg,
            speed,
            limiter,
            turn_counter,
        } = self
            .current
            .as_mut()
            .ok_or(ControlFault::Path("there is no leg to follow"))?;
        if !motion_is_finite(now) {
            return Err(GuidanceError::NonFinite.into());
        }
        let elapsed = elapsed.get::<time::second>();
        let position = now.position.si().xy();
        let mut over_ground = now.velocity.si().xy();
        if over_ground.norm() < STANDSTILL * speed.get::<velocity::meter_per_second>() {
            over_ground = Vector2::zeros();
            // It can set off in any direction at once.
            limiter.reset();
        }
        let state = leg.locate(&VehicleState::new(position, over_ground))?;
        let steering = steer(&mut self.law, limiter, &state, elapsed)?;
        self.last_course = Some(steering.course);

        let closest = state.path_point();
        let turns_flown = match turn_counter {
            Some(counter) => counter.update(&position, elapsed)?.turns,
            None => 0.0,
        };
        let profile = leg.profile(closest, turns_flown);
        Ok(PathSetpoint {
            closest: PathPoint {
                north: Length::new::<length::meter>(closest.point().x),
                east: Length::new::<length::meter>(closest.point().y),
                height: profile.height,
            },
            cross_track: Length::new::<length::meter>(state.cross_track_error()),
            remaining: profile.remaining,
            leg_course: Angle::new::<angle::radian>(libm::atan2(closest.tangent().y, closest.tangent().x)),
            course: Angle::new::<angle::radian>(steering.course),
            course_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(steering.course_rate),
            speed: *speed,
            climb_rate: *speed * profile.slope,
        })
    }
}

/// What `law` asks for, with both the course and the rate within the limit.
fn steer(
    law: &mut impl CourseLaw,
    limiter: &mut CourseRateLimiter<f64>,
    state: &PathState<f64>,
    elapsed: f64,
) -> Result<CourseSetpoint<f64>, GuidanceError> {
    let wanted = law.update(state, elapsed)?;
    let course = limiter.update(&wanted, elapsed)?.course;
    // The rate is the law's own. The limiter's is the one at which its course catches up with the law's, and
    // for `PurePursuit` that is the vehicle's own course: a gust would then steer the vehicle on the way it
    // was pushed.
    let limit = limiter.max_course_rate();
    Ok(CourseSetpoint::new(course, wanted.course_rate.clamp(-limit, limit)))
}

/// Whether the position, the velocity and the height have no NaN and no infinity.
fn motion_is_finite(now: &FlightState) -> bool {
    let mut numbers = now.position.si().iter().chain(now.velocity.si());
    now.height.is_finite() && numbers.all(|number| number.is_finite())
}

#[cfg(test)]
mod tests {
    use super::{IntegralLineOfSight, Leg, LineOfSight, PathFollower, PathPoint, Turn};
    use crate::{ControlFault, FlightState};
    use core::f64::consts::TAU;
    use orientate::GuidanceError;
    use std::string::ToString;
    use strapdown::nalgebra::Vector3;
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
        orbit_with_turns(center, radius, None)
    }

    fn orbit_with_turns(center: PathPoint, radius: f64, turns: Option<f64>) -> Leg {
        Leg::Orbit {
            center,
            radius: meters(radius),
            direction: Turn::Right,
            turns,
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
            position: Vec3::north_east_down::<length::meter>(north, east, -100.0),
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(10.0, 0.0, 0.0),
            attitude: Rot::level_north(),
            rate: Vec3::zeros(),
            height: meters(100.0),
            dynamic_pressure: None,
        }
    }

    fn follower() -> PathFollower<IntegralLineOfSight<f64>> {
        PathFollower::new(IntegralLineOfSight::new(20.0, 1.0).unwrap())
    }

    fn radians_per_second(number: f64) -> AngularVelocity {
        AngularVelocity::new::<angular_velocity::radian_per_second>(number)
    }

    /// How fast the course turns in these tests.
    fn half_a_radian() -> AngularVelocity {
        radians_per_second(0.5)
    }

    #[test]
    fn without_a_leg_there_is_nothing_to_follow() {
        let fault = follower().update(&at(0.0, 0.0), seconds(0.1)).unwrap_err();
        assert_eq!(fault.to_string(), "path: there is no leg to follow");
    }

    #[test]
    fn a_leg_that_cannot_be_flown_is_refused_with_a_reason() {
        let start = point(10.0, 20.0, 100.0);
        // 100 m above the start on the ellipsoid, 10 km from the origin of the plane.
        let above = point(10.157, 20.0, 200.0);
        let cases = [
            (
                line(start, start),
                10.0,
                "path: the leg is shorter than 1 m over the ground",
            ),
            (
                line(start, above),
                10.0,
                "path: the leg is shorter than 1 m over the ground",
            ),
            (orbit(start, 0.0), 10.0, "path: the radius of the orbit is not positive"),
            (
                orbit(start, -50.0),
                10.0,
                "path: the radius of the orbit is not positive",
            ),
            // The course turns by up to 0.5 rad/s.
            (
                orbit(start, 39.9),
                20.0,
                "path: the orbit is tighter than the course rate allows",
            ),
            (north(), 0.0, "path: the speed is not positive"),
            (orbit(start, 50.0), -10.0, "path: the speed is not positive"),
            (
                orbit_with_turns(start, 50.0, Some(0.0)),
                10.0,
                "path: the number of turns is not positive",
            ),
            (
                orbit_with_turns(start, 50.0, Some(1e306)),
                10.0,
                "path: the orbit has too many turns",
            ),
            // The angle in radians would be too large already.
            (
                orbit_with_turns(start, 0.1, Some(f64::MAX)),
                0.01,
                "path: the orbit has too many turns",
            ),
        ];
        for (leg, metres_per_second, reason) in cases {
            let fault = follower()
                .start(leg, speed(metres_per_second), half_a_radian())
                .unwrap_err();
            assert_eq!(fault.to_string(), reason, "{leg:?}");
        }
    }

    #[test]
    fn the_shortest_line_and_the_tightest_orbit_can_be_flown() {
        let start = point(10.0, 20.0, 100.0);
        assert_eq!(
            follower().start(line(start, point(11.0, 20.0, 101.0)), speed(10.0), half_a_radian()),
            Ok(())
        );
        assert_eq!(
            follower().start(orbit(start, 40.0), speed(20.0), half_a_radian()),
            Ok(())
        );
    }

    /// An airship that hovers, for example.
    #[test]
    fn a_vehicle_that_turns_on_the_spot_can_fly_any_orbit_and_any_corner() {
        let mut follower = follower();
        let any = radians_per_second(f64::INFINITY);
        let tiny = orbit(point(0.0, 0.0, 100.0), 1e-3);
        assert_eq!(follower.start(tiny, speed(10.0), any), Ok(()));
        let mut course = |leg| {
            follower.start(leg, speed(10.0), any).unwrap();
            let setpoint = follower.update(&at(0.0, 0.0), seconds(0.02)).unwrap();
            setpoint.course.get::<angle::degree>()
        };
        assert!(course(north()).abs() < 1e-9);
        assert!((course(east()) - 90.0).abs() < 1e-9);
        assert_eq!(
            follower.start(north(), speed(10.0), radians_per_second(f64::NAN)),
            Err(ControlFault::Guidance(GuidanceError::NonFinite))
        );
    }

    #[test]
    fn legs_and_speeds_that_are_not_finite_are_refused() {
        let good = point(10.0, 20.0, 100.0);
        for bad in [f64::NAN, f64::INFINITY] {
            let cases = [
                (line(point(bad, 0.0, 100.0), good), 10.0),
                (line(good, point(0.0, bad, 100.0)), 10.0),
                (line(good, point(0.0, 0.0, bad)), 10.0),
                (orbit(point(0.0, 0.0, bad), 50.0), 10.0),
                (orbit(point(bad, 0.0, 100.0), 50.0), 10.0),
                (orbit(good, bad), 10.0),
                (orbit_with_turns(good, 50.0, Some(bad)), 10.0),
                (north(), bad),
            ];
            for (leg, metres_per_second) in cases {
                let refused = follower().start(leg, speed(metres_per_second), half_a_radian());
                assert_eq!(
                    refused,
                    Err(ControlFault::Guidance(GuidanceError::NonFinite)),
                    "{leg:?}"
                );
            }
        }
    }

    #[test]
    fn a_state_that_is_not_finite_is_refused_and_changes_nothing() {
        let mut follower = follower();
        follower.start(north(), speed(10.0), half_a_radian()).unwrap();
        follower.update(&at(0.0, 5.0), seconds(0.1)).unwrap();
        let before = follower;
        let good = at(0.0, 5.0);
        for bad in [f64::NAN, f64::INFINITY] {
            for axis in 0..3 {
                let mut numbers = Vector3::zeros();
                numbers[axis] = bad;
                let (position, velocity) = (Vec3::from_si(numbers), Vec3::from_si(numbers));
                for state in [FlightState { position, ..good }, FlightState { velocity, ..good }] {
                    let refused = follower.update(&state, seconds(0.1));
                    assert_eq!(
                        refused,
                        Err(ControlFault::Guidance(GuidanceError::NonFinite)),
                        "{state:?}"
                    );
                }
            }
            let state = FlightState {
                height: meters(bad),
                ..good
            };
            let refused = follower.update(&state, seconds(0.1));
            assert_eq!(
                refused,
                Err(ControlFault::Guidance(GuidanceError::NonFinite)),
                "{state:?}"
            );
        }
        assert_eq!(follower, before);
    }

    #[test]
    fn a_refused_leg_changes_nothing() {
        let mut follower = follower();
        follower.start(north(), speed(10.0), half_a_radian()).unwrap();
        follower.update(&at(0.0, 5.0), seconds(0.1)).unwrap();
        let before = follower;
        follower
            .start(orbit(point(0.0, 0.0, 100.0), 0.0), speed(10.0), half_a_radian())
            .unwrap_err();
        assert_eq!(follower, before);
    }

    #[test]
    fn a_new_leg_resets_the_law_but_the_course_does_not_jump() {
        let mut follower = follower();
        follower.start(north(), speed(10.0), half_a_radian()).unwrap();
        for _ in 0..10 {
            follower.update(&at(0.0, 5.0), seconds(0.1)).unwrap();
        }
        assert!(follower.law.cross_track_integral() > 0.0);
        let north_course = follower.update(&at(0.0, 0.0), seconds(0.1)).unwrap().course;
        follower.start(east(), speed(10.0), half_a_radian()).unwrap();
        assert_eq!(follower.law.cross_track_integral(), 0.0);
        // The new leg goes 90 degrees to the right, and the course turns by 0.5 rad/s for 0.1 s.
        let turned = follower.update(&at(0.0, 0.0), seconds(0.1)).unwrap().course - north_course;
        assert!((turned.get::<angle::radian>() - 0.05).abs() < 1e-12, "{turned:?}");
    }

    #[test]
    fn after_a_stop_it_is_like_a_new_one() {
        let mut follower = follower();
        let new = follower;
        follower.start(north(), speed(20.0), half_a_radian()).unwrap();
        follower.update(&at(0.0, 10.0), seconds(1.0)).unwrap();
        assert_ne!(follower, new);
        follower.stop();
        assert_eq!(follower, new);
    }

    /// It turns round on the spot instead of setting off the wrong way and flying a curve.
    #[test]
    fn from_a_standstill_the_course_can_jump() {
        let mut follower = follower();
        follower.start(east(), speed(10.0), half_a_radian()).unwrap();
        follower.update(&at(0.0, 0.0), seconds(0.1)).unwrap();
        let west = line(point(0.0, 0.0, 100.0), point(0.0, -1000.0, 100.0));
        follower.start(west, speed(10.0), half_a_radian()).unwrap();
        let mut waiting = at(0.0, 0.0);
        waiting.velocity = Vec3::zeros();
        let course = follower.update(&waiting, seconds(0.1)).unwrap().course;
        assert!((course.get::<angle::degree>() + 90.0).abs() < 1e-12, "{course:?}");
    }

    /// A vehicle flies north over a line at 10 m/s, and its law aims 1 m ahead. At right angles to the line, that
    /// asks for a turn of 10 rad/s: to the right if the line goes east, and to the left if it goes west.
    #[test]
    fn the_course_rate_stays_within_the_limit() {
        let west = line(point(0.0, 0.0, 100.0), point(0.0, -1000.0, 100.0));
        for (leg, course_rate) in [(east(), half_a_radian()), (west, -half_a_radian())] {
            let mut follower = PathFollower::new(LineOfSight::new(1.0).unwrap());
            follower.start(leg, speed(10.0), half_a_radian()).unwrap();
            let setpoint = follower.update(&at(0.0, 0.0), seconds(0.1)).unwrap();
            assert_eq!(setpoint.course_rate, course_rate, "{leg:?}");
        }
    }

    /// A vehicle that can't turn at its speed can't correct its course either.
    #[test]
    fn a_leg_at_a_speed_at_which_the_vehicle_cannot_turn_is_refused() {
        let fault = follower()
            .start(north(), speed(10.0), radians_per_second(0.0))
            .unwrap_err();
        assert_eq!(fault.to_string(), "path: the vehicle can't turn at this speed");
    }

    #[test]
    fn each_leg_has_its_own_limit_for_the_course_rate() {
        let mut follower = follower();
        follower.start(north(), speed(10.0), half_a_radian()).unwrap();
        let north_course = follower.update(&at(0.0, 0.0), seconds(0.1)).unwrap().course;
        follower.start(east(), speed(10.0), radians_per_second(2.0)).unwrap();
        // For 0.1 s, and on from the course of the last leg.
        let turned = follower.update(&at(0.0, 0.0), seconds(0.1)).unwrap().course - north_course;
        assert!((turned.get::<angle::radian>() - 0.2).abs() < 1e-12, "{turned:?}");
    }

    /// In metres, for a vehicle that is `turned` radians further on an orbit of 50 m than at its start.
    fn remaining(follower: &mut PathFollower<IntegralLineOfSight<f64>>, turned: f64) -> Option<f64> {
        let now = at(50.0 * turned.cos(), 50.0 * turned.sin());
        let setpoint = follower.update(&now, seconds(0.1)).unwrap();
        setpoint.remaining.map(|remaining| remaining.get::<length::meter>())
    }

    #[test]
    fn an_orbit_ends_after_its_turns() {
        let around = |turns| orbit_with_turns(point(0.0, 0.0, 100.0), 50.0, turns);
        let mut follower = follower();
        follower.start(around(None), speed(10.0), half_a_radian()).unwrap();
        assert_eq!(remaining(&mut follower, 0.0), None);

        // It begins to count anew, and back the wrong way counts too, also from the start.
        follower.start(around(Some(1.5)), speed(10.0), half_a_radian()).unwrap();
        for turned in [0.0, -0.5, 1.0, 0.5, 2.5, 4.5, 6.5, 8.5, 9.5] {
            let expected = (1.5 * TAU - turned) * 50.0;
            let found = remaining(&mut follower, turned).unwrap();
            assert!((found - expected).abs() < 1e-9, "{found} m and not {expected} m");
        }
    }
}
