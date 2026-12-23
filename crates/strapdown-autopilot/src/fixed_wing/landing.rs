//! How a fixed-wing lands: from wherever it is in the air to a stop on its belly.
//!
//! # The way down
//!
//! Seen from above, a circle leads into one straight line against the wind. Seen from the side, that line is a slope:
//!
//! ```text
//!        __
//!      /    \                           circle
//!     |  +   |  <- circle_radius        -------.
//!      \ __ /                                    `-._     slope
//!          -------------------> x                     `-._
//!          |-- slope_length --|                           `--.___  flare, slide
//!          <- the wind        the place                          x
//! ```
//!
//! | Phase | What the aircraft does | What ends it |
//! |---|---|---|
//! | Circle | It flies to a circle beside the slope, and round it until it has the height at which the slope begins | It is at the circle and at its height, and points along the slope |
//! | Slope | It flies down a straight line to the place, at a set airspeed | It sinks as fast as the flare allows at this height |
//! | Flare | Motor off, wings level. The lower it is, the slower it sinks | It hasn't sunk for a moment, so the ground carries it |
//! | Slide | The same, on the ground | It stands still, or must have stopped by now. The landing is over |
//!
//! All numbers are in the [`FixedWingProcedures`], most of them in the part for the [landing](LandingProcedure).
//!
//! # The flare
//!
//! It is one law for the sink rate:
//!
//! ```text
//! sink rate = touchdown sink rate + height above the ground / flare time
//! ```
//!
//! So the aircraft gets slower and slower down, and still arrives at the ground. The flare begins by itself where the
//! slope meets this law. With the numbers of the Aerosonde, the slope goes down at 2.6 m/s, and the law allows that
//! down to 2.9 m. If the aircraft sinks faster, as in a gust or with the wind from behind, the flare begins higher.
//!
//! The motor is off in the flare, so the aircraft loses 2.5 m/s of its airspeed every second. That is why the flare
//! must be short, and why the slope is flown well above the stall speed.
//!
//! # Where the ground is
//!
//! The range finder says how high the aircraft is above the ground. Readings that put the ground more than 2 m elsewhere
//! than before only count once they have agreed with each other for 0.2 s, and one of zero never does. **A sensor that
//! sticks at a small distance begins the flare too early,** and nothing breaks that off. If it stops, the ground stays
//! where it was last seen. If it has never seen the ground, the ground is at the height of the place, and the landing is
//! as hard as the navigation's height is wrong.
//!
//! # Into the wind
//!
//! The course of the slope is set once, when the landing begins, and the `wind` module says how the aircraft knows the
//! wind. It isn't corrected later: an aircraft that has turned into the slope should land.

use orientate::vehicle::wrap_angle;
use strapdown::uom::si::f64::{Angle, Length, Time, Velocity};
use strapdown::uom::si::velocity;

use super::manoeuvres::Told;
use super::{FixedWingCommand, FixedWingProcedures, LandingProcedure};
use crate::{Instruction, Leg, PathPoint, Progress, Situation, Turn};

/// A landing that is under way.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Landing {
    circle: Leg,
    slope: Leg,
    /// The course of the slope.
    course: Angle,
    is_on_the_slope: bool,
    touchdown: Touchdown,
}

impl Landing {
    /// A landing at `place`, flying on `course` at the end.
    pub(super) fn new(place: PathPoint, course: Angle, procedures: &FixedWingProcedures) -> Self {
        let (procedure, radius) = (&procedures.landing, procedures.circle_radius);
        let length = procedure.slope_length;
        let slope_start = PathPoint {
            height: place.height + procedure.circle_height,
            ..beside(place, course, -procedure.float - length, Length::default())
        };
        // A line levels off at its end. This one goes on into the ground, as far below it as it began above it, so that
        // an aircraft that a gust has lifted still comes down.
        let end_in_the_ground = PathPoint {
            height: place.height - procedure.circle_height,
            ..beside(slope_start, course, length + length, Length::default())
        };
        Self {
            // A circle to the right, whose centre is to the right of the slope's start, touches the slope there.
            circle: Leg::Orbit {
                center: beside(slope_start, course, Length::default(), radius),
                radius,
                direction: Turn::Right,
                turns: None,
            },
            slope: Leg::Line {
                from: slope_start,
                to: end_in_the_ground,
            },
            course,
            is_on_the_slope: false,
            touchdown: Touchdown::on_ground_at(place.height),
        }
    }

    /// What to do now, and how far the landing has got.
    pub(super) fn go_on(&mut self, now: &Situation, procedures: &FixedWingProcedures) -> Told {
        let procedure = &procedures.landing;
        self.is_on_the_slope |= self.is_lined_up(now, procedure);
        if !self.is_on_the_slope {
            let (leg, speed) = (self.circle, procedures.airspeed);
            return (Instruction::Follow { leg, speed }, Progress::InTheAir);
        }
        let (leg, speed) = (self.slope, procedure.airspeed);
        let down_the_slope = (Instruction::Follow { leg, speed }, Progress::InTheAir);
        self.touchdown.go_on(down_the_slope, now, procedure)
    }

    /// Whether the aircraft can go over from the circle to the slope: it is where the one touches the other, and it has
    /// the height of both.
    fn is_lined_up(&self, now: &Situation, procedure: &LandingProcedure) -> bool {
        now.setpoint.is_some_and(|on_the_circle| {
            let above = now.state.height - on_the_circle.closest.height;
            let still_to_turn = wrap_angle((self.course - on_the_circle.leg_course).value);
            on_the_circle.cross_track.abs() <= procedure.line_up_error
                && above.abs() <= procedure.line_up_error
                && (0.0..=procedure.roll_out.value).contains(&still_to_turn)
        })
    }
}

/// The point that is so far `ahead` of `place` and to the `right` of it, for somebody who looks along `course`.
fn beside(place: PathPoint, course: Angle, ahead: Length, right: Length) -> PathPoint {
    let (sine, cosine) = libm::sincos(course.value);
    PathPoint {
        north: place.north + ahead * cosine - right * sine,
        east: place.east + ahead * sine + right * cosine,
        ..place
    }
}

/// The end of every way down: flare, touch the ground, slide, stand still.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Touchdown {
    phase: Phase,
    /// The height of the ground above the ellipsoid, as far as the aircraft knows.
    ground: Length,
    doesnt_sink: Lasting,
    stands_still: Lasting,
    /// Since when it has been sliding.
    touched_at: Option<Time>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Too high for the flare.
    Above,
    Flare,
    Slide,
}

impl Touchdown {
    /// The ground is at `height` above the ellipsoid, until the range finder sees it.
    pub(super) const fn on_ground_at(height: Length) -> Self {
        Self {
            phase: Phase::Above,
            ground: height,
            doesnt_sink: Lasting(None),
            stands_still: Lasting(None),
            touched_at: None,
        }
    }

    /// What to do now, and how far the aircraft has got. It goes `on_down` until the flare begins.
    pub(super) fn go_on(&mut self, on_down: Told, now: &Situation, procedure: &LandingProcedure) -> Told {
        let height = self.height_above_ground(now);
        let velocity = now.state.velocity.si();
        let sink_rate = Velocity::new::<velocity::meter_per_second>(velocity.z);
        let speed = Velocity::new::<velocity::meter_per_second>(velocity.xy().norm());

        // The flare always asks the aircraft to sink. If it doesn't, something carries it.
        let doesnt_sink = self.phase == Phase::Flare && sink_rate < procedure.touchdown_sink_rate / 2.0;
        let is_carried = self.doesnt_sink.for_long(doesnt_sink, now.elapsed, procedure);
        // This counts in every phase. An aircraft that has come down on a hill is down, too.
        let stands_still = speed < procedure.standstill_speed;
        let mut has_stopped = self.stands_still.for_long(stands_still, now.elapsed, procedure);

        let flare_sink_rate = procedure.sink_rate_at(height);
        let must_flare = sink_rate >= flare_sink_rate || height <= procedure.latest_flare;
        self.phase = match self.phase {
            Phase::Above if must_flare => Phase::Flare,
            Phase::Flare if is_carried => Phase::Slide,
            phase => phase,
        };

        if self.phase == Phase::Slide {
            let touched_at = *self.touched_at.get_or_insert(now.elapsed);
            has_stopped |= now.elapsed - touched_at >= procedure.longest_slide;
        }

        let flare = Instruction::Command(FixedWingCommand::Flare {
            sink_rate: flare_sink_rate,
        });
        match self.phase {
            _ if has_stopped => (flare, Progress::Done),
            Phase::Above => on_down,
            Phase::Flare => (flare, Progress::Committed),
            Phase::Slide => (flare, Progress::OnTheGround),
        }
    }

    fn height_above_ground(&mut self, now: &Situation) -> Length {
        if let Some(height) = now.height_above_ground {
            self.ground = now.state.height - height;
        }
        now.state.height - self.ground
    }
}

/// Since when something has been so without a break.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Lasting(Option<Time>);

impl Lasting {
    /// Whether it has been so for the settling time. `is_so` says whether it is so `now`.
    fn for_long(&mut self, is_so: bool, now: Time, procedure: &LandingProcedure) -> bool {
        self.0 = is_so.then(|| self.0.unwrap_or(now));
        self.0.is_some_and(|since| now - since >= procedure.settling_time)
    }
}

#[cfg(test)]
mod tests {
    use super::{Landing, Touchdown, beside};
    use crate::testing::{meters, seconds};
    use crate::{
        FixedWingCommand, FixedWingProcedures, FlightState, Instruction, Leg, PathPoint, PathSetpoint, Progress,
        Situation, aerosonde,
    };
    use strapdown::nalgebra::Vector2;
    use strapdown::uom::si::f64::{Angle, AngularVelocity, Velocity};
    use strapdown::uom::si::{angle, velocity};
    use strapdown::{Micros, Rot, Vec3};

    /// Where it should land, 200 m above the ellipsoid.
    fn place() -> PathPoint {
        PathPoint {
            north: meters(300.0),
            east: meters(-100.0),
            height: meters(200.0),
        }
    }

    fn degrees(number: f64) -> Angle {
        Angle::new::<angle::degree>(number)
    }

    fn procedures() -> FixedWingProcedures {
        aerosonde::procedures()
    }

    /// An aircraft at this height above the place, that sinks at `sink_rate` and moves over the ground at `speed`, both
    /// in m/s. The range finder shows the height above the ground, if it works.
    fn at(height: f64, sink_rate: f64, speed: f64, range: Option<f64>, elapsed: f64) -> Situation {
        let state = FlightState {
            time: Micros(0),
            position: Vec3::zeros(),
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(speed, 0.0, sink_rate),
            attitude: Rot::level_north(),
            rate: Vec3::zeros(),
            height: place().height + meters(height),
            dynamic_pressure: None,
        };
        Situation {
            state,
            setpoint: None,
            height_above_ground: range.map(meters),
            height_deviation: meters(0.0),
            start: place(),
            start_heading: Angle::default(),
            elapsed: seconds(elapsed),
        }
    }

    /// What it is told by the end of a landing, in words.
    fn go_on(touchdown: &mut Touchdown, now: &Situation) -> (&'static str, Progress) {
        let on_down = Instruction::Command(FixedWingCommand::Glide {
            airspeed: Velocity::default(),
        });
        let (told, progress) = touchdown.go_on((on_down, Progress::InTheAir), now, &procedures().landing);
        let words = match told {
            Instruction::Command(FixedWingCommand::Flare { .. }) => "flare",
            _ => "on down",
        };
        (words, progress)
    }

    /// The circle touches the slope at its start, and is flown in the direction of the slope there.
    #[test]
    fn the_circle_leads_onto_the_slope() {
        let procedure = procedures().landing;
        for course in [0.0, 50.0, -130.0] {
            let landing = Landing::new(place(), degrees(course), &procedures());
            let (Leg::Orbit { center, radius, .. }, Leg::Line { from, to }) = (landing.circle, landing.slope) else {
                panic!("{landing:?}")
            };
            let ground = |point: PathPoint| Vector2::new(point.north.value, point.east.value);
            let along = Vector2::new(course.to_radians().cos(), course.to_radians().sin());
            let to_the_center = ground(center) - ground(from);
            assert!((to_the_center.norm() - radius.value).abs() < 1e-9);
            // To the right of the slope: the centre is reached by turning right.
            assert!((along.perp(&to_the_center) - radius.value).abs() < 1e-9);
            assert_eq!(center.height, from.height);

            // In the middle of the slope is the ground, short of the place and in line with it.
            let middle = (ground(from) + ground(to)) / 2.0;
            let short = ground(place()) - middle;
            assert!((short - along * procedure.float.value).norm() < 1e-9);
            assert!((middle - ground(from) - along * procedure.slope_length.value).norm() < 1e-9);
            assert!(((from.height + to.height) / 2.0 - place().height).abs() < meters(1e-9));
        }
    }

    #[test]
    fn it_leaves_the_circle_only_at_the_slope_and_at_its_height() {
        let course = degrees(0.0);
        let leaves = |leg_course: f64, beside_it: f64, above: f64| {
            let mut landing = Landing::new(place(), course, &procedures());
            let mut now = at(50.0 + above, 0.0, 25.0, None, 0.0);
            let on_it = PathPoint {
                height: place().height + meters(50.0),
                ..place()
            };
            now.setpoint = Some(PathSetpoint {
                closest: on_it,
                cross_track: meters(beside_it),
                remaining: None,
                leg_course: degrees(leg_course),
                course: degrees(leg_course),
                course_rate: AngularVelocity::default(),
                speed: Velocity::default(),
                climb_rate: Velocity::default(),
            });
            let (told, _) = landing.go_on(&now, &procedures());
            matches!(
                told,
                Instruction::Follow {
                    leg: Leg::Line { .. },
                    ..
                }
            )
        };
        assert!(leaves(-5.0, 0.0, 0.0));
        assert!(leaves(-9.0, 9.0, -9.0));
        // Too early, and past it.
        assert!(!leaves(-11.0, 0.0, 0.0));
        assert!(!leaves(1.0, 0.0, 0.0));
        // Not on the circle yet, too high, too low.
        assert!(!leaves(-5.0, -11.0, 0.0));
        assert!(!leaves(-5.0, 0.0, 11.0));
        assert!(!leaves(-5.0, 0.0, -11.0));
    }

    /// The law allows 0.4 m/s and the height over 1.3 s: 2.7 m/s at 3 m.
    #[test]
    fn it_flares_when_it_sinks_faster_than_the_law_allows() {
        let first = |height, sink_rate| {
            let mut touchdown = Touchdown::on_ground_at(place().height);
            go_on(&mut touchdown, &at(height, sink_rate, 25.0, Some(height), 0.0)).0
        };
        assert_eq!(first(3.0, 2.6), "on down");
        assert_eq!(first(3.0, 2.8), "flare");
        assert_eq!(first(6.0, 5.1), "flare");
        // Near the ground it flares in any case.
        assert_eq!(first(1.9, 0.0), "flare");
    }

    #[test]
    fn it_stays_in_the_flare_in_rising_air() {
        let mut touchdown = Touchdown::on_ground_at(place().height);
        assert_eq!(go_on(&mut touchdown, &at(3.0, 3.0, 25.0, None, 0.0)).0, "flare");
        assert_eq!(go_on(&mut touchdown, &at(4.0, 1.0, 25.0, None, 0.1)).0, "flare");
    }

    /// The ground is 5 m higher than the place. After the range finder has stopped, it is still there.
    #[test]
    fn the_ground_is_where_the_range_finder_saw_it_last() {
        let mut touchdown = Touchdown::on_ground_at(place().height);
        assert_eq!(
            go_on(&mut touchdown, &at(20.0, 2.6, 25.0, Some(15.0), 0.0)).0,
            "on down"
        );
        assert_eq!(go_on(&mut touchdown, &at(8.1, 2.6, 25.0, None, 5.0)).0, "on down");
        assert_eq!(go_on(&mut touchdown, &at(7.0, 2.6, 25.0, None, 5.4)).0, "flare");

        // Without any reading, it is at the height of the place.
        let mut touchdown = Touchdown::on_ground_at(place().height);
        assert_eq!(go_on(&mut touchdown, &at(7.0, 2.6, 25.0, None, 0.0)).0, "on down");
    }

    #[test]
    fn it_is_down_when_it_does_not_sink_and_done_when_it_stands_still() {
        let mut touchdown = Touchdown::on_ground_at(place().height);
        let mut told = |sink_rate, speed, elapsed| go_on(&mut touchdown, &at(0.1, sink_rate, speed, None, elapsed)).1;
        assert_eq!(told(0.5, 20.0, 0.0), Progress::Committed);
        assert_eq!(told(0.1, 20.0, 1.0), Progress::Committed);
        assert_eq!(told(0.1, 19.0, 1.4), Progress::Committed);
        // It sinks once more, so the time starts anew.
        assert_eq!(told(0.3, 19.0, 1.45), Progress::Committed);
        assert_eq!(told(0.0, 18.0, 1.5), Progress::Committed);
        assert_eq!(told(0.0, 17.0, 2.1), Progress::OnTheGround);
        // A bounce doesn't lift it off again.
        assert_eq!(told(-0.5, 15.0, 2.2), Progress::OnTheGround);
        assert_eq!(told(0.0, 0.5, 6.0), Progress::OnTheGround);
        assert_eq!(told(0.0, 0.2, 6.5), Progress::Done);
    }

    /// Without GNSS, its speed may be wrong by many m/s.
    #[test]
    fn it_is_done_20_s_after_it_touched_the_ground() {
        let mut touchdown = Touchdown::on_ground_at(place().height);
        let mut told = |sink_rate, elapsed| go_on(&mut touchdown, &at(0.1, sink_rate, 15.0, None, elapsed)).1;
        assert_eq!(told(0.5, 0.0), Progress::Committed);
        assert_eq!(told(0.0, 1.0), Progress::Committed);
        assert_eq!(told(0.0, 1.5), Progress::OnTheGround);
        assert_eq!(told(0.0, 21.4), Progress::OnTheGround);
        assert_eq!(told(0.0, 21.5), Progress::Done);
    }

    /// It has come down on a hill, long before it would have flared.
    #[test]
    fn it_is_done_wherever_it_stands_still() {
        let mut touchdown = Touchdown::on_ground_at(place().height);
        let still = |elapsed| at(30.0, 0.0, 0.1, None, elapsed);
        assert_eq!(go_on(&mut touchdown, &still(0.0)).1, Progress::InTheAir);
        assert_eq!(go_on(&mut touchdown, &still(0.6)).1, Progress::Done);
    }

    #[test]
    fn beside_looks_along_the_course() {
        let east_of_it = beside(place(), degrees(90.0), meters(10.0), meters(2.0));
        assert!((east_of_it.east - meters(-90.0)).abs() < meters(1e-9));
        assert!((east_of_it.north - meters(298.0)).abs() < meters(1e-9));
    }
}
