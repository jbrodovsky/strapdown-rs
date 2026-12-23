//! How a fixed-wing flies each [`Manoeuvre`] of a mission.
//!
//! | Manoeuvre | What the aircraft does | When it is over |
//! |---|---|---|
//! | Wait | It lies on its launcher, with the motor off and the surfaces centred | The commander says so |
//! | Take-off | The same, until it feels the launch. Then it climbs straight ahead with its wings level | At the height of the place, wherever it is by then |
//! | Line | It follows the line | Past its end |
//! | Loiter | It flies to a circle round the place, and along it to the right | When it has been on the circle for the time |
//! | Climb | It climbs in a circle round the place | At its height |
//! | Land | A circle, a slope against the wind, a flare. The [`landing`](super::landing) module has the details | It stands still |
//! | Descend | It glides with the motor off and the wings level, and flares above the ground | It stands still |
//!
//! **Near the ground, an aircraft must not turn.** So whatever it is told, it first climbs straight ahead to the
//! [turning height](FixedWingProcedures::turning_height). This is also what happens to a landing that is broken off by a
//! hold or a return: full throttle, wings level, up and away. No circle is flown lower than that either.
//!
//! **Launch the aircraft only when it is in the stage of its [take-off](Manoeuvre::TakeOff).** While it still waits for
//! its navigation, it doesn't look for a launch, and its motor stays off.

use orientate::vehicle::wrap_angle;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::time;

use super::landing::{Landing, Touchdown};
use super::wind::Wind;
use super::{FixedWing, FixedWingActuators, FixedWingCommand, FixedWingProcedures};
use crate::{
    Allocated, AttitudeThrust, ControlFault, FlightState, Instruction, Leg, Manoeuvre, Manoeuvres, PathPoint,
    PathSetpoint, Progress, Situation, TorqueThrust, Turn, Vehicle,
};

/// A [`FixedWing`] that can fly whole missions, from its launcher to a landing on its belly.
///
/// The [module](self) says how it flies each manoeuvre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedWingPilot {
    aircraft: FixedWing,
    procedures: FixedWingProcedures,
    /// What it has noticed since it was launched.
    wind: Wind,
}

/// What a [`FixedWingPilot`] remembers during a manoeuvre.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FixedWingMemory {
    is_launched: bool,
    /// It has been above the turning height.
    may_turn: bool,
    on_the_circle_since: Option<Time>,
    landing: Option<Landing>,
    descent: Option<Touchdown>,
}

/// What [`Manoeuvres::fly`] returns.
pub(super) type Told = (Instruction<FixedWingCommand, FixedWingActuators>, Progress);

impl FixedWingPilot {
    /// An `aircraft` that flies its manoeuvres as `procedures` say.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault::Setting`] that names the number of `procedures` that can't work.
    pub fn new(aircraft: FixedWing, procedures: FixedWingProcedures) -> Result<Self, ControlFault> {
        procedures.check(&aircraft)?;
        Ok(Self {
            aircraft,
            procedures,
            wind: Wind::default(),
        })
    }

    /// The motor off, and the surfaces centred.
    fn stay() -> Told {
        let off = FixedWingActuators::default();
        (Instruction::Actuators(off), Progress::OnTheGround)
    }

    fn climb_out(&self) -> Told {
        let airspeed = self.procedures.airspeed;
        let climb_out = FixedWingCommand::ClimbOut { airspeed };
        (Instruction::Command(climb_out), Progress::InTheAir)
    }

    /// A circle to the right, for ever. Its height is at least the turning height, also if a hold was asked for just
    /// above the ground.
    fn circle(&self, center: PathPoint, radius: Length, now: &Situation) -> Leg {
        let lowest = now.start.height + self.procedures.turning_height;
        let height = center.height.max(lowest);
        Leg::Orbit {
            center: PathPoint { height, ..center },
            radius,
            direction: Turn::Right,
            turns: None,
        }
    }

    fn follow(&self, leg: Leg, is_over: bool) -> Told {
        let speed = self.procedures.airspeed;
        (Instruction::Follow { leg, speed }, over_or_not(is_over))
    }

    /// A launch is a push that lasts. The aircraft feels it as the speed that is left of it: a short bump leaves
    /// little, however hard it was.
    fn take_off(&self, to: PathPoint, now: &Situation, memory: &mut FixedWingMemory) -> Told {
        let forward_speed = (now.state.attitude.inverse() * now.state.velocity).si().x;
        memory.is_launched |= forward_speed > self.procedures.launch_speed.value;
        if !memory.is_launched {
            return Self::stay();
        }
        let (climb_out, _) = self.climb_out();
        (climb_out, over_or_not(now.state.height >= to.height))
    }

    /// The time counts from the moment on when the aircraft is on the circle and flies along it. It comes from anywhere,
    /// and often from the centre.
    fn loiter(&self, circle: Leg, duration: Option<Time>, now: &Situation, memory: &mut FixedWingMemory) -> Told {
        if now.setpoint.is_some_and(|setpoint| self.is_on(&setpoint, &now.state)) {
            memory.on_the_circle_since.get_or_insert(now.elapsed);
        }
        let since = memory.on_the_circle_since;
        let is_over = since
            .zip(duration)
            .is_some_and(|(since, duration)| now.elapsed - since >= duration);
        self.follow(circle, is_over)
    }

    /// Whether the aircraft is on its leg and flies along it, rather than across.
    fn is_on(&self, leg: &PathSetpoint, now: &FlightState) -> bool {
        let velocity = now.velocity.si();
        let off_course = wrap_angle(libm::atan2(velocity.y, velocity.x) - leg.leg_course.value);
        leg.cross_track.abs() <= self.procedures.on_the_circle
            && off_course.abs() <= self.procedures.along_the_circle.value
    }

    fn land(&self, place: PathPoint, now: &Situation, memory: &mut FixedWingMemory) -> Told {
        let procedures = &self.procedures;
        let landing = memory
            .landing
            .get_or_insert_with(|| Landing::new(place, self.landing_course(now), procedures));
        landing.go_on(now, procedures)
    }

    /// Against the wind, or as it was launched if there is little wind or none is known.
    fn landing_course(&self, now: &Situation) -> Angle {
        let against_the_wind = self.wind.course_against_it(self.procedures.landing.least_wind);
        against_the_wind.unwrap_or(now.start_heading)
    }

    fn descend(&self, now: &Situation, memory: &mut FixedWingMemory) -> Told {
        let procedure = &self.procedures.landing;
        let airspeed = procedure.airspeed;
        let glide = Instruction::Command(FixedWingCommand::Glide { airspeed });
        memory
            .descent
            .get_or_insert_with(|| Touchdown::on_ground_at(now.start.height))
            .go_on((glide, Progress::InTheAir), now, procedure)
    }

    /// Refuses a loiter that is so tight that wind would carry the aircraft off its circle.
    fn check_loiter(&self, radius: Length, height: Length) -> Result<(), ControlFault> {
        // The comparison is false for a radius that is no number.
        if radius >= self.least_radius_at(height)? * self.procedures.room_to_circle {
            Ok(())
        } else {
            Err(ControlFault::Path("the circle is too tight for the aircraft in wind"))
        }
    }

    /// Refuses one of the aircraft's own circles only if it can't fly that at all.
    fn check_own_circle(&self, height: Length) -> Result<(), ControlFault> {
        if self.procedures.circle_radius >= self.least_radius_at(height)? {
            Ok(())
        } else {
            Err(ControlFault::Path(
                "the air is too thin up there for the aircraft's circles",
            ))
        }
    }

    /// The radius of the tightest circle at this height, in still air.
    fn least_radius_at(&self, height: Length) -> Result<Length, ControlFault> {
        let airspeed = self.airspeed_at(height)?;
        let course_rate = self.aircraft.max_course_rate(airspeed, height)?;
        Ok(airspeed * Time::new::<time::second>(1.0 / course_rate.value))
    }

    /// Refuses a line that is steeper than the aircraft can climb or descend in still air.
    fn check_line(&self, from: PathPoint, to: PathPoint) -> Result<(), ControlFault> {
        let highest = from.height.max(to.height);
        let airspeed = self.airspeed_at(highest)?;
        let length = libm::hypot((to.north - from.north).value, (to.east - from.east).value);
        let climb_rate = airspeed * ((to.height - from.height).value / length);
        if climb_rate > self.aircraft.max_climb_rate(airspeed, highest)? {
            Err(ControlFault::Path("the line climbs more steeply than the aircraft can"))
        } else if -climb_rate > self.aircraft.max_descent_rate(airspeed, highest)? {
            Err(ControlFault::Path(
                "the line descends more steeply than the aircraft can",
            ))
        } else {
            Ok(())
        }
    }

    /// Refuses a landing whose slope is too steep.
    fn check_landing(&self, place: PathPoint) -> Result<(), ControlFault> {
        let landing = &self.procedures.landing;
        let height = place.height + landing.circle_height;
        self.check_own_circle(height)?;
        let sink_rate = landing.airspeed * (landing.circle_height / landing.slope_length).value;
        if sink_rate > self.aircraft.max_descent_rate(landing.airspeed, height)? {
            return Err(ControlFault::Path(
                "the slope of the landing is steeper than the aircraft can descend",
            ));
        }
        Ok(())
    }

    /// Whether the aircraft is above the turning height. A range finder knows that best, but one that is stuck would keep
    /// the aircraft from ever turning. So three times that height above the start is enough, whatever it says.
    fn is_high_enough_to_turn(&self, above_the_start: Length, above_ground: Option<Length>) -> bool {
        let turning_height = self.procedures.turning_height;
        above_ground.unwrap_or(above_the_start) >= turning_height || above_the_start >= turning_height * 3.0
    }

    /// The airspeed of all manoeuvres, if the aircraft can fly it at this height.
    fn airspeed_at(&self, height: Length) -> Result<Velocity, ControlFault> {
        let airspeed = self.procedures.airspeed;
        let range = self.aircraft.min_airspeed(height)?..=self.aircraft.max_airspeed(height)?;
        if range.contains(&airspeed) {
            Ok(airspeed)
        } else {
            Err(ControlFault::Path("the air is too thin up there for the aircraft"))
        }
    }
}

const fn over_or_not(is_over: bool) -> Progress {
    if is_over { Progress::Done } else { Progress::InTheAir }
}

impl Manoeuvres for FixedWingPilot {
    type Memory = FixedWingMemory;

    fn fly(&self, manoeuvre: &Manoeuvre, now: &Situation, memory: &mut FixedWingMemory) -> Told {
        let above_the_start = now.state.height - now.start.height;
        memory.may_turn |= self.is_high_enough_to_turn(above_the_start, now.height_above_ground);
        match *manoeuvre {
            Manoeuvre::Wait => Self::stay(),
            Manoeuvre::TakeOff { to } => self.take_off(to, now, memory),
            Manoeuvre::Descend => self.descend(now, memory),
            // All others begin with a turn.
            _ if !memory.may_turn => self.climb_out(),
            Manoeuvre::Line { from, to } => {
                let remaining = now.setpoint.and_then(|setpoint| setpoint.remaining);
                let is_past_the_end = remaining.is_some_and(|remaining| remaining <= Length::default());
                self.follow(Leg::Line { from, to }, is_past_the_end)
            }
            Manoeuvre::Loiter {
                center,
                radius,
                duration,
            } => {
                let radius = radius.unwrap_or(self.procedures.circle_radius);
                self.loiter(self.circle(center, radius, now), duration, now, memory)
            }
            Manoeuvre::Climb { to } => {
                let circle = self.circle(to, self.procedures.circle_radius, now);
                self.follow(circle, now.state.height >= to.height)
            }
            Manoeuvre::Land { place } => self.land(place, now, memory),
        }
    }

    fn check(&self, manoeuvre: &Manoeuvre) -> Result<(), ControlFault> {
        match *manoeuvre {
            Manoeuvre::Wait | Manoeuvre::Descend => Ok(()),
            Manoeuvre::TakeOff { to } => self.airspeed_at(to.height).map(drop),
            Manoeuvre::Line { from, to } => self.check_line(from, to),
            Manoeuvre::Loiter {
                center,
                radius: Some(radius),
                ..
            } => self.check_loiter(radius, center.height),
            Manoeuvre::Loiter { center, .. } => self.check_own_circle(center.height),
            Manoeuvre::Climb { to } => self.check_own_circle(to.height),
            Manoeuvre::Land { place } => self.check_landing(place),
        }
    }
}

impl Vehicle for FixedWingPilot {
    type Command = FixedWingCommand;
    type Actuators = FixedWingActuators;

    fn attitude_and_thrust(
        &mut self,
        command: &FixedWingCommand,
        now: &FlightState,
        elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault> {
        let wanted = self.aircraft.obey(command, now, elapsed)?;
        if let Some(airspeed) = self.aircraft.measured_airspeed(now) {
            self.wind.notice(now, airspeed, elapsed.get::<time::second>());
        }
        Ok(wanted)
    }

    fn allocate(
        &mut self,
        demand: &TorqueThrust,
        now: &FlightState,
    ) -> Result<Allocated<FixedWingActuators>, ControlFault> {
        self.aircraft.allocate(demand, now)
    }

    fn max_course_rate(&self, airspeed: Velocity, height: Length) -> Result<AngularVelocity, ControlFault> {
        self.aircraft.max_course_rate(airspeed, height)
    }

    fn check_airspeed(&self, now: &FlightState) -> Result<(), ControlFault> {
        self.aircraft.check_airspeed(now)
    }
}

#[cfg(test)]
mod tests {
    use super::{FixedWingMemory, FixedWingPilot};
    use crate::testing::{meters, seconds};
    use crate::{
        ControlFault, FixedWing, FixedWingCommand, FixedWingProcedures, FlightState, Instruction, Leg, Manoeuvre,
        Manoeuvres, PathPoint, PathSetpoint, Progress, Situation, Vehicle, aerosonde,
    };
    use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Pressure, Velocity};
    use strapdown::uom::si::{angle, pressure, velocity};
    use strapdown::{Micros, RollPitchHeading, Rot, Vec3};

    fn pilot_with(procedures: FixedWingProcedures) -> Result<FixedWingPilot, ControlFault> {
        let aircraft = FixedWing::new(&aerosonde::properties(), &aerosonde::response()).unwrap();
        FixedWingPilot::new(aircraft, procedures)
    }

    fn pilot() -> FixedWingPilot {
        pilot_with(aerosonde::procedures()).unwrap()
    }

    /// A point above the start, which is 200 m above the ellipsoid.
    fn point(north: f64, east: f64, height: f64) -> PathPoint {
        PathPoint {
            north: meters(north),
            east: meters(east),
            height: meters(200.0 + height),
        }
    }

    /// An aircraft at this height above the start, that flies to the north at `speed` in m/s.
    fn at(height: f64, speed: f64, elapsed: f64) -> Situation {
        Situation {
            state: FlightState {
                time: Micros(0),
                position: Vec3::zeros(),
                velocity: Vec3::north_east_down::<velocity::meter_per_second>(speed, 0.0, 0.0),
                attitude: Rot::level_north(),
                rate: Vec3::zeros(),
                height: point(0.0, 0.0, height).height,
                dynamic_pressure: None,
            },
            setpoint: None,
            height_above_ground: None,
            height_deviation: meters(0.0),
            start: point(0.0, 0.0, 0.0),
            start_heading: Angle::new::<angle::degree>(90.0),
            elapsed: seconds(elapsed),
        }
    }

    /// It flies along its leg if the course of that is 0 degrees.
    fn beside_the_leg(now: &Situation, cross_track: f64, leg_course: f64) -> Situation {
        let leg_course = Angle::new::<angle::degree>(leg_course);
        let setpoint = PathSetpoint {
            closest: point(0.0, 0.0, 100.0),
            cross_track: meters(cross_track),
            remaining: None,
            leg_course,
            course: leg_course,
            course_rate: AngularVelocity::default(),
            speed: Velocity::default(),
            climb_rate: Velocity::default(),
        };
        Situation {
            setpoint: Some(setpoint),
            ..*now
        }
    }

    /// What it is told, in words.
    fn fly(manoeuvre: &Manoeuvre, now: &Situation, memory: &mut FixedWingMemory) -> (&'static str, Progress) {
        let (told, progress) = pilot().fly(manoeuvre, now, memory);
        let words = match told {
            Instruction::Actuators(_) => "off",
            Instruction::Follow {
                leg: Leg::Line { .. }, ..
            } => "line",
            Instruction::Follow { .. } => "circle",
            Instruction::Command(FixedWingCommand::ClimbOut { .. }) => "climb out",
            Instruction::Command(FixedWingCommand::Glide { .. }) => "glide",
            Instruction::Command(_) => "something else",
        };
        (words, progress)
    }

    const TAKE_OFF_HEIGHT: f64 = 60.0;

    fn take_off() -> Manoeuvre {
        let to = point(0.0, 0.0, TAKE_OFF_HEIGHT);
        Manoeuvre::TakeOff { to }
    }

    #[test]
    fn it_waits_for_a_launch_and_not_for_a_bump() {
        let mut memory = FixedWingMemory::default();
        let mut told = |height, speed| fly(&take_off(), &at(height, speed, 0.0), &mut memory);
        assert_eq!(told(0.0, 0.0), ("off", Progress::OnTheGround));
        assert_eq!(told(0.0, 5.0), ("off", Progress::OnTheGround));
        assert_eq!(told(0.0, -20.0), ("off", Progress::OnTheGround));
        assert_eq!(told(0.0, 0.0), ("off", Progress::OnTheGround));

        assert_eq!(told(0.5, 12.5), ("climb out", Progress::InTheAir));
        // A gust against it doesn't stop the motor.
        assert_eq!(told(3.0, 11.0), ("climb out", Progress::InTheAir));
        assert_eq!(told(TAKE_OFF_HEIGHT - 0.1, 25.0), ("climb out", Progress::InTheAir));
        assert_eq!(told(TAKE_OFF_HEIGHT + 0.1, 25.0), ("climb out", Progress::Done));
    }

    #[test]
    fn a_take_off_goes_on_in_the_air_after_a_hold() {
        let told = fly(&take_off(), &at(40.0, 25.0, 0.0), &mut FixedWingMemory::default());
        assert_eq!(told, ("climb out", Progress::InTheAir));
    }

    #[test]
    fn it_does_not_turn_near_the_ground() {
        let (from, to) = (point(0.0, 0.0, 60.0), point(500.0, 0.0, 60.0));
        let line = Manoeuvre::Line { from, to };
        let hold = Manoeuvre::Loiter {
            center: from,
            radius: None,
            duration: None,
        };
        for (manoeuvre, leg) in [
            (line, "line"),
            (hold, "circle"),
            (Manoeuvre::Climb { to }, "circle"),
            (Manoeuvre::Land { place: from }, "circle"),
        ] {
            let mut memory = FixedWingMemory::default();
            assert_eq!(fly(&manoeuvre, &at(1.0, 20.0, 0.0), &mut memory).0, "climb out");
            assert_eq!(fly(&manoeuvre, &at(19.0, 25.0, 0.0), &mut memory).0, "climb out");
            assert_eq!(fly(&manoeuvre, &at(21.0, 25.0, 0.0), &mut memory).0, leg);
            // Once it was high enough, a gust doesn't send it back.
            assert_eq!(fly(&manoeuvre, &at(18.0, 25.0, 0.0), &mut memory).0, leg);

            // The range finder knows better how high it is.
            let above_a_hill = Situation {
                height_above_ground: Some(meters(5.0)),
                ..at(40.0, 25.0, 0.0)
            };
            assert_eq!(
                fly(&manoeuvre, &above_a_hill, &mut FixedWingMemory::default()).0,
                "climb out"
            );
            // But not for ever, because it may be stuck.
            let much_higher = Situation {
                height_above_ground: Some(meters(5.0)),
                ..at(61.0, 25.0, 0.0)
            };
            assert_eq!(fly(&manoeuvre, &much_higher, &mut FixedWingMemory::default()).0, leg);
        }
    }

    #[test]
    fn the_time_of_a_loiter_begins_on_the_circle() {
        let loiter = Manoeuvre::Loiter {
            center: point(0.0, 0.0, 100.0),
            radius: Some(meters(120.0)),
            duration: Some(seconds(60.0)),
        };
        let mut memory = FixedWingMemory::default();
        let mut progress = |cross_track, leg_course, elapsed| {
            let now = beside_the_leg(&at(100.0, 25.0, elapsed), cross_track, leg_course);
            fly(&loiter, &now, &mut memory).1
        };
        assert_eq!(progress(-120.0, 0.0, 0.0), Progress::InTheAir);
        assert_eq!(progress(-50.0, 0.0, 70.0), Progress::InTheAir);
        // It flies across the circle.
        assert_eq!(progress(-1.0, 20.0, 75.0), Progress::InTheAir);
        assert_eq!(progress(-1.0, 2.0, 80.0), Progress::InTheAir);
        // It counts on, wherever the wind blows it.
        assert_eq!(progress(4.0, 8.0, 139.0), Progress::InTheAir);
        assert_eq!(progress(4.0, 8.0, 140.5), Progress::Done);
    }

    /// It was armed with its nose to the east, and flies that way at 25 m/s through the air.
    #[test]
    fn it_lands_against_the_wind_or_as_it_was_launched() {
        let course_in = |[north, east]: [f64; 2], airspeed: Option<f64>| {
            let mut pilot = pilot();
            let heading = Angle::new::<angle::degree>(90.0);
            let now = at(50.0, 0.0, 0.0);
            let state = FlightState {
                velocity: Vec3::north_east_down::<velocity::meter_per_second>(north, 25.0 + east, 0.0),
                attitude: Rot::from_roll_pitch_heading(RollPitchHeading {
                    heading,
                    ..RollPitchHeading::default()
                }),
                dynamic_pressure: airspeed.map(|airspeed| {
                    // The density at 250 m, as in the standard atmosphere.
                    Pressure::new::<pressure::pascal>(1.196 * airspeed * airspeed / 2.0)
                }),
                ..now.state
            };
            let climb_out = FixedWingCommand::ClimbOut {
                airspeed: Velocity::new::<velocity::meter_per_second>(25.0),
            };
            pilot.attitude_and_thrust(&climb_out, &state, seconds(0.02)).unwrap();
            pilot.landing_course(&now).get::<angle::degree>()
        };
        // The wind blows to the south, so it lands to the north.
        assert!(course_in([-6.0, 0.0], Some(25.0)).abs() < 2.0);
        // There is too little of it, or nobody knows.
        assert!((course_in([-1.0, 0.0], Some(25.0)) - 90.0).abs() < 1e-9);
        assert!((course_in([-6.0, 0.0], None) - 90.0).abs() < 1e-9);
    }

    #[test]
    fn it_can_fly_the_demo_mission() {
        let from = point(0.0, 0.0, 60.0);
        let to = point(800.0, 300.0, 100.0);
        let loiter = Manoeuvre::Loiter {
            center: to,
            // The design's 120 m would be too tight.
            radius: Some(meters(200.0)),
            duration: Some(seconds(60.0)),
        };
        let place = point(0.0, 0.0, 0.0);
        for manoeuvre in [
            Manoeuvre::Wait,
            take_off(),
            Manoeuvre::Line { from, to },
            loiter,
            Manoeuvre::Climb { to },
            Manoeuvre::Land { place },
            Manoeuvre::Descend,
        ] {
            assert_eq!(pilot().check(&manoeuvre), Ok(()), "{manoeuvre:?}");
        }
    }

    fn refusal(manoeuvre: &Manoeuvre) -> &'static str {
        match pilot().check(manoeuvre) {
            Err(ControlFault::Path(reason)) => reason,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn it_refuses_what_it_cannot_fly() {
        let loiter = |radius: f64, height: f64| Manoeuvre::Loiter {
            center: point(0.0, 0.0, height),
            radius: Some(meters(radius)),
            duration: None,
        };
        // The least radius is 44.8 m at sea level, and 4 times that is asked for.
        assert!(refusal(&loiter(175.0, -200.0)).contains("too tight"));
        assert_eq!(pilot().check(&loiter(185.0, -200.0)), Ok(()));
        assert!(refusal(&loiter(f64::NAN, 100.0)).contains("too tight"));
        // At 25 m/s, the wing carries it up to a height of 3.7 km.
        assert!(refusal(&loiter(1000.0, 5000.0)).contains("too thin"));

        let line = |climb: f64| Manoeuvre::Line {
            from: point(0.0, 0.0, 100.0),
            to: point(1000.0, 0.0, 100.0 + climb),
        };
        assert_eq!(pilot().check(&line(150.0)), Ok(()));
        assert!(refusal(&line(300.0)).contains("climbs more steeply"));
        assert_eq!(pilot().check(&line(-60.0)), Ok(()));
        let from_high_up = Manoeuvre::Line {
            from: point(0.0, 0.0, 700.0),
            to: point(1000.0, 0.0, 100.0),
        };
        assert!(refusal(&from_high_up).contains("descends more steeply"));

        let mut steep = aerosonde::procedures();
        steep.landing.slope_length = meters(120.0);
        let land = Manoeuvre::Land {
            place: point(0.0, 0.0, 0.0),
        };
        let refused = pilot_with(steep).unwrap().check(&land);
        assert!(
            matches!(refused, Err(ControlFault::Path(reason)) if reason.contains("steeper")),
            "{refused:?}"
        );
    }

    #[test]
    fn it_refuses_numbers_that_cannot_work() {
        let refused = |change: fn(&mut FixedWingProcedures)| {
            let mut procedures = aerosonde::procedures();
            change(&mut procedures);
            match pilot_with(procedures) {
                Err(ControlFault::Setting(what)) => what,
                other => panic!("{other:?}"),
            }
        };
        let nan = Length::default() / 0.0 * 0.0;
        assert!(nan.is_nan());
        assert!(refused(|numbers| numbers.turning_height = Length::default()).contains("turning_height"));
        assert!(refused(|numbers| numbers.landing.flare_time = seconds(f64::NAN)).contains("flare_time"));
        assert!(refused(|numbers| numbers.landing.float = meters(-1.0)).contains("float"));
        assert!(refused(|numbers| numbers.room_to_circle = 0.9).contains("room_to_circle"));
        assert!(refused(|numbers| numbers.airspeed *= 0.8).contains("stall speed"));
        assert!(refused(|numbers| numbers.landing.circle_height = meters(15.0)).contains("circle_height"));
    }
}
