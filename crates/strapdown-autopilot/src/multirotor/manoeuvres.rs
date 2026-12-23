//! How a multirotor takes off, flies along lines, hovers and lands.
//!
//! A [`Commander`](crate::Commander) says which [`Manoeuvre`] is next, and a [`MultirotorPilot`] flies it:
//!
//! | Manoeuvre | What the vehicle does | It is over |
//! |---|---|---|
//! | `Wait` | It stands with its motors idle. | when the commander says so |
//! | `TakeOff`, `Climb` | It goes straight up, or straight down. | when it has come to rest at the height |
//! | `Line` | It follows the line and stops at the end. | when it has come to rest there |
//! | `Loiter` | It hovers over the place, whatever the radius is. | when the time is up |
//! | `Land` | It goes over the place, at the height that it has, and comes down there. | when it stands |
//! | `Descend` | It comes down level, wherever the wind takes it. | when it stands |
//!
//! # How it comes down
//!
//! 1. **It sinks quickly while the ground is far away, and slowly near it.** The ground is near when either the range
//!    finder or the navigation says that it could be. So a range finder that fails, or reads too much, doesn't make it
//!    hit the ground fast.
//! 2. **When it doesn't sink, it lets go:** it stays level, and its thrust carries only a small part of its weight. In
//!    the air it falls, and sinks again within a tenth of a second. A gust can hold it up for a moment, but only the
//!    ground can carry it.
//! 3. **When it has let go and still doesn't move up or down for half a second, it stands on the ground.** The motors
//!    go to idle, and the landing is over. A bounce or a gust that lifts it starts the half second anew.
//!
//! These numbers are those of an x500, from [`x500::manoeuvres`](crate::x500::manoeuvres). The numbers of a vehicle are
//! all in [`MultirotorManoeuvres`].

use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Time, Velocity};
use strapdown::uom::si::{angle, force, length, velocity};
use strapdown::{RollPitchHeading, Rot, Vec3};

use super::{GRAVITY, LEAST_THRUST, Multirotor, TrajectoryPoint, is_below};
use crate::{
    Allocated, AttitudeThrust, ControlFault, FlightState, FromPath, Instruction, Leg, Manoeuvre, Manoeuvres, PathPoint,
    PathSetpoint, Progress, Situation, TorqueThrust, Vehicle,
};

/// How many standard deviations of the height count as the most that it can be off. In a normal distribution, 1 in 740
/// is farther off to one side.
const MOST_DEVIATIONS: f64 = 3.0;

/// The most of its weight that a vehicle may carry when it lets go. With half, it falls with half of gravity.
const MOST_LET_GO_THRUST: f64 = 0.5;

/// The numbers with which a multirotor flies its manoeuvres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultirotorManoeuvres {
    /// How fast the motors turn while the vehicle waits on the ground.
    pub idle_speed: AngularVelocity,
    /// For how long the vehicle counts as on the ground when it takes off. So long, it can be disarmed, but not asked to
    /// hold or land.
    pub lift_off_time: Time,
    /// How fast it climbs. It also sinks this fast on its way to a place that is lower.
    pub climb_speed: Velocity,
    /// The speed over the ground along a line.
    pub line_speed: Velocity,
    /// How long before the end of a line it begins to stop.
    pub braking_distance: Length,
    /// It has arrived when it is closer to a place than this, over the ground and in height, and slower than
    /// `arrival_speed`.
    pub arrival_distance: Length,
    /// How slow it has to be to have arrived, over the ground and up or down.
    pub arrival_speed: Velocity,
    /// How fast it sinks in a landing while the ground is far away.
    pub descent_speed: Velocity,
    /// Closer to the ground than this, it only takes off and lands. It sinks at `landing_speed`, and goes up to this
    /// height before it holds or goes to the side.
    ///
    /// If the navigation says how high it is, it could be lower by three standard deviations, and that is what counts.
    pub landing_height: Length,
    /// How fast it sinks near the ground, and so how hard it touches down.
    pub landing_speed: Velocity,
    /// How fast it goes back to its place at most while it sinks at `landing_speed`. When a fix moves the position that
    /// the navigation shows, the vehicle leans over to follow it, and this keeps it from touching the ground like that.
    pub landing_side_speed: Velocity,
    /// If it sinks more slowly than this in a landing, something holds it up, and it lets go. It has to be more than the
    /// velocity of the navigation can be off.
    pub least_sink_rate: Velocity,
    /// The part of its weight that the thrust carries when it lets go. What is left has to be enough to keep it level.
    pub let_go_thrust: f64,
    /// For how long the ground has to carry it until the landing is over.
    pub touchdown_time: Time,
}

/// What a [`MultirotorPilot`] can be told to do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MultirotorCommand {
    /// Be at this point of a trajectory, and move with it.
    Fly(TrajectoryPoint),
    /// Stay level, and sink this fast. This needs no position, and the vehicle drifts with the wind.
    Sink(Velocity),
    /// Stay level, and carry only this part of the weight. On the ground the vehicle then stands firmly, and in the air
    /// it falls.
    LetGo(f64),
}

impl FromPath for MultirotorCommand {
    fn from_path(setpoint: &PathSetpoint, now: &FlightState) -> Self {
        Self::Fly(TrajectoryPoint::from_path(setpoint, now))
    }
}

/// Flies a [`Multirotor`] through the manoeuvres of a mission. The [module](self) says how.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultirotorPilot {
    control: Multirotor,
    numbers: MultirotorManoeuvres,
}

/// What a [`MultirotorPilot`] remembers during a manoeuvre.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MultirotorMemory {
    beginning: Option<Beginning>,
    /// On a line: whether it stops at the end. In a landing: whether it comes down.
    is_there: bool,
    /// In a landing: since when it has neither sunk nor been lifted.
    still_since: Option<Time>,
}

/// How a manoeuvre began.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Beginning {
    place: PathPoint,
    heading: Angle,
    /// How much higher it has to be to hover.
    too_low_by: Length,
}

type Order = Instruction<MultirotorCommand, [AngularVelocity; 4]>;

impl MultirotorPilot {
    /// A pilot that flies the vehicle of `control` with these `numbers`.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault::Setting`] that names the number that can't work:
    ///
    /// - one that is not finite or not more than zero,
    /// - a climb or a descent that is faster than the [approach speed](super::MultirotorResponse::approach_speed) of the
    ///   vehicle, or a line that is faster than it [flies](Multirotor::max_airspeed),
    /// - speeds of a landing that aren't in their order: `least_sink_rate`, `landing_speed`, `descent_speed`,
    /// - a `let_go_thrust` with which the vehicle would hardly fall, or not be level for long.
    pub fn new(control: Multirotor, numbers: MultirotorManoeuvres) -> Result<Self, ControlFault> {
        check_that_all_are_positive(&numbers)?;
        check_that_it_can_fly_them(&control, &numbers)?;
        Ok(Self { control, numbers })
    }
}

impl Manoeuvres for MultirotorPilot {
    type Memory = MultirotorMemory;

    fn fly(&self, manoeuvre: &Manoeuvre, now: &Situation, memory: &mut MultirotorMemory) -> (Order, Progress) {
        let beginning = *memory.beginning.get_or_insert_with(|| self.beginning(now));
        match *manoeuvre {
            Manoeuvre::Wait => (self.idle(), Progress::OnTheGround),
            Manoeuvre::TakeOff { to } => self.take_off(to.height, &beginning, now),
            Manoeuvre::Climb { to } => self.climb(&to, beginning.heading, now),
            Manoeuvre::Line { from, to } => self.fly_line(from, to, now, &mut memory.is_there),
            Manoeuvre::Loiter { center, duration, .. } => self.hover(&center, duration, &beginning, now),
            Manoeuvre::Land { place } => self.land(&place, &beginning, now, memory),
            Manoeuvre::Descend => self.descend(now, memory),
        }
    }

    /// A multirotor can hover anywhere, so only a line can be too much for it.
    fn check(&self, manoeuvre: &Manoeuvre) -> Result<(), ControlFault> {
        let Manoeuvre::Line { from, to } = manoeuvre else {
            return Ok(());
        };
        let speed = self.numbers.line_speed;
        let time = length_of(from, to) / speed;
        if (to.height - from.height).abs() > self.control.max_climb_rate(speed) * time {
            return Err(ControlFault::Path("the line is too steep for the climb rate"));
        }
        Ok(())
    }
}

/// The manoeuvres.
impl MultirotorPilot {
    /// It goes straight up from the place where it stands, and not from the one where it was armed. They are the same,
    /// but the navigation has learned better since then, by a metre or so. A vehicle that goes to the side while it lifts
    /// off trips over its own feet.
    fn take_off(&self, height: Length, beginning: &Beginning, now: &Situation) -> (Order, Progress) {
        let to = PathPoint {
            height,
            ..beginning.place
        };
        let (order, progress) = self.climb(&to, beginning.heading, now);
        if now.elapsed < self.numbers.lift_off_time {
            (order, Progress::OnTheGround)
        } else {
            (order, progress)
        }
    }

    fn climb(&self, to: &PathPoint, heading: Angle, now: &Situation) -> (Order, Progress) {
        let has_arrived = self.is_over(to, now) && self.is_at_height(to.height, now);
        (self.go_to(to, heading, now), done_if(has_arrived))
    }

    /// It stops at the end of each line, because it doesn't know what comes next.
    fn fly_line(&self, from: PathPoint, to: PathPoint, now: &Situation, stops: &mut bool) -> (Order, Progress) {
        let remaining = now.setpoint.and_then(|setpoint| setpoint.remaining);
        *stops |= remaining.is_some_and(|remaining| remaining < self.numbers.braking_distance);
        if *stops {
            return self.climb(&to, course_of(&from, &to), now);
        }
        let follow = Instruction::Follow {
            leg: Leg::Line { from, to },
            speed: self.numbers.line_speed,
        };
        (follow, Progress::InTheAir)
    }

    /// A loiter of a mission is at the height that the mission says. It has a duration, and a hold hasn't. A hold can be
    /// asked for at any moment, also close to the ground.
    fn hover(
        &self,
        center: &PathPoint,
        duration: Option<Time>,
        beginning: &Beginning,
        now: &Situation,
    ) -> (Order, Progress) {
        let Some(duration) = duration else {
            let above = higher(center, beginning.too_low_by);
            return (self.go_to(&above, beginning.heading, now), Progress::InTheAir);
        };
        let order = self.go_to(center, beginning.heading, now);
        (order, done_if(now.elapsed >= duration))
    }

    fn land(
        &self,
        place: &PathPoint,
        beginning: &Beginning,
        now: &Situation,
        memory: &mut MultirotorMemory,
    ) -> (Order, Progress) {
        memory.is_there |= self.is_over(place, now);
        if memory.is_there {
            let sink_rate = self.sink_rate(place.height, now);
            let place = if sink_rate == self.numbers.landing_speed {
                self.on_the_way_to(place, now)
            } else {
                *place
            };
            let sink = straight_up(&place, -sink_rate, beginning.heading, now);
            return self.come_down(MultirotorCommand::Fly(sink), now, memory);
        }
        let there = PathPoint {
            height: beginning.place.height,
            ..*place
        };
        let above = higher(&there, beginning.too_low_by);
        (self.go_to(&above, beginning.heading, now), Progress::InTheAir)
    }

    /// It could lean against the wind with what it has learned of it, or stop with the velocity that it knows. But
    /// without a position, both get worse with time, and level it never gets faster than the wind. In simulation, an x500
    /// that came down from 60 m in 6 m/s of wind, 20 s after its last fix, touched the ground at 7 m/s (median of 40
    /// flights) when it stayed level, at 5 m/s when it leaned, and at 8 m/s when it tried to stop. A minute after the
    /// last fix, it was 7, 10 and 12 m/s.
    fn descend(&self, now: &Situation, memory: &mut MultirotorMemory) -> (Order, Progress) {
        let sink_rate = self.sink_rate(now.start.height, now);
        self.come_down(MultirotorCommand::Sink(sink_rate), now, memory)
    }

    /// The end of every landing: steps 2 and 3 of the [module](self).
    fn come_down(&self, sink: MultirotorCommand, now: &Situation, memory: &mut MultirotorMemory) -> (Order, Progress) {
        let sink_rate = meters_per_second(now.state.velocity.si().z);
        let sinks = sink_rate >= self.numbers.least_sink_rate;
        let rises = -sink_rate >= self.numbers.landing_speed;
        if sinks || rises {
            memory.still_since = None;
        }
        if sinks {
            return (Instruction::Command(sink), Progress::InTheAir);
        }
        let still_since = *memory.still_since.get_or_insert(now.elapsed);
        if now.elapsed - still_since >= self.numbers.touchdown_time {
            return (self.idle(), Progress::Done);
        }
        let let_go = MultirotorCommand::LetGo(self.numbers.let_go_thrust);
        (Instruction::Command(let_go), Progress::InTheAir)
    }
}

/// What the manoeuvres are made of.
impl MultirotorPilot {
    fn beginning(&self, now: &Situation) -> Beginning {
        let too_low_by = self.numbers.landing_height - least_height_above(now.start.height, now);
        Beginning {
            place: PathPoint::of(&now.state),
            heading: heading_of(&now.state),
            // Whatever a broken range finder says, the vehicle isn't below the ground.
            too_low_by: too_low_by.max(Length::default()).min(self.numbers.landing_height),
        }
    }

    fn idle(&self) -> Order {
        Instruction::Actuators([self.numbers.idle_speed; 4])
    }

    /// Goes to `place` and stays there. Far from its height, it climbs or sinks at the climb speed.
    fn go_to(&self, place: &PathPoint, heading: Angle, now: &Situation) -> Order {
        let fastest = self.numbers.climb_speed;
        // This is how the control of the position comes to a height, too.
        let climb_rate = (place.height - now.state.height) / self.control.position_time;
        let climb_rate = climb_rate.max(-fastest).min(fastest);
        Instruction::Command(MultirotorCommand::Fly(straight_up(place, climb_rate, heading, now)))
    }

    /// A place on the way to `place`, to which the vehicle goes at the side speed of a landing.
    fn on_the_way_to(&self, place: &PathPoint, now: &Situation) -> PathPoint {
        let here = PathPoint::of(&now.state);
        let farthest = self.numbers.landing_side_speed * self.control.position_time;
        let way = (place.ground() - here.ground()).cap_magnitude(farthest.value);
        PathPoint {
            north: here.north + Length::new::<length::meter>(way.x),
            east: here.east + Length::new::<length::meter>(way.y),
            height: place.height,
        }
    }

    /// Whether it has come to rest above or below `place`.
    fn is_over(&self, place: &PathPoint, now: &Situation) -> bool {
        let speed = meters_per_second(now.state.velocity.si().xy().norm());
        length_of(&PathPoint::of(&now.state), place) < self.numbers.arrival_distance
            && speed < self.numbers.arrival_speed
    }

    /// Whether it has come to rest at `height`, wherever that is.
    fn is_at_height(&self, height: Length, now: &Situation) -> bool {
        let climb_rate = meters_per_second(now.state.velocity.si().z.abs());
        (height - now.state.height).abs() < self.numbers.arrival_distance && climb_rate < self.numbers.arrival_speed
    }

    /// How fast to come down to the ground, which should be at this height. This is step 1 of the [module](self).
    fn sink_rate(&self, ground: Length, now: &Situation) -> Velocity {
        if least_height_above(ground, now) < self.numbers.landing_height {
            self.numbers.landing_speed
        } else {
            self.numbers.descent_speed
        }
    }
}

fn higher(place: &PathPoint, by: Length) -> PathPoint {
    PathPoint {
        height: place.height + by,
        ..*place
    }
}

const fn done_if(is_over: bool) -> Progress {
    if is_over { Progress::Done } else { Progress::InTheAir }
}

/// The least that the vehicle can be above the ground, if both the range finder and the navigation may be wrong. The
/// ground should be at this height.
fn least_height_above(ground: Length, now: &Situation) -> Length {
    let by_navigation = now.state.height - ground - MOST_DEVIATIONS * now.height_deviation;
    now.height_above_ground
        .map_or(by_navigation, |by_range| by_range.min(by_navigation))
}

/// Over `place`, straight up at this `climb_rate` from the height that the vehicle has now, or down if it is negative.
fn straight_up(place: &PathPoint, climb_rate: Velocity, heading: Angle, now: &Situation) -> TrajectoryPoint {
    let down = now.state.position.si().z;
    TrajectoryPoint {
        position: Vec3::north_east_down::<length::meter>(place.north.value, place.east.value, down),
        velocity: Vec3::north_east_down::<velocity::meter_per_second>(0.0, 0.0, -climb_rate.value),
        acceleration: Vec3::zeros(),
        heading,
    }
}

/// How far it is over the ground from one place to the other.
fn length_of(from: &PathPoint, to: &PathPoint) -> Length {
    Length::new::<length::meter>((to.ground() - from.ground()).norm())
}

fn course_of(from: &PathPoint, to: &PathPoint) -> Angle {
    let way = to.ground() - from.ground();
    Angle::new::<angle::radian>(libm::atan2(way.y, way.x))
}

fn heading_of(now: &FlightState) -> Angle {
    now.attitude.roll_pitch_heading().heading
}

fn meters_per_second(speed: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(speed)
}

fn check_that_all_are_positive(numbers: &MultirotorManoeuvres) -> Result<(), ControlFault> {
    let MultirotorManoeuvres {
        idle_speed,
        lift_off_time,
        climb_speed,
        line_speed,
        braking_distance,
        arrival_distance,
        arrival_speed,
        descent_speed,
        landing_height,
        landing_speed,
        landing_side_speed,
        least_sink_rate,
        let_go_thrust,
        touchdown_time,
    } = numbers;
    for (number, reason) in [
        (idle_speed.value, "idle_speed isn't a positive number"),
        (lift_off_time.value, "lift_off_time isn't a positive number"),
        (climb_speed.value, "climb_speed isn't a positive number"),
        (line_speed.value, "line_speed isn't a positive number"),
        (braking_distance.value, "braking_distance isn't a positive number"),
        (arrival_distance.value, "arrival_distance isn't a positive number"),
        (arrival_speed.value, "arrival_speed isn't a positive number"),
        (descent_speed.value, "descent_speed isn't a positive number"),
        (landing_height.value, "landing_height isn't a positive number"),
        (landing_speed.value, "landing_speed isn't a positive number"),
        (landing_side_speed.value, "landing_side_speed isn't a positive number"),
        (least_sink_rate.value, "least_sink_rate isn't a positive number"),
        (*let_go_thrust, "let_go_thrust isn't a positive number"),
        (touchdown_time.value, "touchdown_time isn't a positive number"),
    ] {
        if !number.is_finite() || number <= 0.0 {
            return Err(ControlFault::Setting(reason));
        }
    }
    Ok(())
}

/// Refuses numbers with which the vehicle would fall behind, never touch down or not notice it.
fn check_that_it_can_fly_them(control: &Multirotor, numbers: &MultirotorManoeuvres) -> Result<(), ControlFault> {
    let approach_speed = control.approach_speed.value;
    let least_thrust = LEAST_THRUST * control.max_thrust / (control.mass * GRAVITY);
    let reason = if is_below(approach_speed, numbers.climb_speed.value) {
        "climb_speed is more than the approach_speed"
    } else if is_below(approach_speed, numbers.descent_speed.value) {
        "descent_speed is more than the approach_speed"
    } else if is_below(control.max_airspeed().value, numbers.line_speed.value) {
        "line_speed is more than max_airspeed"
    } else if numbers.landing_speed > numbers.descent_speed {
        "landing_speed is more than descent_speed"
    } else if numbers.least_sink_rate >= numbers.landing_speed {
        "least_sink_rate is not less than landing_speed"
    } else if is_below(numbers.let_go_thrust, least_thrust) {
        "let_go_thrust is less than 10 % of the thrust of all motors"
    } else if numbers.let_go_thrust > MOST_LET_GO_THRUST {
        "let_go_thrust is more than half of the weight"
    } else {
        return Ok(());
    };
    Err(ControlFault::Setting(reason))
}

impl Vehicle for MultirotorPilot {
    type Command = MultirotorCommand;
    /// The speed of each motor, as for a [`Multirotor`].
    type Actuators = [AngularVelocity; 4];

    fn attitude_and_thrust(
        &mut self,
        command: &MultirotorCommand,
        now: &FlightState,
        elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault> {
        match *command {
            MultirotorCommand::Fly(point) => self.control.attitude_and_thrust(&point, now, elapsed),
            MultirotorCommand::Sink(rate) => {
                let wanted = self.control.attitude_and_thrust(&sinking(rate, now), now, elapsed)?;
                Ok(level(wanted.thrust, now))
            }
            MultirotorCommand::LetGo(part_of_weight) => {
                let weight = Force::new::<force::newton>(self.control.mass * GRAVITY);
                Ok(level(part_of_weight * weight, now))
            }
        }
    }

    fn allocate(
        &mut self,
        demand: &TorqueThrust,
        now: &FlightState,
    ) -> Result<Allocated<[AngularVelocity; 4]>, ControlFault> {
        self.control.allocate(demand, now)
    }

    fn max_course_rate(&self, speed: Velocity, height: Length) -> Result<AngularVelocity, ControlFault> {
        self.control.max_course_rate(speed, height)
    }
}

/// Where the vehicle is, and with the velocity that it has, but sinking at `rate`.
fn sinking(rate: Velocity, now: &FlightState) -> TrajectoryPoint {
    TrajectoryPoint {
        position: now.position,
        velocity: Vec3::from_si(now.velocity.si().xy().push(rate.value)),
        acceleration: Vec3::zeros(),
        heading: heading_of(now),
    }
}

/// Upright, with this `thrust` and the present heading.
fn level(thrust: Force, now: &FlightState) -> AttitudeThrust {
    let attitude = RollPitchHeading {
        heading: heading_of(now),
        ..RollPitchHeading::default()
    };
    AttitudeThrust {
        attitude: Rot::from_roll_pitch_heading(attitude),
        rate: Vec3::zeros(),
        thrust,
    }
}
