//! An armed vehicle, from the first moment to the last: which manoeuvre it flies now, and what the autopilot is told.

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::{
    Body, Estimator, Geodetic, Ltp, MeasurementReport, Micros, NavHealth, RangeSample, Rot, SensorEvent, SensorSample,
    StartState, TangentPlane,
};

use crate::route::Route;
use crate::{
    AttitudeLaw, Autopilot, AutopilotConfig, CommanderConfig, ControlFault, CourseLaw, Doubts, Failure, FlightState,
    FromPath, Instruction, LASTING_DOUBT, Leg, Manoeuvre, Manoeuvres, Mode, Output, PathFollower, PathPoint, Progress,
    Situation, Stage, Status,
};

/// How old a reading of the range finder may be. A vehicle that lands at 1 m/s comes 0.3 m closer to the ground in this
/// time.
const OLDEST_RANGE: Micros = Micros(300_000);

/// What an armed vehicle is doing, and how it is getting on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Armed {
    /// How far the flight is.
    pub stage: Stage,
    /// Whether the vehicle says that it stands on the ground. Then it can be disarmed.
    pub is_on_the_ground: bool,
    /// Where it is and how it moves, from its start. `None` while the autopilot's [`Status::state`] has a failure.
    pub state: Option<FlightState>,
    /// What can't be trusted of that.
    pub doubts: Doubts,
    /// The vehicle asked for a leg that can't be followed. It goes on with what it did before.
    pub instruction: Option<Failure>,
    /// How the autopilot is getting on.
    pub autopilot: Status,
}

/// How a flight ends.
#[derive(Debug, Clone, Copy)]
pub(crate) enum End {
    /// The vehicle is down.
    Landed,
    /// It hasn't taken off, because of these doubts.
    GaveUp(Doubts),
}

/// The parts of an autopilot that each flight begins with.
#[derive(Debug, Clone)]
pub(crate) struct Parts<L, A, V> {
    pub(crate) follower: PathFollower<L>,
    pub(crate) attitude_law: A,
    pub(crate) vehicle: V,
}

/// A stage that was interrupted, and for how long it had been going on.
#[derive(Debug, Clone, Copy)]
struct Held {
    stage: Stage,
    elapsed: Micros,
}

/// An armed vehicle.
pub(crate) struct Flight<E, L, A, V: Manoeuvres> {
    autopilot: Autopilot<E, L, A, V>,
    health: NavHealth,
    doubts: Doubts,
    route: Route,
    stage: Stage,
    /// When the manoeuvre began. If it was held in between, that is later by as much.
    begun: Micros,
    memory: V::Memory,
    /// The leg that the autopilot was given for this manoeuvre, if that was the last instruction.
    leg: Option<(Leg, Velocity)>,
    instruction: Option<Failure>,
    /// While the vehicle holds: what it goes on with.
    held: Option<Held>,
    is_on_the_ground: bool,
    /// Where the vehicle was armed.
    start: PathPoint,
    /// Where it is, or was when that was known last.
    place: PathPoint,
    /// When the range finder measured last, and how far away the ground was.
    range: Option<(Micros, Length)>,
    /// What the autopilot said in the last step.
    state: Option<FlightState>,
    status: Status,
}

impl<E, L, A, V: Manoeuvres> Flight<E, L, A, V> {
    /// How far it is.
    pub(crate) const fn stage(&self) -> &Stage {
        &self.stage
    }

    pub(crate) const fn is_on_the_ground(&self) -> bool {
        self.is_on_the_ground
    }
}

impl<E, L, A, V> Flight<E, L, A, V>
where
    E: Estimator,
    L: CourseLaw,
    A: AttitudeLaw,
    V: Manoeuvres,
    V::Command: FromPath,
{
    /// Arms a vehicle at `start` to fly `route`.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault`] if a setting or the start can't be used.
    pub(crate) fn new(
        estimator: E,
        parts: Parts<L, A, V>,
        config: &CommanderConfig<V::Actuators>,
        start: &StartState,
        route: &Route,
    ) -> Result<Self, ControlFault> {
        let origin = Geodetic::from_ecef(&start.position)?;
        let health = NavHealth::new(config.health_limits, &estimator.solution())?;
        let mut doubts = Doubts::default();
        doubts.update(&health, start.time);
        let autopilot_config = AutopilotConfig {
            plane: TangentPlane::new(origin),
            start_actuators: config.actuators_off,
            samples_per_command: config.samples_per_command,
        };
        let Parts {
            follower,
            attitude_law,
            vehicle,
        } = parts;
        let start_place = PathPoint::start(origin.height());
        Ok(Self {
            autopilot: Autopilot::new(estimator, follower, attitude_law, vehicle, autopilot_config)?,
            health,
            doubts,
            stage: route.first(),
            route: *route,
            begun: start.time,
            memory: V::Memory::default(),
            leg: None,
            instruction: None,
            held: None,
            is_on_the_ground: true,
            start: start_place,
            place: start_place,
            range: None,
            state: None,
            status: Status::default(),
        })
    }

    pub(crate) const fn estimator(&self) -> &E {
        self.autopilot.estimator()
    }

    /// Begins `mode` where the vehicle is.
    pub(crate) fn begin_mode(&mut self, mode: Mode, now: Micros) {
        self.held = (mode == Mode::Hold).then(|| Held {
            stage: self.stage,
            elapsed: self.elapsed(now),
        });
        self.begin(self.route.begin(mode, self.stage.item, self.place), now);
    }

    /// Goes on with what is held.
    pub(crate) fn go_on(&mut self, now: Micros) {
        if let Some(Held { stage, elapsed }) = self.held.take() {
            self.begin(stage, now);
            self.begun = now.since(elapsed).unwrap_or(now);
        }
    }

    fn begin(&mut self, stage: Stage, now: Micros) {
        self.stage = stage;
        self.begun = now;
        self.memory = V::Memory::default();
        self.leg = None;
        self.instruction = None;
    }

    fn elapsed(&self, now: Micros) -> Micros {
        now.since(self.begun).unwrap_or_default()
    }

    /// Decides what the autopilot should do in the step at the time `now`, from what is known since the last one. This
    /// says whether the flight is over.
    ///
    /// If a manoeuvre is over, the next one begins, but the vehicle is asked for its instruction only in the next step.
    pub(crate) fn decide(&mut self, now: Micros) -> Option<End> {
        let waits = self.stage.manoeuvre == Manoeuvre::Wait;
        let is_trusted = !self.doubts.concern(self.stage.mode.needs());
        if waits && !is_trusted && self.elapsed(now) >= LASTING_DOUBT {
            return Some(End::GaveUp(self.doubts));
        }

        let state = self.state?;
        let progress = self.fly(state, now);
        self.is_on_the_ground = waits || progress == Progress::OnTheGround;
        let is_over = if waits { is_trusted } else { progress == Progress::Done };
        if is_over {
            let Some(next) = self.route.next(&self.stage) else {
                return Some(End::Landed);
            };
            self.begin(next, now);
        }
        None
    }

    /// Asks the vehicle how to fly the present manoeuvre, and tells the autopilot.
    fn fly(&mut self, state: FlightState, now: Micros) -> Progress {
        let situation = Situation {
            state,
            // Without a leg, it is still that of the manoeuvre before.
            setpoint: self.status.setpoint.filter(|_| self.leg.is_some()),
            height_above_ground: self.height_above_ground(&state, now),
            start: self.start,
            elapsed: self.elapsed(now).as_time(),
        };
        let vehicle = self.autopilot.vehicle();
        let (instruction, progress) = vehicle.fly(&self.stage.manoeuvre, &situation, &mut self.memory);
        self.instruct(instruction, now);
        progress
    }

    fn instruct(&mut self, instruction: Instruction<V::Command, V::Actuators>, now: Micros) {
        let leg = match instruction {
            // The autopilot would start the same leg afresh.
            Instruction::Follow { leg, speed } if self.leg == Some((leg, speed)) => return,
            Instruction::Follow { leg, speed } => Some((leg, speed)),
            Instruction::Command(command) => {
                self.autopilot.command(command);
                None
            }
            Instruction::Actuators(actuators) => {
                self.autopilot.set_actuators(actuators);
                None
            }
        };
        let followed = leg.map_or(Ok(()), |(leg, speed)| self.autopilot.follow(leg, speed));
        self.instruction = followed.err().map(|fault| Failure { since: now, fault });
        self.leg = leg;
    }

    /// Goes through the autopilot once, and looks how far its estimator can be trusted.
    pub(crate) fn step(
        &mut self,
        now: Micros,
        events: &[SensorEvent],
        report: &mut dyn FnMut(MeasurementReport),
    ) -> (V::Actuators, Armed) {
        let Self { autopilot, health, .. } = self;
        let Output {
            actuators,
            state,
            status,
        } = autopilot.step(now, events, &mut |measurement| {
            health.add_report(&measurement);
            report(measurement);
        });
        health.add_solution(&autopilot.estimator().solution());
        self.doubts.update(&self.health, now);
        self.note_range(now, events);
        self.place = state.as_ref().map_or(self.place, PathPoint::of);
        self.state = state;
        self.status = status;
        (actuators, self.status())
    }

    const fn status(&self) -> Armed {
        Armed {
            stage: self.stage,
            is_on_the_ground: self.is_on_the_ground,
            state: self.state,
            doubts: self.doubts,
            instruction: self.instruction,
            autopilot: self.status,
        }
    }

    /// Keeps the last good reading of the range finder.
    fn note_range(&mut self, now: Micros, events: &[SensorEvent]) {
        let newest = events.iter().rev().find_map(|event| match event.sample {
            SensorSample::Range(RangeSample { distance, .. }) if event.measured_at <= now && distance.is_finite() => {
                Some((event.measured_at, distance))
            }
            _ => None,
        });
        self.range = newest.or(self.range);
    }

    fn height_above_ground(&self, state: &FlightState, now: Micros) -> Option<Length> {
        let (measured_at, distance) = self.range?;
        let is_new = now.since(measured_at).is_some_and(|age| age <= OLDEST_RANGE);
        height_of_range(distance, &state.attitude).filter(|_| is_new)
    }
}

/// How high a vehicle is above flat ground if its range finder, which looks along the body's down axis, sees that at
/// this `distance`. `None` if it doesn't look down.
fn height_of_range(distance: Length, attitude: &Rot<Body, Ltp>) -> Option<Length> {
    let down_axis = attitude.raw() * Vector3::z();
    let cosine_of_tilt = down_axis.z;
    (cosine_of_tilt > 0.0).then(|| distance * cosine_of_tilt)
}

#[cfg(test)]
mod tests {
    use super::{Length, height_of_range};
    use crate::testing::meters;
    use strapdown::uom::si::angle;
    use strapdown::uom::si::f64::Angle;
    use strapdown::{RollPitchHeading, Rot};

    #[test]
    fn a_tilted_range_finder_looks_farther_than_the_vehicle_is_high() {
        let height = |roll, pitch| {
            let attitude = RollPitchHeading {
                roll: Angle::new::<angle::degree>(roll),
                pitch: Angle::new::<angle::degree>(pitch),
                heading: Angle::new::<angle::degree>(70.0),
            };
            height_of_range(meters(10.0), &Rot::from_roll_pitch_heading(attitude))
        };
        let is_near = |height: Option<Length>, expected| (height.unwrap() - meters(expected)).abs() < meters(1e-9);
        assert!(is_near(height(0.0, 0.0), 10.0));
        assert!(is_near(height(60.0, 0.0), 5.0));
        assert!(is_near(height(0.0, -60.0), 5.0));
        assert_eq!(height(120.0, 0.0), None);
    }
}
