//! The part that decides: when a vehicle may start, what it does next, and when it is down.
//!
//! A [`Commander`] is all that a program needs for whole flights. It is given sensor events with every IMU sample, like
//! an [`Autopilot`](crate::Autopilot), and a [`Request`] now and then.
//!
//! # The layers
//!
//! Each one knows only the one below it:
//!
//! ```text
//! Request       arm, disarm, hold, continue, return, land
//!    |          mode: what the vehicle says to that, as one table
//! Mode          take-off, mission, hold, return, land, descend
//!    |          route: which manoeuvre comes after which
//! Manoeuvre     wait, take off, line, loiter, climb, land, descend
//!    |          the vehicle: how to fly that from where it is, and whether it is over
//! Instruction   follow a leg, hold a command, set the actuators
//!    |          the autopilot
//! Actuators
//! ```
//!
//! The modules [`mode`](crate::mode), [`route`](crate::route) and [`manoeuvre`](crate::manoeuvre) have the details.
//!
//! # Disarmed
//!
//! The actuators are off. The events go to an [`Alignment`], which finds out where the vehicle is and how it stands.
//! There is no estimator yet: one that stands for long grows sure of what nothing has measured. With every step,
//! [`Disarmed::ready`] says all that still keeps the vehicle from being armed.
//!
//! # Armed
//!
//! [`Request::Arm`] makes an estimator from what the alignment has found, and puts the autopilot around it. Then the
//! mission begins by itself:
//!
//! 1. The vehicle waits with its motors idle until the position and all else that a take-off needs can be trusted. With
//!    a fix every second, that takes 2 to 3 s.
//! 2. It flies one manoeuvre after the other.
//! 3. When it has landed, it disarms, and begins to align again.
//!
//! **As long as it hasn't left the ground, it can give up.** If something that a take-off needs has been doubted for
//! [`LASTING_DOUBT`](crate::LASTING_DOUBT), it disarms, and [`Disarmed::gave_up`] says why. That also holds for an
//! aircraft that stands on its launcher, ready for its launch.
//!
//! **If you launch an aircraft, look at its [`Armed`] first:** at the [`stage`](Armed::stage), which has to have come
//! to [`Manoeuvre::TakeOff`](crate::Manoeuvre::TakeOff), and at the [`doubts`](Armed::doubts), of which there should be
//! none. While it still waits, or once it has given up, its motor doesn't start.
//!
//! In each step, the commander decides first what to do, from what was known after the last step, and then the
//! autopilot does it. So a decision is one IMU sample old.
//!
//! In the air, the commander reports what can't be trusted ([`Armed::doubts`]) and which parts fail
//! ([`Armed::autopilot`]). Most of that changes nothing. When it gets serious, the vehicle returns, comes down or
//! switches its motors off, and [`Armed::failsafe`] says why. The module [`failsafe`](crate::failsafe) has the table.
//!
//! **Call the step from a clock, and not only when a sample comes.** Without a call, nobody notices that the IMU is
//! silent, and an x500 turns over within a tenth of a second.

use core::fmt;

use strapdown::uom::si::f64::Length;
use strapdown::{Alignment, Estimator, HealthLimits, MeasurementReport, Micros, NavError, SensorEvent, StartState};

use crate::flight::{End, Flight, Parts};
use crate::mode::{Activity, Decision, answer};
use crate::route::Route;
use crate::{
    Armed, AttitudeLaw, ControlFault, CourseLaw, Doubts, Failure, Fences, FromPath, Manoeuvres, Mission, NotReady,
    Obstacle, PathFollower, Refusal, Request, arming,
};

/// The settings of a [`Commander`]. `A` is what the vehicle's actuators are set to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommanderConfig<A> {
    /// What the actuators are set to while the vehicle is disarmed.
    pub actuators_off: A,
    /// The one of the autopilot: [`AutopilotConfig::samples_per_command`](crate::AutopilotConfig::samples_per_command).
    pub samples_per_command: u32,
    /// From when on the navigation isn't trusted.
    pub health_limits: HealthLimits,
    /// From when on it is lost, and the vehicle comes down: [`lost_limits`](crate::lost_limits). In between, the vehicle
    /// doesn't take off, but flies on.
    pub lost_limits: HealthLimits,
    /// How high above the start a [return](crate::Mode::Return) is flown at least.
    pub return_height: Length,
}

/// What [`Commander::step`] gives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommanderOutput<A> {
    /// What the actuators should do until the next step.
    pub actuators: A,
    /// What the vehicle is doing.
    pub status: CommanderStatus,
}

/// What a vehicle is doing. This is all that someone at a screen, or a log, needs to know.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CommanderStatus {
    /// It is disarmed.
    Disarmed(Disarmed),
    /// It is armed.
    Armed(Armed),
}

/// How a disarmed vehicle is getting on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Disarmed {
    /// Whether it can be armed now, or all that keeps it from that.
    pub ready: Result<(), NotReady>,
    /// The first event of this step that the alignment refused. After an IMU sample that it refuses, it starts over.
    pub event: Option<NavError>,
    /// If the vehicle gave up its last take-off, what it couldn't trust. This stays until it is armed again.
    pub gave_up: Option<Doubts>,
    /// If the last flight ended because a part failed, how that was. **The vehicle may have been in the air.** This stays
    /// until it is armed again.
    pub failed: Option<Failure>,
}

/// Commands a vehicle through whole flights, from disarmed to disarmed. The [module](self) says how.
///
/// `E`, `L`, `A` and `V` are the parts of an [`Autopilot`](crate::Autopilot), and `F` makes the estimator for each
/// flight.
pub struct Commander<E, L, A, V: Manoeuvres, F> {
    alignment: Alignment,
    make_estimator: F,
    /// As good as new. Each flight gets a copy.
    parts: Parts<L, A, V>,
    config: CommanderConfig<V::Actuators>,
    mission: Option<Mission>,
    fences: Fences,
    /// What the fences say to the mission.
    crossed_fence: Option<Obstacle>,
    /// `None` while the vehicle is disarmed.
    flight: Option<Flight<E, L, A, V>>,
    gave_up: Option<Doubts>,
    failed: Option<Failure>,
    /// The time of the last step.
    now: Micros,
}

impl<E, L, A, V: Manoeuvres, F> fmt::Debug for Commander<E, L, A, V, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stage = self.flight.as_ref().map(Flight::stage);
        f.debug_struct("Commander")
            .field("now", &self.now)
            .field("stage", &stage)
            .finish_non_exhaustive()
    }
}

impl<E, L, A, V, F> Commander<E, L, A, V, F>
where
    E: Estimator,
    L: CourseLaw + Clone,
    A: AttitudeLaw + Clone,
    V: Manoeuvres + Clone,
    V::Command: FromPath,
    F: Fn(&StartState) -> Result<E, NavError>,
{
    /// A commander of a vehicle that is disarmed and has no mission.
    ///
    /// `make_estimator` is called with every arming. It gets the state that `alignment` has found.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault`] if a setting can't work:
    ///
    /// - a [`Setting`](ControlFault::Setting) if `samples_per_command` is zero, or if `return_height` isn't a number of
    ///   zero or more;
    /// - a [`Navigation`](ControlFault::Navigation) if one of the `health_limits` isn't a number above zero.
    pub fn new(
        alignment: Alignment,
        make_estimator: F,
        follower: PathFollower<L>,
        attitude_law: A,
        vehicle: V,
        config: CommanderConfig<V::Actuators>,
    ) -> Result<Self, ControlFault> {
        if config.samples_per_command == 0 {
            return Err(ControlFault::Setting("samples_per_command is zero"));
        }
        if !config.return_height.is_finite() || config.return_height < Length::default() {
            return Err(ControlFault::Setting("return_height isn't zero or more"));
        }
        config.health_limits.check()?;
        config.lost_limits.check()?;
        Ok(Self {
            alignment,
            make_estimator,
            parts: Parts {
                follower,
                attitude_law,
                vehicle,
            },
            config,
            mission: None,
            fences: Fences::default(),
            crossed_fence: None,
            flight: None,
            gave_up: None,
            failed: None,
            now: Micros(0),
        })
    }

    /// Takes `mission` for the next flight, in the place of the one before. It stays for the flights after that, too.
    ///
    /// Whether the vehicle can fly it, [`Disarmed::ready`] says after the next step.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal::Armed`] if the vehicle is armed. It then goes on with the mission that it has.
    pub fn load(&mut self, mission: Mission) -> Result<(), Refusal> {
        if self.flight.is_some() {
            return Err(Refusal::Armed);
        }
        self.mission = Some(mission);
        self.check_fences();
        Ok(())
    }

    /// Takes `fences` in the place of those before. The vehicle then refuses to arm for a mission that leads across one,
    /// and returns if it gets to the wrong side of one.
    ///
    /// They stay for the flights after that, but [move with the start](Fences): **if the vehicle has landed elsewhere, set
    /// them again before you arm it.**
    ///
    /// # Errors
    ///
    /// Returns [`Refusal::Armed`] if the vehicle is armed.
    pub fn set_fences(&mut self, fences: Fences) -> Result<(), Refusal> {
        if self.flight.is_some() {
            return Err(Refusal::Armed);
        }
        self.fences = fences;
        self.check_fences();
        Ok(())
    }

    /// This takes long for many fences, so it isn't done with every step.
    fn check_fences(&mut self) {
        self.crossed_fence = self.mission.and_then(|mission| self.fences.check(&mission).err());
    }

    /// Asks the vehicle to do something. What follows from that begins with the next step.
    ///
    /// # Errors
    ///
    /// Returns a [`Refusal`] with the reason if it can't be done now. The [table](crate::mode) says when. The vehicle
    /// goes on as if nothing had been asked.
    pub fn request(&mut self, request: Request) -> Result<(), Refusal> {
        let now = self.now;
        let activity = self.flight.as_ref().map_or(Activity::Disarmed, Flight::activity);
        let decision = answer(activity, request)?;
        let is_outside = self.flight.as_ref().is_some_and(Flight::is_outside_fence);
        if is_outside && matches!(decision, Decision::Hold | Decision::GoOn) {
            return Err(Refusal::OutsideFence);
        }
        match (decision, &mut self.flight) {
            (Decision::Arm, _) => self.arm()?,
            (Decision::Disarm, _) => self.disarm(),
            (Decision::Hold, Some(flight)) => flight.hold(now),
            (Decision::GoOn, Some(flight)) => flight.go_on(now),
            (Decision::Return, Some(flight)) => flight.turn_back(now),
            (Decision::Land, Some(flight)) => flight.land(now),
            // A disarmed vehicle has refused all of these.
            (_, None) => {}
        }
        Ok(())
    }

    /// The estimator with the solution that the last step worked with. `None` while the vehicle is disarmed.
    pub fn estimator(&self) -> Option<&E> {
        self.flight.as_ref().map(Flight::estimator)
    }

    /// Decides what to do, does it, and gives what the actuators should do from `now` on.
    ///
    /// The rules for `now`, `events` and `report` are those of [`Autopilot::step`](crate::Autopilot::step): call it
    /// once per IMU sample, and just as often while none comes, with all events that have become available since the
    /// last call.
    pub fn step(
        &mut self,
        now: Micros,
        events: &[SensorEvent],
        report: &mut dyn FnMut(MeasurementReport),
    ) -> CommanderOutput<V::Actuators> {
        self.now = now;
        if let Some(flight) = &mut self.flight {
            let Some(end) = flight.decide(now, &self.fences) else {
                let (actuators, armed) = flight.step(now, events, report);
                let status = CommanderStatus::Armed(armed);
                return CommanderOutput { actuators, status };
            };
            match end {
                End::Landed => {}
                End::GaveUp(doubts) => self.gave_up = Some(doubts),
                End::Failed(failure) => self.failed = Some(failure),
            }
            self.disarm();
        }
        CommanderOutput {
            actuators: self.config.actuators_off,
            status: CommanderStatus::Disarmed(self.align(events)),
        }
    }

    fn arm(&mut self) -> Result<(), Refusal> {
        let (start, route) = self.check_ready().map_err(Refusal::NotReady)?;
        let estimator = (self.make_estimator)(&start).map_err(|error| Refusal::Fault(error.into()))?;
        let flight = Flight::new(estimator, self.parts.clone(), &self.config, &start, &route);
        self.flight = Some(flight.map_err(Refusal::Fault)?);
        self.gave_up = None;
        self.failed = None;
        Ok(())
    }

    /// Ends the flight. The alignment has heard nothing since its beginning, so it starts over.
    fn disarm(&mut self) {
        self.flight = None;
        self.alignment.start_over();
    }

    /// The alignment takes in `events`, also those after one that it refuses.
    fn align(&mut self, events: &[SensorEvent]) -> Disarmed {
        let handled = events.iter().map(|event| self.alignment.handle(event));
        let event = handled.fold(None, |first, handled| first.or_else(|| handled.err()));
        Disarmed {
            ready: self.check_ready().map(drop),
            event,
            gave_up: self.gave_up,
            failed: self.failed,
        }
    }

    fn check_ready(&self) -> Result<(StartState, Route), NotReady> {
        let aligned = self.alignment.start(self.now);
        let (mission, vehicle) = (self.mission.as_ref(), &self.parts.vehicle);
        arming::check(aligned, mission, self.crossed_fence, self.config.return_height, vehicle)
    }
}
