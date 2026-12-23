//! The standard autopilot: all parts, put together into one step.
//!
//! [`Autopilot::step`] is called with every IMU sample. It goes through the parts in this order:
//!
//! 1. The **estimator** takes in the sensor events, and says where the vehicle is and how it moves.
//! 2. The **path follower** says how to go on along the leg, and the vehicle's command is made from that. While the
//!    vehicle holds a command that it was given directly, this is left out.
//! 3. The **vehicle** says which attitude and thrust the command needs.
//! 4. The **attitude law** turns the attitude into a torque.
//! 5. The **vehicle** shares the torque and the thrust out among its actuators. The attitude law is told what they
//!    can't give.
//!
//! Steps 2 and 3 are slower than the others: they run with every few samples only
//! ([`AutopilotConfig::samples_per_command`]).
//!
//! # When a part fails
//!
//! A step never fails, because an aircraft needs its actuators set whatever happens. What failed is in the
//! [`Status`], with the reason and the time since when.
//!
//! | What fails | What goes on |
//! |---|---|
//! | An event, but there is a state for the present time | Everything |
//! | The path, or the vehicle with its command | The vehicle stays at the attitude and thrust that it wanted last |
//! | The attitude law or the allocation | The actuators stay as they were set last |
//! | There is no state for the present time | The last thrust, with no torque |
//! | The airspeed, for a vehicle that needs it | Everything, as [below](self#when-the-airspeed-sensor-fails) |
//!
//! This bridges a short failure. After a longer one, something else has to act, and the status says when. For that,
//! [`Status::state`] counts, and not [`Status::event`]: a sensor whose samples are always refused doesn't stop a
//! flight.
//!
//! # When an IMU sample is lost
//!
//! An [`Ins`](strapdown::Ins) refuses an IMU sample that doesn't follow on from the last one. In a recording, such a
//! hole means that something is wrong. In flight, it is a lost message or a sample that was refused. So the autopilot
//! bridges it, and the flight goes on:
//!
//! - **Up to 14 ms** are filled with the motion of the last sample, as if the vehicle had gone on like that.
//! - **Over a longer hole** the estimator gets an [`ImuGap`](SensorSample::ImuGap) and coasts. That costs it most of
//!   what it knew of its velocity, so it follows the next fixes more closely for some seconds. For this, turn on the
//!   filter's covariance reset, `with_covariance_reset(true)`, as the docs of the `Ins` recommend.
//!
//! **During the hole, the vehicle isn't turned any more.** It keeps its thrust, but nobody knows what a torque would do
//! to it by now. This needs a step with no IMU sample, so it only helps if a clock calls [`Autopilot::step`]. Where the
//! IMU does, the actuators stay as they are until it comes back, and the numbers below don't hold.
//!
//! This is how far an x500 got from the same flight without the loss, in 300 simulated flights for each row, at 250 Hz.
//! **On a straight line**, while it climbed:
//!
//! | Lost on a straight line | Half of the flights | 95 % | The worst |
//! |---|---|---|---|
//! | One sample | below 0.013 m | below 0.018 m | 0.02 m |
//! | Three samples in a row | below 0.015 m | below 0.032 m | 0.05 m |
//! | Ten samples in a row | below 0.33 m | below 0.71 m | 1.1 m |
//!
//! With other seeds, a few lost samples can cost more: once, it was 0.63 m. A fix had just passed a gate of the filter
//! without the loss, and just failed with it. Any small disturbance can do that, and then two flights differ by more.
//! With every second sample lost for a minute, the vehicle stayed as close to its leg as without a loss.
//!
//! **Just after a corner of 90 degrees**, the motion changes fastest, and a hole does far more harm. It began 20 or 60
//! ms after the corner, and each row has the worse of the two:
//!
//! | Lost just after a corner | Half of the flights | 95 % | The worst | Turned over |
//! |---|---|---|---|---|
//! | 12 ms | below 0.31 m | below 0.35 m | 0.95 m | none |
//! | 40 ms | below 1.7 m | below 4.3 m | 7.7 m | none |
//! | 60 ms | below 5.3 m | below 8.0 m | 16 m | none |
//! | 80 ms | below 9.0 m | below 14 m | 40 m | none |
//! | 100 ms | below 12 m | below 26 m | 170 m | 5 of 300 |
//!
//! With actuators that stayed as they were, all 100 flights turned over that lost 100 ms from 20 ms after the corner
//! on. An aircraft gains even more, because it is steady by itself: an Aerosonde that lost a second just after a corner
//! got 18 m off its way at most, and 193 m with its control surfaces left as they were.
//!
//! **So this is good for messages that get lost, even for many of them. It is no help if the IMU stops: after 100 ms, a
//! multirotor can be lost for good.** After the hole, the estimator can be more wrong about the attitude than it
//! believes, and then its gates refuse the good fixes.
//!
//! A failsafe has to watch for that. A healthy status isn't enough, and just after a corner there is less than 100 ms.
//! The step after the hole bridges it, and [`Status::without_imu_data`] says how long it was. After more than about a
//! second, the estimator has to start afresh.
//!
//! # When the airspeed sensor fails
//!
//! A reading that is older than 0.3 s counts as none, and [`FlightState::dynamic_pressure`] is `None` then. A
//! [`FixedWing`](crate::FixedWing) flies on without it, and [says how](crate::fixed_wing#without-an-airspeed-sensor).
//! It can't hold a tight orbit then. [`Status::airspeed`] says that a vehicle has to do without its airspeed, and since
//! when. A reading that isn't a number, or that was measured in the future, is refused, and the last good one stays.
//!
//! # Before the first leg or command
//!
//! The actuators stay at [`AutopilotConfig::start_actuators`]. For a vehicle on the ground, those are motors that
//! stand still. **A flight that starts in the air needs a leg or a command before the first step.** The status says
//! that the path fails, since there is nothing to follow.

use strapdown::uom::si::f64::{Pressure, Time, Velocity};
use strapdown::{
    Estimator, ImuIncrement, MeasurementReport, Micros, NavError, SensorEvent, SensorSample, TangentPlane, Vec3,
};

use crate::{
    AttitudeLaw, AttitudeThrust, ControlFault, CourseLaw, FlightState, FromPath, Leg, PathFollower, PathSetpoint,
    TorqueThrust, Vehicle, torque_and_thrust,
};

/// The longest hole in the IMU data that is filled with the motion of the last sample. Over a longer one, the estimator
/// coasts.
///
/// Repeating a motion is right as long as it hardly changes. It changes fastest just after a corner between two legs.
/// An x500 has torque for 115 rad/s^2 there. The rate of the last sample is the one in the middle of its 4 ms, so 12 ms
/// after it, the rate can be wrong by 115 * 0.014 = 1.6 rad/s, and the tilt by 115 * 0.012 * (0.012 + 0.004) / 2 =
/// 0.011 rad. The estimator doesn't know of this error. After 40 ms it would be 0.10 rad, or 6 degrees. Coasting always
/// costs the estimator much of what it knew of its velocity and tilt, but it knows that.
///
/// In simulated flights with 60 seeds, an x500 just after a corner got about as far off its way with either one after
/// 12 ms, and repeating was worse from 16 ms on. For an Aerosonde it was worse from 24 ms on. On a straight leg,
/// repeating 12 ms was better by a factor of 18 for the x500, and of 20 for the Aerosonde.
///
/// The border is 14 ms and not 12, because the clock of an IMU is never exact. Three lost samples of 4 ms can take a
/// microsecond more, and they should be filled all the same.
const LONGEST_REPEATED: Micros = Micros(14_000);

/// How old a reading of the airspeed may be. An older one counts as none.
///
/// The steepest path on which a [`FixedWing`](crate::FixedWing) flies goes up or down by 30 degrees. There, gravity
/// alone changes the airspeed by 4.9 m/s each second, and by 1.5 m/s in this time. The aircraft keeps a fifth of its
/// stall speed as its margin, which is 1.5 m/s for one that stalls at 7.4 m/s. So for one that stalls at that or
/// faster, a reading of this age can't hide that it is about to stall. And a sensor with 10 readings per second may
/// lose two.
const OLDEST_AIRSPEED: Micros = Micros(300_000);

/// The settings of an [`Autopilot`]. `A` is what the vehicle's actuators are set to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutopilotConfig<A> {
    /// The plane on which control works, and on which the legs are given.
    pub plane: TangentPlane,
    /// What the actuators are set to until the first leg or command.
    pub start_actuators: A,
    /// With every how many IMU samples the path and the vehicle's command are worked out. The attitude law and the
    /// allocation run with every sample.
    ///
    /// With an IMU at 250 Hz, 5 samples make 50 commands per second.
    pub samples_per_command: u32,
}

/// What [`Autopilot::step`] gives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Output<A> {
    /// What the actuators should do until the next step.
    pub actuators: A,
    /// Where the vehicle is now and how it moves. `None` while [`Status::state`] has a failure.
    pub state: Option<FlightState>,
    /// How the autopilot is getting on.
    pub status: Status,
}

/// How an [`Autopilot`] is getting on: which of its parts fail, and where the vehicle is on its leg.
///
/// A part that works, or that wasn't needed yet, has no [`Failure`]. The path and the command are needed only every
/// few samples, so a failure of theirs stays here until the next time.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Status {
    /// An event was refused, or the estimator failed on it. Everything else goes on, as long as there is a [`state`].
    ///
    /// If several events of a step fail, this is the first error. A sensor whose samples are always refused stays here,
    /// so this alone is no reason to give up a flight.
    ///
    /// [`state`]: Self::state
    pub event: Option<Failure>,
    /// There is no state for the present time. The vehicle keeps its last thrust, and gets no torque.
    pub state: Option<Failure>,
    /// The [`PathFollower`] failed, or there is neither a leg nor a command yet.
    pub path: Option<Failure>,
    /// [`Vehicle::attitude_and_thrust`] failed.
    pub command: Option<Failure>,
    /// The [`AttitudeLaw`] failed.
    pub attitude: Option<Failure>,
    /// [`Vehicle::allocate`] failed.
    pub allocation: Option<Failure>,
    /// The vehicle has to do without its airspeed: [`Vehicle::check_airspeed`] says why. A vehicle that doesn't need
    /// its airspeed never has a failure here.
    ///
    /// A reading that swings around the limit of what is believed makes this come and go with each sample. So whoever
    /// reacts to it should wait until it has stayed for a while.
    pub airspeed: Option<Failure>,
    /// What the path asked for last, with the distance from the leg and the way that is left. `None` until the path
    /// has been worked out for the leg given to [`Autopilot::follow`] last, and while the vehicle holds a command.
    pub setpoint: Option<PathSetpoint>,
    /// How much time without IMU data was bridged in this step, because samples were lost or refused. The sum over all
    /// steps is all that was missing.
    ///
    /// The [module](self) says how much of it a vehicle can stand. While data are missing and nothing newer has come
    /// yet, there is nothing to bridge, and [`state`](Self::state) has a failure.
    pub without_imu_data: Micros,
}

/// Why a part fails, and since when.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Failure {
    /// The time of the first failure after the part worked last.
    pub since: Micros,
    /// Why it failed last.
    pub fault: ControlFault,
}

/// Flies a vehicle along legs or with commands, from sensor events to actuator settings. The [module](self) says how.
///
/// `E`, `L`, `A` and `V` are its parts: any [`Estimator`], a [`PathFollower`] with any [`CourseLaw`], any
/// [`AttitudeLaw`] and any [`Vehicle`] whose command can be made [from a path](FromPath).
///
/// # Examples
///
/// The parts are made one by one, so another path law or attitude controller changes one line:
///
/// ```
/// use strapdown_autopilot::orientate::vehicle::path::LineOfSight;
/// use strapdown_autopilot::regulate::geometric::AttitudeController;
/// use strapdown_autopilot::strapdown::uom::si::f64::{AngularVelocity, Velocity};
/// use strapdown_autopilot::strapdown::{Estimator, Micros, SensorEvent};
/// use strapdown_autopilot::{Autopilot, AutopilotConfig, ControlFault, Leg, Multirotor, PathFollower};
///
/// /// The motors' speeds after the first `events` of a flight along `leg`.
/// fn first_step(
///     estimator: impl Estimator,
///     attitude_law: AttitudeController<f64>,
///     vehicle: Multirotor,
///     config: AutopilotConfig<[AngularVelocity; 4]>,
///     leg: Leg,
///     speed: Velocity,
///     events: &[SensorEvent],
/// ) -> Result<[AngularVelocity; 4], ControlFault> {
///     let path_law = LineOfSight::new(6.25)?;
///     let mut autopilot = Autopilot::new(estimator, PathFollower::new(path_law), attitude_law, vehicle, config)?;
///     autopilot.follow(leg, speed)?;
///
///     // From here on, with every IMU sample.
///     let output = autopilot.step(Micros(4_000), events, &mut |_| {});
///     if let Some(failure) = output.status.state {
///         println!("no state since {:?}: {}", failure.since, failure.fault);
///     }
///     Ok(output.actuators)
/// }
/// ```
///
/// Parts that don't fit don't compile. A PID for one axis is no attitude controller:
///
/// ```compile_fail,E0277
/// # use strapdown_autopilot::orientate::vehicle::path::LineOfSight;
/// # use strapdown_autopilot::regulate::pid::Pid;
/// # use strapdown_autopilot::strapdown::Estimator;
/// # use strapdown_autopilot::strapdown::uom::si::f64::AngularVelocity;
/// # use strapdown_autopilot::{Autopilot, AutopilotConfig, ControlFault, Multirotor, PathFollower};
/// fn assemble(
///     estimator: impl Estimator,
///     follower: PathFollower<LineOfSight<f64>>,
///     attitude_law: Pid<f64>,
///     vehicle: Multirotor,
///     config: AutopilotConfig<[AngularVelocity; 4]>,
/// ) -> Result<(), ControlFault> {
///     Autopilot::new(estimator, follower, attitude_law, vehicle, config)?;
///     Ok(())
/// }
/// ```
///
/// Nor can a vehicle follow a path if its command isn't made from one. This one takes a heading:
///
/// ```compile_fail,E0277
/// # use strapdown_autopilot::orientate::vehicle::path::LineOfSight;
/// # use strapdown_autopilot::regulate::geometric::AttitudeController;
/// # use strapdown_autopilot::strapdown::Estimator;
/// # use strapdown_autopilot::strapdown::uom::si::f64::Angle;
/// # use strapdown_autopilot::{Autopilot, AutopilotConfig, ControlFault, PathFollower, Vehicle};
/// fn assemble<V: Vehicle<Command = Angle>>(
///     estimator: impl Estimator,
///     follower: PathFollower<LineOfSight<f64>>,
///     attitude_law: AttitudeController<f64>,
///     vehicle: V,
///     config: AutopilotConfig<V::Actuators>,
/// ) -> Result<(), ControlFault> {
///     Autopilot::new(estimator, follower, attitude_law, vehicle, config)?;
///     Ok(())
/// }
/// ```
#[derive(Debug, Clone)]
pub struct Autopilot<E, L, A, V: Vehicle> {
    estimator: E,
    follower: PathFollower<L>,
    attitude_law: A,
    vehicle: V,
    config: AutopilotConfig<V::Actuators>,
    progress: Progress,
    /// The newest one that the estimator has taken in.
    newest_sample: Option<ImuIncrement>,
    /// How far the IMU data have come that the estimator has taken in, bridged holes included.
    imu_data_end: Micros,
    /// How much of that was bridged in this step.
    without_imu_data: Micros,
    samples_since_command: u32,
    /// When the newest good airspeed sample was measured, and what it read.
    airspeed_reading: Option<(Micros, Pressure)>,
    task: Task<V::Command>,
    /// For the present leg.
    setpoint: Option<PathSetpoint>,
    /// What the last command needs. `None` before the first, and while the actuators are set directly.
    wanted: Option<AttitudeThrust>,
    /// The last one that there was.
    last_state: Option<FlightState>,
    actuators: V::Actuators,
}

/// What an [`Autopilot`] was told to do last.
#[derive(Debug, Clone, Copy)]
enum Task<C> {
    /// To follow the leg that its path follower has. Before the first one, this fails.
    FollowLeg,
    HoldCommand(C),
    /// To leave the actuators as they are.
    LeaveActuators,
}

impl<E, L, A, V> Autopilot<E, L, A, V>
where
    E: Estimator,
    L: CourseLaw,
    A: AttitudeLaw,
    V: Vehicle,
    V::Command: FromPath,
{
    /// An autopilot of these parts. It has nothing to do yet: call [`follow`](Self::follow),
    /// [`command`](Self::command) or [`set_actuators`](Self::set_actuators).
    ///
    /// The attitude law has to be fast enough for the vehicle, and nothing checks that here. For a multirotor,
    /// [`MultirotorResponse`](crate::MultirotorResponse) has the rule.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault::Setting`] if `samples_per_command` is zero.
    pub fn new(
        estimator: E,
        follower: PathFollower<L>,
        attitude_law: A,
        vehicle: V,
        config: AutopilotConfig<V::Actuators>,
    ) -> Result<Self, ControlFault> {
        if config.samples_per_command == 0 {
            return Err(ControlFault::Setting("samples_per_command is zero"));
        }
        Ok(Self {
            imu_data_end: estimator.solution().time,
            estimator,
            follower,
            attitude_law,
            vehicle,
            progress: Progress::default(),
            newest_sample: None,
            without_imu_data: Micros(0),
            samples_since_command: 0,
            airspeed_reading: None,
            task: Task::FollowLeg,
            setpoint: None,
            wanted: None,
            last_state: None,
            actuators: config.start_actuators,
            config,
        })
    }

    /// The estimator, with the solution that the last step worked with.
    pub const fn estimator(&self) -> &E {
        &self.estimator
    }

    /// The vehicle, as it is after the last step.
    pub(crate) const fn vehicle(&self) -> &V {
        &self.vehicle
    }

    /// Follows `leg` from now on, at `speed`. **That is the speed over the ground for a multirotor, and the true
    /// airspeed for a fixed-wing.** The course turns by up to the vehicle's
    /// [`max_course_rate`](Vehicle::max_course_rate) at that speed, and at the height of the leg's highest point.
    /// [`PathFollower::start`], which this calls, says more about both, and how much more room an orbit needs in wind.
    ///
    /// **Call this once for each leg.** The same leg given again starts anew, and so do the path law and the count of
    /// an orbit's turns. An orbit that is given with every step never ends.
    ///
    /// # Errors
    ///
    /// Those of [`Vehicle::max_course_rate`] and [`PathFollower::start`]. The vehicle then goes on with what it does.
    pub fn follow(&mut self, leg: Leg, speed: Velocity) -> Result<(), ControlFault> {
        let max_course_rate = self.vehicle.max_course_rate(speed, leg.highest())?;
        self.follower.start(leg, speed, max_course_rate)?;
        self.progress.path.failure = None;
        self.setpoint = None;
        self.task = Task::FollowLeg;
        Ok(())
    }

    /// Holds `command` from now on, instead of following a leg.
    ///
    /// This is how a multirotor hovers: with a [`TrajectoryPoint`](crate::TrajectoryPoint) that stands still. A
    /// fixed-wing flies straight on with a [`CourseSpeedHeight`](crate::CourseSpeedHeight). A leg after that begins
    /// like the first one.
    pub fn command(&mut self, command: V::Command) {
        self.stop_following();
        self.task = Task::HoldCommand(command);
    }

    /// Sets the actuators to this from now on, with no control at all. The estimator goes on, and so does the status.
    ///
    /// This is for a vehicle on the ground whose motors are off or idle. The next leg or command begins like the first
    /// one.
    pub fn set_actuators(&mut self, actuators: V::Actuators) {
        self.stop_following();
        self.attitude_law.reset();
        self.progress.command = PartProgress::default();
        self.progress.attitude = PartProgress::default();
        self.progress.allocation = PartProgress::default();
        self.wanted = None;
        self.task = Task::LeaveActuators;
        self.actuators = actuators;
    }

    fn stop_following(&mut self) {
        self.follower.stop();
        self.progress.path = PartProgress::default();
        self.setpoint = None;
    }

    /// Goes through all parts once, as the [module](self) says, and gives what the actuators should do from `now` on.
    ///
    /// Call it once per IMU sample, with all `events` that have become available since the last call, the oldest
    /// first. `report` gets what [`Estimator::handle`] reports of the measurements.
    ///
    /// **`now` must be on the clock that stamps the IMU samples, and no earlier than the end of the newest one.**
    /// Samples that end after `now` are refused, since their stamp must be wrong. Nor may the newest sample be older
    /// than `now` by its own interval or more: then there is no state for the present time. If the clocks don't fit, no
    /// step has control, and [`Status::event`] or [`Status::state`] says so.
    ///
    /// In a call without a new IMU sample the actuators stay as they are, but its events count. Once a sample is
    /// missing, the torque goes to zero, as the [module](self#when-an-imu-sample-is-lost) says.
    pub fn step(
        &mut self,
        now: Micros,
        events: &[SensorEvent],
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Output<V::Actuators> {
        self.without_imu_data = Micros(0);
        let samples_before = self.samples_since_command;
        let handled = self.take_in(now, events, report);
        self.progress.event.note(now, handled);
        let state = self.state(now);
        let state = self.progress.state.note(now, state);
        if state.is_none() {
            self.stop_turning(now);
        }
        self.last_state = state.or(self.last_state);
        if let Some(state) = &state
            && let Some(ImuIncrement { interval, .. }) = self.newest_sample
            && self.samples_since_command > samples_before
        {
            self.control(state, interval.as_time());
        }
        Output {
            actuators: self.actuators,
            state,
            status: self.status(),
        }
    }

    /// The estimator takes in `events`, also those after one that it refuses. The first error is returned.
    fn take_in(
        &mut self,
        now: Micros,
        events: &[SensorEvent],
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), ControlFault> {
        let mut outcome = Ok(());
        for event in events {
            let handled = match event.sample {
                SensorSample::Imu(sample) => self.take_in_sample(now, event, &sample, report),
                SensorSample::ImuGap { until } => self.bridge(now, event, until, report),
                SensorSample::Airspeed(sample) => {
                    let noted = self.note_airspeed(now, event.measured_at, sample.dynamic_pressure);
                    let handled = self.estimator.handle(event, report);
                    noted.and(handled)
                }
                _ => self.estimator.handle(event, report),
            };
            outcome = outcome.and(handled);
        }
        Ok(outcome?)
    }

    /// The estimator takes in an IMU sample. If it starts later than the IMU data end so far, a sample before it was
    /// lost or refused, and the hole is bridged first.
    fn take_in_sample(
        &mut self,
        now: Micros,
        event: &SensorEvent,
        sample: &ImuIncrement,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        check_not_after(now, event.measured_at)?;
        let start = event.measured_at.since(sample.interval);
        let hole = start.filter(|start| *start > self.imu_data_end);
        let bridged = hole.map_or(Ok(()), |until| {
            let gap = SensorEvent {
                measured_at: self.imu_data_end,
                available_at: event.available_at,
                sample: SensorSample::ImuGap { until },
            };
            self.bridge(now, &gap, until, report)
        });

        let (added, handled) = self.take_in_motion(event, event.measured_at, report);
        if added > Micros(0) {
            self.newest_sample = Some(*sample);
            self.samples_since_command = self.samples_since_command.saturating_add(1);
        }
        bridged.and(handled)
    }

    /// The estimator takes in a hole in the IMU data, from the time of `gap` to `until`: as a repetition of the last
    /// motion if it is short, or else as a gap.
    fn bridge(
        &mut self,
        now: Micros,
        gap: &SensorEvent,
        until: Micros,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        check_not_after(now, until)?;
        let repeated = until
            .since(gap.measured_at)
            .and_then(|hole| self.repeated_motion(hole))
            .map(|motion| SensorEvent {
                measured_at: until,
                available_at: gap.available_at,
                sample: SensorSample::Imu(motion),
            });
        let (added, handled) = self.take_in_motion(&repeated.unwrap_or(*gap), until, report);
        self.without_imu_data = Micros(self.without_imu_data.0.saturating_add(added.0));
        handled
    }

    /// The motion in a `hole`, if the vehicle has gone on as in the last IMU sample. `None` if the hole is too long for
    /// that, or if there was no sample yet.
    fn repeated_motion(&self, hole: Micros) -> Option<ImuIncrement> {
        let last = self.newest_sample.filter(|_| hole <= LONGEST_REPEATED)?;
        let times = hole.as_seconds() / last.interval.as_seconds();
        Some(ImuIncrement {
            angle: last.angle * times,
            velocity: last.velocity * times,
            interval: hole,
        })
    }

    /// The estimator takes in an IMU sample or a gap that lasts until `end`. This gives how much longer the IMU data
    /// are now, and what the estimator says.
    fn take_in_motion(
        &mut self,
        event: &SensorEvent,
        end: Micros,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> (Micros, Result<(), NavError>) {
        let end_before = self.imu_data_end;
        let handled = self.estimator.handle(event, report);
        // If only a step of its filter failed, the estimator has taken it in all the same, and its solution shows it.
        let reached = if handled.is_ok() {
            end
        } else {
            self.estimator.solution().time
        };
        self.imu_data_end = end_before.max(reached);
        let added = self.imu_data_end.since(end_before).unwrap_or_default();

        // With a gap, the solution doesn't always show it. Then the next motion doesn't fit, and the error says where
        // the IMU data have to go on.
        if let Err(NavError::TimeMismatch { expected, .. }) = handled {
            self.imu_data_end = match event.sample {
                SensorSample::Imu(sample) => expected.since(sample.interval).unwrap_or(end_before),
                _ => expected,
            };
        }
        (added, handled)
    }

    /// The state for the time `now`.
    fn state(&self, now: Micros) -> Result<FlightState, ControlFault> {
        let solution = self.estimator.solution();
        // Before the first sample, the state that the estimator starts with counts for its own time only, and at rest.
        let (gyro_rate, interval) = self.newest_sample.map_or_else(
            || (Vec3::zeros(), Micros(1)),
            |sample| (sample.angle / sample.interval.as_time(), sample.interval),
        );
        if now.since(solution.time).is_none_or(|age| age >= interval) {
            let (expected, found) = (now, solution.time);
            return Err(NavError::TimeMismatch { expected, found }.into());
        }
        Ok(FlightState::new(
            &solution,
            gyro_rate,
            &self.config.plane,
            self.dynamic_pressure(now),
        )?)
    }

    /// Keeps a `reading` of the airspeed sensor, unless there is a newer one already.
    fn note_airspeed(&mut self, now: Micros, measured_at: Micros, reading: Pressure) -> Result<(), NavError> {
        check_not_after(now, measured_at)?;
        if !reading.is_finite() {
            return Err(NavError::NonFinite { what: "airspeed" });
        }
        if self.airspeed_reading.is_none_or(|(newest, _)| measured_at >= newest) {
            self.airspeed_reading = Some((measured_at, reading));
        }
        Ok(())
    }

    /// What the airspeed sensor read last, if that isn't too old.
    fn dynamic_pressure(&self, now: Micros) -> Option<Pressure> {
        let (measured_at, reading) = self.airspeed_reading?;
        let age = now.since(measured_at)?;
        (age <= OLDEST_AIRSPEED).then_some(reading)
    }

    /// From the state to the actuators. The IMU has a sample every `sample_time`.
    fn control(&mut self, state: &FlightState, sample_time: Time) {
        self.progress
            .airspeed
            .note(state.time, self.vehicle.check_airspeed(state));
        if self.samples_since_command >= self.config.samples_per_command {
            self.samples_since_command = 0;
            let command_time = sample_time * f64::from(self.config.samples_per_command);
            self.wanted = self.find_attitude(state, command_time).or_else(|| self.held_attitude());
        }
        if let Some(wanted) = self.wanted {
            self.turn_to(&wanted, state, sample_time);
        }
    }

    /// The attitude and thrust that the vehicle needs now, or `None` if the path or the vehicle fails.
    fn find_attitude(&mut self, state: &FlightState, usual_time: Time) -> Option<AttitudeThrust> {
        let from_path;
        let command = match &self.task {
            Task::HoldCommand(command) => command,
            Task::FollowLeg => {
                from_path = self.follow_path(state, usual_time)?;
                &from_path
            }
            Task::LeaveActuators => return None,
        };
        let elapsed = self.progress.command.elapsed(state.time, usual_time);
        let wanted = self.vehicle.attitude_and_thrust(command, state, elapsed);
        self.progress.command.note(state.time, wanted)
    }

    /// The last wanted attitude and thrust, but at rest. The rate was that of the way from one attitude to the next,
    /// and this one stays.
    fn held_attitude(&self) -> Option<AttitudeThrust> {
        self.wanted.map(|wanted| AttitudeThrust {
            rate: Vec3::zeros(),
            ..wanted
        })
    }

    /// The command that takes the vehicle on along its leg, or `None` if the path fails.
    fn follow_path(&mut self, state: &FlightState, usual_time: Time) -> Option<V::Command> {
        let elapsed = self.progress.path.elapsed(state.time, usual_time);
        let setpoint = self.follower.update(state, elapsed);
        let setpoint = self.progress.path.note(state.time, setpoint)?;
        self.setpoint = Some(setpoint);
        Some(V::Command::from_path(&setpoint, state))
    }

    /// Sets the actuators so that the vehicle gets the `wanted` attitude and thrust. If a part fails, they stay as they
    /// are.
    fn turn_to(&mut self, wanted: &AttitudeThrust, state: &FlightState, usual_time: Time) {
        let now = state.time;

        let elapsed = self.progress.attitude.elapsed(now, usual_time);
        let demand = torque_and_thrust(&mut self.attitude_law, wanted, state, elapsed);
        let Some(demand) = self.progress.attitude.note(now, demand) else {
            return;
        };

        let allocated = self.vehicle.allocate(&demand, state);
        let Some(allocated) = self.progress.allocation.note(now, allocated) else {
            return;
        };
        self.attitude_law.hold_integrals(&allocated.missing_torque);
        self.actuators = allocated.actuators;
    }

    /// Sets the actuators so that the vehicle keeps its thrust, but isn't turned any more. If it can't say how, they
    /// stay as they are.
    fn stop_turning(&mut self, now: Micros) {
        let Some((wanted, last_state)) = self.wanted.zip(self.last_state) else {
            return;
        };
        let demand = TorqueThrust {
            torque: Vec3::zeros(),
            thrust: wanted.thrust,
        };
        let allocated = self.vehicle.allocate(&demand, &last_state);
        if let Some(allocated) = self.progress.allocation.note(now, allocated) {
            self.actuators = allocated.actuators;
        }
    }

    const fn status(&self) -> Status {
        let Progress {
            event,
            state,
            path,
            command,
            attitude,
            allocation,
            airspeed,
        } = &self.progress;
        Status {
            event: event.failure,
            state: state.failure,
            path: path.failure,
            command: command.failure,
            attitude: attitude.failure,
            allocation: allocation.failure,
            airspeed: airspeed.failure,
            setpoint: self.setpoint,
            without_imu_data: self.without_imu_data,
        }
    }
}

/// An error if data that last until `end` can't be true, because `now` is earlier. Whoever took them in would take all
/// that come until then for old ones.
const fn check_not_after(now: Micros, end: Micros) -> Result<(), NavError> {
    if end.0 > now.0 {
        return Err(NavError::TimeMismatch {
            expected: now,
            found: end,
        });
    }
    Ok(())
}

/// How each part is getting on.
#[derive(Debug, Clone, Copy, Default)]
struct Progress {
    event: PartProgress,
    state: PartProgress,
    path: PartProgress,
    command: PartProgress,
    attitude: PartProgress,
    allocation: PartProgress,
    airspeed: PartProgress,
}

/// When a part worked last, and why it doesn't any more.
#[derive(Debug, Clone, Copy, Default)]
struct PartProgress {
    worked_at: Option<Micros>,
    failure: Option<Failure>,
}

impl PartProgress {
    /// The time from when the part worked last until `now`, or `usual_time` if it never has.
    fn elapsed(&self, now: Micros, usual_time: Time) -> Time {
        let elapsed = self.worked_at.and_then(|worked_at| now.since(worked_at));
        elapsed.map_or(usual_time, Micros::as_time)
    }

    /// Takes down how the part has done `now`, and gives its result if it worked.
    fn note<T>(&mut self, now: Micros, result: Result<T, ControlFault>) -> Option<T> {
        match result {
            Ok(value) => {
                self.worked_at = Some(now);
                self.failure = None;
                Some(value)
            }
            Err(fault) => {
                let since = self.failure.map_or(now, |failure| failure.since);
                self.failure = Some(Failure { since, fault });
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Autopilot, AutopilotConfig, Failure, Output, Status};
    use crate::{
        Allocated, AttitudeLaw, AttitudeThrust, ControlFault, CourseLaw, FlightState, FromPath, Leg, PathFollower,
        PathPoint, PathSetpoint, TorqueThrust, Turn, Vehicle,
    };
    use orientate::vehicle::path::{CourseSetpoint, IntegralLineOfSight, PathState};
    use orientate::{Guidance, GuidanceError};
    use regulate::geometric::{AttitudeReference, AttitudeState};
    use regulate::{ControlError, Controller};
    use std::cell::Cell;
    use std::rc::Rc;
    use std::vec::Vec;
    use strapdown::nalgebra::Vector3;
    use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Pressure, Time, Velocity};
    use strapdown::uom::si::{acceleration, angle, angular_velocity, force, length, pressure, time, torque, velocity};
    use strapdown::{
        AirspeedSample, Body, Covariance, Estimator, Geodetic, ImuIncrement, LatitudeLongitude, MeasurementReport,
        Micros, NavError, NavSolution, Rot, SensorEvent, SensorSample, TangentPlane, TorqueVector, Vec3,
    };

    /// The time from one IMU sample to the next.
    const INTERVAL: Micros = Micros(4_000);

    /// The time of the IMU sample with this number. The first comes one interval after the time zero.
    fn time_of(sample: u64) -> Micros {
        Micros(sample.saturating_mul(INTERVAL.0))
    }

    /// What goes wrong at the moment.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Trouble {
        None,
        /// The estimator reports errors, but its solution is that of the present time: a step of its filter failed.
        Filter,
        /// The estimator refuses events, and its solution stays as it is.
        Refusal,
        /// The time of the estimator stands still.
        OldSolution,
        Path,
        Command,
        Attitude,
        Allocation,
        Airspeed,
    }

    /// The parts of these tests do nothing but fail when they are told to, and count or keep what they are given.
    /// All of them look here.
    #[derive(Clone)]
    struct Switch(Rc<Cell<Trouble>>);

    impl Switch {
        /// An error if the trouble is this one.
        fn check<E>(&self, trouble: Trouble, error: E) -> Result<(), E> {
            if self.0.get() == trouble { Err(error) } else { Ok(()) }
        }
    }

    const FILTER_ERROR: NavError = NavError::Invalid { what: "filter" };
    const REFUSAL: NavError = NavError::Invalid { what: "event" };
    const PATH_ERROR: GuidanceError = GuidanceError::InvalidParameter;
    const COMMAND_ERROR: ControlFault = ControlFault::Control(ControlError::NotConverged);
    const ATTITUDE_ERROR: ControlError = ControlError::InvalidParameter;
    const ALLOCATION_ERROR: ControlFault = ControlFault::Control(ControlError::NonFinite);

    /// Says that the vehicle is at rest at the origin.
    struct AtRest {
        switch: Switch,
        solution: NavSolution,
        /// Where its IMU data end, if that isn't the time of its solution. It refuses what starts elsewhere, and says
        /// so.
        data_end: Option<Micros>,
        /// Everything that it was given.
        given: Vec<SensorEvent>,
    }

    impl Estimator for AtRest {
        fn handle(&mut self, event: &SensorEvent, _: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
            self.given.push(*event);
            self.switch.check(Trouble::Refusal, REFUSAL)?;
            if let Some(expected) = self.data_end {
                let (interval, end) = match event.sample {
                    SensorSample::Imu(sample) => (sample.interval, event.measured_at),
                    SensorSample::ImuGap { until } => (Micros(0), until),
                    _ => return Ok(()),
                };
                let (expected, found) = (Micros(expected.0.saturating_add(interval.0)), event.measured_at);
                if found != expected {
                    return Err(NavError::TimeMismatch { expected, found });
                }
                self.data_end = Some(end);
            }
            if matches!(event.sample, SensorSample::Imu(_)) && self.switch.0.get() != Trouble::OldSolution {
                self.solution.time = event.measured_at;
            }
            self.switch.check(Trouble::Filter, FILTER_ERROR)
        }

        fn solution(&self) -> NavSolution {
            self.solution
        }
    }

    /// Steers north.
    struct North(Switch);

    impl Guidance for North {
        type Scalar = f64;
        type State = PathState<f64>;
        type Setpoint = CourseSetpoint<f64>;

        fn update(&mut self, _: &PathState<f64>, _: f64) -> Result<CourseSetpoint<f64>, GuidanceError> {
            self.0.check(Trouble::Path, PATH_ERROR)?;
            Ok(CourseSetpoint::new(0.0, 0.0))
        }

        fn reset(&mut self) {}
    }

    /// Asks for the same torque each time.
    struct SteadyTorque {
        switch: Switch,
        /// The time that had elapsed at each call that worked, in seconds.
        elapsed: Vec<f64>,
        /// The rate that it was asked for last, in rad/s.
        wanted_rate: Vector3<f64>,
        missing: Vec3<Body, TorqueVector>,
        /// How often it was told what is missing.
        holds: usize,
        resets: usize,
    }

    impl Controller for SteadyTorque {
        type Scalar = f64;
        type Setpoint = AttitudeReference<f64>;
        type Measurement = AttitudeState<f64>;
        type Output = Vector3<f64>;

        fn update(
            &mut self,
            wanted: &AttitudeReference<f64>,
            _: &AttitudeState<f64>,
            elapsed: f64,
        ) -> Result<Vector3<f64>, ControlError> {
            self.switch.check(Trouble::Attitude, ATTITUDE_ERROR)?;
            self.wanted_rate = wanted.angular_velocity;
            self.elapsed.push(elapsed);
            Ok(Vector3::new(0.1, 0.2, 0.3))
        }

        fn reset(&mut self) {
            self.resets = self.resets.saturating_add(1);
        }
    }

    impl AttitudeLaw for SteadyTorque {
        fn hold_integrals(&mut self, missing: &Vec3<Body, TorqueVector>) {
            self.missing = *missing;
            self.holds = self.holds.saturating_add(1);
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Order {
        FollowThePath,
        Stay,
    }

    impl FromPath for Order {
        fn from_path(_: &PathSetpoint, _: &FlightState) -> Self {
            Self::FollowThePath
        }
    }

    /// Asks for a thrust of 1 N with its first command, of 2 N with the second, and so on. It wants to turn to the
    /// right at 1 rad/s.
    struct CountingVehicle {
        switch: Switch,
        /// Each command that worked.
        commands: Vec<Commanded>,
        allocations: u32,
        /// The torque that it was asked for last.
        last_torque: Vec3<Body, TorqueVector>,
    }

    struct Commanded {
        order: Order,
        state: FlightState,
        /// In seconds.
        elapsed: f64,
    }

    /// Which allocation this is, and the thrust that it is for.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Setting {
        allocation: u32,
        thrust: Force,
    }

    fn setting(allocation: u32, newtons: f64) -> Setting {
        Setting {
            allocation,
            thrust: Force::new::<force::newton>(newtons),
        }
    }

    /// Above this many metres, the [`CountingVehicle`] doesn't know how fast it can turn.
    const HIGHEST: f64 = 1_000.0;
    const TOO_HIGH: ControlFault = ControlFault::Navigation(NavError::Invalid { what: "height" });

    impl Vehicle for CountingVehicle {
        type Command = Order;
        type Actuators = Setting;

        fn attitude_and_thrust(
            &mut self,
            order: &Order,
            now: &FlightState,
            elapsed: Time,
        ) -> Result<AttitudeThrust, ControlFault> {
            self.switch.check(Trouble::Command, COMMAND_ERROR)?;
            self.commands.push(Commanded {
                order: *order,
                state: *now,
                elapsed: elapsed.get::<time::second>(),
            });
            Ok(AttitudeThrust {
                attitude: Rot::identity(),
                rate: Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.0, 0.0, 1.0),
                thrust: Force::new::<force::newton>(self.commands.len() as f64),
            })
        }

        fn allocate(&mut self, demand: &TorqueThrust, _: &FlightState) -> Result<Allocated<Setting>, ControlFault> {
            self.switch.check(Trouble::Allocation, ALLOCATION_ERROR)?;
            self.allocations = self.allocations.saturating_add(1);
            self.last_torque = demand.torque;
            Ok(Allocated {
                actuators: Setting {
                    allocation: self.allocations,
                    thrust: demand.thrust,
                },
                missing_torque: missing_torque(),
            })
        }

        /// At a height of 100 m, it can push itself sideways with 10 m/s^2, and with half as much twice as high.
        fn max_course_rate(&self, speed: Velocity, height: Length) -> Result<AngularVelocity, ControlFault> {
            let (speed, height) = (speed.get::<velocity::meter_per_second>(), height.get::<length::meter>());
            if height > HIGHEST {
                return Err(TOO_HIGH);
            }
            let push = 10.0 * 100.0 / height;
            Ok(AngularVelocity::new::<angular_velocity::radian_per_second>(
                push / speed,
            ))
        }

        fn check_airspeed(&self, _: &FlightState) -> Result<(), ControlFault> {
            self.switch.check(Trouble::Airspeed, ControlFault::AirspeedNotBelieved)
        }
    }

    fn missing_torque() -> Vec3<Body, TorqueVector> {
        Vec3::forward_right_down::<torque::newton_meter>(1.0, 2.0, 3.0)
    }

    fn plane() -> TangentPlane {
        let origin = LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(45.0),
            longitude: Angle::new::<angle::degree>(10.0),
        };
        TangentPlane::new(Geodetic::new(origin, Length::new::<length::meter>(100.0)).unwrap())
    }

    /// An autopilot that starts at the time zero, what can go wrong with it, and how many IMU samples it has had.
    struct Bench<L = North> {
        autopilot: Autopilot<AtRest, L, SteadyTorque, CountingVehicle>,
        switch: Switch,
        samples: u64,
    }

    impl Bench {
        fn without_a_leg() -> Self {
            let switch = Switch(Rc::new(Cell::new(Trouble::None)));
            Self::with_path_law(North(switch.clone()), switch)
        }

        fn new() -> Self {
            let mut bench = Self::without_a_leg();
            bench.autopilot.follow(leg(100.0), speed()).unwrap();
            bench
        }
    }

    impl<L: CourseLaw> Bench<L> {
        fn with_path_law(path_law: L, switch: Switch) -> Self {
            let solution = NavSolution {
                time: Micros(0),
                position: plane().to_ecef(&Vec3::zeros()),
                velocity: Vec3::zeros(),
                attitude: plane().axes() * Rot::identity(),
                accel_bias: Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.0, 0.0, 0.0),
                gyro_bias: Vec3::zeros(),
                position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0; 3]),
                velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
                attitude_covariance: Covariance::from_standard_deviations::<angle::degree>([1.0; 3]),
            };
            let autopilot = Autopilot::new(
                AtRest {
                    switch: switch.clone(),
                    solution,
                    data_end: None,
                    given: Vec::new(),
                },
                PathFollower::new(path_law),
                SteadyTorque {
                    switch: switch.clone(),
                    elapsed: Vec::new(),
                    wanted_rate: Vector3::zeros(),
                    missing: Vec3::zeros(),
                    holds: 0,
                    resets: 0,
                },
                CountingVehicle {
                    switch: switch.clone(),
                    commands: Vec::new(),
                    allocations: 0,
                    last_torque: Vec3::zeros(),
                },
                config(5),
            );
            Self {
                autopilot: autopilot.unwrap(),
                switch,
                samples: 0,
            }
        }

        /// The step after the next IMU sample.
        fn step(&mut self) -> Output<Setting> {
            self.samples = self.samples.saturating_add(1);
            let now = time_of(self.samples);
            self.step_with(now, &[event(now, imu_sample())])
        }

        fn steps(&mut self, count: usize) -> Output<Setting> {
            (0..count).map(|_| self.step()).last().unwrap()
        }

        fn step_with(&mut self, now: Micros, events: &[SensorEvent]) -> Output<Setting> {
            self.autopilot.step(now, events, &mut |_| {})
        }
    }

    fn config(samples_per_command: u32) -> AutopilotConfig<Setting> {
        AutopilotConfig {
            plane: plane(),
            start_actuators: setting(0, 0.0),
            samples_per_command,
        }
    }

    /// A line to the north that is this many metres long.
    fn leg(metres: f64) -> Leg {
        let point = |north| PathPoint {
            north: Length::new::<length::meter>(north),
            east: Length::new::<length::meter>(0.0),
            height: Length::new::<length::meter>(100.0),
        };
        Leg::Line {
            from: point(0.0),
            to: point(metres),
        }
    }

    fn speed() -> Velocity {
        Velocity::new::<velocity::meter_per_second>(5.0)
    }

    /// The vehicle turns at 1 rad/s to the right, and something carries its weight.
    fn imu_sample() -> SensorSample {
        let rate = Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.0, 0.0, 1.0);
        SensorSample::Imu(ImuIncrement {
            angle: rate * INTERVAL.as_time(),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 0.0, -0.04),
            interval: INTERVAL,
        })
    }

    fn airspeed_sample(pascals: f64) -> SensorSample {
        SensorSample::Airspeed(AirspeedSample {
            dynamic_pressure: Pressure::new::<pressure::pascal>(pascals),
            sigma: Pressure::new::<pressure::pascal>(1.0),
        })
    }

    fn event(measured_at: Micros, sample: SensorSample) -> SensorEvent {
        SensorEvent {
            measured_at,
            available_at: measured_at,
            sample,
        }
    }

    fn assert_near(found: &[f64], expected: f64) {
        assert!(
            found.iter().all(|number| (number - expected).abs() < 1e-12),
            "{found:?}"
        );
    }

    /// A second of an IMU at 250 Hz. The first command comes with the fifth sample, and until then there is no attitude
    /// to hold.
    #[test]
    fn the_command_is_worked_out_with_every_fifth_sample_and_the_actuators_with_each() {
        let mut bench = Bench::new();
        let output = bench.steps(250);
        assert_eq!(output.actuators, setting(246, 50.0));
        let commands = &bench.autopilot.vehicle.commands;
        let between_commands: Vec<f64> = commands.iter().map(|command| command.elapsed).collect();
        assert_near(&between_commands, 0.02);
        assert_near(&bench.autopilot.attitude_law.elapsed, 0.004);
        assert_eq!(bench.autopilot.attitude_law.missing, missing_torque());
        assert_eq!(bench.autopilot.attitude_law.holds, 246);
    }

    #[test]
    fn samples_that_come_in_one_call_are_all_counted() {
        let mut bench = Bench::new();
        let events = [1, 2, 3, 4, 5].map(|sample| event(time_of(sample), imu_sample()));
        let output = bench.step_with(time_of(5), &events);
        assert_eq!(output.actuators, setting(1, 1.0));
    }

    #[test]
    fn without_an_imu_sample_the_actuators_stay_but_the_events_count() {
        let mut bench = Bench::new();
        let before = bench.steps(9);
        let now = Micros(37_000);
        let output = bench.step_with(now, &[event(now, airspeed_sample(100.0))]);
        assert_eq!((output.actuators, output.status), (before.actuators, before.status));
        assert_eq!(bench.autopilot.estimator.given.len(), 10);
        // The next command knows of it.
        bench.step();
        let state = bench.autopilot.vehicle.commands[1].state;
        assert_eq!(state.dynamic_pressure, Some(Pressure::new::<pressure::pascal>(100.0)));
    }

    #[test]
    fn the_state_has_the_newest_rate_and_airspeed() {
        let mut bench = Bench::new();
        bench.steps(4);
        let now = time_of(5);
        let events = [
            event(now, imu_sample()),
            event(now, airspeed_sample(100.0)),
            event(now, airspeed_sample(200.0)),
        ];
        bench.step_with(now, &events);
        let state = bench.autopilot.vehicle.commands[0].state;
        // The vehicle turns at 1 rad/s to the right. The Earth turns at 7e-5 rad/s.
        let turn = state.rate.get::<angular_velocity::radian_per_second>() - Vector3::z();
        assert!(turn.norm() < 1e-4, "{turn:?}");
        assert_eq!(state.dynamic_pressure, Some(Pressure::new::<pressure::pascal>(200.0)));
        assert_eq!(state.time, now);
    }

    /// The airspeed that the vehicle knew of at each command, with the time of the command.
    fn known_airspeeds(bench: &Bench) -> Vec<(Micros, Option<Pressure>)> {
        let commands = bench.autopilot.vehicle.commands.iter();
        commands
            .map(|command| (command.state.time, command.state.dynamic_pressure))
            .collect()
    }

    /// The sensor dies after its first reading, and comes back after a second.
    #[test]
    fn an_old_reading_of_the_airspeed_counts_as_none() {
        let reading = |pascals| Some(Pressure::new::<pressure::pascal>(pascals));
        let mut bench = Bench::new();
        let died_at = Micros(1_000);
        bench.step_with(died_at, &[event(died_at, airspeed_sample(100.0))]);
        bench.steps(250);
        let back_at = Micros(1_001_000);
        bench.step_with(back_at, &[event(back_at, airspeed_sample(200.0))]);
        bench.steps(5);

        let expected = |time| match time {
            Micros(..=301_000) => reading(100.0),
            Micros(..=1_001_000) => None,
            _ => reading(200.0),
        };
        let known = known_airspeeds(&bench);
        assert_eq!(known.len(), 51);
        for (time, airspeed) in known {
            assert_eq!(airspeed, expected(time), "{time:?}");
        }
    }

    /// What counts is when it was measured, and not when it came.
    #[test]
    fn a_reading_of_the_airspeed_that_comes_too_late_counts_as_none() {
        let mut bench = Bench::new();
        bench.steps(249);
        let now = time_of(250);
        let late = event(Micros(690_000), airspeed_sample(100.0));
        bench.step_with(now, &[event(now, imu_sample()), late]);
        assert_eq!(known_airspeeds(&bench).last(), Some(&(now, None)));
    }

    /// The good reading stays, and the next good one replaces it. A time in the future would make each of them an old
    /// one.
    #[test]
    fn only_a_newer_good_reading_of_the_airspeed_replaces_a_good_one() {
        let now = Micros(20_000);
        let not_a_number = ControlFault::Navigation(NavError::NonFinite { what: "airspeed" });
        let in_the_future = ControlFault::Navigation(NavError::TimeMismatch {
            expected: now,
            found: Micros(60_000_000),
        });
        for (measured_at, pascals, fault) in [
            (now, f64::NAN, Some(not_a_number)),
            (Micros(60_000_000), 300.0, Some(in_the_future)),
            (Micros(10_000), 300.0, None),
        ] {
            let mut bench = Bench::new();
            bench.steps(4);
            let events = [
                event(now, imu_sample()),
                event(Micros(18_000), airspeed_sample(100.0)),
                event(measured_at, airspeed_sample(pascals)),
            ];
            let status = bench.step_with(now, &events).status;
            assert_eq!(status.event.map(|failure| failure.fault), fault);
            bench.samples = 5;
            bench.steps(4);
            let next = time_of(10);
            let events = [event(next, imu_sample()), event(Micros(38_000), airspeed_sample(200.0))];
            bench.step_with(next, &events);
            let pressures: Vec<_> = known_airspeeds(&bench).iter().map(|(_, pressure)| *pressure).collect();
            let good = [100.0, 200.0].map(|number| Some(Pressure::new::<pressure::pascal>(number)));
            assert_eq!(pressures, good, "{pascals} Pa at {measured_at:?}");
        }
    }

    #[test]
    fn before_the_first_leg_the_actuators_stay_at_the_start() {
        let mut bench = Bench::without_a_leg();
        let output = bench.steps(50);
        assert_eq!(output.actuators, setting(0, 0.0));
        let no_leg = Failure {
            since: Micros(20_000),
            fault: ControlFault::Path("there is no leg to follow"),
        };
        let expected = Status {
            path: Some(no_leg),
            ..Status::default()
        };
        assert_eq!(output.status, expected);

        bench.autopilot.follow(leg(100.0), speed()).unwrap();
        let output = bench.steps(5);
        assert_eq!(output.actuators, setting(1, 1.0));
        assert_eq!(output.status.path, None);
        // It isn't told of the time that it has waited.
        assert_near(&[bench.autopilot.vehicle.commands[0].elapsed], 0.02);
        assert_near(&bench.autopilot.attitude_law.elapsed, 0.004);
    }

    /// Lets a part fail with the samples 11 to 20, and checks what that does to the actuators and what the status says
    /// about it.
    ///
    /// Before, the actuators have the setting of the 6th allocation and the 2nd command. `after` is the one that they
    /// have at the end.
    fn check_failure(trouble: Trouble, after: Setting, status: fn(Failure) -> Status, since: u64, fault: ControlFault) {
        let mut bench = Bench::new();
        let before = bench.steps(10);
        assert_eq!(before.actuators, setting(6, 2.0));
        let mut healthy = before.status;
        assert_eq!(
            healthy,
            Status {
                setpoint: healthy.setpoint,
                ..Status::default()
            }
        );

        bench.switch.0.set(trouble);
        let output = bench.steps(10);
        assert_eq!(output.actuators, after, "{trouble:?}");
        let since = time_of(since);
        let expected = Status {
            setpoint: healthy.setpoint,
            ..status(Failure { since, fault })
        };
        assert_eq!(output.status, expected, "{trouble:?}");

        bench.switch.0.set(Trouble::None);
        let output = bench.steps(5);
        healthy.setpoint = output.status.setpoint;
        assert_eq!(output.status, healthy, "{trouble:?}");
        assert_ne!(output.actuators, after, "{trouble:?}");
    }

    #[test]
    fn a_refused_event_stops_nothing() {
        let status = |failure| Status {
            event: Some(failure),
            ..Status::default()
        };
        check_failure(Trouble::Filter, setting(16, 4.0), status, 11, FILTER_ERROR.into());
    }

    /// A torque that nobody controls would turn the vehicle over.
    #[test]
    fn without_a_state_for_the_present_time_the_thrust_goes_on_without_a_torque() {
        let status = |failure| Status {
            state: Some(failure),
            ..Status::default()
        };
        let fault = NavError::TimeMismatch {
            expected: Micros(80_000),
            found: Micros(40_000),
        };
        check_failure(Trouble::OldSolution, setting(16, 2.0), status, 11, fault.into());

        let mut bench = Bench::new();
        bench.steps(10);
        assert_ne!(bench.autopilot.vehicle.last_torque, Vec3::zeros());
        bench.switch.0.set(Trouble::OldSolution);
        bench.step();
        assert_eq!(bench.autopilot.vehicle.last_torque, Vec3::zeros());
    }

    #[test]
    fn before_the_first_command_there_is_no_thrust_to_go_on_with() {
        let mut bench = Bench::new();
        bench.switch.0.set(Trouble::OldSolution);
        assert_eq!(bench.steps(10).actuators, setting(0, 0.0));
    }

    #[test]
    fn the_output_has_the_state_for_the_present_time() {
        let mut bench = Bench::new();
        let output = bench.steps(5);
        assert_eq!(output.state, Some(bench.autopilot.vehicle.commands[0].state));
        bench.switch.0.set(Trouble::OldSolution);
        assert_eq!(bench.step().state, None);
    }

    /// The motors of a vehicle on the ground are idle, while its estimator goes on.
    #[test]
    fn actuators_that_are_set_directly_stay_until_there_is_something_to_fly() {
        let idle = setting(99, 0.5);
        let mut bench = Bench::new();
        bench.steps(10);
        bench.autopilot.set_actuators(idle);
        let output = bench.steps(10);
        assert_eq!(output.actuators, idle);
        assert_eq!(output.status, Status::default());
        assert_eq!(output.state.unwrap().time, time_of(20));
        assert_eq!(bench.autopilot.estimator.given.len(), 20);

        // Neither does the loss of the state change them.
        bench.switch.0.set(Trouble::OldSolution);
        assert_eq!(bench.steps(5).actuators, idle);
        bench.switch.0.set(Trouble::None);

        // No part is told of the time that has gone by.
        bench.autopilot.follow(leg(100.0), speed()).unwrap();
        assert_eq!(bench.step().actuators, setting(7, 3.0));
        assert_near(&[bench.autopilot.vehicle.commands[2].elapsed], 0.02);
        assert_near(&bench.autopilot.attitude_law.elapsed, 0.004);
        assert_eq!(bench.autopilot.attitude_law.resets, 1);

        bench.autopilot.set_actuators(idle);
        bench.autopilot.command(Order::Stay);
        bench.steps(5);
        assert_eq!(bench.autopilot.vehicle.commands[3].order, Order::Stay);
    }

    #[test]
    fn an_airspeed_that_the_vehicle_cannot_use_stops_nothing() {
        let status = |failure| Status {
            airspeed: Some(failure),
            ..Status::default()
        };
        let fault = ControlFault::AirspeedNotBelieved;
        check_failure(Trouble::Airspeed, setting(16, 4.0), status, 11, fault);
    }

    /// Whoever waits for the loss of the state must see when it began, whatever else is refused before and after.
    #[test]
    fn a_refused_event_does_not_hide_the_loss_of_the_state() {
        let mut bench = Bench::new();
        bench.steps(10);
        bench.switch.0.set(Trouble::Refusal);
        let now = Micros(41_000);
        let status = bench.step_with(now, &[event(now, airspeed_sample(100.0))]).status;
        let refused = |since| Failure {
            since,
            fault: REFUSAL.into(),
        };
        assert_eq!((status.event, status.state), (Some(refused(now)), None));
        let status = bench.steps(3).status;
        assert_eq!(status.event, Some(refused(now)));
        assert_eq!(status.state.unwrap().since, time_of(11));
    }

    /// Later errors are often only what the first one led to.
    #[test]
    fn the_status_has_the_first_error_of_a_step() {
        let mut bench = Bench::new();
        bench.step();
        bench.autopilot.estimator.data_end = Some(time_of(1));
        let mut events = [sample(time_of(2)), sample(time_of(1)), sample(Micros(9_000))];
        events[2].measured_at = time_of(2);
        let fault = bench.step_with(time_of(2), &events).status.event.unwrap().fault;
        let first = NavError::TimeMismatch {
            expected: time_of(3),
            found: time_of(1),
        };
        assert_eq!(fault, first.into());
    }

    /// The rate is that of a change from one command to the next. It is right until the next command is due.
    #[test]
    fn a_held_attitude_does_not_turn() {
        for trouble in [Trouble::Path, Trouble::Command] {
            let mut bench = Bench::new();
            bench.steps(14);
            assert_eq!(bench.autopilot.attitude_law.wanted_rate, Vector3::z());
            bench.switch.0.set(trouble);
            bench.step();
            assert_eq!(
                bench.autopilot.attitude_law.wanted_rate,
                Vector3::zeros(),
                "{trouble:?}"
            );
            bench.switch.0.set(Trouble::None);
            bench.steps(5);
            assert_eq!(bench.autopilot.attitude_law.wanted_rate, Vector3::z(), "{trouble:?}");
        }
    }

    /// They fail first with the 15th sample, since the 11th to the 14th are only for the attitude.
    #[test]
    fn if_the_path_or_the_command_fails_the_vehicle_holds_its_last_attitude() {
        let after = setting(16, 2.0);
        let status = |failure| Status {
            path: Some(failure),
            ..Status::default()
        };
        check_failure(Trouble::Path, after, status, 15, PATH_ERROR.into());
        let status = |failure| Status {
            command: Some(failure),
            ..Status::default()
        };
        check_failure(Trouble::Command, after, status, 15, COMMAND_ERROR);
    }

    #[test]
    fn if_the_attitude_law_or_the_allocation_fails_the_actuators_stay() {
        let after = setting(6, 2.0);
        let status = |failure| Status {
            attitude: Some(failure),
            ..Status::default()
        };
        check_failure(Trouble::Attitude, after, status, 11, ATTITUDE_ERROR.into());
        let status = |failure| Status {
            allocation: Some(failure),
            ..Status::default()
        };
        check_failure(Trouble::Allocation, after, status, 11, ALLOCATION_ERROR);
    }

    #[test]
    fn its_estimator_can_be_read() {
        let mut bench = Bench::new();
        bench.step();
        assert_eq!(bench.autopilot.estimator().solution().time, time_of(1));
    }

    #[test]
    fn a_part_that_works_again_is_told_how_long_it_has_not() {
        let mut bench = Bench::new();
        bench.steps(10);
        for (trouble, elapsed) in [(Trouble::Command, 0.12), (Trouble::OldSolution, 0.104)] {
            bench.switch.0.set(trouble);
            bench.steps(25);
            bench.switch.0.set(Trouble::None);
            bench.steps(5);
            let last = match trouble {
                Trouble::Command => bench.autopilot.vehicle.commands.last().unwrap().elapsed,
                _ => bench
                    .autopilot
                    .attitude_law
                    .elapsed
                    .iter()
                    .rev()
                    .nth(4)
                    .copied()
                    .unwrap(),
            };
            assert_near(&[last], elapsed);
        }
    }

    /// Between two samples, the state is that of the last one. It is too old once the next one should have come.
    #[test]
    fn a_state_is_for_the_present_time_until_the_next_sample_is_due() {
        let mut bench = Bench::new();
        bench.steps(10);
        assert_eq!(bench.step_with(Micros(43_999), &[]).status.state, None);
        let now = Micros(44_000);
        let error = NavError::TimeMismatch {
            expected: now,
            found: Micros(40_000),
        };
        let failure = Failure {
            since: now,
            fault: error.into(),
        };
        assert_eq!(bench.step_with(now, &[]).status.state, Some(failure));
    }

    #[test]
    fn before_the_first_sample_there_is_a_state_for_the_start_only() {
        let mut bench = Bench::new();
        assert_eq!(bench.step_with(Micros(0), &[]).status, Status::default());
        assert!(bench.step_with(Micros(1), &[]).status.state.is_some());
    }

    #[test]
    fn a_command_needs_at_least_one_sample() {
        let Bench { autopilot, .. } = Bench::new();
        let result = Autopilot::new(
            autopilot.estimator,
            autopilot.follower,
            autopilot.attitude_law,
            autopilot.vehicle,
            config(0),
        );
        let error = ControlFault::Setting("samples_per_command is zero");
        assert_eq!(result.err(), Some(error));
    }

    fn orders<L>(bench: &Bench<L>) -> Vec<Order> {
        bench
            .autopilot
            .vehicle
            .commands
            .iter()
            .map(|command| command.order)
            .collect()
    }

    #[test]
    fn a_command_is_held_until_the_next_leg() {
        let mut bench = Bench::without_a_leg();
        bench.autopilot.command(Order::Stay);
        let output = bench.steps(10);
        assert_eq!(output.actuators, setting(6, 2.0));
        // It needs no path.
        assert_eq!(output.status, Status::default());
        bench.autopilot.follow(leg(100.0), speed()).unwrap();
        let output = bench.steps(5);
        assert!(output.status.setpoint.is_some());
        assert_eq!(orders(&bench), [Order::Stay, Order::Stay, Order::FollowThePath]);
    }

    #[test]
    fn a_command_ends_the_leg() {
        let mut bench = Bench::new();
        bench.steps(5);
        bench.switch.0.set(Trouble::Path);
        assert!(bench.steps(5).status.path.is_some());
        bench.autopilot.command(Order::Stay);
        assert_eq!(bench.steps(5).status, Status::default());
        assert_eq!(orders(&bench), [Order::FollowThePath, Order::Stay]);
    }

    #[test]
    fn a_leg_that_is_refused_does_not_end_a_command() {
        let mut bench = Bench::without_a_leg();
        bench.autopilot.command(Order::Stay);
        bench.autopilot.follow(leg(0.5), speed()).unwrap_err();
        assert_eq!(bench.steps(5).status, Status::default());
        assert_eq!(orders(&bench), [Order::Stay]);
    }

    /// After a command, the course and the integral of the last leg are old. From one leg to the next, they are not.
    #[test]
    fn a_leg_after_a_command_begins_like_the_first() {
        let point = |north, east| PathPoint {
            north: Length::new::<length::meter>(north),
            east: Length::new::<length::meter>(east),
            height: Length::new::<length::meter>(100.0),
        };
        let first_leg = Leg::Line {
            from: point(0.0, 10.0),
            to: point(100.0, 10.0),
        };
        let second_leg = Leg::Line {
            from: point(-10.0, 0.0),
            to: point(-10.0, -100.0),
        };
        // It moves to the north-east, and all the time it is beside both legs.
        let bench = || {
            let path_law = IntegralLineOfSight::new(6.25, 0.75).unwrap();
            let mut bench = Bench::with_path_law(path_law, Switch(Rc::new(Cell::new(Trouble::None))));
            let velocity = Vec3::north_east_down::<velocity::meter_per_second>(3.0, 4.0, 0.0);
            bench.autopilot.estimator.solution.velocity = plane().axes() * velocity;
            bench
        };
        let first_setpoint = |mut bench: Bench<IntegralLineOfSight<f64>>| {
            bench.autopilot.follow(second_leg, speed()).unwrap();
            bench.steps(5).status.setpoint.unwrap()
        };
        let of_a_new_autopilot = first_setpoint(bench());

        let mut after_a_command = bench();
        after_a_command.autopilot.follow(first_leg, speed()).unwrap();
        after_a_command.steps(50);
        after_a_command.autopilot.command(Order::Stay);
        after_a_command.steps(50);
        assert_eq!(first_setpoint(after_a_command), of_a_new_autopilot);

        let mut after_a_leg = bench();
        after_a_leg.autopilot.follow(first_leg, speed()).unwrap();
        after_a_leg.steps(50);
        assert_ne!(first_setpoint(after_a_leg), of_a_new_autopilot);
    }

    /// A gap that is noticed with the sample after it.
    fn gap(from: Micros, until: Micros) -> SensorEvent {
        SensorEvent {
            available_at: Micros(until.0.saturating_add(INTERVAL.0)),
            ..event(from, SensorSample::ImuGap { until })
        }
    }

    /// The IMU sample that ends at `end`.
    fn sample(end: Micros) -> SensorEvent {
        event(end, imu_sample())
    }

    /// The motion of so many IMU samples in one, which stands in for a hole until `end`.
    fn repeated(samples: u32, end: Micros) -> SensorEvent {
        let mut filled = SensorEvent {
            available_at: Micros(end.0.saturating_add(INTERVAL.0)),
            ..sample(end)
        };
        if let SensorSample::Imu(motion) = &mut filled.sample {
            motion.angle = motion.angle * f64::from(samples);
            motion.velocity = motion.velocity * f64::from(samples);
            motion.interval = Micros(INTERVAL.0.saturating_mul(samples.into()));
        }
        filled
    }

    #[test]
    fn a_short_hole_in_the_imu_data_is_filled_with_the_last_motion() {
        let mut bench = Bench::new();
        bench.step_with(time_of(1), &[sample(time_of(1))]);
        let output = bench.step_with(time_of(5), &[sample(time_of(5))]);
        let expected = Status {
            without_imu_data: Micros(12_000),
            ..Status::default()
        };
        assert_eq!(output.status, expected);
        let expected = [sample(time_of(1)), repeated(3, time_of(4)), sample(time_of(5))];
        assert_eq!(bench.autopilot.estimator.given, expected);
        // The time without data belongs to one step.
        let output = bench.step_with(time_of(6), &[sample(time_of(6))]);
        assert_eq!(output.status, Status::default());
    }

    /// The clock of an IMU is never exact, so three lost samples of 4 ms can take a little more than 12 ms.
    #[test]
    fn a_hole_that_is_a_microsecond_longer_than_three_samples_is_filled_too() {
        let mut bench = Bench::new();
        bench.step_with(time_of(1), &[sample(time_of(1))]);
        let late = Micros(20_001);
        bench.step_with(late, &[sample(late)]);
        let filled = bench.autopilot.estimator.given.get(1).map(|event| event.sample);
        let Some(SensorSample::Imu(motion)) = filled else {
            panic!("the hole wasn't filled: {filled:?}");
        };
        assert_eq!(motion.interval, Micros(12_001));
    }

    #[test]
    fn over_a_longer_hole_the_estimator_coasts() {
        let mut bench = Bench::new();
        bench.step_with(time_of(1), &[sample(time_of(1))]);
        let output = bench.step_with(time_of(6), &[sample(time_of(6))]);
        assert_eq!(output.status.without_imu_data, Micros(16_000));
        let expected = [sample(time_of(1)), gap(time_of(1), time_of(5)), sample(time_of(6))];
        assert_eq!(bench.autopilot.estimator.given, expected);
    }

    /// Also the first one after the start may be missing. There is no motion yet that could stand in for it.
    #[test]
    fn the_imu_data_begin_at_the_time_of_the_solution() {
        let mut bench = Bench::new();
        bench.step_with(time_of(2), &[sample(time_of(2))]);
        let expected = [gap(Micros(0), time_of(1)), sample(time_of(2))];
        assert_eq!(bench.autopilot.estimator.given, expected);
    }

    #[test]
    fn a_refused_imu_sample_is_filled_in() {
        let mut bench = Bench::new();
        bench.step();
        bench.switch.0.set(Trouble::Refusal);
        let output = bench.step();
        let refusal = Failure {
            since: time_of(2),
            fault: REFUSAL.into(),
        };
        assert_eq!(output.status.event, Some(refusal));
        bench.switch.0.set(Trouble::None);
        let output = bench.step();
        let expected = Status {
            without_imu_data: INTERVAL,
            ..Status::default()
        };
        assert_eq!(output.status, expected);
        let expected = [
            sample(time_of(1)),
            sample(time_of(2)),
            repeated(1, time_of(2)),
            sample(time_of(3)),
        ];
        assert_eq!(bench.autopilot.estimator.given, expected);
    }

    /// The estimator has taken it in, although a step of its filter failed.
    #[test]
    fn an_imu_sample_with_a_failure_of_the_filter_is_not_bridged() {
        let mut bench = Bench::new();
        bench.switch.0.set(Trouble::Filter);
        let output = bench.steps(3);
        assert_eq!(output.status.without_imu_data, Micros(0));
        assert_eq!(
            bench.autopilot.estimator.given,
            [1, 2, 3].map(|number| sample(time_of(number)))
        );
    }

    /// The hole before a sample may be bridged with an error, and the sample itself taken in without one.
    #[test]
    fn an_error_of_the_bridging_is_in_the_status() {
        let mut bench = Bench::new();
        bench.step();
        bench.autopilot.estimator.data_end = Some(Micros(4_500));
        let status = bench.step_with(time_of(3), &[sample(time_of(3))]).status;
        let error = NavError::TimeMismatch {
            expected: Micros(8_500),
            found: time_of(2),
        };
        assert_eq!(status.event.unwrap().fault, error.into());
    }

    /// A driver that knows of a hole can say so. It is bridged like any other, and only once.
    #[test]
    fn a_gap_that_comes_as_an_event_is_bridged_once() {
        let mut bench = Bench::new();
        let events = [sample(time_of(1)), gap(time_of(1), time_of(3)), sample(time_of(4))];
        let output = bench.step_with(time_of(4), &events);
        assert_eq!(output.status.without_imu_data, Micros(8_000));
        let expected = [sample(time_of(1)), repeated(2, time_of(3)), sample(time_of(4))];
        assert_eq!(bench.autopilot.estimator.given, expected);
    }

    /// The time stamp of the second sample or gap is wrong. It would take the estimate a minute ahead, and every sample
    /// after it would come too late. The estimator doesn't get to see it, even if its interval fits.
    #[test]
    fn nothing_that_ends_in_the_future_reaches_the_estimator() {
        let minute = Micros(60_000_000);
        let mut long = sample(minute);
        if let SensorSample::Imu(motion) = &mut long.sample {
            motion.interval = Micros(59_996_000);
        }
        for wrong in [sample(minute), long, gap(time_of(1), minute)] {
            let mut bench = Bench::new();
            bench.step();
            let status = bench.step_with(time_of(2), &[wrong]).status;
            let error = NavError::TimeMismatch {
                expected: time_of(2),
                found: minute,
            };
            assert_eq!(status.event.unwrap().fault, error.into());
            let status = bench.step_with(time_of(3), &[sample(time_of(3))]).status;
            assert_eq!((status.event, status.state), (None, None));
            let expected = [sample(time_of(1)), repeated(1, time_of(2)), sample(time_of(3))];
            assert_eq!(bench.autopilot.estimator.given, expected);
        }
    }

    /// After an error, an estimator may have taken in more than the time of its solution shows. When it refuses what
    /// doesn't follow on, it says where the IMU data have to go on.
    #[test]
    fn the_imu_data_go_on_where_the_estimator_says() {
        let mut bench = Bench::new();
        bench.step();
        bench.autopilot.estimator.data_end = Some(time_of(3));
        let status = bench.step_with(time_of(2), &[sample(time_of(2))]).status;
        assert!(status.event.is_some());
        for (number, data_end) in [(5, 5), (6, 6)] {
            let status = bench.step_with(time_of(number), &[sample(time_of(number))]).status;
            assert_eq!((status.event, status.state), (None, None), "{number}");
            assert_eq!(bench.autopilot.estimator.data_end, Some(time_of(data_end)));
        }
        assert_eq!(bench.autopilot.estimator.given[2], repeated(1, time_of(4)));
    }

    /// After a hole, the solution is older than the IMU data that the estimator has. A sample that it refuses then, for
    /// whatever reason, must not take the autopilot back to that time.
    #[test]
    fn a_refused_sample_after_a_hole_does_not_open_the_hole_again() {
        let mut bench = Bench::new();
        bench.step();
        bench.switch.0.set(Trouble::OldSolution);
        bench.step_with(time_of(2), &[gap(time_of(1), time_of(2))]);
        bench.switch.0.set(Trouble::Refusal);
        bench.step_with(time_of(3), &[sample(time_of(3))]);
        bench.switch.0.set(Trouble::None);
        bench.step_with(time_of(4), &[sample(time_of(4))]);
        assert_eq!(
            bench.autopilot.estimator.given[3..],
            [repeated(1, time_of(3)), sample(time_of(4))]
        );
    }

    /// Control works with what an IMU sample measured. One that the estimator had already brings nothing new.
    #[test]
    fn a_sample_that_comes_twice_counts_once() {
        let mut bench = Bench::new();
        let before = bench.steps(7);
        bench.autopilot.estimator.data_end = Some(time_of(7));
        let output = bench.step_with(time_of(7), &[sample(time_of(7))]);
        assert_eq!(output.actuators, before.actuators);
        assert_eq!(output.status.attitude, None);
        assert!(output.status.event.is_some());
        // The second command comes with the tenth sample all the same, and not with the ninth.
        assert_eq!(bench.steps(2).actuators, setting(5, 1.0));
        assert_eq!(bench.step().actuators, setting(6, 2.0));
    }

    #[test]
    fn a_failure_of_the_path_begins_with_its_leg() {
        let mut bench = Bench::without_a_leg();
        bench.steps(10);
        bench.autopilot.follow(leg(100.0), speed()).unwrap();
        assert_eq!(bench.step().status.path, None);
        bench.switch.0.set(Trouble::Path);
        assert_eq!(bench.steps(4).status.path.unwrap().since, time_of(15));
    }

    /// What a refused sample measured counts for nothing: here, that the vehicle turns at 1000 rad/s.
    #[test]
    fn the_rate_is_not_that_of_a_refused_sample() {
        let mut bench = Bench::new();
        bench.steps(4);
        bench.step();
        bench.switch.0.set(Trouble::Refusal);
        let mut wrong = sample(time_of(5));
        if let SensorSample::Imu(increment) = &mut wrong.sample {
            increment.angle = increment.angle * 1000.0;
        }
        bench.step_with(time_of(5), &[wrong]);
        bench.switch.0.set(Trouble::None);
        let state = bench.autopilot.state(time_of(5)).unwrap();
        assert!(state.rate.get::<angular_velocity::radian_per_second>().norm() < 1.001);
    }

    /// In metres.
    fn place(north: f64, height: f64) -> PathPoint {
        PathPoint {
            north: Length::new::<length::meter>(north),
            east: Length::new::<length::meter>(20.0),
            height: Length::new::<length::meter>(height),
        }
    }

    /// At its speed, the vehicle can turn on 2.5 m at a height of 100 m, and on 5 m at 200 m.
    #[test]
    fn a_leg_may_turn_as_fast_as_the_vehicle_can_at_its_speed_and_height() {
        let mut bench = Bench::new();
        let orbit = |radius, height| Leg::Orbit {
            center: place(0.0, height),
            radius: Length::new::<length::meter>(radius),
            direction: Turn::Right,
            turns: None,
        };
        assert_eq!(bench.autopilot.follow(orbit(2.6, 100.0), speed()), Ok(()));
        let tight = ControlFault::Path("the orbit is tighter than the course rate allows");
        assert_eq!(bench.autopilot.follow(orbit(2.4, 100.0), speed()), Err(tight));
        assert_eq!(bench.autopilot.follow(orbit(2.4, 100.0), speed() * 0.9), Ok(()));
        assert_eq!(bench.autopilot.follow(orbit(4.8, 200.0), speed()), Err(tight));
        assert_eq!(bench.autopilot.follow(orbit(5.2, 200.0), speed()), Ok(()));
    }

    /// Up or down, the highest point of a line counts.
    #[test]
    fn a_leg_that_goes_too_high_is_refused() {
        let mut bench = Bench::new();
        let mut follow = |from, to| {
            let (from, to) = (place(0.0, from), place(100.0, to));
            bench.autopilot.follow(Leg::Line { from, to }, speed())
        };
        assert_eq!(follow(HIGHEST, HIGHEST - 10.0), Ok(()));
        assert_eq!(follow(HIGHEST + 1.0, HIGHEST - 10.0), Err(TOO_HIGH));
        assert_eq!(follow(HIGHEST - 10.0, HIGHEST + 1.0), Err(TOO_HIGH));
    }

    /// Whoever waits for the end of a leg must not take the way that was left of the last one for that of the new one.
    #[test]
    fn a_new_leg_has_no_setpoint_before_it_is_followed() {
        let mut bench = Bench::new();
        let remaining = |output: Output<Setting>| output.status.setpoint.and_then(|setpoint| setpoint.remaining);
        let metres = Length::new::<length::meter>;
        assert_eq!(remaining(bench.steps(5)), Some(metres(100.0)));
        // The new leg is too short, so the old one stays.
        bench.autopilot.follow(leg(0.5), speed()).unwrap_err();
        assert_eq!(remaining(bench.step()), Some(metres(100.0)));
        bench.autopilot.follow(leg(50.0), speed()).unwrap();
        assert_eq!(remaining(bench.step()), None);
        assert_eq!(remaining(bench.steps(3)), Some(metres(50.0)));
    }
}
