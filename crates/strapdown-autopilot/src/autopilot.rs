//! The standard autopilot: all parts, put together into one step.
//!
//! [`Autopilot::step`] is called with every IMU sample. It goes through the parts in this order:
//!
//! 1. The **estimator** takes in the sensor events, and says where the vehicle is and how it moves.
//! 2. The **path follower** says how to go on along the leg.
//! 3. The **vehicle** makes a command of its own from that, and says which attitude and thrust it needs.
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
//! | The path or the vehicle's command | The vehicle holds the attitude and thrust that it wanted last |
//! | The attitude law or the allocation | The actuators stay as they were set last |
//! | There is no state for the present time | The actuators stay as they were set last |
//!
//! This bridges a short failure. After a longer one, something else has to act, and the status says when.
//!
//! # Before the first leg
//!
//! The actuators stay at [`AutopilotConfig::start_actuators`]. For a vehicle on the ground, those are motors that
//! stand still. **A flight that starts in the air needs its leg before the first step.** The status says that the path
//! fails, since there is nothing to follow.

use strapdown::uom::si::f64::{Pressure, Time, Velocity};
use strapdown::{
    Estimator, ImuIncrement, MeasurementReport, Micros, NavError, SensorEvent, SensorSample, TangentPlane, Vec3,
};

use crate::{
    AttitudeLaw, AttitudeThrust, ControlFault, CourseLaw, FlightState, FromPath, Leg, PathFollower, PathSetpoint,
    Vehicle, torque_and_thrust,
};

/// The settings of an [`Autopilot`]. `A` is what the vehicle's actuators are set to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutopilotConfig<A> {
    /// The plane on which control works, and on which the legs are given.
    pub plane: TangentPlane,
    /// What the actuators are set to until the first leg.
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
    /// How the autopilot is getting on.
    pub status: Status,
}

/// How an [`Autopilot`] is getting on: which of its parts fail, and where the vehicle is on its leg.
///
/// A part that works, or that wasn't needed yet, has no [`Failure`]. The path and the command are needed only every
/// few samples, so a failure of theirs stays here until the next time.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Status {
    /// The estimator refused an event, or its solution isn't for the present time.
    pub estimator: Option<Failure>,
    /// The [`PathFollower`] failed, or has no leg yet.
    pub path: Option<Failure>,
    /// [`Vehicle::attitude_and_thrust`] failed.
    pub command: Option<Failure>,
    /// The [`AttitudeLaw`] failed.
    pub attitude: Option<Failure>,
    /// [`Vehicle::allocate`] failed.
    pub allocation: Option<Failure>,
    /// What the path asked for last, with the distance from the leg and the way that is left. `None` until the path
    /// has been worked out for the leg given to [`Autopilot::follow`] last.
    pub setpoint: Option<PathSetpoint>,
}

/// Why a part fails, and since when.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Failure {
    /// The time of the first failure after the part worked last.
    pub since: Micros,
    /// Why it failed last.
    pub fault: ControlFault,
}

/// Flies a vehicle along legs, from sensor events to actuator settings. The [module](self) says how.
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
/// use strapdown_autopilot::strapdown::uom::si::angular_velocity;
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
///     let max_course_rate = AngularVelocity::new::<angular_velocity::radian_per_second>(1.0);
///     let follower = PathFollower::new(path_law, max_course_rate)?;
///     let mut autopilot = Autopilot::new(estimator, follower, attitude_law, vehicle, config)?;
///     autopilot.follow(leg, speed)?;
///
///     // From here on, with every IMU sample.
///     let output = autopilot.step(Micros(4_000), events, &mut |_| {});
///     if let Some(failure) = output.status.estimator {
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
    /// Until the first one comes, one of a vehicle that has been at rest for a microsecond.
    newest_sample: ImuIncrement,
    samples_since_command: u32,
    /// From the newest airspeed sample.
    dynamic_pressure: Option<Pressure>,
    /// For the present leg.
    setpoint: Option<PathSetpoint>,
    /// What the last command needs. `None` before the first.
    wanted: Option<AttitudeThrust>,
    actuators: V::Actuators,
}

impl<E, L, A, V> Autopilot<E, L, A, V>
where
    E: Estimator,
    L: CourseLaw,
    A: AttitudeLaw,
    V: Vehicle,
    V::Command: FromPath,
{
    /// An autopilot of these parts. It has no leg yet: [`follow`](Self::follow) gives it one.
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
            estimator,
            follower,
            attitude_law,
            vehicle,
            progress: Progress::default(),
            newest_sample: ImuIncrement {
                angle: Vec3::zeros(),
                velocity: Vec3::zeros(),
                interval: Micros(1),
            },
            samples_since_command: 0,
            dynamic_pressure: None,
            setpoint: None,
            wanted: None,
            actuators: config.start_actuators,
            config,
        })
    }

    /// Follows `leg` from now on, at `speed`: that of [`PathFollower::start`], which this calls.
    ///
    /// # Errors
    ///
    /// Those of [`PathFollower::start`]. The vehicle then stays on the leg that it has.
    pub fn follow(&mut self, leg: Leg, speed: Velocity) -> Result<(), ControlFault> {
        self.follower.start(leg, speed)?;
        self.setpoint = None;
        Ok(())
    }

    /// Goes through all parts once, as the [module](self) says, and gives what the actuators should do from `now` on.
    ///
    /// Call it once per IMU sample, with all `events` that have become available since the last call, the oldest
    /// first. `report` gets what [`Estimator::handle`] reports of the measurements.
    ///
    /// The state must be for the present time: older than `now` by less than the interval of the newest IMU sample.
    /// In a call without an IMU sample the actuators stay as they are, but its events count.
    ///
    /// **If an IMU sample is lost or refused, put an [`ImuGap`](SensorSample::ImuGap) in its place.** An
    /// [`Ins`](strapdown::Ins) takes no later sample without it, so there would be no state any more, and the
    /// actuators would stay as they are for good.
    pub fn step(
        &mut self,
        now: Micros,
        events: &[SensorEvent],
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Output<V::Actuators> {
        let handled = self.take_in(events, report);
        let state = self.state(now);
        self.progress.estimator.note(now, handled.and(state));
        if let Ok(state) = state
            && events.iter().any(|event| matches!(event.sample, SensorSample::Imu(_)))
        {
            self.control(&state);
        }
        Output {
            actuators: self.actuators,
            status: self.status(),
        }
    }

    /// The estimator takes in `events`, also those after one that it refuses. The first error is returned.
    fn take_in(
        &mut self,
        events: &[SensorEvent],
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), ControlFault> {
        let mut outcome = Ok(());
        for event in events {
            match event.sample {
                SensorSample::Imu(sample) => {
                    self.newest_sample = sample;
                    self.samples_since_command = self.samples_since_command.saturating_add(1);
                }
                SensorSample::Airspeed(sample) => self.dynamic_pressure = Some(sample.dynamic_pressure),
                _ => {}
            }
            let handled = self.estimator.handle(event, report);
            outcome = outcome.and(handled);
        }
        Ok(outcome?)
    }

    /// The state for the time `now`.
    fn state(&self, now: Micros) -> Result<FlightState, ControlFault> {
        let solution = self.estimator.solution();
        let ImuIncrement { angle, interval, .. } = self.newest_sample;
        if now.since(solution.time).is_none_or(|age| age >= interval) {
            let (expected, found) = (now, solution.time);
            return Err(NavError::TimeMismatch { expected, found }.into());
        }
        let gyro_rate = angle / interval.as_time();
        Ok(FlightState::new(
            &solution,
            gyro_rate,
            &self.config.plane,
            self.dynamic_pressure,
        )?)
    }

    /// From the state to the actuators.
    fn control(&mut self, state: &FlightState) {
        if self.samples_since_command >= self.config.samples_per_command {
            self.samples_since_command = 0;
            self.follow_path(state);
        }
        if let Some(wanted) = self.wanted {
            self.hold_attitude(&wanted, state);
        }
    }

    /// Finds out which attitude and thrust the leg needs now. If a part fails, the last ones stay.
    fn follow_path(&mut self, state: &FlightState) {
        let now = state.time;
        let usual_time = self.newest_sample.interval.as_time() * f64::from(self.config.samples_per_command);

        let elapsed = self.progress.path.elapsed(now, usual_time);
        let setpoint = self.follower.update(state, elapsed);
        let Some(setpoint) = self.progress.path.note(now, setpoint) else {
            return;
        };
        self.setpoint = Some(setpoint);

        let command = V::Command::from_path(&setpoint, state);
        let elapsed = self.progress.command.elapsed(now, usual_time);
        let wanted = self.vehicle.attitude_and_thrust(&command, state, elapsed);
        if let Some(wanted) = self.progress.command.note(now, wanted) {
            self.wanted = Some(wanted);
        }
    }

    /// Sets the actuators so that the vehicle gets the `wanted` attitude and thrust. If a part fails, they stay as they
    /// are.
    fn hold_attitude(&mut self, wanted: &AttitudeThrust, state: &FlightState) {
        let now = state.time;
        let usual_time = self.newest_sample.interval.as_time();

        let elapsed = self.progress.attitude.elapsed(now, usual_time);
        let demand = torque_and_thrust(&mut self.attitude_law, wanted, state, elapsed);
        let Some(demand) = self.progress.attitude.note(now, demand) else {
            return;
        };

        let allocated = self.vehicle.allocate(&demand, state);
        let Some(allocated) = self.progress.allocation.note(now, allocated) else {
            return;
        };
        self.attitude_law.hold(&allocated.missing.torque);
        self.actuators = allocated.actuators;
    }

    const fn status(&self) -> Status {
        let Progress {
            estimator,
            path,
            command,
            attitude,
            allocation,
        } = &self.progress;
        Status {
            estimator: estimator.failure,
            path: path.failure,
            command: command.failure,
            attitude: attitude.failure,
            allocation: allocation.failure,
            setpoint: self.setpoint,
        }
    }
}

/// How each part is getting on.
#[derive(Debug, Clone, Copy, Default)]
struct Progress {
    estimator: PartProgress,
    path: PartProgress,
    command: PartProgress,
    attitude: PartProgress,
    allocation: PartProgress,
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
        Allocated, AttitudeLaw, AttitudeThrust, ControlFault, FlightState, FromPath, Leg, PathFollower, PathPoint,
        PathSetpoint, TorqueThrust, Vehicle,
    };
    use orientate::vehicle::path::{CourseSetpoint, PathState};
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
        /// The estimator refuses events, but its solution is that of the present time.
        Event,
        /// The time of the estimator stands still.
        OldSolution,
        Path,
        Command,
        Attitude,
        Allocation,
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

    const EVENT_ERROR: NavError = NavError::Invalid { what: "event" };
    const PATH_ERROR: GuidanceError = GuidanceError::InvalidParameter;
    const COMMAND_ERROR: ControlFault = ControlFault::Control(ControlError::NotConverged);
    const ATTITUDE_ERROR: ControlError = ControlError::InvalidParameter;
    const ALLOCATION_ERROR: ControlFault = ControlFault::Control(ControlError::NonFinite);

    /// Says that the vehicle is at rest at the origin.
    struct AtRest {
        switch: Switch,
        solution: NavSolution,
        handled: u32,
    }

    impl Estimator for AtRest {
        fn handle(&mut self, event: &SensorEvent, _: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
            self.handled = self.handled.saturating_add(1);
            if matches!(event.sample, SensorSample::Imu(_)) && self.switch.0.get() != Trouble::OldSolution {
                self.solution.time = event.measured_at;
            }
            self.switch.check(Trouble::Event, EVENT_ERROR)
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

    /// Asks for no torque.
    struct NoTorque {
        switch: Switch,
        /// The time that had elapsed at each call that worked, in seconds.
        elapsed: Vec<f64>,
        missing: Vec3<Body, TorqueVector>,
    }

    impl Controller for NoTorque {
        type Scalar = f64;
        type Setpoint = AttitudeReference<f64>;
        type Measurement = AttitudeState<f64>;
        type Output = Vector3<f64>;

        fn update(
            &mut self,
            _: &AttitudeReference<f64>,
            _: &AttitudeState<f64>,
            elapsed: f64,
        ) -> Result<Vector3<f64>, ControlError> {
            self.switch.check(Trouble::Attitude, ATTITUDE_ERROR)?;
            self.elapsed.push(elapsed);
            Ok(Vector3::zeros())
        }

        fn reset(&mut self) {}
    }

    impl AttitudeLaw for NoTorque {
        fn hold(&mut self, missing: &Vec3<Body, TorqueVector>) {
            self.missing = *missing;
        }
    }

    struct Nothing;

    impl FromPath for Nothing {
        fn from_path(_: &PathSetpoint, _: &FlightState) -> Self {
            Self
        }
    }

    /// Asks for a thrust of 1 N with its first command, of 2 N with the second, and so on.
    struct CountingVehicle {
        switch: Switch,
        /// The state of each command that worked, and the time that had elapsed, in seconds.
        commands: Vec<(FlightState, f64)>,
        allocations: u32,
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

    impl Vehicle for CountingVehicle {
        type Command = Nothing;
        type Actuators = Setting;

        fn attitude_and_thrust(
            &mut self,
            _: &Nothing,
            now: &FlightState,
            elapsed: Time,
        ) -> Result<AttitudeThrust, ControlFault> {
            self.switch.check(Trouble::Command, COMMAND_ERROR)?;
            self.commands.push((*now, elapsed.get::<time::second>()));
            Ok(AttitudeThrust {
                attitude: Rot::identity(),
                rate: Vec3::zeros(),
                thrust: Force::new::<force::newton>(self.commands.len() as f64),
            })
        }

        fn allocate(&mut self, demand: &TorqueThrust, _: &FlightState) -> Result<Allocated<Setting>, ControlFault> {
            self.switch.check(Trouble::Allocation, ALLOCATION_ERROR)?;
            self.allocations = self.allocations.saturating_add(1);
            Ok(Allocated {
                actuators: Setting {
                    allocation: self.allocations,
                    thrust: demand.thrust,
                },
                missing: TorqueThrust {
                    torque: missing_torque(),
                    thrust: Force::new::<force::newton>(0.0),
                },
            })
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
    struct Bench {
        autopilot: Autopilot<AtRest, North, NoTorque, CountingVehicle>,
        switch: Switch,
        samples: u64,
    }

    impl Bench {
        fn without_a_leg() -> Self {
            let switch = Switch(Rc::new(Cell::new(Trouble::None)));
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
            let max_course_rate = AngularVelocity::new::<angular_velocity::radian_per_second>(1.0);
            let autopilot = Autopilot::new(
                AtRest {
                    switch: switch.clone(),
                    solution,
                    handled: 0,
                },
                PathFollower::new(North(switch.clone()), max_course_rate).unwrap(),
                NoTorque {
                    switch: switch.clone(),
                    elapsed: Vec::new(),
                    missing: Vec3::zeros(),
                },
                CountingVehicle {
                    switch: switch.clone(),
                    commands: Vec::new(),
                    allocations: 0,
                },
                config(5),
            );
            Self {
                autopilot: autopilot.unwrap(),
                switch,
                samples: 0,
            }
        }

        fn new() -> Self {
            let mut bench = Self::without_a_leg();
            bench.autopilot.follow(leg(100.0), speed()).unwrap();
            bench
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

    /// The vehicle turns at 1 rad/s to the right.
    fn imu_sample() -> SensorSample {
        let rate = Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.0, 0.0, 1.0);
        SensorSample::Imu(ImuIncrement {
            angle: rate * INTERVAL.as_time(),
            velocity: Vec3::zeros(),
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
        let between_commands: Vec<f64> = bench
            .autopilot
            .vehicle
            .commands
            .iter()
            .map(|(_, elapsed)| *elapsed)
            .collect();
        assert_near(&between_commands, 0.02);
        assert_near(&bench.autopilot.attitude_law.elapsed, 0.004);
        assert_eq!(bench.autopilot.attitude_law.missing, missing_torque());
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
        assert_eq!(output, before);
        assert_eq!(bench.autopilot.estimator.handled, 10);
        // The next command knows of it.
        bench.step();
        let (state, _) = bench.autopilot.vehicle.commands[1];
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
        let (state, _) = bench.autopilot.vehicle.commands[0];
        // The vehicle turns at 1 rad/s to the right. The Earth turns at 7e-5 rad/s.
        let turn = state.rate.get::<angular_velocity::radian_per_second>() - Vector3::z();
        assert!(turn.norm() < 1e-4, "{turn:?}");
        assert_eq!(state.dynamic_pressure, Some(Pressure::new::<pressure::pascal>(200.0)));
        assert_eq!(state.time, now);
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
        assert_near(&[bench.autopilot.vehicle.commands[0].1], 0.02);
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
    fn an_event_that_is_refused_stops_nothing() {
        let status = |failure| Status {
            estimator: Some(failure),
            ..Status::default()
        };
        check_failure(Trouble::Event, setting(16, 4.0), status, 11, EVENT_ERROR.into());
    }

    #[test]
    fn without_a_state_for_the_present_time_the_actuators_stay() {
        let status = |failure| Status {
            estimator: Some(failure),
            ..Status::default()
        };
        let fault = NavError::TimeMismatch {
            expected: Micros(80_000),
            found: Micros(40_000),
        };
        check_failure(Trouble::OldSolution, setting(6, 2.0), status, 11, fault.into());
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
    fn a_part_that_works_again_is_told_how_long_it_has_not() {
        let mut bench = Bench::new();
        bench.steps(10);
        for (trouble, elapsed) in [(Trouble::Command, 0.12), (Trouble::OldSolution, 0.104)] {
            bench.switch.0.set(trouble);
            bench.steps(25);
            bench.switch.0.set(Trouble::None);
            bench.steps(5);
            let last = match trouble {
                Trouble::Command => bench.autopilot.vehicle.commands.last().unwrap().1,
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
        assert_eq!(bench.step_with(Micros(43_999), &[]).status.estimator, None);
        let now = Micros(44_000);
        let error = NavError::TimeMismatch {
            expected: now,
            found: Micros(40_000),
        };
        let failure = Failure {
            since: now,
            fault: error.into(),
        };
        assert_eq!(bench.step_with(now, &[]).status.estimator, Some(failure));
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
