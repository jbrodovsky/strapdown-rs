//! A trip: an x500 on the grass, its commander, and what truly happens to it.

use std::cell::Cell;
use std::rc::Rc;
use std::thread;

use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{SVector, Vector3};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::{angle, length, velocity};
use strapdown::{
    Alignment, AlignmentConfig, AngularRate, BiasSigmas, Body, Estimator, HealthLimits, LatitudeLongitude,
    MeasurementReport, Micros, NavError, NavSolution, Plant, SensorEvent, SensorSample, SensorSource, StartState, Vec3,
};
use strapdown_autopilot::orientate::vehicle::path::LineOfSight;
use strapdown_autopilot::regulate::geometric::AttitudeController;
use strapdown_autopilot::{
    Allocated, Armed, AttitudeThrust, Commander, CommanderConfig, CommanderStatus, ControlFault, Disarmed, FlightState,
    Instruction, Manoeuvre, Manoeuvres, Mission, MissionItem, Mode, MultirotorCommand, MultirotorMemory,
    MultirotorPilot, PathFollower, Progress, Request, Situation, TorqueThrust, Vehicle, x500,
};
use strapdown_physics::{
    AirRelative, Airframe, BodyState, ContactPoint, Earth, Environment, FlightDynamics, Ground, Loads, MassProperties,
    Multirotor, RangeErrors, SensorErrors, SensorSuite, Simulator, SimulatorConfig,
};

use crate::flight::{SAMPLE, SAMPLES_PER_SECOND, assert_healthy};
use crate::multirotor::{geometric, line_of_sight, x500 as control};
use crate::own_estimators::solution_of;
use crate::sensing::{
    InsWith, State, ekf, ins_config, ins_from, magnetic_field, meters, moderate_gusts, origin, plane, seconds, sensor_errors,
    start_sigmas,
};

type Motors = [AngularVelocity; 4];

thread_local!(pub(crate) static TRACE: Cell<bool> = const { Cell::new(false) });

/// The wind of the design's demo to the north and to the east, in m/s. That is 6.25 m/s, a quarter of the Aerosonde's
/// airspeed.
const WIND: [f64; 2] = [3.75, -5.0];
const WIND_SPEED: f64 = 6.25;

/// How high the centre of mass is while the vehicle stands, in metres. Its feet are 227 mm below it, and they press the
/// grass down by 5 mm.
const STANDING: f64 = 0.222;

/// The lift that an updraft of 1 m/s gives the four rotors in a hover, in N.
///
/// A rotor has the less thrust, the faster it moves up through the air, and none when it climbs with the pitch of its
/// blades. The x500's are 10 inches wide with a pitch of 4.5 inches. At 757 rad/s, that is 13.8 m/s, for 19.6 N.
const LIFT_PER_UPDRAFT: f64 = 19.6 / 13.8;

/// How fast the rotors turn in a hover, in rad/s.
const HOVER_SPEED: f64 = 757.0;

/// What lifts the vehicle beside its thrust.
#[derive(Debug, Default)]
struct Lift {
    /// How fast the air comes up to the vehicle, in m/s.
    updraft: Cell<f64>,
    /// An upward force, in N.
    push: Cell<f64>,
}

/// An x500 that can be lifted. The one of `strapdown-physics` feels only the air from the side.
#[derive(Clone)]
struct X500 {
    wrapped: Multirotor,
    lift: Rc<Lift>,
}

impl Airframe<4> for X500 {
    type Actuators = Motors;

    fn mass(&self) -> &MassProperties {
        self.wrapped.mass()
    }

    fn lag_rate(&self, speeds: &SVector<f64, 4>, commands: &Motors) -> SVector<f64, 4> {
        self.wrapped.lag_rate(speeds, commands)
    }

    fn loads(&self, rate: &Vec3<Body, AngularRate>, speeds: &SVector<f64, 4>, air: &AirRelative) -> Loads {
        let part_of_hover = speeds.mean() / HOVER_SPEED;
        let up = LIFT_PER_UPDRAFT * self.lift.updraft.get() * part_of_hover + self.lift.push.get();
        let mut loads = self.wrapped.loads(rate, speeds, air);
        loads.force = loads.force - Vec3::from_si(Vector3::z() * up);
        loads
    }

    fn contact_points(&self) -> impl Iterator<Item = ContactPoint> {
        self.wrapped.contact_points()
    }
}

/// What the vehicle flies on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Knowledge {
    /// Its true state.
    True,
    /// What an EKF makes of its sensors.
    Estimated,
}

pub(crate) const BOTH: [Knowledge; 2] = [Knowledge::True, Knowledge::Estimated];

/// An estimator that may be told the truth. It always says what became of its measurements as an EKF does.
struct Knowing {
    ins: InsWith<Ekf<State>>,
    truth: Option<Rc<Cell<NavSolution>>>,
}

impl Estimator for Knowing {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.ins.handle(event, report)
    }

    fn solution(&self) -> NavSolution {
        let truth = self.truth.as_ref().map(|truth| truth.get());
        truth.unwrap_or_else(|| self.ins.solution())
    }
}

/// How the range finder works.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum RangeFinder {
    Good,
    None,
    /// It works until the vehicle comes lower than this in its landing, in metres.
    StopsBelow(f64),
    /// It reads this many metres too much.
    TooMuch(f64),
    /// It reads this many metres, wherever it is.
    Always(f64),
}

/// The pilot of the x500. A test can have it descend wherever it is, which no request asks for.
#[derive(Debug, Clone, Copy)]
struct Pilot {
    pilot: MultirotorPilot,
    /// Whether it takes `Land` for `Descend`.
    descends: bool,
}

impl Vehicle for Pilot {
    type Command = MultirotorCommand;
    type Actuators = Motors;

    fn attitude_and_thrust(
        &mut self,
        command: &MultirotorCommand,
        now: &FlightState,
        elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault> {
        self.pilot.attitude_and_thrust(command, now, elapsed)
    }

    fn allocate(&mut self, demand: &TorqueThrust, now: &FlightState) -> Result<Allocated<Motors>, ControlFault> {
        self.pilot.allocate(demand, now)
    }

    fn max_course_rate(&self, speed: Velocity, height: Length) -> Result<AngularVelocity, ControlFault> {
        self.pilot.max_course_rate(speed, height)
    }
}

impl Manoeuvres for Pilot {
    type Memory = MultirotorMemory;

    fn fly(
        &self,
        manoeuvre: &Manoeuvre,
        now: &Situation,
        memory: &mut MultirotorMemory,
    ) -> (Instruction<MultirotorCommand, Motors>, Progress) {
        let manoeuvre = match manoeuvre {
            Manoeuvre::Land { .. } if self.descends => &Manoeuvre::Descend,
            other => other,
        };
        self.pilot.fly(manoeuvre, now, memory)
    }

    fn check(&self, manoeuvre: &Manoeuvre) -> Result<(), ControlFault> {
        self.pilot.check(manoeuvre)
    }
}

type MakeEstimator = Box<dyn Fn(&StartState) -> Result<Knowing, NavError>>;
type X500Commander = Commander<Knowing, LineOfSight<f64>, AttitudeController<f64>, Pilot, MakeEstimator>;

/// What an armed vehicle is doing.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Doing {
    pub(crate) mode: Mode,
    pub(crate) item: usize,
    pub(crate) manoeuvre: Manoeuvre,
}

/// What is true at one moment.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Moment {
    time: Micros,
    /// `None` while the vehicle is disarmed.
    pub(crate) armed: Option<Doing>,
    /// To the north, to the east and up from where it stood, in metres.
    pub(crate) place: Vector3<f64>,
    /// How high it is by what it knows, in metres above the start.
    pub(crate) known_height: f64,
    /// How far it leans, in degrees.
    pub(crate) tilt: f64,
    pub(crate) touches: bool,
}

impl Moment {
    pub(crate) fn is_landing(&self) -> bool {
        self.armed
            .is_some_and(|doing| matches!(doing.manoeuvre, Manoeuvre::Land { .. }))
    }
}

/// How the vehicle touched the ground.
#[derive(Debug, Clone, Copy)]
struct Touch {
    time: Micros,
    place: Vector3<f64>,
    velocity: Vector3<f64>,
    tilt: f64,
}

/// How a landing went, in metres, m/s, seconds and degrees.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Landing {
    /// How fast it came down when it first touched the ground.
    sink_rate: f64,
    /// How fast it moved over the ground then.
    pub(crate) drift: f64,
    /// How far it leaned then.
    tilt: f64,
    /// How far from the start that was.
    distance: f64,
    /// How long it took until the motors stopped.
    noticed_after: f64,
    /// How high it was then, above where it stood before the flight.
    stopped_at: f64,
    /// How far it leans in the end.
    leans: f64,
}

impl Landing {
    /// The design's limits for a landing at the start, and those of a landing anywhere.
    pub(crate) fn check(&self, context: &str) {
        assert!(self.distance < 3.0, "{context}");
        self.check_down(context);
    }

    /// The design wants less than 1 m/s down. The motors stop within a second, on the ground, and the vehicle stands on
    /// its feet.
    pub(crate) fn check_down(&self, context: &str) {
        assert!(self.sink_rate < 1.0, "{context}");
        assert!(self.noticed_after < 1.0, "{context}");
        assert!(self.stopped_at < 0.3, "{context}");
        assert!(self.leans < 5.0, "{context}");
    }

    pub(crate) fn print_worst(name: &str, landings: impl IntoIterator<Item = Self>) {
        let landings: Vec<_> = landings.into_iter().collect();
        let most = |number: fn(&Self) -> f64| landings.iter().map(number).fold(f64::MIN, f64::max);
        println!(
            "{name}: at most {:.2} m from the start, {:.2} m/s down and {:.0} degrees at the first contact; the motors \
             stopped within {:.2} s, at {:.2} m or lower",
            most(|landing| landing.distance),
            most(|landing| landing.sink_rate),
            most(|landing| landing.tilt),
            most(|landing| landing.noticed_after),
            most(|landing| landing.stopped_at),
        );
    }
}

/// An x500 in a simulated world, and its commander.
pub(crate) struct Trip {
    world: Simulator<X500, 4>,
    commander: X500Commander,
    /// What the vehicle knows if it flies on its true state.
    truth: Rc<Cell<NavSolution>>,
    lift: Rc<Lift>,
    pub(crate) range_finder: RangeFinder,
    range_finder_has_stopped: bool,
    pub(crate) gnss_fails: bool,
    pub(crate) moments: Vec<Moment>,
    /// The first contact with the ground in a landing.
    first_touch: Option<Touch>,
}

pub(crate) fn up(height: f64) -> [MissionItem; 2] {
    [
        MissionItem::TakeOff { height: meters(height) },
        MissionItem::Land,
    ]
}

pub(crate) fn waypoint(north: f64, east: f64, height: f64) -> MissionItem {
    MissionItem::Waypoint {
        north: meters(north),
        east: meters(east),
        height: meters(height),
    }
}

fn off() -> Motors {
    [AngularVelocity::default(); 4]
}

/// The errors of the other flights, and a range finder that sees 30 m far.
///
/// A vehicle that flies on its true state also has to know where it stood. The alignment tells it, so the fixes and the
/// magnetometer must be good.
fn errors(knowledge: Knowledge) -> SensorErrors {
    let mut errors = sensor_errors();
    errors.range = Some(RangeErrors {
        noise: meters(0.03),
        bias: meters(0.02),
        bias_time_constant: seconds(60.0),
        limit: meters(30.0),
        interval: Micros(50_000),
        first_at: Micros(2_000),
        delay: Micros(40_000),
    });
    if knowledge == Knowledge::True {
        errors.gnss.as_mut().unwrap().position_ned = [meters(1e-3); 3];
        errors.mag.as_mut().unwrap().bias = Default::default();
    }
    errors
}

/// An x500 on its feet in the design's wind with moderate gusts, with its motors off.
fn world(knowledge: Knowledge, seed: u64, lift: &Rc<Lift>) -> Simulator<X500, 4> {
    let environment = Environment {
        earth: Earth::wgs84(),
        wind: moderate_gusts(WIND, WIND_SPEED, seed),
        magnetic_field: magnetic_field(),
    };
    let below = LatitudeLongitude {
        latitude: origin().latitude(),
        longitude: origin().longitude(),
    };
    let airframe = X500 {
        wrapped: Multirotor::x500().unwrap(),
        lift: Rc::clone(lift),
    };
    let dynamics = FlightDynamics::on_ground(
        airframe,
        environment,
        Ground::grass(origin().height()),
        below,
        Angle::new::<angle::degree>(40.0),
        SVector::zeros(),
        Micros(0),
    );
    let sensors = SensorSuite::new(errors(knowledge), seed).unwrap();
    Simulator::new(dynamics.unwrap(), sensors, off(), SimulatorConfig::default()).unwrap()
}

fn commander(truth: Option<Rc<Cell<NavSolution>>>, descends: bool) -> X500Commander {
    let make_estimator: MakeEstimator = Box::new(move |start| {
        Ok(Knowing {
            ins: ins_from(ekf, start),
            truth: truth.clone(),
        })
    });
    let sigmas = start_sigmas();
    let biases = BiasSigmas {
        accel: sigmas.accel_bias,
        gyro: sigmas.gyro_bias,
        baro: sigmas.baro_bias,
        mag: sigmas.mag_bias,
    };
    let ins = ins_config();
    let pilot = Pilot {
        pilot: MultirotorPilot::new(control(), x500::manoeuvres()).unwrap(),
        descends,
    };
    let config = CommanderConfig {
        actuators_off: off(),
        samples_per_command: 5,
        health_limits: HealthLimits::default(),
        return_height: meters(80.0),
    };
    Commander::new(
        Alignment::new(ins, AlignmentConfig::new(&ins.noise, biases)).unwrap(),
        make_estimator,
        PathFollower::new(line_of_sight()),
        geometric(),
        pilot,
        config,
    )
    .unwrap()
}

/// The place in metres to the north, to the east and up from where the vehicle stood, the velocity along the same axes
/// in m/s, and how far it leans in degrees.
fn seen_from_the_start(state: &BodyState) -> (Vector3<f64>, Vector3<f64>, f64) {
    let to_plane = plane().axes().inverse();
    let position = plane().to_local(&state.position).get::<length::meter>();
    let velocity = (to_plane * state.velocity).get::<velocity::meter_per_second>();
    let down_axis = (to_plane * state.attitude).raw() * Vector3::z();
    (
        Vector3::new(position.x, position.y, -position.z - STANDING),
        Vector3::new(velocity.x, velocity.y, -velocity.z),
        down_axis.z.clamp(-1.0, 1.0).acos().to_degrees(),
    )
}

impl Trip {
    fn new(knowledge: Knowledge, seed: u64, items: &[MissionItem], descends: bool) -> Self {
        let lift = Rc::new(Lift::default());
        let world = world(knowledge, seed, &lift);
        let truth = Rc::new(Cell::new(solution_of(world.time(), world.state())));
        let told = (knowledge == Knowledge::True).then(|| Rc::clone(&truth));
        let mut commander = commander(told, descends);
        commander.load(Mission::new(items).unwrap()).unwrap();
        Self {
            world,
            commander,
            truth,
            lift,
            range_finder: RangeFinder::Good,
            range_finder_has_stopped: false,
            gnss_fails: false,
            moments: Vec::new(),
            first_touch: None,
        }
    }

    /// An x500 that stands on the grass, disarmed, with a mission of these `items`.
    pub(crate) fn disarmed(knowledge: Knowledge, seed: u64, items: &[MissionItem]) -> Self {
        Self::new(knowledge, seed, items, false)
    }

    /// One that has just been armed.
    pub(crate) fn armed(knowledge: Knowledge, seed: u64, items: &[MissionItem]) -> Self {
        Self::disarmed(knowledge, seed, items).arm()
    }

    /// One that comes down wherever it is when it should land.
    pub(crate) fn armed_to_descend(knowledge: Knowledge, seed: u64, items: &[MissionItem]) -> Self {
        Self::new(knowledge, seed, items, true).arm()
    }

    /// Arms the vehicle as soon as it is ready. That may take a minute at most.
    fn arm(mut self) -> Self {
        let ready =
            |status: &CommanderStatus| matches!(status, CommanderStatus::Disarmed(Disarmed { ready: Ok(()), .. }));
        loop {
            let status = self.step();
            if ready(&status) {
                break;
            }
            assert!(self.moments.len() < 60 * SAMPLES_PER_SECOND, "{status:?}");
        }
        self.moments.clear();
        self.commander.request(Request::Arm).unwrap();
        self
    }

    fn step(&mut self) -> CommanderStatus {
        let mut events = Vec::new();
        while let Some(event) = self.world.next().unwrap() {
            events.extend(self.sensed(event));
        }
        self.truth.set(solution_of(self.world.time(), self.world.state()));
        let output = self.commander.step(self.world.time(), &events, &mut |_| {});
        self.note(&output.status);
        self.move_on(&output.actuators);
        output.status
    }

    fn move_on(&mut self, motors: &Motors) {
        let to_plane = plane().axes().inverse() * self.world.state().attitude;
        let through_air = (to_plane * self.world.air().unwrap().velocity).get::<velocity::meter_per_second>();
        self.lift.updraft.set(through_air.z);
        if TRACE.with(Cell::get) && self.moments.len().is_multiple_of(25) {
            let m = self.last();
            let (_, v, tilt) = seen_from_the_start(self.world.state());
            let thrust: f64 = motors.iter().map(|speed| 8.549 * (speed.value / 1000.0).powi(2)).sum();
            println!("{:7.3} at {:6.2} {:6.2} {:6.2} known height {:5.2} v {:5.2} {:5.2} {:5.2} air through {:6.2} {:6.2} {:6.2} tilt {:5.1} thrust {:5.1} {:?}", m.time.as_seconds(), m.place.x, m.place.y, m.place.z, m.known_height, v.x, v.y, v.z, through_air.x, through_air.y, through_air.z, tilt, thrust, m.armed.map(|d| d.mode));
        }
        self.world.command(motors).unwrap();
        let next = self.world.time().0.saturating_add(SAMPLE.0);
        self.world.advance(Micros(next)).unwrap();
    }

    /// What the vehicle gets of an event, with the faults of its range finder and its receiver.
    fn sensed(&mut self, mut event: SensorEvent) -> Option<SensorEvent> {
        match &mut event.sample {
            SensorSample::Gnss(_) if self.gnss_fails => return None,
            SensorSample::Range(range) => match self.range_finder {
                RangeFinder::Good => {}
                RangeFinder::None => return None,
                RangeFinder::StopsBelow(height) => {
                    let last = self.moments.last();
                    self.range_finder_has_stopped |=
                        last.is_some_and(|moment| moment.is_landing() && moment.place.z < height);
                    if self.range_finder_has_stopped {
                        return None;
                    }
                }
                RangeFinder::TooMuch(error) => range.distance += meters(error),
                RangeFinder::Always(distance) => range.distance = meters(distance),
            },
            _ => {}
        }
        Some(event)
    }

    /// Keeps what is true now. No part of the autopilot may ever fail.
    fn note(&mut self, status: &CommanderStatus) {
        let (place, _, tilt) = seen_from_the_start(self.world.state());
        let (armed, known_height) = match status {
            CommanderStatus::Armed(Armed {
                stage,
                state,
                refused_leg,
                autopilot,
                ..
            }) => {
                assert_eq!(*refused_leg, None);
                assert_healthy(autopilot);
                let doing = Doing {
                    mode: stage.mode,
                    item: stage.item,
                    manoeuvre: stage.manoeuvre,
                };
                (Some(doing), state.map_or(0.0, |state| -state.position.si().z - STANDING))
            }
            CommanderStatus::Disarmed(_) => (None, 0.0),
        };
        let moment = Moment {
            time: self.world.time(),
            armed,
            place,
            known_height,
            tilt,
            touches: self.world.is_on_ground(),
        };
        // Also asked for while it doesn't land, because it touches the ground when it takes off.
        let touchdown = self.world.take_touchdown();
        if moment.is_landing() && self.first_touch.is_none() {
            self.first_touch = touchdown.map(|touchdown| {
                let (place, velocity, tilt) = seen_from_the_start(&touchdown.state);
                Touch {
                    time: touchdown.time,
                    place,
                    velocity,
                    tilt,
                }
            });
        }
        self.moments.push(moment);
    }

    /// The last moment. There has to be one.
    pub(crate) fn last(&self) -> Moment {
        *self.moments.last().unwrap()
    }

    pub(crate) fn request(&mut self, request: Request) {
        self.commander.request(request).unwrap();
    }

    /// Pushes the vehicle up with a `force` in N for some time.
    pub(crate) fn push_up(&mut self, force: f64, seconds: f64) {
        self.lift.push.set(force);
        self.go_on(seconds);
        self.lift.push.set(0.0);
    }

    pub(crate) fn go_on(&mut self, seconds: f64) {
        for _ in 0..steps_in(seconds) {
            self.step();
        }
    }

    /// Goes on until `reached`. That may take so many minutes at most.
    pub(crate) fn go_on_until(&mut self, minutes: usize, reached: impl Fn(&Moment) -> bool) {
        for _ in 0..minutes.saturating_mul(60 * SAMPLES_PER_SECOND) {
            self.step();
            if reached(&self.last()) {
                return;
            }
        }
        panic!("not reached in {minutes} minutes: {:?}", self.last());
    }

    /// Sets the motors to these speeds for some time, without a commander.
    pub(crate) fn go_on_with_motors_at(&mut self, speeds: &Motors, seconds: f64) {
        for _ in 0..steps_in(seconds) {
            while self.world.next().unwrap().is_some() {}
            let (place, _, tilt) = seen_from_the_start(self.world.state());
            self.moments.push(Moment {
                time: self.world.time(),
                armed: None,
                place,
                known_height: 0.0,
                tilt,
                touches: self.world.is_on_ground(),
            });
            self.move_on(speeds);
        }
    }

    /// Forgets that the vehicle has touched the ground, because it goes up again.
    pub(crate) const fn forget_touch(&mut self) {
        self.first_touch = None;
    }

    /// Goes on until the vehicle has landed, and for three more seconds.
    pub(crate) fn go_on_to_the_end(&mut self) -> Landing {
        self.go_on_until(15, |moment| moment.armed.is_none());
        let stopped = self.last();
        self.go_on(3.0);
        let touch = self.first_touch.expect("it never touched the ground");
        Landing {
            sink_rate: -touch.velocity.z,
            drift: touch.velocity.xy().norm(),
            tilt: touch.tilt,
            distance: touch.place.xy().norm(),
            noticed_after: stopped.time.since(touch.time).unwrap().as_seconds(),
            stopped_at: stopped.place.z,
            leans: self.last().tilt,
        }
    }
}

fn steps_in(seconds: f64) -> u32 {
    (seconds * 250.0).round() as u32
}

/// What `fly` gives for each seed from 1 on. The flights are shared out among all threads of the machine.
pub(crate) fn for_seeds<T: Send>(seeds: u64, fly: impl Fn(u64) -> T + Sync) -> Vec<T> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let fly = &fly;
    let mut results: Vec<_> = thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|first| {
                let own = (1..=seeds).skip(first).step_by(threads);
                scope.spawn(move || own.map(|seed| (seed, fly(seed))).collect::<Vec<_>>())
            })
            .collect();
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    });
    results.sort_by_key(|(seed, _)| *seed);
    results.into_iter().map(|(_, result)| result).collect()
}
