//! Whole flights of a simulated Aerosonde with a commander: from its launcher to wherever they end.
//!
//! A [`Sortie`] says what happens. Flying it gives a [`Flight`], the log of what is true at each moment, and the tests
//! look at that.

use std::cell::Cell;
use std::rc::Rc;
use std::thread;

use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{Vector2, Vector3};
use strapdown::uom::si::f64::Velocity;
use strapdown::uom::si::{angle, length, velocity};
use strapdown::{
    Alignment, AlignmentConfig, BiasSigmas, Covariance, Estimator, Geodetic, HealthLimits, Ins, LatitudeLongitude,
    MeasurementKind, MeasurementReport, Micros, NavError, NavSolution, Outcome, Plant, SensorEvent, SensorSample,
    SensorSource, StartState,
};
use strapdown_autopilot::orientate::vehicle::path::VectorField;
use strapdown_autopilot::regulate::geometric::AttitudeController;
use strapdown_autopilot::{
    Commander, CommanderConfig, CommanderStatus, FixedWing, FixedWingActuators, FixedWingPilot, FixedWingProcedures,
    Manoeuvre, Mission, MissionItem, Mode, PathFollower, Refusal, Request, Stage, aerosonde,
};
use strapdown_physics::{
    Aerosonde, Earth, Environment, FlightDynamics, Ground, Launcher, RangeErrors, SensorErrors, SensorSuite, Simulator,
    SimulatorConfig, Touchdown, Wind,
};

use crate::fixed_wing::{degrees, for_airframe, geometric, path_laws, sensors_with_airspeed};
use crate::flight::{SAMPLE, SAMPLES_PER_SECOND};
use crate::own_estimators::solution_of;
use crate::sensing::{
    InsWith, State, ekf, ins_config, magnetic_field, meters, meters_per_second, origin, plane, seconds, start_sigmas,
};

/// How high the launcher holds the aircraft above the grass, in metres.
pub(crate) const LAUNCHER_HEIGHT: f64 = 1.5;

/// No flight takes longer, in seconds.
const LONGEST: f64 = 600.0;

/// What happens in a flight.
#[derive(Clone)]
pub(crate) struct Sortie {
    pub(crate) mission: Vec<MissionItem>,
    pub(crate) wind: Wind,
    /// The one of the noise of the sensors.
    pub(crate) seed: u64,
    /// How fast the aircraft is at the end of the rail. It is launched one second after it began to wait for that.
    /// `None` if it never is.
    pub(crate) launch: Option<Velocity>,
    /// What somebody asks for. Each request comes as soon as it can after the one before.
    pub(crate) requests: Vec<(When, Request)>,
    /// Changes the events of the sensors before the commander gets them. It also gets the moment before.
    pub(crate) disturbance: fn(&mut Vec<SensorEvent>, &Moment),
    pub(crate) procedures: FixedWingProcedures,
    /// It ends then, if it hasn't yet. In seconds.
    pub(crate) longest: f64,
}

/// When a request comes. The heights are above the grass, in metres.
#[derive(Debug, Clone, Copy)]
pub(crate) enum When {
    /// As soon as the aircraft is higher than this in this mode.
    Above(Mode, f64),
    /// As soon as it is lower than this in this mode.
    Below(Mode, f64),
    /// So many seconds after the request before.
    Later(f64),
}

/// What is true at one moment of a flight, and what the commander says about it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Moment {
    /// In seconds.
    pub(crate) time: f64,
    pub(crate) stage: Stage,
    pub(crate) is_on_the_ground: bool,
    /// To the north and to the east of the launcher, in metres.
    pub(crate) place: Vector2<f64>,
    /// Above the grass, in metres.
    pub(crate) height: f64,
    /// To the north, to the east and down, in m/s.
    pub(crate) velocity: Vector3<f64>,
    /// Through the air, in m/s.
    pub(crate) airspeed: f64,
    /// In degrees, positive with the right wing down.
    pub(crate) bank: f64,
    /// What the commander told the actuators in the step before.
    pub(crate) actuators: FixedWingActuators,
}

/// How a flight ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum End {
    /// The commander disarmed the aircraft after a landing or a descent.
    Down,
    /// It gave up the take-off.
    GaveUp,
    /// The time was over.
    StillArmed,
}

/// The first contact with the ground after the launch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Contact {
    pub(crate) time: f64,
    /// How far behind the place of the landing it was, and how far to the right of it, seen along the course at that
    /// moment. In metres. The place of a take-off that fails is the launcher.
    pub(crate) along: f64,
    pub(crate) across: f64,
    /// In m/s.
    pub(crate) sink_rate: f64,
    /// In degrees.
    pub(crate) bank: f64,
    /// Over the ground, in degrees from north.
    pub(crate) course: f64,
}

/// The log of a flight.
pub(crate) struct Flight {
    /// From the arming on, one for each IMU sample.
    pub(crate) moments: Vec<Moment>,
    pub(crate) contact: Option<Contact>,
    pub(crate) answers: Vec<Result<(), Refusal>>,
    pub(crate) end: End,
    pub(crate) first_asked: Option<usize>,
}

impl Sortie {
    /// A launch at 24 m/s, as with a car or a catapult, and nothing goes wrong.
    pub(crate) fn new(mission: Vec<MissionItem>, wind: Wind, seed: u64) -> Self {
        Self {
            mission,
            wind,
            seed,
            launch: Some(meters_per_second(24.0)),
            requests: Vec::new(),
            disturbance: |_, _| {},
            procedures: aerosonde::procedures(),
            longest: LONGEST,
        }
    }

    /// Flies it with a commander that knows everything as it is.
    pub(crate) fn fly_on_the_true_state(&self) -> Flight {
        let truth = Rc::new(Cell::new(solution_of(Micros(0), self.world().state())));
        let make = |_: &StartState| Ok(Truth(Rc::clone(&truth)));
        self.fly(make, &truth)
    }

    /// Flies it with an EKF that knows only what the sensors measure.
    pub(crate) fn fly_on_the_estimate(&self) -> Flight {
        let truth = Rc::new(Cell::new(solution_of(Micros(0), self.world().state())));
        self.fly(make_ekf, &truth)
    }

    fn fly<E: Estimator>(
        &self,
        make_estimator: impl Fn(&StartState) -> Result<E, NavError>,
        truth: &Rc<Cell<NavSolution>>,
    ) -> Flight {
        let mut commander = commander(make_estimator, self.procedures);
        commander.load(Mission::new(&self.mission).unwrap()).unwrap();
        let mut world = self.world();
        let mut log = Log::default();
        let mut requests = self.requests.iter();
        let mut next_request = requests.next();
        let mut asked_at = 0.0;
        let mut first_asked = None;

        loop {
            let mut events = Vec::new();
            while let Some(event) = world.next().unwrap() {
                events.push(event);
            }
            if let Some(moment) = log.moments.last() {
                (self.disturbance)(&mut events, moment);
            }
            truth.set(solution_of(world.time(), world.state()));
            let now = world.time();
            let output = commander.step(now, &events, &mut |_| {});
            let end = match output.status {
                CommanderStatus::Armed(armed) => {
                    let moment = moment(&world, armed.stage, armed.is_on_the_ground, &output.actuators);
                    log.notice(&mut world, moment);
                    if let Some((when, request)) = next_request
                        && when.has_come(&moment, asked_at)
                    {
                        log.answers.push(commander.request(*request));
                        asked_at = moment.time;
                        first_asked.get_or_insert(log.moments.len());
                        next_request = requests.next();
                    }
                    if self.must_launch(&log) {
                        world.launch().unwrap();
                    }
                    (moment.time > self.longest).then_some(End::StillArmed)
                }
                CommanderStatus::Disarmed(disarmed) if log.moments.is_empty() => {
                    if disarmed.ready.is_ok() {
                        commander.request(Request::Arm).unwrap();
                    }
                    assert!(now < Micros(40_000_000), "it isn't ready: {:?}", disarmed.ready);
                    None
                }
                CommanderStatus::Disarmed(disarmed) => Some(disarmed.gave_up.map_or(End::Down, |_| End::GaveUp)),
            };
            if let Some(end) = end {
                let Log {
                    moments,
                    contact,
                    answers,
                    ..
                } = log;
                return Flight {
                    moments,
                    contact,
                    answers,
                    end,
                    first_asked,
                };
            }
            let mut actuators = output.actuators;
            let fails_at: f64 = std::env::var("MOTOR").map_or(1e9, |text| text.parse().unwrap());
            if now.as_seconds() > fails_at {
                actuators.throttle = 0.0;
            }
            world.command(&for_airframe(&actuators)).unwrap();
            world.advance(Micros(now.0.saturating_add(SAMPLE.0))).unwrap();
        }
    }

    /// Whether the aircraft has waited for its launch for just one second.
    fn must_launch(&self, log: &Log) -> bool {
        self.launch.is_some() && log.waited == SAMPLES_PER_SECOND
    }

    /// An aircraft on a launcher that points to the north and up by 15 degrees.
    fn world(&self) -> Simulator<Aerosonde, 4> {
        let below = LatitudeLongitude {
            latitude: origin().latitude(),
            longitude: origin().longitude(),
        };
        let launcher = Launcher {
            place: Geodetic::new(below, origin().height() + meters(LAUNCHER_HEIGHT)).unwrap(),
            elevation: degrees(15.0),
            course: degrees(0.0),
            length: meters(4.0),
            speed: self.launch.unwrap_or_else(|| meters_per_second(24.0)),
        };
        let environment = Environment {
            earth: Earth::wgs84(),
            wind: self.wind.clone(),
            magnetic_field: magnetic_field(),
        };
        let off = for_airframe(&FixedWingActuators::default());
        let still = Aerosonde::settled(&off);
        let aircraft = Aerosonde::new().unwrap();
        let dynamics = FlightDynamics::on_launcher(aircraft, environment, launcher, still, Micros(0))
            .unwrap()
            .with_ground(Ground::grass(origin().height()))
            .unwrap();
        let sensors = SensorSuite::new(sensors(), self.seed).unwrap();
        Simulator::new(dynamics, sensors, off, SimulatorConfig::default()).unwrap()
    }
}

impl When {
    fn has_come(self, now: &Moment, asked_at: f64) -> bool {
        match self {
            Self::Above(mode, height) => now.stage.mode == mode && now.height > height,
            Self::Below(mode, height) => now.stage.mode == mode && now.height < height,
            Self::Later(duration) => now.time >= asked_at + duration,
        }
    }
}

/// What a flight has logged so far.
#[derive(Default)]
struct Log {
    moments: Vec<Moment>,
    contact: Option<Contact>,
    answers: Vec<Result<(), Refusal>>,
    /// For how many samples the aircraft has been in its take-off.
    waited: usize,
}

impl Log {
    fn notice(&mut self, world: &mut Simulator<Aerosonde, 4>, moment: Moment) {
        self.moments.push(moment);
        if matches!(moment.stage.manoeuvre, Manoeuvre::TakeOff { .. }) {
            self.waited = self.waited.saturating_add(1);
        }
        if self.contact.is_none() {
            self.contact = world.take_touchdown().map(|touchdown| contact(&touchdown, &moment));
        }
    }
}

impl Flight {
    /// The numbers of the mission's items and what was flown for each, one after the other.
    pub(crate) fn stages(&self) -> Vec<(Mode, usize)> {
        let mut stages: Vec<_> = self
            .moments
            .iter()
            .map(|moment| (moment.stage.mode, moment.stage.item))
            .collect();
        stages.dedup();
        stages
    }

    /// The largest distance from the circle in the last `duration` seconds of the mission's loiter, in metres.
    pub(crate) fn off_the_circle(&self, duration: usize) -> f64 {
        let distances: Vec<f64> = self.moments.iter().filter_map(Moment::off_the_circle).collect();
        let counted = duration * SAMPLES_PER_SECOND;
        assert!(distances.len() >= counted, "the loiter was too short");
        distances
            .iter()
            .rev()
            .take(counted)
            .fold(0.0, |largest, distance| distance.abs().max(largest))
    }

    /// The lowest height in the 20 s after the first request.
    pub(crate) fn lowest_after_first_request(&self) -> Option<f64> {
        let first = self.first_asked?;
        Some(
            self.moments[first..]
                .iter()
                .take(20 * SAMPLES_PER_SECOND)
                .map(|m| m.height)
                .fold(f64::INFINITY, f64::min),
        )
    }

    /// The least airspeed between the first second after the launch and the flare, in m/s. The flare begins when the
    /// motor is shut off for the last time.
    pub(crate) fn slowest(&self) -> f64 {
        let runs = |moment: &Moment| moment.actuators.throttle > 0.0;
        let begin = self.moments.iter().position(runs).unwrap() + SAMPLES_PER_SECOND;
        let end = self.moments.iter().rposition(runs).unwrap();
        let airspeeds = self.moments[begin..end].iter().map(|moment| moment.airspeed);
        airspeeds.fold(f64::INFINITY, f64::min)
    }
}

impl Moment {
    /// Where the aircraft was told to land, to the north and to the east in metres.
    fn landing_place(&self) -> Option<Vector2<f64>> {
        let Manoeuvre::Land { place } = self.stage.manoeuvre else {
            return None;
        };
        Some(Vector2::new(place.north.value, place.east.value))
    }

    /// How far the aircraft is outside of the circle in a loiter of the mission, in metres.
    pub(crate) fn off_the_circle(&self) -> Option<f64> {
        let Manoeuvre::Loiter {
            center,
            radius: Some(radius),
            ..
        } = self.stage.manoeuvre
        else {
            return None;
        };
        let center = Vector2::new(center.north.value, center.east.value);
        Some((self.place - center).norm() - radius.value)
    }
}

/// The commander of an Aerosonde with the usual parts.
fn commander<E: Estimator, F: Fn(&StartState) -> Result<E, NavError>>(
    make_estimator: F,
    procedures: FixedWingProcedures,
) -> Commander<E, VectorField<f64>, AttitudeController<f64>, FixedWingPilot, F> {
    let sigmas = start_sigmas();
    let biases = BiasSigmas {
        accel: sigmas.accel_bias,
        gyro: sigmas.gyro_bias,
        baro: sigmas.baro_bias,
        mag: sigmas.mag_bias,
    };
    let ins = ins_config();
    let config = CommanderConfig {
        actuators_off: FixedWingActuators::default(),
        samples_per_command: 5,
        health_limits: HealthLimits::default(),
        return_height: meters(80.0),
    };
    let aircraft = FixedWing::new(&aerosonde::properties(), &aerosonde::response()).unwrap();
    Commander::new(
        Alignment::new(ins, AlignmentConfig::new(&ins.noise, biases)).unwrap(),
        make_estimator,
        PathFollower::new(path_laws().vector_field),
        geometric(),
        FixedWingPilot::new(aircraft, procedures).unwrap(),
        config,
    )
    .unwrap()
}

fn make_ekf(start: &StartState) -> Result<InsWith<Ekf<State>>, NavError> {
    Ins::new(ekf(start.mean(), &start.covariance()?), start.time, ins_config())
}

/// The simulator's state, with a deviation of 0.1 in everything and the reports about GNSS that a commander waits for.
struct Truth(Rc<Cell<NavSolution>>);

impl Estimator for Truth {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        if let SensorSample::Gnss(_) = event.sample {
            report(MeasurementReport {
                measured_at: event.measured_at,
                kind: MeasurementKind::GnssPosition,
                nis: Some(3.0),
                degrees_of_freedom: 3,
                outcome: Outcome::Accepted,
            });
        }
        Ok(())
    }

    fn solution(&self) -> NavSolution {
        NavSolution {
            position_covariance: Covariance::from_standard_deviations::<length::meter>([0.1; 3]),
            velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
            attitude_covariance: Covariance::from_standard_deviations::<angle::degree>([0.1; 3]),
            ..self.0.get()
        }
    }
}

/// The usual sensors, and a lidar that sees the ground from 40 m on and measures 50 times a second.
fn sensors() -> SensorErrors {
    let range = RangeErrors {
        noise: meters(0.03),
        bias: meters(0.02),
        bias_time_constant: seconds(60.0),
        limit: meters(40.0),
        interval: Micros(20_000),
        first_at: Micros(3_000),
        delay: Micros(0),
    };
    SensorErrors {
        range: Some(range),
        ..sensors_with_airspeed()
    }
}

fn moment(
    world: &Simulator<Aerosonde, 4>,
    stage: Stage,
    is_on_the_ground: bool,
    actuators: &FixedWingActuators,
) -> Moment {
    let state = world.state();
    let to_ned = plane().axes().inverse();
    let height = Geodetic::from_ecef(&state.position).unwrap().height() - origin().height();
    let airspeed = world.air().unwrap().velocity.norm();
    Moment {
        time: world.time().as_seconds(),
        stage,
        is_on_the_ground,
        place: plane().to_local(&state.position).get::<length::meter>().xy(),
        height: height.get::<length::meter>(),
        velocity: (to_ned * state.velocity).get::<velocity::meter_per_second>(),
        airspeed: airspeed.get::<velocity::meter_per_second>(),
        bank: (to_ned * state.attitude)
            .roll_pitch_heading()
            .roll
            .get::<angle::degree>(),
        actuators: *actuators,
    }
}

fn contact(touchdown: &Touchdown, now: &Moment) -> Contact {
    let state = &touchdown.state;
    let to_ned = plane().axes().inverse();
    let place = plane().to_local(&state.position).get::<length::meter>().xy();
    let off = place - now.landing_place().unwrap_or_default();
    let velocity = (to_ned * state.velocity).get::<velocity::meter_per_second>();
    let ahead = velocity.xy().normalize();
    let bank = (to_ned * state.attitude).roll_pitch_heading().roll;
    Contact {
        time: now.time,
        along: ahead.dot(&off),
        across: ahead.perp(&off),
        sink_rate: velocity.z,
        bank: bank.get::<angle::degree>(),
        course: ahead.y.atan2(ahead.x).to_degrees(),
    }
}

/// The result of `run` for each of these seeds, on as many threads as the machine has.
pub(crate) fn every_seed<R: Send>(seeds: &[u64], run: impl Fn(u64) -> R + Sync) -> Vec<R> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let part = seeds.len().div_ceil(threads).max(1);
    let run = &run;
    thread::scope(|scope| {
        // Every worker is started before the first is waited for.
        let workers: Vec<_> = seeds
            .chunks(part)
            .map(|seeds| scope.spawn(move || seeds.iter().map(|&seed| run(seed)).collect::<Vec<_>>()))
            .collect();
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    })
}
