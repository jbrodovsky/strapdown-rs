//! Whole missions: from the ground to the ground, by the autopilot's commander.
//!
//! The vehicle stands still until it knows how it is turned and where it is. Then the program at the other end of the
//! [line](super::link) has it armed. The log begins there, because that is where the flight's estimator begins.

use std::cell::Cell;
use std::rc::Rc;

use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::{Length, Time, Velocity};
use strapdown::uom::si::{length, time, velocity};
use strapdown::{
    Alignment, AlignmentConfig, BiasSigmas, Geodetic, HealthLimits, MeasurementReport, Micros, NavError, Plant,
    SensorEvent, StartState, TangentPlane, Vec3,
};
use strapdown_autopilot::{
    Armed, Commander, CommanderConfig, CommanderStatus, Disarmed, Fences, Manoeuvre, Mission, MissionItem, Mode,
    PathFollower, Stage, lost_limits,
};
use strapdown_physics::{Simulator, Touchdown};

use super::error::{BadEnd, FlightError, FlightPart, Section};
use super::link::Link;
use super::mission_total::MissionTotal;
use super::parts::{AnyAttitudeLaw, AnyCourseLaw};
use super::recorder::{Moment, Recorder};
use super::summary::{FlightSummary, FlightTotal};
use super::vehicle::{Actuators, SimulatedVehicle};
use super::world::{Outage, Start};
use super::{EXTRA_TIME, SAMPLE, SAMPLES_PER_COMMAND, TIME_FACTOR, estimator, events_up_to_sample, world};
use crate::config::{FlightConfig, MissionConfig, MissionSource};
use crate::log::FlightTruth;
use crate::magnetic_field::earth_magnetic_field;
use crate::replay::AnyIns;

/// How long the vehicle may take until it can be armed. It needs some seconds of fixes for that.
const LONGEST_WAIT: Micros = Micros(120_000_000);
/// How long an aircraft waits on its launcher after it has said that it is ready.
const LAUNCH_AFTER: Micros = Micros(1_000_000);
/// How high above the start a return is flown at least, in metres.
const RETURN_HEIGHT: f64 = 80.0;
/// How fast a vehicle may touch the ground again right after it has left it, in m/s.
const HOP: f64 = 1.0;
/// About how long a take-off or a landing takes, in seconds. A fixed-wing flies some circles for its landing.
const NEAR_THE_GROUND: f64 = 60.0;

/// Makes the estimator of a flight, and leaves the state that it starts with where it can be read.
type MakeEstimator = Box<dyn Fn(&StartState) -> Result<AnyIns, NavError>>;
type AnyCommander<V> = Commander<AnyIns, AnyCourseLaw, AnyAttitudeLaw, <V as SimulatedVehicle>::Pilot, MakeEstimator>;

/// Flies the mission of `source` with the parts that `config` names.
pub(super) fn fly<V: SimulatedVehicle>(
    config: &FlightConfig,
    source: &MissionSource,
) -> Result<FlightSummary, FlightError> {
    MissionFlight::<V>::prepare(config, source)?.fly()
}

/// How long the mission of `source` should take.
pub(super) fn expected<V: SimulatedVehicle>(
    config: &FlightConfig,
    source: &MissionSource,
) -> Result<Time, FlightError> {
    let wind = world::mean_wind(&config.source.wind)?;
    Ok(duration::<V>(&read(source)?.0, wind.norm()))
}

/// The mission in the file of `source`, with its fences.
fn read(source: &MissionSource) -> Result<(Mission, Fences), FlightError> {
    let file = MissionConfig::read(&source.file)?;
    let refuse = |problem: String| Section::new(&source.file.display().to_string()).refuse(problem);
    let mission = file.mission().map_err(|error| refuse(error.to_string()))?;
    let fences = file.geofences().map_err(|error| refuse(error.to_string()))?;
    let fences = Fences::new(&fences).map_err(|error| refuse(format!("`[[fence]]`: {error}")))?;
    Ok((mission, fences))
}

/// How long `mission` takes, as if the wind were always against the vehicle.
fn duration<V: SimulatedVehicle>(mission: &Mission, wind_speed: Velocity) -> Time {
    let mut place = Vector2::zeros();
    let mut way = 0.0;
    let mut loiters = Time::default();
    let mut returns = false;
    for item in mission.items() {
        match item {
            MissionItem::Waypoint { north, east, .. } => {
                let next = Vector2::new(north.get::<length::meter>(), east.get::<length::meter>());
                way += (next - place).norm();
                place = next;
            }
            MissionItem::Loiter { duration, .. } => loiters += *duration,
            MissionItem::Return => returns = true,
            MissionItem::TakeOff { .. } | MissionItem::Land => {}
        }
    }
    let ways = if returns { 2.0 * way } else { way };
    // An aircraft that the wind carries off flies no mission, but the number has to be one.
    let slowest = Velocity::new::<velocity::meter_per_second>(1.0);
    let speed = V::ground_speed(V::mission_style().speed, wind_speed).max(slowest);
    let near_the_ground = Time::new::<time::second>(2.0 * NEAR_THE_GROUND);
    Length::new::<length::meter>(ways) / speed + loiters + near_the_ground
}

/// A mission that is under way.
struct MissionFlight<V: SimulatedVehicle> {
    world: Simulator<V::Airframe, 4>,
    commander: AnyCommander<V>,
    link: Link,
    is_launched: bool,
    /// Where the estimator of the flight started.
    estimator_start: Rc<Cell<Option<StartState>>>,
    outage: Option<Outage>,
    recorder: Recorder,
    total: FlightTotal,
    mission: MissionTotal,
    /// Touches the Earth where the vehicle believes that it started. All places of its mission are on it.
    plane: TangentPlane,
    /// How long the mission should take.
    expected: Time,
    part: FlightPart,
}

impl<V: SimulatedVehicle> MissionFlight<V> {
    /// Makes the parts that `config` asks for. The vehicle stands still.
    fn prepare(config: &FlightConfig, source: &MissionSource) -> Result<Self, FlightError> {
        let (mission, fences) = read(source)?;
        let start = Start::on_the_ground::<V>(&config.source.start)?;
        let world = world::simulator_at_rest::<V>(&config.source, &start)?;
        let outage = Outage::new(&config.source.sensors)?;
        // This refuses the settings of an estimator that can't be made.
        estimator(config, &world::estimator_start(world.state(), &start.plane))?;
        let estimator_start = Rc::new(Cell::new(None));
        let mut commander = commander::<V>(config, &start, Rc::clone(&estimator_start))?;
        let disarmed = "a vehicle that is disarmed takes any fences";
        commander
            .set_fences(fences)
            .map_err(|_| Section::new("[mission]").refuse(disarmed))?;
        let expected = duration::<V>(&mission, world::mean_wind(&config.source.wind)?.norm());
        Ok(Self {
            world,
            commander,
            link: Link::new(&mission),
            is_launched: false,
            estimator_start,
            outage,
            recorder: Recorder::create(&config.output, config.estimator.name())?,
            total: FlightTotal::new(outage),
            mission: MissionTotal::new(start.plane, V::mission_style().circles, outage),
            plane: start.plane,
            expected,
            part: FlightPart::OnTheGround,
        })
    }

    /// Flies until the vehicle is disarmed again, and leaves the results in the output folder.
    fn fly(mut self) -> Result<FlightSummary, FlightError> {
        let flown = self.wait_and_fly();
        let summary = self.total.summary(Some(self.mission.summary()));
        match flown {
            Ok(()) => {
                self.recorder.finish()?;
                Ok(summary)
            }
            Err(cause) => Err(FlightError::EndedBadly {
                part: self.part,
                time: self.world.time(),
                cause,
                summary: Box::new(summary),
                log: self.recorder.keep_failed_log().map_err(Box::new),
            }),
        }
    }

    fn wait_and_fly(&mut self) -> Result<(), BadEnd> {
        while self.estimator_start.get().is_none() {
            self.step()?;
            if self.world.time() >= LONGEST_WAIT {
                return Err(BadEnd::NotReady {
                    reasons: self.link.companion().not_ready(),
                });
            }
        }
        self.begin_log()?;
        let armed_at = self.world.time();
        let limit = TIME_FACTOR * self.expected + Time::new::<time::second>(EXTRA_TIME);
        loop {
            if let CommanderStatus::Disarmed(disarmed) = self.step()? {
                return how_it_ended(&disarmed);
            }
            let flown = self.world.time().as_time() - armed_at.as_time();
            if flown >= limit {
                return Err(BadEnd::TooLate {
                    expected: self.expected,
                    limit,
                });
            }
        }
    }

    /// The estimator has just been made, so the log begins.
    fn begin_log(&mut self) -> Result<(), BadEnd> {
        let Some(start) = self.estimator_start.get() else {
            return Ok(());
        };
        self.plane = TangentPlane::new(Geodetic::from_ecef(&start.position)?);
        self.total.begin(start.time);
        self.recorder.start(&start, &self.world.state().position, &[])?;
        Ok(())
    }

    /// Flies until the next sample of the IMU, and lets the commander take one step.
    fn step(&mut self) -> Result<CommanderStatus, BadEnd> {
        let time = Micros(self.world.time().0.saturating_add(SAMPLE.0));
        self.world.advance(time)?;
        let events = events_up_to_sample(&mut self.world, self.outage.as_ref())?;
        let mut reports = Vec::new();
        let output = self.commander.step(time, &events, &mut |report| reports.push(report));
        if let CommanderStatus::Armed(armed) = &output.status {
            self.part = FlightPart::Item(armed.stage.item);
            self.record(&events, &reports, armed, &output.actuators)?;
        }
        self.link.exchange(time, &output.status, &mut self.commander)?;
        self.launch_if_ready(time)?;
        self.world.command(&V::for_airframe(&output.actuators))?;
        Ok(output.status)
    }

    /// Somebody stands beside the launcher, and goes by what the vehicle said over the line.
    fn launch_if_ready(&mut self, now: Micros) -> Result<(), BadEnd> {
        let has_waited = self.link.companion().takes_off_for(now) >= Some(LAUNCH_AFTER);
        if V::LAUNCH_SPEED.is_some() && has_waited && !self.is_launched {
            self.world.launch()?;
            self.is_launched = true;
        }
        Ok(())
    }

    /// Records one step of the commander: what it was given and what it did, and beside it the truth.
    fn record(
        &mut self,
        events: &[SensorEvent],
        reports: &[MeasurementReport],
        armed: &Armed,
        actuators: &Actuators<V>,
    ) -> Result<(), BadEnd> {
        self.recorder.add_events(events, reports)?;
        for report in reports {
            self.total.add_report(report);
        }
        let status = &armed.autopilot;
        // On the ground, a reading of the airspeed that makes no sense is no failure: it is the wind.
        if !armed.is_on_the_ground {
            self.total.add_status(status);
        }
        if status.without_imu_data > Micros(0) {
            return Err(BadEnd::WithoutImuData {
                missing: status.without_imu_data,
            });
        }
        let Some(estimator) = self.commander.estimator() else {
            return Ok(());
        };
        let state = *self.world.state();
        let truth = FlightTruth {
            time: self.world.time(),
            state,
            airspeed: self.world.air()?.velocity.norm(),
        };
        let height = Geodetic::from_ecef(&state.position)?.height();
        self.mission
            .add(&self.plane, armed, &truth, height)
            .map_err(BadEnd::Leg)?;
        let closest = status.setpoint.map(|setpoint| {
            let point = setpoint.closest;
            // The plot is seen from above, so any height will do.
            let on_the_plane = Vec3::from_si(Vector2::new(point.north.value, point.east.value).push(0.0));
            self.plane.to_ecef(&on_the_plane)
        });
        let moment = Moment {
            truth,
            height,
            solution: strapdown::Estimator::solution(estimator),
            actuators: V::for_log(actuators),
            leg: self.mission.count(),
            setpoint: status.setpoint,
            on_the_path: closest,
        };
        self.recorder.add_moment(&moment)?;
        self.total.add_moment(&moment)?;
        if let Some(touchdown) = self.world.take_touchdown() {
            self.touch(&touchdown, &armed.stage)?;
        }
        Ok(())
    }

    /// The vehicle has come down onto the ground while it was in this `stage`.
    fn touch(&mut self, touchdown: &Touchdown, stage: &Stage) -> Result<(), BadEnd> {
        let place = match (stage.mode, stage.manoeuvre) {
            (Mode::Land, Manoeuvre::Land { place }) => Some(place),
            (Mode::Land | Mode::Descend, _) => None,
            // A vehicle that takes off may touch the ground again.
            (Mode::TakeOff, _)
                if touchdown.state.velocity.norm() < Velocity::new::<velocity::meter_per_second>(HOP) =>
            {
                return Ok(());
            }
            _ => {
                return Err(BadEnd::HitTheGround {
                    speed: touchdown.state.velocity.norm(),
                });
            }
        };
        self.mission.touch(touchdown, place);
        Ok(())
    }
}

/// Whether the vehicle was disarmed because it had landed.
const fn how_it_ended(disarmed: &Disarmed) -> Result<(), BadEnd> {
    if let Some(failure) = disarmed.failed {
        return Err(BadEnd::PartFailed(failure));
    }
    if disarmed.gave_up.is_some() {
        return Err(BadEnd::GaveUp);
    }
    Ok(())
}

/// The commander with the parts that `config` asks for. With every arming, the state that the estimator starts with goes
/// to `estimator_start`.
fn commander<V: SimulatedVehicle>(
    config: &FlightConfig,
    start: &Start,
    estimator_start: Rc<Cell<Option<StartState>>>,
) -> Result<AnyCommander<V>, FlightError> {
    let guidance = Section::new("[guidance]");
    let laws = V::path_laws(V::mission_style().speed).map_err(|fault| guidance.refuse(fault))?;
    let follower = PathFollower::new(AnyCourseLaw::new(&config.guidance, &laws)?);
    let attitude_law =
        V::attitude_law(config.controller.kind).map_err(|fault| Section::new("[controller]").refuse(fault))?;
    let vehicle = Section::new("[vehicle]");
    let pilot = V::control().and_then(V::pilot).map_err(|fault| vehicle.refuse(fault))?;

    let section = Section::new("[estimator]");
    let mut ins = config.estimator.ins_config().map_err(|error| section.refuse(error))?;
    // The alignment finds the heading with it, also for an estimator that doesn't use the magnetometer in flight.
    let field = earth_magnetic_field(&start.place.to_ecef(), config.source.date);
    ins.magnetic_field = Some(field.map_err(|error| Section::new("[source]").refuse(error))?);
    let sigmas = world::start_sigmas();
    let biases = BiasSigmas {
        accel: sigmas.accel_bias,
        gyro: sigmas.gyro_bias,
        baro: sigmas.baro_bias,
        mag: sigmas.mag_bias,
    };
    let alignment = AlignmentConfig {
        needs_barometer: config.estimator.baro,
        ..AlignmentConfig::new(&ins.noise, biases)
    };
    let alignment = Alignment::new(ins, alignment).map_err(|error| section.refuse(error))?;
    let (settings, date) = (config.estimator.clone(), config.source.date);
    let make_estimator: MakeEstimator = Box::new(move |start| {
        let estimator = AnyIns::new(&settings, start, Some(date))?;
        estimator_start.set(Some(*start));
        Ok(estimator)
    });
    let settings = CommanderConfig {
        actuators_off: V::actuators_off(),
        samples_per_command: SAMPLES_PER_COMMAND,
        health_limits: HealthLimits::default(),
        lost_limits: lost_limits(),
        return_height: Length::new::<length::meter>(RETURN_HEIGHT),
    };
    Commander::new(alignment, make_estimator, follower, attitude_law, pilot, settings)
        .map_err(|fault| vehicle.refuse(fault))
}
