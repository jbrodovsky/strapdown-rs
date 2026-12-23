//! Flights in the simulator: an autopilot of the parts that a [`FlightConfig`] names, against a simulated world.
//!
//! [`run`] flies along the legs of the config, one after the other, and says how close the vehicle stayed to them and how
//! well its estimator knew where it was. In the output folder it writes:
//!
//! - `flight.mcap`, a [log](crate::log) with everything that the estimator was given, its solutions and reports, and
//!   beside them the truth, the actuators and what the path asked for. A [replay](mod@crate::replay) of it with the same
//!   estimator gives the same solutions and reports, bit for bit.
//! - `track.svg`, a plot of the legs, the true track, the estimated one and the fixes from above.
//! - `height-airspeed.svg`, a plot of the height and the airspeed over time.
//!
//! All three have temporary names, `<name>.partial` or `<name>.partial-1` and so on, until the flight has come to the end
//! of its last leg. A flight that ends badly removes them, and leaves the output of an older one as it was. Its log is
//! kept as **`failed-flight.mcap`**, because it shows what went wrong.
//!
//! The same config gives the same files, bit for bit.

mod error;
mod legs;
mod parts;
mod recorder;
mod summary;
mod vehicle;
mod world;

use strapdown::uom::si::f64::Time;
use strapdown::uom::si::time;
use strapdown::{
    Estimator, Geodetic, MeasurementReport, Micros, NavError, Plant, SensorEvent, SensorSample, SensorSource,
    StartState, TangentPlane,
};
use strapdown_autopilot::{Autopilot, AutopilotConfig, Output};
use strapdown_physics::Simulator;

use crate::config::{FlightConfig, VehicleKind};
use crate::log::FlightTruth;
use crate::replay::AnyIns;

pub use error::{BadEnd, FlightError};
pub use summary::{FlightSummary, LegSummary, MeasurementSummary, NavigationError, PartFailure, Size};

use error::Section;
use legs::PlannedLeg;
use parts::{AnyAttitudeLaw, AnyCourseLaw};
use recorder::{Moment, Recorder};
use summary::FlightTotal;
use vehicle::{Actuators, Aerosonde, SimulatedVehicle, X500};
use world::Start;

/// The time from one sample of the IMU to the next, which is also that from one step of the autopilot to the next.
const SAMPLE: Micros = Micros(4_000);
/// With this, the path and the vehicle's command are worked out 50 times per second.
const SAMPLES_PER_COMMAND: u32 = 5;

/// A flight may take this many times as long as its legs take at their speeds, and [`EXTRA_TIME`] more.
const TIME_FACTOR: f64 = 2.0;
/// In seconds. It is for the turn from one leg into the next.
const EXTRA_TIME: f64 = 30.0;

/// Flies as `config` says, and writes the results to its output folder. See the [module](self) for what these are.
///
/// # Errors
///
/// Returns a [`FlightError`]. Before the first step, that is if a setting can't be used, if the vehicle can't fly a leg at
/// its speed, or if the output can't be made. The message names the key. After it, that is a [`FlightError::EndedBadly`]
/// if the vehicle doesn't come to the end of its legs in twice the time that these should take, or if the simulation
/// fails. Then the log is kept.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown_cli::config::FlightConfig;
/// use strapdown_cli::fly::{FlightError, run};
///
/// let config = FlightConfig::read(Path::new("examples/multirotor.toml"))?;
/// println!("{}", run(&config)?);
/// # Ok::<(), FlightError>(())
/// ```
pub fn run(config: &FlightConfig) -> Result<FlightSummary, FlightError> {
    match config.vehicle.kind {
        VehicleKind::Multirotor => fly::<X500>(config),
        VehicleKind::FixedWing => fly::<Aerosonde>(config),
    }
}

/// The autopilot of the vehicle `V`, with the parts that a config chooses.
type AnyAutopilot<V> = Autopilot<AnyIns, AnyCourseLaw, AnyAttitudeLaw, <V as SimulatedVehicle>::Control>;

/// Makes the parts that `config` asks for, and flies.
fn fly<V: SimulatedVehicle>(config: &FlightConfig) -> Result<FlightSummary, FlightError> {
    let start = Start::new::<V>(&config.source.start)?;
    let wind = world::mean_wind(&config.source.wind)?;
    let control = V::control().map_err(|fault| Section::new("[vehicle]").refuse(fault))?;
    V::check_speed(&control, start.speed, wind.norm())
        .map_err(|problem| Section::new("[source.start]").refuse(format!("speed_m_s: {problem}")))?;
    let mut legs = legs::plan(&config.leg, start.point())?;
    let follower = legs::follower::<V>(&legs, &config.guidance, &control, wind.norm())?;
    let attitude_law =
        V::attitude_law(config.controller.kind).map_err(|fault| Section::new("[controller]").refuse(fault))?;

    let steady_flight = V::steady_flight(&control, start.course, start.speed, wind);
    let world = world::simulator(&config.source, &start, &steady_flight)?;
    let estimator_start = world::estimator_start(world.state(), &start.plane);
    let estimator = estimator(config, &estimator_start)?;
    let settings = AutopilotConfig {
        plane: start.plane,
        start_actuators: steady_flight.actuators,
        samples_per_command: SAMPLES_PER_COMMAND,
    };
    let autopilot = Autopilot::new(estimator, follower, attitude_law, control, settings)
        .map_err(|fault| Section::new("[vehicle]").refuse(fault))?;

    let mut recorder = Recorder::create(&config.output, config.estimator.name())?;
    recorder.start(&estimator_start, &world.state().position, &legs)?;
    let mut flight = Flight::<V> {
        world,
        autopilot,
        plane: start.plane,
        recorder,
        total: FlightTotal::default(),
        leg: 0,
    };
    let ground_speed = |leg: &PlannedLeg| V::least_ground_speed(leg.speed, wind.norm());
    let expected = legs.iter().map(|leg| leg.duration(ground_speed(leg))).sum();
    match flight.fly(&mut legs, expected) {
        Ok(()) => {
            flight.recorder.finish()?;
            Ok(flight.total.summary())
        }
        Err(cause) => Err(FlightError::EndedBadly {
            leg: flight.leg,
            time: flight.world.time(),
            cause,
            log: flight.recorder.keep_failed_log()?,
        }),
    }
}

/// The estimator that `config` asks for, at `start`.
fn estimator(config: &FlightConfig, start: &StartState) -> Result<AnyIns, FlightError> {
    let section = Section::new("[estimator]");
    if config.estimator.name().trim().is_empty() {
        return Err(section.refuse("name: it is empty"));
    }
    AnyIns::new(&config.estimator, start, Some(config.source.date)).map_err(|error| section.refuse(error))
}

/// A flight that is under way.
struct Flight<V: SimulatedVehicle> {
    world: Simulator<V::Airframe, 4>,
    autopilot: AnyAutopilot<V>,
    plane: TangentPlane,
    recorder: Recorder,
    total: FlightTotal,
    /// Which leg the vehicle is on, counted from 1.
    leg: usize,
}

impl<V: SimulatedVehicle> Flight<V> {
    /// Flies along `legs`, which should take the `expected` time.
    fn fly(&mut self, legs: &mut [PlannedLeg], expected: Time) -> Result<(), BadEnd> {
        let limit = TIME_FACTOR * expected + Time::new::<time::second>(EXTRA_TIME);
        for (leg, number) in legs.iter_mut().zip(1..) {
            self.leg = number;
            self.autopilot.follow(leg.leg, leg.speed).map_err(BadEnd::Leg)?;
            while !self.step(leg)? {
                if self.world.time().as_time() >= limit {
                    return Err(BadEnd::TooLate { expected, limit });
                }
            }
        }
        Ok(())
    }

    /// Flies until the next sample of the IMU, and lets the autopilot take one step. Says whether `leg` is over.
    fn step(&mut self, leg: &mut PlannedLeg) -> Result<bool, BadEnd> {
        let time = Micros(self.world.time().0.saturating_add(SAMPLE.0));
        self.world.advance(time)?;
        let events = events_up_to_sample(&mut self.world)?;
        let mut reports = Vec::new();
        let output = self.autopilot.step(time, &events, &mut |report| reports.push(report));
        self.record(&events, &reports, &output, leg)?;
        self.world.command(&V::for_airframe(&output.actuators))?;

        let position = self.plane.to_local(&self.autopilot.estimator().solution().position);
        let remaining = output.status.setpoint.and_then(|setpoint| setpoint.remaining);
        leg.is_over(&position, remaining, SAMPLE.as_time())
            .map_err(|error| BadEnd::Leg(error.into()))
    }

    /// Records one step of the autopilot: what it was given and what it gave, and beside it the truth.
    fn record(
        &mut self,
        events: &[SensorEvent],
        reports: &[MeasurementReport],
        output: &Output<Actuators<V>>,
        leg: &PlannedLeg,
    ) -> Result<(), BadEnd> {
        self.recorder.add_events(events, reports)?;
        for report in reports {
            self.total.add_report(report);
        }
        self.total.add_status(&output.status);
        if output.status.without_imu_data > Micros(0) {
            return Err(BadEnd::WithoutImuData {
                missing: output.status.without_imu_data,
            });
        }

        let state = *self.world.state();
        let moment = Moment {
            truth: FlightTruth {
                time: self.world.time(),
                state,
                airspeed: self.world.air()?.velocity.norm(),
            },
            height: Geodetic::from_ecef(&state.position)?.height(),
            solution: self.autopilot.estimator().solution(),
            actuators: V::for_log(&output.actuators),
            leg: self.leg,
            setpoint: output.status.setpoint,
        };
        self.recorder.add_moment(&moment)?;
        let from_leg = leg
            .leg
            .distance(&self.plane.to_local(&state.position), moment.height)
            .map_err(BadEnd::Leg)?;
        self.total.add_moment(&moment, &from_leg)?;
        Ok(())
    }
}

/// The events that are available, up to the next sample of the IMU.
///
/// One that becomes available together with the sample, but comes after it, waits for the next step. So the solution after
/// a step is the one after its sample, which is the one that a replay writes.
fn events_up_to_sample(world: &mut impl SensorSource<Error = NavError>) -> Result<Vec<SensorEvent>, NavError> {
    let mut events = Vec::new();
    while let Some(event) = world.next()? {
        events.push(event);
        if matches!(event.sample, SensorSample::Imu(_)) {
            break;
        }
    }
    Ok(events)
}
