//! Flights in the simulator: an autopilot of the parts that a [`FlightConfig`] names, against a simulated world.
//!
//! [`run`] flies along the legs of the config, one after the other, or through a whole mission from the ground to the
//! ground. It says how close the vehicle stayed to its way and how well its estimator knew where it was. In the output
//! folder it writes:
//!
//! - `flight.mcap`, a [log](crate::log) with everything that the estimator was given, its solutions and reports, and
//!   beside them the truth, the actuators and what the path asked for. A [replay](mod@crate::replay) of it with the same
//!   estimator gives the same solutions and reports, bit for bit.
//! - `track.svg`, a plot of the path, the true track, the estimated one and the fixes from above.
//! - `height-airspeed.svg`, a plot of the height and the airspeed over time.
//!
//! All three have temporary names, `<name>.partial` or `<name>.partial-1` and so on, until the flight has come to the end
//! of its way. A flight that ends badly removes them, and leaves the output of an older one as it was. Its log is
//! kept as **`failed-flight.mcap`**, because it shows what went wrong, and the error has the summary up to there.
//!
//! The same config gives the same files, bit for bit, on the same machine. On another platform, the last bits may differ,
//! because `num-traits` takes its functions from the system there.

mod abilities;
mod error;
mod flight_record;
mod legs;
mod limits;
mod link;
#[cfg(test)]
mod made_up;
mod mission;
mod mission_total;
mod parts;
mod recorder;
mod summary;
mod vehicle;
mod world;

use std::mem;

use strapdown::uom::si::f64::{Length, Time};
use strapdown::uom::si::time;
use strapdown::{
    Estimator, Geodetic, LinearVelocity, MeasurementReport, Micros, NavError, Ned, Plant, SensorEvent, SensorSample,
    SensorSource, StartState, TangentPlane, Vec3,
};
use strapdown_autopilot::{Autopilot, AutopilotConfig, Output, PathFollower};
use strapdown_physics::Simulator;

use crate::config::{FlightConfig, MissionSource, VehicleKind};
use crate::log::FlightTruth;
use crate::replay::AnyIns;

pub(crate) use abilities::{Abilities, mission_style};
pub use error::{BadEnd, FlightError, FlightPart};
pub use flight_record::{ActuatorSettings, FlightRecord};
pub use mission_total::{MissionSummary, StageSummary, TouchdownSummary};
pub use summary::{FlightSummary, LegSummary, MeasurementSummary, NavigationError, OutageSummary, PartFailure, Size};

use error::Section;
use legs::PlannedLeg;
use parts::{AnyAttitudeLaw, AnyCourseLaw};
use recorder::{Moment, Recorder};
use summary::FlightTotal;
use vehicle::{Actuators, Aerosonde, SimulatedVehicle, X500};
use world::{Outage, Start};

/// The time from one sample of the IMU to the next, which is also that from one step of the autopilot to the next.
const SAMPLE: Micros = Micros(4_000);
/// With this, the path and the vehicle's command are worked out 50 times per second.
const SAMPLES_PER_COMMAND: u32 = 5;

/// A flight may take this many times as long as its legs take at their speeds, and [`EXTRA_TIME`] more.
const TIME_FACTOR: f64 = 2.0;
/// In seconds. It is for the turn from one leg into the next.
const EXTRA_TIME: f64 = 30.0;

/// The longest flight that [`warning`] says nothing of, in hours.
const SHORT_FLIGHT: f64 = 1.0;

/// Flies as `config` says, and writes the results to its output folder. See the [module](self) for what these are.
///
/// # Errors
///
/// Returns a [`FlightError`]. Before the first step, that is if a setting can't be used, if the vehicle can't fly a leg
/// as fast, as tightly or as steeply as the config says, or if the output can't be made. The message names the key.
/// After it, that is a [`FlightError::EndedBadly`] if the vehicle doesn't come to the end of its legs in twice the time
/// that these should take, or if the simulation fails. Then the log is kept, and the error has the summary up to there.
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

/// How long the flight of `config` will be and how large its log gets, if it takes more than an hour of simulated time.
/// Nothing flies, and nothing is written.
///
/// # Errors
///
/// Returns a [`FlightError`] if a setting of the start, the wind, the legs or the guidance can't be used.
pub fn warning(config: &FlightConfig) -> Result<Option<String>, FlightError> {
    let expected = match config.vehicle.kind {
        VehicleKind::Multirotor => expected::<X500>(config)?,
        VehicleKind::FixedWing => expected::<Aerosonde>(config)?,
    };
    let hours = expected.get::<time::hour>();
    let gigabytes = log_bytes(expected, config.output.solution_interval_s) / 1e9;
    Ok((hours > SHORT_FLIGHT).then(|| {
        format!(
            "the flight takes about {hours:.1} hours of simulated time, and its log will have about {gigabytes:.1} GB"
        )
    }))
}

/// How long the flight of `config` should take.
fn expected<V: SimulatedVehicle>(config: &FlightConfig) -> Result<Time, FlightError> {
    match mission_of(config)? {
        Some(source) => mission::expected::<V>(config, source),
        None => Ok(Plan::<V>::new(config)?.expected),
    }
}

/// The mission that `config` asks for, if it has no legs.
fn mission_of(config: &FlightConfig) -> Result<Option<&MissionSource>, FlightError> {
    if config.mission.is_some() && !config.leg.is_empty() {
        return Err(Section::new("[mission]").refuse("there is a `[[leg]]` too, and a flight has one or the other"));
    }
    Ok(config.mission.as_ref())
}

/// About how many bytes the log of a flight has that takes the `expected` time. That is 90 kB per second for what the
/// sensors measure, and 2.2 kB for each solution with the truth, the actuators and the path beside it.
fn log_bytes(expected: Time, solution_interval_s: f64) -> f64 {
    let solutions_per_second = 1.0 / solution_interval_s.max(SAMPLE.as_seconds());
    (90e3 + 2.2e3 * solutions_per_second) * expected.get::<time::second>()
}

/// The autopilot of the vehicle `V`, with the parts that a config chooses.
type AnyAutopilot<V> = Autopilot<AnyIns, AnyCourseLaw, AnyAttitudeLaw, <V as SimulatedVehicle>::Control>;

fn fly<V: SimulatedVehicle>(config: &FlightConfig) -> Result<FlightSummary, FlightError> {
    if let Some(source) = mission_of(config)? {
        return mission::fly::<V>(config, source);
    }
    let plan = Plan::<V>::new(config)?;
    Flight::take_off(config, plan)?.fly()
}

/// The way that a config asks for, which the vehicle can fly.
struct Plan<V: SimulatedVehicle> {
    start: Start,
    wind: Vec3<Ned, LinearVelocity>,
    control: V::Control,
    legs: Vec<PlannedLeg>,
    follower: PathFollower<AnyCourseLaw>,
    /// How long the legs should take.
    expected: Time,
}

impl<V: SimulatedVehicle> Plan<V> {
    fn new(config: &FlightConfig) -> Result<Self, FlightError> {
        let start = Start::in_the_air::<V>(&config.source.start)?;
        let wind = world::mean_wind(&config.source.wind)?;
        let control = V::control().map_err(|fault| Section::new("[vehicle]").refuse(fault))?;
        let section = Section::new("[source.start]");
        limits::check_speed::<V>(&control, &section, start.speed, start.place.height(), wind.norm())?;
        let legs = legs::plan(&config.leg, start.point())?;
        let follower = legs::follower::<V>(&legs, &config.guidance, &control, wind)?;
        let expected = legs.iter().map(|leg| leg.duration::<V>(&control, wind)).sum();
        Ok(Self {
            start,
            wind,
            control,
            legs,
            follower,
            expected,
        })
    }
}

/// The estimator that `config` asks for, at `start`.
fn estimator(config: &FlightConfig, start: &StartState) -> Result<AnyIns, FlightError> {
    let section = Section::new("[estimator]");
    let name = config.estimator.name();
    if name.trim().is_empty() {
        return Err(section.refuse("name: it is empty"));
    }
    if recorder::OTHER_LINES.contains(&name) {
        return Err(section.refuse(format!("name: the plots have another line called `{name}`")));
    }
    let sensors = &config.source.sensors;
    for (sensor, is_used, exists) in [
        ("baro", config.estimator.baro, sensors.baro),
        ("mag", config.estimator.mag, sensors.mag),
    ] {
        if is_used && !exists {
            return Err(section.refuse(format!("{sensor}: `[source.sensors]` switches this sensor off")));
        }
    }
    AnyIns::new(&config.estimator, start, Some(config.source.date)).map_err(|error| section.refuse(error))
}

/// A flight that is under way.
struct Flight<V: SimulatedVehicle> {
    world: Simulator<V::Airframe, 4>,
    autopilot: AnyAutopilot<V>,
    plane: TangentPlane,
    outage: Option<Outage>,
    recorder: Recorder,
    total: FlightTotal,
    legs: Vec<PlannedLeg>,
    /// How long the legs should take.
    expected: Time,
    /// Which leg the vehicle is on, counted from 1.
    leg: usize,
}

impl<V: SimulatedVehicle> Flight<V> {
    /// Makes the parts that `config` asks for, and the vehicle flies steadily at the start of `plan`.
    fn take_off(config: &FlightConfig, plan: Plan<V>) -> Result<Self, FlightError> {
        let Plan {
            start,
            wind,
            control,
            legs,
            follower,
            expected,
        } = plan;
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
        let outage = Outage::new(&config.source.sensors)?;

        let mut recorder = Recorder::create(&config.output, config.estimator.name())?;
        recorder.start(&estimator_start, &world.state().position, &legs)?;
        Ok(Self {
            world,
            autopilot,
            plane: start.plane,
            outage,
            recorder,
            total: FlightTotal::new(outage),
            legs,
            expected,
            leg: 0,
        })
    }

    /// Flies to the end of the last leg, and leaves the results in the output folder.
    fn fly(mut self) -> Result<FlightSummary, FlightError> {
        let flown = self.fly_legs();
        let summary = self.total.summary(None);
        match flown {
            Ok(()) => {
                self.recorder.finish()?;
                Ok(summary)
            }
            Err(cause) => Err(FlightError::EndedBadly {
                part: FlightPart::Leg(self.leg),
                time: self.world.time(),
                cause,
                summary: Box::new(summary),
                log: self.recorder.keep_failed_log().map_err(Box::new),
            }),
        }
    }

    fn fly_legs(&mut self) -> Result<(), BadEnd> {
        let limit = TIME_FACTOR * self.expected + Time::new::<time::second>(EXTRA_TIME);
        for (leg, number) in mem::take(&mut self.legs).into_iter().zip(1..) {
            self.leg = number;
            self.autopilot.follow(leg.leg, leg.speed).map_err(BadEnd::Leg)?;
            while !self.step(&leg)? {
                if self.world.time().as_time() >= limit {
                    return Err(BadEnd::TooLate {
                        expected: self.expected,
                        limit,
                    });
                }
            }
        }
        Ok(())
    }

    /// Flies until the next sample of the IMU, and lets the autopilot take one step. Says whether `leg` is over.
    fn step(&mut self, leg: &PlannedLeg) -> Result<bool, BadEnd> {
        let time = Micros(self.world.time().0.saturating_add(SAMPLE.0));
        self.world.advance(time)?;
        let events = events_up_to_sample(&mut self.world, self.outage.as_ref())?;
        let mut reports = Vec::new();
        let output = self.autopilot.step(time, &events, &mut |report| reports.push(report));
        self.record(&events, &reports, &output, leg)?;
        self.world.command(&V::for_airframe(&output.actuators))?;

        let remaining = output.status.setpoint.and_then(|setpoint| setpoint.remaining);
        Ok(remaining.is_some_and(|remaining| remaining <= Length::default()))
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
            on_the_path: None,
        };
        self.recorder.add_moment(&moment)?;
        let from_leg = leg
            .leg
            .distance(&self.plane.to_local(&state.position), moment.height)
            .map_err(BadEnd::Leg)?;
        self.total.add_leg_distance(&moment, &from_leg);
        self.total.add_moment(&moment)?;
        Ok(())
    }
}

/// The events that are available, up to the next sample of the IMU.
///
/// One that becomes available together with the sample, but comes after it, waits for the next step. So the solution after
/// a step is the one after its sample, which is the one that a replay writes. The fixes of an `outage` are left out.
fn events_up_to_sample(
    world: &mut impl SensorSource<Error = NavError>,
    outage: Option<&Outage>,
) -> Result<Vec<SensorEvent>, NavError> {
    let mut events = Vec::new();
    while let Some(event) = world.next()? {
        let is_withheld = matches!(event.sample, SensorSample::Gnss(_))
            && outage.is_some_and(|outage| outage.contains(event.measured_at));
        if !is_withheld {
            events.push(event);
        }
        if matches!(event.sample, SensorSample::Imu(_)) {
            break;
        }
    }
    Ok(events)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use super::made_up::scratch;
    use super::*;

    /// The log can't get its name if a folder has taken it during the flight.
    #[test]
    fn a_bad_end_is_explained_even_if_its_log_is_lost() {
        let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/multirotor.toml");
        let mut config = FlightConfig::read(&example).unwrap();
        config.output.folder = scratch("lost_log");
        let mut flight = Flight::take_off(&config, Plan::<X500>::new(&config).unwrap()).unwrap();
        // The legs should be over at once, so the time is up after the 30 s that a flight has besides.
        flight.expected = Time::default();
        let failed_log = config.output.folder.join("failed-flight.mcap");
        fs::create_dir(&failed_log).unwrap();

        let error = flight.fly().unwrap_err();
        let message = error.to_string();
        for part in [
            "hasn't come to the end of its way in 30 s",
            "The log up to there is lost",
            &failed_log.display().to_string(),
        ] {
            assert!(message.contains(part), "no {part} in: {message}");
        }
        let FlightError::EndedBadly {
            summary, log: Err(_), ..
        } = error
        else {
            panic!("{message}");
        };
        assert_eq!(summary.duration, Micros(30_000_000));
        fs::remove_dir_all(&config.output.folder).unwrap();
    }

    /// The size that is announced for a log is about right, with few solutions and with all of them.
    #[test]
    fn a_log_gets_about_as_large_as_announced() {
        let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/multirotor.toml");
        let mut config = FlightConfig::read(&example).unwrap();
        config.output.folder = scratch("log_size");
        for interval in [0.0, 0.1, 10.0] {
            config.output.solution_interval_s = interval;
            let summary = run(&config).unwrap();
            let size = fs::metadata(config.output.folder.join("flight.mcap")).unwrap().len();
            let announced = log_bytes(summary.duration.as_time(), interval);
            let ratio = size as f64 / announced;
            assert!(
                (0.8..1.2).contains(&ratio),
                "{interval} s: {size} and not {announced} bytes"
            );
        }
        fs::remove_dir_all(&config.output.folder).unwrap();
    }
}
