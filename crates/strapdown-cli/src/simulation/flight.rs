//! One run: the vehicle, the estimators that listen to it, and how they are scored.

use strapdown::{Estimator, MeasurementReport, Micros, NavError, SensorEvent, StartState};
use strapdown_physics::{BodyState, Seed, SimulatedPlant};

use super::errors::{Collected, ErrorSizes, Offsets};
use super::faults::{self, Lasting};
use super::motion::ImuBiases;
use super::nis::NisBySensor;
use super::run_log::RunLog;
use super::{Batch, Failure, Nees, Run, RunResult, SimulationError};
use crate::config::{EstimatorConfig, Scheme};
use crate::log::{LogError, LogItem};
use crate::replay::{AnyScheme, ReplayError, check_names};
use crate::scenario::physics::interval;
use crate::scenario::{Fault, MOST_RECEIVERS, Scenario, SilentSensor};

/// The most runs of a scenario.
const MOST_RUNS: u32 = 1_000_000;

/// A scenario whose numbers have been checked.
pub(super) struct Plan<'a> {
    scenario: &'a Scenario,
    pub(super) faults: Vec<Lasting>,
    pub(super) imu_interval: Micros,
    duration: Micros,
    scored_from: Micros,
    scored_every: Micros,
    pub(super) moments: Vec<Micros>,
}

impl<'a> Plan<'a> {
    /// `seed` is that of the first run.
    pub(super) fn new(scenario: &'a Scenario, seed: u64) -> Result<Self, SimulationError> {
        check_estimators(scenario)?;
        let runs = &scenario.runs;
        if runs.count == 0 || runs.count > MOST_RUNS {
            return Err(SimulationError::Runs {
                what: "count: it must be from 1 to 1 000 000",
            });
        }
        let refused = |what| move |_| SimulationError::Runs { what };
        let imu_interval = scenario
            .imu_interval()
            .map_err(|cause| SimulationError::Start { seed, cause })?;
        let too_short = "duration_s: it must be at least one interval of the IMU, in seconds";
        let duration = interval(runs.duration_s, too_short).map_err(refused(too_short))?;
        let intervals = duration.0.checked_div(imu_interval.0).unwrap_or(0);
        if intervals == 0 {
            return Err(SimulationError::Runs { what: too_short });
        }
        let duration = Micros(intervals.saturating_mul(imu_interval.0));
        let every = "scored_every_s: it must be more than zero, in seconds";
        let scored_every = interval(runs.scored_every_s, every).map_err(refused(every))?;
        let scored_from = Micros::from_seconds(runs.scored_from_s)
            .filter(|from| *from < duration)
            .ok_or(SimulationError::Runs {
                what: "scored_from_s: it must be zero or more seconds, and before the end of the run",
            })?;
        Ok(Self {
            scenario,
            faults: lasting(scenario)?,
            imu_interval,
            duration,
            scored_from,
            scored_every,
            moments: moments(intervals, imu_interval, runs.moments)?,
        })
    }

    /// `runs` with what they have in common.
    pub(super) fn batch(&self, runs: Vec<Run>) -> Batch {
        Batch {
            estimators: self
                .scenario
                .estimator
                .iter()
                .map(|one| one.name().to_owned())
                .collect(),
            duration: self.duration,
            moments: self.moments.clone(),
            runs,
        }
    }

    /// The run with this `seed` of a new vehicle and its commander, written to `log` if there is one.
    pub(super) fn fly<P, C>(
        &self,
        seed: u64,
        vehicle: Result<(P, C), NavError>,
        log: Option<&mut RunLog>,
    ) -> Result<Run, SimulationError>
    where
        P: SimulatedPlant<Error = NavError>,
        C: FnMut(&SensorEvent, &dyn Estimator) -> Option<P::Actuators>,
    {
        let no_start = |cause| SimulationError::Start { seed, cause };
        let (vehicle, commander) = vehicle.map_err(no_start)?;
        let (truth, time) = (vehicle.true_state(), vehicle.time());
        let start = self
            .scenario
            .start_state(&truth, time, Seed::single(seed))
            .map_err(no_start)?;
        let mut flight = Flight {
            plan: self,
            vehicle,
            commander,
            listeners: self.listeners(&start).map_err(no_start)?,
            started: time,
            next_score: self.scored_from,
            log,
        };
        if let Some(log) = &mut flight.log {
            log.write(&LogItem::Start(start))?;
        }
        flight.fly()?;
        Ok(Run {
            seed,
            results: flight.listeners.into_iter().map(Listener::result).collect(),
        })
    }

    fn listeners(&self, start: &StartState) -> Result<Vec<Listener>, NavError> {
        let date = self.scenario.place.date;
        let new_listener = |config| {
            Ok(Listener {
                estimator: AnyScheme::new(config, start, date)?,
                collected: Collected::default(),
                nees: Vec::with_capacity(self.moments.len()),
                sizes: Vec::with_capacity(self.moments.len()),
                nis: NisBySensor::new(self.scored_from),
                failure: None,
            })
        };
        self.scenario.estimator.iter().map(new_listener).collect()
    }
}

fn check_estimators(scenario: &Scenario) -> Result<(), SimulationError> {
    let estimators = &scenario.estimator;
    if estimators.is_empty() {
        return Err(SimulationError::NoEstimator);
    }
    for estimator in estimators {
        estimator.check_named()?;
        check_receivers(scenario, estimator)?;
        if estimator.mag && scenario.place.date.is_none() {
            let what = "mag: the Earth's magnetic field needs a day, so state the `date` in `[place]`";
            return Err(SimulationError::Estimator(ReplayError::Setting {
                name: estimator.name().to_owned(),
                cause: NavError::Invalid { what },
            }));
        }
    }
    Ok(check_names(&estimators.iter().map(EstimatorConfig::name))?)
}

/// Refuses an estimator with an INS for each of three receivers if the vehicle has fewer.
fn check_receivers(scenario: &Scenario, estimator: &EstimatorConfig) -> Result<(), SimulationError> {
    if estimator.scheme != Scheme::Federated || scenario.receivers() == MOST_RECEIVERS {
        return Ok(());
    }
    let what =
        "scheme: a `federated` one has an INS for each of three receivers, so set `receivers = 3` in `[sensors.gnss]`";
    Err(SimulationError::Estimator(ReplayError::Setting {
        name: estimator.name().to_owned(),
        cause: NavError::Invalid { what },
    }))
}

/// The faults of `scenario`, checked.
fn lasting(scenario: &Scenario) -> Result<Vec<Lasting>, SimulationError> {
    let sensors = &scenario.sensors;
    let is_there = |sensor| match sensor {
        SilentSensor::Gnss => sensors.gnss.is_some(),
        SilentSensor::Baro => sensors.baro.is_some(),
        SilentSensor::Mag => sensors.mag.is_some(),
    };
    let check = |(index, fault): (usize, &Fault)| {
        let refused = |what| SimulationError::Fault {
            number: index.saturating_add(1),
            what,
        };
        let (has_sensor, numbers) = match *fault {
            Fault::Outage { sensor, .. } => (is_there(sensor), [0.0; 6]),
            Fault::GnssOffset {
                offset_ned_m: [north, east, down],
                ..
            } => (is_there(SilentSensor::Gnss), [north, east, down, 0.0, 0.0, 0.0]),
            Fault::GnssDrift {
                receiver,
                drift_ned_m_s: [north, east, down],
                ..
            } => (receiver < scenario.receivers(), [north, east, down, 0.0, 0.0, 0.0]),
            Fault::ImuBias {
                accel_m_s2: [forward, right, down],
                gyro_rad_s: [roll, pitch, yaw],
                ..
            } => (true, [forward, right, down, roll, pitch, yaw]),
        };
        if !has_sensor {
            return Err(refused("its sensor isn't in `[sensors]`"));
        }
        if !numbers.iter().all(|number| number.is_finite()) {
            return Err(refused("its numbers must be finite"));
        }
        Lasting::new(*fault).ok_or_else(|| refused("it must begin at zero or later, and end after that"))
    };
    scenario.fault.iter().enumerate().map(check).collect()
}

/// `count` times in a run of so many `intervals` of the IMU, each at the end of one, and as evenly spaced as that allows. The
/// last is the end of the run.
fn moments(intervals: u64, imu_interval: Micros, count: u32) -> Result<Vec<Micros>, SimulationError> {
    let count = u64::from(count);
    if count == 0 || count > 1_000 {
        return Err(SimulationError::Runs {
            what: "moments: it must be from 1 to 1 000",
        });
    }
    if count > intervals {
        return Err(SimulationError::Runs {
            what: "moments: a run must have at least as many intervals of the IMU",
        });
    }
    // No overflow: a duration of 10^16 us is three centuries.
    let moment = |number: u64| {
        let passed = intervals.saturating_mul(number).checked_div(count)?;
        Some(Micros(passed.saturating_mul(imu_interval.0)))
    };
    Ok((1..=count).filter_map(moment).collect())
}

/// The truth at one time.
struct TrueState {
    time: Micros,
    state: BodyState,
    biases: Option<ImuBiases>,
}

/// An estimator in a run, and how it does.
struct Listener {
    estimator: AnyScheme,
    collected: Collected,
    nees: Vec<Nees>,
    sizes: Vec<ErrorSizes>,
    nis: NisBySensor,
    /// What went wrong. It gets no more events after that.
    failure: Option<Failure>,
}

impl Listener {
    /// The run began at `started`.
    fn hear(&mut self, started: Micros, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) {
        if self.failure.is_none() {
            let nis = &mut self.nis;
            let mut count = |one: MeasurementReport| {
                nis.add(started, &one);
                report(one);
            };
            let heard = self.estimator.handle(event, &mut count);
            self.fail_on(heard, event.measured_at);
        }
    }

    fn fail_on(&mut self, result: Result<(), NavError>, time: Micros) {
        if let Err(cause) = result {
            self.failure.get_or_insert(Failure { time, cause });
        }
    }

    /// Ends the run at `time`, with the reports that the estimator has held back.
    fn finish(&mut self, started: Micros, time: Micros) -> Vec<MeasurementReport> {
        let mut reports = Vec::new();
        let finished = self.estimator.finish(&mut |report| reports.push(report));
        for report in &reports {
            self.nis.add(started, report);
        }
        self.fail_on(finished, time);
        reports
    }

    /// Compares the solution with the `truth`: for the errors of the run, for its consistency, or both.
    fn score(&mut self, truth: &TrueState, for_errors: bool, for_consistency: bool) {
        if self.failure.is_none() {
            let scored = self.try_score(truth, for_errors, for_consistency);
            self.fail_on(scored, truth.time);
        }
    }

    fn try_score(&mut self, truth: &TrueState, for_errors: bool, for_consistency: bool) -> Result<(), NavError> {
        let solution = self.estimator.solution();
        if solution.time != truth.time {
            return Err(NavError::TimeMismatch {
                expected: truth.time,
                found: solution.time,
            });
        }
        let offsets = Offsets::new(&solution, &truth.state, truth.biases)?;
        if for_errors {
            self.collected.add(&offsets);
        }
        if for_consistency {
            self.nees.push(offsets.nees(&solution, &self.estimator)?);
            self.sizes.push(offsets.sizes());
        }
        Ok(())
    }

    fn result(self) -> Result<RunResult, Failure> {
        self.failure.map_or_else(
            || {
                Ok(RunResult {
                    errors: self.collected.errors(),
                    nees: self.nees,
                    sizes: self.sizes,
                    nis: self.nis.into_vec(),
                })
            },
            Err,
        )
    }
}

/// A run under way.
struct Flight<'a, 'l, P, C> {
    plan: &'a Plan<'a>,
    vehicle: P,
    commander: C,
    listeners: Vec<Listener>,
    /// The time of the vehicle at the start.
    started: Micros,
    /// When the errors are looked at next, from the start.
    next_score: Micros,
    log: Option<&'l mut RunLog>,
}

impl<P, C> Flight<'_, '_, P, C>
where
    P: SimulatedPlant<Error = NavError>,
    C: FnMut(&SensorEvent, &dyn Estimator) -> Option<P::Actuators>,
{
    /// The time since the start.
    fn elapsed(&self) -> Micros {
        self.vehicle.time().since(self.started).unwrap_or_default()
    }

    /// Flies to the end, or until the vehicle fails, which is a failure of every estimator.
    fn fly(&mut self) -> Result<(), SimulationError> {
        loop {
            let heard = self.hear()?;
            if heard.is_ok() {
                self.score();
                self.log_state()?;
            }
            if heard.is_ok() && self.elapsed() >= self.plan.duration {
                return Ok(self.finish()?);
            }
            let until = Micros(self.vehicle.time().0.saturating_add(self.plan.imu_interval.0));
            if let Err(cause) = heard.and_then(|()| self.vehicle.advance(until)) {
                let time = self.vehicle.time();
                for listener in &mut self.listeners {
                    listener.fail_on(Err(cause), time);
                }
                return Ok(());
            }
        }
    }

    /// Ends a run that the vehicle got through: the log gets the last state if it lacks that, and the reports that the
    /// estimators have held back.
    fn finish(&mut self) -> Result<(), LogError> {
        let time = self.vehicle.time();
        if let Some(log) = &mut self.log {
            log.write_last_truth(time, self.vehicle.true_state())?;
        }
        for (index, listener) in self.listeners.iter_mut().enumerate() {
            if listener.failure.is_some() {
                continue;
            }
            if let Some(log) = &mut self.log {
                log.write_last_solution(index, &listener.estimator)?;
            }
            let reports = listener.finish(self.started, time);
            if let Some(log) = &mut self.log {
                log.write_reports(index, reports)?;
            }
        }
        Ok(())
    }

    /// Gives every event that is available to the estimators and to the commander. The inner error is the vehicle's.
    fn hear(&mut self) -> Result<Result<(), NavError>, LogError> {
        loop {
            let event = match self.vehicle.next() {
                Ok(Some(event)) => event,
                Ok(None) => return Ok(Ok(())),
                Err(cause) => return Ok(Err(cause)),
            };
            let Some(event) = faults::apply(&self.plan.faults, self.started, event) else {
                continue;
            };
            self.share(&event)?;
            let command = self
                .listeners
                .first()
                .and_then(|first| (self.commander)(&event, &first.estimator));
            if let Some(command) = command
                && let Err(cause) = self.vehicle.command(&command)
            {
                return Ok(Err(cause));
            }
        }
    }

    /// Gives `event` to the estimators, and writes it and their reports to the log.
    fn share(&mut self, event: &SensorEvent) -> Result<(), LogError> {
        let Some(log) = &mut self.log else {
            for listener in &mut self.listeners {
                listener.hear(self.started, event, &mut |_| {});
            }
            return Ok(());
        };
        log.write(&LogItem::Event(*event))?;
        for (index, listener) in self.listeners.iter_mut().enumerate() {
            let mut reports = Vec::new();
            listener.hear(self.started, event, &mut |report| reports.push(report));
            log.write_reports(index, reports)?;
        }
        Ok(())
    }

    /// Scores the estimators, if it is time to.
    fn score(&mut self) {
        let elapsed = self.elapsed();
        let for_errors = elapsed >= self.next_score;
        let done = self.listeners.iter().map(|listener| listener.nees.len()).max();
        let moment = done.and_then(|done| self.plan.moments.get(done));
        let for_consistency = moment.is_some_and(|moment| elapsed >= *moment);
        if for_errors {
            self.next_score = Micros(self.next_score.0.saturating_add(self.plan.scored_every.0));
        }
        if for_errors || for_consistency {
            let (time, started) = (self.vehicle.time(), self.started);
            let with_faults = |biases| faults::biases_with(&self.plan.faults, started, time, biases);
            let truth = TrueState {
                time,
                state: self.vehicle.true_state(),
                biases: self.vehicle.true_imu_biases().map(with_faults),
            };
            for listener in &mut self.listeners {
                listener.score(&truth, for_errors, for_consistency);
            }
        }
    }

    fn log_state(&mut self) -> Result<(), LogError> {
        let Some(log) = &mut self.log else {
            return Ok(());
        };
        log.write_truth(self.vehicle.time(), self.vehicle.true_state())?;
        for (index, listener) in self.listeners.iter().enumerate() {
            if listener.failure.is_none() {
                log.write_solution(index, &listener.estimator)?;
            }
        }
        Ok(())
    }
}
