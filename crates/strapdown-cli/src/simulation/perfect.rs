//! A run without errors, which is all that an analysis of a scenario needs.

use std::{panic, thread};

use strapdown::uom::si::length;
use strapdown::{
    Body, FixVelocity, Geodetic, GnssFix, MagneticField, Micros, NavError, Ned, Plant, Position, SensorEvent,
    SensorSample, SensorSource, StartBiases, StartState, Vec3, earth_rate, standard_atmosphere,
};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedPlant};

use super::flight::Plan;
use super::motion::{Carried, Motion};
use super::{SimulationError, faults};
use crate::config::EstimatorConfig;
use crate::replay::by_blocks::unused;
use crate::replay::{ReplayError, with_scaled_fix};
use crate::scenario::{Fault, Scenario};

/// What goes along on a [`PerfectRun`].
pub(super) trait Listener {
    /// Gets an event.
    fn hear(&mut self, event: &SensorEvent) -> Result<(), NavError>;

    /// Writes down how things are at this `moment`.
    fn note(&mut self, moment: Micros) -> Result<(), NavError>;
}

/// Which measurements an estimator gets, and how.
#[derive(Clone, Copy, Debug)]
pub(super) struct Hearing {
    gnss_scale: f64,
    baro: bool,
    airspeed: bool,
    /// The blocks of its filter, if the config chooses them.
    chosen: Option<u32>,
}

impl Hearing {
    pub(super) fn new(config: &EstimatorConfig) -> Self {
        Self {
            gnss_scale: config.gnss_scale,
            baro: config.baro,
            airspeed: config.airspeed,
            chosen: config.chosen_blocks().map(|chosen| chosen.known),
        }
    }

    /// `event` as [`AnyIns`](crate::replay::AnyIns) would give it to the estimator. `None` if it wouldn't.
    pub(super) fn given(&self, event: &SensorEvent) -> Option<SensorEvent> {
        let is_wanted = self.baro || !matches!(event.sample, SensorSample::Baro(_));
        let is_unused = |known| unused(known, self.airspeed, event).is_some();
        (is_wanted && !self.chosen.is_some_and(is_unused)).then(|| with_scaled_fix(event, self.gnss_scale))
    }
}

/// Refuses every fault but an outage, and more than one receiver. The error says `why`.
pub(super) fn refuse_errors(scenario: &Scenario, why: &'static str) -> Result<(), SimulationError> {
    if scenario.receivers() > 1 {
        return Err(SimulationError::Start {
            seed: scenario.runs.first_seed,
            cause: NavError::Invalid {
                what: "sensors.gnss.receivers: this analysis works with one receiver",
            },
        });
    }
    let is_error = |fault: &Fault| !matches!(fault, Fault::Outage { .. });
    scenario.fault.iter().position(is_error).map_or(Ok(()), |index| {
        Err(SimulationError::Fault {
            number: index.saturating_add(1),
            what: why,
        })
    })
}

/// The error of an estimator that can't be made.
pub(super) fn setting(config: &EstimatorConfig, cause: NavError) -> SimulationError {
    SimulationError::Estimator(ReplayError::Setting {
        name: config.name().to_owned(),
        cause,
    })
}

/// Does `work` on a thread that has room for the matrices of an analysis. The largest filter has 28 of 12 kB each, and there are several copies at
/// a time.
pub(super) fn with_a_large_stack<T: Send>(work: impl Fn() -> T + Sync) -> T {
    const BYTES: usize = 64 << 20;
    thread::scope(|scope| {
        let started = thread::Builder::new().stack_size(BYTES).spawn_scoped(scope, &work);
        started.map_or_else(
            // If the system has no thread to give, this one has to do.
            |_| work(),
            |thread| thread.join().unwrap_or_else(|cause| panic::resume_unwind(cause)),
        )
    })
}

/// A run in which every sensor reads the truth, and states the noise that it would have.
pub(super) struct PerfectRun {
    motion: PrescribedMotion<Motion>,
    sensors: Carried<Motion>,
    magnetic_field: Vec3<Ned, MagneticField>,
    /// From the point that is navigated to the antenna.
    lever_arm: Vec3<Body, Position>,
}

impl PerfectRun {
    pub(super) fn new(scenario: &Scenario, motion: Motion) -> Result<Self, NavError> {
        let (sensors, _) = super::carried(scenario, motion.clone(), Seed::single(scenario.runs.first_seed))?;
        let [forward, right, down] = scenario.sensors.gnss.unwrap_or_default().lever_arm_m;
        Ok(Self {
            motion: PrescribedMotion::new(scenario.origin()?, motion),
            sensors,
            magnetic_field: scenario.magnetic_field()?,
            lever_arm: Vec3::forward_right_down::<length::meter>(forward, right, down),
        })
    }

    /// The true start, which states how far off it could be.
    pub(super) fn start(&self, scenario: &Scenario) -> Result<StartState, NavError> {
        let truth = self.sensors.true_state();
        Ok(StartState {
            time: self.sensors.time(),
            position: truth.position,
            velocity: truth.velocity,
            attitude: truth.attitude,
            biases: StartBiases::default(),
            sigmas: scenario.start_sigmas()?,
        })
    }

    /// Flies through all `moments`, which are in their order, with the outages of `plan`. Every listener notes each of them.
    pub(super) fn fly<L: Listener>(
        mut self,
        plan: &Plan<'_>,
        moments: &[Micros],
        listeners: &mut [L],
    ) -> Result<(), NavError> {
        for moment in moments {
            loop {
                self.share(plan, listeners)?;
                let time = self.sensors.time();
                if time >= *moment {
                    break;
                }
                self.sensors
                    .advance(Micros(time.0.saturating_add(plan.imu_interval.0)))?;
            }
            listeners.iter_mut().try_for_each(|listener| listener.note(*moment))?;
        }
        Ok(())
    }

    /// Gives every event that is available to the listeners.
    fn share<L: Listener>(&mut self, plan: &Plan<'_>, listeners: &mut [L]) -> Result<(), NavError> {
        while let Some(event) = self.sensors.next()? {
            let Some(event) = faults::apply(&plan.faults, Micros(0), event) else {
                continue;
            };
            let event = self.without_errors(event)?;
            listeners.iter_mut().try_for_each(|listener| listener.hear(&event))?;
        }
        Ok(())
    }

    /// `event` as a perfect sensor would have measured it, with the same stated uncertainty.
    fn without_errors(&self, mut event: SensorEvent) -> Result<SensorEvent, NavError> {
        let time = event.measured_at;
        let truth = self.motion.truth(time);
        match &mut event.sample {
            SensorSample::Imu(increment) => {
                let from = Micros(time.0.saturating_sub(increment.interval.0));
                *increment = self.motion.increment(from, time);
            }
            SensorSample::Gnss(fix) => self.make_perfect(fix, time),
            SensorSample::Baro(sample) => {
                let height = Geodetic::from_ecef(&truth.position)?.height();
                sample.pressure = standard_atmosphere(height)?.pressure;
            }
            SensorSample::Mag(sample) => {
                let to_ecef = Geodetic::from_ecef(&truth.position)?.ned_to_ecef();
                sample.field = truth.attitude.inverse() * (to_ecef * self.magnetic_field);
            }
            _ => {}
        }
        Ok(event)
    }

    /// Puts the true position and velocity of the antenna at `time` into `fix`.
    fn make_perfect(&self, fix: &mut GnssFix, time: Micros) {
        let truth = self.motion.truth(time);
        let turn_rate = self.motion.angular_rate(time) - truth.attitude.inverse() * earth_rate();
        fix.position = truth.position + truth.attitude * self.lever_arm;
        let of_antenna = truth.velocity + truth.attitude * turn_rate.cross(self.lever_arm);
        // A simulated receiver measures all three axes or none.
        if let FixVelocity::Full { velocity, .. } = &mut fix.velocity {
            *velocity = of_antenna;
        }
    }
}
