//! A covariance analysis: how large the errors of a scenario will be and where they come from, without its many runs.

use std::{fmt, panic, thread};

use serde::Serialize;
use strapdown::nalgebra::Matrix3;
use strapdown::uom::si::length;
use strapdown::{
    Body, FixVelocity, Geodetic, GnssFix, MagneticField, Micros, NavError, Ned, Plant, Position, SensorEvent,
    SensorSample, SensorSource, StartBiases, StartState, Vec3, earth_rate, standard_atmosphere,
};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedPlant};

use super::flight::Plan;
use super::motion::{Carried, Motion};
use super::{SimulationError, faults, motion};
use crate::config::EstimatorConfig;
use crate::replay::{BudgetedIns, ReplayError, Share, budgeted, with_scaled_fix};
use crate::scenario::{Fault, Scenario};
use crate::table::table;

/// How large the errors of an estimator are over a run, as standard deviations, and how much each source of error has caused.
/// [`Display`](fmt::Display) prints both as tables.
///
/// The square of each deviation is a variance, and the [shares](SourceShare) are parts of that. They add up to 1.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BudgetReport {
    /// What the scenario calls the estimator.
    pub name: String,
    /// The deviations at each of the [`moments`](crate::scenario::Runs::moments) of a run.
    pub moments: Vec<BudgetAt>,
}

/// The error budget at one moment.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BudgetAt {
    /// The time from the start.
    pub time_s: f64,
    /// The standard deviation of each error, from all sources together.
    pub deviations: Parts,
    /// The sources, each with its part of the variances. The largest one is first.
    pub sources: Vec<SourceShare>,
}

/// The part of a source in the variance of each error, from 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct SourceShare {
    /// What the source is, such as `gyroscope noise`.
    pub source: &'static str,
    /// Its parts.
    #[serde(flatten)]
    pub parts: Parts,
}

/// A number for each error of a solution. A deviation is in m, m/s and degrees.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Parts {
    /// Of the position in the plane, over both of its axes.
    pub horizontal: f64,
    /// Of the height.
    pub height: f64,
    /// Of the velocity, over its three axes.
    pub velocity: f64,
    /// Of the direction of down, over both axes.
    pub tilt: f64,
    /// Of the heading.
    pub heading: f64,
}

impl Parts {
    /// The variances of `share`, in SI units.
    fn variances(share: &Share) -> Self {
        let in_the_plane = |matrix: &Matrix3<f64>| matrix.m11 + matrix.m22;
        Self {
            horizontal: in_the_plane(&share.position),
            height: share.position.m33,
            velocity: share.velocity.trace(),
            tilt: in_the_plane(&share.attitude),
            heading: share.attitude.m33,
        }
    }

    const fn as_array(&self) -> [f64; 5] {
        [self.horizontal, self.height, self.velocity, self.tilt, self.heading]
    }

    const fn from_array([horizontal, height, velocity, tilt, heading]: [f64; 5]) -> Self {
        Self {
            horizontal,
            height,
            velocity,
            tilt,
            heading,
        }
    }

    /// `combine` of each number here with that of `other`.
    fn with(&self, other: &Self, combine: impl Fn(f64, f64) -> f64) -> Self {
        let mut numbers = self.as_array();
        for (number, other) in numbers.iter_mut().zip(other.as_array()) {
            *number = combine(*number, other);
        }
        Self::from_array(numbers)
    }

    /// The deviations of these variances, with degrees for the angles.
    fn deviations(&self) -> Self {
        let roots = Self::from_array(self.as_array().map(f64::sqrt));
        Self {
            tilt: roots.tilt.to_degrees(),
            heading: roots.heading.to_degrees(),
            ..roots
        }
    }
}

impl BudgetAt {
    fn new(time: Micros, shares: &[Share]) -> Self {
        let of_each = || shares.iter().map(|share| (share.source, Parts::variances(share)));
        let total = of_each().fold(Parts::default(), |sum, (_, part)| sum.with(&part, |a, b| a + b));
        let part_of = |part: f64, whole: f64| if whole > 0.0 { part / whole } else { 0.0 };
        let mut sources: Vec<_> = of_each()
            .map(|(source, part)| SourceShare {
                source,
                parts: part.with(&total, part_of),
            })
            .collect();
        let size = |share: &SourceShare| share.parts.as_array().iter().sum::<f64>();
        sources.sort_by(|one, other| size(other).total_cmp(&size(one)));
        Self {
            time_s: time.as_seconds(),
            deviations: total.deviations(),
            sources,
        }
    }
}

/// A source with less than this part of every variance isn't in the table.
const LEAST_SHOWN: f64 = 0.001;

impl fmt::Display for BudgetReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let deviations: Vec<_> = self.moments.iter().map(BudgetAt::cells).collect();
        writeln!(f, "{}: one standard deviation of each error\n", self.name)?;
        let headings = [
            "time s",
            "horizontal m",
            "height m",
            "velocity m/s",
            "tilt deg",
            "heading deg",
        ];
        writeln!(f, "{}", table(headings, &deviations))?;
        let Some(end) = self.moments.last() else {
            return Ok(());
        };
        writeln!(f, "Where the variance at {} s comes from, in percent\n", end.time_s)?;
        let is_shown = |share: &&SourceShare| share.parts.as_array().iter().any(|part| *part >= LEAST_SHOWN);
        let rows: Vec<_> = end.sources.iter().filter(is_shown).map(SourceShare::cells).collect();
        let headings = ["source", "horizontal", "height", "velocity", "tilt", "heading"];
        write!(f, "{}", table(headings, &rows))
    }
}

impl BudgetAt {
    fn cells(&self) -> [String; 6] {
        let [horizontal, height, velocity, tilt, heading] = self.deviations.as_array();
        [
            format!("{:.1}", self.time_s),
            format!("{horizontal:.2}"),
            format!("{height:.2}"),
            format!("{velocity:.3}"),
            format!("{tilt:.3}"),
            format!("{heading:.3}"),
        ]
    }
}

impl SourceShare {
    fn cells(&self) -> [String; 6] {
        let [horizontal, height, velocity, tilt, heading] = self.parts.as_array().map(|part| {
            if part < LEAST_SHOWN {
                "-".to_owned()
            } else {
                format!("{:.1}", 100.0 * part)
            }
        });
        [self.source.to_owned(), horizontal, height, velocity, tilt, heading]
    }
}

/// Says how large the errors of each estimator of `scenario` will be, and how much each source of error adds, from a single run in
/// which nothing is wrong.
///
/// To a linearized filter each error adds a part of its own to the covariance, and the size of the errors doesn't matter for that.
/// So a vehicle flies the scenario with perfect sensors, which state the noise that they would have, and the covariance is
/// carried along in parts. That takes the time of a few runs and gives what the deviations over very many would be, **for an estimator
/// that is told the truth.** One that isn't gets what it believes. [`simulate`](super::simulate) finds out whether it is right to.
///
/// # Errors
///
/// Returns a [`SimulationError`] if the scenario can't be used, if something has to command its vehicle, if an estimator isn't an EKF,
/// or if the scenario has a fault other than an outage: those have no part in a covariance.
///
/// # Examples
///
/// ```
/// use strapdown_cli::scenario::Scenario;
/// use strapdown_cli::simulation::error_budget;
///
/// let scenario = Scenario::from_toml(
///     r#"
///     runs = { count = 1, duration_s = 30.0 }
///     vehicle = { kind = "weave" }
///     sensors = { imu = "bmi088", gnss = {} }
///     fault = [{ kind = "outage", sensor = "gnss", from_s = 10.0 }]
///     estimator = [{ kind = "ekf", imu = "bmi088" }]
///     "#,
/// )?;
/// let reports = error_budget(&scenario)?;
/// let end = reports[0].moments.last().unwrap();
/// let total: f64 = end.sources.iter().map(|share| share.parts.horizontal).sum();
/// assert!((total - 1.0).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn error_budget(scenario: &Scenario) -> Result<Vec<BudgetReport>, SimulationError> {
    with_a_large_stack(|| find_budgets(scenario))
}

/// Does `work` on a thread that has room for the matrices of a budget. The largest filter has 28 of 12 kB each, and there are several copies at
/// a time.
fn with_a_large_stack<T: Send>(work: impl Fn() -> T + Sync) -> T {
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

fn find_budgets(scenario: &Scenario) -> Result<Vec<BudgetReport>, SimulationError> {
    let seed = scenario.runs.first_seed;
    let plan = Plan::new(scenario, seed)?;
    refuse_errors(scenario)?;
    let motion = motion(scenario, seed)?;
    let no_start = |cause| SimulationError::Start { seed, cause };
    let run = PerfectRun::new(scenario, motion).map_err(no_start)?;
    let start = run.start(scenario).map_err(no_start)?;
    let mut estimators = Vec::new();
    for config in &scenario.estimator {
        let refused = |cause| setting(config, cause);
        let ins = budgeted(config, &start, scenario.place.date).map_err(refused)?;
        estimators.push(Budgeting {
            name: config.name().to_owned(),
            gnss_scale: config.gnss_scale,
            baro: config.baro,
            ins,
            moments: Vec::with_capacity(plan.moments.len()),
        });
    }
    run.fly(&plan, &mut estimators).map_err(no_start)?;
    Ok(estimators
        .into_iter()
        .map(|estimator| BudgetReport {
            name: estimator.name,
            moments: estimator.moments,
        })
        .collect())
}

fn setting(config: &EstimatorConfig, cause: NavError) -> SimulationError {
    SimulationError::Estimator(ReplayError::Setting {
        name: config.name().to_owned(),
        cause,
    })
}

/// An offset or a bias that a fault adds is the same in every run, so no covariance has it.
fn refuse_errors(scenario: &Scenario) -> Result<(), SimulationError> {
    let is_error = |fault: &Fault| !matches!(fault, Fault::Outage { .. });
    scenario.fault.iter().position(is_error).map_or(Ok(()), |index| {
        Err(SimulationError::Fault {
            number: index.saturating_add(1),
            what: "an error budget can only have outages, because the others are the same in every run",
        })
    })
}

/// An estimator in the run.
struct Budgeting {
    name: String,
    gnss_scale: f64,
    baro: bool,
    ins: Box<dyn BudgetedIns>,
    moments: Vec<BudgetAt>,
}

/// A run in which every sensor reads the truth, and states the noise that it would have.
struct PerfectRun {
    motion: PrescribedMotion<Motion>,
    sensors: Carried<Motion>,
    magnetic_field: Vec3<Ned, MagneticField>,
    /// From the point that is navigated to the antenna.
    lever_arm: Vec3<Body, Position>,
}

impl PerfectRun {
    fn new(scenario: &Scenario, motion: Motion) -> Result<Self, NavError> {
        let (sensors, _) = super::carried(scenario, motion, Seed::single(scenario.runs.first_seed))?;
        let [forward, right, down] = scenario.sensors.gnss.unwrap_or_default().lever_arm_m;
        Ok(Self {
            motion: PrescribedMotion::new(scenario.origin()?, motion),
            sensors,
            magnetic_field: scenario.magnetic_field()?,
            lever_arm: Vec3::forward_right_down::<length::meter>(forward, right, down),
        })
    }

    /// The true start, which states how far off it could be.
    fn start(&self, scenario: &Scenario) -> Result<StartState, NavError> {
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

    /// Flies to the end of `plan`, and asks every estimator at each of its moments.
    fn fly(mut self, plan: &Plan<'_>, estimators: &mut [Budgeting]) -> Result<(), NavError> {
        for moment in &plan.moments {
            loop {
                self.share(plan, estimators)?;
                let time = self.sensors.time();
                if time >= *moment {
                    break;
                }
                self.sensors
                    .advance(Micros(time.0.saturating_add(plan.imu_interval.0)))?;
            }
            for estimator in &mut *estimators {
                let shares = estimator.ins.shares()?;
                estimator.moments.push(BudgetAt::new(*moment, &shares));
            }
        }
        Ok(())
    }

    /// Gives every event that is available to the estimators.
    fn share(&mut self, plan: &Plan<'_>, estimators: &mut [Budgeting]) -> Result<(), NavError> {
        while let Some(event) = self.sensors.next()? {
            let Some(event) = faults::apply(&plan.faults, Micros(0), event) else {
                continue;
            };
            let event = self.without_errors(event)?;
            for estimator in &mut *estimators {
                estimator.hear(&event)?;
            }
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

impl Budgeting {
    /// Gives `event` to the estimator, as [`AnyIns`](crate::replay::AnyIns) would.
    fn hear(&mut self, event: &SensorEvent) -> Result<(), NavError> {
        if matches!(event.sample, SensorSample::Baro(_)) && !self.baro {
            return Ok(());
        }
        self.ins.handle(&with_scaled_fix(event, self.gnss_scale), &mut |_| {})
    }
}

#[cfg(test)]
mod tests {
    use strapdown::nalgebra::Matrix3;

    use super::{Budgeting, PerfectRun, Plan, budgeted, motion, with_a_large_stack};
    use crate::scenario::Scenario;

    /// Every sensor, fixes that come late, an outage, and each number of states.
    const EVERYTHING: &str = r#"
        runs = { count = 1, duration_s = 20.0 }
        vehicle = { kind = "weave" }
        place = { date = 2026-06-01 }
        fault = [{ kind = "outage", sensor = "gnss", from_s = 12.0 }]

        [sensors]
        imu = "bmi088"
        gnss = { delay_s = 0.2, lever_arm_m = [1.0, 0.5, -0.5], lasting = {} }
        baro = {}
        mag = {}

        [[estimator]]
        kind = "ekf"
        name = "15"
        imu = "bmi088"
        gnss_lever_arm_m = [1.0, 0.5, -0.5]

        [[estimator]]
        kind = "ekf"
        name = "19, late"
        imu = "bmi088"
        baro = true
        mag = true
        late_measurements = "delayed_horizon"

        [[estimator]]
        kind = "ekf"
        name = "39"
        imu = "bmi088"
        imu_calibration = true
        airspeed = true
        baro = true
        mag = true
    "#;

    #[test]
    fn the_shares_add_up_to_what_the_solution_states() {
        with_a_large_stack(compare_the_shares_with_the_solutions);
    }

    fn compare_the_shares_with_the_solutions() {
        let scenario = Scenario::from_toml(EVERYTHING).unwrap();
        let plan = Plan::new(&scenario, 1).unwrap();
        let run = PerfectRun::new(&scenario, motion(&scenario, 1).unwrap()).unwrap();
        let start = run.start(&scenario).unwrap();
        let mut estimators: Vec<_> = scenario
            .estimator
            .iter()
            .map(|config| Budgeting {
                name: config.name().to_owned(),
                gnss_scale: config.gnss_scale,
                baro: config.baro,
                ins: budgeted(config, &start, scenario.place.date).unwrap(),
                moments: Vec::new(),
            })
            .collect();
        run.fly(&plan, &mut estimators).unwrap();
        for Budgeting { name, ins, .. } in &estimators {
            let solution = ins.solution();
            let mut sums = [Matrix3::<f64>::zeros(); 3];
            for share in ins.shares().unwrap() {
                sums[0] += share.position;
                sums[1] += share.velocity;
                sums[2] += share.attitude;
            }
            let stated = [
                *solution.position_covariance.si(),
                *solution.velocity_covariance.si(),
                *solution.attitude_covariance.si(),
            ];
            for (sum, stated) in sums.iter().zip(&stated) {
                let difference = (sum - stated).amax() / stated.amax();
                assert!(difference < 1e-6, "{name}: {sum} is not {stated}");
            }
        }
    }
}
