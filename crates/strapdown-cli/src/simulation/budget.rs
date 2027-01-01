//! A covariance analysis: how large the errors of a scenario will be and where they come from, without its many runs.

use std::fmt;
use std::sync::Arc;

use serde::Serialize;
use strapdown::nalgebra::Matrix3;
use strapdown::{Micros, NavError, NavSolution, SensorEvent, StartState};

use super::flight::Plan;
use super::perfect::{Hearing, Listener, PerfectRun, refuse_errors, setting, with_a_large_stack};
use super::{SimulationError, motion};
use crate::config::{Date, EstimatorConfig};
use crate::replay::{BudgetedIns, Share, budgeted};
use crate::scenario::{Scenario, TrueErrors, beyond_a_covariance};
use crate::table::table;

/// How large the errors of an estimator are over a run, as standard deviations, what it says itself, and how much each source of error has
/// caused. [`Display`](fmt::Display) prints it as tables.
///
/// The square of each deviation is a variance, and the [shares](SourceShare) are parts of that. They add up to 1.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BudgetReport {
    /// What the scenario calls the estimator.
    pub name: String,
    /// The deviations at each of the [`moments`](crate::scenario::Runs::moments) of a run.
    pub moments: Vec<BudgetAt>,
    /// What the sensors of the scenario do that isn't in these numbers, a line for each.
    pub left_out: Vec<String>,
}

/// The error budget at one moment.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BudgetAt {
    /// The time from the start.
    pub time_s: f64,
    /// The standard deviation of each error that the estimator really makes, from all sources together.
    pub deviations: Parts,
    /// What the estimator says that they are.
    pub stated: Parts,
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
    /// The variances that `solution` states, in SI units.
    fn stated(solution: &NavSolution) -> Self {
        Self::variances(&Share {
            source: "",
            position: *solution.position_covariance.si(),
            velocity: *solution.velocity_covariance.si(),
            attitude: *solution.attitude_covariance.si(),
        })
    }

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
    fn new(time: Micros, shares: &[Share], solution: &NavSolution) -> Self {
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
            stated: Parts::stated(solution).deviations(),
            sources,
        }
    }
}

/// A source with less than this part of every variance isn't in the table.
const LEAST_SHOWN: f64 = 0.001;

impl fmt::Display for BudgetReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let deviations: Vec<_> = self.moments.iter().map(BudgetAt::cells).collect();
        writeln!(
            f,
            "{}: one standard deviation of each error, and in brackets what it says itself\n",
            self.name
        )?;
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
    /// The time, and each deviation beside the stated one.
    pub(super) fn cells(&self) -> [String; 6] {
        let cell = |real: f64, stated: f64, digits: usize| format!("{real:.digits$} ({stated:.digits$})");
        let (real, stated) = (&self.deviations, &self.stated);
        [
            format!("{:.1}", self.time_s),
            cell(real.horizontal, stated.horizontal, 2),
            cell(real.height, stated.height, 2),
            cell(real.velocity, stated.velocity, 3),
            cell(real.tilt, stated.tilt, 3),
            cell(real.heading, stated.heading, 3),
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

/// Says how large the errors of each estimator of `scenario` will be, what the estimator says of that, and how much each source of error adds,
/// from a single run in which nothing is wrong.
///
/// To a linearized filter each error adds a part of its own to the covariance, and the size of the errors doesn't matter for that.
/// So a vehicle flies the scenario with perfect sensors, which state the noise that they would have. The gains of the estimator are then
/// those of a real run, and they say what becomes of the errors that the sensors of the scenario really have: also of
/// those that the estimator is told wrong numbers of, or has no states for. That takes the time of a few runs and gives what
/// the deviations over very many would be.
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

fn find_budgets(scenario: &Scenario) -> Result<Vec<BudgetReport>, SimulationError> {
    let seed = scenario.runs.first_seed;
    let plan = Plan::new(scenario, seed)?;
    refuse_errors(
        scenario,
        "an error budget can only have outages, because the others are the same in every run",
    )?;
    let motion = motion(scenario, seed)?;
    let no_start = |cause| SimulationError::Start { seed, cause };
    let run = PerfectRun::new(scenario, motion).map_err(no_start)?;
    let start = run.start(scenario).map_err(no_start)?;
    let truth = Arc::new(scenario.true_errors().map_err(no_start)?);
    let left_out = beyond_a_covariance(&scenario.main_errors().map_err(no_start)?);
    let mut estimators = Vec::new();
    for config in &scenario.estimator {
        let refused = |cause| setting(config, cause);
        estimators.push(Budgeting::new(config, &start, scenario.place.date, &truth).map_err(refused)?);
    }
    run.fly(&plan, &plan.moments, &mut estimators).map_err(no_start)?;
    Ok(estimators
        .into_iter()
        .map(|estimator| estimator.report(left_out.clone()))
        .collect())
}

/// An estimator in the run.
pub(super) struct Budgeting {
    name: String,
    hearing: Hearing,
    ins: Box<dyn BudgetedIns>,
    moments: Vec<BudgetAt>,
}

impl Budgeting {
    /// The estimator that `config` asks for at `start`, whose sensors have the errors of `truth`.
    pub(super) fn new(
        config: &EstimatorConfig,
        start: &StartState,
        date: Option<Date>,
        truth: &Arc<TrueErrors>,
    ) -> Result<Self, NavError> {
        Ok(Self {
            name: config.name().to_owned(),
            hearing: Hearing::new(config),
            ins: budgeted(config, start, date, truth)?,
            moments: Vec::new(),
        })
    }

    /// What it has found, without what is `left_out`.
    pub(super) fn report(self, left_out: Vec<String>) -> BudgetReport {
        BudgetReport {
            name: self.name,
            moments: self.moments,
            left_out,
        }
    }
}

impl Listener for Budgeting {
    fn hear(&mut self, event: &SensorEvent) -> Result<(), NavError> {
        self.hearing
            .given(event)
            .map_or(Ok(()), |event| self.ins.handle(&event, &mut |_| {}))
    }

    fn note(&mut self, moment: Micros) -> Result<(), NavError> {
        let shares = self.ins.shares()?;
        self.moments.push(BudgetAt::new(moment, &shares, &self.ins.solution()));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strapdown::nalgebra::Matrix3;

    use super::{Budgeting, Hearing, PerfectRun, Plan, budgeted, motion, with_a_large_stack};
    use crate::scenario::Scenario;

    /// Every sensor but a magnetometer, fixes that come late, and an outage, for estimators that are told of all that. One of them has more states
    /// than it needs, for nothing.
    const EVERYTHING: &str = r#"
        runs = { count = 1, duration_s = 20.0 }
        vehicle = { kind = "weave" }
        fault = [{ kind = "outage", sensor = "gnss", from_s = 12.0 }]

        [sensors]
        imu = "bmi088"
        accel_bias_walk_m_s2_per_sqrt_s = 1e-4
        gyro_bias_walk_rad_s_per_sqrt_s = 1e-5
        gnss = { delay_s = 0.2, lever_arm_m = [1.0, 0.5, -0.5] }
        baro = {}

        [[estimator]]
        kind = "ekf"
        name = "15"
        imu = "bmi088"
        accel_bias_walk_m_s2_per_sqrt_s = 1e-4
        gyro_bias_walk_rad_s_per_sqrt_s = 1e-5
        gnss_lever_arm_m = [1.0, 0.5, -0.5]
        gnss_lasting_error_ned_m = [0.0, 0.0, 0.0]
        gnss_timing_error_s = 0.0
        gnss_unmodeled_velocity_m_s = 0.0

        [[estimator]]
        kind = "ekf"
        name = "19, late"
        imu = "bmi088"
        accel_bias_walk_m_s2_per_sqrt_s = 1e-4
        gyro_bias_walk_rad_s_per_sqrt_s = 1e-5
        gnss_lever_arm_m = [1.0, 0.5, -0.5]
        gnss_lasting_error_ned_m = [0.0, 0.0, 0.0]
        gnss_timing_error_s = 0.0
        gnss_unmodeled_velocity_m_s = 0.0
        baro = true
        baro_bias_walk_m_per_sqrt_h = 0.0
        late_measurements = "delayed_horizon"

        [[estimator]]
        kind = "ekf"
        name = "chosen"
        imu = "bmi088"
        accel_bias_walk_m_s2_per_sqrt_s = 1e-4
        gyro_bias_walk_rad_s_per_sqrt_s = 1e-5
        gnss_lever_arm_m = [1.0, 0.5, -0.5]
        gnss_lasting_error_ned_m = [0.0, 0.0, 0.0]
        gnss_timing_error_s = 0.0
        gnss_unmodeled_velocity_m_s = 0.0
        blocks = { gyro_bias = { role = "considered" }, mag_bias = { role = "left_out" } }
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
        let truth = Arc::new(scenario.true_errors().unwrap());
        let mut estimators: Vec<_> = scenario
            .estimator
            .iter()
            .map(|config| Budgeting {
                name: config.name().to_owned(),
                hearing: Hearing::new(config),
                ins: budgeted(config, &start, scenario.place.date, &truth).unwrap(),
                moments: Vec::new(),
            })
            .collect();
        run.fly(&plan, &plan.moments, &mut estimators).unwrap();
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
                assert!(difference < 1e-3, "{name}: {sum} is not {stated}");
            }
        }
    }
}
