//! What a scenario's measurements say about each state of its estimators, and which part of the way shows it.

use std::fmt;

use serde::Serialize;
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::{angular_velocity, time};
use strapdown::{Micros, NavError, SensorEvent, StartState, StateBlock, StateRow};
use strapdown_physics::Trajectory;

use super::flight::Plan;
use super::motion::Motion;
use super::perfect::{Hearing, Listener, PerfectRun, refuse_errors, setting, with_a_large_stack};
use super::{SimulationError, motion};
use crate::config::{Date, EstimatorConfig};
use crate::replay::{Observed, ObservingIns, observing};
use crate::scenario::Scenario;
use crate::table::table;

/// The measurements are looked at so often in seconds, or a [`MOST_STEPS`]th of the run if that is longer.
pub(super) const STEP_S: f64 = 1.0;
/// The most looks in a run, because each of them costs as much as many steps of the filter.
pub(super) const MOST_STEPS: f64 = 300.0;

/// A state counts as shown if less than this part of its uncertainty is left.
const SHOWN: f64 = 0.5;
/// A state has a part in a mixture if its share is at least this.
const LEAST_SHARE: f64 = 0.1;

/// Slower than this a vehicle stands, in m/s.
const STANDS: f64 = 0.05;
/// Faster than this its heading turns, in degrees per second.
const TURNS: f64 = 0.2;
/// With more than this its speed changes, in m/s^2.
const CHANGES_SPEED: f64 = 0.05;

/// What the measurements of a scenario say about the states of an estimator. [`Display`](fmt::Display) prints it as a table.
///
/// It is about the states at the start of the run. The measurements are taken together, as if the vehicle's motion had no other uncertainty than
/// that of these states. So it is a bound: no filter learns more than that.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ObservabilityReport {
    /// What the scenario calls the estimator.
    pub name: String,
    /// The times at which the measurements up to then were looked at, in seconds from the start.
    pub times_s: Vec<f64>,
    /// The parts of the way.
    pub parts_of_the_way: Vec<PartOfTheWay>,
    /// The states, in the order of the filter.
    pub states: Vec<ObservedState>,
    /// What isn't shown at the end of the run: mixtures of states that the measurements can't tell apart. The first one is shown the least.
    pub not_shown: Vec<Mixture>,
}

/// A part of the way in which the vehicle does the same all the time.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PartOfTheWay {
    /// When it begins, in seconds.
    pub from_s: f64,
    /// When it ends.
    pub to_s: f64,
    /// What the vehicle does, such as `turning and braking`.
    pub doing: String,
}

impl fmt::Display for PartOfTheWay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}, {:.0} to {:.0} s", self.doing, self.from_s, self.to_s)
    }
}

/// How well a state is shown.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ObservedState {
    /// The block that it is a part of, such as `accelerometer calibration`.
    pub block: &'static str,
    /// Which part, such as `down by down`.
    pub component: &'static str,
    /// The unit of the deviation: `m`, `m/s`, `deg`, `m/s^2`, `deg/s`, `uT` or `%`.
    pub unit: &'static str,
    /// The deviation at the start that the estimator is told.
    pub at_the_start: f64,
    /// Which part of it is left if all measurements up to each of the times are used, from 0 to 1.
    pub left: Vec<f64>,
    /// Which of the parts of the way showed the most of it. `None` if it isn't [shown](Self::is_shown).
    pub shown_by: Option<PartOfTheWay>,
}

impl ObservedState {
    /// The block and the part of it, for a table.
    pub fn name(&self) -> String {
        format!("{} {}", self.block, self.component)
    }

    /// Which part of the uncertainty is left at the end of the run.
    pub fn left_at_the_end(&self) -> f64 {
        self.left.last().copied().unwrap_or(1.0)
    }

    /// Whether the run takes away more than half of the uncertainty.
    pub fn is_shown(&self) -> bool {
        self.left_at_the_end() < SHOWN
    }

    fn cells(&self) -> [String; 5] {
        let left = self.left_at_the_end();
        [
            self.name(),
            format!("{} {}", three_digits(self.at_the_start), self.unit),
            format!("{} {}", three_digits(self.at_the_start * left), self.unit),
            three_digits(left.recip()),
            self.shown_by
                .as_ref()
                .map_or_else(|| "not shown".to_owned(), PartOfTheWay::to_string),
        ]
    }
}

/// States whose errors look alike to the measurements.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Mixture {
    /// Which part of the uncertainty along it is left at the end of the run, from 0 to 1.
    pub left: f64,
    /// The names of the states, and how much each has in it. That with the most is first. Those with less than a tenth are left out.
    pub states: Vec<(String, f64)>,
}

impl Mixture {
    /// Whether it is only one state, about which there is next to nothing.
    const fn is_one_unseen_state(&self) -> bool {
        self.states.len() == 1 && self.left > 0.995
    }
}

impl fmt::Display for Mixture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<_> = self.states.iter().map(|(name, _)| name.as_str()).collect();
        write!(f, "{}: {:.0} % is left", names.join(" with "), 100.0 * self.left)
    }
}

/// `number` with about three digits that count.
fn three_digits(number: f64) -> String {
    let digits = match number.abs() {
        size if size >= 99.95 => 0,
        size if size >= 9.995 => 1,
        size if size >= 0.9995 => 2,
        size if size >= 0.099_95 => 3,
        size if size >= 0.009_995 => 4,
        size if size > 0.0 => 5,
        _ => 0,
    };
    format!("{number:.digits$}")
}

impl fmt::Display for ObservabilityReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}: what the measurements show of each state\n", self.name)?;
        let rows: Vec<_> = self.states.iter().map(ObservedState::cells).collect();
        let headings = ["state", "at the start", "is left", "times better", "shown the most by"];
        write!(f, "{}", table(headings, &rows))?;
        if self.not_shown.is_empty() {
            return Ok(());
        }
        writeln!(f, "\nWhat the measurements don't show, or can't tell apart:\n")?;
        let (alone, mixed): (Vec<_>, Vec<_>) = self.not_shown.iter().partition(|mixture| mixture.is_one_unseen_state());
        if !alone.is_empty() {
            let states = alone.iter().flat_map(|mixture| &mixture.states);
            let names: Vec<_> = states.map(|(name, _)| name.as_str()).collect();
            writeln!(f, "- nothing at all of: {}", names.join(", "))?;
        }
        mixed.iter().try_for_each(|mixture| writeln!(f, "- {mixture}"))
    }
}

/// Says which states of each estimator of `scenario` its measurements show, how well, and which part of the way does it.
///
/// Like an [`error_budget`](super::error_budget), it needs only one run without errors.
///
/// # Errors
///
/// Returns a [`SimulationError`] if the scenario can't be used, if something has to command its vehicle, if an estimator isn't an EKF,
/// or if the scenario has a fault other than an outage.
///
/// # Examples
///
/// On a straight way at the same speed, nothing shows the heading:
///
/// ```
/// use strapdown_cli::scenario::Scenario;
/// use strapdown_cli::simulation::observability;
///
/// let straight_on = r#"
///     runs = { count = 1, duration_s = 30.0 }
///     vehicle = { kind = "legs", speed_m_s = 20.0, legs = [{ for_s = 30.0 }] }
///     sensors = { imu = "bmi088", gnss = {} }
///     estimator = [{ kind = "ekf", imu = "bmi088" }]
/// "#;
/// let shows_the_heading = |scenario: &str| -> Result<bool, Box<dyn std::error::Error>> {
///     let reports = observability(&Scenario::from_toml(scenario)?)?;
///     let heading = reports[0].states.iter().find(|state| state.name() == "attitude down");
///     Ok(heading.ok_or("no heading")?.is_shown())
/// };
/// assert!(!shows_the_heading(straight_on)?);
/// assert!(shows_the_heading(&straight_on.replace("for_s = 30.0", "for_s = 30.0, turn_deg = 90.0"))?);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn observability(scenario: &Scenario) -> Result<Vec<ObservabilityReport>, SimulationError> {
    with_a_large_stack(|| observe(scenario))
}

fn observe(scenario: &Scenario) -> Result<Vec<ObservabilityReport>, SimulationError> {
    let seed = scenario.runs.first_seed;
    let plan = Plan::new(scenario, seed)?;
    refuse_errors(
        scenario,
        "only an outage changes which states the measurements show, so leave the others out",
    )?;
    let motion = motion(scenario, seed)?;
    let times = looks(&plan);
    let steps = what_it_does(&motion, &times);
    let no_start = |cause| SimulationError::Start { seed, cause };
    let run = PerfectRun::new(scenario, motion).map_err(no_start)?;
    let start = run.start(scenario).map_err(no_start)?;
    let mut estimators = Vec::new();
    for config in &scenario.estimator {
        estimators.push(Watched::new(config, &start, scenario.place.date).map_err(|cause| setting(config, cause))?);
    }
    run.fly(&plan, &times, &mut estimators).map_err(no_start)?;
    let report = |estimator: Watched| estimator.report(&times, &steps);
    Ok(estimators.into_iter().filter_map(report).collect())
}

/// When to look at the measurements: every so often, and at the end. The run goes from one end of an interval of the IMU to the
/// next, so each look is at one, or it would see what came after it.
fn looks(plan: &Plan<'_>) -> Vec<Micros> {
    let end = plan.moments.last().copied().unwrap_or_default();
    let step = Micros::from_seconds((end.as_seconds() / MOST_STEPS).max(STEP_S)).unwrap_or(end);
    let mut times: Vec<_> = (1_u64..)
        .map_while(|index| step.0.checked_mul(index)?.checked_next_multiple_of(plan.imu_interval.0))
        .map(Micros)
        .take_while(|time| *time < end)
        .collect();
    times.push(end);
    // With an interval of more than a second, several looks come to the same end.
    times.dedup();
    times
}

/// What a vehicle does between two looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Doing {
    Standing,
    Moving { turns: bool, speed: Speed },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Speed {
    Stays,
    Rises,
    Falls,
}

impl Doing {
    const fn name(self) -> &'static str {
        match self {
            Self::Standing => "standing",
            Self::Moving { turns, speed } => match (turns, speed) {
                (false, Speed::Stays) => "straight on",
                (false, Speed::Rises) => "speeding up",
                (false, Speed::Falls) => "braking",
                (true, Speed::Stays) => "turning",
                (true, Speed::Rises) => "turning and speeding up",
                (true, Speed::Falls) => "turning and braking",
            },
        }
    }

    /// The most that `motion` does at a few times from one to the other.
    fn between(motion: &Motion, from: Micros, to: Micros) -> Self {
        const LOOKS: u32 = 10;
        let (mut fastest, mut turn, mut change) = (0.0_f64, 0.0_f64, 0.0_f64);
        for index in 0..=LOOKS {
            let part = f64::from(index) / f64::from(LOOKS);
            let seconds = from.as_seconds() + part * (to.as_seconds() - from.as_seconds());
            let now = motion.at(Time::new::<time::second>(seconds));
            let (velocity, acceleration) = (now.velocity.si(), now.acceleration.si());
            let speed = velocity.norm();
            let faster = if speed > 0.0 {
                velocity.dot(acceleration) / speed
            } else {
                0.0
            };
            fastest = fastest.max(speed);
            if faster.abs() > change.abs() {
                change = faster;
            }
            let rate = now.attitude_rate.heading.get::<angular_velocity::degree_per_second>();
            turn = turn.max(rate.abs());
        }
        let turns = turn > TURNS;
        if fastest < STANDS && !turns {
            return Self::Standing;
        }
        let speed = if change > CHANGES_SPEED {
            Speed::Rises
        } else if change < -CHANGES_SPEED {
            Speed::Falls
        } else {
            Speed::Stays
        };
        Self::Moving { turns, speed }
    }
}

/// The parts of the way, each with the number of the looks at its end.
fn what_it_does(motion: &Motion, times: &[Micros]) -> Vec<(PartOfTheWay, usize)> {
    parts_of_the_way(Micros(0), times, |from, to| Doing::between(motion, from, to))
}

/// The parts of a way that begins at `from`, each with the number of the looks at its end, by what the vehicle is `doing` from one of the `times`
/// to the next.
pub(super) fn parts_of_the_way(
    mut from: Micros,
    times: &[Micros],
    doing: impl Fn(Micros, Micros) -> Doing,
) -> Vec<(PartOfTheWay, usize)> {
    let mut parts: Vec<(PartOfTheWay, usize)> = Vec::new();
    for (index, to) in times.iter().enumerate() {
        let doing = doing(from, *to).name();
        let looks = index.saturating_add(1);
        match parts.last_mut() {
            Some((part, end)) if part.doing == doing => {
                part.to_s = to.as_seconds();
                *end = looks;
            }
            _ => parts.push((
                PartOfTheWay {
                    from_s: from.as_seconds(),
                    to_s: to.as_seconds(),
                    doing: doing.to_owned(),
                },
                looks,
            )),
        }
        from = *to;
    }
    parts
}

/// An estimator in the run.
pub(super) struct Watched {
    name: String,
    hearing: Hearing,
    ins: Box<dyn ObservingIns>,
    looks: Vec<Observed>,
}

impl Listener for Watched {
    fn hear(&mut self, event: &SensorEvent) -> Result<(), NavError> {
        self.hearing
            .given(event)
            .map_or(Ok(()), |event| self.ins.handle(&event, &mut |_| {}))
    }

    fn note(&mut self, _moment: Micros) -> Result<(), NavError> {
        self.looks.push(self.ins.observed()?);
        Ok(())
    }
}

impl Watched {
    /// The estimator that `config` asks for at `start`.
    pub(super) fn new(config: &EstimatorConfig, start: &StartState, date: Option<Date>) -> Result<Self, NavError> {
        Ok(Self {
            name: config.name().to_owned(),
            hearing: Hearing::new(config),
            ins: observing(config, start, date)?,
            looks: Vec::new(),
        })
    }

    /// `None` if there was no look.
    pub(super) fn report(self, times: &[Micros], parts: &[(PartOfTheWay, usize)]) -> Option<ObservabilityReport> {
        let end = self.looks.last()?;
        let states: Vec<_> = end
            .states
            .iter()
            .enumerate()
            .filter_map(|(number, state)| observed_state(number, *state, &self.looks, parts))
            .collect();
        let mixture = |shares: &[f64]| {
            let mut found: Vec<_> = states
                .iter()
                .zip(shares)
                .filter(|(_, share)| **share >= LEAST_SHARE)
                .map(|(state, share)| (state.name(), *share))
                .collect();
            found.sort_by(|(_, one), (_, other)| other.total_cmp(one));
            found
        };
        let not_shown = end.directions.iter().filter(|direction| direction.left >= SHOWN);
        let not_shown = not_shown.map(|direction| Mixture {
            left: direction.left,
            states: mixture(&direction.shares),
        });
        Some(ObservabilityReport {
            name: self.name,
            times_s: times.iter().map(|time| time.as_seconds()).collect(),
            parts_of_the_way: parts.iter().map(|(part, _)| part.clone()).collect(),
            not_shown: not_shown.collect(),
            states,
        })
    }
}

/// How well `looks` show a state, which has this `number` in them, and which of the `parts` did the most for it.
fn observed_state(
    number: usize,
    state: StateRow,
    looks: &[Observed],
    parts: &[(PartOfTheWay, usize)],
) -> Option<ObservedState> {
    let before = *looks.first()?.before.get(number)?;
    let left_after = |look: &Observed| {
        let after = look.after.get(number).copied().unwrap_or(before);
        if before > 0.0 { after / before } else { 1.0 }
    };
    let left: Vec<_> = looks.iter().map(left_after).collect();
    let (scale, unit) = for_people(state.unit);
    let mut observed = ObservedState {
        block: state.block.name(),
        component: component(state),
        unit,
        at_the_start: before * scale,
        left,
        shown_by: None,
    };
    if observed.is_shown() {
        observed.shown_by = most_from(&observed.left, parts).cloned();
    }
    Some(observed)
}

/// The part of the way that divides what is `left` by the most.
fn most_from<'a>(left: &[f64], parts: &'a [(PartOfTheWay, usize)]) -> Option<&'a PartOfTheWay> {
    let mut before = 1.0;
    let mut best: Option<(&PartOfTheWay, f64)> = None;
    for (part, end) in parts {
        let after = left.get(end.checked_sub(1)?).copied()?;
        let gain = before / after;
        if best.is_none_or(|(_, most)| gain > most) {
            best = Some((part, gain));
        }
        before = after;
    }
    best.map(|(part, _)| part)
}

/// The first three blocks are along these axes here, and not along those of the Earth.
fn component(state: StateRow) -> &'static str {
    let is_turned = matches!(
        state.block,
        StateBlock::Position | StateBlock::Velocity | StateBlock::Attitude
    );
    match (is_turned, state.component) {
        (true, "x") => "north",
        (true, "y") => "east",
        (true, "z") => "down",
        (_, component) => component,
    }
}

/// The unit that a person reads more easily than this one, and how many of it make up one.
fn for_people(unit: &'static str) -> (f64, &'static str) {
    match unit {
        "rad" => (1_f64.to_degrees(), "deg"),
        "rad/s" => (1_f64.to_degrees(), "deg/s"),
        "T" => (1e6, "uT"),
        "" => (100.0, "%"),
        unit => (1.0, unit),
    }
}
