//! Whether an estimator is as wrong as it says, over many runs.

use std::fmt;

use strapdown::Micros;
use strapdown::estimate::consistency::chi_squared_bounds;

use super::nis::add_to;
use super::{Batch, Nees, RunResult, SensorNis};
use crate::table::table;

/// The degrees of freedom of each number in a [`Nees`].
const DEGREES_OF_FREEDOM: u32 = 3;
/// How often an estimator that is as wrong as it says is called something else: by its NEES, and by its NIS.
const FALSE_ALARM: f64 = 0.05;

/// Whether an estimator was as wrong as it said, over the runs that it finished.
///
/// The numbers are the normalised estimation error squared (NEES), which compares its errors with the uncertainty that it stated,
/// and the normalised innovation squared (NIS), which does the same with the distance of each measurement from what it expected.
/// Both are **per degree of freedom** and averages over the runs. An estimator that is as wrong as it says has 1. Above that, it is
/// too sure of itself, and below, it is more careful than it need be.
///
/// The bounds hold for a linear filter whose noises are new at each moment. That of an INS is nearly so. With many runs they are
/// narrow, so look at [how much](Finding::ratio) it is wrong too.
#[derive(Clone, Debug, PartialEq)]
pub struct Consistency {
    /// The average NEES at each moment. One that a run has no numbers for is left out.
    pub moments: Vec<MeanNees>,
    /// The least and the most that chance leaves. An estimator that is as wrong as it says has all of its NEES in here in
    /// 95 % of the cases.
    pub range: (f64, f64),
    /// The average NIS of each kind of measurement, and what chance leaves of it.
    pub sensors: Vec<MeanNis>,
}

/// The averages at one moment of the runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanNees {
    /// The time from the start.
    pub time: Micros,
    /// The averages, per degree of freedom.
    pub nees: Nees,
}

/// The average over all measurements of one kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanNis {
    /// The kind, as in [`SensorNis::name`].
    pub name: &'static str,
    /// How many measurements there were.
    pub count: u64,
    /// The average, per degree of freedom.
    pub nis: f64,
    /// The least and the most that chance leaves. An estimator that is as wrong as it says has the NIS of all kinds in their ranges
    /// in 95 % of the cases.
    pub range: (f64, f64),
}

/// What an estimator can be wrong about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subject {
    /// Its position.
    Position,
    /// Its velocity.
    Velocity,
    /// Its attitude.
    Attitude,
    /// The bias of its accelerometer.
    AccelBias,
    /// The bias of its gyroscope.
    GyroBias,
    /// What it expects of the measurements of this kind.
    Measurement(&'static str),
}

impl Subject {
    /// Its name, which for a measurement is that in a [log](crate::log).
    pub const fn name(self) -> &'static str {
        match self {
            Self::Position => "position",
            Self::Velocity => "velocity",
            Self::Attitude => "attitude",
            Self::AccelBias => "accelerometer bias",
            Self::GyroBias => "gyroscope bias",
            Self::Measurement(name) => name,
        }
    }
}

/// Something that an estimator isn't as wrong about as it says, and that chance doesn't explain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Finding {
    /// What it is about.
    pub subject: Subject,
    /// By how much the errors are larger than stated, as a ratio of standard deviations, where it is worst. Above 1, the estimator is
    /// too sure of itself. Below, it is not sure enough.
    pub ratio: f64,
    /// When that is. `None` for a measurement, whose number is for the whole run.
    pub worst_at: Option<Micros>,
    /// When it is first so.
    pub since: Option<Micros>,
}

impl Finding {
    /// Whether the errors are larger than stated.
    pub fn is_too_sure(&self) -> bool {
        // A NaN is no number to trust.
        self.ratio.is_nan() || self.ratio > 1.0
    }
}

/// How far a NEES or NIS is from 1, as far above as below. That of a NaN is the largest.
fn distance(number: f64) -> f64 {
    let distance = number.ln().abs();
    if distance.is_nan() { f64::INFINITY } else { distance }
}

const fn is_inside((least, most): (f64, f64), number: f64) -> bool {
    least <= number && number <= most
}

/// The parts of `nees` that are there.
fn parts(nees: &Nees) -> impl Iterator<Item = (Subject, f64)> + use<> {
    let parts = [
        (Subject::Position, Some(nees.position)),
        (Subject::Velocity, Some(nees.velocity)),
        (Subject::Attitude, Some(nees.attitude)),
        (Subject::AccelBias, nees.accel_bias),
        (Subject::GyroBias, nees.gyro_bias),
    ];
    parts
        .into_iter()
        .filter_map(|(subject, number)| Some((subject, number?)))
}

/// `number` with so many `digits` after the point, and a sign if it is not in `range`.
fn mark(range: (f64, f64), number: f64, digits: usize) -> String {
    let sign = if is_inside(range, number) {
        ' '
    } else if number < range.0 {
        '-'
    } else {
        '+'
    };
    format!("{number:.digits$} {sign}")
}

/// How far from 1 the ratio of a measurement has to be for a finding: less than this is nothing to act on.
const WORTH_SAYING: f64 = 0.1;

impl Consistency {
    /// Whether no NEES is beyond what chance explains. The NIS doesn't count here, because [an estimator that knows how wrong it is
    /// can have another one than 1](Self::of_measurements).
    pub fn is_consistent(&self) -> bool {
        self.of_states().is_empty()
    }

    /// The states whose errors aren't as large as the estimator says, from the one that is so earliest on.
    ///
    /// A state has one finding, with the ratio of its worst moment. So if an estimator is too sure of a state early and not
    /// sure enough later, the finding says only the one that is further from 1, from the first moment of either.
    pub fn of_states(&self) -> Vec<Finding> {
        let mut findings: Vec<Finding> = Vec::new();
        for moment in &self.moments {
            for (subject, number) in parts(&moment.nees).filter(|(_, number)| !is_inside(self.range, *number)) {
                let (ratio, at) = (number.sqrt(), Some(moment.time));
                match findings.iter_mut().find(|finding| finding.subject == subject) {
                    Some(finding) if distance(ratio) > distance(finding.ratio) => {
                        (finding.ratio, finding.worst_at) = (ratio, at);
                    }
                    Some(_) => {}
                    None => findings.push(Finding {
                        subject,
                        ratio,
                        worst_at: at,
                        since: at,
                    }),
                }
            }
        }
        findings
    }

    /// The measurements that aren't as far from what the estimator expected as it says.
    ///
    /// An estimator that knows how wrong it is can have these. One that is told of the [errors of a receiver that
    /// last](strapdown::LastingGnssError) expects the fixes to be off by that, but each is off by the same as the one before. So
    /// the NIS of its positions is far below 1.
    ///
    /// With many measurements, chance explains so little that a ratio of 1.02 is beyond it. Only a ratio that is off by
    /// more than a tenth is a finding. The range of chance is still with each [`MeanNis`].
    pub fn of_measurements(&self) -> Vec<Finding> {
        let is_wrong =
            |sensor: &&MeanNis| !is_inside(sensor.range, sensor.nis) && (sensor.nis.sqrt() - 1.0).abs() > WORTH_SAYING;
        let finding = |sensor: &MeanNis| Finding {
            subject: Subject::Measurement(sensor.name),
            ratio: sensor.nis.sqrt(),
            worst_at: None,
            since: None,
        };
        self.sensors.iter().filter(is_wrong).map(finding).collect()
    }

    /// Of `finished` runs with these `moments`. `None` if there is none.
    fn of(finished: &[&RunResult], moments: &[Micros]) -> Option<Self> {
        let runs = u32::try_from(finished.len()).ok()?;
        let moments: Vec<_> = moments
            .iter()
            .enumerate()
            .filter_map(|(moment, time)| {
                let nees = mean_nees(finished, moment)?;
                Some(MeanNees { time: *time, nees })
            })
            .collect();
        // Each number has its part of the false alarms, so that all of them together have no more.
        let numbers = moments.iter().map(|moment| parts(&moment.nees).count()).sum::<usize>();
        let range = bounds(
            u64::from(runs).saturating_mul(u64::from(DEGREES_OF_FREEDOM)),
            numbers.max(1),
        )?;
        Some(Self {
            moments,
            range,
            sensors: mean_nis(finished),
        })
    }
}

/// The averages of the runs at the moment with this index, or `None` if one lacks them.
fn mean_nees(finished: &[&RunResult], moment: usize) -> Option<Nees> {
    let nees: Vec<_> = finished.iter().map(|run| run.nees.get(moment)).collect::<Option<_>>()?;
    let degrees = nees.len() as f64 * f64::from(DEGREES_OF_FREEDOM);
    let mean = |part: fn(&Nees) -> f64| nees.iter().map(|nees| part(nees)).sum::<f64>() / degrees;
    let mean_if_known = |part: fn(&Nees) -> Option<f64>| {
        let sum = nees.iter().map(|nees| part(nees)).sum::<Option<f64>>()?;
        Some(sum / degrees)
    };
    Some(Nees {
        position: mean(|nees| nees.position),
        velocity: mean(|nees| nees.velocity),
        attitude: mean(|nees| nees.attitude),
        accel_bias: mean_if_known(|nees| nees.accel_bias),
        gyro_bias: mean_if_known(|nees| nees.gyro_bias),
    })
}

/// The averages of each kind of measurement in the runs.
fn mean_nis(finished: &[&RunResult]) -> Vec<MeanNis> {
    let mut sensors: Vec<SensorNis> = Vec::new();
    for one in finished.iter().flat_map(|run| &run.nis) {
        add_to(&mut sensors, *one);
    }
    let kinds = sensors.len();
    let mean = |sensor: &SensorNis| {
        Some(MeanNis {
            name: sensor.name,
            count: sensor.count,
            nis: sensor.sum / sensor.degrees_of_freedom as f64,
            range: bounds(sensor.degrees_of_freedom, kinds)?,
        })
    };
    sensors.iter().filter_map(mean).collect()
}

/// The least and the most that chance leaves of an average per degree of freedom over so many `degrees_of_freedom`, if it is one
/// of so many `numbers` that share the false alarms.
fn bounds(degrees_of_freedom: u64, numbers: usize) -> Option<(f64, f64)> {
    let probability = 1.0 - FALSE_ALARM / numbers as f64;
    // With more, the range is so narrow that it makes no difference.
    let samples = u32::try_from(degrees_of_freedom).unwrap_or(u32::MAX);
    chi_squared_bounds(samples, 1, probability).ok()
}

impl Batch {
    /// Whether the estimator with this `index` was as wrong as it said. `None` if it finished no run, or if there is none.
    pub fn consistency(&self, index: usize) -> Option<Consistency> {
        let finished: Vec<_> = self
            .of_estimator(index)
            .filter_map(|(_, result)| result.as_ref().ok())
            .collect();
        Consistency::of(&finished, &self.moments)
    }
}

impl fmt::Display for Finding {
    /// Prints a sentence.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.subject.name();
        let how = if self.is_too_sure() {
            "too sure"
        } else {
            "not sure enough"
        };
        let ratio = self.ratio;
        let (Some(since), Some(worst)) = (self.since, self.worst_at) else {
            return write!(
                f,
                "It is {how} of what it expects of {name}: the measurements are {ratio:.2} times as far off as it says."
            );
        };
        write!(
            f,
            "It is {how} of the {name} from {:.1} s on: at {:.1} s, the errors are {ratio:.2} times as large as it says.",
            since.as_seconds(),
            worst.as_seconds()
        )
    }
}

fn write_list(f: &mut fmt::Formatter<'_>, findings: &[Finding]) -> fmt::Result {
    findings.iter().try_for_each(|finding| writeln!(f, "- {finding}"))
}

impl fmt::Display for Consistency {
    /// Prints a table of the NEES and one of the NIS, each with what chance doesn't explain in it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_nees(f)?;
        let (least, most) = self.range;
        let not = if self.is_consistent() { "" } else { "not " };
        writeln!(
            f,
            "It is {not}as wrong as it says. Chance explains {least:.2} to {most:.2}."
        )?;
        write_list(f, &self.of_states())?;
        if self.sensors.is_empty() {
            return Ok(());
        }
        let rows: Vec<_> = self.sensors.iter().map(MeanNis::cells).collect();
        let headings = ["NIS of", "measurements", "average  ", "chance explains"];
        write!(f, "\n{}", table(headings, &rows))?;
        write_list(f, &self.of_measurements())
    }
}

impl MeanNis {
    fn cells(&self) -> [String; 4] {
        let (least, most) = self.range;
        [
            self.name.to_owned(),
            self.count.to_string(),
            // There are many measurements, so chance explains little.
            mark(self.range, self.nis, 3),
            format!("{least:.3} to {most:.3}"),
        ]
    }
}

impl Consistency {
    fn write_nees(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cell = |number: Option<f64>| number.map_or_else(|| "-  ".to_owned(), |number| mark(self.range, number, 2));
        let row = |MeanNees { time, nees }: &MeanNees| {
            [
                format!("{:.1}", time.as_seconds()),
                cell(Some(nees.position)),
                cell(Some(nees.velocity)),
                cell(Some(nees.attitude)),
                cell(nees.accel_bias),
                cell(nees.gyro_bias),
            ]
        };
        let rows: Vec<_> = self.moments.iter().map(row).collect();
        let headings = [
            "NEES at, s",
            "position  ",
            "velocity  ",
            "attitude  ",
            "accel. bias  ",
            "gyro bias  ",
        ];
        f.write_str(&table(headings, &rows))
    }
}
