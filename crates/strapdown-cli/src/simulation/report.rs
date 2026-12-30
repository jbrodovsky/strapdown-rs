//! What many runs say together, for a program.

use serde::Serialize;

use super::summary::{ERRORS, OverRuns};
use super::{Batch, Consistency, ErrorsAt, Finding, MeanNees, MeanNis, Percentiles};

/// A [`Batch`] for a JSON file: what its tables say, for each estimator. An error that isn't finite, because the run failed, is
/// `null`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BatchReport {
    /// How many runs there are.
    pub runs: usize,
    /// The seed of the first run.
    pub first_seed: Option<u64>,
    /// How long each run is.
    pub duration_s: f64,
    /// The estimators, in the order of the scenario.
    pub estimators: Vec<EstimatorReport>,
}

/// How an estimator did.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EstimatorReport {
    /// Its name in the scenario.
    pub name: String,
    /// The runs that it didn't finish.
    pub failures: Vec<FailureReport>,
    /// The errors of a whole run, over the runs.
    pub errors: Vec<ErrorReport>,
    /// The errors at each moment, over the runs.
    pub errors_over_time: Vec<ErrorsAtReport>,
    /// Whether it was as wrong as it said. `None` if it finished no run.
    pub consistency: Option<ConsistencyReport>,
}

/// A run that an estimator didn't finish.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FailureReport {
    /// The seed of the run.
    pub seed: u64,
    /// When it happened.
    pub time_s: f64,
    /// What it was.
    pub cause: String,
}

/// An error of a whole run.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ErrorReport {
    /// What it is of, and its unit.
    pub error: &'static str,
    /// How it is spread over the runs.
    #[serde(flatten)]
    pub percentiles: Percentiles,
    /// The largest.
    pub largest: f64,
    /// The seed of the run that has it.
    pub seed_of_largest: u64,
}

/// The errors at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ErrorsAtReport {
    /// The time from the start.
    pub time_s: f64,
    /// Of the position.
    pub position_m: Percentiles,
    /// Of the velocity.
    pub velocity_m_s: Percentiles,
    /// Of the attitude.
    pub attitude_deg: Percentiles,
}

/// Whether an estimator was as wrong as it said. All of the numbers are per degree of freedom, and 1 is right.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ConsistencyReport {
    /// Whether chance explains every NEES.
    pub is_consistent: bool,
    /// The least and the most that chance leaves of a NEES.
    pub nees_range: [f64; 2],
    /// The NEES at each moment.
    pub nees: Vec<NeesReport>,
    /// The NIS of each kind of measurement.
    pub nis: Vec<NisReport>,
    /// What chance doesn't explain: first of the states, and then of the measurements.
    pub findings: Vec<FindingReport>,
}

/// The NEES at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct NeesReport {
    /// The time from the start.
    pub time_s: f64,
    /// Of the position.
    pub position: f64,
    /// Of the velocity.
    pub velocity: f64,
    /// Of the attitude.
    pub attitude: f64,
    /// Of the accelerometer's bias, if the true one is known.
    pub accel_bias: Option<f64>,
    /// Of the gyroscope's bias, if the true one is known.
    pub gyro_bias: Option<f64>,
}

/// The NIS of a kind of measurement.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct NisReport {
    /// Its name in a log.
    pub name: &'static str,
    /// How many there were.
    pub measurements: u64,
    /// The average.
    pub nis: f64,
    /// The least and the most that chance leaves of it.
    pub range: [f64; 2],
}

/// Something that an estimator is too sure of, or not sure enough.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FindingReport {
    /// What: a group of states, or a kind of measurement.
    pub subject: &'static str,
    /// Whether it is too sure. Otherwise, it is not sure enough.
    pub is_too_sure: bool,
    /// How large the errors are in relation to what it says, where that is worst.
    pub ratio: f64,
    /// When it is first so. `None` for a measurement.
    pub since_s: Option<f64>,
    /// When it is worst. `None` for a measurement.
    pub worst_at_s: Option<f64>,
    /// The sentence of the tables.
    pub text: String,
}

impl From<&Batch> for BatchReport {
    fn from(batch: &Batch) -> Self {
        let names = batch.estimators.iter().enumerate();
        Self {
            runs: batch.runs.len(),
            first_seed: batch.runs.first().map(|run| run.seed),
            duration_s: batch.duration.as_seconds(),
            estimators: names.map(|(index, name)| of_estimator(batch, index, name)).collect(),
        }
    }
}

fn of_estimator(batch: &Batch, index: usize, name: &str) -> EstimatorReport {
    let failures = batch.of_estimator(index).filter_map(|(seed, result)| {
        let failure = result.as_ref().err()?;
        Some(FailureReport {
            seed,
            time_s: failure.time.as_seconds(),
            cause: failure.cause.to_string(),
        })
    });
    let errors = ERRORS.iter().map(|(error, size)| {
        let OverRuns {
            percentiles,
            largest: (largest, seed_of_largest),
        } = batch.over_runs(index, *size);
        ErrorReport {
            error,
            percentiles,
            largest,
            seed_of_largest,
        }
    });
    EstimatorReport {
        name: name.to_owned(),
        failures: failures.collect(),
        errors: errors.collect(),
        errors_over_time: batch.errors_over_time(index).iter().map(ErrorsAtReport::from).collect(),
        consistency: batch.consistency(index).as_ref().map(ConsistencyReport::from),
    }
}

impl From<&ErrorsAt> for ErrorsAtReport {
    fn from(errors: &ErrorsAt) -> Self {
        Self {
            time_s: errors.time.as_seconds(),
            position_m: errors.position,
            velocity_m_s: errors.velocity,
            attitude_deg: errors.attitude,
        }
    }
}

impl From<&Consistency> for ConsistencyReport {
    fn from(consistency: &Consistency) -> Self {
        Self {
            is_consistent: consistency.is_consistent(),
            nees_range: consistency.range.into(),
            nees: consistency.moments.iter().map(NeesReport::from).collect(),
            nis: consistency.sensors.iter().map(NisReport::from).collect(),
            findings: (consistency.of_states().iter())
                .chain(&consistency.of_measurements())
                .map(FindingReport::from)
                .collect(),
        }
    }
}

impl From<&MeanNees> for NeesReport {
    fn from(moment: &MeanNees) -> Self {
        Self {
            time_s: moment.time.as_seconds(),
            position: moment.nees.position,
            velocity: moment.nees.velocity,
            attitude: moment.nees.attitude,
            accel_bias: moment.nees.accel_bias,
            gyro_bias: moment.nees.gyro_bias,
        }
    }
}

impl From<&MeanNis> for NisReport {
    fn from(sensor: &MeanNis) -> Self {
        Self {
            name: sensor.name,
            measurements: sensor.count,
            nis: sensor.nis,
            range: sensor.range.into(),
        }
    }
}

impl From<&Finding> for FindingReport {
    fn from(finding: &Finding) -> Self {
        let seconds = |time: strapdown::Micros| time.as_seconds();
        Self {
            subject: finding.subject.name(),
            is_too_sure: finding.is_too_sure(),
            ratio: finding.ratio,
            since_s: finding.since.map(seconds),
            worst_at_s: finding.worst_at.map(seconds),
            text: finding.to_string(),
        }
    }
}
