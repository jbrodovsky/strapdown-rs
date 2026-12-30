//! How well the measurements of each sensor agree with an estimator in a run.

use strapdown::{MeasurementReport, Micros, Observer};

/// The normalised innovation squared (NIS) of all measurements of one kind in a run: the squares of their distances from what the
/// estimator expected, by the uncertainty that it stated of these.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensorNis {
    /// The kind, by its [name](Observer::name).
    pub name: &'static str,
    /// How many there were. **Rejected ones count too**: without them, a gate would make any estimator look consistent.
    pub count: u64,
    /// The sum of their NIS.
    pub sum: f64,
    /// The sum of their degrees of freedom, which an estimator that is as wrong as it says has as the sum too, on average.
    pub degrees_of_freedom: u64,
}

impl SensorNis {
    pub(super) const fn none(name: &'static str) -> Self {
        Self {
            name,
            count: 0,
            sum: 0.0,
            degrees_of_freedom: 0,
        }
    }

    /// Both together.
    pub(super) fn plus(self, other: &Self) -> Self {
        Self {
            name: self.name,
            count: self.count.saturating_add(other.count),
            sum: self.sum + other.sum,
            degrees_of_freedom: self.degrees_of_freedom.saturating_add(other.degrees_of_freedom),
        }
    }
}

/// The entry for `name` in `sensors`, at the end if it is new.
pub(super) fn add_to(sensors: &mut Vec<SensorNis>, one: SensorNis) {
    match sensors.iter_mut().find(|sensor| sensor.name == one.name) {
        Some(sensor) => *sensor = sensor.plus(&one),
        None => sensors.push(one),
    }
}

/// The NIS of each kind of measurement so far.
#[derive(Clone, Debug)]
pub(super) struct NisBySensor {
    /// What was measured before this, from the start of the run, doesn't count.
    from: Micros,
    sensors: Vec<SensorNis>,
}

impl NisBySensor {
    pub(super) const fn new(from: Micros) -> Self {
        Self {
            from,
            sensors: Vec::new(),
        }
    }

    /// Counts the measurement in `report`, if it has a NIS. The run began at `started`.
    pub(super) fn add(&mut self, started: Micros, report: &MeasurementReport) {
        let is_early = report.measured_at.since(started).is_none_or(|since| since < self.from);
        let Some(nis) = report.nis.filter(|_| !is_early) else {
            return;
        };
        let one = SensorNis {
            count: 1,
            sum: nis,
            degrees_of_freedom: u64::from(report.degrees_of_freedom),
            ..SensorNis::none(Observer::Measurement(report.kind).name())
        };
        add_to(&mut self.sensors, one);
    }

    pub(super) fn into_vec(self) -> Vec<SensorNis> {
        self.sensors
    }
}
