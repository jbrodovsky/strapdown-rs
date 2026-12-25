//! The log of one run.

use strapdown::uom::si::velocity;
use strapdown::{Estimator, Geodetic, LinearVelocity, MeasurementReport, Micros, Ned, Vec3};
use strapdown_physics::{BodyState, VehicleId};

use crate::log::{FlightTruth, LogError, LogItem, LogWriter, SolutionInterval};
use crate::scenario::Scenario;

/// The least time between two solutions of an estimator, and between two true states.
const LOGGED_EVERY: Micros = Micros(100_000);

/// The log of a run.
pub(super) struct RunLog {
    writer: LogWriter,
    /// The name of each estimator, and when it wrote last.
    estimators: Vec<(String, SolutionInterval)>,
    /// When the truth was written last.
    truth_at: Option<Micros>,
    /// The mean wind, in m/s.
    wind: Vec3<Ned, LinearVelocity>,
}

impl RunLog {
    pub(super) fn new(writer: LogWriter, scenario: &Scenario) -> Self {
        let [north, east, down] = scenario.weather.map_or([0.0; 3], |weather| weather.wind_ned_m_s);
        let named = |name: &str| (name.to_owned(), SolutionInterval::new(LOGGED_EVERY));
        Self {
            writer,
            estimators: scenario.estimator.iter().map(|one| named(one.name())).collect(),
            truth_at: None,
            wind: Vec3::north_east_down::<velocity::meter_per_second>(north, east, down),
        }
    }

    pub(super) fn finish(self) -> Result<(), LogError> {
        self.writer.finish()
    }

    pub(super) fn write(&mut self, item: &LogItem) -> Result<(), LogError> {
        self.writer.write(VehicleId::default(), item)
    }

    pub(super) fn write_reports(&mut self, index: usize, reports: Vec<MeasurementReport>) -> Result<(), LogError> {
        let Some((name, _)) = self.estimators.get(index) else {
            return Ok(());
        };
        let name = name.clone();
        for report in reports {
            let name = name.clone();
            self.write(&LogItem::Report { name, report })?;
        }
        Ok(())
    }

    pub(super) fn write_solution(&mut self, index: usize, estimator: &dyn Estimator) -> Result<(), LogError> {
        let solution = estimator.solution();
        let Some((name, interval)) = self.estimators.get_mut(index) else {
            return Ok(());
        };
        if !interval.is_due(&solution) {
            return Ok(());
        }
        let name = name.clone();
        self.write(&LogItem::Solution { name, solution })
    }

    /// Writes the solution at the end of the run, unless the log has it.
    pub(super) fn write_last_solution(&mut self, index: usize, estimator: &dyn Estimator) -> Result<(), LogError> {
        let solution = estimator.solution();
        match self.estimators.get(index) {
            Some((name, interval)) if interval.lacks(&solution) => {
                let name = name.clone();
                self.write(&LogItem::Solution { name, solution })
            }
            _ => Ok(()),
        }
    }

    pub(super) fn write_truth(&mut self, time: Micros, state: BodyState) -> Result<(), LogError> {
        let since = self.truth_at.and_then(|written| time.since(written));
        if since.is_some_and(|since| since < LOGGED_EVERY) {
            return Ok(());
        }
        self.write_last_truth(time, state)
    }

    /// Writes the `state` of the vehicle at `time`, unless the log has it.
    pub(super) fn write_last_truth(&mut self, time: Micros, state: BodyState) -> Result<(), LogError> {
        if self.truth_at == Some(time) {
            return Ok(());
        }
        self.truth_at = Some(time);
        // Within 50 km of the Earth's centre, there is neither wind nor air.
        let Ok(place) = Geodetic::from_ecef(&state.position) else {
            return Ok(());
        };
        let airspeed = (state.velocity - place.ned_to_ecef() * self.wind).norm();
        self.write(&LogItem::Truth(FlightTruth { time, state, airspeed }))
    }
}
