//! What a flight leaves behind: its log and its two plots.

use std::fs::{self, File};
use std::io::Write as _;
use std::path::PathBuf;

use strapdown::uom::si::f64::Length;
use strapdown::uom::si::{length, velocity};
use strapdown::{
    Ecef, Geodetic, MeasurementReport, Micros, NavSolution, Position, SensorEvent, SensorSample, StartState, Vec3,
};
use strapdown_autopilot::PathSetpoint;

use super::error::{FlightError, Section};
use super::legs::PlannedLeg;
use crate::config::Output;
use crate::files::{FileError, Unfinished, io_error};
use crate::log::{ActuatorSettings, FlightTruth, LogError, LogItem, LogWriter};
use crate::plot::{GroundTrack, TimePlot};

/// The least time between two points of a line in the plots. A multirotor flies 1 m in it, and an aircraft 5 m.
const PLOT_SPACING: Micros = Micros(200_000);

// The lines from above, and those of the panel for the height. The last one is on top. The airspeed has only the first,
// so that the truth has the same colour everywhere.
const TRUTH: usize = 0;
const LEGS: usize = 1;
const ESTIMATE: usize = 2;

// The panels of the plot over time.
const HEIGHT: usize = 0;
const AIRSPEED: usize = 1;

/// What is true after one step of the autopilot, and what the autopilot made of it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Moment {
    pub(super) truth: FlightTruth,
    /// The true height above the ellipsoid.
    pub(super) height: Length,
    pub(super) solution: NavSolution,
    pub(super) actuators: ActuatorSettings,
    /// Which leg the vehicle is on, counted from 1.
    pub(super) leg: usize,
    pub(super) setpoint: Option<PathSetpoint>,
}

/// Collects the log and the plots of a flight, in files with temporary names.
///
/// The log holds the events that the estimator was given, in their order, so a replay of it gives the same solutions and
/// reports, bit for bit. **That holds only as long as the estimator was given nothing else.** Over a hole in the IMU data,
/// the autopilot makes up samples, or tells the estimator of a gap, and the log has neither. The simulator loses no sample,
/// and a flight ends with an error if the autopilot says that one was missing.
pub(super) struct Recorder {
    log: LogWriter,
    // The open files come before the unfinished ones, so that they are closed before those are removed.
    plot_files: [File; 2],
    unfinished_log: Unfinished,
    unfinished_plots: [Unfinished; 2],
    /// Where the log goes if the flight ends badly.
    failed_log: PathBuf,
    track: GroundTrack,
    over_time: TimePlot,
    /// What the log calls the estimator.
    name: String,
    solution_interval: Micros,
    /// The time of the last solution in the log.
    written: Option<Micros>,
    /// The last moment, if the log doesn't have it.
    unwritten: Option<Moment>,
}

impl Recorder {
    /// Makes the files in the folder of `output`, and the folder if there is none. `name` is what the output calls the
    /// estimator.
    pub(super) fn create(output: &Output, name: &str) -> Result<Self, FlightError> {
        let solution_interval = output
            .solution_interval()
            .ok_or_else(|| Section::new("[output]").refuse("solution_interval_s: it must be zero or more seconds"))?;
        let folder = &output.folder;
        fs::create_dir_all(folder).map_err(io_error(folder))?;
        let failed_log = folder.join("failed-flight.mcap");
        if failed_log.is_dir() {
            return Err(FileError::NotAFile { path: failed_log }.into());
        }
        let (unfinished_log, log_file) = Unfinished::create(&folder.join("flight.mcap"))?;
        let (track, track_file) = Unfinished::create(&folder.join("track.svg"))?;
        let (over_time, over_time_file) = Unfinished::create(&folder.join("height-airspeed.svg"))?;
        let names = ["truth", "legs", name];
        Ok(Self {
            log: LogWriter::start(unfinished_log.path(), log_file)?,
            plot_files: [track_file, over_time_file],
            unfinished_log,
            unfinished_plots: [track, over_time],
            failed_log,
            track: GroundTrack::new(names.into_iter(), PLOT_SPACING),
            over_time: TimePlot::new("Height and airspeed")
                .with_panel("Height above the ellipsoid (m)", &names, PLOT_SPACING)
                .with_panel("Airspeed (m/s)", &["truth"], PLOT_SPACING),
            name: name.to_owned(),
            solution_interval,
            written: None,
            unwritten: None,
        })
    }

    /// Records the `start` of the estimator, the true one, and the way that the legs take from there.
    pub(super) fn start(
        &mut self,
        start: &StartState,
        truth: &Vec3<Ecef, Position>,
        legs: &[PlannedLeg],
    ) -> Result<(), LogError> {
        self.track.start_run(truth);
        for leg in legs {
            self.track.add_line(LEGS, &leg.outline);
        }
        self.log.write(&LogItem::Start(*start))
    }

    /// Records what the estimator was given, and what it said to it.
    pub(super) fn add_events(&mut self, events: &[SensorEvent], reports: &[MeasurementReport]) -> Result<(), LogError> {
        for event in events {
            if let SensorSample::Gnss(fix) = &event.sample {
                self.track.add_fix(event.measured_at, &fix.position);
            }
            self.log.write(&LogItem::Event(*event))?;
        }
        for report in reports {
            let (name, report) = (self.name.clone(), *report);
            self.log.write(&LogItem::Report { name, report })?;
        }
        Ok(())
    }

    /// Records `moment` in the plots, and in the log if it is time for another solution, as in a replay.
    pub(super) fn add_moment(&mut self, moment: &Moment) -> Result<(), LogError> {
        self.plot(moment);
        let since_written = self.written.and_then(|written| moment.solution.time.since(written));
        if since_written.is_none_or(|elapsed| elapsed >= self.solution_interval) {
            self.write(moment)
        } else {
            self.unwritten = Some(*moment);
            Ok(())
        }
    }

    fn plot(&mut self, moment: &Moment) {
        let Moment { truth, solution, .. } = moment;
        let time = truth.time;
        self.track.add_solution(TRUTH, time, &truth.state.position);
        self.track.add_solution(ESTIMATE, time, &solution.position);

        let meters = |height: Length| height.get::<length::meter>();
        if let Some(setpoint) = &moment.setpoint {
            self.over_time.add(HEIGHT, LEGS, time, meters(setpoint.closest.height));
        }
        self.over_time.add(HEIGHT, TRUTH, time, meters(moment.height));
        if let Ok(place) = Geodetic::from_ecef(&solution.position) {
            self.over_time.add(HEIGHT, ESTIMATE, time, meters(place.height()));
        }
        let airspeed = truth.airspeed.get::<velocity::meter_per_second>();
        self.over_time.add(AIRSPEED, TRUTH, time, airspeed);
    }

    /// Writes `moment` to the log: the solution, the truth, the actuators and what the path asked for.
    fn write(&mut self, moment: &Moment) -> Result<(), LogError> {
        self.unwritten = None;
        self.written = Some(moment.solution.time);
        let time = moment.truth.time;
        let (name, solution) = (self.name.clone(), moment.solution);
        self.log.write(&LogItem::Solution { name, solution })?;
        self.log.write(&LogItem::Truth(moment.truth))?;
        self.log.write(&LogItem::Actuators {
            time,
            settings: moment.actuators,
        })?;
        moment.setpoint.map_or(Ok(()), |setpoint| {
            self.log.write(&LogItem::Path {
                time,
                leg: moment.leg,
                setpoint,
            })
        })
    }

    /// Writes the last moment and the plots, and gives all three files their names.
    pub(super) fn finish(mut self) -> Result<(), FlightError> {
        if let Some(moment) = self.unwritten {
            self.write(&moment)?;
        }
        self.log.finish()?;
        let plots = [self.track.svg(), self.over_time.svg()];
        for ((plot, mut file), unfinished) in plots.iter().zip(self.plot_files).zip(&self.unfinished_plots) {
            file.write_all(plot.as_bytes()).map_err(io_error(unfinished.path()))?;
        }
        // None has the name of a folder, so the second and the third are as good as sure to follow the first.
        self.unfinished_log.put_in_place()?;
        for plot in self.unfinished_plots {
            plot.put_in_place()?;
        }
        Ok(())
    }

    /// Writes the last moment, and keeps the log under a name that says that the flight failed. Files of older flights that
    /// came to their end stay as they are. Returns where the log is.
    pub(super) fn keep_failed_log(mut self) -> Result<PathBuf, FlightError> {
        if let Some(moment) = self.unwritten {
            // The log may refuse it, and that is why the flight ended.
            self.write(&moment).ok();
        }
        self.log.finish()?;
        self.unfinished_log.put_at(&self.failed_log)?;
        Ok(self.failed_log)
    }
}
