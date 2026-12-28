//! Making a whole log of one that was cut short.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use mcap::McapError;
use strapdown::Micros;

use super::{LogError, LogItem, LogReader, LogWriter};
use crate::files::{FileError, Unfinished};

/// What was saved of a log that was cut short.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Repaired {
    /// The new log.
    pub path: PathBuf,
    /// How many items it has.
    pub items: u64,
    /// How many runs it has.
    pub runs: u64,
    /// The latest time at which a sensor event was available. `None` if it has no event.
    pub until: Option<Micros>,
}

impl fmt::Display for Repaired {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "log: {}", self.path.display())?;
        writeln!(f, "items: {}", self.items)?;
        write!(f, "runs: {}", self.runs)?;
        self.until
            .map_or(Ok(()), |until| write!(f, "\nlast event: {:.3} s", until.as_seconds()))
    }
}

/// Why a log couldn't be repaired.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RepairError {
    /// The log couldn't be read, it is damaged and not only cut short, or the new one couldn't be written.
    #[error(transparent)]
    Log(#[from] LogError),
    /// Something went wrong with the new file.
    #[error(transparent)]
    File(#[from] FileError),
    /// The log has its end.
    #[error("{}: this log wasn't cut short, so there is nothing to repair", path.display())]
    Whole {
        /// The log.
        path: PathBuf,
    },
    /// The new log would take the place of the old one, which is the only thing left of the recording.
    #[error("{}: the new log has to be another file than the old one", path.display())]
    SameFile {
        /// The log.
        path: PathBuf,
    },
    /// Not a single run is left.
    #[error("{}: it was cut short so early that nothing of it can be used", path.display())]
    Nothing {
        /// The log.
        path: PathBuf,
    },
}

/// Copies what is left of the log at `cut` into a whole one at `output`, replacing any file there. The old one stays as it is.
///
/// If the log was only cut short, all chunks that were complete are there, so at most the last 65 KiB are lost: see [a log that
/// was cut short](super#a-log-that-was-cut-short). If it is damaged in the middle too, the new log has only the chunks that
/// could be read: damage inside a chunk is an error, but [damage between two chunks](super#a-damaged-log) can hide a whole one,
/// and without the end of the log nothing shows that.
///
/// # Errors
///
/// Returns a [`RepairError`], and leaves an older file at `output` as it was, if the log can't be read, is whole, or is
/// damaged in another way, if no run is left of it, or if the new one can't be written.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown_cli::log::{RepairError, repair};
///
/// let repaired = repair(Path::new("cut.mcap"), Path::new("drive.mcap"))?;
/// println!("{repaired}");
/// # Ok::<(), RepairError>(())
/// ```
pub fn repair(cut: &Path, output: &Path) -> Result<Repaired, RepairError> {
    let nothing = || RepairError::Nothing { path: cut.to_owned() };
    let mut reader = LogReader::open(cut).map_err(|error| if is_cut(&error) { nothing() } else { error.into() })?;
    if is_same_file(cut, output) {
        return Err(RepairError::SameFile { path: cut.to_owned() });
    }
    let (unfinished, file) = Unfinished::create(output)?;
    let mut writer = if reader.is_local() {
        LogWriter::start_local(unfinished.path(), file)?
    } else {
        LogWriter::start(unfinished.path(), file)?
    };
    let mut repaired = Repaired {
        path: output.to_owned(),
        items: 0,
        runs: 0,
        until: None,
    };
    let mut fix_offset = None;
    loop {
        let record = match reader.next() {
            Some(Ok(record)) => record,
            Some(Err(error)) if is_cut(&error) => break,
            Some(Err(error)) => return Err(error.into()),
            None => return Err(RepairError::Whole { path: cut.to_owned() }),
        };
        // It is in front of the first item.
        if fix_offset != reader.fix_offset {
            fix_offset = reader.fix_offset;
            fix_offset.map_or(Ok(()), |offset| writer.note_fix_offset(offset))?;
        }
        repaired.count(&record.item);
        writer.write(record.vehicle, &record.item)?;
    }
    if repaired.runs == 0 {
        return Err(nothing());
    }
    writer.finish()?;
    unfinished.put_in_place()?;
    Ok(repaired)
}

impl Repaired {
    fn count(&mut self, item: &LogItem) {
        self.items = self.items.saturating_add(1);
        match item {
            LogItem::Start(_) => self.runs = self.runs.saturating_add(1),
            LogItem::Event(event) => self.until = self.until.max(Some(event.available_at)),
            _ => {}
        }
    }
}

/// Whether the file ended too early.
const fn is_cut(error: &LogError) -> bool {
    matches!(
        error,
        LogError::Read {
            cause: McapError::UnexpectedEof,
            ..
        }
    )
}

fn is_same_file(cut: &Path, output: &Path) -> bool {
    let place = |path: &Path| fs::canonicalize(path).ok();
    place(output).is_some_and(|output| place(cut) == Some(output))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use strapdown::nalgebra::UnitQuaternion;
    use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
    use strapdown::{Micros, Rot, SensorEvent, SensorSample, StartBiases, StartSigmas, StartState, Vec3};
    use strapdown_physics::VehicleId;

    use super::repair;
    use crate::log::{LogError, LogItem, LogReader, LogWriter};

    fn gap(time: u64) -> LogItem {
        LogItem::Event(SensorEvent {
            measured_at: Micros(time),
            available_at: Micros(time),
            sample: SensorSample::ImuGap { until: Micros(time) },
        })
    }

    fn a_start() -> StartState {
        StartState {
            time: Micros(0),
            position: Vec3::from_si([6.4e6, 0.0, 0.0].into()),
            velocity: Vec3::from_si([0.0; 3].into()),
            attitude: Rot::from_raw(UnitQuaternion::identity()),
            biases: StartBiases::default(),
            sigmas: StartSigmas {
                position: Length::default(),
                velocity: Velocity::default(),
                tilt: Angle::default(),
                heading: Angle::default(),
                accel_bias: Acceleration::default(),
                gyro_bias: AngularVelocity::default(),
                baro_bias: Length::default(),
                mag_bias: MagneticFluxDensity::default(),
            },
        }
    }

    #[test]
    fn a_log_without_a_run_isnt_repaired() {
        let folder = std::env::temp_dir().join(format!("strapdown_repair_{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let (cut, output) = (folder.join("cut.mcap"), folder.join("whole.mcap"));
        let mut log = LogWriter::create(&cut).unwrap();
        for time in 0..2_000 {
            log.write(VehicleId(0), &gap(time)).unwrap();
        }
        log.finish().unwrap();
        let bytes = fs::read(&cut).unwrap();
        fs::write(&cut, bytes.split_at(100_000).0).unwrap();
        let error = repair(&cut, &output).unwrap_err().to_string();
        assert!(error.contains("so early that nothing"), "{error}");
        assert!(!output.exists());
        let error = LogReader::open(&cut).unwrap().find_map(Result::err);
        assert!(matches!(error, Some(LogError::Read { .. })), "{error:?}");
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn the_note_of_an_import_and_the_latest_time_are_kept() {
        let folder = std::env::temp_dir().join(format!("strapdown_repair_note_{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let (cut, output) = (folder.join("cut.mcap"), folder.join("whole.mcap"));
        let mut log = LogWriter::create(&cut).unwrap();
        log.note_fix_offset(-1_500).unwrap();
        log.write(VehicleId(0), &LogItem::Start(a_start())).unwrap();
        for time in [10, 30, 20] {
            log.write(VehicleId(0), &gap(time)).unwrap();
        }
        log.finish().unwrap();
        let bytes = fs::read(&cut).unwrap();
        fs::write(&cut, bytes.split_last().unwrap().1).unwrap();

        let repaired = repair(&cut, &output).unwrap();
        assert_eq!(
            (repaired.items, repaired.runs, repaired.until),
            (4, 1, Some(Micros(30)))
        );
        let mut reader = LogReader::open(&output).unwrap();
        assert_eq!(reader.by_ref().map(Result::unwrap).count(), 4);
        assert_eq!(reader.fix_offset, Some(-1_500));
        fs::remove_dir_all(folder).unwrap();
    }
}
