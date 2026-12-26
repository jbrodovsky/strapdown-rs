//! What a replay does to the fixes of a log before its estimators get them.

use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::uom::si::{length, velocity};
use strapdown::{GnssFix, Micros, NavError, SensorEvent, SensorSample, SensorSource, StartState};
use strapdown_physics::{AddedGnssErrors, Seed};

use super::ReplayError;
use crate::config::{CorruptFixes, WithholdFixes};
use crate::log::{LogItem, Segment};
use crate::scenario::lasting_errors;
use crate::score::{Withhold, Withholding};
use crate::simulation::faults::{self, Lasting};

/// The changes that a config asks for, as they go through a log.
///
/// Every pass over a log needs new ones, and must give them every event of it. Then a fix is changed in the same way
/// each time, whoever gets it.
pub(super) struct FixChanges {
    withhold: Option<Withhold>,
    corrupt: Option<Corruption>,
    /// When the present run began.
    started: Micros,
    schedule: Withholding,
}

/// The errors that the fixes get.
struct Corruption {
    errors: AddedGnssErrors,
    offsets: Vec<Lasting>,
}

/// An event after the changes.
pub(super) struct Changed {
    /// What the estimators get. `None` if it was a fix that is withheld.
    pub(super) event: Option<SensorEvent>,
    /// The fix as it was recorded, if this is one that the estimators don't get, or not like that.
    pub(super) recorded: Option<RecordedFix>,
}

/// The events of one run of a log, with the changes.
pub(super) struct ChangedRun<'a, 'c> {
    events: Segment<'a>,
    changes: &'c mut FixChanges,
}

impl<'a, 'c> ChangedRun<'a, 'c> {
    /// The `events` of a run that has the start `start` in the log.
    pub(super) fn new(events: Segment<'a>, start: &StartState, changes: &'c mut FixChanges) -> Self {
        changes.begin_run(start.time);
        Self { events, changes }
    }

    /// The next event. `None` at the end of the run.
    pub(super) fn next(&mut self) -> Result<Option<Changed>, ReplayError> {
        let event = self.events.next()?;
        event.map(|event| self.changes.apply(event)).transpose()
    }
}

/// A fix as it was recorded.
#[derive(Clone, Copy)]
pub(super) struct RecordedFix {
    pub(super) time: Micros,
    pub(super) fix: GnssFix,
    withheld: bool,
}

impl FixChanges {
    /// The changes of a config, without those of a section that it doesn't have.
    pub(super) fn new(withhold: Option<&WithholdFixes>, corrupt: Option<&CorruptFixes>) -> Result<Self, ReplayError> {
        let new = || -> Result<Self, NavError> {
            Ok(Self {
                withhold: withhold.map(WithholdFixes::schedule).transpose()?,
                corrupt: corrupt.map(Corruption::new).transpose()?,
                ..Self::none()
            })
        };
        new().map_err(|cause| ReplayError::FixSetting { cause })
    }

    /// No changes.
    pub(super) const fn none() -> Self {
        Self {
            withhold: None,
            corrupt: None,
            started: Micros(0),
            schedule: Withholding::new(Withhold::None),
        }
    }

    /// Whether any fix can be changed.
    pub(super) const fn change_something(&self) -> bool {
        self.withhold.is_some() || self.corrupt.is_some()
    }

    /// Begins with a run whose start in the log is at `started`.
    fn begin_run(&mut self, started: Micros) {
        self.started = started;
        self.schedule = Withholding::new(self.withhold.unwrap_or(Withhold::None));
    }

    /// The next event of the run, with the changes.
    fn apply(&mut self, event: SensorEvent) -> Result<Changed, ReplayError> {
        let SensorSample::Gnss(fix) = event.sample else {
            return Ok(Changed {
                event: Some(event),
                recorded: None,
            });
        };
        let time = event.measured_at;
        // A withheld fix gets its errors too, so that those of the others don't depend on the schedule.
        let corrupted = match &mut self.corrupt {
            Some(corruption) => corruption
                .apply(self.started, event, &fix)
                .map_err(|cause| ReplayError::Fix { time, cause })?,
            None => Some(event),
        };
        let kept = time.since(self.started).is_none_or(|since| self.schedule.keeps(since));
        let event = corrupted.filter(|_| kept);
        let recorded = (event.is_none() || self.corrupt.is_some()).then_some(RecordedFix {
            time,
            fix,
            withheld: event.is_none(),
        });
        Ok(Changed { event, recorded })
    }
}

impl Corruption {
    fn new(config: &CorruptFixes) -> Result<Self, NavError> {
        Ok(Self {
            errors: AddedGnssErrors::new(
                config.position_ned_m.map(Length::new::<length::meter>),
                config.velocity_ned_m_s.map(Velocity::new::<velocity::meter_per_second>),
                config.lasting.map(lasting_errors),
                Seed::single(config.seed),
            )?,
            offsets: config.offsets()?,
        })
    }

    /// `event`, whose fix is `fix`, with the errors. The run began at `started`.
    fn apply(&mut self, started: Micros, event: SensorEvent, fix: &GnssFix) -> Result<Option<SensorEvent>, NavError> {
        let sample = SensorSample::Gnss(self.errors.add_to(event.measured_at, fix)?);
        Ok(faults::apply(&self.offsets, started, SensorEvent { sample, ..event }))
    }
}

impl RecordedFix {
    /// What the output log says of it: `/extra/recorded_fix`, with its place and whether it was withheld.
    pub(super) fn log_item(&self) -> LogItem {
        let position: [f64; 3] = (*self.fix.position.si()).into();
        let fields = [
            ("withheld", serde_json::Value::from(self.withheld)),
            ("position_ecef_m", position.to_vec().into()),
        ];
        LogItem::Extra {
            name: "recorded_fix".to_owned(),
            time: self.time,
            fields: fields
                .map(|(name, value)| (name.to_owned(), value))
                .into_iter()
                .collect(),
        }
    }
}
