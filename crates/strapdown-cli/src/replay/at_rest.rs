//! The starts that a log's runs get if the vehicle is at rest when they begin.

use std::collections::VecDeque;
use std::path::Path;

use strapdown::{
    Alignment, AlignmentConfig, BiasSigmas, Geodetic, HeadingOrigin, Micros, Missing, NavError, NotAligned,
    SensorSample, StartState, StatedHeading,
};

use super::fix_changes::{ChangedRun, FixChanges};
use super::{ReplayError, failed, ins_config, with_scaled_fix};
use crate::config::{Date, EstimatorConfig};
use crate::log::LogReader;

/// The time from one start to the next that is asked for. The newest one is 3 s younger than the oldest that is kept.
const ASK_EVERY: Micros = Micros(1_000_000);
/// How many starts are kept. Nobody notices for up to 3 s that a vehicle is pushed gently, and a start from then would
/// be wrong.
const KEPT: usize = 4;

/// The start at the end of the rest with which each run of `log` begins, or `None` for a run that doesn't begin with
/// one. `settings` say how good the sensors are, and the fixes have `changes`.
pub(super) fn starts_at_rest(
    log: &Path,
    settings: &EstimatorConfig,
    date: Option<Date>,
    mut changes: FixChanges,
) -> Result<Vec<Option<StartState>>, ReplayError> {
    let mut reader = LogReader::open(log)?;
    let mut starts = Vec::new();
    while let Some((start, events)) = reader.next_segment()? {
        let alignment =
            alignment(settings, &start, date).map_err(|cause| failed(settings.name(), start.time, cause))?;
        let run = ChangedRun::new(events, &start, &mut changes)?;
        starts.push(end_of_rest(alignment, run, settings.gnss_scale)?);
    }
    Ok(starts)
}

/// An alignment for a run whose log begins with `start`. That says how large the biases can be, and without a
/// magnetometer also the heading.
fn alignment(settings: &EstimatorConfig, start: &StartState, date: Option<Date>) -> Result<Alignment, NavError> {
    let ins = ins_config(settings, start, date)?;
    let biases = BiasSigmas {
        accel: start.sigmas.accel_bias,
        gyro: start.sigmas.gyro_bias,
        baro: start.sigmas.baro_bias,
        mag: start.sigmas.mag_bias,
    };
    let to_ned = Geodetic::from_ecef(&start.position)?.ned_to_ecef().inverse();
    let stated = StatedHeading {
        heading: (to_ned * start.attitude).roll_pitch_heading().heading,
        sigma: start.sigmas.heading,
    };
    let config = AlignmentConfig {
        heading_from: if settings.mag {
            HeadingOrigin::Magnetometer
        } else {
            HeadingOrigin::Stated(stated)
        },
        needs_barometer: settings.baro,
        ..AlignmentConfig::new(&ins.noise, biases)
    };
    Alignment::new(ins, config)
}

/// The newest start that is from before the vehicle moved, as far as anybody can tell.
///
/// The rest also ends where the alignment has no start any more for another reason, such as fixes that stay away. The
/// start is from before that then, so the run is only longer.
fn end_of_rest(
    mut alignment: Alignment,
    mut run: ChangedRun<'_, '_>,
    gnss_scale: f64,
) -> Result<Option<StartState>, ReplayError> {
    let mut found = VecDeque::new();
    let mut next_ask = Micros(0);
    while let Some(changed) = run.next()? {
        let Some(event) = changed.event else {
            continue;
        };
        // After an event that it can't use, the alignment starts over or leaves it out. Whether that ends the replay is
        // up to the estimators.
        alignment.handle(&with_scaled_fix(&event, gnss_scale)).ok();
        if !matches!(event.sample, SensorSample::Imu(_)) || event.measured_at < next_ask {
            continue;
        }
        next_ask = Micros(event.measured_at.0.saturating_add(ASK_EVERY.0));
        match alignment.start(event.measured_at) {
            Ok(start) => found.push_back(start),
            Err(missing) if !found.is_empty() || moves(&missing) => break,
            Err(_) => {}
        }
        if found.len() > KEPT {
            found.pop_front();
        }
    }
    Ok(found.front().copied())
}

fn moves(missing: &NotAligned) -> bool {
    missing
        .reasons()
        .any(|reason| matches!(reason, Missing::Moving(_) | Missing::HiddenMovement(_)))
}
