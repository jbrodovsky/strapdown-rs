//! Scores against a track that is known better than by the fixes that the contenders get, such as one that was
//! worked out afterwards with a receiver on the ground.
//!
//! [`harness::score`](crate::harness::score) compares a contender with the fixes that it wasn't given. They are of the same
//! receiver, so an error that lasts is in both and doesn't show. Here it does.

use std::cell::Cell;
use std::fs;
use std::path::Path;
use std::rc::Rc;

use strapdown::uom::si::f64::{Angle, Length};
use strapdown::uom::si::{angle, length};
use strapdown::{
    Body, Ecef, Estimator, Geodetic, LatitudeLongitude, Micros, NavSolution, Position, SensorSample, SensorSource, Vec3,
};
use strapdown_cli::log::LogReader;
use strapdown_cli::score::{ErrorSummary, Withhold, Withholding};

use crate::contenders::{Contender, Tuning};
use crate::harness::{Entrant, ErrorsInMetres, SETTLING, is_withheld, with_causes};

/// How long after the newest fix a contender counts as without fixes.
const WITHOUT_FIXES: Micros = Micros(1_000_000);

/// Where the GNSS antenna truly was, and where on the vehicle it is.
#[derive(Clone, Debug)]
pub struct Reference {
    /// In the order of time, on the clock of the log.
    points: Vec<(Micros, Geodetic)>,
    /// From the IMU to the antenna, along the axes of the IMU.
    pub lever_arm: Vec3<Body, Position>,
}

/// The horizontal errors of a contender.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReferenceScore {
    /// While it got fixes, and up to a second after the last one.
    pub with_fixes: ErrorsInMetres,
    /// The rest of the time.
    pub without_fixes: ErrorsInMetres,
}

impl Reference {
    /// Reads a table with the columns `time_s,lat,lon,height`: seconds on the clock of the log, degrees, and metres
    /// above the ellipsoid.
    ///
    /// # Errors
    ///
    /// Returns what is wrong with the file.
    pub fn read(path: &Path, lever_arm: Vec3<Body, Position>) -> Result<Self, String> {
        let failed = |why: String| format!("{}: {why}", path.display());
        let text = fs::read_to_string(path).map_err(|error| failed(error.to_string()))?;
        let points: Result<Vec<_>, String> = text.lines().skip(1).map(point).collect();
        let points = points.map_err(failed)?;
        if !points.is_sorted_by_key(|(time, _)| *time) {
            return Err(failed("its rows are not in the order of time".to_owned()));
        }
        Ok(Self { points, lever_arm })
    }
}

fn point(line: &str) -> Result<(Micros, Geodetic), String> {
    let numbers: Vec<f64> = line.split(',').filter_map(|number| number.parse().ok()).collect();
    let [time, latitude, longitude, height] = numbers[..] else {
        return Err(format!("not four numbers: {line}"));
    };
    let place = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(latitude),
        longitude: Angle::new::<angle::degree>(longitude),
    };
    let time = Micros::from_seconds(time).ok_or_else(|| format!("not a time: {line}"))?;
    let place = Geodetic::new(place, Length::new::<length::meter>(height)).map_err(|error| error.to_string())?;
    Ok((time, place))
}

/// Runs `contender` with `tuning` over `log` without the fixes that `withhold` keeps back, and compares it with
/// `reference` at each of its points after the first [`SETTLING`] of a run.
///
/// The fixes are of the antenna. No contender is told where that is: each fix is first moved to the IMU, with the
/// contender's own attitude. So all are treated alike.
///
/// # Errors
///
/// Returns what went wrong, with the name of the contender, as [`score`](crate::harness::score) does.
pub fn score_against(
    contender: &Contender,
    tuning: &Tuning,
    log: &Path,
    withhold: Withhold,
    reference: &Reference,
) -> Result<ReferenceScore, String> {
    let failed = |error: &dyn std::error::Error| format!("{}: {}", contender.name, with_causes(error));
    let mut reader = LogReader::open(log).map_err(|error| failed(&error))?;
    let (mut with_fixes, mut without_fixes) = (Vec::new(), Vec::new());
    while let Some((start, mut events)) = reader.next_segment().map_err(|error| failed(&error))? {
        let validity = Rc::new(Cell::default());
        let entrant = Entrant::start(contender, tuning, &start, &validity).map_err(|error| failed(&error))?;
        let mut entrant = entrant.with_lever_arm(reference.lever_arm);
        let mut withholding = Withholding::new(withhold);
        let mut newest_fix = start.time;
        let settled = Micros(start.time.0 + SETTLING.0);
        let first = reference.points.partition_point(|(time, _)| *time < settled);
        let mut points = reference.points[first..].iter().peekable();
        let mut before = entrant.solution();
        while let Some(event) = events.next().map_err(|error| failed(&error))? {
            if matches!(event.sample, SensorSample::Gnss(_)) {
                if is_withheld(&mut withholding, start.time, event.measured_at) {
                    continue;
                }
                newest_fix = event.measured_at;
            }
            entrant.handle(&event, &mut |_| {}).map_err(|error| failed(&error))?;
            let after = entrant.solution();
            while let Some((time, truth)) = points.next_if(|(time, _)| *time <= after.time) {
                let error = horizontal_error(antenna_at(*time, &before, &after, reference.lever_arm), truth);
                let is_without = time.since(newest_fix).is_some_and(|since| since > WITHOUT_FIXES);
                if is_without {
                    &mut without_fixes
                } else {
                    &mut with_fixes
                }
                .push(error);
            }
            before = after;
        }
    }
    Ok(ReferenceScore {
        with_fixes: ErrorSummary::new(with_fixes).into(),
        without_fixes: ErrorSummary::new(without_fixes).into(),
    })
}

/// Where the antenna was at `time`, on a straight line from one solution to the next.
fn antenna_at(
    time: Micros,
    before: &NavSolution,
    after: &NavSolution,
    lever_arm: Vec3<Body, Position>,
) -> Vec3<Ecef, Position> {
    let [here, there] = [before, after].map(|solution| solution.position + solution.attitude * lever_arm);
    let (Some(since), Some(step)) = (time.since(before.time), after.time.since(before.time)) else {
        return there;
    };
    if step.0 == 0 {
        return there;
    }
    here + (there - here) * (since.as_seconds() / step.as_seconds())
}

fn horizontal_error(position: Vec3<Ecef, Position>, truth: &Geodetic) -> Length {
    let error = truth.ned_to_ecef().inverse() * (position - truth.to_ecef());
    let error = error.get::<length::meter>();
    Length::new::<length::meter>(error.x.hypot(error.y))
}
