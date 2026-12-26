//! Scores with every sensor on: how well a contender knows where the next fix will be, and how sure it rightly is.
//!
//! A log has no truth, only the fixes. Those that a filter has used say little about it, because the filter that follows them
//! most closely looks best. So **each fix is compared with the contender's position and velocity just before it gets that fix**,
//! and gives two scores:
//!
//! - **NIS**, the normalised innovation squared: the squared error over the variance that it should have, which is the
//!   contender's plus the receiver's. Its mean is 1 for a filter that is as wrong as it says, more for one that is too sure and
//!   less for one that is too cautious.
//! - **The log score**: `(ln(2 pi variance) + error^2 / variance) / 2`, the lower the better. A filter that is vague about
//!   everything has a small NIS, but not a small log score.
//!
//! Both are means over north, east and down, each on its own: EKF2 only gives us its variances.
//!
//! **They compare filters and don't judge one alone.** A receiver can misstate its accuracy, and an error of it that lasts is in
//! the prediction and in the fix.

use std::cell::Cell;
use std::f64::consts::TAU;
use std::path::Path;
use std::rc::Rc;

use strapdown::nalgebra::{Matrix3, Vector3};
use strapdown::uom::si::f64::Length;
use strapdown::uom::si::length;
use strapdown::{Estimator, FixVelocity, Geodetic, GnssFix, Micros, NavError, NavSolution, SensorSample, SensorSource};
use strapdown_cli::log::LogReader;
use strapdown_cli::score::ErrorSummary;

use crate::contenders::{Contender, Tuning};
use crate::harness::{Entrant, ErrorsInMetres, SETTLING, with_causes};

/// How far a fix may be from the newest solution in time. It is as far as an IMU sample is long, or the fix is late.
const NEAR: f64 = 0.5;

/// How well one of the two quantities of a fix was forecast.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Forecast {
    /// The mean normalised innovation squared of an axis. NaN if there was none.
    pub nis: f64,
    /// The mean log score of an axis, for errors in m or m/s. NaN if there was none.
    pub log_score: f64,
}

/// How a contender did on a log with every fix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForecastScore {
    /// The horizontal distances from the forecast position to the fix.
    pub errors: ErrorsInMetres,
    /// For the position.
    pub position: Forecast,
    /// For the velocity, of the fixes that have all three axes of it.
    pub velocity: Forecast,
}

/// The errors of one quantity along north, east and down, each with the variance that it should have.
#[derive(Clone, Debug, Default)]
struct Errors(Vec<(f64, f64)>);

impl Errors {
    /// Adds an error whose axes have the variances on the diagonals of `stated` and of `fix`, up to the number of `axes`.
    fn push(&mut self, error: &Vector3<f64>, stated: &Matrix3<f64>, fix: &Matrix3<f64>, axes: usize) {
        let variances = stated.diagonal() + fix.diagonal();
        self.0
            .extend(error.iter().copied().zip(variances.iter().copied()).take(axes));
    }

    fn forecast(&self) -> Forecast {
        let mean = |score: fn(f64, f64) -> f64| {
            self.0
                .iter()
                .map(|(error, variance)| score(*error, *variance))
                .sum::<f64>()
                / self.0.len() as f64
        };
        Forecast {
            nis: mean(|error, variance| error * error / variance),
            log_score: mean(|error, variance| 0.5 * ((TAU * variance).ln() + error * error / variance)),
        }
    }
}

/// Everything about the forecasts on a log.
#[derive(Clone, Debug, Default)]
struct Forecasts {
    distances: Vec<Length>,
    position: Errors,
    velocity: Errors,
}

impl Forecasts {
    /// Compares `solution`, which doesn't know of it yet, with `fix`. Along the time between them, the vehicle goes on with the
    /// velocity of the solution.
    fn add(&mut self, solution: &NavSolution, time: Micros, fix: &GnssFix) -> Result<(), NavError> {
        let later = time.as_seconds() - solution.time.as_seconds();
        if later.abs() > NEAR {
            return Ok(());
        }
        let to_ned = Geodetic::from_ecef(&fix.position)?.ned_to_ecef().inverse();
        let moved = solution.position.si() + solution.velocity.si() * later;
        let error = to_ned.raw() * (moved - fix.position.si());
        self.distances.push(Length::new::<length::meter>(error.xy().norm()));
        let axes = if fix.has_height { 3 } else { 2 };
        let stated = solution.position_covariance.si();
        self.position.push(&error, stated, fix.position_covariance.si(), axes);
        if let FixVelocity::Full { velocity, covariance } = &fix.velocity {
            let error = to_ned.raw() * (solution.velocity - *velocity).si();
            let stated = solution.velocity_covariance.si();
            self.velocity.push(&error, stated, covariance.si(), 3);
        }
        Ok(())
    }
}

/// Runs `contender` with `tuning` over `log`, gives it everything, and scores what it says of each fix before it gets it. The
/// first [`SETTLING`] of each run doesn't count.
///
/// # Errors
///
/// Returns what went wrong, with the name of the contender, as [`score`](crate::harness::score) does.
pub fn score_forecasts(contender: &Contender, tuning: &Tuning, log: &Path) -> Result<ForecastScore, String> {
    let failed = |error: &dyn std::error::Error| format!("{}: {}", contender.name, with_causes(error));
    let mut reader = LogReader::open(log).map_err(|error| failed(&error))?;
    let mut forecasts = Forecasts::default();
    while let Some((start, mut events)) = reader.next_segment().map_err(|error| failed(&error))? {
        let validity = Rc::new(Cell::default());
        let mut entrant = Entrant::start(contender, tuning, &start, &validity).map_err(|error| failed(&error))?;
        let settled = Micros(start.time.0.saturating_add(SETTLING.0));
        while let Some(event) = events.next().map_err(|error| failed(&error))? {
            if let SensorSample::Gnss(fix) = &event.sample
                && event.measured_at >= settled
            {
                let added = forecasts.add(&entrant.solution(), event.measured_at, fix);
                added.map_err(|error| failed(&error))?;
            }
            entrant.handle(&event, &mut |_| {}).map_err(|error| failed(&error))?;
        }
    }
    Ok(ForecastScore {
        errors: ErrorSummary::new(forecasts.distances).into(),
        position: forecasts.position.forecast(),
        velocity: forecasts.velocity.forecast(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vague_filter_has_a_small_nis_but_no_small_log_score() {
        let of = |stated: f64| {
            let mut errors = Errors::default();
            for error in [-1.0, 1.0] {
                let stated = Matrix3::identity() * stated;
                errors.push(&Vector3::repeat(error), &stated, &(Matrix3::identity() * 0.25), 3);
            }
            errors.forecast()
        };
        let (right, vague, sure) = (of(0.75), of(99.75), of(0.01));
        assert!((right.nis - 1.0).abs() < 1e-12);
        assert!((right.log_score - (TAU.ln() + 1.0) / 2.0).abs() < 1e-12);
        assert!((vague.nis - 0.01).abs() < 1e-12 && sure.nis > 3.8);
        assert!(right.log_score < vague.log_score && right.log_score < sure.log_score);
    }

    #[test]
    fn a_fix_without_a_height_counts_on_two_axes() {
        let mut errors = Errors::default();
        errors.push(&Vector3::new(1.0, 2.0, 1e6), &Matrix3::zeros(), &Matrix3::identity(), 2);
        assert_eq!(errors.0, [(1.0, 1.0), (2.0, 1.0)]);
        assert!(Errors::default().forecast().nis.is_nan());
    }
}
