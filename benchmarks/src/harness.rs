//! Scores every contender in the same way, on the same data.

use std::cell::Cell;
use std::error::Error;
use std::f64::consts::PI;
use std::path::Path;
use std::rc::Rc;

use strapdown::nalgebra::{UnitQuaternion, Vector3};
use strapdown::{
    Body, Estimator, Geodetic, MeasurementReport, Micros, NavError, NavSolution, Ned, Rot, SensorEvent, SensorSample,
    StartState, Vec3,
};
use strapdown_cli::score::{ErrorSummary, Withhold, score_estimator};

use crate::contenders::{Contender, Navigator, Tuning};

/// How long at the beginning of each run a contender gets every fix and nothing counts. PX4's EKF2 needs
/// this to check the receiver and to find its heading, which it often can't from a fix every few seconds.
pub const SETTLING: Micros = Micros(120_000_000);

/// How a contender did on one recording, without the first [`SETTLING`] of each run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    /// The horizontal errors at the fixes that were withheld.
    pub errors: ErrorSummary,
    /// The normalised innovation squared per degree of freedom of the positions that it was given, by
    /// its own account, or NaN if it gave none.
    pub nis_per_degree: f64,
    /// How many solutions it gave: one after each IMU sample.
    pub solutions: usize,
    /// How many of them it said not to use. They count in the errors all the same.
    pub not_valid: usize,
}

/// Runs `contender` with `tuning` over `log` without the fixes that `withhold` keeps back, and compares
/// its track with those. The schedule begins after the first [`SETTLING`] of each run.
///
/// The antenna is taken to be where the IMU is. Each run starts a new filter. The body axes of each run
/// are first turned so that the vehicle is level at its start, for every contender alike: other filters
/// expect axes that point about forward, right and down, and a phone can be mounted in any way.
///
/// # Errors
///
/// Returns what went wrong, with the name of the contender, if its filter refuses to start, fails, or
/// gives a position that is not finite. It also fails if the log cannot be read or has no run.
pub fn score(contender: &Contender, tuning: &Tuning, log: &Path, withhold: Withhold) -> Result<Score, String> {
    let validity = Rc::new(Cell::new(Validity::default()));
    let scored = score_estimator(contender.name, log, withhold, SETTLING, Vec3::zeros(), |start| {
        Ok(Box::new(Entrant::start(contender, tuning, start, &validity)?))
    });
    let scored = scored.map_err(|error| with_causes(&error))?;
    let Validity { solutions, not_valid } = validity.get();
    Ok(Score {
        errors: scored.errors,
        nis_per_degree: scored.position_nis,
        solutions,
        not_valid,
    })
}

/// `error` and what caused it, in one line.
fn with_causes(error: &dyn Error) -> String {
    let mut text = error.to_string();
    let mut cause = error.source();
    while let Some(error) = cause {
        text = format!("{text}: {error}");
        cause = error.source();
    }
    text
}

/// How often a contender said that its solution was not valid.
#[derive(Clone, Copy, Debug, Default)]
struct Validity {
    solutions: usize,
    not_valid: usize,
}

/// A contender during one run, in body axes that are level at its start.
struct Entrant {
    navigator: Box<dyn Navigator>,
    /// From the body axes of the recording to those that the navigator gets.
    level: Rot<Body, Body>,
    /// When the solutions begin to count.
    settled_at: Micros,
    validity: Rc<Cell<Validity>>,
}

impl Entrant {
    fn start(
        contender: &Contender,
        tuning: &Tuning,
        start: &StartState,
        validity: &Rc<Cell<Validity>>,
    ) -> Result<Self, NavError> {
        let level = to_level_axes(start)?;
        let levelled = StartState {
            attitude: start.attitude * level.inverse(),
            ..*start
        };
        Ok(Self {
            navigator: (contender.start)(&levelled, tuning)?,
            level,
            settled_at: Micros(start.time.0.saturating_add(SETTLING.0)),
            validity: Rc::clone(validity),
        })
    }

    /// Checks the navigator's newest solution, and counts it if the filter has settled.
    fn check_solution(&self) -> Result<(), NavError> {
        let solution = self.navigator.solution();
        if !solution.position.raw().iter().all(|component| component.is_finite()) {
            return Err(NavError::NonFinite { what: "its position" });
        }
        if solution.time >= self.settled_at {
            let mut validity = self.validity.get();
            validity.solutions += 1;
            validity.not_valid += usize::from(!self.navigator.is_valid());
            self.validity.set(validity);
        }
        Ok(())
    }
}

impl Estimator for Entrant {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let SensorSample::Imu(mut increment) = event.sample else {
            return self.navigator.handle(event, report);
        };
        increment.angle = self.level * increment.angle;
        increment.velocity = self.level * increment.velocity;
        let levelled = SensorEvent {
            sample: SensorSample::Imu(increment),
            ..*event
        };
        self.navigator.handle(&levelled, report)?;
        self.check_solution()
    }

    fn solution(&self) -> NavSolution {
        let solution = self.navigator.solution();
        let to_recorded = self.level.inverse();
        NavSolution {
            attitude: solution.attitude * self.level,
            accel_bias: to_recorded * solution.accel_bias,
            gyro_bias: to_recorded * solution.gyro_bias,
            ..solution
        }
    }
}

/// The smallest turn of the body axes after which the vehicle is level in `start`.
fn to_level_axes(start: &StartState) -> Result<Rot<Body, Body>, NavError> {
    let to_ned = Geodetic::from_ecef(&start.position)?.ned_to_ecef().inverse();
    let down = (to_ned * start.attitude).inverse() * Vec3::<Ned>::new(0.0, 0.0, 1.0);
    let turn = UnitQuaternion::rotation_between(down.raw(), &Vector3::z())
        // Of an IMU that is upside down, which way to turn it over is a matter of choice.
        .unwrap_or_else(|| UnitQuaternion::from_axis_angle(&Vector3::x_axis(), PI));
    Ok(Rot::from_raw(turn))
}
