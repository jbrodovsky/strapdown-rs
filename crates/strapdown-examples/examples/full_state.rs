//! The same flights with a filter on the error of the state, with and without the reset of its covariance, and with one
//! on the state itself, with the nose further and further up and an attitude that is wrong at the start.

use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::full_state::FullStateEkf;
use strapdown::nalgebra::UnitQuaternion;
use strapdown::uom::si::f64::{Angle, Time};
use strapdown::{
    Estimator, Geodetic, Ins, InsFilter, Micros, NavError, NavState15, Ned, Rot, SensorSample, SensorSource, StartState,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{IMU_INTERVAL, degrees, gnss_errors, imu_errors, ins_config, place, start_near};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{LocalMotion, PrescribedMotion, Seed, SimulatedSensors, Trajectory, Weave};

/// The pitches that are flown, in degrees.
const PITCHES: [f64; 10] = [0.0, 20.0, 40.0, 60.0, 70.0, 75.0, 80.0, 84.0, 87.0, 89.0];
const FLIGHTS: u64 = 20;
const END: Micros = Micros(60_000_000);
/// How many fixes a whole flight has: one each second.
const FIXES: usize = 60;
/// How wrong roll, pitch and heading are at the start, in degrees.
const OFF: f64 = 20.0;

/// A weave with the nose held up by `pitch`.
struct NoseUp {
    weave: Weave,
    pitch: Angle,
}

impl Trajectory for NoseUp {
    fn at(&self, time: Time) -> LocalMotion {
        let mut motion = self.weave.at(time);
        motion.attitude.pitch = self.pitch;
        motion
    }
}

/// A start whose attitude is off by [`OFF`] about each axis, and that says so.
fn wrong_start(truth: &NavState15<f64>) -> Result<StartState, NavError> {
    let mut start = start_near(truth, Micros(0))?;
    let axes = Geodetic::from_ecef(&truth.position)?.ned_to_ecef();
    let off = OFF.to_radians();
    let turn: Rot<Ned, Ned> = Rot::from_raw(UnitQuaternion::from_euler_angles(off, -off, off));
    start.attitude = axes * (turn * (axes.inverse() * truth.attitude));
    (start.sigmas.tilt, start.sigmas.heading) = (degrees(OFF), degrees(OFF));
    Ok(start)
}

/// By how many degrees the attitude is off, about whatever axis.
fn attitude_error<F: InsFilter<f64, 0, 15>>(ins: &Ins<F, f64, 0, 15>, truth: &NavState15<f64>) -> f64 {
    let error: UnitQuaternion<f64> = ins.solution().attitude.raw() * truth.attitude.raw().inverse();
    error.angle().to_degrees()
}

/// How wrong the attitude is after each fix of one flight, in degrees, or nothing from where the filter gave up.
fn fly<F: InsFilter<f64, 0, 15>>(
    pitch: f64,
    seed: u64,
    filter: impl Fn(&StartState) -> Result<F, NavError>,
) -> ExampleResult<Vec<f64>> {
    let motion = PrescribedMotion::new(
        place()?,
        NoseUp {
            weave: Weave::default(),
            pitch: degrees(pitch),
        },
    );
    let mut sensors = SimulatedSensors::new(
        motion,
        imu_errors(),
        IMU_INTERVAL,
        Some(gnss_errors()),
        END,
        Seed::single(seed),
    )?;
    let start = wrong_start(&sensors.truth())?;
    let mut ins = Ins::new(filter(&start)?, start.time, ins_config())?;
    let mut errors = Vec::new();
    while let Some(event) = sensors.next()? {
        if ins.handle(&event, &mut |_| {}).is_err() {
            break;
        }
        if matches!(event.sample, SensorSample::Gnss(_)) {
            errors.push(attitude_error(&ins, &sensors.truth()));
        }
    }
    Ok(errors)
}

// --8<-- [start:filters]
fn error_state(start: &StartState) -> Result<Ekf<NavState15<f64>>, NavError> {
    Ok(Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?.with_covariance_reset(true))
}

/// The same, but its covariance stays in the coordinates of the attitude before a correction.
fn without_reset(start: &StartState) -> Result<Ekf<NavState15<f64>>, NavError> {
    Ok(Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?)
}

fn full_state(start: &StartState) -> Result<FullStateEkf<f64, 0, 15>, NavError> {
    Ok(FullStateEkf::new(start.mean(), Dense::new(start.covariance()?)?)?)
}
// --8<-- [end:filters]

/// What the flights at one pitch came to.
struct Outcome {
    /// The median of the attitude's error after ten seconds, in degrees.
    after_ten: f64,
    /// The same at the end.
    at_end: f64,
    /// How many flights the filter gave up.
    gave_up: usize,
}

fn outcome(flights: &[Vec<f64>]) -> Outcome {
    let median_at = |index: usize| {
        let mut errors: Vec<f64> = flights.iter().filter_map(|flight| flight.get(index).copied()).collect();
        errors.sort_by(f64::total_cmp);
        errors.get(errors.len() / 2).copied().unwrap_or(f64::NAN)
    };
    Outcome {
        after_ten: median_at(9),
        at_end: median_at(FIXES.saturating_sub(1)),
        gave_up: flights.iter().filter(|flight| flight.len() < FIXES).count(),
    }
}

/// The flights at one pitch with one filter.
fn flights<F: InsFilter<f64, 0, 15>>(
    pitch: f64,
    filter: impl Fn(&StartState) -> Result<F, NavError>,
) -> ExampleResult<Outcome> {
    let flown: Vec<_> = (0..FLIGHTS)
        .map(|seed| fly(pitch, seed, &filter))
        .collect::<Result<_, _>>()?;
    Ok(outcome(&flown))
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    writeln!(out, "attitude off, median of {FLIGHTS} flights (deg)")?;
    writeln!(out, "              error state     without its reset        full state")?;
    writeln!(
        out,
        "pitch (deg)   10 s    60 s      10 s    60 s      10 s    60 s  gave up"
    )?;
    let (mut error_points, mut plain_points, mut full_points) = (Vec::new(), Vec::new(), Vec::new());
    for pitch in PITCHES {
        let error = flights(pitch, error_state)?;
        let plain = flights(pitch, without_reset)?;
        let full = flights(pitch, full_state)?;
        writeln!(
            out,
            "{pitch:>4.0} {:>14.2} {:>7.2} {:>9.2} {:>7.2} {:>9.2} {:>7.2} {:>8}",
            error.after_ten, error.at_end, plain.after_ten, plain.at_end, full.after_ten, full.at_end, full.gave_up
        )?;
        // A median of the flights that were left says nothing of them all.
        if full.gave_up == 0 {
            error_points.push((pitch, error.after_ten));
            plain_points.push((pitch, plain.after_ten));
            full_points.push((pitch, full.after_ten));
        }
    }
    if wants_figure() {
        let figure = Figure::new("pitch (deg)", "attitude off after 10 s (deg)")
            .dots("error state", Color::Blue, error_points)
            .dots("error state without its reset", Color::Green, plain_points)
            .dots("full state", Color::Orange, full_points);
        writeln!(out, "wrote {}", figure.save("full_state")?.display())?;
    }
    Ok(())
}
