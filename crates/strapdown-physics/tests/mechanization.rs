//! The mechanization, checked against motion that is known exactly.
//!
//! Each case starts at the truth and mechanizes ideal IMU increments with no aiding, so any
//! drift is the mechanization's own error.

use strapdown::nalgebra::Vector3;
use strapdown::{Geodetic, Micros, Motion, mechanize};
use strapdown_physics::{PrescribedMotion, Stationary, Trajectory, Weave};

const HOUR: Micros = Micros(3_600_000_000);
const MINUTES_10: Micros = Micros(600_000_000);

/// The largest position error, in metres, over `duration` of samples `interval` long.
fn peak_error<M: Trajectory>(motion: &PrescribedMotion<M>, interval: Micros, duration: Micros) -> f64 {
    let mut state = motion.truth(Micros(0));
    let mut previous = None;
    let mut peak = 0.0_f64;
    let starts = (0..).map(|index: u64| index.saturating_mul(interval.0));
    for start in starts.take_while(|&start| start < duration.0) {
        let end = Micros(start.saturating_add(interval.0));
        let current = motion.increment(Micros(start), end);
        state = mechanize(&state, &Motion::corrected(previous.as_ref(), &current));
        previous = Some(current);
        let error = (state.position - motion.truth(end).position).norm();
        // `f64::max` would drop a NaN.
        assert!(error.is_finite(), "the position error at {end:?} is {error}");
        peak = peak.max(error);
    }
    peak
}

/// An hour at rest on the meridian of 10 degrees east, tilted and turned from the local axes.
fn stand_still_for_an_hour(latitude: f64) {
    let motion = PrescribedMotion::new(
        Geodetic::from_degrees(latitude, 10.0, 100.0),
        Stationary {
            euler: Vector3::new(0.1, -0.2, 1.0),
        },
    );
    let peak = peak_error(&motion, Micros(10_000), HOUR);
    println!("standing still at latitude {latitude}: {peak:.3e} m");
    assert!(peak < 5e-3, "{peak} m");
}

#[test]
fn standing_still_for_an_hour_at_the_equator() {
    stand_still_for_an_hour(0.0);
}

#[test]
fn standing_still_for_an_hour_at_45_degrees() {
    stand_still_for_an_hour(45.0);
}

#[test]
fn standing_still_for_an_hour_at_the_north_pole() {
    stand_still_for_an_hour(90.0);
}

#[test]
fn standing_still_for_an_hour_at_the_south_pole() {
    stand_still_for_an_hour(-90.0);
}

#[test]
fn hard_manoeuvre_for_ten_minutes() {
    let at = |latitude| PrescribedMotion::new(Geodetic::from_degrees(latitude, 10.0, 100.0), Weave::default());
    let slow = peak_error(&at(45.0), Micros(10_000), MINUTES_10);
    let fast = peak_error(&at(45.0), Micros(5_000), MINUTES_10);
    let polar = peak_error(&at(89.95), Micros(10_000), MINUTES_10);
    println!("weave at 100 Hz: {slow:.3e} m; at 200 Hz: {fast:.3e} m; past the pole at 100 Hz: {polar:.3e} m");
    assert!(slow < 0.2, "the design's limit: {slow} m");
    assert!(slow < 0.03, "the trial run achieved 0.0194 m: {slow} m");
    assert!(
        fast < slow / 8.0,
        "third-order convergence or better: {slow} m, {fast} m"
    );
    assert!(polar < 0.03, "passing the pole: {polar} m");
}
