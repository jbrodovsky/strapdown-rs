//! The filters that are compared, each behind the same interface.
//!
//! A contender gets the start state and the sensor events that strapdown gets, and nothing else: no
//! barometer, no magnetometer, no word of when the vehicle stands still, and no course as a heading.
//! What a filter does by itself with these data, such as gating, resetting or coasting, stays on.
//! Each module says which of its filter's settings differ from that filter's defaults, and why.

mod strapdown;

use ::strapdown::{Estimator, NavError, StartState};

/// The noise settings of a filter, in the same units for all of them.
///
/// Each contender turns them into its filter's own units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tuning {
    /// Accelerometer noise, in m/s^2 per square root of a hertz, which is m/s per square root of a
    /// second.
    pub accel_noise: f64,
    /// Gyroscope noise, in rad/s per square root of a hertz, which is rad per square root of a second.
    pub gyro_noise: f64,
    /// The random walk of the accelerometer bias, in m/s^2 per square root of a second.
    pub accel_bias_walk: f64,
    /// The random walk of the gyroscope bias, in rad/s per square root of a second.
    pub gyro_bias_walk: f64,
    /// What the standard deviations that the GNSS receiver states are multiplied by, for position and
    /// velocity.
    pub gnss_scale: f64,
}

/// An estimator that can say that its solution should not be used.
pub trait Navigator: Estimator {
    /// Whether the filter itself takes its newest position for valid.
    fn is_valid(&self) -> bool;
}

/// Starts a filter at a start state with some tuning.
///
/// It returns a [`NavError`] if the filter refuses either.
pub type Start = fn(&StartState, &Tuning) -> Result<Box<dyn Navigator>, NavError>;

/// A filter to compare.
#[derive(Clone, Copy, Debug)]
pub struct Contender {
    /// What the results call it.
    pub name: &'static str,
    /// The noise that its authors give it when nobody sets any.
    pub documented_defaults: Tuning,
    /// Makes a new one for each run.
    pub start: Start,
}

/// Every filter that is compared.
pub const CONTENDERS: [Contender; 1] = [strapdown::CONTENDER];
