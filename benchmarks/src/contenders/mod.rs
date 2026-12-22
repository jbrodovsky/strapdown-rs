//! The filters that are compared, each behind the same interface.
//!
//! A contender gets the start state and the sensor events that strapdown gets, and nothing else: no
//! barometer, no magnetometer, no word of when the vehicle stands still, and no course as a heading.
//! What a filter does by itself with these data, such as gating, resetting or coasting, stays on.
//! Each module says which of its filter's settings differ from that filter's defaults, and why.

mod fusion_nav;
mod strapdown;

use ::strapdown::{
    Estimator, FixVelocity, Geodetic, GnssFix, MeasurementKind, MeasurementReport, Micros, NavError, Ned, Outcome,
    StartState, Vec3,
};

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
pub const CONTENDERS: [Contender; 2] = [strapdown::CONTENDER, fusion_nav::CONTENDER];

/// The position of a fix, as receivers give it.
struct FixPosition {
    place: Geodetic,
    /// The standard deviation along north and along east, in metres.
    horizontal_sigma: f64,
    /// The standard deviation of the height, in metres.
    vertical_sigma: f64,
}

/// The position of `fix`, with its standard deviations multiplied by `scale`.
fn fix_position(fix: &GnssFix, scale: f64) -> Result<FixPosition, NavError> {
    let covariance = &fix.position_covariance;
    Ok(FixPosition {
        place: Geodetic::from_ecef(&fix.position)?,
        horizontal_sigma: scale * f64::midpoint(covariance[(0, 0)], covariance[(1, 1)]).sqrt(),
        vertical_sigma: scale * covariance[(2, 2)].sqrt(),
    })
}

/// The velocity of a fix, as receivers give it.
struct VelocityOfFix {
    /// Zero downwards if the receiver did not measure that.
    velocity: Vec3<Ned>,
    /// The standard deviation along north and along east, in m/s.
    horizontal_sigma: f64,
    /// The standard deviation along down, in m/s, if the receiver measured that.
    vertical_sigma: Option<f64>,
}

/// The velocity of `fix`, if it has one, with its standard deviations multiplied by `scale`.
fn fix_velocity(fix: &GnssFix, scale: f64) -> Result<Option<VelocityOfFix>, NavError> {
    Ok(match &fix.velocity {
        FixVelocity::None => None,
        FixVelocity::Ground { north_east, covariance } => Some(VelocityOfFix {
            velocity: Vec3::new(north_east.x, north_east.y, 0.0),
            horizontal_sigma: scale * f64::midpoint(covariance[(0, 0)], covariance[(1, 1)]).sqrt(),
            vertical_sigma: None,
        }),
        FixVelocity::Full { velocity, covariance } => Some(VelocityOfFix {
            velocity: Geodetic::from_ecef(&fix.position)?.ned_to_ecef().inverse() * *velocity,
            horizontal_sigma: scale * f64::midpoint(covariance[(0, 0)], covariance[(1, 1)]).sqrt(),
            vertical_sigma: Some(scale * covariance[(2, 2)].sqrt()),
        }),
    })
}

/// What a filter did with a part of a measurement that it tested by itself, such as the height of a fix.
///
/// A part that was compared with the estimate has its normalised innovation squared, with how many
/// numbers that is over.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Test {
    Accepted((f64, u8)),
    Rejected((f64, u8)),
    /// The state was set to the measurement, without comparing the two.
    Adopted,
    Unused,
}

/// The report for a measurement whose parts were tested apart: the sum of their NIS, over the numbers in
/// the parts that have one. It counts as rejected if any part was.
fn report_of(measured_at: Micros, kind: MeasurementKind, tests: &[Test]) -> MeasurementReport {
    let mut tested = None;
    for test in tests {
        if let Test::Accepted((nis, numbers)) | Test::Rejected((nis, numbers)) = test {
            let (sum, total) = tested.unwrap_or((0.0, 0));
            tested = Some((sum + nis, total + numbers));
        }
    }
    let any = |wanted: fn(&Test) -> bool| tests.iter().any(wanted);
    let outcome = if any(|test| matches!(test, Test::Rejected(_))) {
        Outcome::Rejected
    } else if any(|test| matches!(test, Test::Adopted)) {
        Outcome::Forced
    } else if any(|test| matches!(test, Test::Accepted(_))) {
        Outcome::Accepted
    } else {
        Outcome::Unused
    };
    MeasurementReport {
        measured_at,
        kind,
        nis: tested.map(|(nis, _)| nis),
        degrees_of_freedom: tested.map_or(0, |(_, numbers)| numbers),
        outcome,
    }
}
