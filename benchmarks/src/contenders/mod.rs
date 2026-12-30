//! The filters that are compared, each behind the same interface.
//!
//! The [`CONTENDERS`] use the IMU and GNSS, and nothing else: no barometer, no magnetometer, no word of
//! when the vehicle stands still, and no course as a heading. A log can have more, which an autopilot
//! uses too, so [`WITH_EVERY_SENSOR`] has two of them with all the sensors that each can use.
//! What a filter does by itself with these data, such as gating, resetting or coasting, stays on.
//! Each module says which of its filter's settings differ from that filter's defaults, and why.

mod ekf2;
mod fusion_nav;
mod strapdown;

pub(crate) use ekf2::{STEP as EKF2_STEP, px4_settings};

use ::strapdown::nalgebra::Vector3;
use ::strapdown::uom::si::{length, velocity};
use ::strapdown::{
    Covariance, Estimator, FixVelocity, Frame, Geodetic, GnssFix, ImuIncrement, LinearVelocity, MeasurementKind,
    MeasurementReport, Micros, NavError, Ned, Outcome, Quantity, StartState, UnitOf, Vec3,
};

use crate::degradation::Degradation;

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
    /// What is wrong with the sensors. A contender may only use how late the fixes come.
    pub degradation: Degradation,
    /// Whether the vehicle only moves along its nose, as a rover and most boats do. A contender may use that if it has a setting
    /// for it.
    pub moves_nose_first: bool,
}

/// An estimator that can say that its solution should not be used.
pub trait Navigator: Estimator {
    /// Whether the filter itself takes its newest horizontal position for valid. Each has its own idea of
    /// what that means.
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
///
/// EKF2 is there twice: it finds its heading by itself, or is told that of the start as the others are.
pub const CONTENDERS: [Contender; 4] = [
    strapdown::CONTENDER,
    fusion_nav::CONTENDER,
    ekf2::CONTENDER,
    ekf2::CONTENDER_TOLD_HEADING,
];

/// strapdown and EKF2 with every sensor that they can use of those in a log.
///
/// Both use a barometer, a magnetometer and an airspeed sensor.
pub const WITH_EVERY_SENSOR: [Contender; 2] = [strapdown::WITH_EVERY_SENSOR, ekf2::WITH_EVERY_SENSOR];

/// `increment`, which ends at `time`, in equal parts of at most `longest`, each with its end.
///
/// A filter that is made for fast samples takes a long one for lost data, or cuts its interval short.
/// In a log it is a measurement of all its interval: a hole in the data has an event of its own.
fn parts(time: Micros, increment: &ImuIncrement, longest: Micros) -> impl Iterator<Item = (Micros, ImuIncrement)> {
    let interval = increment.interval;
    let count = interval.0.div_ceil(longest.0).max(1);
    let share = 1.0 / count as f64;
    let end = move |part: u64| interval.0 * part / count;
    let (angle, velocity) = (increment.angle * share, increment.velocity * share);
    (0..count).map(move |part| {
        let increment = ImuIncrement {
            angle,
            velocity,
            interval: Micros(end(part + 1) - end(part)),
        };
        (Micros(time.0.saturating_sub(interval.0 - end(part + 1))), increment)
    })
}

/// The components of `vector` in the unit `U`, which must be the one that its filter documents.
fn components<U: UnitOf<Q>, F: Frame, Q: Quantity>(vector: Vec3<F, Q>) -> [f32; 3] {
    vector.get::<U>().cast::<f32>().into()
}

/// The vector with `components` in the unit `U`, which must be the one that its filter documents.
fn vector<U: UnitOf<Q>, F: Frame, Q: Quantity>(components: [f32; 3]) -> Vec3<F, Q> {
    Vec3::from_si(Vector3::from(components.map(f64::from)).map(U::to_si))
}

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
    let [_, _, vertical] = fix.position_covariance.standard_deviations::<length::meter>();
    Ok(FixPosition {
        place: Geodetic::from_ecef(&fix.position)?,
        horizontal_sigma: scale * horizontal_deviation(&fix.position_covariance),
        vertical_sigma: scale * vertical,
    })
}

/// The velocity of a fix, as receivers give it.
struct VelocityOfFix {
    /// Zero downwards if the receiver did not measure that.
    velocity: Vec3<Ned, LinearVelocity>,
    /// The standard deviation along north and along east, in m/s.
    horizontal_sigma: f64,
    /// The standard deviation along down, in m/s, if the receiver measured that.
    vertical_sigma: Option<f64>,
}

/// The velocity of `fix`, if it has one, with its standard deviations multiplied by `scale`.
fn fix_velocity(fix: &GnssFix, scale: f64) -> Result<Option<VelocityOfFix>, NavError> {
    Ok(match &fix.velocity {
        FixVelocity::None => None,
        FixVelocity::Ground {
            north,
            east,
            covariance,
        } => Some(VelocityOfFix {
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(
                north.get::<velocity::meter_per_second>(),
                east.get::<velocity::meter_per_second>(),
                0.0,
            ),
            horizontal_sigma: scale * horizontal_deviation(covariance),
            vertical_sigma: None,
        }),
        FixVelocity::Full { velocity, covariance } => {
            let [_, _, vertical] = covariance.standard_deviations::<velocity::meter_per_second>();
            Some(VelocityOfFix {
                velocity: Geodetic::from_ecef(&fix.position)?.ned_to_ecef().inverse() * *velocity,
                horizontal_sigma: scale * horizontal_deviation(covariance),
                vertical_sigma: Some(scale * vertical),
            })
        }
    })
}

/// The standard deviation along north and along east, in the SI unit: the root of the mean of the two
/// variances.
fn horizontal_deviation<Q: Quantity, const D: usize>(covariance: &Covariance<Ned, Q, D>) -> f64 {
    let covariance = covariance.si();
    f64::midpoint(covariance[(0, 0)], covariance[(1, 1)]).sqrt()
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
/// the parts that have one. It counts as rejected if any part was, and else as what became of the first.
fn report_of(measured_at: Micros, kind: MeasurementKind, tests: &[Test]) -> MeasurementReport {
    let mut tested = None;
    for test in tests {
        if let Test::Accepted((nis, numbers)) | Test::Rejected((nis, numbers)) = test {
            let (sum, total) = tested.unwrap_or((0.0, 0));
            tested = Some((sum + nis, total + numbers));
        }
    }
    let rejected = tests.iter().any(|test| matches!(test, Test::Rejected(_)));
    let outcome = match tests.first() {
        _ if rejected => Outcome::Rejected,
        Some(Test::Accepted(_)) => Outcome::Accepted,
        Some(Test::Adopted) => Outcome::Forced,
        _ => Outcome::Unused,
    };
    MeasurementReport {
        measured_at,
        kind,
        nis: tested.map(|(nis, _)| nis),
        degrees_of_freedom: tested.map_or(0, |(_, numbers)| numbers),
        outcome,
    }
}
