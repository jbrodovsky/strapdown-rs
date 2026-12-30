//! The Allan deviation and its fit as JSON, for programs that plot them or use them.
//!
//! All numbers of an IMU are in SI units. Those of points from a datasheet are in the unit that the points have.

use serde::Serialize;
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::time;

use super::{AXES, AxisAllan, ImuAllan};
use crate::allan::{AllanFit, Amount, Kind, Lack};

/// The Allan deviations of an IMU that lay still.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ImuReport {
    /// How long the stretch without a gap is that it is from.
    pub duration_s: f64,
    /// How many samples the stretch has.
    pub samples: usize,
    /// Why the numbers mean nothing, if they don't: see [`ImuNoise::warning`](super::ImuNoise::warning).
    pub warning: Option<String>,
    /// Each axis of each sensor.
    pub axes: Vec<AxisReport>,
}

/// One axis of a sensor.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AxisReport {
    /// `accelerometer` or `gyroscope`.
    pub sensor: &'static str,
    /// `x`, `y` or `z`.
    pub axis: &'static str,
    /// The unit of the deviation: `m/s^2` or `rad/s`.
    pub unit: &'static str,
    /// The curve and its fit.
    #[serde(flatten)]
    pub curve: CurveReport,
}

/// A curve and its fit.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CurveReport {
    /// The curve.
    pub points: Vec<PointReport>,
    /// The density of the white noise, in the unit per root hertz.
    pub white_noise: TermReport,
    /// The bias instability, in the unit: the `B` of IEEE Std 952.
    pub bias_instability: TermReport,
    /// The floor that it gives the curve, `0.664` times it, if it was found. A datasheet calls this the bias instability.
    pub floor: Option<f64>,
    /// The random walk of the bias, in the unit per root second.
    pub bias_walk: TermReport,
    /// Where the fit is the farthest from the curve, if that is more than chance.
    pub misfit: Option<MisfitReport>,
}

/// The curve of the points of a plot, and the unit that `--unit` named for them.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PointsReport {
    /// The unit of the deviations, as after `--unit`, if it was given. Without it, nothing says what the numbers are in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit: Option<&'static str>,
    /// The curve and what was found in it, in that unit.
    #[serde(flatten)]
    pub curve: CurveReport,
}

/// A point of a curve.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct PointReport {
    /// The time that is averaged over.
    pub time_s: f64,
    /// The Allan deviation there.
    pub deviation: f64,
    /// Its standard deviation, as a share of it.
    pub uncertainty: f64,
    /// The deviation that the fit has there.
    pub fit: f64,
}

/// One kind of noise in a fit.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum TermReport {
    /// It was found.
    Found {
        /// How much there is.
        value: f64,
        /// The standard deviation of that, as a share of it.
        uncertainty: f64,
        /// The averaging time of the point that says the most about it.
        read_at_s: f64,
    },
    /// It was not found.
    NotFound {
        /// More than this would have shown, in 95 % of the cases.
        below: f64,
        /// What the curve lacks: `longer_times`, `shorter_times` or `certainty`.
        lacks: &'static str,
    },
}

/// Where a fit is the farthest from its curve.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct MisfitReport {
    /// The time that is averaged over.
    pub time_s: f64,
    /// The deviation there, divided by that of the fit.
    pub factor: f64,
}

fn seconds(time: Time) -> f64 {
    time.get::<time::second>()
}

impl TermReport {
    fn of(fit: &AllanFit, kind: Kind) -> Self {
        match fit.amount(kind) {
            Amount::Found { value, uncertainty } => Self::Found {
                value,
                uncertainty,
                read_at_s: fit.read_at(kind).map_or(0.0, seconds),
            },
            Amount::Below(below) => Self::NotFound {
                below,
                lacks: match fit.lacks(kind) {
                    Some(Lack::LongerTimes) => "longer_times",
                    Some(Lack::ShorterTimes) => "shorter_times",
                    _ => "certainty",
                },
            },
        }
    }
}

impl From<&AxisAllan> for CurveReport {
    fn from(AxisAllan { points, fit }: &AxisAllan) -> Self {
        let point = |point: &crate::allan::AllanPoint| PointReport {
            time_s: seconds(point.time),
            deviation: point.deviation(),
            uncertainty: point.uncertainty(),
            fit: fit.deviation(point.time),
        };
        Self {
            points: points.iter().map(point).collect(),
            white_noise: TermReport::of(fit, Kind::White),
            bias_instability: TermReport::of(fit, Kind::Instability),
            floor: fit.floor(),
            bias_walk: TermReport::of(fit, Kind::Walk),
            misfit: fit.noise().misfit.map(|misfit| MisfitReport {
                time_s: seconds(misfit.time),
                factor: misfit.factor,
            }),
        }
    }
}

impl From<&ImuAllan> for ImuReport {
    fn from(allan: &ImuAllan) -> Self {
        let named = |sensor, unit, axes| {
            let axes: &[AxisAllan; 3] = axes;
            AXES.into_iter().zip(axes).map(move |(axis, curve)| AxisReport {
                sensor,
                axis,
                unit,
                curve: curve.into(),
            })
        };
        Self {
            duration_s: seconds(allan.duration),
            samples: allan.samples,
            warning: allan.noise().warning(),
            axes: named("accelerometer", "m/s^2", &allan.accel)
                .chain(named("gyroscope", "rad/s", &allan.gyro))
                .collect(),
        }
    }
}
