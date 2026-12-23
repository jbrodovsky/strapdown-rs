//! The parts of the autopilot that a config chooses: the path law and the attitude controller.
//!
//! An [`Autopilot`](strapdown_autopilot::Autopilot) is generic over its parts, so each kind of part is an `enum` that
//! is a part itself, as [`AnyIns`](crate::replay::AnyIns) is for the estimator. That way the program has one flight for
//! each vehicle, and not one for each combination.

use std::f64::consts::FRAC_PI_2;

use strapdown::nalgebra::Vector3;
use strapdown::{Body, TorqueVector, Vec3};
use strapdown_autopilot::orientate::vehicle::path::{
    CourseSetpoint, IntegralLineOfSight, LineOfSight, PathState, PurePursuit, VectorField,
};
use strapdown_autopilot::orientate::{Guidance, GuidanceError};
use strapdown_autopilot::regulate::geometric::{AttitudeController, AttitudeReference, AttitudeState};
use strapdown_autopilot::regulate::{ControlError, Controller};
use strapdown_autopilot::{AttitudeLaw, PathLaws, PidAttitude};

use super::error::{FlightError, Section};
use crate::config::GuidanceConfig;

/// A path law that was chosen when the program ran.
#[derive(Clone, Copy, Debug)]
pub(super) enum AnyCourseLaw {
    VectorField(VectorField<f64>),
    LineOfSight(LineOfSight<f64>),
    IntegralLineOfSight(IntegralLineOfSight<f64>),
    PurePursuit(PurePursuit<f64>),
}

impl AnyCourseLaw {
    /// The law that `config` asks for. A setting that it doesn't have comes from `defaults`.
    pub(super) fn new(config: &GuidanceConfig, defaults: &PathLaws) -> Result<Self, FlightError> {
        let section = Section::new("[guidance]");
        // The laws refuse such a number too, but don't say which one it was.
        let setting = |key: &str, number: Option<f64>, default: f64| {
            number.map_or(Ok(default), |number| section.more_than_zero(key, number))
        };
        let law = match *config {
            GuidanceConfig::VectorField {
                approach_angle_deg,
                gain_per_m,
            } => {
                let default = &defaults.vector_field;
                let angle = approach_angle_deg.map(f64::to_radians);
                let angle = setting("approach_angle_deg", angle, default.approach_angle())?;
                if angle > FRAC_PI_2 {
                    return Err(section.refuse("approach_angle_deg: it must be 90 or less"));
                }
                let gain = setting("gain_per_m", gain_per_m, default.gain())?;
                VectorField::new(angle, gain).map(Self::VectorField)
            }
            GuidanceConfig::LineOfSight { lookahead_m } => {
                let default = &defaults.line_of_sight;
                let lookahead = setting("lookahead_m", lookahead_m, default.lookahead())?;
                LineOfSight::new(lookahead).map(Self::LineOfSight)
            }
            GuidanceConfig::IntegralLineOfSight {
                lookahead_m,
                integral_gain_m_s,
            } => {
                let default = &defaults.integral_line_of_sight;
                let lookahead = setting("lookahead_m", lookahead_m, default.lookahead())?;
                let gain = setting("integral_gain_m_s", integral_gain_m_s, default.integral_gain())?;
                IntegralLineOfSight::new(lookahead, gain).map(Self::IntegralLineOfSight)
            }
            GuidanceConfig::PurePursuit { lookahead_m } => {
                let default = &defaults.pure_pursuit;
                let lookahead = setting("lookahead_m", lookahead_m, default.lookahead())?;
                PurePursuit::new(lookahead).map(Self::PurePursuit)
            }
        };
        law.map_err(|error| section.refuse(error))
    }
}

impl Guidance for AnyCourseLaw {
    type Scalar = f64;
    type State = PathState<f64>;
    type Setpoint = CourseSetpoint<f64>;

    fn update(&mut self, state: &PathState<f64>, time_step: f64) -> Result<CourseSetpoint<f64>, GuidanceError> {
        match self {
            Self::VectorField(law) => law.update(state, time_step),
            Self::LineOfSight(law) => law.update(state, time_step),
            Self::IntegralLineOfSight(law) => law.update(state, time_step),
            Self::PurePursuit(law) => law.update(state, time_step),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::VectorField(law) => law.reset(),
            Self::LineOfSight(law) => law.reset(),
            Self::IntegralLineOfSight(law) => law.reset(),
            Self::PurePursuit(law) => law.reset(),
        }
    }
}

/// An attitude controller that was chosen when the program ran.
#[derive(Clone, Debug)]
pub(super) enum AnyAttitudeLaw {
    Geometric(AttitudeController<f64>),
    Pid(PidAttitude),
}

impl Controller for AnyAttitudeLaw {
    type Scalar = f64;
    type Setpoint = AttitudeReference<f64>;
    type Measurement = AttitudeState<f64>;
    type Output = Vector3<f64>;

    fn update(
        &mut self,
        setpoint: &AttitudeReference<f64>,
        measurement: &AttitudeState<f64>,
        time_step: f64,
    ) -> Result<Vector3<f64>, ControlError> {
        match self {
            Self::Geometric(law) => law.update(setpoint, measurement, time_step),
            Self::Pid(law) => law.update(setpoint, measurement, time_step),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Geometric(law) => law.reset(),
            Self::Pid(law) => law.reset(),
        }
    }
}

impl AttitudeLaw for AnyAttitudeLaw {
    fn hold_integrals(&mut self, missing: &Vec3<Body, TorqueVector>) {
        match self {
            Self::Geometric(law) => law.hold_integrals(missing),
            Self::Pid(law) => law.hold_integrals(missing),
        }
    }
}
