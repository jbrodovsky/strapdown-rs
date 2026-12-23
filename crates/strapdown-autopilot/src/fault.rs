//! Why a part of the autopilot failed.

use core::fmt;

use orientate::GuidanceError;
use regulate::ControlError;
use strapdown::NavError;

/// Why a part of the autopilot failed: the error of the crate that found it, or what is wrong with a path or a
/// setting.
///
/// Each error of the crates becomes a fault with `?`.
///
/// # Examples
///
/// ```
/// use strapdown_autopilot::ControlFault;
/// use strapdown_autopilot::regulate::{ControlError, OutputLimits};
///
/// fn motor_limits(max: f64) -> Result<OutputLimits<f64>, ControlFault> {
///     Ok(OutputLimits::new(0.0, max)?)
/// }
///
/// let fault = motor_limits(f64::NAN).unwrap_err();
/// assert_eq!(fault, ControlFault::Control(ControlError::NonFinite));
/// assert_eq!(fault.to_string(), "control: non-finite value encountered");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlFault {
    /// A controller or the allocation failed.
    Control(ControlError),
    /// A guidance law failed.
    Guidance(GuidanceError),
    /// The navigation solution cannot be used.
    Navigation(NavError),
    /// There is no leg to follow, or it is one that cannot be flown. The text says what is wrong.
    Path(&'static str),
    /// The numbers that describe a vehicle, or how it should fly, cannot work. The text says which.
    Setting(&'static str),
    /// The vehicle needs its airspeed, and there is no reading, or only an old one.
    AirspeedMissing,
    /// The vehicle needs its airspeed, and doesn't believe what the sensor reads.
    AirspeedNotBelieved,
}

impl fmt::Display for ControlFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Control(error) => write!(f, "control: {error}"),
            Self::Guidance(error) => write!(f, "guidance: {error}"),
            Self::Navigation(error) => write!(f, "navigation: {error}"),
            Self::Path(reason) => write!(f, "path: {reason}"),
            Self::Setting(reason) => write!(f, "setting: {reason}"),
            Self::AirspeedMissing => write!(f, "airspeed: there is no reading, or only an old one"),
            Self::AirspeedNotBelieved => write!(f, "airspeed: the vehicle doesn't believe the reading"),
        }
    }
}

impl core::error::Error for ControlFault {}

impl From<ControlError> for ControlFault {
    fn from(error: ControlError) -> Self {
        Self::Control(error)
    }
}

impl From<GuidanceError> for ControlFault {
    fn from(error: GuidanceError) -> Self {
        Self::Guidance(error)
    }
}

impl From<NavError> for ControlFault {
    fn from(error: NavError) -> Self {
        Self::Navigation(error)
    }
}

#[cfg(test)]
mod tests {
    use super::ControlFault;
    use orientate::GuidanceError;
    use regulate::ControlError;
    use std::string::ToString;
    use strapdown::NavError;

    #[test]
    fn a_fault_says_which_part_failed_and_why() {
        let faults = [
            (
                ControlFault::from(ControlError::NotConverged),
                "control: iterative solver did not converge",
            ),
            (
                ControlFault::from(GuidanceError::NonFinite),
                "guidance: non-finite value encountered",
            ),
            (
                ControlFault::from(NavError::NonFinite { what: "position" }),
                "navigation: position is not finite",
            ),
            (
                ControlFault::Path("there is no leg to follow"),
                "path: there is no leg to follow",
            ),
            (
                ControlFault::AirspeedMissing,
                "airspeed: there is no reading, or only an old one",
            ),
            (
                ControlFault::AirspeedNotBelieved,
                "airspeed: the vehicle doesn't believe the reading",
            ),
            (
                ControlFault::Setting("mass isn't a positive number"),
                "setting: mass isn't a positive number",
            ),
        ];
        for (fault, message) in faults {
            assert_eq!(fault.to_string(), message);
        }
    }
}
