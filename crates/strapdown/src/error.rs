//! Errors returned by the navigation library.

use core::fmt;

use estimate::FilterError;

use crate::Micros;

/// Why a navigation operation failed.
///
/// The enum is `#[non_exhaustive]`: later versions may add variants without a breaking change.
///
/// # Examples
///
/// ```
/// use strapdown::NavError;
///
/// let error = NavError::NonFinite { what: "IMU increment" };
/// assert_eq!(error.to_string(), "IMU increment is not finite");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NavError {
    /// The filter refused a predict or update step.
    Filter(FilterError),
    /// An input holds a NaN or an infinity.
    NonFinite {
        /// The input that is not finite.
        what: &'static str,
    },
    /// A time does not follow on from the one before it.
    TimeMismatch {
        /// The time that was needed.
        expected: Micros,
        /// The time that was given.
        found: Micros,
    },
    /// A position is so close to the Earth's centre that latitude and height are meaningless.
    NearEarthCentre,
    /// No sensor has shown how the vehicle moves since this time, which is too long ago.
    NoMotion {
        /// The time of the last reading that did.
        since: Micros,
    },
    /// An input is finite but cannot be used.
    Invalid {
        /// The input that cannot be used.
        what: &'static str,
    },
}

impl fmt::Display for NavError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Filter(error) => write!(f, "filter: {error}"),
            Self::NonFinite { what } => write!(f, "{what} is not finite"),
            Self::TimeMismatch { expected, found } => {
                write!(f, "time mismatch: expected {} us, found {} us", expected.0, found.0)
            }
            Self::NearEarthCentre => write!(f, "position is too close to the Earth's centre"),
            Self::NoMotion { since } => write!(f, "no sensor has shown the motion since {} us", since.0),
            Self::Invalid { what } => write!(f, "invalid {what}"),
        }
    }
}

impl core::error::Error for NavError {}

impl From<FilterError> for NavError {
    fn from(error: FilterError) -> Self {
        Self::Filter(error)
    }
}

/// Checks that `number` is finite and not negative. An error calls it `what`.
pub(crate) fn check_zero_or_more(number: f64, what: &'static str) -> Result<(), NavError> {
    if !number.is_finite() {
        return Err(NavError::NonFinite { what });
    }
    if number < 0.0 {
        return Err(NavError::Invalid { what });
    }
    Ok(())
}

/// Checks that `number` is finite and more than zero. An error calls it `what`.
pub(crate) fn check_more_than_zero(number: f64, what: &'static str) -> Result<(), NavError> {
    check_zero_or_more(number, what)?;
    if number <= 0.0 {
        return Err(NavError::Invalid { what });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::NavError;
    use crate::Micros;
    use estimate::FilterError;
    use std::string::ToString;

    #[test]
    fn messages_say_what_went_wrong() {
        let cases = [
            (
                NavError::Filter(FilterError::Gated),
                "filter: measurement was gated out",
            ),
            (NavError::NonFinite { what: "IMU" }, "IMU is not finite"),
            (
                NavError::TimeMismatch {
                    expected: Micros(10),
                    found: Micros(12),
                },
                "time mismatch: expected 10 us, found 12 us",
            ),
            (NavError::NearEarthCentre, "position is too close to the Earth's centre"),
            (
                NavError::NoMotion { since: Micros(7) },
                "no sensor has shown the motion since 7 us",
            ),
            (NavError::Invalid { what: "interval" }, "invalid interval"),
        ];
        for (error, message) in cases {
            assert_eq!(error.to_string(), message);
        }
    }

    #[test]
    fn filter_errors_convert_and_it_is_an_error() {
        fn check(_: &dyn core::error::Error) {}
        let error = NavError::from(FilterError::NotPositiveDefinite);
        assert_eq!(error, NavError::Filter(FilterError::NotPositiveDefinite));
        check(&error);
    }
}
