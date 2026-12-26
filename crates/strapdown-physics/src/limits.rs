//! The limits of actuators.

/// The closest number to `number` from `least` to `most`. A NaN stays one.
///
/// Not with `clamp`, which panics if a limit is a NaN, or if `least` is the larger one.
pub(crate) const fn within(number: f64, least: f64, most: f64) -> f64 {
    if number < least {
        least
    } else if number > most {
        most
    } else {
        number
    }
}

/// What an actuator makes of the command `asked`: the closest number that it can do.
///
/// A command that isn't finite gives a NaN, an infinite one too. So it isn't taken for a command to go to the limit, but
/// [`FlightDynamics::step`](crate::FlightDynamics::step) returns an error, and the vehicle stays as it was.
pub(crate) const fn command_within(asked: f64, least: f64, most: f64) -> f64 {
    if asked.is_finite() {
        within(asked, least, most)
    } else {
        f64::NAN
    }
}
