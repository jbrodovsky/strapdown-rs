//! Why a vehicle doesn't know its start state yet.

use core::fmt;

use uom::si::acceleration::meter_per_second_squared;
use uom::si::angle::degree;
use uom::si::angular_velocity::degree_per_second;
use uom::si::f64::{Angle, MagneticFluxDensity, Velocity};
use uom::si::magnetic_flux_density::microtesla;
use uom::si::velocity::meter_per_second;

use crate::{Micros, Movement};

/// One thing that an [`Alignment`](crate::Alignment) lacks, and why.
///
/// It prints as a sentence for whoever waits for the vehicle.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Missing {
    /// There haven't been 2 s of IMU data yet since the start, a gap or a sample that couldn't be used.
    ImuData,
    /// The IMU shows that the vehicle moves, or did within the last 2 s. If it stands, compare these numbers with the
    /// [limits](crate::AlignmentConfig::limits).
    Moving(Movement),
    /// The IMU shows no movement, but GNSS says that the vehicle has this speed, as in smooth, straight flight.
    MovingByGnss(Velocity),
    /// The vehicle stands, but not for long enough.
    Time {
        /// Since when.
        since: Micros,
    },
    /// No fix has come since the vehicle stands.
    Fix,
    /// The barometer hasn't measured since the vehicle stands.
    BaroSample,
    /// Nobody said which way the Earth's magnetic field points here:
    /// [`InsConfig::magnetic_field`](crate::InsConfig::magnetic_field) is `None`. Without it there is no heading, unless
    /// the [caller states one](crate::AlignmentConfig::heading).
    MagneticModel,
    /// The magnetometer hasn't measured since the vehicle stands.
    MagSample,
    /// The Earth's field is too weak along the ground to show a heading, as near a magnetic pole.
    HeadingTooUncertain {
        /// The standard deviation that the heading would have.
        sigma: Angle,
    },
    /// The strength of the field isn't that of the Earth's, so something nearby disturbs it: steel, a magnet or a
    /// current.
    Disturbed {
        /// How much stronger it is along the ground.
        horizontal: MagneticFluxDensity,
        /// How much stronger it is along down.
        vertical: MagneticFluxDensity,
    },
}

impl fmt::Display for Missing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ImuData => write!(f, "there aren't 2 s of IMU data yet"),
            Self::Moving(movement) => write!(
                f,
                "the vehicle moves: its specific force changes by {:.3} m/s^2 and is {:.3} m/s^2 off gravity, and its \
                 rate of turn changes by {:.3} deg/s and is {:.3} deg/s",
                movement.accel_spread.get::<meter_per_second_squared>(),
                movement.accel_offset.get::<meter_per_second_squared>(),
                movement.gyro_spread.get::<degree_per_second>(),
                movement.gyro_mean.get::<degree_per_second>(),
            ),
            Self::MovingByGnss(speed) => {
                write!(
                    f,
                    "the vehicle moves: GNSS says at {:.1} m/s",
                    speed.get::<meter_per_second>()
                )
            }
            Self::Time { since } => write!(f, "the vehicle stands only since {:.1} s", since.as_seconds()),
            Self::Fix => write!(f, "no GNSS fix since the vehicle stands"),
            Self::BaroSample => write!(f, "nothing from the barometer since the vehicle stands"),
            Self::MagneticModel => write!(f, "no heading: the Earth's magnetic field here isn't known"),
            Self::MagSample => write!(f, "no heading: nothing from the magnetometer since the vehicle stands"),
            Self::HeadingTooUncertain { sigma } => write!(
                f,
                "no heading: the Earth's magnetic field is so weak along the ground that it would be uncertain by \
                 {:.0} deg",
                sigma.get::<degree>()
            ),
            Self::Disturbed { horizontal, vertical } => write!(
                f,
                "no heading: something nearby disturbs the magnetic field, which is {:+.1} uT too strong along the \
                 ground and {:+.1} uT along down",
                horizontal.get::<microtesla>(),
                vertical.get::<microtesla>()
            ),
        }
    }
}

/// All that an [`Alignment`](crate::Alignment) lacks. It is never empty.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NotAligned {
    /// Why the vehicle isn't said to stand, or not for long enough.
    pub(super) standing: Option<Missing>,
    /// Whether it lacks a [`Missing::Fix`].
    pub(super) fix: bool,
    /// Why it has no heading.
    pub(super) heading: Option<Missing>,
    /// Whether it lacks a [`Missing::BaroSample`].
    pub(super) baro_sample: bool,
}

impl NotAligned {
    /// Each thing that is missing, once.
    pub fn reasons(&self) -> impl Iterator<Item = Missing> {
        let fix = self.fix.then_some(Missing::Fix);
        let baro_sample = self.baro_sample.then_some(Missing::BaroSample);
        [self.standing, fix, self.heading, baro_sample].into_iter().flatten()
    }
}

impl fmt::Display for NotAligned {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, reason) in self.reasons().enumerate() {
            let separator = if index == 0 { "" } else { "; " };
            write!(f, "{separator}{reason}")?;
        }
        Ok(())
    }
}

impl core::error::Error for NotAligned {}
