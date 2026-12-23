//! Why a vehicle doesn't know its start state yet.

use core::fmt;

use uom::si::acceleration::meter_per_second_squared;
use uom::si::angle::degree;
use uom::si::angular_velocity::degree_per_second;
use uom::si::f64::{Angle, Length, MagneticFluxDensity, Velocity};
use uom::si::length::meter;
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
    /// No IMU data have come for half a second.
    ImuSilent {
        /// Since when.
        since: Micros,
    },
    /// The IMU shows no movement, but the velocity of a fix or the mean of the last ones says that the vehicle has this
    /// speed, as in smooth, straight flight.
    MovingByGnss(Velocity),
    /// Gravity points this much elsewhere along the body axes than when the vehicle came to stand, so it tilts slowly.
    /// If it doesn't, the bias of the accelerometer has changed, as when that warms up.
    Tilted(Angle),
    /// GNSS says that the vehicle is this far from where it came to stand, so it drifts.
    Displaced(Length),
    /// The magnetic field has changed by this much since the vehicle came to stand. So it turns slowly, or something
    /// nearby has moved or been switched on.
    FieldChanged(MagneticFluxDensity),
    /// The positions of the last fixes are further apart than their errors explain, one of them by this much from the
    /// others. Either that fix is wrong, or the vehicle flies.
    FixesDisagree(Length),
    /// The vehicle stands, but not for long enough.
    Time {
        /// Since when.
        since: Micros,
    },
    /// No fix has come in the last 10 s, or since the vehicle stands if that is shorter.
    Fix,
    /// The barometer hasn't measured in the last 10 s, or since the vehicle stands if that is shorter.
    BaroSample,
    /// Nobody said which way the Earth's magnetic field points here:
    /// [`InsConfig::magnetic_field`](crate::InsConfig::magnetic_field) is `None`. Without it there is no heading, unless
    /// the [caller states one](crate::AlignmentConfig::heading).
    MagneticModel,
    /// The magnetometer hasn't measured in the last 10 s, or since the vehicle stands if that is shorter.
    MagSample,
    /// The Earth's field is so weak along the ground, as near a magnetic pole, that not even a magnetometer without a
    /// bias would show the heading.
    FieldTooWeak {
        /// The standard deviation that the heading would have with this magnetometer.
        sigma: Angle,
    },
    /// The [bias](crate::BiasSigmas::mag) that the magnetometer is said to have is too large to show the heading here.
    /// With a smaller one there would be a heading.
    MagBiasTooLarge {
        /// The standard deviation that the heading would have.
        sigma: Angle,
    },
    /// The strength of the field isn't that of the Earth's. Either something nearby disturbs it, like steel, a magnet or
    /// a current, or the magnetometer needs a calibration: its bias is larger than [stated](crate::BiasSigmas::mag).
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
            Self::ImuSilent { since } => write!(f, "no IMU data since {:.1} s", since.as_seconds()),
            Self::MovingByGnss(speed) => {
                write!(
                    f,
                    "the vehicle moves: GNSS says at {:.1} m/s",
                    speed.get::<meter_per_second>()
                )
            }
            Self::Tilted(angle) => write!(
                f,
                "the vehicle moves: it has tilted by {:.1} deg since it came to stand",
                angle.get::<degree>()
            ),
            Self::Displaced(distance) => write!(
                f,
                "the vehicle moves: GNSS says that it is {:.0} m from where it came to stand",
                distance.get::<meter>()
            ),
            Self::FieldChanged(change) => write!(
                f,
                "the magnetic field has changed by {:.1} uT since the vehicle came to stand: it turns, or something \
                 nearby does",
                change.get::<microtesla>()
            ),
            Self::FixesDisagree(distance) => write!(
                f,
                "the last GNSS fixes don't agree: one is {:.0} m from the others",
                distance.get::<meter>()
            ),
            Self::Time { since } => write!(f, "the vehicle stands only since {:.1} s", since.as_seconds()),
            Self::Fix => write!(f, "no GNSS fix in the last 10 s of its rest"),
            Self::BaroSample => write!(f, "nothing from the barometer in the last 10 s of its rest"),
            Self::MagneticModel => write!(f, "no heading: the Earth's magnetic field here isn't known"),
            Self::MagSample => write!(
                f,
                "no heading: nothing from the magnetometer in the last 10 s of its rest"
            ),
            Self::FieldTooWeak { sigma } => write!(
                f,
                "no heading: the Earth's magnetic field is so weak along the ground that it would be uncertain by \
                 {:.0} deg",
                sigma.get::<degree>()
            ),
            Self::MagBiasTooLarge { sigma } => write!(
                f,
                "no heading: with the bias that the magnetometer is said to have, it would be uncertain by {:.0} deg",
                sigma.get::<degree>()
            ),
            Self::Disturbed { horizontal, vertical } => write!(
                f,
                "no heading: the magnetic field is {:+.1} uT too strong along the ground and {:+.1} uT along down, so \
                 something nearby disturbs it, or the magnetometer needs a calibration",
                horizontal.get::<microtesla>(),
                vertical.get::<microtesla>()
            ),
        }
    }
}

/// All that an [`Alignment`](crate::Alignment) lacks. It is never empty. While the vehicle doesn't stand, nothing else
/// is looked at, and the reason for that is the only one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NotAligned {
    /// Why the vehicle isn't said to stand, or its rest isn't enough yet.
    pub(super) standing: Option<Missing>,
    /// Whether it lacks a [`Missing::Fix`].
    pub(super) fix: bool,
    /// Why it has no heading.
    pub(super) heading: Option<Missing>,
    /// Whether it lacks a [`Missing::BaroSample`].
    pub(super) baro_sample: bool,
}

impl NotAligned {
    /// The vehicle doesn't stand.
    pub(super) const fn because(reason: Missing) -> Self {
        Self {
            standing: Some(reason),
            fix: false,
            heading: None,
            baro_sample: false,
        }
    }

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
