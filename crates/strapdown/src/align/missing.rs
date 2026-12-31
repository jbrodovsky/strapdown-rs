//! Why a vehicle doesn't know its start state yet.

use core::fmt;

use uom::si::acceleration::meter_per_second_squared;
use uom::si::angle::degree;
use uom::si::angular_velocity::degree_per_second;
use uom::si::f64::{Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use uom::si::length::meter;
use uom::si::magnetic_flux_density::microtesla;
use uom::si::velocity::meter_per_second;

use super::excess::ExcessNoise;
use super::rest::{HEARD_ENOUGH, STOOD_ENOUGH};
use crate::units::degree_per_hour;
use crate::{ImuId, ImuTrouble, Micros, Movement, SourceId};

/// A movement that the IMU doesn't show, as in smooth, straight flight or in a slow turn. Something else does.
///
/// It prints as what goes on after "the vehicle seems to move:".
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HiddenMovement {
    /// The velocity of a fix, or the mean of the last ones, says that the vehicle has this speed.
    Speed(Velocity),
    /// Gravity points this much elsewhere along the body axes than when the vehicle came to stand, so it tilts slowly.
    /// If it doesn't, the bias of the accelerometer has changed, as when that warms up.
    Tilt(Angle),
    /// The fixes say that the vehicle is this far from where it came to stand, so it drifts.
    Distance(Length),
    /// The magnetic field has changed by this much since the vehicle came to stand. So it turns slowly, or something
    /// nearby has moved or been switched on.
    FieldChange(MagneticFluxDensity),
    /// The [other source](crate::HeadingOrigin::Other) that the heading comes from says that the vehicle has turned by this
    /// much since it came to stand.
    Turn(Angle),
}

/// Why what a sensor measured isn't enough for a start.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SensorProblem {
    /// Nothing has come from it in the last 5 s.
    Silent,
    /// It hasn't been heard [for long enough](crate::align#how-long-a-sensor-has-to-be-heard), only for so many full
    /// seconds.
    HeardFor(Micros),
    /// What it measured within one second is [this far off](crate::align#a-measurement-that-is-far-off) the rest of the
    /// last 10 s. The magnetometer never has this problem, because there it is a
    /// [change of the field](HiddenMovement::FieldChange).
    Disagrees(Length),
    /// The same for a source of headings.
    DisagreesOnHeading(Angle),
    /// The same for the velocities of a [vehicle that moves](crate::align::moving): one of them is this far off what the IMU
    /// and the others say.
    DisagreesOnVelocity(Velocity),
}

/// One thing that an [`Alignment`](crate::Alignment) lacks, and why.
///
/// It prints as a sentence for whoever waits for the vehicle.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Missing {
    /// The previous solution did not provide usable uncertainty for a stated position or heading.
    RestartUncertainty,
    /// There haven't been 2 s of IMU data yet since the start, a gap or a sample that couldn't be used.
    ImuData,
    /// The IMU shows that the vehicle moves, or did within the last 2 s. If it stands, compare these numbers with the
    /// [limits](crate::AlignmentConfig::limits).
    Moving(Movement),
    /// The IMU is noisier than [allowed](crate::AlignmentConfig::most_noise). The vehicle would be said to stand
    /// otherwise. Either the stated noise is too small, or the IMU is broken, or something shakes it.
    TooNoisy(ExcessNoise),
    /// No IMU data have come for half a second.
    ImuSilent {
        /// Since when.
        since: Micros,
    },
    /// One of [several IMUs](crate::RedundantAlignment#what-it-checks) contradicts the others.
    Imu {
        /// Which one.
        imu: ImuId,
        /// What is wrong with it.
        trouble: ImuTrouble,
    },
    /// The IMU shows no movement, but something else does.
    HiddenMovement(HiddenMovement),
    /// The vehicle stands, but not for long enough.
    Time {
        /// For how long.
        stood: Micros,
        /// Why it had to start over, if it did because of this.
        after: Option<HiddenMovement>,
    },
    /// There are no fixes of GNSS that a start could rest on. If they [disagree](SensorProblem::Disagrees), one of them is
    /// wrong, or the vehicle flies.
    Fixes(SensorProblem),
    /// The same, if the position is to come from [another source](crate::PositionOrigin::Other).
    Positions {
        /// The source.
        source: SourceId,
        /// What is wrong with its positions.
        problem: SensorProblem,
    },
    /// There are fixes, but none has a velocity, which the start of a [vehicle that moves](crate::align::moving) rests on.
    Velocities,
    /// There are no solutions of the [carrier](crate::align::transfer) that a start could rest on. If they
    /// [disagree](SensorProblem::DisagreesOnVelocity), the vehicle doesn't sit on the carrier as the [`Mount`](crate::Mount) says.
    Carrier(SensorProblem),
    /// There are no samples of the barometer that a start could rest on.
    BaroSamples(SensorProblem),
    /// There are no headings that a start could rest on, if they are to come from
    /// [another source](crate::HeadingOrigin::Other) than the magnetometer.
    Headings {
        /// The source.
        source: SourceId,
        /// What is wrong with its headings.
        problem: SensorProblem,
    },
    /// The headings of that source are too uncertain by its own account. The limit is 30 degrees.
    HeadingTooUncertain {
        /// The source.
        source: SourceId,
        /// The standard deviation that it states.
        sigma: Angle,
    },
    /// Nobody said which way the Earth's magnetic field points here:
    /// [`InsConfig::magnetic_field`](crate::InsConfig::magnetic_field) is `None`. Without it there is no heading, unless
    /// it comes [from elsewhere](crate::AlignmentConfig::heading_from).
    MagneticModel,
    /// There are no samples of the magnetometer that a heading could rest on.
    MagSamples(SensorProblem),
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
    /// The [bias](crate::BiasSigmas::gyro) that the gyroscope is said to have, or its noise so far, is too large to show how the
    /// Earth turns, from which [the heading](crate::align#a-heading-from-the-rotation-of-the-earth) is to come. If it is the
    /// noise, more time at rest helps.
    GyroTooCoarse {
        /// The standard deviation that the heading would have.
        sigma: Angle,
    },
    /// The rate of turn isn't that of the Earth. Either the vehicle turns slowly, or the bias of the gyroscope is larger than
    /// [stated](crate::BiasSigmas::gyro).
    NotTheEarthRate {
        /// How much faster it is along the ground.
        horizontal: AngularVelocity,
        /// How much faster it is about down.
        vertical: AngularVelocity,
    },
    /// The vehicle hasn't [sped up, braked or turned](crate::align::moving#what-the-vehicle-has-to-do) enough yet to show its
    /// heading.
    HeadingHidden {
        /// The standard deviation that the heading would have. It is about 104 degrees if nothing is known.
        sigma: Angle,
    },
}

impl fmt::Display for HiddenMovement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Speed(speed) => write!(f, "GNSS says at {:.1} m/s", speed.get::<meter_per_second>()),
            Self::Tilt(angle) => write!(
                f,
                "it has tilted by {:.1} deg since it came to stand",
                angle.get::<degree>()
            ),
            Self::Distance(distance) => write!(
                f,
                "its fixes say that it is {:.*} m from where it came to stand",
                decimals(*distance),
                distance.get::<meter>()
            ),
            Self::FieldChange(change) => write!(
                f,
                "the magnetic field has changed by {:.1} uT since it came to stand, so it turns, or something nearby has \
                 moved",
                change.get::<microtesla>()
            ),
            Self::Turn(angle) => write!(
                f,
                "its heading has turned by {:.1} deg since it came to stand",
                angle.get::<degree>()
            ),
        }
    }
}

impl Missing {
    /// The movement that the IMU didn't show, if it is one.
    pub(super) const fn hidden_movement(self) -> Option<HiddenMovement> {
        match self {
            Self::HiddenMovement(movement) => Some(movement),
            _ => None,
        }
    }
}

const fn full_seconds(time: Micros) -> u64 {
    time.0 / 1_000_000
}

/// With how many decimals a distance is said. Motion capture finds a few centimetres, which aren't "0 m".
fn decimals(distance: Length) -> usize {
    if distance.get::<meter>() < 10.0 { 2 } else { 0 }
}

impl SensorProblem {
    /// Says it of `sensor`.
    fn write_for(self, f: &mut fmt::Formatter<'_>, sensor: &dyn fmt::Display) -> fmt::Result {
        let needed = full_seconds(HEARD_ENOUGH);
        match self {
            Self::Silent => write!(f, "nothing from {sensor} in the last {needed} s"),
            Self::HeardFor(heard) => write!(
                f,
                "{sensor} has been heard for only {} s, and has to be for {needed} s, at least once every {needed} s",
                full_seconds(heard)
            ),
            Self::Disagrees(distance) => write!(
                f,
                "{sensor} disagrees with itself: for a moment it was {:.*} m off the rest of the last {} s",
                decimals(distance),
                distance.get::<meter>(),
                full_seconds(STOOD_ENOUGH)
            ),
            Self::DisagreesOnHeading(angle) => write!(
                f,
                "{sensor} disagrees with itself: for a moment it was {:.0} deg off the rest of the last {} s",
                angle.get::<degree>(),
                full_seconds(STOOD_ENOUGH)
            ),
            Self::DisagreesOnVelocity(speed) => write!(
                f,
                "a velocity from {sensor} is {:.1} m/s off what the IMU and the others say",
                speed.get::<meter_per_second>()
            ),
        }
    }
}

impl fmt::Display for Missing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RestartUncertainty => write!(f, "state the position or heading and its uncertainty again"),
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
            Self::TooNoisy(excess) => write!(f, "the IMU is too noisy: the noise of {excess}"),
            Self::ImuSilent { since } => write!(f, "no IMU data since {:.1} s", since.as_seconds()),
            Self::Imu { imu, trouble } => match trouble {
                ImuTrouble::Silent => write!(f, "nothing usable from IMU {}, but from another one", imu.0),
                ImuTrouble::Disagrees => write!(f, "IMU {} contradicts the others", imu.0),
            },
            Self::HiddenMovement(movement) => write!(f, "the vehicle seems to move: {movement}"),
            Self::Time { stood, after } => {
                let (stood, needed) = (full_seconds(*stood), full_seconds(STOOD_ENOUGH));
                write!(f, "the vehicle has stood for only {stood} s, and has to for {needed} s")?;
                after.map_or(Ok(()), |movement| write!(f, ", after it seemed to move: {movement}"))
            }
            Self::Fixes(problem) => problem.write_for(f, &"GNSS"),
            Self::Positions { source, problem } => problem.write_for(f, &format_args!("position source {}", source.0)),
            Self::Carrier(problem) => problem.write_for(f, &"the carrier"),
            Self::Velocities => write!(f, "the fixes have no velocity"),
            Self::BaroSamples(problem) => problem.write_for(f, &"the barometer"),
            Self::Headings { source, problem } => {
                write!(f, "no heading: ")?;
                problem.write_for(f, &format_args!("heading source {}", source.0))
            }
            Self::HeadingTooUncertain { source, sigma } => write!(
                f,
                "no heading: heading source {} says that it is uncertain by {:.0} deg",
                source.0,
                sigma.get::<degree>()
            ),
            Self::MagneticModel => write!(f, "no heading: the Earth's magnetic field here isn't known"),
            Self::MagSamples(problem) => {
                write!(f, "no heading: ")?;
                problem.write_for(f, &"the magnetometer")
            }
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
            Self::GyroTooCoarse { sigma } => write!(
                f,
                "no heading: the gyroscope is too coarse to find north from the Earth's rotation, which would be uncertain \
                 by {:.0} deg",
                sigma.get::<degree>()
            ),
            Self::NotTheEarthRate { horizontal, vertical } => write!(
                f,
                "no heading: the rate of turn is {:+.1} deg/h off that of the Earth along the ground and {:+.1} deg/h about \
                 down, so the vehicle turns, or the bias of the gyroscope is larger than stated",
                horizontal.get::<degree_per_hour>(),
                vertical.get::<degree_per_hour>()
            ),
            Self::HeadingHidden { sigma } => write!(
                f,
                "no heading: it is uncertain by {:.0} deg until the vehicle speeds up, brakes or turns more",
                sigma.get::<degree>()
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
    /// Why it has no position.
    pub(super) fixes: Option<Missing>,
    /// Why it has no heading.
    pub(super) heading: Option<Missing>,
    /// What is wrong with the [`Missing::BaroSamples`].
    pub(super) baro_samples: Option<SensorProblem>,
}

impl NotAligned {
    /// Only this is missing. An [`Aligner`](crate::Aligner) of one's own says so with it.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::{Missing, NotAligned, SensorProblem, SourceId};
    ///
    /// let source = SourceId(3);
    /// let problem = SensorProblem::Silent;
    /// let missing = NotAligned::because(Missing::Headings { source, problem }).and(Missing::Positions { source, problem });
    /// assert_eq!(
    ///     missing.to_string(),
    ///     "nothing from position source 3 in the last 5 s; no heading: nothing from heading source 3 in the last 5 s"
    /// );
    /// ```
    pub const fn because(reason: Missing) -> Self {
        let nothing = Self {
            standing: None,
            fixes: None,
            heading: None,
            baro_samples: None,
        };
        nothing.and(reason)
    }

    /// This is missing, too. There is one reason each for the rest, the position, the heading and the barometer, in this
    /// order. A second one for the same takes the place of the first.
    #[must_use]
    pub const fn and(mut self, reason: Missing) -> Self {
        match reason {
            Missing::ImuData
            | Missing::RestartUncertainty
            | Missing::Moving(_)
            | Missing::TooNoisy(_)
            | Missing::ImuSilent { .. }
            | Missing::Imu { .. }
            | Missing::HiddenMovement(_)
            | Missing::Time { .. } => self.standing = Some(reason),
            Missing::Fixes(_) | Missing::Positions { .. } | Missing::Velocities | Missing::Carrier(_) => {
                self.fixes = Some(reason);
            }
            Missing::BaroSamples(problem) => self.baro_samples = Some(problem),
            Missing::Headings { .. }
            | Missing::HeadingTooUncertain { .. }
            | Missing::MagneticModel
            | Missing::MagSamples(_)
            | Missing::FieldTooWeak { .. }
            | Missing::MagBiasTooLarge { .. }
            | Missing::Disturbed { .. }
            | Missing::GyroTooCoarse { .. }
            | Missing::NotTheEarthRate { .. }
            | Missing::HeadingHidden { .. } => self.heading = Some(reason),
        }
        self
    }

    /// Each thing that is missing, once.
    pub fn reasons(&self) -> impl Iterator<Item = Missing> {
        let baro_samples = self.baro_samples.map(Missing::BaroSamples);
        [self.standing, self.fixes, self.heading, baro_samples]
            .into_iter()
            .flatten()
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
