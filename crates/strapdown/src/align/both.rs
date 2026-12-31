//! The start state of a vehicle, whether it stands or moves.

use super::moving::{MovingAlignment, MovingAlignmentConfig};
use super::{Aligner, Alignment, AlignmentConfig, ExcessNoise, HeadingOrigin, Missing, NotAligned, PositionOrigin};
use crate::{ImuId, InsConfig, Micros, NavError, NavSolution, SensorEvent, StartState};

/// Finds the start state of a vehicle, whether it stands or moves: an [`Alignment`] and a [`MovingAlignment`] in one.
///
/// While the vehicle stands, the start is that of the `Alignment`. While it moves, it is that of the `MovingAlignment`, once the
/// vehicle has [shown its heading](crate::align::moving#what-the-vehicle-has-to-do). If both have one, as when the vehicle has
/// just stopped, the one with the more certain heading counts.
///
/// So a vehicle whose heading nothing shows at rest needn't be told anything: it starts as soon as it has sped up or turned.
///
/// It takes as much memory as the two together. Both work on every event, and the search for a start costs as much as that of a
/// [`MovingAlignment`]: ask once a second, not at every sample.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Length, MagneticFluxDensity};
/// use strapdown::uom::si::{acceleration, angular_velocity, length, magnetic_flux_density};
/// use strapdown::{AlignmentConfig, BiasSigmas, HeadingOrigin, InsConfig, NavError, SelfAlignment};
///
/// /// For a vehicle without a magnetometer and a barometer.
/// fn alignment(ins: InsConfig) -> Result<SelfAlignment, NavError> {
///     let biases = BiasSigmas {
///         accel: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
///         gyro: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
///         baro: Length::new::<length::meter>(100.0),
///         mag: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
///     };
///     let config = AlignmentConfig {
///         heading_from: HeadingOrigin::EarthRate,
///         needs_barometer: false,
///         ..AlignmentConfig::new(&ins.noise, biases)
///     };
///     SelfAlignment::new(ins, config)
/// }
/// ```
#[derive(Clone, Debug)]
pub struct SelfAlignment<const FIXES: usize = 32> {
    at_rest: Alignment,
    moving: MovingAlignment<FIXES>,
}

impl<const FIXES: usize> SelfAlignment<FIXES> {
    /// An alignment for a vehicle whose filter will have the settings `ins`. On the way, the biases and the source of the position
    /// are those of `config`, and the heading of a start is good to [10 degrees](MovingAlignmentConfig::heading_limit).
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a number can't be used, and says which one.
    pub fn new(ins: InsConfig, config: AlignmentConfig) -> Result<Self, NavError> {
        let moving = MovingAlignmentConfig {
            position_from: config.position_from,
            ..MovingAlignmentConfig::new(config.biases)
        };
        Ok(Self {
            at_rest: Alignment::new(ins, config)?,
            moving: MovingAlignment::new(ins, moving)?,
        })
    }

    /// The part for a vehicle at rest, which knows for instance [how noisy the IMU is](Alignment::noise).
    pub const fn at_rest(&self) -> &Alignment {
        &self.at_rest
    }

    /// Takes the heading at rest from `origin` from now on, as [`Alignment::take_heading_from`] does. On the way, the heading comes
    /// from the movement.
    ///
    /// # Errors
    ///
    /// The same as those of [`Alignment::take_heading_from`].
    pub fn take_heading_from(&mut self, origin: HeadingOrigin) -> Result<(), NavError> {
        self.at_rest.take_heading_from(origin)
    }

    /// Which of the two sets of reasons helps whoever waits: at rest, what the rest lacks, and otherwise what the movement does.
    const fn more_useful(at_rest: NotAligned, moving: NotAligned) -> NotAligned {
        match at_rest.standing {
            Some(Missing::Moving(_) | Missing::HiddenMovement(_)) => moving,
            _ => at_rest,
        }
    }
}

impl<const FIXES: usize> Aligner for SelfAlignment<FIXES> {
    type Start = StartState;

    fn handle(&mut self, event: &SensorEvent) -> Result<(), NavError> {
        // Both have to see every event, even one that the other can't use.
        let at_rest = self.at_rest.handle(event);
        self.moving.handle(event).and(at_rest)
    }

    fn start(&self, now: Micros) -> Result<StartState, NotAligned> {
        match (self.at_rest.start(now), self.moving.start(now)) {
            (Ok(at_rest), Ok(moving)) if moving.sigmas.heading < at_rest.sigmas.heading => Ok(moving),
            (Ok(start), _) | (Err(_), Ok(start)) => Ok(start),
            (Err(at_rest), Err(moving)) => Err(Self::more_useful(at_rest, moving)),
        }
    }

    fn start_over(&mut self) {
        self.at_rest.start_over();
        self.moving.start_over();
    }

    fn start_over_after(&mut self, end: &NavSolution) {
        self.at_rest.start_over_after(end);
        self.moving.start_over();
        self.moving.take_positions_from(self.at_rest.position_from());
    }

    fn take_positions_from(&mut self, origin: PositionOrigin) {
        self.at_rest.take_positions_from(origin);
        self.moving.take_positions_from(origin);
    }

    fn position_from(&self) -> PositionOrigin {
        self.at_rest.position_from()
    }

    fn excess_noise(&self) -> Option<(ImuId, ExcessNoise)> {
        Aligner::excess_noise(&self.at_rest)
    }
}
