//! An IMU that is noisier than it is said to be.

use core::fmt;

use super::Alignment;
use super::noise_meter::WhiteNoise;
use crate::{AccelNoise, BiasSigmas, GyroNoise, InsNoise, Movement, NavError};

/// How much the newest look counts in the average of the noise. There are five in a second, so it goes back about 5 s.
const SHARE_OF_THE_NEWEST: f64 = 0.04;

/// How many times the stated noise an IMU has.
///
/// It prints as what is said about it after "the noise of".
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExcessNoise {
    /// That of the accelerometer, over [`InsNoise::accel`]. 1 if it isn't noisier.
    pub accel: f64,
    /// That of the gyroscope, over [`InsNoise::gyro`]. 1 if it isn't noisier.
    pub gyro: f64,
}

impl fmt::Display for ExcessNoise {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { accel, gyro } = self;
        write!(
            f,
            "its gyroscope is {gyro:.1} times and that of its accelerometer {accel:.1} times the stated one"
        )
    }
}

impl ExcessNoise {
    /// What was `measured`, but never less than 1. A sensor that is said to have no noise has no excess.
    fn of(measured: &WhiteNoise, stated: &InsNoise) -> Self {
        let times = |measured: f64, stated: f64| {
            if stated > 0.0 {
                (measured / stated).max(1.0)
            } else {
                1.0
            }
        };
        Self {
            accel: times(measured.accel.si(), stated.accel.si()),
            gyro: times(measured.gyro.si(), stated.gyro.si()),
        }
    }

    /// This, moved a little towards `newest`.
    fn averaged_with(self, newest: Self) -> Self {
        let towards = |old: f64, new: f64| old + (new - old) * SHARE_OF_THE_NEWEST;
        Self {
            accel: towards(self.accel, newest.accel),
            gyro: towards(self.gyro, newest.gyro),
        }
    }

    /// The larger of the two.
    pub(super) const fn largest(&self) -> f64 {
        self.accel.max(self.gyro)
    }

    /// The noise with this excess.
    fn on(&self, stated: &InsNoise) -> InsNoise {
        InsNoise {
            accel: AccelNoise::from_si(stated.accel.si() * self.accel),
            gyro: GyroNoise::from_si(stated.gyro.si() * self.gyro),
            ..*stated
        }
    }

    /// `limits` with as much more room as [`Movement::limits`] gives for the excess.
    fn widen(&self, limits: &Movement, stated: &InsNoise, biases: &BiasSigmas) -> Movement {
        let usual = Movement::limits(stated, biases);
        let wider = Movement::limits(&self.on(stated), biases);
        Movement {
            accel_spread: limits.accel_spread * self.accel,
            accel_offset: limits.accel_offset + (wider.accel_offset - usual.accel_offset),
            gyro_spread: limits.gyro_spread * self.gyro,
            gyro_mean: limits.gyro_mean + (wider.gyro_mean - usual.gyro_mean),
        }
    }
}

impl Alignment {
    /// How much noisier than [stated](crate::InsConfig::noise) the IMU is, if the vehicle was only found to stand because
    /// [more noise is allowed](super::AlignmentConfig::most_noise). **Warn whoever flies it.**
    pub const fn excess_noise(&self) -> Option<ExcessNoise> {
        self.excess
    }

    /// The noise that the filter should be told: the stated one, with the [excess](Self::excess_noise) if there is any.
    pub fn noise(&self) -> InsNoise {
        self.excess.map_or(self.ins.noise, |excess| excess.on(&self.ins.noise))
    }

    /// Measures the noise, and averages it until the vehicle moves. Then lets the vehicle stand with a noisier IMU if it
    /// doesn't without, up to the limit. To be called with each new look of the standstill.
    pub(super) fn allow_for_noise(&mut self) {
        let was_standing = self.standing.is_ok();
        let before = self.measured.filter(|_| was_standing);
        self.measured = self
            .measured_excess()
            .map(|newest| before.map_or(newest, |before| before.averaged_with(newest)));
        let is_within = |movement: Movement| movement.is_within(&self.config.limits);
        let is_needed = (was_standing && self.excess.is_some()) || !self.standstill.movement().is_none_or(is_within);
        self.excess = self
            .measured
            .filter(|excess| is_needed && excess.largest() <= self.config.most_noise);
        self.standstill.set_limits(self.limits_with(self.excess));
        if !self.standstill.is_still() {
            self.excess = None;
        }
    }

    /// Whether the vehicle stands, and its IMU isn't noisier than allowed.
    pub(super) fn is_at_rest(&self) -> bool {
        self.standstill.is_still() && !self.is_too_noisy()
    }

    /// Whether more noise was measured than is allowed. The limits of the movement have room for some more than stated, so
    /// they don't show it. If no more than stated is allowed, only they count: by chance, half of all good IMUs seem to have
    /// a little more.
    fn is_too_noisy(&self) -> bool {
        let limit = self.config.most_noise;
        limit > 1.0 && self.measured.is_some_and(|measured| measured.largest() > limit)
    }

    /// The excess, if the vehicle would stand if that much was allowed.
    pub(super) fn excess_in_the_way(&self) -> Option<ExcessNoise> {
        if self.standstill.is_still() {
            return self.measured;
        }
        let excess = self.measured_excess()?;
        let limits = self.limits_with(Some(excess));
        let movement = self.standstill.movement()?;
        movement.is_within(&limits).then_some(excess)
    }

    fn measured_excess(&self) -> Option<ExcessNoise> {
        let measured = self.noise_meter.noise()?;
        Some(ExcessNoise::of(&measured, &self.ins.noise))
    }

    fn limits_with(&self, excess: Option<ExcessNoise>) -> Movement {
        let limits = self.config.limits;
        excess.map_or(limits, |excess| {
            excess.widen(&limits, &self.ins.noise, &self.config.biases)
        })
    }
}

/// Checks a limit of the noise.
pub(super) fn check_most_noise(limit: f64) -> Result<(), NavError> {
    let what = "most noise";
    if !limit.is_finite() {
        return Err(NavError::NonFinite { what });
    }
    if limit < 1.0 {
        return Err(NavError::Invalid { what });
    }
    Ok(())
}
