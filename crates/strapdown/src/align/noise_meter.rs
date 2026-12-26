//! How noisy an IMU is, whether the vehicle stands or not.
//!
//! The increments are averaged over parts of 20 ms, and each part is compared with the one before. White noise is
//! new in each of them. A vehicle that is pushed, swings or turns does nearly the same in both, so that its movement
//! cancels out.
//!
//! What lasts for a moment, such as a bump or a loose contact, is no noise either. So the median of the last hundred
//! differences counts, and not their mean.

use crate::standstill::ImuSum;
use crate::state::narrow;
use crate::{AccelNoise, GyroNoise, ImuIncrement, Micros};

/// How long the IMU data are averaged for one number.
const PART: Micros = Micros(20_000);
/// How many differences count. They take 2 s, as long as a [`Standstill`](crate::Standstill) looks back.
const DIFFERENCES: usize = 100;
/// The median of the squares of three independent numbers with a deviation of 1, added up.
const MEDIAN_OF_THREE: f64 = 2.365_973_884;

/// The white noise of an IMU, as densities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct WhiteNoise {
    pub(super) accel: AccelNoise,
    pub(super) gyro: GyroNoise,
}

/// The squares of the differences of two parts, over the variance that a density of 1 gives them. `f32` is enough for
/// a noise, and there are many of them.
#[derive(Clone, Copy, Debug)]
struct Squares {
    accel: f32,
    gyro: f32,
}

impl Squares {
    fn between(before: &ImuSum, after: &ImuSum) -> Self {
        // The variance of a mean is the square of the density over the duration.
        let variance = before.duration.as_seconds().recip() + after.duration.as_seconds().recip();
        let force = after.specific_force() - before.specific_force();
        let rate = after.rate() - before.rate();
        Self {
            accel: narrow(force.si().norm_squared() / variance),
            gyro: narrow(rate.si().norm_squared() / variance),
        }
    }
}

/// Measures the [`WhiteNoise`] of the last 2 s, or of the last hundred samples if there are fewer than 50 per second.
#[derive(Clone, Debug)]
pub(super) struct NoiseMeter {
    /// The part that isn't full yet, and the one before it.
    current: ImuSum,
    before: Option<ImuSum>,
    /// The newest differences, in no order. Those that are still to come are `None`.
    differences: [Option<Squares>; DIFFERENCES],
    /// The place of the oldest.
    oldest: usize,
}

impl NoiseMeter {
    pub(super) fn new() -> Self {
        Self {
            current: ImuSum::zero(),
            before: None,
            differences: [None; DIFFERENCES],
            oldest: 0,
        }
    }

    /// Takes in what the IMU measured next. The increments have to be usable, and to follow on from one another.
    pub(super) fn add(&mut self, increment: &ImuIncrement) {
        self.current.add(increment);
        if self.current.duration < PART {
            return;
        }
        if let Some(before) = &self.before {
            let difference = Squares::between(before, &self.current);
            if let Some(oldest) = self.differences.get_mut(self.oldest) {
                *oldest = Some(difference);
            }
            self.oldest = self.oldest.saturating_add(1) % DIFFERENCES;
        }
        self.before = Some(self.current);
        self.current = ImuSum::zero();
    }

    /// `None` until there are a hundred differences.
    pub(super) fn noise(&self) -> Option<WhiteNoise> {
        let mut accel = [0.0; DIFFERENCES];
        let mut gyro = [0.0; DIFFERENCES];
        for ((difference, accel), gyro) in self.differences.iter().zip(&mut accel).zip(&mut gyro) {
            let difference = (*difference)?;
            *accel = difference.accel;
            *gyro = difference.gyro;
        }
        Some(WhiteNoise {
            accel: AccelNoise::from_si(density(accel)),
            gyro: GyroNoise::from_si(density(gyro)),
        })
    }
}

fn density(mut squares: [f32; DIFFERENCES]) -> f64 {
    let (_, median, _) = squares.select_nth_unstable_by(DIFFERENCES / 2, f32::total_cmp);
    libm::sqrt(f64::from(*median) / MEDIAN_OF_THREE)
}
