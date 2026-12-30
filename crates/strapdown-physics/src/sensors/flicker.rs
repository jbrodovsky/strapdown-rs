//! Flicker noise, whose Allan deviation is flat: how the bias of an inertial sensor wanders.

use rand_chacha::ChaCha12Rng;
use strapdown::nalgebra::Vector3;

use super::allan::gauss_markov_allan_variance;
use super::{gauss_markov_step, normals};

/// How many Gauss-Markov processes add up to the noise.
const PROCESSES: usize = 8;
/// The time constants of the processes, in seconds: each is four times the one before.
///
/// Processes with a standard deviation s and time constants that grow by a factor r have a sum whose two-sided spectral density is
/// about s^2 / (2 f ln r). That of flicker noise whose Allan deviation is A is A^2 / (4 f ln 2). They agree for
/// s = A sqrt(ln r / (2 ln 2)), so with r = 4, **the standard deviation of each process is the Allan deviation of the sum**.
const TIME_CONSTANTS: [f64; PROCESSES] = [1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0];
/// The time over which a filter's random walk has to change a bias by as much as the noise does, in seconds.
const FILTER_HORIZON: f64 = 100.0;

/// Flicker noise on three axes.
#[derive(Clone, Debug)]
pub(super) struct Flicker {
    /// The Allan deviation where it is flat.
    allan_deviation: f64,
    processes: [Vector3<f64>; PROCESSES],
}

impl Flicker {
    /// Noise with this Allan deviation, which has been going on for ever.
    pub(super) fn new(allan_deviation: f64, rng: &mut ChaCha12Rng) -> Self {
        Self {
            allan_deviation,
            processes: core::array::from_fn(|_| normals(rng) * allan_deviation),
        }
    }

    /// Goes on by `seconds`. Without any noise, it draws nothing.
    pub(super) fn step(&mut self, seconds: f64, rng: &mut ChaCha12Rng) {
        if self.allan_deviation <= 0.0 {
            return;
        }
        for (process, time_constant) in self.processes.iter_mut().zip(TIME_CONSTANTS) {
            let (kept, renewed) = gauss_markov_step(seconds, time_constant);
            *process = *process * kept + normals(rng) * (self.allan_deviation * libm::sqrt(renewed));
        }
    }

    /// The noise now.
    pub(super) fn now(&self) -> Vector3<f64> {
        self.processes.iter().sum()
    }
}

/// The standard deviation of the noise at any one time.
pub(super) fn deviation(allan_deviation: f64) -> f64 {
    allan_deviation * libm::sqrt(PROCESSES as f64)
}

/// The Allan variance of the noise, for averages over `seconds`. It is about flat from 10 s to an hour.
pub(super) fn allan_variance(allan_deviation: f64, seconds: f64) -> f64 {
    let of_one = TIME_CONSTANTS
        .iter()
        .map(|time_constant| gauss_markov_allan_variance(seconds / time_constant));
    allan_deviation * allan_deviation * of_one.sum::<f64>()
}

/// The density of the random walk that changes by as much as the noise within [`FILTER_HORIZON`].
pub(super) fn equivalent_walk(allan_deviation: f64) -> f64 {
    let changed: f64 = TIME_CONSTANTS
        .iter()
        .map(|time_constant| -2.0 * libm::expm1(-FILTER_HORIZON / time_constant))
        .sum();
    allan_deviation * libm::sqrt(changed / FILTER_HORIZON)
}

#[cfg(test)]
mod tests {
    use super::{Flicker, allan_variance, deviation, equivalent_walk};
    use crate::Seed;

    /// The exact Allan deviation of the sum, which is 1 for ideal flicker noise.
    #[test]
    fn the_allan_deviation_is_flat_from_10_s_to_an_hour() {
        for step in 0..=60 {
            // From 10 s to 3600 s.
            let seconds = 10.0 * 360_f64.powf(f64::from(step) / 60.0);
            let deviation = allan_variance(2.0, seconds).sqrt() / 2.0;
            assert!((deviation - 1.0).abs() < 0.05, "{seconds} s: {deviation}");
        }
    }

    /// The processes as they run have the deviation at any one time, and change as fast as they should.
    #[test]
    fn what_runs_is_what_was_worked_out() {
        let (mut square, mut change) = (0.0, 0.0);
        let runs = 4_000;
        for run in 0..runs {
            let mut rng = Seed::single(run).generator(0);
            let mut flicker = Flicker::new(2.0, &mut rng);
            let first = flicker.now();
            for _ in 0..10 {
                flicker.step(10.0, &mut rng);
            }
            square += flicker.now().norm_squared();
            change += (flicker.now() - first).norm_squared();
        }
        let per_axis = |sum: f64| (sum / (3.0 * runs as f64)).sqrt();
        assert!((per_axis(square) / deviation(2.0) - 1.0).abs() < 0.03);
        assert!((per_axis(change) / (equivalent_walk(2.0) * 10.0) - 1.0).abs() < 0.03);
    }
}
