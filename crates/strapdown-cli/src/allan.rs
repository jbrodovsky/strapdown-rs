//! The noise of a sensor that lies still, from its Allan variance.
//!
//! The Allan variance compares neighbouring averages of a signal: how much one over the time `t` differs from the
//! next, squared and halved, in the mean. Each kind of noise shows at another `t`:
//!
//! | Kind | Allan variance at `t` | What it is |
//! |---|---|---|
//! | White noise of density `n` | `n^2 / t` | averages out |
//! | Bias instability `b` | `(2 ln 2 / pi) b^2` | a floor that averaging doesn't get below |
//! | Random walk `k` of the bias | `k^2 t / 3` | grows with time |
//!
//! [`fit`] finds the three of them that add up to the curve of a signal, and says how sure it is.

use std::f64::consts::{LN_2, PI};
use std::iter;

use strapdown::nalgebra::{Matrix3, Vector3};

/// The least number of averages that a point of the curve needs.
const LEAST_AVERAGES: usize = 3;
/// The least number of samples in an average. Over fewer, the curve shows the low-pass filter of the sensor, or that an
/// importer has interpolated its samples.
const SHORTEST_AVERAGE: usize = 32;
/// The least number of points for a fit of three numbers.
const LEAST_POINTS: usize = 4;
/// How often the weights are worked out afresh from the last fit.
const ROUNDS: usize = 20;
/// How much larger the real standard deviations are than those of independent points. The points share their samples:
/// in simulated signals of 30 minutes to 8 hours, the errors were 1.3 to 2 times as large.
const DEPENDENCE: f64 = 1.5;
/// The largest relative standard deviation with which a number counts as found.
const LARGEST_UNCERTAINTY: f64 = 0.25;
/// A limit is where the logarithm of the likelihood has fallen by this much: for 95 % on one side, half the square of
/// 1.645, and more by the square of [`DEPENDENCE`].
const FALL_AT_LIMIT: f64 = 0.5 * 1.645 * 1.645 * DEPENDENCE * DEPENDENCE;
/// The least degrees of freedom of a point that can show a misfit. Its Allan deviation is then right to some 16 %.
const LEAST_FREEDOM_TO_TELL: f64 = 20.0;
/// How often the interval in which a limit lies is halved.
const HALVINGS: usize = 60;

/// A point of an Allan variance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AllanPoint {
    /// The time that is averaged over, in seconds.
    pub time: f64,
    /// The Allan variance there, in the square of the signal's unit.
    pub variance: f64,
    /// Of how many independent numbers it is worth, for white noise.
    pub degrees_of_freedom: f64,
}

/// What the curve says about one kind of noise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Amount {
    /// It was found.
    Found {
        /// How much there is.
        value: f64,
        /// The standard deviation of that, as a share of it.
        uncertainty: f64,
    },
    /// It is hidden under the others. If there is any, a longer recording may show it.
    Below(
        /// More than this would have shown, in 95 % of the cases.
        f64,
    ),
}

impl Amount {
    /// The number, if it was found.
    pub const fn found(self) -> Option<f64> {
        match self {
            Self::Found { value, .. } => Some(value),
            Self::Below(_) => None,
        }
    }

    /// The number that was found, or the limit below which it is.
    pub const fn at_most(self) -> f64 {
        match self {
            Self::Found { value, .. } | Self::Below(value) => value,
        }
    }
}

/// The three kinds of noise of one signal, in SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalNoise {
    /// The density of the white noise, in the signal's unit per root hertz.
    pub white: Amount,
    /// The bias instability, in the signal's unit.
    pub instability: Amount,
    /// The random walk of the bias, in the signal's unit per root second.
    pub walk: Amount,
    /// Where the three explain the signal the worst. `None` if no point is known well enough to tell.
    pub misfit: Option<Misfit>,
}

/// How far the Allan deviation, which is the root of the variance, is from that of the three kinds of noise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Misfit {
    /// The time that is averaged over, in seconds.
    pub time: f64,
    /// The deviation there, divided by the one that was expected.
    pub factor: f64,
}

impl Misfit {
    /// The factor, or its inverse if that is larger.
    pub fn size(self) -> f64 {
        self.factor.max(1.0 / self.factor)
    }
}

/// The overlapping Allan variance of a signal at `32 interval`, `64 interval`, `128 interval` and so on.
///
/// # Arguments
///
/// * `sums` - The sums of the samples from the first one on: 0, the first, the first two, and so on.
/// * `interval` - The time from one sample to the next, in seconds.
///
/// The last point is the last one that still compares three averages.
pub fn allan_variance(sums: &[f64], interval: f64) -> Vec<AllanPoint> {
    let samples = sums.len().saturating_sub(1);
    let lengths = iter::successors(Some(SHORTEST_AVERAGE), |length| length.checked_mul(2));
    lengths
        .take_while(|length| length.saturating_mul(LEAST_AVERAGES) <= samples)
        .map(|length| point(sums, interval, length))
        .collect()
}

/// How many samples a signal needs for a [`fit`].
pub const LEAST_SAMPLES: usize = (SHORTEST_AVERAGE << (LEAST_POINTS - 1)) * LEAST_AVERAGES;

/// The point of averages over `length` samples.
fn point(sums: &[f64], interval: f64, length: usize) -> AllanPoint {
    let later = sums.iter().skip(length);
    let latest = sums.iter().skip(length.saturating_mul(2));
    let squares = sums.iter().zip(later).zip(latest).map(|((first, second), third)| {
        let difference = third - 2.0 * second + first;
        difference * difference
    });
    let count = sums.len().saturating_sub(length.saturating_mul(2)) as f64;
    let over = length as f64;
    AllanPoint {
        time: over * interval,
        variance: squares.sum::<f64>() / (2.0 * over * over * count),
        degrees_of_freedom: degrees_of_freedom(sums.len() as f64, over),
    }
}

/// Of the overlapping estimate for white noise. `sums` is the number of them, and `length` that of the samples in an average.
///
/// W. J. Riley, *Handbook of Frequency Stability Analysis*, NIST Special Publication 1065, table 5.
fn degrees_of_freedom(sums: f64, length: f64) -> f64 {
    let square = 4.0 * length * length;
    let overlapping = 3.0 * (sums - 1.0) / (2.0 * length) - 2.0 * (sums - 2.0) / sums;
    (overlapping * square / (square + 5.0)).max(1.0)
}

/// The three kinds of noise with which `points` are the most likely. `None` if there are fewer than four points, or the
/// signal is constant.
pub fn fit(points: &[AllanPoint]) -> Option<SignalNoise> {
    if points.len() < LEAST_POINTS || !points.iter().all(|point| point.variance > 0.0) {
        return None;
    }
    let Fit { squares, deviations } = most_likely(points, None)?;
    let amount = |kind: Kind| {
        let square = kind.of(&squares);
        // The root halves a small relative error.
        let uncertainty = 0.5 * DEPENDENCE * kind.of(&deviations) / square;
        if square > 0.0 && uncertainty <= LARGEST_UNCERTAINTY {
            Amount::Found {
                value: square.sqrt(),
                uncertainty,
            }
        } else {
            Amount::Below(limit(points, &squares, kind).sqrt())
        }
    };
    Some(SignalNoise {
        white: amount(Kind::White),
        instability: amount(Kind::Instability),
        walk: amount(Kind::Walk),
        misfit: largest_misfit(points, &squares),
    })
}

/// Where the curve is the farthest from its fit, among the points that are known well enough to tell.
fn largest_misfit(points: &[AllanPoint], squares: &Vector3<f64>) -> Option<Misfit> {
    points
        .iter()
        .filter(|point| point.degrees_of_freedom >= LEAST_FREEDOM_TO_TELL)
        .map(|point| Misfit {
            time: point.time,
            factor: (point.variance / shape(point.time).dot(squares)).sqrt(),
        })
        .max_by(|one, other| one.size().total_cmp(&other.size()))
}

/// One of the three kinds of noise. A vector of three holds something of each, in this order.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    White,
    Instability,
    Walk,
}

impl Kind {
    /// What `three` holds of this kind.
    const fn of(self, three: &Vector3<f64>) -> f64 {
        let [[white, instability, walk]] = three.data.0;
        match self {
            Self::White => white,
            Self::Instability => instability,
            Self::Walk => walk,
        }
    }
}

/// The Allan variance at `time` of one unit of each kind of noise.
fn shape(time: f64) -> Vector3<f64> {
    Vector3::new(1.0 / time, 2.0 * LN_2 / PI, time / 3.0)
}

/// The squares of the three numbers, and the standard deviations of these squares if the points were independent.
struct Fit {
    squares: Vector3<f64>,
    deviations: Vector3<f64>,
}

/// The most likely squares, none of them negative. With `fixed`, one of them is given.
fn most_likely(points: &[AllanPoint], fixed: Option<(Kind, f64)>) -> Option<Fit> {
    let mut expected: Vec<f64> = points.iter().map(|point| point.variance).collect();
    let mut fit = None;
    for _ in 0..ROUNDS {
        let mut normal = Matrix3::zeros();
        let mut right = Vector3::zeros();
        for (point, variance) in points.iter().zip(&expected) {
            // The variance of a chi-squared estimate.
            let weight = point.degrees_of_freedom / (2.0 * variance * variance);
            let shape = shape(point.time);
            normal += shape * shape.transpose() * weight;
            right += shape * (weight * point.variance);
        }
        let squares = nonnegative_solution(&normal, &right, fixed)?;
        for (point, variance) in points.iter().zip(&mut expected) {
            *variance = shape(point.time).dot(&squares);
        }
        let deviations = scaled_inverse(&normal)?.diagonal().map(f64::sqrt);
        fit = Some(Fit { squares, deviations });
    }
    fit
}

/// The logarithm of how likely `points` are with these squares, less a constant. Each is a chi-squared estimate.
fn log_likelihood(points: &[AllanPoint], squares: &Vector3<f64>) -> f64 {
    let of_point = |point: &AllanPoint| {
        let expected = shape(point.time).dot(squares);
        -0.5 * point.degrees_of_freedom * (expected.ln() + point.variance / expected)
    };
    points.iter().map(of_point).sum()
}

/// The largest square of this kind that still explains the points, whatever the other two are.
fn limit(points: &[AllanPoint], best: &Vector3<f64>, kind: Kind) -> f64 {
    let least = log_likelihood(points, best) - FALL_AT_LIMIT;
    let is_possible = |square: f64| {
        most_likely(points, Some((kind, square))).is_some_and(|fit| log_likelihood(points, &fit.squares) >= least)
    };
    // With this, every point would be a thousand times as large as it is.
    let largest = points
        .iter()
        .map(|point| 1e3 * point.variance / kind.of(&shape(point.time)))
        .fold(0.0, f64::max);
    let mut possible = kind.of(best).max(1e-12 * largest);
    let mut impossible = largest;
    for _ in 0..HALVINGS {
        let middle = (possible * impossible).sqrt();
        if is_possible(middle) {
            possible = middle;
        } else {
            impossible = middle;
        }
    }
    impossible
}

/// The inverse of `matrix`, whose rows can differ in size by many powers of ten.
fn scaled_inverse(matrix: &Matrix3<f64>) -> Option<Matrix3<f64>> {
    let scale = Matrix3::from_diagonal(&matrix.diagonal().map(|number| 1.0 / number.sqrt()));
    let inverse = (scale * matrix * scale).try_inverse()?;
    Some(scale * inverse * scale)
}

/// The least-squares solution of `normal * x = right` among those in which no number is negative, and in which the one
/// that `fixed` names has the value that it gives.
///
/// Of three numbers, there are only eight ways to set some to zero, so it tries them all.
fn nonnegative_solution(
    normal: &Matrix3<f64>,
    right: &Vector3<f64>,
    fixed: Option<(Kind, f64)>,
) -> Option<Vector3<f64>> {
    let given = |kind| fixed.and_then(|(of, value)| (of == kind).then_some(value));
    let candidates = (0_u8..8).filter_map(|zeros| {
        let zero = |bit: u8| (zeros & bit != 0).then_some(0.0);
        let known = [
            given(Kind::White).or_else(|| zero(1)),
            given(Kind::Instability).or_else(|| zero(2)),
            given(Kind::Walk).or_else(|| zero(4)),
        ];
        let values = Vector3::from(known.map(|value| value.unwrap_or(0.0)));
        // 1 for each that is to be found, and 0 for the others.
        let free = Matrix3::from_diagonal(&known.map(|value| f64::from(u8::from(value.is_none()))).into());
        let matrix = free * normal * free + Matrix3::identity() - free;
        let target = free * (right - normal * values) + values;
        let solution = scaled_inverse(&matrix)? * target;
        let misfit = solution.dot(&(normal * solution)) - 2.0 * solution.dot(right);
        (solution.min() >= 0.0).then_some((misfit, solution))
    });
    candidates
        .min_by(|(one, _), (other, _)| one.total_cmp(other))
        .map(|(_, solution)| solution)
}

#[cfg(test)]
mod tests {
    use rand_chacha::ChaCha12Rng;
    use rand_core::{Rng, SeedableRng};

    use super::*;

    const INTERVAL: f64 = 0.1;
    const HALF_AN_HOUR: u32 = 18_000;
    const EIGHT_HOURS: u32 = 288_000;
    /// About those of a small MEMS gyroscope, in rad/s and per root hertz or root second.
    const WHITE: f64 = 2e-4;
    const INSTABILITY: f64 = 3e-5;
    const WALK: f64 = 2e-6;

    /// A draw from the standard normal distribution, by Box and Muller.
    fn normal(random: &mut ChaCha12Rng) -> f64 {
        let mut uniform = || (random.next_u64() >> 11) as f64 / 2.0_f64.powi(53);
        let (one, other) = (1.0 - uniform(), uniform());
        (-2.0 * one.ln()).sqrt() * (2.0 * PI * other).cos()
    }

    /// Processes that add up to flicker noise of this instability over the times that the tests look at. Each forgets its
    /// past with a time constant 4 times as long as that of the one before. Gives what is left of each after a sample,
    /// and the standard deviation of all.
    ///
    /// Flicker noise has the one-sided spectral density `b^2 / (pi f)`, and these have `variance / (f ln 4)`.
    fn flicker_processes(instability: f64) -> (Vec<f64>, f64) {
        let sigma = instability * (4.0_f64.ln() / PI).sqrt();
        let left = (-3..12).map(|power| (-INTERVAL / 4.0_f64.powi(power)).exp());
        (left.collect(), sigma)
    }

    /// The sums of a signal of so many samples with these amounts of noise.
    fn signal(samples: u32, [white, instability, walk]: [f64; 3], seed: u64) -> Vec<f64> {
        let mut random = ChaCha12Rng::seed_from_u64(seed);
        let (left, sigma) = flicker_processes(instability);
        let mut states: Vec<f64> = left.iter().map(|_| sigma * normal(&mut random)).collect();
        let (mut bias, mut sum) = (0.0, 0.0);
        let mut sums = vec![0.0];
        for _ in 0..samples {
            bias += walk * INTERVAL.sqrt() * normal(&mut random);
            for (state, left) in states.iter_mut().zip(&left) {
                *state = *state * left + sigma * (1.0 - left * left).sqrt() * normal(&mut random);
            }
            sum += bias + states.iter().sum::<f64>() + white / INTERVAL.sqrt() * normal(&mut random);
            sums.push(sum);
        }
        sums
    }

    fn noise(samples: u32, amounts: [f64; 3], seed: u64) -> SignalNoise {
        fit(&allan_variance(&signal(samples, amounts, seed), INTERVAL)).unwrap()
    }

    /// Checks 40 signals. The error of each number, in standard deviations as stated, has to be about 1 in the mean square.
    #[test]
    fn the_stated_uncertainty_is_that_of_the_errors() {
        for (kind, amounts) in [
            (0, [WHITE, 0.0, WALK]),
            (1, [WHITE, INSTABILITY, 0.0]),
            (2, [WHITE, 0.0, WALK]),
        ] {
            let error = |seed| {
                let SignalNoise {
                    white,
                    instability,
                    walk,
                    ..
                } = noise(EIGHT_HOURS, amounts, seed);
                let Amount::Found { value, uncertainty } = [white, instability, walk][kind] else {
                    panic!("signal {seed}: number {kind} was not found")
                };
                (value / amounts[kind] - 1.0) / uncertainty
            };
            let mean_square = (0..40).map(|seed| error(seed).powi(2)).sum::<f64>() / 40.0;
            assert!((0.4..1.6).contains(&mean_square), "number {kind}: {mean_square}");
        }
    }

    /// Each limit holds in 95 % of the cases by design.
    #[test]
    fn a_short_recording_gives_limits_that_hold() {
        let [mut limits, mut wrong] = [0; 2];
        for seed in 0..40 {
            let noise = noise(HALF_AN_HOUR, [WHITE, INSTABILITY, WALK], seed);
            assert!(noise.white.found().is_some());
            for (amount, real) in [(noise.instability, INSTABILITY), (noise.walk, WALK)] {
                if let Amount::Below(limit) = amount {
                    limits += 1;
                    wrong += i32::from(limit < real);
                }
            }
        }
        assert!(limits >= 60, "{limits}");
        assert!(wrong <= 6, "{wrong} of {limits}");
    }

    #[test]
    fn white_noise_alone_shows_no_other() {
        let noise = noise(EIGHT_HOURS, [WHITE, 0.0, 0.0], 1);
        assert!((noise.white.at_most() / WHITE - 1.0).abs() < 0.03, "{noise:?}");
        // Far below what the instability is in the other tests.
        assert!(
            matches!(noise.instability, Amount::Below(limit) if limit < INSTABILITY / 2.0),
            "{noise:?}"
        );
        assert!(
            matches!(noise.walk, Amount::Below(limit) if limit < WALK / 2.0),
            "{noise:?}"
        );
        assert!(noise.misfit.unwrap().size() < 1.3, "{noise:?}");
    }

    /// Something that swings once in 100 s.
    #[test]
    fn a_motion_shows_as_a_misfit() {
        let mut sums = signal(2 * HALF_AN_HOUR, [WHITE, 0.0, 0.0], 1);
        for (index, sum) in sums.iter_mut().enumerate() {
            *sum += 0.05 * (2.0 * PI * index as f64 * INTERVAL / 100.0).cos();
        }
        let misfit = fit(&allan_variance(&sums, INTERVAL)).unwrap().misfit.unwrap();
        assert!(misfit.size() > 2.0, "{misfit:?}");
    }

    #[test]
    fn too_few_samples_or_a_constant_give_nothing() {
        let sums: Vec<f64> = (0..=LEAST_SAMPLES).map(|index| (index * index) as f64).collect();
        assert!(fit(&allan_variance(&sums, INTERVAL)).is_some());
        assert_eq!(fit(&allan_variance(&sums[1..], INTERVAL)), None);
        assert_eq!(fit(&allan_variance(&vec![0.0; 10_000], INTERVAL)), None);
        assert_eq!(allan_variance(&[], INTERVAL), []);
    }
}
