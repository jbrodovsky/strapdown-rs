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
//! [`fit`] finds the three of them that add up to the curve of a signal, and says how sure it is. The curve can be that of a
//! recording, from [`allan_variance`], or [points](AllanPoint::from_deviation) that were read off the plot in a datasheet.

use std::f64::consts::{LN_2, PI};
use std::iter;

use strapdown::nalgebra::{Matrix3, Vector3};
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::time;

/// The least number of averages that a point of the curve needs.
const LEAST_AVERAGES: usize = 3;
/// The least number of samples in an average. Over fewer, the curve shows the low-pass filter of the sensor, or that an
/// importer has interpolated its samples.
const SHORTEST_AVERAGE: usize = 32;
/// The least number of points for a [`fit`] of three numbers.
pub const LEAST_POINTS: usize = 4;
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
/// How large the deviance of a point has to be before its misfit counts as more than chance. None of 30,000 simulated
/// signals of 30 minutes had such a point.
const DEVIANCE_BEYOND_CHANCE: f64 = 22.5;
/// How often the interval in which a limit lies is halved.
const HALVINGS: usize = 60;
/// How often the search for that interval goes on by a factor of ten.
const STEPS: usize = 60;

/// A point of an Allan variance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AllanPoint {
    /// The time that is averaged over.
    pub time: Time,
    /// The Allan variance there, in the square of the signal's unit.
    pub variance: f64,
    /// Of how many independent numbers it is worth, for white noise.
    pub degrees_of_freedom: f64,
}

impl AllanPoint {
    /// A point that somebody read off a plot of the Allan deviation.
    ///
    /// `uncertainty` is the standard deviation with which it could be read, as a share of `deviation`. Neither how long the
    /// maker's recording was nor which samples the points share is known, so this has to stand for both.
    pub fn from_deviation(time: Time, deviation: f64, uncertainty: f64) -> Self {
        Self {
            time,
            variance: deviation * deviation,
            degrees_of_freedom: 0.5 / (uncertainty * uncertainty),
        }
    }

    /// The Allan deviation there, which is the root of the variance, in the signal's unit.
    pub fn deviation(&self) -> f64 {
        self.variance.sqrt()
    }

    /// The standard deviation of [`deviation`](Self::deviation), as a share of it.
    ///
    /// It is that of a chi-squared estimate, for many degrees of freedom. The last points of a recording have few, and are more
    /// likely to be too low than too high.
    pub fn uncertainty(&self) -> f64 {
        (0.5 / self.degrees_of_freedom).sqrt()
    }

    /// Whether it has numbers that a [`fit`] can use: finite ones above zero.
    fn is_valid(&self) -> bool {
        [seconds(self.time), self.variance, self.degrees_of_freedom]
            .iter()
            .all(|number| number.is_finite() && *number > 0.0)
    }
}

/// What the curve says about one kind of noise, whose amount is a `T`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Amount<T = f64> {
    /// It was found.
    Found {
        /// How much there is.
        value: T,
        /// The standard deviation of that, as a share of it.
        uncertainty: f64,
    },
    /// It is hidden under the others. If there is any, a longer recording may show it.
    Below(
        /// More than this would have shown, in 95 % of the cases.
        T,
    ),
}

/// The floor that a bias instability gives an Allan deviation: `0.664` times it, by IEEE Std 952.
pub fn floor_of(instability: f64) -> f64 {
    instability * (2.0 * LN_2 / PI).sqrt()
}

impl<T> Amount<T> {
    /// The same with the number that `convert` makes of its own, such as one with a unit.
    pub fn map<U>(self, convert: impl FnOnce(T) -> U) -> Amount<U> {
        match self {
            Self::Found { value, uncertainty } => Amount::Found {
                value: convert(value),
                uncertainty,
            },
            Self::Below(limit) => Amount::Below(convert(limit)),
        }
    }

    /// The number, if it was found.
    pub fn found(self) -> Option<T> {
        match self {
            Self::Found { value, .. } => Some(value),
            Self::Below(_) => None,
        }
    }

    /// The number that was found, or the limit below which it is.
    pub fn at_most(self) -> T {
        match self {
            Self::Found { value, .. } | Self::Below(value) => value,
        }
    }
}

/// The three kinds of noise of one signal. Those of a [`fit`] are plain numbers, since it doesn't know the signal's unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalNoise<White = f64, Instability = f64, Walk = f64> {
    /// The density of the white noise. From a [`fit`], it is in the signal's unit per root hertz.
    pub white: Amount<White>,
    /// The bias instability. From a [`fit`], it is in the signal's unit.
    pub instability: Amount<Instability>,
    /// The random walk of the bias. From a [`fit`], it is in the signal's unit per root second.
    pub walk: Amount<Walk>,
    /// Where the three explain the signal the worst. `None` if they are nowhere farther from it than by chance.
    pub misfit: Option<Misfit>,
}

impl<White, Instability, Walk> SignalNoise<White, Instability, Walk> {
    /// The same with other numbers, such as those with units.
    pub fn map<A, B, C>(
        self,
        white: impl FnOnce(White) -> A,
        instability: impl FnOnce(Instability) -> B,
        walk: impl FnOnce(Walk) -> C,
    ) -> SignalNoise<A, B, C> {
        SignalNoise {
            white: self.white.map(white),
            instability: self.instability.map(instability),
            walk: self.walk.map(walk),
            misfit: self.misfit,
        }
    }
}

/// How far the Allan deviation, which is the root of the variance, is from that of the three kinds of noise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Misfit {
    /// The time that is averaged over.
    pub time: Time,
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
/// * `interval` - The time from one sample to the next.
///
/// The last point is the last one that still compares three averages. There is none if the interval isn't finite and more
/// than zero.
pub fn allan_variance(sums: &[f64], interval: Time) -> Vec<AllanPoint> {
    if !(interval.is_finite() && interval > Time::default()) {
        return Vec::new();
    }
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
fn point(sums: &[f64], interval: Time, length: usize) -> AllanPoint {
    let later = sums.iter().skip(length);
    let latest = sums.iter().skip(length.saturating_mul(2));
    let squares = sums.iter().zip(later).zip(latest).map(|((first, second), third)| {
        let difference = third - 2.0 * second + first;
        difference * difference
    });
    let count = sums.len().saturating_sub(length.saturating_mul(2)) as f64;
    let over = length as f64;
    AllanPoint {
        time: interval * over,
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

/// A curve that was explained by the three kinds of noise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AllanFit {
    /// How much there is of each kind.
    noise: SignalNoise,
    /// The most likely squares of the three numbers.
    squares: Vector3<f64>,
    /// The time of the point that says the most about each kind.
    read_at: [Time; 3],
}

impl AllanFit {
    /// How much there is of each kind.
    pub const fn noise(&self) -> &SignalNoise {
        &self.noise
    }

    /// The floor that the bias instability gives the curve: `0.664` times it, by IEEE Std 952. `None` if the instability was
    /// not found.
    ///
    /// A datasheet calls this floor the bias instability, or the in-run bias stability, and so does a simulated IMU.
    pub fn floor(&self) -> Option<f64> {
        self.noise.instability.found().map(floor_of)
    }

    /// The Allan deviation at `time` that the three kinds have together, in the signal's unit.
    ///
    /// It has the most likely amount of each, even of one that is too little to count as [found](Amount::Found).
    pub fn deviation(&self, time: Time) -> f64 {
        shape(time).dot(&self.squares).sqrt()
    }

    /// The averaging time of the point that says the most about this kind, or `None` if the kind was not found.
    ///
    /// Every point has a say in every number. This is where the kind has a large share in the curve and the curve is known well.
    pub fn read_at(&self, kind: Kind) -> Option<Time> {
        let [white, instability, walk] = self.read_at;
        self.amount(kind).found().map(|_| match kind {
            Kind::White => white,
            Kind::Instability => instability,
            Kind::Walk => walk,
        })
    }

    /// How much there is of this kind.
    pub const fn amount(&self, kind: Kind) -> Amount {
        match kind {
            Kind::White => self.noise.white,
            Kind::Instability => self.noise.instability,
            Kind::Walk => self.noise.walk,
        }
    }

    /// Whether no kind was found: then the times aren't what is missing.
    fn shows_nothing(&self) -> bool {
        Kind::ALL.into_iter().all(|kind| self.amount(kind).found().is_none())
    }

    /// What the curve lacks to show this kind, or `None` if the kind was found.
    pub fn lacks(&self, kind: Kind) -> Option<Lack> {
        if self.amount(kind).found().is_some() {
            return None;
        }
        if self.shows_nothing() {
            return Some(Lack::Certainty);
        }
        Some(match kind {
            Kind::White => Lack::ShorterTimes,
            Kind::Walk => Lack::LongerTimes,
            Kind::Instability if self.noise.walk.found().is_none() => Lack::LongerTimes,
            Kind::Instability if self.noise.white.found().is_none() => Lack::ShorterTimes,
            Kind::Instability => Lack::Certainty,
        })
    }
}

/// Why a kind of noise was not found. In each case there may also be none of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lack {
    /// The curve ends too early: it takes a longer recording, or points at longer averaging times.
    LongerTimes,
    /// The curve begins too late: it takes points at shorter averaging times.
    ShorterTimes,
    /// The points are too uncertain. Either the curve goes from the white noise over into the walk, and what lies between
    /// them can't be told from their sum, or no kind was found at all. More points, or a longer recording, make each point
    /// more certain.
    Certainty,
}

/// The three kinds of noise with which `points` are the most likely. `None` if there are fewer than [`LEAST_POINTS`].
///
/// It is also `None` if a number in a point isn't finite and more than zero. A signal that is constant has a variance of zero.
pub fn fit(points: &[AllanPoint]) -> Option<AllanFit> {
    if points.len() < LEAST_POINTS || !points.iter().all(AllanPoint::is_valid) {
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
    let noise = SignalNoise {
        white: amount(Kind::White),
        instability: amount(Kind::Instability),
        walk: amount(Kind::Walk),
        misfit: largest_misfit(points, &squares),
    };
    Some(AllanFit {
        noise,
        squares,
        read_at: Kind::ALL.map(|kind| most_telling(points, &squares, kind)),
    })
}

/// The time of the point that says the most about this kind. That is the one with the largest weight in the fit, times the square
/// of what the kind adds there.
fn most_telling(points: &[AllanPoint], squares: &Vector3<f64>, kind: Kind) -> Time {
    let weight = |point: &AllanPoint| {
        let shape = shape(point.time);
        let share = kind.of(&shape) * kind.of(squares) / shape.dot(squares);
        point.degrees_of_freedom * share * share
    };
    points
        .iter()
        .max_by(|one, other| weight(one).total_cmp(&weight(other)))
        .map_or_else(Time::default, |point| point.time)
}

/// Where the curve is the farthest from its fit, among the points that are farther from it than by chance.
fn largest_misfit(points: &[AllanPoint], squares: &Vector3<f64>) -> Option<Misfit> {
    points
        .iter()
        .filter_map(|point| {
            let ratio = point.variance / shape(point.time).dot(squares);
            let deviance = point.degrees_of_freedom * (ratio - 1.0 - ratio.ln());
            (deviance > DEVIANCE_BEYOND_CHANCE).then(|| Misfit {
                time: point.time,
                factor: ratio.sqrt(),
            })
        })
        .max_by(|one, other| one.size().total_cmp(&other.size()))
}

/// One of the three kinds of noise.
///
/// A vector of three holds something of each, in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// White noise.
    White,
    /// Bias instability.
    Instability,
    /// The random walk of the bias.
    Walk,
}

impl Kind {
    /// All three.
    pub const ALL: [Self; 3] = [Self::White, Self::Instability, Self::Walk];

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
fn shape(time: Time) -> Vector3<f64> {
    let time = seconds(time);
    Vector3::new(1.0 / time, 2.0 * LN_2 / PI, time / 3.0)
}

fn seconds(time: Time) -> f64 {
    time.get::<time::second>()
}

/// The squares of the three numbers, and the standard deviations of these squares if the points were independent.
struct Fit {
    squares: Vector3<f64>,
    deviations: Vector3<f64>,
}

/// The most likely squares, none of them negative. With `fixed`, one of them is given.
fn most_likely(points: &[AllanPoint], fixed: Option<(Kind, f64)>) -> Option<Fit> {
    let mut expected: Vec<f64> = points.iter().map(|point| point.variance).collect();
    let mut squares = Vector3::zeros();
    for _ in 0..ROUNDS {
        let (normal, right) = normal_equations(points, &expected);
        squares = nonnegative_solution(&normal, &right, fixed)?;
        for (point, variance) in points.iter().zip(&mut expected) {
            *variance = shape(point.time).dot(&squares);
        }
    }
    let (normal, _) = normal_equations(points, &expected);
    let deviations = scaled_inverse(&normal)?.diagonal().map(f64::sqrt);
    let is_finite = squares.iter().chain(&deviations).all(|number| number.is_finite());
    is_finite.then_some(Fit { squares, deviations })
}

/// The matrix and the right side of the least-squares problem in which each point has the weight that it has if
/// `expected` are the real variances.
fn normal_equations(points: &[AllanPoint], expected: &[f64]) -> (Matrix3<f64>, Vector3<f64>) {
    let mut normal = Matrix3::zeros();
    let mut right = Vector3::zeros();
    for (point, variance) in points.iter().zip(expected) {
        // The variance of a chi-squared estimate.
        let weight = point.degrees_of_freedom / (2.0 * variance * variance);
        let shape = shape(point.time);
        normal += shape * shape.transpose() * weight;
        right += shape * (weight * point.variance);
    }
    (normal, right)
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
    let (mut possible, mut impossible) = bracket(points, kind.of(best), kind, is_possible);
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

/// A square that is possible, and a larger one that isn't. `best` is the most likely one.
///
/// The search starts where this kind of noise alone would explain the lowest point. The limit is near that, however far
/// the shortest and the longest time are apart.
fn bracket(points: &[AllanPoint], best: f64, kind: Kind, is_possible: impl Fn(f64) -> bool) -> (f64, f64) {
    let alone = points.iter().map(|point| point.variance / kind.of(&shape(point.time)));
    let start = alone.fold(f64::INFINITY, f64::min);
    let by_tens =
        |from: f64, factor: f64| iter::successors(Some(from), move |square| Some(square * factor)).take(STEPS);
    let possible = if best > 0.0 {
        best
    } else {
        by_tens(start, 0.1).find(|square| is_possible(*square)).unwrap_or(0.0)
    };
    let impossible = by_tens(start.max(possible), 10.0).find(|square| !is_possible(*square));
    (possible, impossible.unwrap_or(f64::INFINITY))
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

    fn interval() -> Time {
        Time::new::<time::second>(INTERVAL)
    }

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
        fit(&allan_variance(&signal(samples, amounts, seed), interval()))
            .unwrap()
            .noise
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
        assert!(noise.misfit.is_none_or(|misfit| misfit.size() < 1.1), "{noise:?}");
    }

    /// Something that swings once in 100 s.
    #[test]
    fn a_motion_shows_as_a_misfit() {
        let mut sums = signal(2 * HALF_AN_HOUR, [WHITE, 0.0, 0.0], 1);
        for (index, sum) in sums.iter_mut().enumerate() {
            *sum += 0.05 * (2.0 * PI * index as f64 * INTERVAL / 100.0).cos();
        }
        let misfit = fit(&allan_variance(&sums, interval())).unwrap().noise().misfit.unwrap();
        assert!(misfit.size() > 2.0, "{misfit:?}");
    }

    #[test]
    fn too_few_samples_or_a_constant_give_nothing() {
        let sums: Vec<f64> = (0..=LEAST_SAMPLES).map(|index| (index * index) as f64).collect();
        assert!(fit(&allan_variance(&sums, interval())).is_some());
        assert_eq!(fit(&allan_variance(&sums[1..], interval())), None);
        assert_eq!(fit(&allan_variance(&vec![0.0; 10_000], interval())), None);
        assert_eq!(allan_variance(&[], interval()), []);
    }

    /// The points of a day at `rate` samples a second, all of them exactly as these squares have it.
    fn exact_day(rate: f64, squares: Vector3<f64>) -> Vec<AllanPoint> {
        let samples = 86_400.0 * rate;
        let lengths = iter::successors(Some(32.0), |length| Some(length * 2.0));
        lengths
            .take_while(|length| 3.0 * length <= samples)
            .map(|length| {
                let time = Time::new::<time::second>(length / rate);
                AllanPoint {
                    time,
                    variance: shape(time).dot(&squares),
                    degrees_of_freedom: degrees_of_freedom(samples + 1.0, length),
                }
            })
            .collect()
    }

    /// The last points of the curve show a walk, and the first ones white noise. So neither limit may change with how
    /// far the other end of the curve is. The averages of 12.5 Hz end at the same times as those of the other rates.
    #[test]
    fn a_fast_imu_has_the_limits_of_a_slow_one() {
        let walk = |rate| {
            fit(&exact_day(rate, Vector3::new(WHITE.powi(2), 0.0, 0.0)))
                .unwrap()
                .noise
                .walk
        };
        let slow = walk(12.5).at_most();
        assert!((1e-9..1e-6).contains(&slow), "{slow}");
        for rate in [100.0, 200.0, 400.0, 6_400.0] {
            let fast = walk(rate);
            assert!(
                matches!(fast, Amount::Below(limit) if (limit / slow - 1.0).abs() < 0.02),
                "{rate} Hz: {fast:?} against {slow}"
            );
        }
    }

    #[test]
    fn a_curve_of_a_walk_alone_limits_the_white_noise_by_its_first_points() {
        let points = exact_day(400.0, Vector3::new(0.0, 0.0, WALK.powi(2)));
        let Amount::Below(limit) = fit(&points).unwrap().noise().white else {
            panic!("no limit")
        };
        // With so much white noise, the first point would be as high as it is without a walk.
        let alone = (points[0].variance * seconds(points[0].time)).sqrt();
        assert!((0.01..1.0).contains(&(limit / alone)), "{limit} against {alone}");
    }

    #[test]
    fn numbers_that_are_not_finite_or_not_positive_give_nothing() {
        let points = exact_day(10.0, Vector3::new(WHITE.powi(2), 0.0, WALK.powi(2)));
        assert!(fit(&points).is_some());
        for bad in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
            let [mut time, mut variance, mut freedom] = [points.clone(), points.clone(), points.clone()];
            time[1].time = Time::new::<time::second>(bad);
            variance[1].variance = bad;
            freedom[1].degrees_of_freedom = bad;
            for points in [time, variance, freedom] {
                assert_eq!(fit(&points), None, "{bad}");
            }
            let sums = signal(HALF_AN_HOUR, [WHITE, 0.0, 0.0], 1);
            assert_eq!(allan_variance(&sums, Time::new::<time::second>(bad)), []);
        }
    }

    /// The deviation of a point, against how much it scatters over many recordings.
    #[test]
    fn the_stated_uncertainty_of_a_point_is_how_much_it_scatters() {
        let curves: Vec<_> = (0..200)
            .map(|seed| allan_variance(&signal(HALF_AN_HOUR, [WHITE, 0.0, 0.0], seed), interval()))
            .collect();
        for (index, point) in curves[0].iter().enumerate() {
            let real = WHITE / seconds(point.time).sqrt();
            let square = |curve: &Vec<AllanPoint>| (curve[index].deviation() / real - 1.0).powi(2);
            let scatter = (curves.iter().map(square).sum::<f64>() / 200.0).sqrt();
            let ratio = scatter / point.uncertainty();
            assert!((0.8..1.25).contains(&ratio), "{:?}: {ratio}", point.time);
        }
    }

    /// Points as one reads them off a plot, two for each power of ten and each up to 8 % off.
    fn read_off(times: &[f64], [white, instability, walk]: [f64; 3]) -> Vec<AllanPoint> {
        let squares = Vector3::new(white, instability, walk).map(|number| number * number);
        let errors = [0.05, -0.08, 0.02, -0.03, 0.08, -0.05].into_iter().cycle();
        let point = |(time, error): (&f64, f64)| {
            let time = Time::new::<time::second>(*time);
            AllanPoint::from_deviation(time, shape(time).dot(&squares).sqrt() * (1.0 + error), 0.1)
        };
        times.iter().zip(errors).map(point).collect()
    }

    const TIMES: [f64; 12] = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1e3, 3e3, 1e4, 3e4];

    #[test]
    fn a_plot_gives_what_was_drawn() {
        let amounts = [WHITE, INSTABILITY, 5e-7];
        let points = read_off(&TIMES, amounts);
        assert!((points[2].uncertainty() - 0.1).abs() < 1e-12);
        let fit = fit(&points).unwrap();
        for (kind, real) in Kind::ALL.into_iter().zip(amounts) {
            let Amount::Found { value, uncertainty } = fit.amount(kind) else {
                panic!("{kind:?}: {fit:?}")
            };
            assert!((value / real - 1.0).abs() < 3.0 * uncertainty, "{kind:?}: {value}");
            assert_eq!(fit.lacks(kind), None);
        }
        let read_at = Kind::ALL.map(|kind| seconds(fit.read_at(kind).unwrap()));
        assert!(read_at[0] < read_at[1] && read_at[1] < read_at[2], "{read_at:?}");
        for point in &points {
            assert!((fit.deviation(point.time) / point.deviation() - 1.0).abs() < 0.15);
        }
    }

    #[test]
    fn a_plot_that_ends_early_or_begins_late_says_what_it_lacks() {
        let amounts = [WHITE, 0.0, 1e-7];
        let early = fit(&read_off(&TIMES[..5], amounts)).unwrap();
        let lacks = |fit: &AllanFit| Kind::ALL.map(|kind| fit.lacks(kind));
        assert_eq!(lacks(&early), [None, Some(Lack::LongerTimes), Some(Lack::LongerTimes)]);
        assert_eq!(early.read_at(Kind::Walk), None);
        // From here on, there is only the walk.
        let late = fit(&read_off(&[1e5, 3e5, 1e6, 3e6, 1e7], amounts)).unwrap();
        assert_eq!(lacks(&late), [Some(Lack::ShorterTimes), Some(Lack::ShorterTimes), None]);
        // Between the two, a floor that is far below their sum.
        let whole = fit(&read_off(&TIMES, [WHITE, 1e-7, 1e-6])).unwrap();
        assert_eq!(lacks(&whole), [None, Some(Lack::Certainty), None]);
    }
}
