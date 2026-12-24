//! Gusts: a steady wind with random changes.
//!
//! [`Gusts`] are the Dryden model of MIL-F-8785C for low altitude, which holds up to 1000 ft above the ground.
//! Only the mean wind is constant. To it, each axis adds a random velocity that is as strong as the standard
//! says and changes as fast as the vehicle flies through eddies of the standard's size.
//!
//! With the height `h` above the ground in feet and the wind speed `W20` at 20 ft, the standard deviations and
//! the lengths of the eddies are
//!
//! ```text
//! vertical:    sigma = 0.1 W20                                 L = h
//! horizontal:  sigma = 0.1 W20 / (0.177 + 0.000823 h)^0.4      L = h / (0.177 + 0.000823 h)^1.2
//! ```
//!
//! A vehicle with the airspeed `V` takes `T = L / V` to fly through one. The standard filters white noise with
//!
//! ```text
//! along the flight:   sigma sqrt(2 L / (pi V)) / (1 + T s)
//! across and down:    sigma sqrt(L / (pi V)) (1 + sqrt(3) T s) / (1 + T s)^2
//! ```
//!
//! This is the same in steps of any length `t`, with `r = t / T` and independent random numbers of the normal
//! distribution. The states `a` and `b` start with a standard deviation of 1, are independent of each other and
//! stay like that:
//!
//! ```text
//! a' = exp(-r) a + n1                 variance of n1:             1 - exp(-2r)
//! b' = exp(-r) (b + 2 r a) + n2       variance of n2:             1 - exp(-2r) (1 + 4 r^2)
//!                                     covariance of n1 and n2:    -2 r exp(-2r)
//!
//! along the flight:   sigma a
//! across and down:    sigma ((1 + sqrt(3)) a + (1 - sqrt(3)) b) / sqrt(8)
//! ```
//!
//! So the strength of the gusts doesn't depend on the step of the simulation.
//!
//! Three things are simpler than in the standard:
//!
//! - Height and airspeed are those of the whole flight.
//! - The component along the flight is the one along north, whichever way the vehicle flies. The two horizontal
//!   ones are equally strong and have eddies of the same size, and only their filters differ.
//! - The gusts that turn the vehicle are left out. The standard has a roll, a pitch and a yaw rate of the air,
//!   which depend on the wingspan. Here, the wind is the same at both wing tips, at the nose and at the tail. So
//!   a gust pushes an aircraft and changes its angle of attack and its sideslip, but it doesn't lift one wing
//!   more than the other. In real turbulence, an aircraft rolls more than it does here, and whatever holds it
//!   level has more to do.

use core::f64::consts::SQRT_2;

use rand_chacha::ChaCha12Rng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::uom::si::length;
use strapdown::{LinearVelocity, Micros, NavError, Ned, Vec3};

use crate::Seed;

/// What the random numbers of the gusts are for. The sensors start at 1, so a sensor with the same seed draws other
/// numbers.
const GUST_STREAM: u32 = 0;

/// The height above the ground where the model for low altitude ends, in feet.
const HIGHEST_GUSTS: f64 = 1_000.0;

/// The flight that [`Gusts`] are for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GustConditions {
    /// The wind without its gusts.
    pub mean: Vec3<Ned, LinearVelocity>,
    /// The wind speed at 20 ft above the ground, which sets how strong the gusts are. The turbulence is light
    /// at 15 knots, moderate at 30 and severe at 45.
    pub speed_at_20_feet: Velocity,
    /// The height of the flight above the ground, up to 1000 ft.
    ///
    /// The model isn't meant for less than 10 ft. Less is accepted, but the vertical eddies are as long as the
    /// height, so they shrink to nothing near the ground. The vertical gusts stay as strong and change ever
    /// faster, until each step of the simulation has one that has nothing to do with the last.
    pub height_above_ground: Length,
    /// How fast the vehicle moves through the air. For one that hovers, that is the speed of the wind.
    pub airspeed: Velocity,
}

impl GustConditions {
    /// Checks that the model covers these conditions.
    fn check(&self) -> Result<(), NavError> {
        let strength = self.speed_at_20_feet.value;
        let feet = self.height_above_ground.get::<length::foot>();
        let airspeed = self.airspeed.value;
        let numbers = [strength, feet, airspeed];
        if !numbers.iter().chain(self.mean.si()).all(|number| number.is_finite()) {
            return Err(NavError::NonFinite { what: "gusts" });
        }
        if strength < 0.0 {
            return Err(NavError::Invalid {
                what: "wind speed at 20 ft",
            });
        }
        if feet <= 0.0 || feet > HIGHEST_GUSTS {
            return Err(NavError::Invalid {
                what: "height of the gusts",
            });
        }
        if airspeed <= 0.0 {
            return Err(NavError::Invalid {
                what: "airspeed in the gusts",
            });
        }
        Ok(())
    }
}

/// A steady wind with random gusts. The [module](self) has the equations.
///
/// # Examples
///
/// ```
/// use strapdown::Vec3;
/// use strapdown::uom::si::f64::{Length, Velocity};
/// use strapdown::uom::si::{length, velocity};
/// use strapdown_physics::{GustConditions, Gusts, Seed, Wind};
///
/// let light = GustConditions {
///     mean: Vec3::north_east_down::<velocity::meter_per_second>(0.0, 6.0, 0.0),
///     speed_at_20_feet: Velocity::new::<velocity::knot>(15.0),
///     height_above_ground: Length::new::<length::meter>(100.0),
///     airspeed: Velocity::new::<velocity::meter_per_second>(25.0),
/// };
/// let seed = Seed::single(1);
/// let wind = Wind::Gusts(Gusts::new(light, seed)?);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Gusts {
    mean: Vec3<Ned, LinearVelocity>,
    horizontal: Eddies,
    vertical: Eddies,
    north: Wandering,
    east: Wandering,
    down: Wandering,
    rng: ChaCha12Rng,
}

/// How strong the gusts along an axis are, and how long the vehicle takes to fly through one.
#[derive(Debug, Clone, Copy)]
struct Eddies {
    /// The standard deviation, in m/s.
    sigma: f64,
    /// In seconds.
    time: f64,
}

impl Gusts {
    /// Gusts for a flight under these `conditions`. The same `seed` gives the same gusts, and each vehicle
    /// of a run has gusts of its own, however close they fly.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if one of the numbers is a NaN or an infinity, and
    /// [`NavError::Invalid`] if the wind speed at 20 ft is negative, the airspeed isn't more than zero, or the
    /// height isn't more than zero and up to 1000 ft.
    pub fn new(conditions: GustConditions, seed: Seed) -> Result<Self, NavError> {
        conditions.check()?;
        let feet = conditions.height_above_ground.get::<length::foot>();
        let airspeed = conditions.airspeed.value;
        let sigma = 0.1 * conditions.speed_at_20_feet.value;
        let ground = 0.177 + 0.000_823 * feet;
        let horizontal_length = Length::new::<length::foot>(feet / libm::pow(ground, 1.2));
        let mut rng = seed.generator(GUST_STREAM);
        Ok(Self {
            mean: conditions.mean,
            horizontal: Eddies {
                sigma: sigma / libm::pow(ground, 0.4),
                time: horizontal_length.value / airspeed,
            },
            vertical: Eddies {
                sigma,
                time: conditions.height_above_ground.value / airspeed,
            },
            north: Wandering::start(&mut rng),
            east: Wandering::start(&mut rng),
            down: Wandering::start(&mut rng),
            rng,
        })
    }

    /// The mean wind and the gusts of the moment.
    pub(crate) fn wind(&self) -> Vec3<Ned, LinearVelocity> {
        let gusts = Vector3::new(
            self.horizontal.sigma * self.north.along(),
            self.horizontal.sigma * self.east.across(),
            self.vertical.sigma * self.down.across(),
        );
        self.mean + Vec3::from_si(gusts)
    }

    /// Lets `duration` pass.
    pub(crate) fn advance(&mut self, duration: Micros) {
        let seconds = duration.as_seconds();
        self.north.advance(seconds / self.horizontal.time, &mut self.rng);
        self.east.advance(seconds / self.horizontal.time, &mut self.rng);
        self.down.advance(seconds / self.vertical.time, &mut self.rng);
    }
}

/// The states `a` and `b` of the [module](self)'s equations, for one axis.
#[derive(Debug, Clone, Copy)]
struct Wandering {
    a: f64,
    b: f64,
}

impl Wandering {
    /// Where the states of a gust that has always been blowing may be.
    fn start(rng: &mut ChaCha12Rng) -> Self {
        Self {
            a: StandardNormal.sample(rng),
            b: StandardNormal.sample(rng),
        }
    }

    /// Lets `ratio` of the time constant pass.
    fn advance(&mut self, ratio: f64, rng: &mut ChaCha12Rng) {
        let kept = libm::exp(-ratio);
        // 1 - exp(-2 ratio), with all its digits when the ratio is small.
        let first_variance = -libm::expm1(-2.0 * ratio);
        let covariance = -2.0 * ratio * kept * kept;
        let second_variance = first_variance + 2.0 * ratio * covariance;
        // The two random numbers from two independent ones: the Cholesky factor of their covariance.
        let deviation = libm::sqrt(first_variance);
        let shared = if ratio > 0.0 { covariance / deviation } else { 0.0 };
        // For a very small ratio, rounding can take this just below zero.
        let own = libm::sqrt((second_variance - shared * shared).max(0.0));
        let (first, second): (f64, f64) = (StandardNormal.sample(rng), StandardNormal.sample(rng));
        self.b = kept * (self.b + 2.0 * ratio * self.a) + shared * first + own * second;
        self.a = kept * self.a + deviation * first;
    }

    /// The gust along the flight, with a standard deviation of 1.
    const fn along(self) -> f64 {
        self.a
    }

    /// The gust across the flight, with a standard deviation of 1.
    fn across(self) -> f64 {
        let root = libm::sqrt(3.0);
        ((1.0 + root) * self.a + (1.0 - root) * self.b) / (2.0 * SQRT_2)
    }
}

#[cfg(test)]
mod tests {
    use rand_chacha::ChaCha12Rng;
    use rand_core::SeedableRng;
    use strapdown::nalgebra::Vector3;
    use strapdown::uom::si::f64::{Length, Velocity};
    use strapdown::uom::si::{length, velocity};
    use strapdown::{LinearVelocity, Micros, NavError, Ned, Vec3};

    use super::{GustConditions, Gusts, Wandering};
    use crate::{Seed, Wind};

    /// The standard deviations along north, east and down under [`conditions`], in m/s. At 20 ft,
    /// 0.177 + 0.000823 h is 0.19346, and that to the power of -0.4 is 1.9291.
    const PUBLISHED: Vector3<f64> = Vector3::new(1.9291, 1.9291, 1.0);

    fn meters_per_second(number: f64) -> Velocity {
        Velocity::new::<velocity::meter_per_second>(number)
    }

    fn wind(north: f64, east: f64, down: f64) -> Vec3<Ned, LinearVelocity> {
        Vec3::north_east_down::<velocity::meter_per_second>(north, east, down)
    }

    /// Low and fast, so that the gusts change quickly.
    fn conditions() -> GustConditions {
        GustConditions {
            mean: wind(3.0, -4.0, 0.5),
            speed_at_20_feet: meters_per_second(10.0),
            height_above_ground: Length::new::<length::foot>(20.0),
            airspeed: meters_per_second(100.0),
        }
    }

    /// Mean and standard deviation along each axis over 5000 s in steps of `step`.
    fn statistics(step: Micros) -> (Vector3<f64>, Vector3<f64>) {
        let mut gusts = Gusts::new(conditions(), Seed::single(1)).unwrap();
        let count = 5_000_000_000_u64.checked_div(step.0).unwrap();
        let (mut sum, mut squares) = (Vector3::zeros(), Vector3::zeros());
        for _ in 0..count {
            gusts.advance(step);
            let wind = *gusts.wind().si();
            sum += wind;
            squares += wind.component_mul(&wind);
        }
        let mean = sum / count as f64;
        let variance = squares / count as f64 - mean.component_mul(&mean);
        (mean, variance.map(f64::sqrt))
    }

    #[test]
    fn gusts_are_as_strong_as_the_standard_says_at_every_step() {
        for step in [1_000, 5_000, 20_000].map(Micros) {
            let (mean, deviation) = statistics(step);
            let off = deviation.component_div(&PUBLISHED).add_scalar(-1.0);
            assert!(off.amax() < 0.03, "{deviation:?} in steps of {step:?}");
            // The mean of 5000 s is good for sigma sqrt(2 T / 5000 s), which is 0.026 m/s with a time constant of
            // 0.44 s. Three of those are allowed.
            assert!((mean - conditions().mean.si()).amax() < 0.08, "{mean:?}");
        }
    }

    #[test]
    fn gusts_are_as_long_as_the_standard_says() {
        // At 20 ft, h / 0.19346^1.2 is 143.6 ft. Those and the 20 ft of the vertical gusts, flown at 100 m/s.
        let gusts = Gusts::new(conditions(), Seed::single(1)).unwrap();
        assert!((gusts.horizontal.time - 0.4377).abs() < 1e-4);
        assert!((gusts.vertical.time - 0.060_96).abs() < 1e-9);
    }

    /// How much the wind along north, east and down still has to do with itself after `duration`, which takes
    /// `steps` steps: the correlation over 40 000 seeds. A flight sees the wind in this way too.
    fn correlations(duration: Micros, steps: u64) -> Vector3<f64> {
        let step = Micros(duration.0.checked_div(steps).unwrap());
        let seeds = 40_000;
        let mut sum = Vector3::zeros();
        for seed in 0..seeds {
            let mut wind = Wind::Gusts(Gusts::new(conditions(), Seed::single(seed)).unwrap());
            let gust = |wind: &Wind| wind.at(conditions().height_above_ground).unwrap() - conditions().mean;
            let before = gust(&wind);
            for _ in 0..steps {
                wind.advance(step);
            }
            sum += before.si().component_mul(gust(&wind).si());
        }
        let variance = PUBLISHED.component_mul(&PUBLISHED);
        (sum / seeds as f64).component_div(&variance)
    }

    /// After `x` time constants, the Dryden model has a correlation of `exp(-x)` along the flight and of
    /// `(1 - x / 2) exp(-x)` across it.
    #[test]
    fn each_axis_changes_as_fast_as_the_standard_says_at_every_step() {
        let along = |x: f64| (-x).exp();
        let across = |x: f64| (1.0 - x / 2.0) * (-x).exp();
        // About one time constant of the vertical gusts, and one of the horizontal ones.
        for duration in [60_000, 440_000].map(Micros) {
            let (horizontal, vertical) = (duration.as_seconds() / 0.4377, duration.as_seconds() / 0.060_96);
            let expected = Vector3::new(along(horizontal), across(horizontal), across(vertical));
            for steps in [1, 2, 10] {
                // With 40 000 seeds, chance is worth up to 0.007.
                let found = correlations(duration, steps);
                let off = (found - expected).amax();
                assert!(
                    off < 0.02,
                    "{found:?} is not {expected:?} after {duration:?} in {steps} steps"
                );
            }
        }
    }

    #[test]
    fn no_step_is_too_short_or_too_long_for_a_gust() {
        let mut rng = ChaCha12Rng::seed_from_u64(1);
        for ratio in [0.0, 1e-300, 1e-15, 1e-9, 1e-6, 1e-3, 1.0, 1e3, 1e9] {
            let mut gust = Wandering::start(&mut rng);
            gust.advance(ratio, &mut rng);
            assert!(gust.along().is_finite() && gust.across().is_finite(), "{ratio}");
        }
    }

    #[test]
    fn gusts_need_conditions_that_the_model_covers() {
        let refused = |conditions| Gusts::new(conditions, Seed::single(1)).unwrap_err();
        let with_height = |feet| GustConditions {
            height_above_ground: Length::new::<length::foot>(feet),
            ..conditions()
        };
        assert!(Gusts::new(with_height(1_000.0), Seed::single(1)).is_ok());
        for feet in [-1.0, 0.0, 1_000.1] {
            let what = "height of the gusts";
            assert_eq!(refused(with_height(feet)), NavError::Invalid { what });
        }
        let backwards = GustConditions {
            speed_at_20_feet: meters_per_second(-1.0),
            ..conditions()
        };
        let what = "wind speed at 20 ft";
        assert_eq!(refused(backwards), NavError::Invalid { what });
        let still = GustConditions {
            airspeed: meters_per_second(0.0),
            ..conditions()
        };
        let what = "airspeed in the gusts";
        assert_eq!(refused(still), NavError::Invalid { what });
        for bad in [f64::NAN, f64::INFINITY] {
            let mean = GustConditions {
                mean: wind(0.0, bad, 0.0),
                ..conditions()
            };
            for conditions in [mean, with_height(bad)] {
                assert_eq!(refused(conditions), NavError::NonFinite { what: "gusts" });
            }
        }
    }
}
