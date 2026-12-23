//! What is around a simulated vehicle: the Earth with its gravity and its air, the wind, and the Earth's
//! magnetic field.
//!
//! # Gusts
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
//! Two things are simpler than in the standard. Height and airspeed are those of the whole flight. And the
//! component along the flight is the one along north, whichever way the vehicle flies: the two horizontal ones
//! are equally strong and have eddies of the same size, and only their filters differ.

use core::f64::consts::SQRT_2;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{AngularVelocity, Length, Velocity};
use strapdown::uom::si::length;
use strapdown::{
    Ecef, Geodetic, LinearAcceleration, LinearVelocity, MagneticField, Micros, NavError, Ned, Position, Vec3,
    earth_rate, gravity, standard_atmosphere,
};

use crate::{AirRelative, BodyState};

/// The random stream of the gusts. Those of the sensors start at 1, so a sensor with the same seed draws other
/// numbers.
const GUST_STREAM: u64 = 0;

/// The height above the ground where the model for low altitude ends, in feet.
const HIGHEST_GUSTS: f64 = 1_000.0;

/// Everything around the vehicle.
#[derive(Debug, Clone)]
pub struct Environment {
    /// The Earth.
    pub earth: Earth,
    /// The wind.
    pub wind: Wind,
    /// The Earth's magnetic field. It is the same during the whole flight. It moves nothing: it is there for
    /// magnetometers.
    pub magnetic_field: Vec3<Ned, MagneticField>,
}

impl Environment {
    /// The air at a body and how the body moves through it.
    ///
    /// The wind's north, east and down are those of WGS84, on a round Earth too. There, they are up to
    /// 0.2 degrees off.
    pub(crate) fn air_at(&self, body: &BodyState) -> Result<AirRelative, NavError> {
        let height = (self.earth.height)(&body.position)?;
        let ned_to_ecef = Geodetic::from_ecef(&body.position)?.ned_to_ecef();
        let wind = ned_to_ecef * self.wind.at(height);
        Ok(AirRelative {
            velocity: body.attitude.inverse() * (body.velocity - wind),
            air: standard_atmosphere(height)?,
        })
    }
}

/// How the Earth turns and pulls, and where its surface is.
///
/// [`Earth::wgs84`] is the real one. Reference cases for simulators have others too, such as a round one that
/// doesn't turn:
///
/// ```
/// use strapdown::uom::si::f64::{AngularVelocity, Length};
/// use strapdown::uom::si::{angular_velocity, length};
/// use strapdown::{NavError, Vec3};
/// use strapdown_physics::Earth;
///
/// let round = Earth {
///     rate: AngularVelocity::new::<angular_velocity::radian_per_second>(0.0),
///     gravity: |position| {
///         let r = position.get::<length::meter>();
///         Vec3::from_si(r * (-3.986_004_418e14 / r.norm().powi(3)))
///     },
///     height: |position| Ok(position.norm() - Length::new::<length::meter>(6_371_000.0)),
/// };
/// let position = Vec3::new::<length::kilometer>(0.0, 0.0, 6_381.0);
/// assert_eq!((round.height)(&position)?, Length::new::<length::kilometer>(10.0));
/// # Ok::<(), NavError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Earth {
    /// The rate relative to inertial space, about the polar axis.
    pub rate: AngularVelocity,
    /// Gravity at a position. **It includes the centrifugal acceleration of `rate`**, as
    /// [`strapdown::gravity`] does for the real Earth. On an Earth that doesn't turn, there is none.
    pub gravity: fn(&Vec3<Ecef, Position>) -> Vec3<Ecef, LinearAcceleration>,
    /// The height of a position above the surface. The air and a [`Wind::Shear`] are taken at this height.
    pub height: fn(&Vec3<Ecef, Position>) -> Result<Length, NavError>,
}

impl Earth {
    /// The Earth of `strapdown`, with heights above the WGS84 ellipsoid.
    pub fn wgs84() -> Self {
        Self {
            rate: earth_rate().norm(),
            gravity,
            height: |position| Ok(Geodetic::from_ecef(position)?.height()),
        }
    }
}

/// The velocity of the air relative to the ground. A west wind comes from the west and blows to the east, so
/// its second component is positive.
#[derive(Debug, Clone)]
pub enum Wind {
    /// None.
    Calm,
    /// The same everywhere.
    Steady(Vec3<Ned, LinearVelocity>),
    /// A wind that changes linearly with the height, below zero and above `height` too.
    Shear {
        /// The wind at a height of zero.
        ground: Vec3<Ned, LinearVelocity>,
        /// The wind at `height`.
        aloft: Vec3<Ned, LinearVelocity>,
        /// The height of `aloft`. It can't be zero.
        height: Length,
    },
    /// A steady wind with gusts.
    Gusts(Gusts),
}

impl Wind {
    /// The wind at `height`.
    fn at(&self, height: Length) -> Vec3<Ned, LinearVelocity> {
        match self {
            Self::Calm => Vec3::zeros(),
            Self::Steady(wind) => *wind,
            Self::Shear {
                ground,
                aloft,
                height: top,
            } => *ground + (*aloft - *ground) * (height.value / top.value),
            Self::Gusts(gusts) => gusts.wind(),
        }
    }

    /// Lets `duration` pass. Only gusts change with time.
    pub(crate) fn advance(&mut self, duration: Micros) {
        if let Self::Gusts(gusts) = self {
            gusts.advance(duration);
        }
    }
}

/// The flight that [`Gusts`] are for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GustConditions {
    /// The wind without its gusts.
    pub mean: Vec3<Ned, LinearVelocity>,
    /// The wind speed at 20 ft above the ground, which sets how strong the gusts are. The turbulence is light
    /// at 15 knots, moderate at 30 and severe at 45.
    pub speed_at_20_feet: Velocity,
    /// The height of the flight above the ground, up to 1000 ft.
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
/// use strapdown_physics::{GustConditions, Gusts, Wind};
///
/// let light = GustConditions {
///     mean: Vec3::new::<velocity::meter_per_second>(0.0, 6.0, 0.0),
///     speed_at_20_feet: Velocity::new::<velocity::knot>(15.0),
///     height_above_ground: Length::new::<length::meter>(100.0),
///     airspeed: Velocity::new::<velocity::meter_per_second>(25.0),
/// };
/// let seed = 1;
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
    /// Gusts for a flight under these `conditions`. The same `seed` gives the same gusts.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if one of the numbers is a NaN or an infinity, and
    /// [`NavError::Invalid`] if the wind speed at 20 ft is negative, the airspeed isn't more than zero, or the
    /// height isn't more than zero and up to 1000 ft.
    pub fn new(conditions: GustConditions, seed: u64) -> Result<Self, NavError> {
        conditions.check()?;
        let feet = conditions.height_above_ground.get::<length::foot>();
        let airspeed = conditions.airspeed.value;
        let sigma = 0.1 * conditions.speed_at_20_feet.value;
        let ground = 0.177 + 0.000_823 * feet;
        let horizontal_length = Length::new::<length::foot>(feet / libm::pow(ground, 1.2));
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        rng.set_stream(GUST_STREAM);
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
    fn wind(&self) -> Vec3<Ned, LinearVelocity> {
        let gusts = Vector3::new(
            self.horizontal.sigma * self.north.along(),
            self.horizontal.sigma * self.east.across(),
            self.vertical.sigma * self.down.across(),
        );
        self.mean + Vec3::from_si(gusts)
    }

    /// Lets `duration` pass.
    fn advance(&mut self, duration: Micros) {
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
    use core::array;

    use rand_chacha::ChaCha12Rng;
    use rand_core::SeedableRng;
    use strapdown::nalgebra::Vector3;
    use strapdown::uom::si::f64::{Angle, Length, Velocity};
    use strapdown::uom::si::{angle, angular_velocity, length, velocity};
    use strapdown::{Geodetic, LinearVelocity, Micros, NavError, Ned, Rot, Vec3, standard_atmosphere};

    use super::{Earth, Environment, GustConditions, Gusts, Wandering, Wind};
    use crate::BodyState;

    fn meters(number: f64) -> Length {
        Length::new::<length::meter>(number)
    }

    fn meters_per_second(number: f64) -> Velocity {
        Velocity::new::<velocity::meter_per_second>(number)
    }

    fn wind(north: f64, east: f64, down: f64) -> Vec3<Ned, LinearVelocity> {
        Vec3::new::<velocity::meter_per_second>(north, east, down)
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
        let mut gusts = Gusts::new(conditions(), 1).unwrap();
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
        // At 20 ft, 0.177 + 0.000823 h is 0.19346, and that to the power of -0.4 is 1.9291.
        let published = Vector3::new(1.9291, 1.9291, 1.0);
        for step in [1_000, 5_000, 20_000].map(Micros) {
            let (mean, deviation) = statistics(step);
            let off = deviation.component_div(&published).add_scalar(-1.0);
            assert!(off.amax() < 0.03, "{deviation:?} in steps of {step:?}");
            // The mean of 5000 s is good for sigma sqrt(2 T / 5000 s), which is 0.026 m/s with a time constant of
            // 0.44 s. Three of those are allowed.
            assert!((mean - conditions().mean.si()).amax() < 0.08, "{mean:?}");
        }
    }

    #[test]
    fn gusts_are_as_long_as_the_standard_says() {
        // At 20 ft, h / 0.19346^1.2 is 143.6 ft. Those and the 20 ft of the vertical gusts, flown at 100 m/s.
        let gusts = Gusts::new(conditions(), 1).unwrap();
        assert!((gusts.horizontal.time - 0.4377).abs() < 1e-4);
        assert!((gusts.vertical.time - 0.060_96).abs() < 1e-9);
    }

    /// How much a gust along and one across the flight still have to do with themselves after one time constant,
    /// which takes `steps` steps.
    fn correlations(steps: u32) -> [f64; 2] {
        let mut rng = ChaCha12Rng::seed_from_u64(1);
        let count = 40_000;
        let mut sums = [0.0; 2];
        for _ in 0..count {
            let mut gust = Wandering::start(&mut rng);
            let before = [gust.along(), gust.across()];
            for _ in 0..steps {
                gust.advance(1.0 / f64::from(steps), &mut rng);
            }
            let after = [gust.along(), gust.across()];
            sums = array::from_fn(|axis| sums[axis] + before[axis] * after[axis]);
        }
        sums.map(|sum| sum / f64::from(count))
    }

    /// The model is made for these correlations: `exp(-x)` along the flight and `(1 - x / 2) exp(-x)` across it,
    /// after `x` time constants.
    #[test]
    fn gusts_change_as_fast_as_the_standard_says_at_every_step() {
        for steps in [1, 2, 10] {
            // With 40 000 gusts, chance is worth 0.006.
            let [along, across] = correlations(steps);
            assert!((along - 0.3679).abs() < 0.02, "{along} in {steps} steps");
            assert!((across - 0.1839).abs() < 0.02, "{across} in {steps} steps");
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
        let refused = |conditions| Gusts::new(conditions, 1).unwrap_err();
        let with_height = |feet| GustConditions {
            height_above_ground: Length::new::<length::foot>(feet),
            ..conditions()
        };
        assert!(Gusts::new(with_height(1_000.0), 1).is_ok());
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

    #[test]
    fn a_shear_is_linear_at_every_height() {
        let shear = Wind::Shear {
            ground: wind(1.0, -20.0, 0.0),
            aloft: wind(3.0, 10.0, 0.0),
            height: meters(1_000.0),
        };
        let cases = [
            (-500.0, wind(0.0, -35.0, 0.0)),
            (0.0, wind(1.0, -20.0, 0.0)),
            (500.0, wind(2.0, -5.0, 0.0)),
            (1_000.0, wind(3.0, 10.0, 0.0)),
            (2_000.0, wind(5.0, 40.0, 0.0)),
        ];
        for (height, expected) in cases {
            assert_eq!(shear.at(meters(height)), expected, "{height} m");
        }
    }

    /// A body that flies north at 20 m/s, 1 km up, with its axes along north, east and down.
    fn northbound() -> BodyState {
        let place = Geodetic::new(
            Angle::new::<angle::degree>(-30.0),
            Angle::new::<angle::degree>(100.0),
            meters(1_000.0),
        )
        .unwrap();
        BodyState {
            position: place.to_ecef(),
            velocity: place.ned_to_ecef() * wind(20.0, 0.0, 0.0),
            attitude: Rot::from_raw(*place.ned_to_ecef().raw()),
            rate: Vec3::zeros(),
        }
    }

    #[test]
    fn a_west_wind_comes_from_the_left_of_a_vehicle_that_heads_north() {
        let environment = Environment {
            earth: Earth::wgs84(),
            wind: Wind::Steady(wind(-2.0, 5.0, 0.0)),
            magnetic_field: Vec3::zeros(),
        };
        let found = environment.air_at(&northbound()).unwrap();
        // It moves to the left through the air, and the two metres per second of headwind add to its speed.
        let off = found.velocity.si() - Vector3::new(22.0, -5.0, 0.0);
        assert!(off.norm() < 1e-12, "{:?}", found.velocity);
        let expected = standard_atmosphere(meters(1_000.0)).unwrap();
        assert!(((found.air.pressure / expected.pressure).value - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_air_is_that_of_the_earths_own_height() {
        let environment = Environment {
            earth: Earth {
                height: |_| Ok(Length::new::<length::kilometer>(15.0)),
                ..Earth::wgs84()
            },
            wind: Wind::Calm,
            magnetic_field: Vec3::zeros(),
        };
        let found = environment.air_at(&northbound()).unwrap();
        assert_eq!(found.air, standard_atmosphere(meters(15_000.0)).unwrap());
    }

    #[test]
    fn the_real_earth_turns_once_in_a_sidereal_day() {
        let rate = Earth::wgs84().rate.get::<angular_velocity::revolution_per_hour>();
        assert!((1.0 / rate - 23.934_47).abs() < 1e-5, "{rate}");
    }
}
