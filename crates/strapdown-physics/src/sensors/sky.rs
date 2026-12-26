//! The satellites over a GNSS receiver, and the errors of its fixes that follow from where they are.

use core::f64::consts::FRAC_PI_2;

use rand_chacha::ChaCha12Rng;
use strapdown::nalgebra::{Matrix3, Matrix4, SVector, Vector3, Vector4};
use strapdown::uom::si::f64::{Angle, Length, Time, Velocity};
use strapdown::uom::si::{angle, length, time, velocity};
use strapdown::{Micros, NavError};

use super::{check_magnitudes, gauss_markov_step, normals};

/// The satellites that a receiver can use, and what is wrong with the ranges that it measures to them.
///
/// With these, the error of a fix isn't drawn for north, east and down. It is **what a weighted least-squares fix makes of the
/// errors of the ranges**, with the satellites where they are at that time:
///
/// - The height is worse than the horizontal position, because no satellite is below.
/// - The accuracy changes over the hours, and the fix jumps when a satellite rises or sets.
/// - Houses take satellites away, and the accuracy with them. With fewer than four, or with four in a bad place, there is no fix.
///
/// The receiver knows how large each error usually is, by which it weighs the satellites, and states the covariance that follows.
/// **It knows nothing of the errors themselves.** So on a street, where signals arrive by a detour, it is surer than it should be, as real ones are.
///
/// # The range errors
///
/// | Error | One for | Lasts | Grows towards the horizon |
/// |---|---|---|---|
/// | [orbit and clock](Self::orbit_and_clock) | each satellite | 2 h | no |
/// | [ionosphere](Self::ionosphere) | the sky, as a level and a slope | 1 h | 3 times, as in a thin shell 350 km up |
/// | [troposphere](Self::troposphere) | the sky | 30 min | 10 times at 5°, as in RTCA DO-229 |
/// | [multipath](Self::multipath) | each satellite | [as you say](Self::multipath_time_constant) | 3 times, as in RTCA DO-229 |
/// | [noise](Self::range_noise) | each satellite | one fix | no |
/// | detour | each satellite behind a [house](Self::street) | as long as it is there | from the geometry |
///
/// Those that last are first-order Gauss-Markov processes. Those of the air are what is left **after** the receiver has corrected for
/// it with a standard model.
///
/// # Not simulated
///
/// Which satellites are healthy, disturbances of the ionosphere, signals that somebody jams or forges, loss of lock in fast
/// turns, carrier phase, and the filter inside of a receiver, which smooths its fixes. The orbits are circles, and those of Galileo,
/// GLONASS and `BeiDou` have the right shape but not the true places. A satellite search doesn't take any time.
///
/// # Examples
///
/// A street between houses of 20 m:
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
/// use strapdown_physics::{GnssErrors, GnssSky, GnssSystems, Street};
///
/// let errors = GnssErrors {
///     sky: Some(GnssSky {
///         street: Some(Street {
///             direction: Angle::new::<angle::degree>(30.0),
///             width: Length::new::<length::meter>(15.0),
///             height: Length::new::<length::meter>(20.0),
///         }),
///         ..GnssSky::open(GnssSystems::GpsAndGalileo)
///     }),
///     ..GnssErrors::single_frequency()
/// };
/// assert!(errors.gaps.is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GnssSky {
    /// Whose satellites the receiver uses.
    pub systems: GnssSystems,
    /// It uses no satellite that is lower than this above the horizon: from 0° to 90°.
    pub mask: Angle,
    /// The houses on both sides, or `None` for an open sky.
    pub street: Option<Street>,
    /// The standard deviation of what is wrong with where a satellite says it is, and with its clock, along the range.
    pub orbit_and_clock: Length,
    /// The standard deviation of the delay in the ionosphere that the receiver's correction leaves, straight up. For a receiver that measures
    /// two frequencies it is zero. The slope across the sky has a standard deviation of 0.8 millionths of this number per metre, along
    /// north and along east.
    pub ionosphere: Length,
    /// The standard deviation of the delay in the troposphere that the receiver's correction leaves, straight up.
    pub troposphere: Length,
    /// What the standard deviation of the errors from reflected signals is multiplied by. With 1, it is 0.13 m straight up and 0.45 m at
    /// 5°, as for the antenna of an airliner in RTCA DO-229. Small antennas do worse.
    pub multipath: f64,
    /// How long the errors from reflected signals last. A vehicle that moves leaves them behind sooner.
    pub multipath_time_constant: Time,
    /// The standard deviation of the noise of each range, which is new in every fix.
    pub range_noise: Length,
    /// The standard deviation of the noise of the speed along each range, from which the velocity comes. It is new in every fix.
    pub range_rate_noise: Velocity,
    /// How long after midnight at the start of 2017 a run begins, for the places of the satellites. `None` is a time that is drawn for each
    /// run, within ten days.
    pub starts_at: Option<Time>,
}

/// Whose satellites a receiver uses. Each system has 24 here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GnssSystems {
    /// GPS alone, with the 24 slots of the GPS SPS Performance Standard of 2020, table 3.2-1.
    Gps,
    /// GPS and Galileo.
    GpsAndGalileo,
    /// GPS, Galileo, GLONASS and the satellites of `BeiDou` in medium orbits.
    All,
}

/// A long street with houses of the same height on both sides, and the antenna in its middle at the height of the ground.
///
/// They hide low satellites across the street. The signal of one that is hidden can still arrive by a reflection off the other side, unless
/// that is hidden as well. It then takes a detour of up to the width of the street, and the receiver, which notices only that it is weak,
/// gives it a ninth of the weight.
///
/// **The street goes where the vehicle goes.** A vehicle that climbs doesn't get out of it either.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Street {
    /// Where it leads, clockwise from true north.
    pub direction: Angle,
    /// From house to house.
    pub width: Length,
    /// Of the houses above the antenna.
    pub height: Length,
}

/// How a signal gets to the antenna.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Path {
    Direct,
    /// By this detour, in metres.
    Reflected(f64),
    Blocked,
}

impl Street {
    /// The way of a signal from a satellite in this direction, as a unit vector along north, east and down.
    fn path(&self, direction: &Vector3<f64>) -> Path {
        let (sine, cosine) = libm::sincos(self.direction.value);
        let across = libm::fabs(direction.y * cosine - direction.x * sine);
        // How high the straight signal is where it passes over the side of the street.
        let half_width = self.width.value / 2.0;
        let passes_at = -direction.z * half_width / across;
        // A reflected one comes from the image of the antenna behind the other side, which is three times as far from this one.
        if across <= 0.0 || passes_at >= self.height.value {
            Path::Direct
        } else if 3.0 * passes_at >= self.height.value {
            Path::Reflected(self.width.value * across)
        } else {
            Path::Blocked
        }
    }
}

/// The satellites of one system: circular orbits that are all alike but for their places.
struct Orbits {
    radius: f64,
    inclination_degrees: f64,
}

/// The satellites of a system.
const SLOTS: usize = 24;
/// Those of all systems.
const SATELLITES: usize = 4 * SLOTS;
/// In m^3/s^2.
const GRAVITATIONAL_PARAMETER: f64 = 3.986_004_418e14;
/// In rad/s.
const EARTH_RATE: f64 = 7.292_115e-5;

const GPS: Orbits = Orbits {
    radius: 26_559_700.0,
    inclination_degrees: 55.0,
};
/// The other three have 24 satellites in three planes, evenly spaced.
const OTHERS: [Orbits; 3] = [
    Orbits {
        radius: 29_600_000.0,
        inclination_degrees: 56.0,
    },
    Orbits {
        radius: 25_508_000.0,
        inclination_degrees: 64.8,
    },
    Orbits {
        radius: 27_906_000.0,
        inclination_degrees: 55.0,
    },
];

/// The places of the GPS satellites at the end of 2016: of each plane, where it crosses the equator northwards, and the arguments of latitude
/// of its four satellites. In degrees.
const GPS_PLANES: [(f64, [f64; 4]); 6] = [
    (288.85, [239.54, 133.20, 343.09, 13.22]),
    (348.85, [52.37, 144.75, 281.39, 175.79]),
    (48.85, [83.29, 343.21, 311.08, 212.97]),
    (108.85, [106.64, 236.86, 6.57, 138.77]),
    (168.85, [168.46, 274.01, 37.48, 305.10]),
    (228.85, [210.30, 316.64, 76.62, 106.76]),
];
/// How far the Earth had turned then, in degrees.
const SIDEREAL_ANGLE: f64 = 100.77;

impl Orbits {
    /// Where a satellite is after `seconds`, in metres along the Earth-fixed axes. At the beginning, its plane crossed the equator at
    /// `node` and it had gone `argument` since then, both in degrees.
    fn position(&self, node: f64, argument: f64, seconds: f64) -> Vector3<f64> {
        let mean_motion = libm::sqrt(GRAVITATIONAL_PARAMETER / self.radius) / self.radius;
        let along = argument.to_radians() + mean_motion * seconds;
        let across = (node - SIDEREAL_ANGLE).to_radians() - EARTH_RATE * seconds;
        let ((sine, cosine), (node_sine, node_cosine)) = (libm::sincos(along), libm::sincos(across));
        let (tilt_sine, tilt_cosine) = libm::sincos(self.inclination_degrees.to_radians());
        Vector3::new(
            cosine * node_cosine - sine * tilt_cosine * node_sine,
            cosine * node_sine + sine * tilt_cosine * node_cosine,
            sine * tilt_sine,
        ) * self.radius
    }
}

/// Where every satellite is, in the order of [`GnssSystems`].
pub(super) fn satellites(seconds: f64) -> impl Iterator<Item = Vector3<f64>> {
    let gps = GPS_PLANES.iter().flat_map(move |(node, arguments)| {
        arguments
            .iter()
            .map(move |argument| GPS.position(*node, *argument, seconds))
    });
    let others = OTHERS.iter().flat_map(move |orbits| {
        (0_u8..3).flat_map(move |plane| {
            (0_u8..8).map(move |slot| {
                let (plane, slot) = (f64::from(plane), f64::from(slot));
                orbits.position(120.0 * plane, 45.0 * slot + 15.0 * plane, seconds)
            })
        })
    });
    gps.chain(others)
}

impl GnssSystems {
    pub(super) const fn count(self) -> usize {
        match self {
            Self::Gps => SLOTS,
            Self::GpsAndGalileo => 2 * SLOTS,
            Self::All => SATELLITES,
        }
    }
}

impl GnssSky {
    /// An open sky over the cheap receiver of a drone, which measures one frequency.
    ///
    /// The numbers are of the usual size but not of one receiver: 0.5 m for orbits and clocks, 1 m for the ionosphere, 0.12 m for the troposphere as in
    /// RTCA DO-229, twice the multipath of an airliner for 60 s, noise of 0.2 m and 0.05 m/s, and a mask of 10°.
    pub fn open(systems: GnssSystems) -> Self {
        let meters = Length::new::<length::meter>;
        Self {
            systems,
            mask: Angle::new::<angle::degree>(10.0),
            street: None,
            orbit_and_clock: meters(0.5),
            ionosphere: meters(1.0),
            troposphere: meters(0.12),
            multipath: 2.0,
            multipath_time_constant: Time::new::<time::second>(60.0),
            range_noise: meters(0.2),
            range_rate_noise: Velocity::new::<velocity::meter_per_second>(0.05),
            starts_at: None,
        }
    }

    /// Checks that the numbers can be used.
    pub(super) fn check(&self) -> Result<(), NavError> {
        let street = self
            .street
            .map_or([0.0; 2], |street| [street.width.value, street.height.value]);
        let what = "gnss sky";
        check_magnitudes(
            what,
            &[
                self.mask.value,
                self.orbit_and_clock.value,
                self.ionosphere.value,
                self.troposphere.value,
                self.multipath,
                self.starts_at.map_or(0.0, |time| time.value),
            ],
        )?;
        // An angle of 90° can be off in its last bits.
        if self.mask.value > FRAC_PI_2 + 1e-9 {
            return Err(NavError::Invalid {
                what: "gnss sky: the mask must be from 0 to 90 degrees",
            });
        }
        check_magnitudes("gnss sky: the size of the street", &street)?;
        let direction = self.street.map_or(0.0, |street| street.direction.value);
        if !direction.is_finite() {
            return Err(NavError::NonFinite {
                what: "gnss sky: the direction of the street",
            });
        }
        // The first is a divisor, and the inverses of the others are weights.
        let more_than_zero = [
            self.multipath_time_constant.value,
            self.range_noise.value,
            self.range_rate_noise.value,
        ];
        check_magnitudes(what, &more_than_zero)?;
        if more_than_zero.contains(&0.0) {
            return Err(NavError::Invalid {
                what: "gnss sky: the noise and the time constant must be more than zero",
            });
        }
        Ok(())
    }
}

/// How many times longer the way through the ionosphere is than straight up, for a satellite whose direction has this sine of its
/// elevation: that through a thin shell at a height of 350 km.
pub(super) fn ionosphere_factor(sine: f64) -> f64 {
    const EARTH_OVER_SHELL: f64 = 6371.0 / (6371.0 + 350.0);
    let cosine_squared = 1.0 - sine * sine;
    1.0 / libm::sqrt(1.0 - EARTH_OVER_SHELL * EARTH_OVER_SHELL * cosine_squared)
}

/// The same for the troposphere, as in RTCA DO-229.
pub(super) fn troposphere_factor(sine: f64) -> f64 {
    1.001 / libm::sqrt(0.002_001 + sine * sine)
}

/// The standard deviation of the errors from reflected signals on an airliner, in metres, as in RTCA DO-229.
fn airliner_multipath(sine: f64) -> f64 {
    0.13 + 0.53 * libm::exp(-libm::asin(sine).to_degrees() / 10.0)
}

/// Where the signal goes through the ionosphere, in metres north and east of the receiver.
fn pierce_point(direction: &Vector3<f64>) -> [f64; 2] {
    const EARTH: f64 = 6_371_000.0;
    const SHELL: f64 = 350_000.0;
    let sine = -direction.z;
    // The distance to the shell along the direction, from the law of cosines.
    let distance = libm::sqrt(EARTH * EARTH * sine * sine + 2.0 * EARTH * SHELL + SHELL * SHELL) - EARTH * sine;
    [direction.x * distance, direction.y * distance]
}

/// How long the errors last, in seconds.
const ORBIT_TIME: f64 = 7200.0;
const IONOSPHERE_TIME: f64 = 3600.0;
const TROPOSPHERE_TIME: f64 = 1800.0;
/// The slope of the ionosphere's error across the sky, as a share of the error per metre: for 1 m, that is 0.8 mm per km. We chose it so that the
/// fixes under an open sky are as good as the GPS SPS Performance Standard says of receivers of today.
const IONOSPHERE_SLOPE: f64 = 8e-7;
/// How many times larger the receiver takes the error of a weak signal to be.
const WEAK_SIGNAL: f64 = 3.0;
/// The receiver gives no fix if the geometry makes more of the errors than this: its largest position dilution of precision (PDOP).
const LARGEST_DILUTION: f64 = 25.0;
/// The runs begin within this time, in seconds: ten sidereal days, in which the GPS satellites come back to the same places.
const START_TIMES: f64 = 861_640.0;

/// What a fix gets wrong, in metres and m/s along north, east and down, and what the receiver believes of it.
#[derive(Debug, Clone, Copy)]
pub(super) struct SkyErrors {
    pub(super) position: Vector3<f64>,
    pub(super) velocity: Vector3<f64>,
    pub(super) position_covariance: Matrix3<f64>,
    pub(super) velocity_covariance: Matrix3<f64>,
}

impl SkyErrors {
    /// Those of a receiver whose errors don't depend on the satellites.
    pub(super) fn none() -> Self {
        Self {
            position: Vector3::zeros(),
            velocity: Vector3::zeros(),
            position_covariance: Matrix3::zeros(),
            velocity_covariance: Matrix3::zeros(),
        }
    }
}

/// The errors of the ranges as they go on. All that lasts is in standard deviations.
#[derive(Clone, Debug)]
pub(super) struct Sky {
    settings: GnssSky,
    rng: ChaCha12Rng,
    /// The place of the run's beginning in the days of the satellites, in seconds.
    starts_at: f64,
    /// The time at which the errors were these.
    at: Micros,
    orbit: SVector<f64, SATELLITES>,
    multipath: SVector<f64, SATELLITES>,
    /// The ionosphere's error straight up, and its slope towards the north and the east.
    ionosphere: Vector3<f64>,
    troposphere: SVector<f64, 1>,
}

/// One range: what is wrong with it, and what the receiver believes of it.
struct Range {
    direction: Vector3<f64>,
    error: f64,
    /// The standard deviation that the receiver gives it.
    believed: f64,
    is_weak: bool,
}

/// The sums of a weighted least-squares fix of a position and a clock, or of their rates.
pub(super) struct LeastSquares {
    normal: Matrix4<f64>,
    right: Vector4<f64>,
}

impl LeastSquares {
    pub(super) fn new() -> Self {
        Self {
            normal: Matrix4::zeros(),
            right: Vector4::zeros(),
        }
    }

    pub(super) fn add(&mut self, direction: &Vector3<f64>, error: f64, deviation: f64) {
        // A step towards the satellite shortens the range.
        let row = Vector4::new(-direction.x, -direction.y, -direction.z, 1.0);
        let weight = 1.0 / (deviation * deviation);
        self.normal += row * row.transpose() * weight;
        self.right += row * (weight * error);
    }

    /// The four unknowns (ECEF position or velocity and clock in range units), and their covariance.
    pub(super) fn solve_full(&self) -> Option<(Vector4<f64>, Matrix4<f64>)> {
        let factor = self.normal.cholesky()?;
        let covariance = factor.inverse();
        let solution = factor.solve(&self.right);
        (solution
            .iter()
            .chain(covariance.iter())
            .all(|number| number.is_finite())
            && covariance.diagonal().min() > 0.0)
            .then_some((solution, covariance))
    }

    /// The error of the fix and its covariance, or `None` without enough satellites.
    fn solve(&self) -> Option<(Vector3<f64>, Matrix3<f64>)> {
        let covariance = self.normal.try_inverse()?;
        let position = covariance.fixed_view::<3, 3>(0, 0).into_owned();
        let is_usable = position.iter().all(|number| number.is_finite()) && position.diagonal().min() > 0.0;
        is_usable.then(|| ((covariance * self.right).xyz(), position))
    }
}

impl Sky {
    /// The sky at the beginning of a run, with errors that can be used.
    pub(super) fn new(settings: GnssSky, mut rng: ChaCha12Rng) -> Self {
        // The share of the days that a normal number leaves is as good as even, if it is multiplied by many.
        let [drawn]: [f64; 1] = normals::<1>(&mut rng).into();
        let drawn = drawn * 1e3;
        let drawn = (drawn - libm::floor(drawn)) * START_TIMES;
        let starts_at = settings.starts_at.map_or(drawn, |time| time.value);
        Self {
            settings,
            starts_at,
            at: Micros(0),
            orbit: normals(&mut rng),
            multipath: normals(&mut rng),
            ionosphere: normals(&mut rng),
            troposphere: normals(&mut rng),
            rng,
        }
    }

    /// What is wrong with a fix at `time` and at this place, or `None` if there are too few satellites.
    ///
    /// `position` is in metres along the Earth-fixed axes, and `ned_to_ecef` turns north, east and down there into those.
    pub(super) fn errors(
        &mut self,
        time: Micros,
        position: &Vector3<f64>,
        ned_to_ecef: &Matrix3<f64>,
    ) -> Option<SkyErrors> {
        self.step_to(time);
        let range_noise: SVector<f64, SATELLITES> = normals(&mut self.rng);
        let rate_noise: SVector<f64, SATELLITES> = normals(&mut self.rng);
        let (mut position_fix, mut velocity_fix, mut geometry) =
            (LeastSquares::new(), LeastSquares::new(), LeastSquares::new());
        let seconds = self.starts_at + time.as_seconds();
        let used = self.settings.systems.count();
        for (index, satellite) in satellites(seconds).take(used).enumerate() {
            let direction = ned_to_ecef.tr_mul(&(satellite - position)).normalize();
            let noise = |numbers: &SVector<f64, SATELLITES>| numbers.get(index).copied().unwrap_or_default();
            let Some(range) = self.range(index, direction, noise(&range_noise)) else {
                continue;
            };
            let rate_deviation = self.settings.range_rate_noise.value * if range.is_weak { WEAK_SIGNAL } else { 1.0 };
            position_fix.add(&range.direction, range.error, range.believed);
            velocity_fix.add(&range.direction, noise(&rate_noise) * rate_deviation, rate_deviation);
            geometry.add(&range.direction, 0.0, 1.0);
        }
        let (_, dilution) = geometry.solve()?;
        if dilution.trace() > LARGEST_DILUTION * LARGEST_DILUTION {
            return None;
        }
        let (position, position_covariance) = position_fix.solve()?;
        let (velocity, velocity_covariance) = velocity_fix.solve()?;
        Some(SkyErrors {
            position,
            velocity,
            position_covariance,
            velocity_covariance,
        })
    }

    /// Lets the errors that last go on until `time`. Those of satellites that can't be seen do so too.
    fn step_to(&mut self, time: Micros) {
        let elapsed = time.since(self.at).unwrap_or_default().as_seconds();
        self.at = time;
        let multipath_time = self.settings.multipath_time_constant.value;
        let rng = &mut self.rng;
        step(&mut self.orbit, elapsed, ORBIT_TIME, rng);
        step(&mut self.multipath, elapsed, multipath_time, rng);
        step(&mut self.ionosphere, elapsed, IONOSPHERE_TIME, rng);
        step(&mut self.troposphere, elapsed, TROPOSPHERE_TIME, rng);
    }

    /// The range to a satellite in this direction, or `None` if the receiver doesn't get its signal.
    fn range(&self, index: usize, direction: Vector3<f64>, noise: f64) -> Option<Range> {
        let settings = &self.settings;
        let sine = -direction.z;
        // A satellite that isn't above the horizon is never seen, whatever the mask.
        if sine <= 0.0 || sine < libm::sin(settings.mask.value) {
            return None;
        }
        let detour = match settings.street.map_or(Path::Direct, |street| street.path(&direction)) {
            Path::Direct => None,
            Path::Reflected(detour) => Some(detour),
            Path::Blocked => return None,
        };
        let state = |numbers: &SVector<f64, SATELLITES>| numbers.get(index).copied().unwrap_or_default();
        let [north, east] = pierce_point(&direction);
        let slope = (self.ionosphere.y * north + self.ionosphere.z * east) * IONOSPHERE_SLOPE;
        let orbit = settings.orbit_and_clock.value;
        let ionosphere = settings.ionosphere.value * ionosphere_factor(sine);
        let troposphere = settings.troposphere.value * troposphere_factor(sine);
        let multipath = settings.multipath * airliner_multipath(sine);
        let range_noise = settings.range_noise.value;
        let error = orbit * state(&self.orbit)
            + ionosphere * (self.ionosphere.x + slope)
            + troposphere * self.troposphere.x
            + multipath * state(&self.multipath)
            + range_noise * noise
            + detour.unwrap_or_default();
        let usual = SVector::from([orbit, ionosphere, troposphere, multipath, range_noise]).norm();
        let is_weak = detour.is_some();
        Some(Range {
            direction,
            error,
            believed: usual * if is_weak { WEAK_SIGNAL } else { 1.0 },
            is_weak,
        })
    }
}

/// Steps first-order Gauss-Markov processes with a standard deviation of 1.
fn step<const D: usize>(now: &mut SVector<f64, D>, seconds: f64, time_constant: f64, rng: &mut ChaCha12Rng) {
    let (kept, renewed) = gauss_markov_step(seconds, time_constant);
    *now = *now * kept + normals::<D>(rng) * libm::sqrt(renewed);
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use strapdown::nalgebra::{Matrix3, Vector3};
    use strapdown::uom::si::f64::{Angle, Length, Time};
    use strapdown::uom::si::{angle, length, time};
    use strapdown::{Geodetic, LatitudeLongitude, Micros};

    use super::{GnssSky, GnssSystems, LeastSquares, Path, Sky, SkyErrors, Street, satellites};
    use crate::Seed;

    /// A sidereal day, in seconds.
    const DAY: f64 = 86_164.09;

    /// A place, in metres along the Earth-fixed axes, and the rotation from north, east and down there.
    fn place(latitude: f64, longitude: f64) -> (Vector3<f64>, Matrix3<f64>) {
        let place = LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(latitude),
            longitude: Angle::new::<angle::degree>(longitude),
        };
        let place = Geodetic::new(place, Length::default()).unwrap();
        (
            *place.to_ecef().si(),
            place.ned_to_ecef().raw().to_rotation_matrix().into_inner(),
        )
    }

    fn street() -> Street {
        Street {
            direction: Angle::new::<angle::degree>(0.0),
            width: Length::new::<length::meter>(20.0),
            height: Length::new::<length::meter>(20.0),
        }
    }

    /// The position errors of fixes in `runs` runs at 45 degrees north, one from each.
    fn fixes(sky: GnssSky, runs: u64) -> Vec<Option<SkyErrors>> {
        let (position, ned_to_ecef) = place(45.0, 10.0);
        (0..runs)
            .map(|run| {
                let mut sky = Sky::new(sky, Seed::single(run).generator(0));
                sky.errors(Micros(1_000_000), &position, &ned_to_ecef)
            })
            .collect()
    }

    /// The number below which this share of `numbers` is, in percent.
    fn quantile(mut numbers: Vec<f64>, percent: usize) -> f64 {
        numbers.sort_by(f64::total_cmp);
        numbers[numbers.len().strict_mul(percent) / 100]
    }

    fn horizontal(errors: &SkyErrors) -> f64 {
        errors.position.xy().norm()
    }

    /// They go round twice in a sidereal day, so they are at the same places over the Earth again. The real ones are moved now and then
    /// to keep it so.
    #[test]
    fn the_gps_satellites_come_back_after_a_sidereal_day() {
        for (now, then) in satellites(0.0).zip(satellites(DAY)).take(24) {
            assert!((now - then).norm() < 50_000.0, "{}", (now - then).norm());
        }
    }

    /// The GPS SPS Performance Standard promises a PDOP of 6 or less in 98 % of all places and times, above 5 degrees.
    #[test]
    fn the_geometry_of_gps_is_as_good_as_its_standard_promises() {
        let (mut good, mut all, mut seen) = (0_u32, 0_u32, 0_usize);
        // As many places on each circle of latitude as it is long.
        let circles = [(0.0, 36), (20.0, 34), (40.0, 28), (60.0, 18), (80.0, 6)];
        let south = circles[1..].iter().map(|(latitude, places)| (-latitude, *places));
        for (latitude, places) in circles.into_iter().chain(south) {
            for index in 0..places {
                let (position, ned_to_ecef) = place(latitude, 360.0 * f64::from(index) / f64::from(places) - 180.0);
                for hour in 0..24 {
                    let mut geometry = LeastSquares::new();
                    for satellite in satellites(f64::from(hour) * 3600.0).take(24) {
                        let direction = ned_to_ecef.tr_mul(&(satellite - position)).normalize();
                        if -direction.z > 5.0_f64.to_radians().sin() {
                            geometry.add(&direction, 0.0, 1.0);
                            seen += 1;
                        }
                    }
                    all += 1;
                    good += u32::from(geometry.solve().is_some_and(|(_, dilution)| dilution.trace() <= 36.0));
                }
            }
        }
        let share = f64::from(good) / f64::from(all);
        std::println!(
            "PDOP of at most 6: {share}, satellites: {}",
            seen as f64 / f64::from(all)
        );
        assert!(share > 0.98, "{share}");
    }

    /// The same standard says that receivers of today are good to 3 m horizontally and to 5 m vertically, in 95 % of fixes.
    #[test]
    fn an_open_sky_is_as_good_as_real_receivers_are() {
        let errors: Vec<SkyErrors> = fixes(GnssSky::open(GnssSystems::GpsAndGalileo), 4_000)
            .into_iter()
            .map(|errors| errors.expect("a fix under an open sky"))
            .collect();
        let across = quantile(errors.iter().map(horizontal).collect(), 95);
        let vertical = quantile(errors.iter().map(|errors| errors.position.z.abs()).collect(), 95);
        std::println!("95 %: {across} m horizontally, {vertical} m vertically");
        assert!((1.5..3.0).contains(&across), "{across}");
        assert!((2.5..5.0).contains(&vertical), "{vertical}");
        assert!(vertical > across);
    }

    /// With errors that are independent between the satellites, the receiver knows exactly how wrong it is.
    #[test]
    fn a_receiver_is_as_wrong_as_it_says_if_nothing_is_shared() {
        let sky = GnssSky {
            ionosphere: Length::default(),
            troposphere: Length::default(),
            ..GnssSky::open(GnssSystems::Gps)
        };
        let (mut position, mut velocity, mut count) = (0.0, 0.0, 0.0);
        for errors in fixes(sky, 4_000).into_iter().flatten() {
            let squared = |error: Vector3<f64>, covariance: Matrix3<f64>| {
                error.dot(&(covariance.try_inverse().unwrap() * error)) / 3.0
            };
            position += squared(errors.position, errors.position_covariance);
            velocity += squared(errors.velocity, errors.velocity_covariance);
            count += 1.0;
        }
        assert!((position / count - 1.0).abs() < 0.05, "{}", position / count);
        assert!((velocity / count - 1.0).abs() < 0.05, "{}", velocity / count);
    }

    #[test]
    fn a_street_makes_fixes_worse_than_the_receiver_says() {
        let open = GnssSky::open(GnssSystems::GpsAndGalileo);
        let narrow = GnssSky {
            street: Some(street()),
            ..open
        };
        let summary = |sky| {
            let errors: Vec<SkyErrors> = fixes(sky, 3_000).into_iter().flatten().collect();
            let stated = |errors: &SkyErrors| errors.position_covariance.fixed_view::<2, 2>(0, 0).trace();
            let count = errors.len() as f64;
            let square = errors.iter().map(|errors| horizontal(errors).powi(2)).sum::<f64>() / count;
            let ratio = square / (errors.iter().map(stated).sum::<f64>() / count);
            let median = quantile(errors.iter().map(horizontal).collect(), 50);
            std::println!("{count} fixes, median {median} m, squares {ratio} times those stated");
            (median, ratio)
        };
        let ((open, open_ratio), (narrow, narrow_ratio)) = (summary(open), summary(narrow));
        assert!(narrow > 3.0 * open, "{narrow} {open}");
        assert!(open_ratio < 1.3, "{open_ratio}");
        assert!(narrow_ratio > 1.3, "{narrow_ratio}");
    }

    /// The antenna is 10 m from both sides, which are 20 m high. The street leads north.
    #[test]
    fn houses_hide_what_is_low_across_the_street_and_reflect_some_of_it() {
        let towards = |azimuth: f64, elevation: f64| {
            let (azimuth, elevation) = (azimuth.to_radians(), elevation.to_radians());
            Vector3::new(
                elevation.cos() * azimuth.cos(),
                elevation.cos() * azimuth.sin(),
                -elevation.sin(),
            )
        };
        // The signal is 20 m high at the side of the street at 63 degrees.
        assert_eq!(street().path(&towards(90.0, 64.0)), Path::Direct);
        assert_eq!(street().path(&towards(0.0, 15.0)), Path::Direct);
        // The other side reflects it if it is that high 30 m away, at 34 degrees.
        assert_eq!(street().path(&towards(-90.0, 33.0)), Path::Blocked);
        // The detour, from the image of the antenna: 20 m to the other side of it.
        let direction = towards(90.0, 45.0);
        let far = direction * 1e7;
        let detour = (far - Vector3::new(0.0, -20.0, 0.0)).norm() - far.norm();
        let Path::Reflected(found) = street().path(&direction) else {
            panic!("it is reflected");
        };
        assert!((found - detour).abs() < 1e-3, "{found} and not {detour}");
    }

    #[test]
    fn a_deep_street_leaves_no_fix() {
        let deep = GnssSky {
            street: Some(Street {
                height: Length::new::<length::meter>(500.0),
                ..street()
            }),
            ..GnssSky::open(GnssSystems::Gps)
        };
        let without = fixes(deep, 200).iter().filter(|errors| errors.is_none()).count();
        assert!(without > 150, "{without}");
    }

    #[test]
    fn numbers_that_cannot_be_used_are_refused() {
        let open = GnssSky::open(GnssSystems::Gps);
        assert!(open.check().is_ok());
        let with_mask = |degrees| GnssSky {
            mask: Angle::new::<angle::degree>(degrees),
            ..open
        };
        assert!([0.0, 90.0].iter().all(|degrees| with_mask(*degrees).check().is_ok()));
        assert!(
            [-1.0, 90.1, 180.0]
                .iter()
                .all(|degrees| with_mask(*degrees).check().is_err())
        );
        let silent = GnssSky {
            range_noise: Length::default(),
            ..open
        };
        let endless = GnssSky {
            starts_at: Some(Time::new::<time::second>(f64::INFINITY)),
            ..open
        };
        let negative = GnssSky {
            street: Some(Street {
                width: Length::new::<length::meter>(-1.0),
                ..street()
            }),
            ..open
        };
        for sky in [silent, endless, negative] {
            assert!(sky.check().is_err());
        }
    }
}
