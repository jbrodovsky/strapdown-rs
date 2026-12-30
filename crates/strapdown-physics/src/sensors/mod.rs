//! Simulated sensors: true motion with sensor errors added, as sensor events.
//!
//! - [`SensorSuite`] is every sensor of a vehicle that flies in a simulator. The simulator tells it the
//!   [`Truth`] as it goes.
//! - [`SimulatedSensors`] is an IMU and a GNSS receiver along a [`PrescribedMotion`](crate::PrescribedMotion), as a
//!   [`SensorSource`](strapdown::SensorSource). It knows the true state behind each report.
//!
//! Both have the same IMU and the same receiver, with [`ImuErrors`] and [`GnssErrors`]. The errors are
//! random, drawn from a seed: the same seed gives the same run in the same build. The stream of random bits
//! never changes, but the normal draws made from it come from `rand_distr`, and may differ if a crate in the
//! build turns on the `std` feature of `num-traits`. A [`Seed`] names the vehicle too, so the sensors of two vehicles in
//! one run have errors of their own.
//!
//! [`AddedGnssErrors`] makes the fixes of a real recording worse, also from a seed.
//! [`raw_gnss`] provides per-satellite signals, sampled by its caller at each requested epoch.
//!
//! Each sensor has a file with its model, and draws from a random stream of its own. So adding one changes
//! nothing that the others report.

mod added_gnss;
mod airspeed;
mod allan;
mod baro;
mod catalogue;
mod flicker;
mod gnss;
mod grade;
mod imu;
mod mag;
mod odometry;
mod pose;
mod range;
pub mod raw_gnss;
mod simulated;
mod sky;
mod suite;

use rand_chacha::ChaCha12Rng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::nalgebra::SVector;
use strapdown::uom::si::f64::{Length, Time};
use strapdown::{AngularRate, Body, Ecef, Geodetic, MagneticField, Micros, NavError, Ned, Rot, Vec3, earth_rate};

use crate::{AirRelative, BodyState, Seed};

pub use added_gnss::AddedGnssErrors;
pub use airspeed::AirspeedErrors;
pub use allan::{AllanTerm, ImuAllanDeviation};
pub use baro::BaroErrors;
pub use catalogue::ImuModel;
pub use gnss::{GnssErrors, GnssGaps, GnssLastingErrors};
pub use grade::ImuGrade;
pub use imu::{ImuErrors, ImuFilterNoise};
pub use mag::MagErrors;
pub use odometry::OdometryErrors;
pub use pose::PoseErrors;
pub use range::RangeErrors;
pub use simulated::SimulatedSensors;
pub use sky::{GnssSky, GnssSystems, Street};
pub use suite::{SensorErrors, SensorSuite};

// What the random numbers of each sensor's errors are for. Two numbers belong to others: 0 to the gusts, and 3
// to the errors of a filter's start, which are drawn outside this crate. A new sensor gets the next number.
const GNSS_STREAM: u32 = 2;
const BARO_STREAM: u32 = 4;
const MAG_STREAM: u32 = 5;
const AIRSPEED_STREAM: u32 = 6;
const RANGE_STREAM: u32 = 7;
const ODOMETRY_STREAMS: [u32; 2] = [8, 9];
const POSITION_STREAM: u32 = 10;
const HEADING_STREAM: u32 = 11;
// 12 is for the slip of a rover's wheels.
const GNSS_LASTING_STREAM: u32 = 13;
const ADDED_GNSS_STREAM: u32 = 14;
const ADDED_GNSS_LASTING_STREAM: u32 = 15;
// 16 and 17 are those of the first IMU, as 1 is.
const GNSS_SKY_STREAM: u32 = 18;
// 19 to 24 are those of the spare IMUs.
// 25 and 26 are for the raw GNSS signal model and its injected faults (raw_gnss).

/// What the random numbers of a GNSS receiver are for.
#[derive(Clone, Copy, Debug)]
struct ReceiverStreams {
    noise: u32,
    lasting: u32,
    sky: u32,
}

const FIRST_RECEIVER: ReceiverStreams = ReceiverStreams {
    noise: GNSS_STREAM,
    lasting: GNSS_LASTING_STREAM,
    sky: GNSS_SKY_STREAM,
};
const MORE_RECEIVERS: [ReceiverStreams; 2] = [
    ReceiverStreams {
        noise: 27,
        lasting: 28,
        sky: 29,
    },
    ReceiverStreams {
        noise: 30,
        lasting: 31,
        sky: 33,
    },
];
// 32 is for the waves under a boat.

/// What the random numbers of an IMU are for.
#[derive(Clone, Copy, Debug)]
struct ImuStreams {
    /// The noise and the walks of the biases.
    noise: u32,
    flicker: u32,
    calibration: u32,
}

const FIRST_IMU: ImuStreams = ImuStreams {
    noise: 1,
    flicker: 16,
    calibration: 17,
};
const SPARE_IMUS: [ImuStreams; 2] = [
    ImuStreams {
        noise: 19,
        flicker: 20,
        calibration: 21,
    },
    ImuStreams {
        noise: 22,
        flicker: 23,
        calibration: 24,
    },
];

/// What the sensors of a flight see at one time.
///
/// All but the antenna of the GNSS receiver are at the centre of mass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Truth {
    /// Where the vehicle is and how it moves.
    pub state: BodyState,
    /// Whether the vehicle is on a [local plane](strapdown::TangentPlane::local), which is nowhere on the Earth. The
    /// axes of `state` are then north, east and down, and the ground doesn't turn. A [`SensorSuite`] with a GNSS
    /// receiver refuses this.
    pub is_local: bool,
    /// How it moves through the air, and that air.
    pub air: AirRelative,
    /// The magnetic field at the vehicle.
    pub magnetic_field: Vec3<Ned, MagneticField>,
    /// The height above the ground, which is flat.
    pub height_above_ground: Length,
}

impl Truth {
    /// Checks that every number is finite.
    fn check(&self) -> Result<(), NavError> {
        let (state, AirRelative { velocity, air }) = (&self.state, &self.air);
        let vectors = [
            state.position.si(),
            state.velocity.si(),
            state.rate.si(),
            velocity.si(),
            self.magnetic_field.si(),
        ];
        let numbers = [
            air.temperature.value,
            air.pressure.value,
            air.density.value,
            self.height_above_ground.value,
        ];
        let attitude = state.attitude.raw().coords;
        let mut all = vectors.into_iter().flatten().chain(&attitude).chain(&numbers);
        if !all.all(|number| number.is_finite()) {
            return Err(NavError::NonFinite { what: "truth" });
        }
        Ok(())
    }

    /// The attitude relative to north, east and down, or `None` within 50 km of the Earth's centre.
    fn body_to_ned(&self) -> Option<Rot<Body, Ned>> {
        if self.is_local {
            return Some(Rot::from_raw(*self.state.attitude.raw()));
        }
        let place = Geodetic::from_ecef(&self.state.position).ok()?;
        Some(place.ned_to_ecef().inverse() * self.state.attitude)
    }

    /// How fast the ground turns relative to inertial space.
    fn ground_rate(&self) -> Vec3<Ecef, AngularRate> {
        if self.is_local { Vec3::zeros() } else { earth_rate() }
    }
}

/// The errors of a simulated sensor that reads a number or a few, and when it measures. `Q` is what it reads,
/// such as a pressure.
///
/// [`BaroErrors`], [`MagErrors`], [`AirspeedErrors`] and [`RangeErrors`] are these, and say what each sensor
/// reads when it has no errors. [`SensorSuite::new`] refuses numbers that are negative or not finite, an
/// interval of zero and a time constant of zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadingErrors<Q> {
    /// The standard deviation of the noise, which is new in every reading. Each sample states this number as its
    /// `sigma`. **The bias isn't in it**, so a filter that doesn't estimate the bias has to allow for it.
    pub noise: Q,
    /// The standard deviation of the bias, at the first reading and at any later one.
    pub bias: Q,
    /// How fast the bias drifts: after this time, all but 1/e of it is forgotten, and new bias has taken its
    /// place. It is a first-order Gauss-Markov process. A time much longer than the flight gives a bias that
    /// hardly changes.
    ///
    /// A filter that models the bias as a random walk should give it a density of
    /// `bias * sqrt(2 / bias_time_constant)`. That holds for a run much shorter than this time.
    pub bias_time_constant: Time,
    /// The largest number that the sensor can read, on either side of zero. Readings beyond it stop there.
    pub limit: Q,
    /// The time from one reading to the next.
    pub interval: Micros,
    /// The time of the first reading.
    pub first_at: Micros,
    /// How long after it was measured a reading is available.
    pub delay: Micros,
}

impl<Q> ReadingErrors<Q> {
    /// The same errors with `number` of each quantity in its place.
    fn map(self, number: impl Fn(Q) -> f64) -> ReadingErrors<f64> {
        ReadingErrors {
            noise: number(self.noise),
            bias: number(self.bias),
            bias_time_constant: self.bias_time_constant,
            limit: number(self.limit),
            interval: self.interval,
            first_at: self.first_at,
            delay: self.delay,
        }
    }
}

impl ReadingErrors<f64> {
    /// Checks that every number can be used. An error calls them `what`.
    fn check(&self, what: &'static str) -> Result<(), NavError> {
        check_interval(what, self.interval)?;
        let time_constant = self.bias_time_constant.value;
        check_magnitudes(what, &[self.noise, self.bias, time_constant, self.limit])?;
        if time_constant <= 0.0 {
            return Err(NavError::Invalid { what });
        }
        Ok(())
    }
}

/// Reads `D` true numbers with the errors of a sensor. All are in the SI unit of what the sensor reads.
#[derive(Clone, Debug)]
struct Gauge<const D: usize> {
    errors: ReadingErrors<f64>,
    rng: ChaCha12Rng,
    bias: SVector<f64, D>,
    /// The time at which the bias was this.
    bias_at: Micros,
}

impl<const D: usize> Gauge<D> {
    /// A gauge that has just been turned on, if its errors can be used. An error calls them `what`.
    fn new(errors: ReadingErrors<f64>, what: &'static str, seed: Seed, stream: u32) -> Result<Self, NavError> {
        errors.check(what)?;
        let mut rng = seed.generator(stream);
        let bias = normals(&mut rng) * errors.bias;
        Ok(Self {
            errors,
            rng,
            bias,
            bias_at: Micros(0),
        })
    }

    /// What the sensor reads at `time` where one without errors would read `truth`.
    fn read(&mut self, time: Micros, truth: [f64; D]) -> [f64; D] {
        let errors = self.errors;
        let elapsed = time.since(self.bias_at).unwrap_or_default();
        let (kept, renewed) = gauss_markov_step(elapsed.as_seconds(), errors.bias_time_constant.value);
        self.bias = self.bias * kept + normals(&mut self.rng) * (errors.bias * libm::sqrt(renewed));
        self.bias_at = time;
        let reading = SVector::from(truth) + self.bias + normals(&mut self.rng) * errors.noise;
        reading.map(|number| number.clamp(-errors.limit, errors.limit)).into()
    }

    /// The bias at the last reading, or that of turning it on before the first.
    fn bias(&self) -> [f64; D] {
        self.bias.into()
    }

    /// The standard deviation that a sample states.
    const fn sigma(&self) -> f64 {
        self.errors.noise
    }

    const fn limit(&self) -> f64 {
        self.errors.limit
    }
}

/// The exact step of a first-order Gauss-Markov process over `seconds`: the factor that is left of its value, and
/// the share of its long-run variance that is new.
fn gauss_markov_step(seconds: f64, time_constant: f64) -> (f64, f64) {
    let ratio = seconds / time_constant;
    // `expm1` keeps the digits of 1 - exp(-2 ratio) when the ratio is small.
    (libm::exp(-ratio), -libm::expm1(-2.0 * ratio))
}

/// Checks that `interval` is not zero.
fn check_interval(what: &'static str, interval: Micros) -> Result<(), NavError> {
    if interval == Micros(0) {
        return Err(NavError::Invalid { what });
    }
    Ok(())
}

/// Checks that every one of `numbers` is finite and not negative.
pub(crate) fn check_magnitudes(what: &'static str, numbers: &[f64]) -> Result<(), NavError> {
    if !numbers.iter().all(|number| number.is_finite()) {
        return Err(NavError::NonFinite { what });
    }
    if numbers.iter().any(|number| *number < 0.0) {
        return Err(NavError::Invalid { what });
    }
    Ok(())
}

/// `D` independent draws from the standard normal distribution.
fn normals<const D: usize>(rng: &mut ChaCha12Rng) -> SVector<f64, D> {
    SVector::from_fn(|_, _| StandardNormal.sample(rng))
}
