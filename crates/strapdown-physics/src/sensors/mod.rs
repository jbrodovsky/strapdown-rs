//! Simulated sensors: true motion with sensor errors added, as sensor events.
//!
//! - [`SensorSuite`] is every sensor of a vehicle that flies in a simulator. The simulator tells it the
//!   [`Truth`] as it goes.
//! - [`SimulatedSensors`] is an IMU and a GNSS receiver along a [`PrescribedMotion`], as a
//!   [`SensorSource`]. It knows the true state behind each report.
//!
//! Both have the same IMU and the same receiver, with [`ImuErrors`] and [`GnssErrors`]. The errors are
//! random, drawn from a seed: the same seed gives the same run in the same build. The stream of random bits
//! never changes, but the normal draws made from it come from `rand_distr`, and may differ if a crate in the
//! build turns on the `std` feature of `num-traits`.
//!
//! Each sensor has a file with its model, and draws from a random stream of its own. So adding one changes
//! nothing that the others report.

mod airspeed;
mod baro;
mod gnss;
mod imu;
mod mag;
mod range;

use core::convert::Infallible;
use core::mem;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::nalgebra::SVector;
use strapdown::uom::si::f64::{Length, Time};
use strapdown::{
    Body, Geodetic, ImuIncrement, MagneticField, Micros, NavError, NavState15, Ned, Rot, SensorEvent, SensorSample,
    SensorSource, Vec3,
};

use crate::{AirRelative, BodyState, PrescribedMotion, Trajectory};
use airspeed::AirspeedSensor;
use baro::Barometer;
use gnss::Receiver;
use imu::Imu;
use mag::Magnetometer;
use range::RangeFinder;

pub use airspeed::AirspeedErrors;
pub use baro::BaroErrors;
pub use gnss::GnssErrors;
pub use imu::ImuErrors;
pub use mag::MagErrors;
pub use range::RangeErrors;

// The random stream of each sensor's errors. A new sensor gets the next number.
const IMU_STREAM: u64 = 1;
const GNSS_STREAM: u64 = 2;
const BARO_STREAM: u64 = 3;
const MAG_STREAM: u64 = 4;
const AIRSPEED_STREAM: u64 = 5;
const RANGE_STREAM: u64 = 6;

/// How many events of a [`SensorSuite`] can be on their way at once.
const PLACES: usize = 32;

/// What the sensors of a flight see at one time.
///
/// All but the antenna of the GNSS receiver are at the centre of mass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Truth {
    /// Where the vehicle is and how it moves.
    pub state: BodyState,
    /// How it moves through the air, and that air.
    pub air: AirRelative,
    /// The magnetic field at the vehicle.
    pub magnetic_field: Vec3<Ned, MagneticField>,
    /// The height above the ground, which is flat.
    pub height_above_ground: Length,
}

impl Truth {
    /// The attitude relative to north, east and down, or `None` within 50 km of the Earth's centre.
    fn body_to_ned(&self) -> Option<Rot<Body, Ned>> {
        let place = Geodetic::from_ecef(&self.state.position).ok()?;
        Some(place.ned_to_ecef().inverse() * self.state.attitude)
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

/// The sensors of a vehicle and their errors, for a [`SensorSuite`]. A sensor that is `None` isn't there.
///
/// # Examples
///
/// ```
/// use strapdown::Micros;
/// use strapdown::uom::si::f64::{Pressure, Time};
/// use strapdown::uom::si::{pressure, time};
/// use strapdown_physics::{BaroErrors, ImuErrors, SensorErrors};
///
/// let errors = SensorErrors {
///     baro: Some(BaroErrors {
///         noise: Pressure::new::<pressure::pascal>(2.0),
///         bias: Pressure::new::<pressure::pascal>(50.0),
///         bias_time_constant: Time::new::<time::hour>(1.0),
///         limit: Pressure::new::<pressure::hectopascal>(1250.0),
///         interval: Micros(20_000),
///         first_at: Micros(0),
///         delay: Micros(10_000),
///     }),
///     ..SensorErrors::new(ImuErrors::bmi088())
/// };
/// assert_eq!(errors.gnss, None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensorErrors {
    /// The IMU. It has no interval here, since it measures whenever [`SensorSuite::sample`] gets an increment, and
    /// no delay: a sample is available at the end of its interval.
    pub imu: ImuErrors,
    /// The GNSS receiver.
    pub gnss: Option<GnssErrors>,
    /// How long after it was measured a fix is available.
    pub gnss_delay: Micros,
    /// The barometer.
    pub baro: Option<BaroErrors>,
    /// The magnetometer.
    pub mag: Option<MagErrors>,
    /// The airspeed sensor.
    pub airspeed: Option<AirspeedErrors>,
    /// The range finder.
    pub range: Option<RangeErrors>,
}

impl SensorErrors {
    /// An IMU with these errors, and no other sensor.
    pub const fn new(imu: ImuErrors) -> Self {
        Self {
            imu,
            gnss: None,
            gnss_delay: Micros(0),
            baro: None,
            mag: None,
            airspeed: None,
            range: None,
        }
    }
}

/// The sensors of a vehicle that flies in a simulator.
///
/// The simulator calls [`sample`](Self::sample) after each of its steps, and then takes every event that has
/// become available. The suite is an [`Iterator`] over those. It gives `None` when there are no more for now,
/// and goes on after the next call.
///
/// The events come in the order in which they are available. Of those available at the same time, the one that
/// was measured first comes first, and the IMU's comes before the others that were measured with it.
///
/// # Examples
///
/// A vehicle that stands still for a second, with an IMU at 100 Hz:
///
/// ```
/// use strapdown::uom::si::f64::Length;
/// use strapdown::uom::si::{length, magnetic_flux_density};
/// use strapdown::{ImuIncrement, Micros, Rot, Vec3, earth_rate, gravity, standard_atmosphere};
/// use strapdown_physics::{AirRelative, BodyState, ImuErrors, SensorErrors, SensorSuite, Truth};
///
/// let state = BodyState {
///     position: Vec3::new::<length::meter>(6_378_137.0, 0.0, 0.0),
///     velocity: Vec3::zeros(),
///     attitude: Rot::identity(),
///     rate: Rot::identity() * earth_rate(),
/// };
/// let truth = Truth {
///     state,
///     air: AirRelative {
///         velocity: Vec3::zeros(),
///         air: standard_atmosphere(Length::new::<length::meter>(0.0))?,
///     },
///     magnetic_field: Vec3::new::<magnetic_flux_density::microtesla>(27.0, -2.0, -15.0),
///     height_above_ground: Length::new::<length::meter>(0.0),
/// };
/// let interval = Micros(10_000);
/// let ideal = ImuIncrement {
///     angle: state.rate * interval.as_time(),
///     velocity: state.attitude.inverse() * -gravity(&state.position) * interval.as_time(),
///     interval,
/// };
///
/// let mut sensors = SensorSuite::new(SensorErrors::new(ImuErrors::bmi088()), 7)?;
/// let mut count = 0;
/// for step in 1..=100 {
///     sensors.sample(Micros(step * interval.0), &truth, Some(ideal));
///     for event in &mut sensors {
///         assert_eq!(event.measured_at, Micros(step * interval.0));
///         count += 1;
///     }
/// }
/// assert_eq!(count, 100);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Debug)]
pub struct SensorSuite {
    imu: Imu,
    gnss: Option<Scheduled<Receiver>>,
    baro: Option<Scheduled<Barometer>>,
    mag: Option<Scheduled<Magnetometer>>,
    airspeed: Option<Scheduled<AirspeedSensor>>,
    range: Option<Scheduled<RangeFinder>>,
    waiting: Waiting,
    /// The time of the last call of `sample`.
    time: Micros,
}

impl SensorSuite {
    /// Sensors that have just been turned on, whose errors are those that `seed` gives.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if an interval or the time constant of a [`ReadingErrors`] is zero, if a
    /// density, a deviation, a limit or a time constant is negative, or if the delays are so long that more than
    /// 32 events could be on their way at once. Returns [`NavError::NonFinite`] if a number is a NaN or an
    /// infinity.
    pub fn new(errors: SensorErrors, seed: u64) -> Result<Self, NavError> {
        let gnss = errors
            .gnss
            .map(|gnss| Receiver::scheduled(gnss, errors.gnss_delay, seed));
        let suite = Self {
            imu: Imu::new(errors.imu, seed)?,
            gnss: gnss.transpose()?,
            baro: scheduled(errors.baro, |errors| Barometer::new(errors, seed))?,
            mag: scheduled(errors.mag, |errors| Magnetometer::new(errors, seed))?,
            airspeed: scheduled(errors.airspeed, |errors| AirspeedSensor::new(errors, seed))?,
            range: scheduled(errors.range, |errors| RangeFinder::new(errors, seed))?,
            waiting: Waiting::default(),
            time: Micros(0),
        };
        if suite.places_needed() > PLACES as u64 {
            return Err(NavError::Invalid {
                what: "sensor delays: too many measurements would be on their way at once",
            });
        }
        Ok(suite)
    }

    /// Lets every sensor that is due at `time` measure `truth`. `increment` is what an ideal IMU reports, if one
    /// of its intervals ends at `time`.
    ///
    /// A sensor measures at the first call at or after each of its times, and its event has the time of the call.
    /// So call this at least as often as the fastest sensor measures.
    ///
    /// Take the events that are available before the next call. There is room for those that are still on their
    /// way and those of one call. In a full suite, the event that is available last is lost.
    pub fn sample(&mut self, time: Micros, truth: &Truth, increment: Option<ImuIncrement>) {
        self.time = time;
        let imu = increment.map(|ideal| SensorEvent {
            measured_at: time,
            available_at: time,
            sample: SensorSample::Imu(self.imu.measure(ideal)),
        });
        let events = [
            imu,
            self.gnss.as_mut().and_then(|sensor| sensor.event(time, truth)),
            self.baro.as_mut().and_then(|sensor| sensor.event(time, truth)),
            self.mag.as_mut().and_then(|sensor| sensor.event(time, truth)),
            self.airspeed.as_mut().and_then(|sensor| sensor.event(time, truth)),
            self.range.as_mut().and_then(|sensor| sensor.event(time, truth)),
        ];
        for event in events.into_iter().flatten() {
            self.waiting.insert(event);
        }
    }

    /// The most events that can be on their way at once, if all that are available are taken after each call.
    fn places_needed(&self) -> u64 {
        let imu = 1;
        [
            self.gnss.as_ref().map_or(0, Scheduled::places_needed),
            self.baro.as_ref().map_or(0, Scheduled::places_needed),
            self.mag.as_ref().map_or(0, Scheduled::places_needed),
            self.airspeed.as_ref().map_or(0, Scheduled::places_needed),
            self.range.as_ref().map_or(0, Scheduled::places_needed),
        ]
        .into_iter()
        .fold(imu, u64::saturating_add)
    }
}

impl Iterator for SensorSuite {
    type Item = SensorEvent;

    /// The next event that is available at the time of the last call of [`sample`](SensorSuite::sample), or
    /// `None` if there are no more for now.
    fn next(&mut self) -> Option<SensorEvent> {
        self.waiting.take(self.time)
    }
}

/// A sensor that measures from time to time.
trait Sensor {
    /// What it reads at `time`, or `None` if it has no reading.
    fn measure(&mut self, time: Micros, truth: &Truth) -> Option<SensorSample>;
}

/// A sensor and when it measures.
#[derive(Clone, Debug)]
struct Scheduled<S> {
    sensor: S,
    /// The time of the next measurement, or `None` if the clock ends before it.
    next: Option<Micros>,
    interval: Micros,
    delay: Micros,
}

/// The sensor that `new` makes from `errors`, with their times. `None` if there are none.
fn scheduled<S, Q: Copy>(
    errors: Option<ReadingErrors<Q>>,
    new: impl FnOnce(ReadingErrors<Q>) -> Result<S, NavError>,
) -> Result<Option<Scheduled<S>>, NavError> {
    let Some(errors) = errors else {
        return Ok(None);
    };
    Ok(Some(Scheduled {
        sensor: new(errors)?,
        next: Some(errors.first_at),
        interval: errors.interval,
        delay: errors.delay,
    }))
}

impl<S: Sensor> Scheduled<S> {
    /// What the sensor reports of `time`, if it is due and has a reading.
    fn event(&mut self, time: Micros, truth: &Truth) -> Option<SensorEvent> {
        if self.next.is_none_or(|next| next > time) {
            return None;
        }
        self.move_on(time);
        Some(SensorEvent {
            measured_at: time,
            available_at: Micros(time.0.saturating_add(self.delay.0)),
            sample: self.sensor.measure(time, truth)?,
        })
    }
}

impl<S> Scheduled<S> {
    /// Moves on from the measurement at `time` to the first of the sensor's times after it. Those that passed
    /// without a call are left out.
    fn move_on(&mut self, time: Micros) {
        let late = self.next.and_then(|next| time.since(next));
        self.next = late
            .and_then(|late| late.0.checked_rem(self.interval.0))
            .and_then(|since_newest| self.interval.0.checked_sub(since_newest))
            .and_then(|until_next| time.0.checked_add(until_next))
            .map(Micros);
    }

    /// The most events of this sensor that can be on their way at once: those measured within one delay, and two
    /// more. One is the newest, which is measured before those that are available by then are taken. The other is
    /// there because calls that come late can bring two measurements closer together than the interval.
    const fn places_needed(&self) -> u64 {
        self.delay.0.div_ceil(self.interval.0).saturating_add(2)
    }
}

/// Events that haven't been given out, in the order in which they will be. The free places are at the end.
#[derive(Clone, Debug, Default)]
struct Waiting {
    places: [Option<SensorEvent>; PLACES],
}

impl Waiting {
    /// Puts `event` behind those that are available before it or with it. If every place is taken, the last event
    /// is lost.
    fn insert(&mut self, event: SensorEvent) {
        let goes_first = |place: &&mut Option<SensorEvent>| {
            place
                .as_ref()
                .is_some_and(|other| other.available_at <= event.available_at)
        };
        let mut moved = Some(event);
        // The event takes its place, and every one behind it moves back by one.
        for place in self.places.iter_mut().skip_while(goes_first) {
            mem::swap(place, &mut moved);
        }
    }

    /// Takes out the first event, if it is available at `time`.
    fn take(&mut self, time: Micros) -> Option<SensorEvent> {
        let first = self.places.first_mut()?;
        let event = first.take_if(|event| event.available_at <= time)?;
        self.places.rotate_left(1);
        Some(event)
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
    fn new(errors: ReadingErrors<f64>, what: &'static str, seed: u64, stream: u64) -> Result<Self, NavError> {
        errors.check(what)?;
        let mut rng = generator(seed, stream);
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
fn check_magnitudes(what: &'static str, numbers: &[f64]) -> Result<(), NavError> {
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

/// The generator of the stream `stream` of the run with `seed`.
fn generator(seed: u64, stream: u64) -> ChaCha12Rng {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    rng.set_stream(stream);
    rng
}

/// A simulated IMU and GNSS receiver carried along a [`PrescribedMotion`].
///
/// The IMU reports once every IMU interval, at the end of the interval, and the receiver at its
/// own times. Both stop at the end of the run; what falls exactly on it is included. The events
/// come in the order of their times, the IMU's first when two share one, and each is available at
/// the time it was measured.
///
/// Each fix is of the antenna's position and velocity, with all three components of the velocity.
/// Its covariances are the squares of the standard deviations in [`GnssErrors`], so a deviation
/// of zero gives a fix that [`Ins`](strapdown::Ins) refuses.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::angle;
/// use strapdown::uom::si::length;
/// use strapdown::{Geodetic, Micros, SensorSource};
/// use strapdown_physics::{ImuErrors, PrescribedMotion, SimulatedSensors, Weave};
///
/// let start = Geodetic::new(
///     Angle::new::<angle::degree>(45.0),
///     Angle::new::<angle::degree>(10.0),
///     Length::new::<length::meter>(100.0),
/// )?;
/// let flight = PrescribedMotion::new(start, Weave::default());
/// let (interval, duration, seed) = (Micros(10_000), Micros(1_000_000), 7);
/// let mut sensors = SimulatedSensors::new(flight, ImuErrors::bmi088(), interval, None, duration, seed)?;
/// let mut samples = 0;
/// while let Ok(Some(_event)) = sensors.next() {
///     samples += 1;
/// }
/// assert_eq!(samples, 100);
/// let difference = sensors.truth().position - flight.truth(duration).position;
/// assert!(difference.norm().get::<length::meter>() < 1e-9);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Debug)]
pub struct SimulatedSensors<M: Trajectory> {
    motion: PrescribedMotion<M>,
    imu: Imu,
    imu_interval: Micros,
    /// The end of the last IMU interval reported.
    imu_time: Micros,
    gnss: Option<Scheduled<Receiver>>,
    duration: Micros,
    /// The time of the last event.
    time: Micros,
}

impl<M: Trajectory> SimulatedSensors<M> {
    /// Sensors on `motion` for a run of `duration`, whose errors are those that `seed` gives.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the IMU or GNSS interval is zero, or if a density, a
    /// deviation, a limit or the time constant is negative, and [`NavError::NonFinite`] if one of
    /// those or the lever arm holds a NaN or an infinity.
    pub fn new(
        motion: PrescribedMotion<M>,
        imu: ImuErrors,
        imu_interval: Micros,
        gnss: Option<GnssErrors>,
        duration: Micros,
        seed: u64,
    ) -> Result<Self, NavError> {
        let imu = Imu::new(imu, seed)?;
        check_interval("imu interval", imu_interval)?;
        let gnss = gnss.map(|errors| Receiver::scheduled(errors, Micros(0), seed));
        Ok(Self {
            motion,
            imu,
            imu_interval,
            imu_time: Micros(0),
            gnss: gnss.transpose()?,
            duration,
            time: Micros(0),
        })
    }

    /// The true state at the time of the last event, or at the start of the run before the first.
    /// Its biases are those of the IMU, as of its last sample.
    pub fn truth(&self) -> NavState15<f64> {
        self.motion
            .truth(self.time)
            .with_biases(Vec3::from_si(self.imu.accel_bias), Vec3::from_si(self.imu.gyro_bias))
    }

    /// The end of the next IMU interval, or `None` if it would end after the run.
    fn next_imu(&self) -> Option<Micros> {
        let end = self.imu_time.0.checked_add(self.imu_interval.0).map(Micros)?;
        Some(end).filter(|end| *end <= self.duration)
    }

    /// The IMU's sample over the interval that ends at `end`.
    fn imu_sample(&mut self, end: Micros) -> SensorSample {
        let ideal = self.motion.increment(self.imu_time, end);
        self.imu_time = end;
        SensorSample::Imu(self.imu.measure(ideal))
    }

    /// The time of the next fix, or `None` if there is none within the run.
    fn next_fix(&self) -> Option<Micros> {
        self.gnss.as_ref()?.next.filter(|next| *next <= self.duration)
    }

    /// The receiver's fix at `time`, if there is a receiver.
    fn gnss_sample(&mut self, time: Micros) -> Option<SensorSample> {
        let gnss = self.gnss.as_mut()?;
        gnss.move_on(time);
        let truth = self.motion.truth(time);
        let body = BodyState {
            position: truth.position,
            velocity: truth.velocity,
            attitude: truth.attitude,
            rate: self.motion.angular_rate(time),
        };
        Some(SensorSample::Gnss(gnss.sensor.fix(&body)))
    }
}

impl<M: Trajectory> SensorSource for SimulatedSensors<M> {
    /// Making the next event cannot fail.
    type Error = Infallible;

    fn next(&mut self) -> Result<Option<SensorEvent>, Infallible> {
        let imu = self.next_imu();
        let fix = self.next_fix();
        // The IMU goes first when both are due at once.
        let due = match (imu, fix) {
            (Some(end), fix) if fix.is_none_or(|fix| end <= fix) => Some((end, self.imu_sample(end))),
            (_, Some(time)) => self.gnss_sample(time).map(|sample| (time, sample)),
            _ => None,
        };
        Ok(due.map(|(time, sample)| {
            self.time = time;
            SensorEvent {
                measured_at: time,
                available_at: time,
                sample,
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use strapdown::nalgebra::{Matrix3, Vector3};
    use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Time, Velocity};
    use strapdown::uom::si::{acceleration, angle, angular_velocity, length, time, velocity};
    use strapdown::{
        AccelBiasWalk, AccelNoise, Body, FixVelocity, Geodetic, GnssFix, GyroBiasWalk, GyroNoise, Micros, NavError,
        RollPitchHeading, SensorEvent, SensorSample, SensorSource, Vec3, earth_rate,
    };

    use super::{GnssErrors, ImuErrors, SimulatedSensors};
    use crate::{PrescribedMotion, Stationary, Trajectory, Weave};

    const STEP: Micros = Micros(10_000);

    fn origin() -> Geodetic {
        Geodetic::new(
            Angle::new::<angle::degree>(45.0),
            Angle::new::<angle::degree>(10.0),
            Length::new::<length::meter>(100.0),
        )
        .unwrap()
    }

    fn weave() -> PrescribedMotion<Weave> {
        PrescribedMotion::new(origin(), Weave::default())
    }

    fn still() -> PrescribedMotion<Stationary> {
        PrescribedMotion::new(
            origin(),
            Stationary {
                attitude: RollPitchHeading {
                    roll: Angle::new::<angle::radian>(0.1),
                    pitch: Angle::new::<angle::radian>(-0.2),
                    heading: Angle::new::<angle::radian>(1.0),
                },
            },
        )
    }

    /// Every error an IMU can have, all large enough to notice.
    fn imu_errors() -> ImuErrors {
        ImuErrors {
            accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
            gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-4),
            accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.05),
            gyro_turn_on: AngularVelocity::new::<angular_velocity::radian_per_second>(2e-3),
            ..ImuErrors::bmi088()
        }
    }

    /// A fix every 100 ms, the first at 4 ms.
    fn gnss_errors() -> GnssErrors {
        GnssErrors {
            position_ned: [1.5, 2.0, 3.0].map(Length::new::<length::meter>),
            velocity_ned: [0.1, 0.15, 0.2].map(Velocity::new::<velocity::meter_per_second>),
            interval: Micros(100_000),
            first_at: Micros(4_000),
            lever_arm: Vec3::new::<length::meter>(0.3, 0.1, -0.2),
        }
    }

    fn exact_gnss() -> GnssErrors {
        GnssErrors {
            position_ned: [Length::new::<length::meter>(0.0); 3],
            velocity_ned: [Velocity::new::<velocity::meter_per_second>(0.0); 3],
            ..gnss_errors()
        }
    }

    fn events<M: Trajectory>(mut sensors: SimulatedSensors<M>) -> Vec<SensorEvent> {
        let mut events = Vec::new();
        loop {
            let Ok(next) = sensors.next();
            let Some(event) = next else { return events };
            events.push(event);
        }
    }

    fn simulate(imu: ImuErrors, gnss: Option<GnssErrors>, duration: Micros, seed: u64) -> SimulatedSensors<Weave> {
        SimulatedSensors::new(weave(), imu, STEP, gnss, duration, seed).unwrap()
    }

    fn imu_events(events: &[SensorEvent]) -> Vec<SensorEvent> {
        let is_imu = |event: &&SensorEvent| matches!(event.sample, SensorSample::Imu(_));
        events.iter().filter(is_imu).copied().collect()
    }

    fn fixes(events: &[SensorEvent]) -> Vec<(Micros, GnssFix)> {
        let fix = |event: &SensorEvent| match event.sample {
            SensorSample::Gnss(fix) => Some((event.measured_at, fix)),
            _ => None,
        };
        events.iter().filter_map(fix).collect()
    }

    #[test]
    fn same_seed_same_events() {
        let run = |seed| events(simulate(imu_errors(), Some(gnss_errors()), Micros(1_000_000), seed));
        assert_eq!(run(7), run(7));
        let (first, other) = (run(7), run(8));
        assert_eq!(first.len(), other.len());
        assert!(first.iter().zip(&other).all(|(a, b)| a.sample != b.sample));
    }

    #[test]
    fn adding_gnss_leaves_the_imu_unchanged() {
        let run = |gnss| events(simulate(imu_errors(), gnss, Micros(1_000_000), 3));
        assert_eq!(imu_events(&run(Some(gnss_errors()))), run(None));
    }

    #[test]
    fn events_come_in_time_order_imu_first_and_end_with_the_duration() {
        let gnss = GnssErrors {
            first_at: Micros(0),
            interval: Micros(15_000),
            ..gnss_errors()
        };
        let events = events(simulate(imu_errors(), Some(gnss), Micros(30_000), 0));
        let order: Vec<_> = events
            .iter()
            .map(|event| {
                assert_eq!(event.available_at, event.measured_at);
                (event.measured_at.0, matches!(event.sample, SensorSample::Gnss(_)))
            })
            .collect();
        let expected = [
            (0, true),
            (10_000, false),
            (15_000, true),
            (20_000, false),
            (30_000, false),
            (30_000, true),
        ];
        assert_eq!(order, expected);
    }

    #[test]
    fn an_exact_imu_reports_the_ideal_increments() {
        let events = events(simulate(ImuErrors::perfect(), None, Micros(25_000), 0));
        assert_eq!(events.len(), 2);
        for (index, event) in (0_u32..).zip(&events) {
            let from = Micros(u64::from(index) * STEP.0);
            let ideal = weave().increment(from, Micros(from.0 + STEP.0));
            assert_eq!(event.sample, SensorSample::Imu(ideal));
        }
    }

    /// The standard deviation of each axis of `samples`.
    fn deviations(samples: &[Vector3<f64>]) -> Vector3<f64> {
        let count = samples.len() as f64;
        let mean = samples.iter().sum::<Vector3<f64>>() / count;
        let squares: Vector3<f64> = samples.iter().map(|x| (x - mean).component_mul(&(x - mean))).sum();
        (squares / (count - 1.0)).map(f64::sqrt)
    }

    fn assert_near(found: Vector3<f64>, expected: f64, tolerance: f64) {
        for deviation in &found {
            assert!(
                (deviation / expected - 1.0).abs() < tolerance,
                "{found} against {expected}"
            );
        }
    }

    #[test]
    fn noise_has_the_stated_density() {
        let errors = ImuErrors::bmi088();
        let sensors = SimulatedSensors::new(still(), errors, STEP, None, Micros(1_000_000_000), 1).unwrap();
        let (angles, velocities): (Vec<_>, Vec<_>) = events(sensors)
            .iter()
            .map(|event| match event.sample {
                SensorSample::Imu(sample) => (*sample.angle.si(), *sample.velocity.si()),
                _ => panic!("not an IMU sample"),
            })
            .unzip();
        assert_eq!(angles.len(), 100_000);
        let root = STEP.as_seconds().sqrt();
        assert_near(deviations(&angles), errors.gyro_noise.si() * root, 0.02);
        assert_near(deviations(&velocities), errors.accel_noise.si() * root, 0.02);
    }

    /// The accelerometer and gyroscope biases after each IMU sample, in SI units.
    fn biases(imu: ImuErrors, samples: u64, seed: u64) -> (Vec<Vector3<f64>>, Vec<Vector3<f64>>) {
        let duration = Micros(samples.saturating_mul(STEP.0));
        let mut sensors = SimulatedSensors::new(still(), imu, STEP, None, duration, seed).unwrap();
        let (mut accel, mut gyro) = (Vec::new(), Vec::new());
        while let Ok(Some(_)) = sensors.next() {
            accel.push(*sensors.truth().accel_bias().si());
            gyro.push(*sensors.truth().gyro_bias().si());
        }
        (accel, gyro)
    }

    #[test]
    fn a_bias_without_a_time_constant_is_a_random_walk() {
        let imu = ImuErrors {
            accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
            gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-4),
            ..ImuErrors::perfect()
        };
        let (accel, gyro) = biases(imu, 100_000, 2);
        let steps = |biases: &[Vector3<f64>]| biases.windows(2).map(|pair| pair[1] - pair[0]).collect::<Vec<_>>();
        let root = STEP.as_seconds().sqrt();
        assert_near(deviations(&steps(&accel)), 1e-3 * root, 0.02);
        assert_near(deviations(&steps(&gyro)), 1e-4 * root, 0.02);
    }

    #[test]
    fn a_gauss_markov_bias_settles_at_its_long_run_deviation() {
        // A time constant of one sample, where only the exact step is right.
        let time_constant = STEP.as_seconds();
        let imu = ImuErrors {
            accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
            gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-4),
            bias_time_constant: Some(STEP.as_time()),
            ..ImuErrors::perfect()
        };
        let (accel, gyro) = biases(imu, 100_000, 4);
        let settled = (time_constant / 2.0).sqrt();
        assert_near(deviations(&accel), 1e-3 * settled, 0.02);
        assert_near(deviations(&gyro), 1e-4 * settled, 0.02);
    }

    #[test]
    fn turn_on_biases_are_drawn_once_with_their_deviation() {
        let imu = ImuErrors {
            accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.05),
            gyro_turn_on: AngularVelocity::new::<angular_velocity::radian_per_second>(2e-3),
            ..ImuErrors::perfect()
        };
        let drawn: (Vec<_>, Vec<_>) = (0..10_000)
            .map(|seed| {
                let truth = simulate(imu, None, STEP, seed).truth();
                (*truth.accel_bias().si(), *truth.gyro_bias().si())
            })
            .unzip();
        assert_near(deviations(&drawn.0), 0.05, 0.03);
        assert_near(deviations(&drawn.1), 2e-3, 0.03);
        // Without walks, they never change.
        let (accel, gyro) = biases(imu, 3, 0);
        assert!(accel.iter().all(|bias| *bias == drawn.0[0]));
        assert!(gyro.iter().all(|bias| *bias == drawn.1[0]));
    }

    #[test]
    fn readings_hold_the_biases() {
        let imu = ImuErrors {
            accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.05),
            gyro_turn_on: AngularVelocity::new::<angular_velocity::radian_per_second>(2e-3),
            accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-2),
            gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-3),
            ..ImuErrors::perfect()
        };
        let mut sensors = simulate(imu, None, STEP, 5);
        let Ok(Some(event)) = sensors.next() else {
            panic!("no event")
        };
        let SensorSample::Imu(sample) = event.sample else {
            panic!("not an IMU sample")
        };
        let ideal = weave().increment(Micros(0), STEP);
        let truth = sensors.truth();
        let seconds = STEP.as_seconds();
        assert!((sample.velocity.si() - ideal.velocity.si() - truth.accel_bias().si() * seconds).norm() < 1e-15);
        assert!((sample.angle.si() - ideal.angle.si() - truth.gyro_bias().si() * seconds).norm() < 1e-15);
    }

    #[test]
    fn readings_saturate() {
        // Gravity, the roll of the weave, the biases and the noise all reach these limits.
        let imu = ImuErrors {
            accel_noise: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.1),
            gyro_noise: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(0.001),
            accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.5),
            gyro_turn_on: AngularVelocity::new::<angular_velocity::radian_per_second>(0.005),
            accel_limit: Acceleration::new::<acceleration::meter_per_second_squared>(1.0),
            gyro_limit: AngularVelocity::new::<angular_velocity::radian_per_second>(0.01),
            ..ImuErrors::perfect()
        };
        let seconds = STEP.as_seconds();
        let (mut velocities, mut angles) = (Vec::new(), Vec::new());
        for event in events(simulate(imu, None, Micros(1_000_000), 0)) {
            let SensorSample::Imu(sample) = event.sample else {
                panic!("not an IMU sample")
            };
            velocities.extend(sample.velocity.si().iter().copied());
            angles.extend(sample.angle.si().iter().copied());
        }
        for (readings, limit) in [(velocities, imu.accel_limit.value), (angles, imu.gyro_limit.value)] {
            let most = limit * seconds;
            assert!(readings.iter().all(|reading| reading.abs() <= most), "beyond {most}");
            // Both ends of the range are reached.
            assert!(readings.iter().any(|reading| reading.to_bits() == most.to_bits()));
            assert!(readings.iter().any(|reading| reading.to_bits() == (-most).to_bits()));
        }
    }

    #[test]
    fn the_gnss_noise_is_not_the_imus() {
        // Unit deviations, so that the turn-on biases and the first fix's noise are the first six
        // draws of their streams.
        let imu = ImuErrors {
            accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(1.0),
            gyro_turn_on: AngularVelocity::new::<angular_velocity::radian_per_second>(1.0),
            ..ImuErrors::perfect()
        };
        let gnss = GnssErrors {
            position_ned: [Length::new::<length::meter>(1.0); 3],
            velocity_ned: [Velocity::new::<velocity::meter_per_second>(1.0); 3],
            ..gnss_errors()
        };
        let mut sensors = simulate(imu, Some(gnss), STEP, 0);
        let drawn = sensors.truth();
        let Ok(Some(event)) = sensors.next() else {
            panic!("no event")
        };
        let SensorSample::Gnss(fix) = event.sample else {
            panic!("not a fix")
        };
        let true_position = antenna(event.measured_at);
        let to_ned = Geodetic::from_ecef(&Vec3::from_si(true_position))
            .unwrap()
            .ned_to_ecef()
            .inverse();
        let noise = to_ned * (fix.position - Vec3::from_si(true_position));
        assert!((noise.si() - drawn.accel_bias().si()).norm() > 1e-3, "{noise:?}");
    }

    /// The true position of the antenna.
    fn antenna(time: Micros) -> Vector3<f64> {
        let truth = weave().truth(time);
        *(truth.position + truth.attitude * exact_gnss().lever_arm).si()
    }

    #[test]
    fn an_exact_fix_is_of_the_antenna() {
        let events = events(simulate(ImuErrors::perfect(), Some(exact_gnss()), Micros(1_000_000), 0));
        let fixes = fixes(&events);
        assert_eq!(fixes.len(), 10);
        let half = Micros(100);
        for (time, fix) in fixes {
            assert!((fix.position.si() - antenna(time)).norm() < 1e-8);
            let FixVelocity::Full { velocity, covariance } = fix.velocity else {
                panic!("no velocity")
            };
            // The central difference takes in the lever arm and the Earth's rotation.
            let (before, after) = (Micros(time.0 - half.0), Micros(time.0 + half.0));
            let expected = (antenna(after) - antenna(before)) / (2.0 * half.as_seconds());
            let error = (velocity.si() - expected).norm();
            assert!(error < 1e-4, "{error} m/s at {time:?}");
            assert_eq!(covariance.si(), &Matrix3::zeros());
            assert_eq!(fix.position_covariance.si(), &Matrix3::zeros());
        }
        // The lever arm's own motion is far larger than that limit.
        let rate = weave().angular_rate(Micros(4_000)) - weave().truth(Micros(4_000)).attitude.inverse() * earth_rate();
        let swing = rate.cross(exact_gnss().lever_arm);
        assert!(swing.norm().get::<velocity::meter_per_second>() > 0.05);
    }

    #[test]
    fn fix_noise_is_along_north_east_and_down() {
        let gnss = GnssErrors {
            interval: STEP,
            ..gnss_errors()
        };
        let duration = Micros(200_000_000);
        let noisy = fixes(&events(simulate(ImuErrors::perfect(), Some(gnss), duration, 9)));
        let exact = GnssErrors {
            interval: STEP,
            ..exact_gnss()
        };
        let exact = fixes(&events(simulate(ImuErrors::perfect(), Some(exact), duration, 9)));
        let (positions, velocities): (Vec<_>, Vec<_>) = noisy
            .iter()
            .zip(&exact)
            .map(|((_, noisy), (_, exact))| {
                let to_ned = Geodetic::from_ecef(&exact.position).unwrap().ned_to_ecef().inverse();
                let (
                    FixVelocity::Full { velocity, covariance },
                    FixVelocity::Full {
                        velocity: true_velocity,
                        ..
                    },
                ) = (noisy.velocity, exact.velocity)
                else {
                    panic!("no velocity")
                };
                assert_eq!(
                    covariance.si(),
                    &Matrix3::from_diagonal(&Vector3::new(0.1 * 0.1, 0.15 * 0.15, 0.2 * 0.2))
                );
                assert_eq!(
                    noisy.position_covariance.si(),
                    &Matrix3::from_diagonal(&Vector3::new(2.25, 4.0, 9.0))
                );
                (
                    *(to_ned * (noisy.position - exact.position)).si(),
                    *(to_ned * (velocity - true_velocity)).si(),
                )
            })
            .unzip();
        let position_deviations = gnss.position_ned.map(|deviation| deviation.get::<length::meter>());
        let velocity_deviations = gnss
            .velocity_ned
            .map(|deviation| deviation.get::<velocity::meter_per_second>());
        for (samples, expected) in [(positions, position_deviations), (velocities, velocity_deviations)] {
            let found = deviations(&samples);
            for (found, expected) in found.iter().zip(expected) {
                assert!((found / expected - 1.0).abs() < 0.03, "{found} against {expected}");
            }
        }
    }

    #[test]
    fn truth_is_that_of_the_last_event() {
        let mut sensors = simulate(ImuErrors::perfect(), Some(exact_gnss()), Micros(20_000), 0);
        assert_eq!(sensors.truth(), weave().truth(Micros(0)));
        for time in [4_000, 10_000, 20_000] {
            let Ok(Some(event)) = sensors.next() else {
                panic!("no event")
            };
            assert_eq!(event.measured_at, Micros(time));
            assert_eq!(sensors.truth(), weave().truth(Micros(time)));
        }
        let Ok(end) = sensors.next();
        assert_eq!(end, None);
        assert_eq!(sensors.truth(), weave().truth(Micros(20_000)));
    }

    #[test]
    fn times_near_the_end_of_the_clock_do_not_overflow() {
        let gnss = GnssErrors {
            first_at: Micros(u64::MAX - 1),
            ..gnss_errors()
        };
        let sensors = SimulatedSensors::new(
            still(),
            ImuErrors::perfect(),
            Micros(u64::MAX),
            Some(gnss),
            Micros(0),
            0,
        );
        assert_eq!(events(sensors.unwrap()), []);
    }

    /// Why `new` refuses these settings.
    fn refusal(imu: ImuErrors, interval: Micros, gnss: Option<GnssErrors>) -> NavError {
        SimulatedSensors::new(weave(), imu, interval, gnss, STEP, 0).unwrap_err()
    }

    #[test]
    fn unusable_settings_are_refused() {
        let good = ImuErrors::bmi088();
        assert!(matches!(refusal(good, Micros(0), None), NavError::Invalid { .. }));
        let gnss = GnssErrors {
            interval: Micros(0),
            ..gnss_errors()
        };
        assert!(matches!(refusal(good, STEP, Some(gnss)), NavError::Invalid { .. }));
        let imu_fields: [fn(&mut ImuErrors, f64); 9] = [
            |imu, x| imu.accel_noise = AccelNoise::from_si(x),
            |imu, x| imu.gyro_noise = GyroNoise::from_si(x),
            |imu, x| imu.accel_bias_walk = AccelBiasWalk::from_si(x),
            |imu, x| imu.gyro_bias_walk = GyroBiasWalk::from_si(x),
            |imu, x| imu.accel_turn_on = Acceleration::new::<acceleration::meter_per_second_squared>(x),
            |imu, x| imu.gyro_turn_on = AngularVelocity::new::<angular_velocity::radian_per_second>(x),
            |imu, x| imu.bias_time_constant = Some(Time::new::<time::second>(x)),
            |imu, x| imu.accel_limit = Acceleration::new::<acceleration::meter_per_second_squared>(x),
            |imu, x| imu.gyro_limit = AngularVelocity::new::<angular_velocity::radian_per_second>(x),
        ];
        for (value, finite) in [(-1.0, true), (f64::NAN, false), (f64::INFINITY, false)] {
            let check = |error| match error {
                NavError::Invalid { .. } => assert!(finite, "{value}: {error}"),
                NavError::NonFinite { .. } => assert!(!finite, "{value}: {error}"),
                _ => panic!("{value}: {error}"),
            };
            for set in imu_fields {
                let mut imu = good;
                set(&mut imu, value);
                check(refusal(imu, STEP, None));
            }
            let mut gnss = gnss_errors();
            gnss.position_ned[2] = Length::new::<length::meter>(value);
            check(refusal(good, STEP, Some(gnss)));
            let mut gnss = gnss_errors();
            gnss.velocity_ned[1] = Velocity::new::<velocity::meter_per_second>(value);
            check(refusal(good, STEP, Some(gnss)));
        }
        let gnss = GnssErrors {
            lever_arm: Vec3::<Body, _>::new::<length::meter>(0.0, f64::NAN, 0.0),
            ..gnss_errors()
        };
        assert!(matches!(refusal(good, STEP, Some(gnss)), NavError::NonFinite { .. }));
    }

    /// The numbers of `imu` in SI units, without a time constant as 0.
    fn numbers(imu: &ImuErrors) -> [f64; 9] {
        [
            imu.accel_noise.si(),
            imu.gyro_noise.si(),
            imu.accel_bias_walk.si(),
            imu.gyro_bias_walk.si(),
            imu.accel_turn_on.value,
            imu.gyro_turn_on.value,
            imu.bias_time_constant.map_or(0.0, |time_constant| time_constant.value),
            imu.accel_limit.value,
            imu.gyro_limit.value,
        ]
    }

    #[test]
    fn the_bmi088_is_its_datasheet() {
        let imu = ImuErrors::bmi088();
        // 175 ug and 14 mdps per root hertz, 24 g and 2000 deg/s, and nothing else.
        let mut expected = [
            175e-6 * 9.806_65,
            14e-3_f64.to_radians(),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            24.0 * 9.806_65,
            2000.0_f64.to_radians(),
        ];
        assert_eq!(numbers(&imu).map(f64::to_bits), expected.map(f64::to_bits));
        assert_eq!(imu.bias_time_constant, None);
        // A vibration multiplies the noise and leaves the rest.
        expected[0] *= 5.0;
        expected[1] *= 5.0;
        assert_eq!(
            numbers(&imu.with_vibration(5.0)).map(f64::to_bits),
            expected.map(f64::to_bits)
        );
    }

    #[test]
    fn a_perfect_imu_has_no_errors_and_no_limits() {
        let expected = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f64::MAX, f64::MAX];
        assert_eq!(
            numbers(&ImuErrors::perfect()).map(f64::to_bits),
            expected.map(f64::to_bits)
        );
        assert_eq!(ImuErrors::perfect().bias_time_constant, None);
    }
}
