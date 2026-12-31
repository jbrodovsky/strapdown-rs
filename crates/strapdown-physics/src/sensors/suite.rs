//! Every sensor of a vehicle that flies in a simulator, and the order in which their events come.

use core::mem;

use strapdown::uom::si::f64::Pressure;
use strapdown::{
    AngularRate, Body, ImuId, ImuIncrement, LinearAcceleration, MagneticField, Micros, NavError, SensorEvent,
    SensorSample, SourceId, SpareImuSample, Vec3,
};

use super::airspeed::AirspeedSensor;
use super::baro::Barometer;
use super::gnss::Receiver;
use super::imu::{Imu, check_increment};
use super::mag::Magnetometer;
use super::odometry::Odometer;
use super::pose::{HeadingTracker, PositionTracker};
use super::range::RangeFinder;
use super::{
    AirspeedErrors, BaroErrors, FIRST_IMU, GnssErrors, ImuErrors, MORE_RECEIVERS, MagErrors, ODOMETRY_STREAMS,
    OdometryErrors, PoseErrors, RangeErrors, ReadingErrors, SPARE_IMUS, Truth,
};
use crate::Seed;

/// How many events of a [`SensorSuite`] can be on their way at once.
const PLACES: usize = 32;
/// A position and a velocity.
const EVENTS_OF_A_FURTHER_RECEIVER: usize = 2;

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
    /// One or two more IMUs, which measure at the same times and at the same place as the first one. Their noise and their
    /// biases are their own. The first has the number 1, and the second 2, whether the first is there or not. Of the samples
    /// for one time, theirs come before that of the first IMU: what waits for that one then has them all.
    pub spare_imus: [Option<ImuErrors>; 2],
    /// The GNSS receiver.
    pub gnss: Option<GnssErrors>,
    /// One or two more receivers, with noise of their own. A [`GnssFix`](strapdown::GnssFix) doesn't say which receiver it is
    /// from, so theirs come as a [`PositionFix`](strapdown::PositionFix) and a [`VelocityFix`](strapdown::VelocityFix), with the
    /// [source](strapdown::SourceId) 1 for the first of these and 2 for the second. They can't have a
    /// [`sky`](GnssErrors::sky): all receivers on a vehicle look through the same one, and these would each have their own.
    pub more_gnss: [Option<GnssErrors>; 2],
    /// How long after it was measured a fix is available, of all receivers.
    pub gnss_delay: Micros,
    /// The barometer.
    pub baro: Option<BaroErrors>,
    /// The magnetometer.
    pub mag: Option<MagErrors>,
    /// The airspeed sensor.
    pub airspeed: Option<AirspeedErrors>,
    /// The range finder.
    pub range: Option<RangeErrors>,
    /// What shows how the vehicle moves along its own axes, such as wheel encoders and visual odometry.
    pub odometry: [Option<OdometryErrors>; 2],
    /// What sees the vehicle from outside, or sees something of known place from it.
    pub pose: Option<PoseErrors>,
}

impl SensorErrors {
    /// An IMU with these errors, and no other sensor.
    pub const fn new(imu: ImuErrors) -> Self {
        Self {
            imu,
            spare_imus: [None; 2],
            gnss: None,
            more_gnss: [None; 2],
            gnss_delay: Micros(0),
            baro: None,
            mag: None,
            airspeed: None,
            range: None,
            odometry: [None; 2],
            pose: None,
        }
    }
}

/// The receivers beside the first one, just turned on.
fn more_receivers(errors: &SensorErrors, seed: Seed) -> Result<[Option<Scheduled<Receiver>>; 2], NavError> {
    if errors.more_gnss.iter().flatten().any(|receiver| receiver.sky.is_some()) {
        return Err(NavError::Invalid {
            what: "gnss receivers: only the first one can have a sky, because all of them would share it",
        });
    }
    let new = |receiver: Option<GnssErrors>, streams| {
        receiver
            .map(|receiver| Receiver::with_streams(receiver, errors.gnss_delay, seed, streams))
            .transpose()
    };
    let ([first, second], [first_streams, second_streams]) = (errors.more_gnss, MORE_RECEIVERS);
    Ok([new(first, first_streams)?, new(second, second_streams)?])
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
/// use strapdown::{Geodetic, ImuIncrement, Micros, Rot, Vec3, earth_rate, gravity, standard_atmosphere};
/// use strapdown_physics::{AirRelative, BodyState, ImuErrors, Seed, SensorErrors, SensorSuite, Truth};
///
/// let position = Vec3::earth_fixed::<length::meter>(6_378_137.0, 0.0, 0.0);
/// let attitude = Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north();
/// let state = BodyState {
///     position,
///     velocity: Vec3::zeros(),
///     attitude,
///     rate: attitude.inverse() * earth_rate(),
/// };
/// let truth = Truth {
///     state,
///     is_local: false,
///     air: AirRelative {
///         velocity: Vec3::zeros(),
///         air: standard_atmosphere(Length::new::<length::meter>(0.0))?,
///     },
///     magnetic_field: Vec3::north_east_down::<magnetic_flux_density::microtesla>(27.0, -2.0, -15.0),
///     height_above_ground: Length::new::<length::meter>(0.0),
/// };
/// let interval = Micros(10_000);
/// let ideal = ImuIncrement {
///     angle: state.rate * interval.as_time(),
///     velocity: state.attitude.inverse() * -gravity(&state.position) * interval.as_time(),
///     interval,
/// };
///
/// let mut sensors = SensorSuite::new(SensorErrors::new(ImuErrors::bmi088()), Seed::single(7))?;
/// let mut count = 0;
/// for step in 1..=100 {
///     sensors.sample(Micros(step * interval.0), &truth, Some(ideal))?;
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
    spare_imus: [Option<Imu>; 2],
    gnss: Option<Scheduled<Receiver>>,
    more_gnss: [Option<Scheduled<Receiver>>; 2],
    baro: Option<Scheduled<Barometer>>,
    mag: Option<Scheduled<Magnetometer>>,
    airspeed: Option<Scheduled<AirspeedSensor>>,
    range: Option<Scheduled<RangeFinder>>,
    odometry: [Option<Scheduled<Odometer>>; 2],
    position: Option<Scheduled<PositionTracker>>,
    heading: Option<Scheduled<HeadingTracker>>,
    waiting: Waiting,
    /// The time of the last call of `sample`.
    time: Micros,
}

impl SensorSuite {
    /// Sensors that have just been turned on, whose errors are those that `seed` gives.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if an interval, or the time constant of a [`ReadingErrors`] or of a
    /// [`GnssLastingErrors`](crate::GnssLastingErrors) is zero, if a density, a deviation, a limit or a time constant is
    /// negative, if [`GnssGaps`](crate::GnssGaps) take no time or leave none between them, or if the delays are so long that more than
    /// 32 events could be on their way at once. Returns [`NavError::NonFinite`] if a number is a NaN or an
    /// infinity.
    pub fn new(errors: SensorErrors, seed: Seed) -> Result<Self, NavError> {
        let gnss = errors
            .gnss
            .map(|gnss| Receiver::scheduled(gnss, errors.gnss_delay, seed));
        let [first, second] = errors.odometry;
        let [first_stream, second_stream] = ODOMETRY_STREAMS;
        let odometer = |errors: Option<OdometryErrors>, stream| {
            errors
                .map(|errors| Odometer::scheduled(errors, seed, stream))
                .transpose()
        };
        let [first_spare, second_spare] = errors.spare_imus;
        let [first_streams, second_streams] = SPARE_IMUS;
        let spare =
            |errors: Option<ImuErrors>, streams| errors.map(|errors| Imu::new(errors, seed, streams)).transpose();
        let suite = Self {
            imu: Imu::new(errors.imu, seed, FIRST_IMU)?,
            spare_imus: [spare(first_spare, first_streams)?, spare(second_spare, second_streams)?],
            gnss: gnss.transpose()?,
            more_gnss: more_receivers(&errors, seed)?,
            baro: scheduled(errors.baro, |errors| Barometer::new(errors, seed))?,
            mag: scheduled(errors.mag, |errors| Magnetometer::new(errors, seed))?,
            airspeed: scheduled(errors.airspeed, |errors| AirspeedSensor::new(errors, seed))?,
            range: scheduled(errors.range, |errors| RangeFinder::new(errors, seed))?,
            odometry: [odometer(first, first_stream)?, odometer(second, second_stream)?],
            position: errors
                .pose
                .map(|errors| PositionTracker::scheduled(errors, seed))
                .transpose()?,
            heading: errors
                .pose
                .and_then(|errors| HeadingTracker::scheduled(errors, seed))
                .transpose()?,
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
    /// A second call at the same time, without an increment, measures nothing.
    ///
    /// Take the events that are available after every call. There is room for 32, which is enough for those that
    /// are still on their way and those of one call, but not for those of many.
    ///
    /// # Errors
    ///
    /// An error changes nothing. Nothing has measured, no event is lost, and the call can be made again.
    ///
    /// - [`NavError::NonFinite`] if `truth` or `increment` holds a NaN or an infinity.
    /// - [`NavError::Invalid`] if there is a GNSS receiver and `truth` is nowhere on the Earth.
    /// - [`NavError::Invalid`] if there may not be room for the events of every sensor that is due, because too many
    ///   weren't taken. Take those that are available, and call again.
    pub fn sample(&mut self, time: Micros, truth: &Truth, increment: Option<ImuIncrement>) -> Result<(), NavError> {
        self.sample_with(time, truth, increment, None)
    }

    /// The same, with an event that a sensor outside the suite has measured. It is given out with the others.
    pub(crate) fn sample_with(
        &mut self,
        time: Micros,
        truth: &Truth,
        increment: Option<ImuIncrement>,
        other: Option<SensorEvent>,
    ) -> Result<(), NavError> {
        truth.check()?;
        if truth.is_local && (self.gnss.is_some() || self.more_gnss.iter().any(Option::is_some)) {
            return Err(NavError::Invalid {
                what: "gnss receiver: the vehicle is nowhere on the Earth",
            });
        }
        increment.as_ref().map_or(Ok(()), check_increment)?;
        let due = self.count_due(time, increment.is_some());
        if due.saturating_add(usize::from(other.is_some())) > self.waiting.count_free() {
            return Err(NavError::Invalid {
                what: "sensor events: too many wait to be taken",
            });
        }
        self.time = time;
        let now = |sample| SensorEvent {
            measured_at: time,
            available_at: time,
            sample,
        };
        let imu = increment.map(|ideal| now(SensorSample::Imu(self.imu.measure(ideal))));
        let [first_spare, second_spare] = &mut self.spare_imus;
        let spare = |imu: &mut Option<Imu>, number| {
            let increment = imu.as_mut()?.measure(increment?);
            let imu = ImuId(number);
            Some(now(SensorSample::SpareImu(SpareImuSample { imu, increment })))
        };
        let [first, second] = &mut self.odometry;
        let [first_receiver, second_receiver] = &mut self.more_gnss;
        let further = |receiver: &mut Option<Scheduled<Receiver>>, source| {
            receiver
                .as_mut()
                .map_or([None; 2], |receiver| receiver.events_of(SourceId(source), time, truth))
        };
        let [first_position, first_velocity] = further(first_receiver, 1);
        let [second_position, second_velocity] = further(second_receiver, 2);
        let events = [
            spare(first_spare, 1),
            spare(second_spare, 2),
            imu,
            self.gnss.as_mut().and_then(|sensor| sensor.event(time, truth)),
            first_position,
            first_velocity,
            second_position,
            second_velocity,
            self.baro.as_mut().and_then(|sensor| sensor.event(time, truth)),
            self.mag.as_mut().and_then(|sensor| sensor.event(time, truth)),
            self.airspeed.as_mut().and_then(|sensor| sensor.event(time, truth)),
            self.range.as_mut().and_then(|sensor| sensor.event(time, truth)),
            first.as_mut().and_then(|sensor| sensor.event(time, truth)),
            second.as_mut().and_then(|sensor| sensor.event(time, truth)),
            self.position.as_mut().and_then(|sensor| sensor.event(time, truth)),
            self.heading.as_mut().and_then(|sensor| sensor.event(time, truth)),
            other,
        ];
        for event in events.into_iter().flatten() {
            self.waiting.insert(event);
        }
        Ok(())
    }

    /// How many sensors measure at `time`. The IMUs do if they get an increment.
    fn count_due(&self, time: Micros, imu: bool) -> usize {
        let [first, second] = &self.odometry;
        let others = [
            self.gnss.as_ref().is_some_and(|sensor| sensor.is_due(time)),
            self.baro.as_ref().is_some_and(|sensor| sensor.is_due(time)),
            self.mag.as_ref().is_some_and(|sensor| sensor.is_due(time)),
            self.airspeed.as_ref().is_some_and(|sensor| sensor.is_due(time)),
            self.range.as_ref().is_some_and(|sensor| sensor.is_due(time)),
            first.as_ref().is_some_and(|sensor| sensor.is_due(time)),
            second.as_ref().is_some_and(|sensor| sensor.is_due(time)),
            self.position.as_ref().is_some_and(|sensor| sensor.is_due(time)),
            self.heading.as_ref().is_some_and(|sensor| sensor.is_due(time)),
        ];
        let imus = if imu { self.count_imus() } else { 0 };
        let receivers = self.more_gnss.iter().flatten().filter(|sensor| sensor.is_due(time));
        let fixes = receivers.count().saturating_mul(EVENTS_OF_A_FURTHER_RECEIVER);
        let others = others.into_iter().filter(|due| *due).count();
        others.saturating_add(fixes).saturating_add(imus)
    }

    fn count_imus(&self) -> usize {
        self.spare_imus.iter().flatten().count().saturating_add(1)
    }

    /// The true biases of the accelerometer and the gyroscope at the last IMU sample, or those of turning it on
    /// before the first.
    pub fn imu_biases(&self) -> (Vec3<Body, LinearAcceleration>, Vec3<Body, AngularRate>) {
        self.imu.biases()
    }

    /// The true bias of the barometer at its last measurement, which may still be on its way, or that of turning
    /// it on before the first. `None` if there is no barometer.
    pub fn baro_bias(&self) -> Option<Pressure> {
        self.baro.as_ref().map(|baro| baro.sensor.bias())
    }

    /// The true bias of the magnetometer at its last measurement, which may still be on its way, or that of turning
    /// it on before the first. `None` if there is no magnetometer.
    pub fn mag_bias(&self) -> Option<Vec3<Body, MagneticField>> {
        self.mag.as_ref().map(|mag| mag.sensor.bias())
    }

    /// The most events that can be on their way at once, if all that are available are taken after each call.
    fn places_needed(&self) -> u64 {
        let imus = self.count_imus() as u64;
        let [first, second] = &self.odometry;
        let receivers = self.more_gnss.iter().flatten().map(Scheduled::places_needed);
        let fixes = receivers
            .fold(0, u64::saturating_add)
            .saturating_mul(EVENTS_OF_A_FURTHER_RECEIVER as u64);
        [
            self.gnss.as_ref().map_or(0, Scheduled::places_needed),
            self.baro.as_ref().map_or(0, Scheduled::places_needed),
            self.mag.as_ref().map_or(0, Scheduled::places_needed),
            self.airspeed.as_ref().map_or(0, Scheduled::places_needed),
            self.range.as_ref().map_or(0, Scheduled::places_needed),
            first.as_ref().map_or(0, Scheduled::places_needed),
            second.as_ref().map_or(0, Scheduled::places_needed),
            self.position.as_ref().map_or(0, Scheduled::places_needed),
            self.heading.as_ref().map_or(0, Scheduled::places_needed),
        ]
        .into_iter()
        .fold(imus.saturating_add(fixes), u64::saturating_add)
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
pub(super) trait Sensor {
    /// What it reads at `time`, or `None` if it has no reading.
    fn measure(&mut self, time: Micros, truth: &Truth) -> Option<SensorSample>;
}

/// A sensor and when it measures.
#[derive(Clone, Debug)]
pub(super) struct Scheduled<S> {
    pub(super) sensor: S,
    /// The time of the next measurement, or `None` if the clock ends before it.
    pub(super) next: Option<Micros>,
    pub(super) interval: Micros,
    pub(super) delay: Micros,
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
    pub(super) fn event(&mut self, time: Micros, truth: &Truth) -> Option<SensorEvent> {
        if !self.is_due(time) {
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
    /// Whether the sensor measures if it is asked to at `time`.
    fn is_due(&self, time: Micros) -> bool {
        self.next.is_some_and(|next| next <= time)
    }

    /// Moves on from the measurement at `time` to the first of the sensor's times after it. Those that passed
    /// without a call are left out.
    pub(super) fn move_on(&mut self, time: Micros) {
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
    /// How many more events there is room for.
    fn count_free(&self) -> usize {
        self.places.iter().filter(|place| place.is_none()).count()
    }

    /// Puts `event` behind those that are available before it or with it. There must be a free place, or the last
    /// event is lost.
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
