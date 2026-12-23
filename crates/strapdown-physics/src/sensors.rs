//! Simulated IMU and GNSS: exactly known motion with sensor errors added, as sensor events.
//!
//! [`SimulatedSensors`] is a [`SensorSource`] that reports what an IMU and a GNSS receiver with
//! [`ImuErrors`] and [`GnssErrors`] would along a [`PrescribedMotion`], and knows the true state
//! behind each report. The errors are random, drawn from a seed: the same seed gives the same run
//! in the same build. The stream of random bits never changes, but the normal draws made from it
//! come from `rand_distr`, and may differ if a crate in the build turns on the `std` feature of
//! `num-traits`.

use core::convert::Infallible;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::nalgebra::{Matrix3, Vector3};
use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::{acceleration, angular_velocity, length, velocity};
use strapdown::{
    AccelBiasWalk, AccelNoise, Body, Covariance, Ecef, FixVelocity, Geodetic, GnssFix, GyroBiasWalk, GyroNoise,
    ImuIncrement, LinearVelocity, Micros, NavError, NavState15, Position, SensorEvent, SensorSample, SensorSource,
    Vec3, earth_rate,
};

use crate::{PrescribedMotion, Trajectory};

/// The random stream of the IMU's errors.
const IMU_STREAM: u64 = 1;
/// The random stream of the GNSS receiver's errors, apart from the IMU's so that having a
/// receiver changes nothing the IMU reports.
const GNSS_STREAM: u64 = 2;

/// The errors of a simulated IMU. Every axis of each sensor has the same, independently of the
/// others.
///
/// [`SimulatedSensors::new`] refuses numbers that are negative or not finite.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Acceleration, AngularVelocity};
/// use strapdown::uom::si::{acceleration, angular_velocity};
/// use strapdown_physics::ImuErrors;
///
/// let imu = ImuErrors {
///     accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
///     gyro_turn_on: AngularVelocity::new::<angular_velocity::degree_per_second>(0.05),
///     ..ImuErrors::bmi088().with_vibration(5.0)
/// };
/// assert_eq!(imu.gyro_noise, ImuErrors::bmi088().gyro_noise * 5.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuErrors {
    /// The noise of the accelerometer.
    pub accel_noise: AccelNoise,
    /// The noise of the gyroscope.
    pub gyro_noise: GyroNoise,
    /// The random walk that drives the accelerometer bias.
    pub accel_bias_walk: AccelBiasWalk,
    /// The random walk that drives the gyroscope bias.
    pub gyro_bias_walk: GyroBiasWalk,
    /// The standard deviation of the accelerometer bias at the start of a run.
    pub accel_turn_on: Acceleration,
    /// The standard deviation of the gyroscope bias at the start of a run.
    pub gyro_turn_on: AngularVelocity,
    /// The time constant with which the biases fall back towards zero: each is then a first-order
    /// Gauss-Markov process. With `None` each is a random walk.
    pub bias_time_constant: Option<Time>,
    /// The largest specific force the accelerometer can read on an axis.
    pub accel_limit: Acceleration,
    /// The largest angular rate the gyroscope can read on an axis.
    pub gyro_limit: AngularVelocity,
}

impl ImuErrors {
    /// An IMU with no errors and no limit that any motion reaches.
    pub fn perfect() -> Self {
        Self {
            accel_noise: AccelNoise::from_si(0.0),
            gyro_noise: GyroNoise::from_si(0.0),
            accel_bias_walk: AccelBiasWalk::from_si(0.0),
            gyro_bias_walk: GyroBiasWalk::from_si(0.0),
            accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.0),
            gyro_turn_on: AngularVelocity::new::<angular_velocity::radian_per_second>(0.0),
            bias_time_constant: None,
            // The largest numbers there are. They are in SI units because as many g would overflow.
            accel_limit: Acceleration::new::<acceleration::meter_per_second_squared>(f64::MAX),
            gyro_limit: AngularVelocity::new::<angular_velocity::radian_per_second>(f64::MAX),
        }
    }

    /// The Bosch BMI088 as its datasheet has it: noise of 175 ug and 14 mdps per root hertz, and ranges of
    /// 24 g and 2000 deg/s. It has no biases; set the walks and turn-on deviations for those.
    pub fn bmi088() -> Self {
        Self {
            accel_noise: AccelNoise::per_root_hertz::<acceleration::standard_gravity>(175e-6),
            gyro_noise: GyroNoise::per_root_hertz::<angular_velocity::degree_per_second>(14e-3),
            accel_limit: Acceleration::new::<acceleration::standard_gravity>(24.0),
            gyro_limit: AngularVelocity::new::<angular_velocity::degree_per_second>(2000.0),
            ..Self::perfect()
        }
    }

    /// These errors with both noise densities multiplied by `factor`, for an IMU on a vehicle
    /// that shakes it.
    #[must_use]
    pub fn with_vibration(self, factor: f64) -> Self {
        Self {
            accel_noise: self.accel_noise * factor,
            gyro_noise: self.gyro_noise * factor,
            ..self
        }
    }

    /// Checks that every number is finite and not negative. The error names the first that isn't.
    fn check(&self) -> Result<(), NavError> {
        let time_constant = self.bias_time_constant.map_or(0.0, |time_constant| time_constant.value);
        for (what, number) in [
            ("imu accelerometer noise", self.accel_noise.si()),
            ("imu gyroscope noise", self.gyro_noise.si()),
            ("imu accelerometer bias walk", self.accel_bias_walk.si()),
            ("imu gyroscope bias walk", self.gyro_bias_walk.si()),
            ("imu accelerometer turn-on bias", self.accel_turn_on.value),
            ("imu gyroscope turn-on bias", self.gyro_turn_on.value),
            ("imu bias time constant", time_constant),
            ("imu accelerometer limit", self.accel_limit.value),
            ("imu gyroscope limit", self.gyro_limit.value),
        ] {
            check_magnitudes(what, &[number])?;
        }
        Ok(())
    }
}

/// The errors of a simulated GNSS receiver, and when and where it measures.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GnssErrors {
    /// The standard deviations of the position noise along north, east and down.
    pub position_ned: [Length; 3],
    /// The standard deviations of the velocity noise along north, east and down.
    pub velocity_ned: [Velocity; 3],
    /// The time from one fix to the next.
    pub interval: Micros,
    /// The time of the first fix.
    pub first_at: Micros,
    /// From the point the navigation state describes to the antenna, along the body axes: forward, right and
    /// down.
    pub lever_arm: Vec3<Body, Position>,
}

impl GnssErrors {
    /// Checks that the interval is not zero and that the numbers can be used.
    fn check(&self) -> Result<(), NavError> {
        check_interval("gnss interval", self.interval)?;
        if !self.lever_arm.si().iter().all(|component| component.is_finite()) {
            return Err(NavError::NonFinite { what: "gnss lever arm" });
        }
        check_magnitudes("gnss position noise", &self.position_deviations())?;
        check_magnitudes("gnss velocity noise", &self.velocity_deviations())
    }

    /// The standard deviations of the position noise, in metres.
    fn position_deviations(&self) -> [f64; 3] {
        self.position_ned.map(|deviation| deviation.value)
    }

    /// The standard deviations of the velocity noise, in m/s.
    fn velocity_deviations(&self) -> [f64; 3] {
        self.velocity_ned.map(|deviation| deviation.value)
    }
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

/// Three independent draws from the standard normal distribution.
fn normals(rng: &mut ChaCha12Rng) -> Vector3<f64> {
    Vector3::from_fn(|_, _| StandardNormal.sample(rng))
}

/// The generator of the stream `stream` of the run with `seed`.
fn generator(seed: u64, stream: u64) -> ChaCha12Rng {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    rng.set_stream(stream);
    rng
}

/// The IMU as it runs: its errors, its random numbers and where its biases have got to.
#[derive(Clone, Debug)]
struct Imu {
    errors: ImuErrors,
    interval: Micros,
    rng: ChaCha12Rng,
    /// In m/s^2.
    accel_bias: Vector3<f64>,
    /// In rad/s.
    gyro_bias: Vector3<f64>,
}

impl Imu {
    /// An IMU that has just been turned on.
    fn new(errors: ImuErrors, interval: Micros, seed: u64) -> Self {
        let mut rng = generator(seed, IMU_STREAM);
        let accel_bias = normals(&mut rng) * errors.accel_turn_on.value;
        let gyro_bias = normals(&mut rng) * errors.gyro_turn_on.value;
        Self {
            errors,
            interval,
            rng,
            accel_bias,
            gyro_bias,
        }
    }

    /// What this IMU reports for an interval over which a perfect one would report `ideal`. The
    /// biases take one step first.
    fn measure(&mut self, ideal: ImuIncrement) -> ImuIncrement {
        let errors = self.errors;
        let seconds = ideal.interval.as_seconds();
        self.accel_bias = self.step_bias(self.accel_bias, errors.accel_bias_walk.si(), seconds);
        self.gyro_bias = self.step_bias(self.gyro_bias, errors.gyro_bias_walk.si(), seconds);
        let root = libm::sqrt(seconds);
        let velocity =
            ideal.velocity.si() + self.accel_bias * seconds + normals(&mut self.rng) * (errors.accel_noise.si() * root);
        let angle =
            ideal.angle.si() + self.gyro_bias * seconds + normals(&mut self.rng) * (errors.gyro_noise.si() * root);
        let saturate = |reading: Vector3<f64>, limit: f64| {
            let most = limit * seconds;
            reading.map(|component| component.clamp(-most, most))
        };
        ImuIncrement {
            angle: Vec3::from_si(saturate(angle, errors.gyro_limit.value)),
            velocity: Vec3::from_si(saturate(velocity, errors.accel_limit.value)),
            interval: ideal.interval,
        }
    }

    /// `bias` after `seconds`, driven by a random walk of density `walk`, all in SI units. With a time
    /// constant, this is the exact step of the first-order Gauss-Markov process, whatever the interval.
    fn step_bias(&mut self, bias: Vector3<f64>, walk: f64, seconds: f64) -> Vector3<f64> {
        let (kept, variance) = self.errors.bias_time_constant.map_or((1.0, seconds), |time_constant| {
            let time_constant = time_constant.value;
            let ratio = seconds / time_constant;
            // `expm1` keeps the digits of 1 - exp(-2 ratio) when the ratio is small.
            (libm::exp(-ratio), -time_constant / 2.0 * libm::expm1(-2.0 * ratio))
        });
        bias * kept + normals(&mut self.rng) * (walk * libm::sqrt(variance))
    }
}

/// The GNSS receiver as it runs.
#[derive(Clone, Debug)]
struct Receiver {
    errors: GnssErrors,
    rng: ChaCha12Rng,
    /// The time of the next fix, or `None` if there is none within the run.
    next: Option<Micros>,
}

impl Receiver {
    /// A fix of an antenna whose true position and velocity are `position` and `velocity`, with
    /// noise along north, east and down there.
    ///
    /// A position within 50 km of the Earth's centre, or not finite, has no north, east and down.
    /// The fix is then NaN, which an estimator refuses.
    fn measure(&mut self, position: Vec3<Ecef, Position>, velocity: Vec3<Ecef, LinearVelocity>) -> GnssFix {
        let ned_to_ecef = Geodetic::from_ecef(&position).map_or_else(
            |_| Matrix3::repeat(f64::NAN),
            |place| place.ned_to_ecef().raw().to_rotation_matrix().into_inner(),
        );
        let (position_deviations, velocity_deviations) =
            (self.errors.position_deviations(), self.errors.velocity_deviations());
        let mut noise =
            |deviations: [f64; 3]| ned_to_ecef * normals(&mut self.rng).component_mul(&Vector3::from(deviations));
        GnssFix {
            position: position + Vec3::from_si(noise(position_deviations)),
            position_covariance: Covariance::from_standard_deviations::<length::meter>(position_deviations),
            velocity: FixVelocity::Full {
                velocity: velocity + Vec3::from_si(noise(velocity_deviations)),
                covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>(velocity_deviations),
            },
        }
    }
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
/// use strapdown::uom::si::{angle, length};
/// use strapdown::{Geodetic, LatitudeLongitude, Micros, SensorSource};
/// use strapdown_physics::{ImuErrors, PrescribedMotion, SimulatedSensors, Weave};
///
/// let start = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(45.0),
///         longitude: Angle::new::<angle::degree>(10.0),
///     },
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
    /// The end of the last IMU interval reported.
    imu_time: Micros,
    gnss: Option<Receiver>,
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
        imu.check()?;
        check_interval("imu interval", imu_interval)?;
        if let Some(errors) = &gnss {
            errors.check()?;
        }
        let gnss = gnss.map(|errors| Receiver {
            errors,
            rng: generator(seed, GNSS_STREAM),
            next: Some(errors.first_at).filter(|first| *first <= duration),
        });
        Ok(Self {
            motion,
            imu: Imu::new(imu, imu_interval, seed),
            imu_time: Micros(0),
            gnss,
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
        let end = self.imu_time.0.checked_add(self.imu.interval.0).map(Micros)?;
        Some(end).filter(|end| *end <= self.duration)
    }

    /// The IMU's sample over the interval that ends at `end`.
    fn imu_sample(&mut self, end: Micros) -> SensorSample {
        let ideal = self.motion.increment(self.imu_time, end);
        self.imu_time = end;
        SensorSample::Imu(self.imu.measure(ideal))
    }

    /// The receiver's fix at `time`, if there is a receiver.
    fn gnss_sample(&mut self, time: Micros) -> Option<SensorSample> {
        let receiver = self.gnss.as_mut()?;
        receiver.next = time
            .0
            .checked_add(receiver.errors.interval.0)
            .map(Micros)
            .filter(|next| *next <= self.duration);
        let truth = self.motion.truth(time);
        let lever_arm = receiver.errors.lever_arm;
        // The antenna also moves as the body turns relative to the Earth.
        let turn_rate = self.motion.angular_rate(time) - truth.attitude.inverse() * earth_rate();
        let position = truth.position + truth.attitude * lever_arm;
        let velocity = truth.velocity + truth.attitude * turn_rate.cross(lever_arm);
        Some(SensorSample::Gnss(receiver.measure(position, velocity)))
    }
}

impl<M: Trajectory> SensorSource for SimulatedSensors<M> {
    /// Making the next event cannot fail.
    type Error = Infallible;

    fn next(&mut self) -> Result<Option<SensorEvent>, Infallible> {
        let imu = self.next_imu();
        let fix = self.gnss.as_ref().and_then(|receiver| receiver.next);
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
        AccelBiasWalk, AccelNoise, FixVelocity, Geodetic, GnssFix, GyroBiasWalk, GyroNoise, LatitudeLongitude, Micros,
        NavError, RollPitchHeading, SensorEvent, SensorSample, SensorSource, Vec3, earth_rate,
    };

    use super::{GnssErrors, ImuErrors, SimulatedSensors};
    use crate::{PrescribedMotion, Stationary, Trajectory, Weave};

    const STEP: Micros = Micros(10_000);

    fn origin() -> Geodetic {
        Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(45.0),
                longitude: Angle::new::<angle::degree>(10.0),
            },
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
            lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.1, -0.2),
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
        let names = [
            "imu accelerometer noise",
            "imu gyroscope noise",
            "imu accelerometer bias walk",
            "imu gyroscope bias walk",
            "imu accelerometer turn-on bias",
            "imu gyroscope turn-on bias",
            "imu bias time constant",
            "imu accelerometer limit",
            "imu gyroscope limit",
        ];
        for (value, finite) in [(-1.0, true), (f64::NAN, false), (f64::INFINITY, false)] {
            let error = |what| {
                if finite {
                    NavError::Invalid { what }
                } else {
                    NavError::NonFinite { what }
                }
            };
            for (set, what) in imu_fields.into_iter().zip(names) {
                let mut imu = good;
                set(&mut imu, value);
                assert_eq!(refusal(imu, STEP, None), error(what));
            }
            let mut gnss = gnss_errors();
            gnss.position_ned[2] = Length::new::<length::meter>(value);
            assert_eq!(refusal(good, STEP, Some(gnss)), error("gnss position noise"));
            let mut gnss = gnss_errors();
            gnss.velocity_ned[1] = Velocity::new::<velocity::meter_per_second>(value);
            assert_eq!(refusal(good, STEP, Some(gnss)), error("gnss velocity noise"));
        }
        let gnss = GnssErrors {
            lever_arm: Vec3::forward_right_down::<length::meter>(0.0, f64::NAN, 0.0),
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
