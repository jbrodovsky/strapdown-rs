//! Prescribed motion: a vehicle whose position, velocity and attitude are known exactly.
//!
//! A [`Trajectory`] is written on a local tangent plane as a function of time, with analytic
//! derivatives. [`PrescribedMotion`] places the plane on the Earth and works out what a perfect
//! strapdown IMU would report.

use core::f64::consts::{PI, TAU};

use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Frequency, Time, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, frequency, length, time, velocity};
use strapdown::{
    AngularRate, Body, Ecef, Geodetic, ImuIncrement, LinearAcceleration, LinearVelocity, Ltp, Micros, NavError,
    NavState, NavState15, Position, RollPitchHeading, Rot, TangentPlane, Vec3, earth_rate, gravity,
};

/// The longest piece of an interval that one quadrature covers.
const LONGEST_PIECE: Micros = Micros(10_000);

/// The nodes and weights of five-point Gauss-Legendre quadrature on [-1, 1].
const QUADRATURE: [(f64, f64); 5] = [
    (-0.906_179_845_938_664, 0.236_926_885_056_189_08),
    (-0.538_469_310_105_683_1, 0.478_628_670_499_366_47),
    (0.0, 0.568_888_888_888_888_9),
    (0.538_469_310_105_683_1, 0.478_628_670_499_366_47),
    (0.906_179_845_938_664, 0.236_926_885_056_189_08),
];

/// The rates of change of the three angles of a [`RollPitchHeading`].
///
/// These are not the angular rates about the body's axes. The default is zero.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RollPitchHeadingRate {
    /// The rate of change of the roll.
    pub roll: AngularVelocity,
    /// The rate of change of the pitch.
    pub pitch: AngularVelocity,
    /// The rate of change of the heading.
    pub heading: AngularVelocity,
}

/// Where a trajectory is on its tangent plane at one instant, and how it is changing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalMotion {
    /// Position on the plane.
    pub position: Vec3<Ltp, Position>,
    /// The rate of change of the position.
    pub velocity: Vec3<Ltp, LinearVelocity>,
    /// The rate of change of the velocity.
    pub acceleration: Vec3<Ltp, LinearAcceleration>,
    /// The attitude of the body against the plane's axes.
    pub attitude: RollPitchHeading,
    /// The rate of change of the attitude's angles.
    pub attitude_rate: RollPitchHeadingRate,
}

/// Motion on a local tangent plane, known exactly at every time.
pub trait Trajectory {
    /// The motion `time` after the start of the run.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::uom::si::f64::Time;
    /// use strapdown::uom::si::time;
    /// use strapdown_physics::{Trajectory, Weave};
    ///
    /// let weave = Weave::default();
    /// let motion = weave.at(Time::new::<time::second>(1.0));
    /// ```
    ///
    /// A bare number doesn't say its unit, and is refused:
    ///
    /// ```compile_fail,E0308
    /// use strapdown::uom::si::f64::Time;
    /// use strapdown::uom::si::time;
    /// use strapdown_physics::{Trajectory, Weave};
    ///
    /// let weave = Weave::default();
    /// let motion = weave.at(1.0);
    /// ```
    fn at(&self, time: Time) -> LocalMotion;
}

/// At rest at the origin of the plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stationary {
    /// The attitude against the plane's axes, held throughout.
    pub attitude: RollPitchHeading,
}

impl Trajectory for Stationary {
    fn at(&self, _time: Time) -> LocalMotion {
        LocalMotion {
            position: Vec3::zeros(),
            velocity: Vec3::zeros(),
            acceleration: Vec3::zeros(),
            attitude: self.attitude,
            attitude_rate: RollPitchHeadingRate::default(),
        }
    }
}

/// A level weave: north at a steady speed while swinging east and west, heading along the
/// direction of travel and rolling quickly from side to side.
///
/// It starts at the plane's origin. Pitch is zero throughout.
///
/// The roll frequency counts whole swings from side to side and back per second, in hertz. It is not an
/// angular frequency: `uom` turns an `AngularVelocity` into a `Frequency` with `.into()`, but that
/// does not divide by 2π, so one swing per second written as 2π rad/s would become 6.28 Hz.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weave {
    /// Speed towards the north.
    speed: Velocity,
    /// Peak acceleration towards the east.
    acceleration: Acceleration,
    /// Time of one swing east and west.
    period: Time,
    /// Peak roll rate.
    roll_rate: AngularVelocity,
    /// Whole swings of the roll per unit of time.
    roll_frequency: Frequency,
}

impl Weave {
    /// A weave at `speed` towards the north that swings east and west once every `period` with a peak
    /// acceleration of `acceleration`, and rolls `roll_frequency` times a second with a peak roll rate
    /// of `roll_rate`.
    ///
    /// The acceleration and the roll rate may be zero.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if one of the numbers is a NaN or an infinity, and
    /// [`NavError::Invalid`] if the speed, the period or the roll frequency is not more than zero.
    pub fn new(
        speed: Velocity,
        acceleration: Acceleration,
        period: Time,
        roll_rate: AngularVelocity,
        roll_frequency: Frequency,
    ) -> Result<Self, NavError> {
        let numbers = [
            speed.value,
            acceleration.value,
            period.value,
            roll_rate.value,
            roll_frequency.value,
        ];
        if !numbers.iter().all(|number| number.is_finite()) {
            return Err(NavError::NonFinite { what: "weave" });
        }
        check_more_than_zero(speed.value, "weave speed")?;
        check_more_than_zero(period.value, "weave period")?;
        check_more_than_zero(roll_frequency.value, "weave roll frequency")?;
        Ok(Self {
            speed,
            acceleration,
            period,
            roll_rate,
            roll_frequency,
        })
    }
}

/// Checks that `number` is more than zero. An error calls it `what`.
fn check_more_than_zero(number: f64, what: &'static str) -> Result<(), NavError> {
    if number > 0.0 {
        Ok(())
    } else {
        Err(NavError::Invalid { what })
    }
}

impl Default for Weave {
    /// 25 m/s north with a 6 m/s^2 weave of 12 s period, rolling at 2 Hz with a 0.6 rad/s peak.
    fn default() -> Self {
        Self {
            speed: Velocity::new::<velocity::meter_per_second>(25.0),
            acceleration: Acceleration::new::<acceleration::meter_per_second_squared>(6.0),
            period: Time::new::<time::second>(12.0),
            roll_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(0.6),
            roll_frequency: Frequency::new::<frequency::hertz>(2.0),
        }
    }
}

impl Trajectory for Weave {
    fn at(&self, time: Time) -> LocalMotion {
        // All in SI units.
        let seconds = time.value;
        let (speed, peak_acceleration, period) = (self.speed.value, self.acceleration.value, self.period.value);
        let (roll_rate, roll_frequency) = (self.roll_rate.value, self.roll_frequency.value);
        let frequency = TAU / period;
        let amplitude = peak_acceleration / (frequency * frequency);
        let (sin_swing, cos_swing) = libm::sincos(frequency * seconds);
        let east_velocity = amplitude * frequency * cos_swing;
        let east_acceleration = -peak_acceleration * sin_swing;
        // The heading is the direction of travel, atan(east velocity / speed).
        let heading = libm::atan2(east_velocity, speed);
        // A local of its own, or Clippy takes the sum of squares for a typing mistake.
        let ground_speed_squared = speed * speed + east_velocity * east_velocity;
        let heading_rate = speed * east_acceleration / ground_speed_squared;
        let roll_angular_frequency = TAU * roll_frequency;
        let (sin_roll, cos_roll) = libm::sincos(roll_angular_frequency * seconds);
        let roll = roll_rate / roll_angular_frequency * sin_roll;
        LocalMotion {
            position: Vec3::north_east_down::<length::meter>(speed * seconds, amplitude * sin_swing, 0.0),
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(speed, east_velocity, 0.0),
            acceleration: Vec3::north_east_down::<acceleration::meter_per_second_squared>(0.0, east_acceleration, 0.0),
            attitude: RollPitchHeading {
                roll: Angle::new::<angle::radian>(roll),
                heading: Angle::new::<angle::radian>(heading),
                ..RollPitchHeading::default()
            },
            attitude_rate: RollPitchHeadingRate {
                roll: AngularVelocity::new::<angular_velocity::radian_per_second>(roll_rate * cos_roll),
                heading: AngularVelocity::new::<angular_velocity::radian_per_second>(heading_rate),
                ..RollPitchHeadingRate::default()
            },
        }
    }
}

/// A car on a straight road north with a traffic light every so often: it pulls off, cruises, brakes and waits, again
/// and again.
///
/// It starts at rest at the plane's origin. Its speed follows half a wave of a cosine when it pulls off and brakes, so
/// that the acceleration never jumps. It stays level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StopAndGo {
    /// The speed between two stops.
    speed: Velocity,
    /// How long it takes to reach that speed, and to brake from it.
    ramp: Time,
    /// How long the speed stays the same.
    cruise: Time,
    /// How long the car waits.
    stop: Time,
}

impl StopAndGo {
    /// A car that takes `ramp` to reach `speed`, keeps it for `cruise`, takes `ramp` to brake, and waits for `stop`.
    ///
    /// `cruise` and `stop` may be zero.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if one of the numbers is a NaN or an infinity, and [`NavError::Invalid`] if the
    /// speed or the ramp is not more than zero, or `cruise` or `stop` is negative.
    pub fn new(speed: Velocity, ramp: Time, cruise: Time, stop: Time) -> Result<Self, NavError> {
        let numbers = [speed.value, ramp.value, cruise.value, stop.value];
        if !numbers.iter().all(|number| number.is_finite()) {
            return Err(NavError::NonFinite { what: "stop and go" });
        }
        check_more_than_zero(speed.value, "stop and go speed")?;
        check_more_than_zero(ramp.value, "stop and go ramp")?;
        if cruise.value < 0.0 || stop.value < 0.0 {
            return Err(NavError::Invalid {
                what: "stop and go times",
            });
        }
        Ok(Self {
            speed,
            ramp,
            cruise,
            stop,
        })
    }

    /// The distance, speed and acceleration `seconds` after it began to pull off, in SI units.
    fn pull_off(&self, seconds: f64) -> [f64; 3] {
        let (speed, ramp) = (self.speed.value, self.ramp.value);
        let frequency = PI / ramp;
        let (sin, cos) = libm::sincos(frequency * seconds);
        [
            speed / 2.0 * (seconds - sin / frequency),
            speed / 2.0 * (1.0 - cos),
            speed / 2.0 * frequency * sin,
        ]
    }

    /// The same `seconds` after the start of a drive from one stop to the next. Braking is pulling off backwards.
    fn drive(&self, seconds: f64) -> [f64; 3] {
        let (speed, ramp, cruise) = (self.speed.value, self.ramp.value, self.cruise.value);
        let whole = speed * (ramp + cruise);
        let left = 2.0 * ramp + cruise - seconds;
        if seconds < ramp {
            self.pull_off(seconds)
        } else if left > ramp {
            [speed * (seconds - ramp / 2.0), speed, 0.0]
        } else if left > 0.0 {
            let [distance, speed, acceleration] = self.pull_off(left);
            [whole - distance, speed, -acceleration]
        } else {
            [whole, 0.0, 0.0]
        }
    }
}

impl Trajectory for StopAndGo {
    fn at(&self, time: Time) -> LocalMotion {
        let (ramp, cruise) = (self.ramp.value, self.cruise.value);
        let cycle = 2.0 * ramp + cruise + self.stop.value;
        let drives = libm::floor(time.value / cycle);
        let [distance, speed, acceleration] = self.drive(time.value - drives * cycle);
        let before = drives * self.speed.value * (ramp + cruise);
        LocalMotion {
            position: Vec3::north_east_down::<length::meter>(before + distance, 0.0, 0.0),
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(speed, 0.0, 0.0),
            acceleration: Vec3::north_east_down::<acceleration::meter_per_second_squared>(acceleration, 0.0, 0.0),
            attitude: RollPitchHeading::default(),
            attitude_rate: RollPitchHeadingRate::default(),
        }
    }
}

/// A [`Trajectory`] placed on the Earth: the truth it gives the navigation system, and the
/// signals a perfect IMU would read along it.
///
/// The trajectory's plane touches the ellipsoid at the origin and turns with the Earth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrescribedMotion<M: Trajectory> {
    plane: TangentPlane,
    motion: M,
}

/// The ideal IMU signals at one instant, in body axes.
#[derive(Debug, Clone, Copy)]
struct Signals {
    /// Angular rate relative to inertial space.
    rate: Vec3<Body, AngularRate>,
    /// Specific force.
    force: Vec3<Body, LinearAcceleration>,
}

impl<M: Trajectory> PrescribedMotion<M> {
    /// The motion of `motion` on the tangent plane at `origin`.
    pub fn new(origin: Geodetic, motion: M) -> Self {
        Self {
            plane: TangentPlane::new(origin),
            motion,
        }
    }

    /// The true navigation state at `time`. The sensor biases are zero.
    pub fn truth(&self, time: Micros) -> NavState15<f64> {
        self.state_from(&self.motion.at(time.as_time()))
    }

    /// What a perfect IMU reports for the interval from `from` to `to`: the integrals of the
    /// angular rate and specific force, each in the body axes of the moment.
    ///
    /// If `to` is not later than `from`, the increment is zero and so is its interval.
    pub fn increment(&self, from: Micros, to: Micros) -> ImuIncrement {
        let interval = to.since(from).unwrap_or_default();
        // An empty interval has no pieces, so its length per piece is never used.
        let pieces = interval.0.div_ceil(LONGEST_PIECE.0);
        let piece = interval.as_seconds() / pieces.max(1) as f64;
        let start = from.as_seconds();
        let (mut angle, mut velocity) = (Vec3::zeros(), Vec3::zeros());
        for index in 0..pieces {
            let middle = (index as f64 + 0.5) * piece;
            for (node, weight) in QUADRATURE {
                // Offsets are from the start of the interval, so late intervals lose nothing.
                let signals = self.signals(start + (middle + node * piece / 2.0));
                let share = Time::new::<time::second>(weight * piece / 2.0);
                angle = angle + signals.rate * share;
                velocity = velocity + signals.force * share;
            }
        }
        ImuIncrement {
            angle,
            velocity,
            interval,
        }
    }

    /// The true angular rate of the body relative to inertial space at `time`.
    pub fn angular_rate(&self, time: Micros) -> Vec3<Body, AngularRate> {
        self.signals(time.as_seconds()).rate
    }

    /// The state that `local` describes on this plane.
    fn state_from(&self, local: &LocalMotion) -> NavState15<f64> {
        let axes = self.plane.axes();
        let to_plane = Rot::<Body, Ltp>::from_roll_pitch_heading(local.attitude);
        NavState::new(
            self.plane.to_ecef(&local.position),
            axes * local.velocity,
            axes * to_plane,
        )
    }

    /// The ideal IMU signals `seconds` after the start of the run.
    fn signals(&self, seconds: f64) -> Signals {
        let local = self.motion.at(Time::new::<time::second>(seconds));
        let state = self.state_from(&local);
        let to_body = state.attitude.inverse();
        let acceleration: Vec3<Ecef, LinearAcceleration> = self.plane.axes() * local.acceleration;
        // Seen from the turning Earth, the specific force also supplies the Coriolis term.
        let force = acceleration - gravity(&state.position) + earth_rate().cross(state.velocity) * 2.0;
        Signals {
            rate: body_rate(local.attitude, local.attitude_rate) + to_body * earth_rate(),
            force: to_body * force,
        }
    }
}

/// The angular rate, in body axes, of a body whose attitude is `attitude` and whose angles are
/// changing at `rate`.
fn body_rate(attitude: RollPitchHeading, rate: RollPitchHeadingRate) -> Vec3<Body, AngularRate> {
    let (sin_roll, cos_roll) = libm::sincos(attitude.roll.value);
    let (sin_pitch, cos_pitch) = libm::sincos(attitude.pitch.value);
    // In rad/s.
    let (roll, pitch, heading) = (rate.roll.value, rate.pitch.value, rate.heading.value);
    Vec3::forward_right_down::<angular_velocity::radian_per_second>(
        roll - sin_pitch * heading,
        cos_roll * pitch + sin_roll * cos_pitch * heading,
        -sin_roll * pitch + cos_roll * cos_pitch * heading,
    )
}

#[cfg(test)]
mod tests {
    use super::{PrescribedMotion, RollPitchHeadingRate, Stationary, StopAndGo, Trajectory, Weave, body_rate};
    use strapdown::nalgebra::Vector3;
    use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Frequency, Length, Time, Velocity};
    use strapdown::uom::si::{acceleration, angle, angular_velocity, frequency, length, time, velocity};
    use strapdown::{
        Body, Geodetic, LatitudeLongitude, Ltp, Micros, NavError, RollPitchHeading, Rot, Vec3, earth_rate, gravity,
    };

    /// Times spread over several periods of the default weave, none at a zero of its sines.
    const TIMES: [f64; 5] = [0.1, 1.7, 4.3, 8.9, 31.4];

    /// The step for central differences, in seconds.
    const STEP: f64 = 1e-4;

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

    /// The attitude with roll, pitch and heading of `angles`, in radians.
    fn attitude(angles: Vector3<f64>) -> RollPitchHeading {
        RollPitchHeading {
            roll: Angle::new::<angle::radian>(angles.x),
            pitch: Angle::new::<angle::radian>(angles.y),
            heading: Angle::new::<angle::radian>(angles.z),
        }
    }

    /// Roll, pitch and heading in radians.
    fn radians(attitude: RollPitchHeading) -> Vector3<f64> {
        Vector3::new(attitude.roll, attitude.pitch, attitude.heading).map(|angle| angle.get::<angle::radian>())
    }

    /// The rates of roll, pitch and heading in rad/s.
    fn radians_per_second(rate: RollPitchHeadingRate) -> Vector3<f64> {
        Vector3::new(rate.roll, rate.pitch, rate.heading).map(|rate| rate.get::<angular_velocity::radian_per_second>())
    }

    fn still() -> Stationary {
        Stationary {
            attitude: attitude(Vector3::new(0.1, -0.2, 1.0)),
        }
    }

    /// A weave with these numbers, in m/s, m/s^2, s, rad/s and Hz.
    fn weave_of([speed, peak, period, roll_rate, roll_frequency]: [f64; 5]) -> Result<Weave, NavError> {
        Weave::new(
            Velocity::new::<velocity::meter_per_second>(speed),
            Acceleration::new::<acceleration::meter_per_second_squared>(peak),
            Time::new::<time::second>(period),
            AngularVelocity::new::<angular_velocity::radian_per_second>(roll_rate),
            Frequency::new::<frequency::hertz>(roll_frequency),
        )
    }

    /// The numbers of the default weave, in the order of [`weave_of`].
    const DEFAULT: [f64; 5] = [25.0, 6.0, 12.0, 0.6, 2.0];

    #[test]
    fn a_weave_with_the_numbers_of_the_default_is_the_default() {
        assert_eq!(weave_of(DEFAULT), Ok(Weave::default()));
    }

    #[test]
    fn a_weave_needs_a_speed_a_period_and_a_roll_frequency_above_zero() {
        for (index, what) in [(0, "weave speed"), (2, "weave period"), (4, "weave roll frequency")] {
            for number in [0.0, -1.0] {
                let mut numbers = DEFAULT;
                numbers[index] = number;
                assert_eq!(weave_of(numbers), Err(NavError::Invalid { what }), "{what} of {number}");
            }
        }
    }

    #[test]
    fn a_weave_needs_finite_numbers() {
        for index in 0..DEFAULT.len() {
            for number in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut numbers = DEFAULT;
                numbers[index] = number;
                let expected = Err(NavError::NonFinite { what: "weave" });
                assert_eq!(weave_of(numbers), expected, "{number} at {index}");
            }
        }
    }

    #[test]
    fn a_weave_may_go_straight_and_level() {
        let [speed, _, period, _, roll_frequency] = DEFAULT;
        assert!(weave_of([speed, 0.0, period, 0.0, roll_frequency]).is_ok());
    }

    #[test]
    fn weave_derivatives_match_central_differences() {
        let weave = Weave::default();
        let step = Time::new::<time::second>(STEP);
        let at = |seconds| weave.at(Time::new::<time::second>(seconds));
        for time in TIMES {
            let (before, now, after) = (at(time - STEP), at(time), at(time + STEP));
            let error = (after.position - before.position) / (2.0 * step) - now.velocity;
            assert!(
                error.norm().get::<velocity::meter_per_second>() < 1e-7,
                "velocity at {time} s"
            );
            let second_difference = (after.position - now.position * 2.0 + before.position).get::<length::meter>();
            let acceleration = now.acceleration.get::<acceleration::meter_per_second_squared>();
            let error = second_difference / (STEP * STEP) - acceleration;
            assert!(error.norm() < 1e-4, "acceleration at {time} s");
            let rate = (radians(after.attitude) - radians(before.attitude)) / (2.0 * STEP);
            let error = rate - radians_per_second(now.attitude_rate);
            assert!(error.norm() < 1e-6, "angle rates at {time} s");
        }
    }

    #[test]
    fn weave_starts_at_the_origin_heading_along_its_velocity() {
        let start = Weave::default().at(Time::new::<time::second>(0.0));
        assert_eq!(start.position, Vec3::zeros());
        // Peak east velocity is acceleration times period over a turn.
        let east = 6.0 * 12.0 / core::f64::consts::TAU;
        let velocity = start.velocity.get::<velocity::meter_per_second>();
        assert!((velocity - Vector3::new(25.0, east, 0.0)).norm() < 1e-12);
        let angles = radians(start.attitude);
        assert!((angles.z - libm::atan2(east, 25.0)).abs() < 1e-15);
        assert_eq!(angles.xy(), Vector3::zeros().xy());
    }

    /// A car at 12 m/s, with the times in seconds that it pulls off, cruises and waits for.
    fn stop_and_go([speed, ramp, cruise, stop]: [f64; 4]) -> Result<StopAndGo, NavError> {
        let [ramp, cruise, stop] = [ramp, cruise, stop].map(Time::new::<time::second>);
        StopAndGo::new(Velocity::new::<velocity::meter_per_second>(speed), ramp, cruise, stop)
    }

    #[test]
    fn stop_and_go_drives_and_waits() {
        let car = stop_and_go([12.0, 8.0, 20.0, 10.0]).unwrap();
        // At the start, half way to the speed, cruising, half way down, waiting, and cruising the next time.
        let expected = [
            (0.0, 0.0, 0.0),
            (4.0, 24.0 - 48.0 / core::f64::consts::PI, 6.0),
            (18.0, 168.0, 12.0),
            (32.0, 336.0 - 24.0 + 48.0 / core::f64::consts::PI, 6.0),
            (40.0, 336.0, 0.0),
            (46.0, 336.0, 0.0),
            (64.0, 504.0, 12.0),
        ];
        for (seconds, distance, speed) in expected {
            let now = car.at(Time::new::<time::second>(seconds));
            let position = now.position.get::<length::meter>() - Vector3::new(distance, 0.0, 0.0);
            let velocity = now.velocity.get::<velocity::meter_per_second>() - Vector3::new(speed, 0.0, 0.0);
            assert!(
                position.norm() < 1e-9 && velocity.norm() < 1e-12,
                "at {seconds} s: {now:?}"
            );
        }
    }

    #[test]
    fn stop_and_go_derivatives_match_central_differences() {
        let car = stop_and_go([12.0, 8.0, 20.0, 10.0]).unwrap();
        let at = |seconds| car.at(Time::new::<time::second>(seconds));
        for time in [1.3, 7.9, 12.0, 29.0, 35.5, 40.0, 50.1] {
            let (before, now, after) = (at(time - STEP), at(time), at(time + STEP));
            let speed = (after.position - before.position).get::<length::meter>() / (2.0 * STEP);
            let error = speed - now.velocity.get::<velocity::meter_per_second>();
            assert!(error.norm() < 1e-6, "velocity at {time} s");
            let acceleration = (after.velocity - before.velocity).get::<velocity::meter_per_second>() / (2.0 * STEP);
            let error = acceleration - now.acceleration.get::<acceleration::meter_per_second_squared>();
            assert!(error.norm() < 1e-6, "acceleration at {time} s");
        }
    }

    #[test]
    fn stop_and_go_needs_a_speed_and_a_ramp() {
        let good = [12.0, 8.0, 0.0, 0.0];
        assert!(stop_and_go(good).is_ok());
        let named = [
            "stop and go speed",
            "stop and go ramp",
            "stop and go times",
            "stop and go times",
        ];
        for (index, what) in named.into_iter().enumerate() {
            let with = |number: f64| {
                let mut numbers = good;
                numbers[index] = number;
                stop_and_go(numbers)
            };
            assert_eq!(with(-1.0), Err(NavError::Invalid { what }));
            assert_eq!(with(f64::NAN), Err(NavError::NonFinite { what: "stop and go" }));
        }
        assert!(stop_and_go([0.0, 8.0, 1.0, 1.0]).is_err());
        assert!(stop_and_go([12.0, 0.0, 1.0, 1.0]).is_err());
    }

    #[test]
    fn body_rate_is_the_rotation_between_close_attitudes() {
        let angles = Vector3::new(0.4, -0.7, 2.1);
        let rates = Vector3::new(0.3, -0.5, 0.8);
        let turned_by = |angles| Rot::<Body, Ltp>::from_roll_pitch_heading(attitude(angles));
        let before = turned_by(angles - rates * STEP);
        let after = turned_by(angles + rates * STEP);
        let turned = (before.raw().inverse() * after.raw()).scaled_axis() / (2.0 * STEP);
        let [roll, pitch, heading] =
            [rates.x, rates.y, rates.z].map(AngularVelocity::new::<angular_velocity::radian_per_second>);
        let rate = RollPitchHeadingRate { roll, pitch, heading };
        assert!((body_rate(attitude(angles), rate).si() - turned).norm() < 1e-7);
    }

    #[test]
    fn a_resting_imu_reads_gravity_and_the_earth_rotation() {
        let motion = PrescribedMotion::new(origin(), still());
        let truth = motion.truth(Micros(0));
        let to_body = truth.attitude.inverse();
        let rate = to_body * earth_rate();
        let force = -(to_body * gravity(&truth.position));
        let error = motion.angular_rate(Micros(7)) - rate;
        assert!(error.norm().get::<angular_velocity::radian_per_second>() < 1e-18);
        // 25 ms is three pieces.
        let sample = motion.increment(Micros(1_000_000), Micros(1_025_000));
        assert_eq!(sample.interval, Micros(25_000));
        let duration = sample.interval.as_time();
        let error = sample.angle - rate * duration;
        assert!(error.norm().get::<angle::radian>() < 1e-18);
        let error = sample.velocity - force * duration;
        assert!(error.norm().get::<velocity::meter_per_second>() < 1e-14);
    }

    #[test]
    fn a_long_increment_is_the_sum_of_short_ones() {
        let motion = PrescribedMotion::new(origin(), Weave::default());
        let start = 3_600_000_000_u64;
        let whole = motion.increment(Micros(start), Micros(start + 1_000_000));
        let (mut angle, mut velocity) = (Vec3::zeros(), Vec3::zeros());
        for index in 0..1000 {
            let from = start + index * 1_000;
            let part = motion.increment(Micros(from), Micros(from + 1_000));
            angle = angle + part.angle;
            velocity = velocity + part.velocity;
        }
        assert!((whole.angle - angle).norm().get::<angle::radian>() < 1e-12);
        assert!((whole.velocity - velocity).norm().get::<velocity::meter_per_second>() < 1e-11);
    }

    #[test]
    fn an_interval_that_does_not_advance_gives_a_zero_increment() {
        let motion = PrescribedMotion::new(origin(), Weave::default());
        for (from, to) in [(5_000, 5_000), (5_000, 4_000), (u64::MAX, 0)] {
            let sample = motion.increment(Micros(from), Micros(to));
            assert_eq!(sample.interval, Micros(0));
            assert_eq!(sample.angle, Vec3::zeros());
            assert_eq!(sample.velocity, Vec3::zeros());
        }
    }

    #[test]
    fn truth_has_no_sensor_biases() {
        let truth = PrescribedMotion::new(origin(), Weave::default()).truth(Micros(2_000_000));
        assert_eq!(truth.accel_bias(), Vec3::zeros());
        assert_eq!(truth.gyro_bias(), Vec3::zeros());
    }
}
