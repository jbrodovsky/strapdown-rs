//! Prescribed motion: a vehicle whose position, velocity and attitude are known exactly.
//!
//! A [`Trajectory`] is written on a local tangent plane as a function of time, with analytic
//! derivatives. [`PrescribedMotion`] places the plane on the Earth and works out what a perfect
//! strapdown IMU would report.

use core::f64::consts::TAU;

use strapdown::nalgebra::{SVector, Vector3};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Time};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, time, velocity};
use strapdown::{
    AngularRate, Body, Ecef, Geodetic, ImuIncrement, LinearAcceleration, LinearVelocity, Ltp, Micros, NavState,
    NavState15, Position, RollPitchHeading, Rot, TangentPlane, Vec3, earth_rate, gravity,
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
    /// The motion `seconds` after the start of the run.
    fn at(&self, seconds: f64) -> LocalMotion;
}

/// At rest at the origin of the plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stationary {
    /// The attitude against the plane's axes, held throughout.
    pub attitude: RollPitchHeading,
}

impl Trajectory for Stationary {
    fn at(&self, _seconds: f64) -> LocalMotion {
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
/// The speed, the period and the roll frequency must be positive. Nothing checks them, and a
/// zero breaks the motion like this:
///
/// - **Period:** the east position, velocity and acceleration, the heading and its rate are all
///   NaN at every time, and with them the true state and the increments of a
///   [`PrescribedMotion`].
/// - **Roll frequency:** the roll is NaN at every time, and with it the true attitude and the
///   increments. The position and velocity stay finite.
/// - **Speed:** every number stays finite, but the increments no longer match the attitude. The
///   heading jumps by half a turn each time the swing reverses, while its rate reads zero, so
///   the jump never reaches the gyroscope. With a zero acceleration as well, the heading rate is
///   NaN, and with it the angle increments.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weave {
    /// Speed towards the north, in m/s.
    pub speed: f64,
    /// Peak acceleration towards the east, in m/s^2.
    pub acceleration: f64,
    /// Time of one swing east and west, in seconds.
    pub period: f64,
    /// Peak roll rate, in rad/s.
    pub roll_rate: f64,
    /// Frequency of the roll, in Hz.
    pub roll_frequency: f64,
}

impl Default for Weave {
    /// 25 m/s north with a 6 m/s^2 weave of 12 s period, rolling at 2 Hz with a 0.6 rad/s peak.
    fn default() -> Self {
        Self {
            speed: 25.0,
            acceleration: 6.0,
            period: 12.0,
            roll_rate: 0.6,
            roll_frequency: 2.0,
        }
    }
}

impl Trajectory for Weave {
    fn at(&self, seconds: f64) -> LocalMotion {
        let frequency = TAU / self.period;
        let amplitude = self.acceleration / (frequency * frequency);
        let (sin_swing, cos_swing) = libm::sincos(frequency * seconds);
        let east_velocity = amplitude * frequency * cos_swing;
        let east_acceleration = -self.acceleration * sin_swing;
        // The heading is the direction of travel, atan(east velocity / speed).
        let heading = libm::atan2(east_velocity, self.speed);
        let heading_rate = self.speed * east_acceleration / (self.speed * self.speed + east_velocity * east_velocity);
        let roll_angular_frequency = TAU * self.roll_frequency;
        let (sin_roll, cos_roll) = libm::sincos(roll_angular_frequency * seconds);
        let roll = self.roll_rate / roll_angular_frequency * sin_roll;
        LocalMotion {
            position: Vec3::new::<length::meter>(self.speed * seconds, amplitude * sin_swing, 0.0),
            velocity: Vec3::new::<velocity::meter_per_second>(self.speed, east_velocity, 0.0),
            acceleration: Vec3::new::<acceleration::meter_per_second_squared>(0.0, east_acceleration, 0.0),
            attitude: RollPitchHeading {
                roll: Angle::new::<angle::radian>(roll),
                heading: Angle::new::<angle::radian>(heading),
                ..RollPitchHeading::default()
            },
            attitude_rate: RollPitchHeadingRate {
                roll: AngularVelocity::new::<angular_velocity::radian_per_second>(self.roll_rate * cos_roll),
                heading: AngularVelocity::new::<angular_velocity::radian_per_second>(heading_rate),
                ..RollPitchHeadingRate::default()
            },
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
        self.state_from(&self.motion.at(time.as_seconds()))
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
        NavState {
            position: self.plane.to_ecef(&local.position),
            velocity: axes * local.velocity,
            attitude: axes * to_plane,
            accel_bias: Vector3::zeros(),
            gyro_bias: Vector3::zeros(),
            extra: SVector::zeros(),
        }
    }

    /// The ideal IMU signals `seconds` after the start of the run.
    fn signals(&self, seconds: f64) -> Signals {
        let local = self.motion.at(seconds);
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
    Vec3::new::<angular_velocity::radian_per_second>(
        roll - sin_pitch * heading,
        cos_roll * pitch + sin_roll * cos_pitch * heading,
        -sin_roll * pitch + cos_roll * cos_pitch * heading,
    )
}

#[cfg(test)]
mod tests {
    use super::{PrescribedMotion, RollPitchHeadingRate, Stationary, Trajectory, Weave, body_rate};
    use strapdown::nalgebra::Vector3;
    use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Time};
    use strapdown::uom::si::{acceleration, angle, angular_velocity, length, time, velocity};
    use strapdown::{Body, Geodetic, Ltp, Micros, RollPitchHeading, Rot, Vec3, earth_rate, gravity};

    /// Times spread over several periods of the default weave, none at a zero of its sines.
    const TIMES: [f64; 5] = [0.1, 1.7, 4.3, 8.9, 31.4];

    /// The step for central differences, in seconds.
    const STEP: f64 = 1e-4;

    fn origin() -> Geodetic {
        Geodetic::new(
            Angle::new::<angle::degree>(45.0),
            Angle::new::<angle::degree>(10.0),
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

    #[test]
    fn weave_derivatives_match_central_differences() {
        let weave = Weave::default();
        let step = Time::new::<time::second>(STEP);
        for time in TIMES {
            let (before, now, after) = (weave.at(time - STEP), weave.at(time), weave.at(time + STEP));
            let error = (after.position - before.position) / (2.0 * step) - now.velocity;
            assert!(
                error.norm().get::<velocity::meter_per_second>() < 1e-7,
                "velocity at {time} s"
            );
            let error = (after.position - now.position * 2.0 + before.position) / step / step - now.acceleration;
            assert!(
                error.norm().get::<acceleration::meter_per_second_squared>() < 1e-4,
                "acceleration at {time} s"
            );
            let rate = (radians(after.attitude) - radians(before.attitude)) / (2.0 * STEP);
            let error = rate - radians_per_second(now.attitude_rate);
            assert!(error.norm() < 1e-6, "angle rates at {time} s");
        }
    }

    #[test]
    fn weave_starts_at_the_origin_heading_along_its_velocity() {
        let start = Weave::default().at(0.0);
        assert_eq!(start.position, Vec3::zeros());
        // Peak east velocity is acceleration times period over a turn.
        let east = 6.0 * 12.0 / core::f64::consts::TAU;
        let velocity = start.velocity.get::<velocity::meter_per_second>();
        assert!((velocity - Vector3::new(25.0, east, 0.0)).norm() < 1e-12);
        let angles = radians(start.attitude);
        assert!((angles.z - libm::atan2(east, 25.0)).abs() < 1e-15);
        assert_eq!(angles.xy(), Vector3::zeros().xy());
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
        assert_eq!(truth.accel_bias, Vector3::zeros());
        assert_eq!(truth.gyro_bias, Vector3::zeros());
    }
}
