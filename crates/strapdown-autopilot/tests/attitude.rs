//! Both attitude controllers, on a rigid body that turns freely.
//!
//! The body has the inertia of PX4's x500 and the torque that its motors can give, and the controllers run
//! once per IMU sample.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::{Matrix3, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Force, Length, Time};
use strapdown::uom::si::{force, length, time, torque};
use strapdown::{Body, Micros, Rot, TorqueVector, Vec3};
use strapdown_autopilot::regulate::geometric::{AttitudeController, AttitudeGains};
use strapdown_autopilot::regulate::pid::{Gains, Pid};
use strapdown_autopilot::{AttitudeLaw, AttitudeThrust, FlightState, PidAttitude, torque_and_thrust, torque_limits};

/// The time between two IMU samples, in seconds.
const SAMPLE: f64 = 0.004;
/// The time step of the simulated body, in seconds: a quarter of a sample.
const STEP: f64 = SAMPLE / 4.0;

/// The inertia of PX4's x500, in kg m^2.
fn inertia() -> Matrix3<f64> {
    Matrix3::from_diagonal(&Vector3::new(0.0217, 0.0217, 0.0400))
}

/// The torque that the x500's motors have to spare in a hover.
///
/// Each of the four gives 4.90 N of its 8.55 N then, so all can change by 3.65 N either way. That acts on an
/// arm of 0.174 m for roll and pitch, and through a drag of 0.016 N m per newton for yaw.
fn max_torque() -> Vec3<Body, TorqueVector> {
    Vec3::forward_right_down::<torque::newton_meter>(2.5, 2.5, 0.23)
}

fn geometric() -> AttitudeController<f64> {
    let gains = AttitudeGains {
        attitude: 1.0,
        rate: 0.4,
    };
    AttitudeController::new(gains, inertia(), torque_limits(max_torque()).unwrap()).unwrap()
}

fn pid() -> PidAttitude {
    pid_with_yaw_integral(0.4)
}

fn pid_with_yaw_integral(yaw_integral: f64) -> PidAttitude {
    let [max_roll, max_pitch, max_yaw] = torque_limits(max_torque()).unwrap();
    let roll_and_pitch = Gains::parallel(0.45, 0.45, 0.0).unwrap();
    let yaw = Gains::parallel(0.8, yaw_integral, 0.0).unwrap();
    let rate = [
        Pid::new(roll_and_pitch, max_roll),
        Pid::new(roll_and_pitch, max_pitch),
        Pid::new(yaw, max_yaw),
    ];
    PidAttitude::new(Time::new::<time::second>(0.35), rate).unwrap()
}

/// A rigid body that only turns. The Earth is taken not to.
struct FreeBody {
    attitude: UnitQuaternion<f64>,
    /// In rad/s, along the body axes.
    rate: Vector3<f64>,
    /// A torque that acts all the time, in N m along the body axes.
    disturbance: Vector3<f64>,
    /// The torque that the actuators can give about each axis, either way.
    available: Vec3<Body, TorqueVector>,
}

impl FreeBody {
    fn at_rest(attitude: UnitQuaternion<f64>) -> Self {
        Self {
            attitude,
            rate: Vector3::zeros(),
            disturbance: Vector3::zeros(),
            available: max_torque(),
        }
    }

    fn state(&self) -> FlightState {
        FlightState {
            time: Micros(0),
            position: Vec3::zeros(),
            velocity: Vec3::zeros(),
            attitude: Rot::from_raw(self.attitude),
            rate: Vec3::from_si(self.rate),
            height: Length::new::<length::meter>(100.0),
            dynamic_pressure: None,
        }
    }

    /// One IMU sample during which `law` steers towards `wanted`. Returns the torque that it asks for, minus the
    /// one that the actuators give.
    fn steer(&mut self, law: &mut impl AttitudeLaw, wanted: &AttitudeThrust) -> Vec3<Body, TorqueVector> {
        let demand = torque_and_thrust(law, wanted, &self.state(), Time::new::<time::second>(SAMPLE)).unwrap();
        assert_eq!(demand.thrust, wanted.thrust);
        let (asked, max) = (demand.torque.si(), max_torque());
        assert!(
            asked.iter().zip(max.si()).all(|(asked, max)| asked.abs() <= *max),
            "{asked:?} is beyond the limits"
        );
        let given = asked.zip_map(self.available.si(), |asked, most| asked.clamp(-most, most));
        for _ in 0..4 {
            self.step(&(given + self.disturbance));
        }
        demand.torque - Vec3::from_si(given)
    }

    /// Euler's equations over one time step.
    fn step(&mut self, torque: &Vector3<f64>) {
        let gyroscopic = self.rate.cross(&(inertia() * self.rate));
        self.rate += inertia().try_inverse().unwrap() * (torque - gyroscopic) * STEP;
        self.attitude *= UnitQuaternion::from_scaled_axis(self.rate * STEP);
    }
}

/// The wanted attitude `attitude`, turning at `rate` in rad/s along its own axes.
fn turning(attitude: UnitQuaternion<f64>, rate: Vector3<f64>) -> AttitudeThrust {
    AttitudeThrust {
        attitude: Rot::from_raw(attitude),
        rate: Vec3::from_si(rate),
        thrust: Force::new::<force::newton>(19.6),
    }
}

fn holding(attitude: UnitQuaternion<f64>) -> AttitudeThrust {
    turning(attitude, Vector3::zeros())
}

/// Turns a body at rest in `start` by 60 degrees about its own `axis`.
///
/// It must be there within 2 s, which is to within 2 % of the turn, stay there, and never go 10 % too far.
fn check_turn(law: &mut impl AttitudeLaw, start: UnitQuaternion<f64>, axis: Vector3<f64>) {
    let whole = 60_f64.to_radians();
    let goal = start * UnitQuaternion::from_scaled_axis(axis * whole);
    let mut body = FreeBody::at_rest(start);
    for sample in 1..=1000 {
        body.steer(law, &holding(goal));
        let elapsed = f64::from(sample) * SAMPLE;
        let left = goal.angle_to(&body.attitude) / whole;
        assert!(left.is_finite());
        assert!(
            elapsed < 2.0 || left < 0.02,
            "{axis:?}: {left:.3} left at {elapsed:.2} s"
        );
        let turned = (start.inverse() * body.attitude).scaled_axis().dot(&axis) / whole;
        assert!(
            turned < 1.10,
            "{axis:?}: turned {turned:.3} of the way at {elapsed:.2} s"
        );
    }
}

/// Turns about each axis either way, from level and from a tilt, each time with a new controller.
fn check_turns<L: AttitudeLaw>(make: impl Fn() -> L) {
    for start in [
        UnitQuaternion::identity(),
        UnitQuaternion::from_euler_angles(0.3, -0.2, 2.0),
    ] {
        for axis in [Vector3::x(), Vector3::y(), Vector3::z()] {
            check_turn(&mut make(), start, axis);
            check_turn(&mut make(), start, -axis);
        }
    }
}

#[test]
fn the_geometric_controller_turns_60_degrees_about_each_axis() {
    check_turns(geometric);
}

#[test]
fn the_pid_controller_turns_60_degrees_about_each_axis() {
    check_turns(pid);
}

/// Follows a level attitude that turns to the right at 1 rad/s, and returns how far behind the body is after 5 s,
/// in degrees.
fn lag_in_a_steady_turn(law: &mut impl AttitudeLaw) -> f64 {
    let rate = Vector3::new(0.0, 0.0, 1.0);
    let mut wanted = UnitQuaternion::identity();
    let mut body = FreeBody::at_rest(wanted);
    for _ in 0..1250 {
        body.steer(law, &turning(wanted, rate));
        wanted *= UnitQuaternion::from_scaled_axis(rate * SAMPLE);
    }
    wanted.angle_to(&body.attitude).to_degrees()
}

/// Without the wanted rate, the geometric controller would lag by about 24 degrees and the PID controller by 20.
#[test]
fn both_controllers_keep_up_with_an_attitude_that_turns() {
    let lags = [lag_in_a_steady_turn(&mut geometric()), lag_in_a_steady_turn(&mut pid())];
    assert!(lags.iter().all(|lag| *lag < 1.0), "{lags:?} degrees");
}

/// How far off level the body ends up when 0.1 N m rolls it to the right for 10 s, in degrees.
fn tilt_from_a_steady_torque(law: &mut impl AttitudeLaw) -> f64 {
    let level = UnitQuaternion::identity();
    let mut body = FreeBody::at_rest(level);
    body.disturbance.x = 0.1;
    for _ in 0..2500 {
        body.steer(law, &holding(level));
    }
    level.angle_to(&body.attitude).to_degrees()
}

/// The geometric controller needs an error for its torque: here 0.1 rad, or 5.7 degrees.
#[test]
fn only_the_pid_controller_cancels_a_steady_torque() {
    let tilt = tilt_from_a_steady_torque(&mut pid());
    assert!(tilt < 0.1, "{tilt} degrees with the PID controller");
    let tilt = tilt_from_a_steady_torque(&mut geometric());
    assert!((tilt - 5.7).abs() < 0.1, "{tilt} degrees with the geometric controller");
}

/// How far the body goes past a heading 3 degrees to its right, in degrees. For the first 5 s, the motors give no
/// yaw torque, as if roll and pitch needed all that they have. The controller asks for less than its own limit all
/// the time, so it can't tell by itself.
fn overshoot_after_a_lack_of_yaw_torque(mut law: PidAttitude, is_told: bool) -> f64 {
    let turn = 3_f64.to_radians();
    let goal = holding(UnitQuaternion::from_scaled_axis(Vector3::new(0.0, 0.0, turn)));
    let mut body = FreeBody::at_rest(UnitQuaternion::identity());
    let [roll, pitch, _] = max_torque().get::<torque::newton_meter>().into();
    let mut farthest = 0.0_f64;
    for sample in 0..2500 {
        let yaw = if sample < 1250 { 0.0 } else { max_torque().si().z };
        body.available = Vec3::forward_right_down::<torque::newton_meter>(roll, pitch, yaw);
        let missing = body.steer(&mut law, &goal);
        if is_told {
            law.hold(&missing);
        }
        farthest = farthest.max(body.attitude.scaled_axis().z);
    }
    (farthest - turn).to_degrees()
}

/// Not told, the integral grows to what the limit of 0.23 N m leaves beside the 0.12 N m of the proportional part.
/// Those 0.11 N m are worth 2.8 degrees at the start, and run down while the body turns back.
#[test]
fn a_controller_that_is_told_what_is_missing_does_not_wind_up() {
    let without_integral = overshoot_after_a_lack_of_yaw_torque(pid_with_yaw_integral(0.0), true);
    let told = overshoot_after_a_lack_of_yaw_torque(pid(), true);
    let not_told = overshoot_after_a_lack_of_yaw_torque(pid(), false);
    assert!(told <= without_integral, "{told} degrees when told");
    assert!(not_told > 0.5, "{not_told} degrees when not told");
}
