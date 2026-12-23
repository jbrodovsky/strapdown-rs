//! The control of the multirotor, flying a simulated x500 on its true state.
//!
//! The vehicle's outer loop runs at 50 Hz, and the attitude controller and the allocation at 250 Hz.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::{Matrix3, SVector, Vector3};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, force, length, time, torque, velocity};
use strapdown::{
    AngularRate, Body, Geodetic, LatitudeLongitude, Ltp, Micros, RollPitchHeading, Rot, TangentPlane, TorqueVector,
    Vec3, earth_rate, standard_atmosphere,
};
use strapdown_autopilot::regulate::OutputLimits;
use strapdown_autopilot::regulate::geometric::{AttitudeController, AttitudeGains};
use strapdown_autopilot::regulate::pid::{Gains, Pid};
use strapdown_autopilot::{
    AttitudeLaw, FlightState, Multirotor, MultirotorProperties, MultirotorResponse, PidAttitude, TorqueThrust,
    TrajectoryPoint, Vehicle, torque_and_thrust, torque_limits,
};
use strapdown_physics as physics;
use strapdown_physics::{
    AirRelative, Airframe, BodyState, Earth, Environment, FlightDynamics, Loads, MassProperties, Wind,
};

/// The time between two IMU samples. The attitude controller and the allocation run once in it.
const SAMPLE: Micros = Micros(4_000);
/// The step of the simulation: a quarter of a sample.
const STEP: Micros = Micros(1_000);
/// The time between two commands: five samples.
const COMMAND: Micros = Micros(20_000);
const COMMANDS_PER_SECOND: u32 = 50;

/// An x500 on which one more torque acts all the time, as from a weight that is off centre.
#[derive(Clone, Copy)]
struct Lopsided {
    x500: physics::Multirotor,
    torque: Vec3<Body, TorqueVector>,
}

impl Airframe<4> for Lopsided {
    type Actuators = [AngularVelocity; 4];

    fn mass(&self) -> &MassProperties {
        self.x500.mass()
    }

    fn lag_rate(&self, speeds: &SVector<f64, 4>, commands: &[AngularVelocity; 4]) -> SVector<f64, 4> {
        self.x500.lag_rate(speeds, commands)
    }

    fn loads(&self, rate: &Vec3<Body, AngularRate>, speeds: &SVector<f64, 4>, air: &AirRelative) -> Loads {
        let Loads { force, torque } = self.x500.loads(rate, speeds, air);
        Loads {
            force,
            torque: torque + self.torque,
        }
    }
}

/// The control of the x500, with the numbers of its airframe.
fn vehicle() -> Multirotor {
    let physics::Multirotor { mass, rotors, .. } = physics::Multirotor::x500().unwrap();
    let properties = MultirotorProperties {
        mass: mass.mass(),
        rotor_offset: rotors.offset,
        max_rotor_speed: rotors.max_speed,
        max_rotor_thrust: rotors.max_thrust,
        torque_per_thrust: rotors.torque_per_thrust,
    };
    let response = MultirotorResponse {
        position_time: seconds(0.6),
        velocity_time: seconds(0.2),
        wind_time: seconds(2.0),
        approach_speed: Velocity::new::<velocity::meter_per_second>(3.0),
    };
    Multirotor::new(&properties, &response).unwrap()
}

/// The torque that the motors have to spare in a hover, as `tests/attitude.rs` calculates it, in N m.
fn spare_torque() -> [OutputLimits<f64>; 3] {
    torque_limits(Vec3::forward_right_down::<torque::newton_meter>(2.5, 2.5, 0.23)).unwrap()
}

/// With the x500's inertia of 0.0217 kg m^2, these gains turn it at `sqrt(3 / 0.0217)` = 11.8 rad/s, well damped.
/// That is more than twice the 5 rad/s of the vehicle's `velocity_time`.
fn geometric() -> AttitudeController<f64> {
    let gains = AttitudeGains {
        attitude: 3.0,
        rate: 0.5,
    };
    let inertia = Matrix3::from_diagonal(&Vector3::new(0.0217, 0.0217, 0.0400));
    AttitudeController::new(gains, inertia, spare_torque()).unwrap()
}

/// The same gains, and an integral.
fn pid(limits: [OutputLimits<f64>; 3]) -> PidAttitude {
    let gains = Gains::parallel(0.5, 0.5, 0.0).unwrap();
    PidAttitude::new(seconds(0.5 / 3.0), limits.map(|limit| Pid::new(gains, limit))).unwrap()
}

fn seconds(number: f64) -> Time {
    Time::new::<time::second>(number)
}

/// Staying at a point, in metres on the tangent plane, with the nose to the north.
fn hover_at(north: f64, east: f64, down: f64) -> TrajectoryPoint {
    TrajectoryPoint {
        position: Vec3::north_east_down::<length::meter>(north, east, down),
        velocity: Vec3::zeros(),
        acceleration: Vec3::zeros(),
        heading: Angle::new::<angle::degree>(0.0),
    }
}

/// A steady wind of 5 m/s.
fn wind() -> Wind {
    Wind::Steady(Vec3::north_east_down::<velocity::meter_per_second>(3.0, -4.0, 0.0))
}

/// An x500 in the air, with all that it needs to fly.
struct Flight<L> {
    body: FlightDynamics<Lopsided, 4>,
    plane: TangentPlane,
    vehicle: Multirotor,
    law: L,
}

impl<L: AttitudeLaw> Flight<L> {
    /// Level and at rest at `start`, with rotors that just carry the weight.
    fn new(law: L, start: &TrajectoryPoint, wind: Wind, torque: Vec3<Body, TorqueVector>) -> Self {
        Self::from_attitude(law, Rot::identity(), start, wind, torque)
    }

    /// The same, but with another attitude than a level one.
    fn from_attitude(
        law: L,
        attitude: Rot<Body, Ltp>,
        start: &TrajectoryPoint,
        wind: Wind,
        torque: Vec3<Body, TorqueVector>,
    ) -> Self {
        let origin = Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(45.0),
                longitude: Angle::new::<angle::degree>(10.0),
            },
            Length::new::<length::meter>(200.0),
        );
        let plane = TangentPlane::new(origin.unwrap());
        let attitude = plane.axes() * attitude;
        let at_rest = BodyState {
            position: plane.to_ecef(&start.position),
            velocity: Vec3::zeros(),
            attitude,
            rate: attitude.inverse() * earth_rate(),
        };
        let environment = Environment {
            earth: Earth::wgs84(),
            wind,
            magnetic_field: Vec3::zeros(),
        };
        let x500 = physics::Multirotor::x500().unwrap();
        // At 757 rad/s, each rotor carries a quarter of the 19.6 N: 8.549e-6 * 757^2 = 4.90 N.
        let turning = SVector::repeat(757.0);
        Self {
            body: FlightDynamics::new(Lopsided { x500, torque }, environment, at_rest, turning, Micros(0)),
            plane,
            vehicle: vehicle(),
            law,
        }
    }

    /// The true state, as control sees it.
    fn state(&self) -> FlightState {
        let body = self.body.state();
        let to_plane = self.plane.axes().inverse();
        FlightState {
            time: self.body.time(),
            position: self.plane.to_local(&body.position),
            velocity: to_plane * body.velocity,
            attitude: to_plane * body.attitude,
            rate: body.rate - body.attitude.inverse() * earth_rate(),
            height: Geodetic::from_ecef(&body.position).unwrap().height(),
            dynamic_pressure: None,
        }
    }

    /// Follows `command` until the next one is due. Returns the torque that the motors left undone at the end.
    fn follow(&mut self, command: &TrajectoryPoint) -> Vec3<Body, TorqueVector> {
        let wanted = self
            .vehicle
            .attitude_and_thrust(command, &self.state(), COMMAND.as_time())
            .unwrap();
        let mut missing = Vec3::zeros();
        for _ in 0..COMMAND.0 / SAMPLE.0 {
            let now = self.state();
            let demand = torque_and_thrust(&mut self.law, &wanted, &now, SAMPLE.as_time()).unwrap();
            let allocated = self.vehicle.allocate(&demand, &now).unwrap();
            missing = allocated.missing.torque;
            self.law.hold(&missing);
            for _ in 0..SAMPLE.0 / STEP.0 {
                self.body.step(&allocated.actuators, STEP).unwrap();
            }
        }
        missing
    }

    /// The time since the start, in seconds.
    fn time(&self) -> f64 {
        self.body.time().as_seconds()
    }

    /// The angle between the vehicle's own down axis and the plane's, in degrees.
    fn tilt(&self) -> f64 {
        let own_down = self.state().attitude.raw() * Vector3::z();
        own_down.angle(&Vector3::z()).to_degrees()
    }

    /// The heading, from -180 to 180 degrees.
    fn heading(&self) -> f64 {
        let angles = self.state().attitude.roll_pitch_heading();
        angles.heading.get::<angle::degree>()
    }

    /// The way from the point of `command` to the vehicle, in metres.
    fn off(&self, command: &TrajectoryPoint) -> Vector3<f64> {
        (self.state().position - command.position).get::<length::meter>()
    }
}

/// How long the vehicle takes to spin up the circle, in seconds.
const SPIN_UP: f64 = 5.0;

/// A circle of 2 m radius to the right, `now` seconds after the vehicle set off from its northern end. Its speed grows
/// evenly to 4 m/s, and then stays. That is 2 rad/s, and needs 8 m/s^2: a tilt of 39.2 degrees.
fn circle(now: f64) -> TrajectoryPoint {
    let (radius, full_rate) = (2.0, 2.0);
    let rate_growth = if now < SPIN_UP { full_rate / SPIN_UP } else { 0.0 };
    let rate = full_rate * (now / SPIN_UP).min(1.0);
    let turned = if now < SPIN_UP {
        rate * now / 2.0
    } else {
        full_rate * (now - SPIN_UP / 2.0)
    };
    let outwards = Vector3::new(turned.cos(), turned.sin(), 0.0);
    let onwards = Vector3::new(-turned.sin(), turned.cos(), 0.0);
    TrajectoryPoint {
        position: Vec3::from_si(outwards * radius),
        velocity: Vec3::from_si(onwards * radius * rate),
        acceleration: Vec3::from_si((onwards * rate_growth - outwards * rate * rate) * radius),
        heading: Angle::new::<angle::degree>(0.0),
    }
}

/// Flies the circle for 20 s after the spin-up, which is six times round, and checks the distance to the point that
/// moves along it.
fn check_circle(name: &str, law: impl AttitudeLaw) {
    let mut flight = Flight::new(law, &circle(0.0), Wind::Calm, Vec3::zeros());
    let (mut sum, mut count) = (0.0, 0.0);
    for _ in 0..25 * COMMANDS_PER_SECOND {
        flight.follow(&circle(flight.time()));
        if flight.time() > SPIN_UP {
            sum += flight.off(&circle(flight.time())).norm_squared();
            count += 1.0;
        }
    }
    let rms = f64::sqrt(sum / count);
    assert!(rms < 0.10, "{name}: {rms:.3} m RMS");
}

#[test]
fn a_circle_of_2_m_at_4_m_per_second_is_met_to_10_cm() {
    check_circle("geometric", geometric());
    check_circle("PID", pid(spare_torque()));
}

/// Without the rate of the wanted attitude, the nose would hang 19 degrees behind: 2 rad/s * 0.5 / 3. With it, the nose
/// is behind only because a command is up to 20 ms old, in which the circle goes on 2.3 degrees. The limit is twice
/// that.
#[test]
fn the_nose_follows_the_circle_too() {
    let along = |now| {
        let point = circle(now);
        let [north, east, _] = (*point.velocity.si()).into();
        TrajectoryPoint {
            heading: Angle::new::<angle::radian>(east.atan2(north)),
            ..point
        }
    };
    let mut flight = Flight::new(geometric(), &hover_at(2.0, 0.0, 0.0), Wind::Calm, Vec3::zeros());
    for _ in 0..15 * COMMANDS_PER_SECOND {
        flight.follow(&along(flight.time()));
    }
    let wanted = along(flight.time()).heading.get::<angle::degree>();
    let behind = (wanted - flight.heading() + 540.0).rem_euclid(360.0) - 180.0;
    assert!(behind.abs() < 4.6, "{behind} degrees behind");
}

/// Sends the vehicle to a point 30 m below it, and as far to the side as `north` and `east` say.
///
/// It must get there at the approach speed of 3 m/s, never go past the point, and stay within the largest tilt. The
/// speed may be a little higher for a moment, as the velocity settles.
fn check_descent(north: f64, east: f64) {
    let goal = hover_at(north, east, 30.0);
    let mut flight = Flight::new(geometric(), &hover_at(0.0, 0.0, 0.0), wind(), Vec3::zeros());
    for _ in 0..25 * COMMANDS_PER_SECOND {
        flight.follow(&goal);
        let (now, tilt) = (flight.time(), flight.tilt());
        assert!(tilt < 45.0, "{tilt} degrees of tilt at {now} s");
        let down = flight.state().velocity.get::<velocity::meter_per_second>().z;
        assert!(down < 3.3, "{down} m/s down at {now} s");
        let below = flight.off(&goal).z;
        assert!(below < 0.1, "{below} m below the point at {now} s");
    }
    let off = flight.off(&goal).norm();
    assert!(off < 0.1, "{off} m off after 25 s");
}

#[test]
fn a_point_30_m_below_is_reached_upright() {
    check_descent(0.0, 0.0);
    check_descent(20.0, -20.0);
}

/// The attitude controller turns it at 11.8 rad/s, so after 4 / 11.8 = 0.34 s only a tenth of the roll is left. A free
/// fall until then takes 0.57 m and ends at 3.3 m/s, and stopping with the 5.58 m/s^2 that the thrust has to spare
/// takes 0.99 m more.
#[test]
fn it_gets_upright_from_120_degrees_of_roll() {
    let start = hover_at(0.0, 0.0, 0.0);
    let on_its_back = Rot::from_roll_pitch_heading(RollPitchHeading {
        roll: Angle::new::<angle::degree>(120.0),
        ..RollPitchHeading::default()
    });
    let mut flight = Flight::from_attitude(geometric(), on_its_back, &start, Wind::Calm, Vec3::zeros());
    let mut lost = 0.0_f64;
    for _ in 0..5 * COMMANDS_PER_SECOND {
        flight.follow(&start);
        lost = lost.max(flight.off(&start).z);
    }
    assert!(lost < 1.56, "{lost} m lower");
}

/// In a hover, the rotors of the x500 have a drag of 0.244 N per m/s. A wind of 5 m/s pushes it with 1.22 N, and its
/// controller has 2 kg / 0.6 s / 0.2 s = 16.7 N/m. So it would stay at least 7 cm off if it didn't learn the force, or
/// if it learned from the plain error of the velocity, which is zero once it stands still.
#[test]
fn a_steady_wind_does_not_keep_it_from_its_point() {
    let goal = hover_at(0.0, 0.0, 0.0);
    let mut flight = Flight::new(geometric(), &goal, wind(), Vec3::zeros());
    for _ in 0..20 * COMMANDS_PER_SECOND {
        flight.follow(&goal);
    }
    let off = flight.off(&goal).norm();
    assert!(off < 0.01, "{off} m off after 20 s");
}

/// The wind needs a tilt of 3.6 degrees, whose direction must turn the other way round under the vehicle.
///
/// The attitude error alone would hold it upright less and less, and not at all halfway round: it would tilt by 41
/// degrees. With at most 30 degrees of turn at a time, it turns with 3 / 0.5 * 0.52 = 3.1 rad/s. The tilt lags by
/// 0.5 / 3 s, so its direction is up to 30 degrees behind, and the tilt is wrong by 2 * sin(15 degrees) * 3.6 = 1.9
/// degrees. That is 0.64 N of force, and 0.04 m with the 16.7 N/m of the test above.
#[test]
fn it_turns_round_in_the_wind_without_leaving_its_point() {
    let start = hover_at(0.0, 0.0, 0.0);
    let turned = TrajectoryPoint {
        heading: Angle::new::<angle::degree>(180.0),
        ..start
    };
    let mut flight = Flight::new(geometric(), &start, wind(), Vec3::zeros());
    for _ in 0..10 * COMMANDS_PER_SECOND {
        flight.follow(&start);
    }
    for _ in 0..10 * COMMANDS_PER_SECOND {
        flight.follow(&turned);
        let (now, tilt, off) = (flight.time(), flight.tilt(), flight.off(&turned).norm());
        assert!(tilt < 5.5, "{tilt} degrees of tilt at {now} s");
        assert!(off < 0.04, "{off} m off at {now} s");
    }
    let left = 180.0 - flight.heading().abs();
    assert!(left < 2.0, "{left} degrees left to turn");
}

/// A weight off centre rolls the vehicle to the right with 0.2 N m, and a bent rotor turns it to the right with
/// 0.22 N m. Rolling back takes 0.29 N more or less from each motor, which leaves `4 * (8.55 - 4.90 - 0.29) * 0.016`
/// = 0.215 N m against the turn. So one motor is at its limit all the time, and the vehicle turns.
///
/// It must stay level and at its point all the same. If the integral for roll stopped because of what is missing for
/// yaw, the vehicle would hang up to 0.2 N m / (3 N m/rad) = 3.8 degrees to the side, and that pushes it 19.6 N *
/// tan(3.8 degrees) / (16.7 N/m) = 0.078 m away. The limits are an eighth of that tilt and a third of that way.
///
/// The turn is only 2 % more than the motors can hold, and the test only 15 s long, because nothing in the airframe
/// damps a turn. It gets faster until the vehicle tips over: after 46 s, and with 0.24 N m already after 17 s.
#[test]
fn with_one_motor_at_its_limit_it_keeps_roll_and_pitch_and_gives_up_yaw() {
    let torque = Vec3::forward_right_down::<torque::newton_meter>(0.2, 0.0, 0.22);
    let goal = hover_at(0.0, 0.0, 0.0);
    // The controller may ask for more yaw torque than the motors have.
    let limits = torque_limits(Vec3::forward_right_down::<torque::newton_meter>(2.5, 2.5, 0.5)).unwrap();
    let mut flight = Flight::new(pid(limits), &goal, Wind::Calm, torque);
    let mut turned = 0.0_f64;
    for _ in 0..15 * COMMANDS_PER_SECOND {
        let missing = flight.follow(&goal).get::<torque::newton_meter>();
        let (now, tilt, off) = (flight.time(), flight.tilt(), flight.off(&goal).norm());
        turned = turned.max(flight.heading().abs());
        assert_eq!((missing.x, missing.y), (0.0, 0.0), "at {now} s");
        // The integral needs a moment to find the 0.2 N m.
        if now > 5.0 {
            assert!(tilt < 0.48, "{tilt} degrees of tilt at {now} s");
            assert!(off < 0.026, "{off} m off at {now} s");
        }
    }
    assert!(turned > 90.0, "it only turned {turned} degrees");
}

/// The control and the airframe each have a table of the motors. What the control wants must be what the airframe does.
#[test]
fn the_airframe_does_what_the_control_wants_of_its_motors() {
    let x500 = physics::Multirotor::x500().unwrap();
    let still_air = AirRelative {
        velocity: Vec3::zeros(),
        air: standard_atmosphere(Length::new::<length::meter>(0.0)).unwrap(),
    };
    let mut flight = Flight::new(geometric(), &hover_at(0.0, 0.0, 0.0), Wind::Calm, Vec3::zeros());
    let now = flight.state();
    for [roll, pitch, yaw, thrust] in [
        [0.0, 0.0, 0.0, 19.6],
        [0.4, 0.0, 0.0, 19.6],
        [0.0, 0.4, 0.0, 19.6],
        [0.0, 0.0, 0.1, 19.6],
        [-0.3, 0.2, -0.05, 25.0],
    ] {
        let demand = TorqueThrust {
            torque: Vec3::forward_right_down::<torque::newton_meter>(roll, pitch, yaw),
            thrust: Force::new::<force::newton>(thrust),
        };
        let speeds = flight.vehicle.allocate(&demand, &now).unwrap().actuators;
        let speeds = SVector::from(speeds.map(|speed| speed.get::<angular_velocity::radian_per_second>()));
        let Loads { force, torque } = x500.loads(&Vec3::zeros(), &speeds, &still_air);
        let [force, torque] = [force.get::<force::newton>(), torque.get::<torque::newton_meter>()];
        assert!((force - Vector3::new(0.0, 0.0, -thrust)).amax() < 1e-3, "{force:?}");
        assert!((torque - Vector3::new(roll, pitch, yaw)).amax() < 1e-3, "{torque:?}");
    }
}
