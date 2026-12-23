//! The autopilot with a multirotor, a simulated x500.
//!
//! It starts in the air and at rest, in a steady wind of 5 m/s.

use std::f64::consts::FRAC_PI_3;

use strapdown::nalgebra::{Matrix3, SVector, Vector2, Vector3};
use strapdown::uom::si::f64::{Angle, AngularVelocity};
use strapdown::uom::si::{angle, angular_velocity, length, torque, velocity};
use strapdown::{Estimator, InsFilter, Micros, RollPitchHeading, Rot, Vec3, earth_rate};
use strapdown_autopilot::orientate::vehicle::path::{IntegralLineOfSight, LineOfSight, PurePursuit, VectorField};
use strapdown_autopilot::regulate::OutputLimits;
use strapdown_autopilot::regulate::geometric::{AttitudeController, AttitudeGains};
use strapdown_autopilot::regulate::pid::{Gains, Pid};
use strapdown_autopilot::{
    AttitudeLaw, CourseLaw, FromPath, Leg, Multirotor, MultirotorProperties, MultirotorResponse, PathFollower,
    PidAttitude, TrajectoryPoint, Turn, Vehicle, torque_limits,
};
use strapdown_physics as physics;
use strapdown_physics::{BodyState, Earth, Environment, FlightDynamics, SensorSuite, Simulator, SimulatorConfig, Wind};

use crate::flight::{Flight, HEIGHT_LIMIT, Moment, Parts, assert_all_healthy, check_limits, ground, point, rms};
use crate::sensing::{
    EXTRA_STATES, STATES, State, StateCovariance, add_field, ekf, ins, magnetic_field, meters, meters_per_second,
    plane, seconds, sensor_errors, ukf,
};

/// The speed on every leg, in m/s.
const SPEED: f64 = 5.0;

/// The design's limit for the RMS distance from the leg, in metres.
///
/// The estimate alone is off by about 0.6 m in the plane, with a GNSS receiver that is off by 1.5 m in each direction.
pub(crate) const CROSS_TRACK_LIMIT: f64 = 2.0;

// The simulated world.

pub(crate) type World = Simulator<physics::Multirotor, 4>;

/// The speed of the rotors at which an x500 hovers.
fn hover_speed() -> AngularVelocity {
    AngularVelocity::new::<angular_velocity::radian_per_second>(757.0)
}

/// How the air moves to the north and to the east, in m/s.
pub(crate) const WIND: [f64; 2] = [3.0, -4.0];

/// The [`world_in`] a steady [`WIND`].
pub(crate) fn world(seed: u64) -> World {
    let [north, east] = WIND;
    let wind = Vec3::north_east_down::<velocity::meter_per_second>(north, east, 0.0);
    world_in(Wind::Steady(wind), seed)
}

/// An x500 at rest, 250 m above the ellipsoid and over the origin of the plane, with its nose to the north.
pub(crate) fn world_in(wind: Wind, seed: u64) -> World {
    let attitude = plane().axes() * Rot::from_roll_pitch_heading(RollPitchHeading::default());
    let at_rest = BodyState {
        position: plane().to_ecef(&Vec3::north_east_down::<length::meter>(0.0, 0.0, -50.0)),
        velocity: Vec3::zeros(),
        attitude,
        rate: attitude.inverse() * earth_rate(),
    };
    let environment = Environment {
        earth: Earth::wgs84(),
        wind,
        magnetic_field: magnetic_field(),
    };
    let rotor_speeds = SVector::repeat(hover_speed().get::<angular_velocity::radian_per_second>());
    let x500 = physics::Multirotor::x500().unwrap();
    let dynamics = FlightDynamics::new(x500, environment, at_rest, rotor_speeds, Micros(0));
    let sensors = SensorSuite::new(sensor_errors(), seed).unwrap();
    Simulator::new(dynamics, sensors, [hover_speed(); 4], SimulatorConfig::default()).unwrap()
}

// The parts of the autopilot.

/// The control of the x500, with the numbers of its airframe.
pub(crate) fn x500() -> Multirotor {
    let physics::Multirotor { mass, rotors } = physics::Multirotor::x500().unwrap();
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
        approach_speed: meters_per_second(3.0),
    };
    Multirotor::new(&properties, &response).unwrap()
}

/// The torque that the motors have to spare in a hover, as `tests/attitude.rs` calculates it, in N m.
fn spare_torque() -> [OutputLimits<f64>; 3] {
    torque_limits(Vec3::forward_right_down::<torque::newton_meter>(2.5, 2.5, 0.23)).unwrap()
}

/// The gains are those of `tests/multirotor.rs`, which says why they fit.
pub(crate) fn geometric() -> AttitudeController<f64> {
    let gains = AttitudeGains {
        attitude: 3.0,
        rate: 0.5,
    };
    let inertia = Matrix3::from_diagonal(&Vector3::new(0.0217, 0.0217, 0.0400));
    AttitudeController::new(gains, inertia, spare_torque()).unwrap()
}

/// The same gains, and an integral.
fn pid() -> PidAttitude {
    let gains = Gains::parallel(0.5, 0.5, 0.0).unwrap();
    PidAttitude::new(seconds(0.5 / 3.0), spare_torque().map(|limit| Pid::new(gains, limit))).unwrap()
}

/// How far ahead the vehicle aims, in metres: the way of 1.25 s.
const LOOKAHEAD: f64 = 1.25 * SPEED;

pub(crate) fn line_of_sight() -> LineOfSight<f64> {
    LineOfSight::new(LOOKAHEAD).unwrap()
}

/// A flight in `world` with these parts. Any vehicle with four motors can be given in the place of [`x500`].
pub(crate) fn flight<E, L, A, V>(
    world: World,
    estimator: E,
    path_law: L,
    attitude_law: A,
    vehicle: V,
) -> Flight<physics::Multirotor, E, L, A, V>
where
    E: Estimator,
    L: CourseLaw,
    A: AttitudeLaw,
    V: Vehicle<Actuators = [AngularVelocity; 4], Command: FromPath>,
{
    let max_course_rate = AngularVelocity::new::<angular_velocity::radian_per_second>(1.0);
    let parts = Parts {
        estimator,
        follower: PathFollower::new(path_law, max_course_rate).unwrap(),
        attitude_law,
        vehicle,
    };
    Flight::new(world, parts, [hover_speed(); 4], meters_per_second(SPEED), |speeds| {
        *speeds
    })
}

/// The flight of a minute and more along one leg, which must stay within the limits, and in which no part may fail.
fn check_leg<K, L, A>(name: &str, filter: fn(State, &StateCovariance) -> K, path_law: L, attitude_law: A, leg: Leg)
where
    K: InsFilter<f64, EXTRA_STATES, STATES>,
    L: CourseLaw,
    A: AttitudeLaw,
{
    let world = world(1);
    let estimator = ins(filter, &world);
    let mut flight = flight(world, estimator, path_law, attitude_law, x500());
    flight.follow(leg);
    let moments = flight.fly(80);
    assert_all_healthy(&moments);
    check_limits(name, &moments, CROSS_TRACK_LIMIT, |_| leg);
    // It has got ahead at 5 m/s for 80 s, less the second in which it sets off.
    if let Leg::Line { from, .. } = leg {
        let way = moments.last().unwrap().position.xy() - ground(&from);
        assert!((way.norm() - 400.0).abs() < 10.0, "{name}: {way}");
    }
}

/// 500 m to the north-east, on which the vehicle climbs by 50 m.
pub(crate) fn climb() -> Leg {
    Leg::Line {
        from: point(0.0, 0.0, 250.0),
        to: point(400.0, 300.0, 300.0),
    }
}

/// An orbit on which the vehicle starts, flown at a quarter of a turn in 6 s.
fn orbit(turn: Turn) -> Leg {
    Leg::Orbit {
        center: point(20.0, 0.0, 250.0),
        radius: meters(20.0),
        turn,
    }
}

#[test]
fn it_follows_a_climbing_line_with_an_ekf_and_with_a_ukf() {
    check_leg("EKF", ekf, line_of_sight(), geometric(), climb());
    check_leg("UKF", ukf, line_of_sight(), geometric(), climb());
}

#[test]
fn it_flies_round_an_orbit_either_way() {
    let vector_field = VectorField::new(FRAC_PI_3, 1.0 / LOOKAHEAD).unwrap();
    check_leg("VectorField, PID", ekf, vector_field, pid(), orbit(Turn::Right));
    let integral = IntegralLineOfSight::new(LOOKAHEAD, 0.15 * SPEED).unwrap();
    check_leg("IntegralLineOfSight", ekf, integral, geometric(), orbit(Turn::Left));
}

/// Its course is the one that the vehicle has, so this shows that the velocity goes along the leg and not along the
/// course. Otherwise the vehicle swings across the leg, and gets only 373 m ahead instead of 400 m.
#[test]
fn it_follows_a_line_with_pure_pursuit() {
    let pure_pursuit = PurePursuit::new(3.0 * SPEED).unwrap();
    check_leg("PurePursuit", ekf, pure_pursuit, geometric(), climb());
}

/// 100 m to the north, and then to the east.
///
/// At the corner the velocity along the first leg is 5 m/s too much. The vehicle brakes with up to 1 g at its largest
/// tilt of 45 degrees, so it needs at least 1.3 m for it.
#[test]
fn it_goes_round_a_corner_between_two_legs() {
    let corner = point(100.0, 0.0, 250.0);
    let to_the_north = Leg::Line {
        from: point(0.0, 0.0, 250.0),
        to: corner,
    };
    let to_the_east = Leg::Line {
        from: corner,
        to: point(100.0, 200.0, 250.0),
    };

    let world = world(1);
    let estimator = ins(ekf, &world);
    let mut flight = flight(world, estimator, line_of_sight(), geometric(), x500());
    flight.follow(to_the_north);
    let mut moments = flight.fly_to_the_end();
    let turned_at = moments.last().unwrap().time;
    // 100 m at 5 m/s, and the second in which it sets off.
    assert!((turned_at.as_seconds() - 20.5).abs() < 1.5, "{turned_at:?}");

    flight.follow(to_the_east);
    moments.extend(flight.fly(40));
    assert_all_healthy(&moments);
    check_limits("corner", &moments, CROSS_TRACK_LIMIT, |moment| {
        if moment.time <= turned_at {
            to_the_north
        } else {
            to_the_east
        }
    });
    let end = moments.last().unwrap().position;
    assert!((end.y - 200.0).abs() < 10.0, "{end}");
}

/// A point that stands still, 250 m above the ellipsoid, with the nose to the east. Up to 100 m from the origin, the
/// plane is less than 1 mm above that height.
fn hover_at(north: f64, east: f64) -> TrajectoryPoint {
    TrajectoryPoint {
        position: Vec3::north_east_down::<length::meter>(north, east, -50.0),
        velocity: Vec3::zeros(),
        acceleration: Vec3::zeros(),
        heading: Angle::new::<angle::degree>(90.0),
    }
}

/// Checks that the vehicle has stayed at the point of [`hover_at`].
fn check_hover<A>(name: &str, moments: &[Moment<A>], north: f64, east: f64) {
    let place = Vector2::new(north, east);
    let distance = rms(moments.iter().map(|moment| (moment.position.xy() - place).norm()));
    let height = rms(moments.iter().map(|moment| moment.height - 250.0));
    println!("{name}: {distance:.2} m from its place, {height:.2} m in height");
    assert!(distance < CROSS_TRACK_LIMIT, "{name}: {distance}");
    assert!(height < HEIGHT_LIMIT, "{name}: {height}");
}

#[test]
fn it_holds_its_height_and_its_place() {
    let world = world(1);
    let estimator = ins(ekf, &world);
    let mut flight = flight(world, estimator, line_of_sight(), geometric(), x500());
    flight.autopilot.command(hover_at(0.0, 0.0));
    let moments = flight.fly(60);
    assert_all_healthy(&moments);
    check_hover("hover", &moments, 0.0, 0.0);
}

/// 100 m to the north, 20 s in the same place, and back to the south-west.
#[test]
fn it_hovers_between_two_legs() {
    let corner = point(100.0, 0.0, 250.0);
    let there = Leg::Line {
        from: point(0.0, 0.0, 250.0),
        to: corner,
    };
    let back = Leg::Line {
        from: corner,
        to: point(0.0, -100.0, 250.0),
    };
    let world = world(1);
    let estimator = ins(ekf, &world);
    let path_law = IntegralLineOfSight::new(LOOKAHEAD, 0.15 * SPEED).unwrap();
    let mut flight = flight(world, estimator, path_law, geometric(), x500());

    flight.follow(there);
    let moments = flight.fly_to_the_end();
    assert_all_healthy(&moments);
    check_limits("there", &moments, CROSS_TRACK_LIMIT, |_| there);

    flight.autopilot.command(hover_at(100.0, 0.0));
    let moments = flight.fly(20);
    assert_all_healthy(&moments);
    check_hover("hover between the legs", &moments, 100.0, 0.0);

    flight.follow(back);
    let moments = flight.fly_to_the_end();
    assert_all_healthy(&moments);
    check_limits("back", &moments, CROSS_TRACK_LIMIT, |_| back);
}

/// A minute of hover, a second one with a field of 5 uT on board, and then a dash to the north at 10 m/s.
///
/// The nose points to the east, so the field is across the Earth's 21 uT and turns the measured heading by 13 degrees.
/// In a hover, nothing else shows the filter its heading. When the vehicle accelerates, the wrong one makes it reject
/// good fixes for some seconds.
///
/// With 100 seeds, that made an RMS distance from the leg of 0.64 m (median) and 1.09 m at most. Without the field it
/// was 0.35 m and 0.92 m.
#[test]
fn it_stays_at_its_leg_when_a_field_on_board_begins_in_a_hover() {
    let world = world(1);
    let estimator = ins(ekf, &world);
    let mut flight = flight(world, estimator, line_of_sight(), geometric(), x500());
    flight.leg_speed = meters_per_second(10.0);
    flight.disturbance = |event| add_field(event, Micros(60_000_000), 5.0, 0.0);
    flight.autopilot.command(hover_at(0.0, 0.0));
    let moments = flight.fly(120);
    assert_all_healthy(&moments);
    check_hover("hover with a field", &moments, 0.0, 0.0);

    let dash = Leg::Line {
        from: point(0.0, 0.0, 250.0),
        to: point(500.0, 0.0, 250.0),
    };
    flight.follow(dash);
    let moments = flight.fly(40);
    assert_all_healthy(&moments);
    check_limits("dash with a field", &moments, CROSS_TRACK_LIMIT, |_| dash);
}

#[test]
fn two_flights_with_the_same_seed_give_the_same_bytes() {
    let bytes = |seed| -> Vec<u64> {
        let world = world(seed);
        let estimator = ins(ekf, &world);
        let mut flight = flight(world, estimator, line_of_sight(), geometric(), x500());
        flight.follow(climb());
        let moments = flight.fly(20);
        let numbers = moments.iter().flat_map(|moment| {
            let speeds = moment.output.actuators.map(|speed| speed.value);
            speeds.into_iter().chain(moment.position.data.0[0])
        });
        numbers.map(f64::to_bits).collect()
    };
    assert_eq!(bytes(1), bytes(1));
    assert_ne!(bytes(1), bytes(2));
}
