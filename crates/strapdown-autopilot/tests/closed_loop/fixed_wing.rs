//! The autopilot with a fixed-wing, a simulated Aerosonde.
//!
//! It starts in steady flight at 25 m/s, on its leg or on the way that it is told to hold. Each kind of flight is in
//! still air and in a wind of a quarter of its airspeed.

use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Force};
use strapdown::uom::si::{angle, angular_velocity, force, length, torque, velocity};
use strapdown::{Body, Estimator, InsFilter, Micros, RollPitchHeading, Rot, TorqueVector, Vec3, earth_rate};
use strapdown_autopilot::orientate::vehicle::path::{IntegralLineOfSight, LineOfSight, PurePursuit, VectorField};
use strapdown_autopilot::regulate::OutputLimits;
use strapdown_autopilot::regulate::geometric::{AttitudeController, AttitudeGains};
use strapdown_autopilot::regulate::pid::{Gains, Pid};
use strapdown_autopilot::{
    AttitudeLaw, CourseLaw, CourseSpeedHeight, FixedWing, FixedWingActuators, FixedWingProperties, FixedWingResponse,
    Leg, LevelFlight, PathFollower, PidAttitude, Turn, torque_limits,
};
use strapdown_physics as physics;
use strapdown_physics::{
    Aerosonde, Airframe, AirspeedErrors, BodyState, Earth, Environment, FlightDynamics, SensorErrors, SensorSuite,
    Simulator, SimulatorConfig, Wind,
};

use crate::flight::{Flight, HEIGHT_LIMIT, Moment, Parts, assert_all_healthy, check_limits, point, rms};
use crate::sensing::{
    EXTRA_STATES, InsWith, STATES, State, StateCovariance, add_field, ekf, ins, magnetic_field, meters,
    meters_per_second, pascals, plane, seconds, sensor_errors, ukf,
};

/// The airspeed on every leg, in m/s.
const AIRSPEED: f64 = 25.0;

/// The airspeed that no flight may go below, in m/s: 1.1 times the stall speed.
const SLOWEST: f64 = 1.1 * 17.5;

/// The design's limit for the RMS distance from the leg, in metres.
const CROSS_TRACK_LIMIT: f64 = 3.0;

/// The height at which each flight starts, above the ellipsoid and in metres.
const START_HEIGHT: f64 = 250.0;

/// How the air moves to the north and to the east, in m/s: not at all, or at a quarter of the airspeed.
pub(crate) const WINDS: [[f64; 2]; 2] = [[0.0, 0.0], [3.75, -5.0]];

// The simulated world.

/// The sensors that every vehicle has, and a pitot tube. At 25 m/s, 3 Pa are 0.1 m/s.
fn sensors_with_airspeed() -> SensorErrors {
    let airspeed = AirspeedErrors {
        noise: pascals(3.0),
        bias: pascals(5.0),
        bias_time_constant: seconds(300.0),
        limit: pascals(4_000.0),
        interval: Micros(20_000),
        first_at: Micros(2_000),
        delay: Micros(0),
    };
    SensorErrors {
        airspeed: Some(airspeed),
        ..sensor_errors()
    }
}

/// What the actuators do in level flight at 25 m/s.
fn trim() -> FixedWingActuators {
    FixedWingActuators {
        elevator: degrees(-7.76),
        aileron: degrees(0.36),
        rudder: degrees(-0.06),
        throttle: 0.781,
    }
}

pub(crate) type World = Simulator<Aerosonde, 4>;

/// The [`world_in`] this steady wind.
fn world(seed: u64, [north, east]: [f64; 2]) -> World {
    let wind = Vec3::north_east_down::<velocity::meter_per_second>(north, east, 0.0);
    world_in([north, east], Wind::Steady(wind), seed)
}

/// An Aerosonde in level flight to the north, over the origin of the plane, in a `wind` with this mean. Its nose points
/// into the mean wind by as much as it takes to fly to the north over the ground.
pub(crate) fn world_in([wind_north, wind_east]: [f64; 2], wind: Wind, seed: u64) -> World {
    let heading = (-wind_east / AIRSPEED).asin();
    let level = Rot::from_roll_pitch_heading(RollPitchHeading {
        pitch: degrees(3.09),
        heading: Angle::new::<angle::radian>(heading),
        ..RollPitchHeading::default()
    });
    let mean_wind = Vec3::north_east_down::<velocity::meter_per_second>(wind_north, wind_east, 0.0);
    let through_the_air =
        Vec3::north_east_down::<velocity::meter_per_second>(AIRSPEED * heading.cos(), AIRSPEED * heading.sin(), 0.0);
    let attitude = plane().axes() * level;
    let start = BodyState {
        position: plane().to_ecef(&Vec3::north_east_down::<length::meter>(0.0, 0.0, -50.0)),
        velocity: plane().axes() * (through_the_air + mean_wind),
        attitude,
        rate: attitude.inverse() * earth_rate(),
    };
    let environment = Environment {
        earth: Earth::wgs84(),
        wind,
        magnetic_field: magnetic_field(),
    };
    let actuators = for_airframe(&trim());
    let aircraft = Aerosonde::new().unwrap();
    let dynamics = FlightDynamics::new(aircraft, environment, start, Aerosonde::settled(&actuators), Micros(0));
    let sensors = SensorSuite::new(sensors_with_airspeed(), seed).unwrap();
    Simulator::new(dynamics, sensors, actuators, SimulatorConfig::default()).unwrap()
}

/// The airframe has a type of its own for its actuators, with the same signs.
fn for_airframe(actuators: &FixedWingActuators) -> physics::FixedWingActuators {
    let FixedWingActuators {
        elevator,
        aileron,
        rudder,
        throttle,
    } = *actuators;
    physics::FixedWingActuators {
        elevator,
        aileron,
        rudder,
        throttle,
    }
}

// The parts of the autopilot. Their numbers are those of `tests/fixed_wing.rs`, which says where they come from.

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn newton_meters(roll: f64, pitch: f64, yaw: f64) -> Vec3<Body, TorqueVector> {
    Vec3::forward_right_down::<torque::newton_meter>(roll, pitch, yaw)
}

fn aerosonde() -> FixedWing {
    let properties = FixedWingProperties {
        mass: Aerosonde::new().unwrap().mass().mass(),
        stall_speed: meters_per_second(17.5),
        cruise: LevelFlight {
            airspeed: meters_per_second(25.0),
            pitch: degrees(3.09),
            elevator: degrees(-7.76),
            throttle: 0.781,
        },
        fast: LevelFlight {
            airspeed: meters_per_second(30.0),
            pitch: degrees(1.38),
            elevator: degrees(-3.03),
            throttle: 0.928,
        },
        static_thrust: Force::new::<force::newton>(66.0),
        surface_limit: degrees(30.0),
        aileron_torque: newton_meters(54.3, 0.0, -3.5),
        elevator_torque: newton_meters(0.0, -20.7, 0.0),
        rudder_torque: newton_meters(0.8, 0.0, -22.0),
    };
    let response = FixedWingResponse {
        course_time: seconds(2.0),
        height_time: seconds(4.0),
        airspeed_time: seconds(3.0),
        learning_time: seconds(6.0),
    };
    FixedWing::new(&properties, &response).unwrap()
}

fn surface_torque() -> [OutputLimits<f64>; 3] {
    torque_limits(newton_meters(54.0, 20.0, 22.0)).unwrap()
}

pub(crate) fn geometric() -> AttitudeController<f64> {
    let gains = AttitudeGains {
        attitude: 100.0,
        rate: 10.0,
    };
    let inertia = *Aerosonde::new().unwrap().mass().inertia_kg_m2();
    AttitudeController::new(gains, inertia, surface_torque()).unwrap()
}

fn pid() -> PidAttitude {
    let limits = surface_torque();
    let axis = |integral: f64, limit| Pid::new(Gains::parallel(10.0, integral, 0.0).unwrap(), limit);
    let axes = [axis(10.0, limits[0]), axis(10.0, limits[1]), axis(45.0, limits[2])];
    PidAttitude::new(seconds(0.1), axes).unwrap()
}

/// How far ahead the aircraft aims, in metres: the way of 4 s, twice its `course_time`.
const LOOKAHEAD: f64 = 4.0 * AIRSPEED;

pub(crate) fn line_of_sight() -> LineOfSight<f64> {
    LineOfSight::new(LOOKAHEAD).unwrap()
}

/// Near the leg, it steers like [`line_of_sight`]: 2 / pi * 45 degrees * 2 / lookahead = 1 rad / lookahead.
fn vector_field() -> VectorField<f64> {
    VectorField::new(45.0_f64.to_radians(), 2.0 / LOOKAHEAD).unwrap()
}

/// A flight with these parts in this wind, to the north and to the east in m/s.
pub(crate) fn flight<K, L, A>(
    filter: fn(State, &StateCovariance) -> K,
    path_law: L,
    attitude_law: A,
    wind: [f64; 2],
) -> Flight<Aerosonde, InsWith<K>, L, A, FixedWing>
where
    K: InsFilter<f64, EXTRA_STATES, STATES>,
    L: CourseLaw,
    A: AttitudeLaw,
{
    let world = world(1, wind);
    let estimator = ins(filter, &world);
    flight_in(world, estimator, path_law, attitude_law)
}

/// A flight with these parts in this world.
pub(crate) fn flight_in<E, L, A>(
    world: World,
    estimator: E,
    path_law: L,
    attitude_law: A,
) -> Flight<Aerosonde, E, L, A, FixedWing>
where
    E: Estimator,
    L: CourseLaw,
    A: AttitudeLaw,
{
    let vehicle = aerosonde();
    // A path follower needs 20 % to spare.
    let max_course_rate = 0.8 * vehicle.max_course_rate(meters_per_second(AIRSPEED));
    let parts = Parts {
        estimator,
        follower: PathFollower::new(path_law, max_course_rate).unwrap(),
        attitude_law,
        vehicle,
    };
    Flight::new(world, parts, trim(), meters_per_second(AIRSPEED), for_airframe)
}

/// The flight of a minute and more along one leg, which must stay within the limits, and in which no part may fail.
fn check_leg<K, L, A>(name: &str, mut flight: Flight<Aerosonde, InsWith<K>, L, A, FixedWing>, leg: Leg)
where
    K: InsFilter<f64, EXTRA_STATES, STATES>,
    L: CourseLaw,
    A: AttitudeLaw,
{
    flight.follow(leg);
    let moments = flight.fly(80);
    assert_all_healthy(&moments);
    check_flight(name, &moments, leg);
}

/// Checks that the aircraft has stayed at its leg and fast enough, and that it flies the right way at the end.
pub(crate) fn check_flight(name: &str, moments: &[Moment<FixedWingActuators>], leg: Leg) {
    check_limits(name, moments, CROSS_TRACK_LIMIT, |_| leg);
    check_airspeed(name, moments);
    let last = moments.last().unwrap();
    let leg_course = last.output.status.setpoint.unwrap().leg_course;
    let off = off_course(last, leg_course.get::<angle::degree>());
    assert!(off.abs() < 10.0, "{name}: {off} degrees beside the leg's course");
}

fn check_airspeed(name: &str, moments: &[Moment<FixedWingActuators>]) {
    let slowest = moments
        .iter()
        .map(|moment| moment.airspeed)
        .fold(f64::INFINITY, f64::min);
    println!("{name}: {slowest:.2} m/s at least");
    assert!(slowest > SLOWEST, "{name}: {slowest} m/s");
}

/// How far the course over the ground is to the right of `course`, both in degrees.
fn off_course(moment: &Moment<FixedWingActuators>, course: f64) -> f64 {
    let wanted = Vector2::new(course.to_radians().cos(), course.to_radians().sin());
    let across = wanted.perp(&moment.velocity);
    across.atan2(wanted.dot(&moment.velocity)).to_degrees()
}

/// 3 km to the north, on which the aircraft climbs by 300 m. The motor can climb more than twice as steeply.
pub(crate) fn climb() -> Leg {
    Leg::Line {
        from: point(0.0, 0.0, START_HEIGHT),
        to: point(3_000.0, 0.0, START_HEIGHT + 300.0),
    }
}

/// An orbit on which the aircraft starts. With the wind from behind, it takes a bank of 40 degrees.
fn orbit(turn: Turn) -> Leg {
    let radius = 120.0;
    let east = if turn == Turn::Right { radius } else { -radius };
    Leg::Orbit {
        center: point(0.0, east, START_HEIGHT),
        radius: meters(radius),
        turn,
    }
}

#[test]
fn it_follows_a_climbing_line_with_an_ekf_and_with_a_ukf() {
    let [calm, wind] = WINDS;
    let with_ekf = flight(ekf, line_of_sight(), geometric(), calm);
    check_leg("EKF, calm", with_ekf, climb());
    let with_ukf = flight(ukf, vector_field(), pid(), wind);
    check_leg("UKF, VectorField, PID, wind", with_ukf, climb());
}

#[test]
fn it_flies_round_an_orbit_either_way() {
    let integral = IntegralLineOfSight::new(LOOKAHEAD, 0.15 * AIRSPEED).unwrap();
    let pure_pursuit = PurePursuit::new(LOOKAHEAD).unwrap();
    for wind in WINDS {
        let to_the_right = flight(ekf, integral, geometric(), wind);
        check_leg(
            &format!("IntegralLineOfSight, wind {wind:?}"),
            to_the_right,
            orbit(Turn::Right),
        );
        let to_the_left = flight(ekf, pure_pursuit, pid(), wind);
        check_leg(
            &format!("PurePursuit, PID, wind {wind:?}"),
            to_the_left,
            orbit(Turn::Left),
        );
    }
}

/// The aircraft flies to the north as far as `corner`, in metres, and then to the east.
///
/// It can't turn on the spot. The course may turn at 0.56 rad/s, so a quarter turn takes 2.8 s, and the aircraft
/// follows it with its `course_time` of 2 s. At 28 m/s over the ground, it gets no farther than 28 * 4.8 = 134 m past
/// the new leg. Then the distance shrinks to a third in the time in which it flies its lookahead: 100 m at 19.7 m/s
/// against the wind, or 5.1 s. After 30 s, 134 * exp(-25.2 / 5.1) = 1 m is left, and the limits hold again.
///
/// All the time, it must keep its height to the 5 m that the design allows a turn.
fn check_turn(
    name: &str,
    mut flight: Flight<Aerosonde, InsWith<Ekf<State>>, LineOfSight<f64>, AttitudeController<f64>, FixedWing>,
    corner: f64,
) {
    let to_the_north = Leg::Line {
        from: point(0.0, 0.0, START_HEIGHT),
        to: point(corner, 0.0, START_HEIGHT),
    };
    let to_the_east = Leg::Line {
        from: point(corner, 0.0, START_HEIGHT),
        to: point(corner, 2_000.0, START_HEIGHT),
    };
    flight.follow(to_the_north);
    let before = flight.fly_to_the_end();
    flight.follow(to_the_east);
    let turn = flight.fly(30);
    let after = flight.fly(40);
    for moments in [&before, &turn, &after] {
        assert_all_healthy(moments);
    }
    check_flight(&format!("before the {name}"), &before, to_the_north);
    check_flight(&format!("after the {name}"), &after, to_the_east);

    check_airspeed(name, &turn);
    let heights = turn.iter().map(|moment| (moment.height - START_HEIGHT).abs());
    let off = heights.fold(0.0, f64::max);
    println!("{name}: {off:.2} m off its height at most");
    assert!(off < 5.0, "{name}: {off} m");
}

#[test]
fn it_turns_from_one_leg_into_the_next() {
    for wind in WINDS {
        let flight = flight(ekf, line_of_sight(), geometric(), wind);
        check_turn(&format!("turn, wind {wind:?}"), flight, 1_000.0);
    }
}

/// After 20 s on a straight leg, a field of 5 uT on board begins. It is across the Earth's 21 uT and turns the measured
/// heading by 13 degrees. For the next 50 to 60 s, nothing else shows the filter its heading. Then comes the turn.
///
/// With 100 seeds in wind, the RMS distance after the turn was 0.90 m (median) and 2.06 m at most. Without the field it
/// was 0.81 m and 1.90 m.
#[test]
fn it_turns_into_the_next_leg_with_a_field_on_board() {
    for wind in WINDS {
        let mut flight = flight(ekf, line_of_sight(), geometric(), wind);
        flight.disturbance = |event| add_field(event, Micros(20_000_000), 0.0, 5.0);
        check_turn(&format!("turn with a field, wind {wind:?}"), flight, 2_000.0);
    }
}

/// To the east and 30 m higher, for a minute.
///
/// After 20 s it must be there: the motor climbs at up to 5.96 m/s, and from 24 m on the `height_time` of 4 s takes
/// over. That is 1 s and then 19 s, after which 24 * exp(-19 / 4) = 0.2 m are left. The turn is over sooner.
///
/// Then the course may be 1.3 degrees off. Against the wind, the aircraft flies at 19.7 m/s over the ground. The
/// geometric controller lets it hang 0.0065 rad to the side, as `tests/fixed_wing.rs` calculates, which takes a course
/// that is 2 s * 9.81 * 0.0065 / 19.7 = 0.37 degrees off. The velocity of a fix is off by 0.1 m/s, which is 0.29
/// degrees, and three standard deviations are 0.87.
///
/// The design allows a climb a tenth of the airspeed.
#[test]
fn it_holds_a_command_for_a_minute() {
    let height = START_HEIGHT + 30.0;
    let to_the_east = CourseSpeedHeight {
        course: degrees(90.0),
        course_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(0.0),
        airspeed: meters_per_second(AIRSPEED),
        height: meters(height),
        climb_rate: meters_per_second(0.0),
    };
    for wind in WINDS {
        let mut flight = flight(ekf, line_of_sight(), geometric(), wind);
        flight.autopilot.command(to_the_east);
        let moments = flight.fly(60);
        assert_all_healthy(&moments);
        let name = format!("command, wind {wind:?}");
        check_airspeed(&name, &moments);
        let airspeed_off = moments.iter().map(|moment| (moment.airspeed - AIRSPEED).abs());
        assert!(airspeed_off.fold(0.0, f64::max) < 0.1 * AIRSPEED, "{name}");

        let there = moments.iter().filter(|moment| moment.time > Micros(20_000_000));
        let (heights, courses): (Vec<f64>, Vec<f64>) = there
            .map(|moment| (moment.height - height, off_course(moment, 90.0)))
            .unzip();
        let (height_off, course_off) = (rms(heights.into_iter()), rms(courses.into_iter()));
        println!("{name}: {height_off:.2} m in height, {course_off:.2} degrees in course");
        assert!(height_off < HEIGHT_LIMIT, "{name}: {height_off} m");
        assert!(course_off < 1.3, "{name}: {course_off} degrees");
    }
}
