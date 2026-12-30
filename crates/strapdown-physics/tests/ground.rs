//! The ground: what stands on it stays there, what falls on it comes to rest, and what slides over it stops.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::{Matrix3, SVector, UnitQuaternion, Vector1, Vector3};
use strapdown::uom::si::angle;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Mass, MassRate, SurfaceTension, Velocity};
use strapdown::uom::si::{angular_velocity, force, length, mass, mass_rate, surface_tension, velocity};
use strapdown::{
    Ecef, Geodetic, LatitudeLongitude, LinearVelocity, Micros, NavError, Ned, Plant, Position, RollPitchHeading, Rot,
    SensorEvent, SensorSource, Vec3, earth_rate, gravity, standard_atmosphere,
};
use strapdown_physics::{
    Aerosonde, AirRelative, Airframe, BodyState, Car, CarActuators, Conditions, ContactPoint, Earth, Environment,
    FixedWingActuators, FlightDynamics, Ground, ImuErrors, Incline, Loads, MassProperties, Multirotor, Seed,
    SensorErrors, SensorSuite, Simulator, SimulatorConfig, Wind,
};

/// The step that the simulator takes by default.
const STEP: Micros = Micros(1_000);
/// Of grass.
const FRICTION: f64 = 0.45;
/// How far each point sinks in under its share of the weight, in m.
const SINK: f64 = 0.005;
/// How much of its speed a vehicle keeps after a level bounce.
const BOUNCE: f64 = 0.298;

// Where it stands.

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn north_east_down(north: f64, east: f64, down: f64) -> Vec3<Ned, LinearVelocity> {
    Vec3::north_east_down::<velocity::meter_per_second>(north, east, down)
}

/// Grass, 100 m above the ellipsoid.
fn grass() -> Ground {
    Ground::grass(meters(100.0))
}

fn somewhere() -> LatitudeLongitude {
    let degrees = Angle::new::<angle::degree>;
    LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    }
}

/// How high a body is above [`grass`], in m.
fn height(state: &BodyState) -> f64 {
    (Geodetic::from_ecef(&state.position).unwrap().height() - grass().height).value
}

/// A body this many metres above the grass, with these angles of roll, pitch and heading in degrees. It moves to the
/// north, to the east and down with `velocity`, in m/s, and doesn't turn.
fn body(height: f64, [roll, pitch, heading]: [f64; 3], [north, east, down]: [f64; 3]) -> BodyState {
    let degrees = Angle::new::<angle::degree>;
    let place = Geodetic::new(somewhere(), grass().height + meters(height)).unwrap();
    let angles = RollPitchHeading {
        roll: degrees(roll),
        pitch: degrees(pitch),
        heading: degrees(heading),
    };
    let attitude = place.ned_to_ecef() * Rot::from_roll_pitch_heading(angles);
    BodyState {
        position: place.to_ecef(),
        velocity: place.ned_to_ecef() * north_east_down(north, east, down),
        attitude,
        rate: attitude.inverse() * earth_rate(),
    }
}

fn calm() -> Environment {
    windy(0.0)
}

/// With this much wind to the east, in m/s.
fn windy(speed: f64) -> Environment {
    Environment {
        earth: Earth::wgs84(),
        wind: Wind::Steady(north_east_down(0.0, speed, 0.0)),
        magnetic_field: Vec3::zeros(),
    }
}

/// `airframe` over grass, with its motors off.
fn over_grass<F: Airframe<4>>(airframe: F, environment: Environment, start: BodyState) -> FlightDynamics<F, 4> {
    FlightDynamics::new(airframe, environment, start, SVector::zeros(), Micros(0))
        .with_ground(grass())
        .unwrap()
}

/// Takes steps of `step` until `duration` has passed.
fn pass<F: Airframe<A>, const A: usize>(
    dynamics: &mut FlightDynamics<F, A>,
    actuators: &F::Actuators,
    step: Micros,
    duration: Micros,
) {
    for _ in 0..duration.0.checked_div(step.0).unwrap() {
        dynamics.step(actuators, step).unwrap();
    }
}

const fn seconds(number: u64) -> Micros {
    Micros(number.saturating_mul(1_000_000))
}

// What stands on it.

fn x500() -> Multirotor {
    Multirotor::x500().unwrap()
}

fn aerosonde() -> Aerosonde {
    Aerosonde::new().unwrap()
}

fn motors_off() -> [AngularVelocity; 4] {
    [AngularVelocity::default(); 4]
}

/// A plate of 2 kg on four points, which is pushed to the north.
///
/// The points are level with its centre of mass, so the push doesn't tilt it. Each sinks in by [`SINK`]. The number
/// that lags is the push, in N. It comes on over a second or so, since a blow would make the springs swing.
struct Plate {
    mass: MassProperties,
    points: Vec<ContactPoint>,
}

impl Plate {
    fn new() -> Self {
        let mass = Mass::new::<mass::kilogram>(2.0);
        let corners = [(0.2, 0.2), (0.2, -0.2), (-0.2, 0.2), (-0.2, -0.2)];
        let point = |(front, right)| {
            let place = Vec3::forward_right_down::<length::meter>(front, right, 0.0);
            ContactPoint::new(place, mass / 4.0, meters(SINK))
        };
        Self {
            mass: MassProperties::new(mass, Matrix3::identity() * 0.02).unwrap(),
            points: corners.map(point).to_vec(),
        }
    }

    fn with_points(points: Vec<ContactPoint>) -> Self {
        Self { points, ..Self::new() }
    }
}

impl Airframe<1> for Plate {
    type Actuators = Force;

    fn mass(&self, _: &Vector1<f64>) -> Result<MassProperties, NavError> {
        Ok(self.mass)
    }

    fn state_rate(&self, push: &Vector1<f64>, asked: &Force, _: &Conditions) -> Vector1<f64> {
        (Vector1::new(asked.value) - push) / 0.2
    }

    fn loads(&self, push: &Vector1<f64>, _: &Conditions) -> Loads {
        Loads {
            force: Vec3::forward_right_down::<force::newton>(push.x, 0.0, 0.0),
            torque: Vec3::zeros(),
        }
    }

    fn contact_points(&self) -> impl Iterator<Item = ContactPoint> {
        self.points.iter().copied()
    }
}

/// The conditions of a body that moves through the air like this, and doesn't turn.
fn moving_through(air: AirRelative) -> Conditions {
    Conditions {
        body: BodyState {
            position: Vec3::zeros(),
            velocity: Vec3::zeros(),
            attitude: Rot::from_raw(UnitQuaternion::identity()),
            rate: Vec3::zeros(),
        },
        air,
        ground: None,
        water: None,
    }
}

// Standing.

/// Lets a vehicle give way to the wind for 10 s, and then watches it for ten minutes.
///
/// It doesn't drift by a millimetre, and doesn't bounce: none of its steps moves it. Its speed isn't quite zero. The
/// position is rounded to 0.93 nm, so a step of 1 ms can leave up to 0.47 um/s along each axis that are never seen,
/// which are 0.8 um/s in all.
///
/// The IMU feels what holds the vehicle, and turns with the Earth. Its sums can be off by 600 000 times the rounding of
/// one step:
///
/// - The velocity by at most 5e-13 m/s for each addition to the 5.9 km/s, and by the change of the speed above, which
///   is up to 1.6 um/s in all.
/// - The angle by at most 2.22e-16 rad for the attitude, 1.33e-10 rad in all. That is twice the rounding of its four
///   numbers, 5.6e-17 each. A vehicle that turns by less than that in a step never seems to turn, and the IMU still
///   adds it up. The additions themselves are at most 3.5e-18 rad off each, which is 2e-12 rad in all.
fn check_that_it_stands<F: Airframe<4>>(airframe: F, actuators: &F::Actuators) {
    let duration = seconds(600);
    let heading = Angle::new::<angle::degree>(40.0);
    let still = SVector::zeros();
    let mut dynamics =
        FlightDynamics::on_ground(airframe, windy(5.0), grass(), somewhere(), heading, still, Micros(0)).unwrap();
    pass(&mut dynamics, actuators, STEP, seconds(10));
    dynamics.take_increment();
    let settled = *dynamics.state();

    for _ in 0..duration.0 / STEP.0 {
        dynamics.step(actuators, STEP).unwrap();
        let (drift, speed) = (dynamics.state().position - settled.position, dynamics.state().velocity);
        assert!(drift.norm() < Length::new::<length::millimeter>(1.0), "{drift:?}");
        assert!(
            speed.norm() < Velocity::new::<velocity::micrometer_per_second>(1.0),
            "{speed:?}"
        );
    }

    let sum = dynamics.take_increment().unwrap();
    let to_body = settled.attitude.inverse();
    let expected_velocity = (to_body * gravity(&settled.position)).si() * -duration.as_seconds();
    let off = (sum.velocity.si() - expected_velocity).norm();
    assert!(off < 2e-6, "{off} m/s");
    let expected_angle = (to_body * earth_rate()).si() * duration.as_seconds();
    let off = (sum.angle.si() - expected_angle).norm();
    assert!(off < 1.4e-10, "{off} rad");
}

/// Its only drag is that of its rotors, which goes with their speed. So they turn here, too slowly to lift it: with
/// motors that are off, there would be nothing to stand still against.
#[test]
fn an_x500_stands_still_in_the_wind() {
    let idle = [AngularVelocity::new::<angular_velocity::radian_per_second>(300.0); 4];
    let from_the_side = AirRelative {
        velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 5.0, 0.0),
        air: standard_atmosphere(grass().height).unwrap(),
    };
    let from_air = x500().loads(&idle.map(|speed| speed.value).into(), &moving_through(from_the_side));
    let [_, drag, lift] = *from_air.force.si().as_ref();
    assert!(
        (drag + 0.484).abs() < 1e-3 && (lift + 3.08).abs() < 0.01,
        "{from_air:?}"
    );

    check_that_it_stands(x500(), &idle);
}

#[test]
fn an_aerosonde_stands_still_in_the_wind() {
    check_that_it_stands(aerosonde(), &FixedWingActuators::default());
}

/// The feet of the x500 are 227 mm below its centre of mass, and the rotors 60 mm above.
#[test]
fn at_rest_a_vehicle_sinks_in_as_far_as_its_points_say() {
    for (roll, points) in [(0.0, 0.227), (180.0, 0.060)] {
        let start = body(points, [roll, 0.0, 0.0], [0.0; 3]);
        let mut dynamics = over_grass(x500(), calm(), start);
        pass(&mut dynamics, &motors_off(), STEP, seconds(5));
        // The local gravity is 0.01 % less than the standard one, so it sinks in by 0.4 um less.
        let sink = points - height(dynamics.state());
        assert!((sink - SINK).abs() < 1e-6, "{sink} m");
    }
}

/// If the ground stood still among the stars, its dampers would work against the turning of the plate, which would lie
/// askew by 2 urad. This Earth turns a hundred times as fast as the real one, so that it would be 0.2 mrad.
#[test]
fn the_ground_turns_with_the_earth() {
    let fast = Earth {
        rate: earth_rate().norm() * 100.0,
        ..Earth::wgs84()
    };
    let mut start = plate_at_rest();
    start.rate = start.attitude.inverse() * earth_rate() * 100.0;
    let environment = Environment { earth: fast, ..calm() };
    let mut dynamics = FlightDynamics::new(Plate::new(), environment, start, SVector::zeros(), Micros(0))
        .with_ground(grass())
        .unwrap();
    pass(&mut dynamics, &Force::default(), STEP, seconds(5));
    let turned = (start.attitude.inverse() * dynamics.state().attitude).raw().angle();
    assert!(turned < 1e-6, "{turned} rad");
}

/// On its belly, the wing tips are 22 cm up, and 1.45 m to the side.
#[test]
fn an_aerosonde_leans_on_a_wing() {
    let mut dynamics = over_grass(aerosonde(), calm(), body(0.12, [1.0, 0.0, 0.0], [0.0; 3]));
    pass(&mut dynamics, &FixedWingActuators::default(), STEP, seconds(10));
    let state = dynamics.state();
    let to_ned = Geodetic::from_ecef(&state.position).unwrap().ned_to_ecef().inverse();
    let roll = (to_ned * state.attitude).roll_pitch_heading().roll;
    // It is the angle at which the tip and the belly are level, but for what the two sink in, which is up to 5 mm.
    let level = (0.22_f64 / 1.45).atan();
    assert!((roll.value - level).abs() < SINK / 1.45, "{roll:?}");
}

// Uneven ground.

/// How far north of its start a vehicle is, in m.
fn north_of(start: &Geodetic, state: &BodyState) -> f64 {
    let moved = start.ned_to_ecef().inverse() * (state.position - start.to_ecef());
    moved.si().x
}

/// Ground that is level up to the start, and then bends over 10 m into a slope that rises so many metres per metre to the north.
/// Returns its height above the start, and its incline there.
fn hillside(slope: f64, north: f64) -> (f64, Incline) {
    let bent = north.clamp(0.0, 10.0);
    let height = slope * (bent * bent / 20.0 + (north - bent).max(0.0));
    let incline = Incline {
        north: slope * bent / 10.0,
        east: 0.0,
    };
    (height, incline)
}

/// A car that somebody keeps at a speed, from 5 m before the slope until it has been on it for a second.
fn drive_onto(slope: f64, speed: f64) -> (FlightDynamics<Car, 3>, f64) {
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    let states = SVector::zeros();
    let car = Car::f1tenth().unwrap();
    let north = Angle::default();
    let mut car = FlightDynamics::on_ground(car, calm(), grass(), below, north, states, Micros(0)).unwrap();
    let start = Geodetic::from_ecef(&car.state().position).unwrap();
    // It has its speed before the slope begins.
    let slope_at = |north: f64| north - 25.0;
    let mut above = 0.0;
    loop {
        let north = slope_at(north_of(&start, car.state()));
        if north > 10.0 + speed {
            break;
        }
        let (rises, incline) = hillside(slope, north);
        car.move_ground(grass().height + meters(rises), incline).unwrap();
        above = car.conditions().unwrap().ground.unwrap().height.value;
        let forward = (car.state().attitude.inverse() * car.state().velocity).si().x;
        let command = CarActuators {
            steering: Angle::default(),
            drive: Force::new::<force::newton>(40.0 * (speed - forward)),
            brake: Force::default(),
        };
        car.step(&command, STEP).unwrap();
        assert!(car.time() < seconds(60), "it doesn't get there");
    }
    (car, above)
}

/// The dampers only see how fast the wheels go into the ground, and not how fast the ground rises.
#[test]
fn a_car_rides_as_high_on_a_slope_as_on_level_ground_at_any_speed() {
    let (_, level) = drive_onto(0.0, 3.0);
    for (slope, speed) in [(0.05, 7.0), (0.2, 3.0), (0.2, 7.0), (-0.05, 3.0), (-0.2, 3.0)] {
        let (car, above) = drive_onto(slope, speed);
        assert!(
            (above - level).abs() < 1e-3,
            "{slope}, {speed} m/s: {above} m, {level} m"
        );
        let to_ned = Geodetic::from_ecef(&car.state().position)
            .unwrap()
            .ned_to_ecef()
            .inverse();
        let pitch = (to_ned * car.state().attitude).roll_pitch_heading().pitch.value;
        assert!(
            (pitch - f64::atan(slope)).abs() < 5e-3,
            "{slope}, {speed} m/s: {pitch} rad"
        );
    }
}

/// Without brakes, nothing but the slope pushes it: `g sin(slope)`.
#[test]
fn a_car_without_brakes_rolls_down_a_slope() {
    let (mut car, _) = drive_onto(0.2, 3.0);
    let start = Geodetic::from_ecef(&car.state().position).unwrap();
    let height = grass().height + meters(hillside(0.2, 10.0 + 3.0).0);
    let incline = Incline { north: 0.2, east: 0.0 };
    let (before, rolls_for) = (car.state().velocity, 1.0);
    let idle = CarActuators::default();
    for _ in 0..1_000 {
        let rises = 0.2 * north_of(&start, car.state());
        car.move_ground(height + meters(rises), incline).unwrap();
        car.step(&idle, STEP).unwrap();
    }
    let slower = before.norm().value - car.state().velocity.norm().value;
    let expected = 9.806 * f64::sin(f64::atan(0.2)) * rolls_for;
    assert!(
        (slower - expected).abs() < 0.05 * expected,
        "{slower} m/s, not {expected}"
    );
}

/// The feet of grass hold on a slope of 20 %, and not on one of 60 %, as their friction is 0.45.
#[test]
fn a_vehicle_stands_on_a_slope_as_long_as_its_feet_hold() {
    for (slope, holds) in [(0.2, true), (0.6, false)] {
        // It leans with the slope, a little above it: one that falls on a single foot turns over.
        let leans = [0.0, f64::atan(slope).to_degrees(), 0.0];
        let mut dynamics = over_grass(x500(), calm(), body(0.3, leans, [0.0; 3]));
        let start = Geodetic::from_ecef(&dynamics.state().position).unwrap();
        let mut above = 0.0;
        for _ in 0..8_000 {
            let rises = slope * north_of(&start, dynamics.state());
            let incline = Incline {
                north: slope,
                east: 0.0,
            };
            dynamics.move_ground(grass().height + meters(rises), incline).unwrap();
            above = dynamics.conditions().unwrap().ground.unwrap().height.value;
            dynamics.step(&motors_off(), STEP).unwrap();
        }
        let speed = dynamics.state().velocity.norm().value;
        assert_eq!(speed < 1e-3, holds, "{slope}: {speed} m/s");
        // As high as the same one on level ground, whose legs sink in as far. One that slides may turn over.
        assert!(!holds || (above - (0.227 - SINK)).abs() < 1e-3, "{slope}: {above} m");
        assert!(dynamics.is_on_ground());
        assert!(dynamics.take_touchdown().is_some());
    }
}

/// The ground goes on rising between two calls.
#[test]
fn the_height_of_the_ground_goes_on_with_its_incline() {
    let mut dynamics = over_grass(x500(), calm(), body(50.0, [0.0; 3], [10.0, -5.0, 0.0]));
    let incline = Incline { north: 0.1, east: 0.3 };
    dynamics.move_ground(meters(90.0), incline).unwrap();
    for _ in 0..1_000 {
        dynamics.step(&motors_off(), STEP).unwrap();
    }
    let ground = dynamics.ground_height().unwrap().unwrap().value;
    let expected = 90.0 + 0.1 * 10.0 - 0.3 * 5.0;
    assert!((ground - expected).abs() < 0.05, "{ground} m, not {expected}");
}

#[test]
fn the_ground_moves_only_to_numbers() {
    let steep = Incline {
        north: f64::INFINITY,
        east: 0.0,
    };
    let start = body(1.0, [0.0; 3], [0.0; 3]);
    let nowhere = FlightDynamics::new(x500(), calm(), start, SVector::zeros(), Micros(0));
    for (mut dynamics, ground) in [(over_grass(x500(), calm(), start), Some(grass())), (nowhere, None)] {
        for (height, incline) in [(meters(f64::NAN), Incline::LEVEL), (meters(1.0), steep)] {
            let moved = dynamics.move_ground(height, incline);
            assert!(matches!(moved, Err(NavError::NonFinite { .. })), "{moved:?}");
        }
        assert_eq!(dynamics.ground(), ground.as_ref());
    }
}

// Falling.

/// The energy of a vehicle and of the springs that it stands on, in J.
///
/// It follows on its own where each point holds on, by the rule that the docs of `strapdown_physics::ground` give.
struct Energy {
    mass: MassProperties,
    /// In m/s^2. Over a few metres, it is the same.
    gravity: f64,
    points: Vec<(ContactPoint, Option<Vec3<Ecef, Position>>)>,
}

impl Energy {
    fn new<F: Airframe<4>>(airframe: &F, start: &BodyState) -> Self {
        Self {
            mass: airframe.mass(&SVector::zeros()).unwrap(),
            gravity: gravity(&start.position).norm().value,
            points: airframe.contact_points().map(|point| (point, None)).collect(),
        }
    }

    /// The energy after a step to `state`.
    fn after_step_to(&mut self, state: &BodyState) -> f64 {
        let mass = self.mass.mass().value;
        let rate = *(state.rate - state.attitude.inverse() * earth_rate()).si();
        let moving = mass * state.velocity.si().norm_squared() / 2.0;
        let turning = rate.dot(&(self.mass.inertia_kg_m2() * rate)) / 2.0;
        let springs = self
            .points
            .iter_mut()
            .map(|(point, hold)| in_springs(state, point, hold));
        moving + turning + mass * self.gravity * height(state) + springs.sum::<f64>()
    }
}

/// The energy in the two springs of a point, in J. This moves on the place where it holds.
fn in_springs(state: &BodyState, point: &ContactPoint, hold: &mut Option<Vec3<Ecef, Position>>) -> f64 {
    let (stiffness, damping) = (point.stiffness.value, point.damping.value);
    let ned_to_ecef = Geodetic::from_ecef(&state.position).unwrap().ned_to_ecef();
    let arm = state.attitude * point.place;
    let depth = (ned_to_ecef.inverse() * arm).si().z - height(state);
    if depth <= 0.0 {
        *hold = None;
        return 0.0;
    }
    let rate = state.rate - state.attitude.inverse() * earth_rate();
    let velocity = ned_to_ecef.inverse() * (state.velocity + state.attitude * rate.cross(point.place));
    let push = (stiffness * depth + damping * velocity.si().z).max(0.0);

    let place = state.position + arm;
    let from_hold = ned_to_ecef.inverse() * (place - hold.unwrap_or(place));
    let mut stretch = Vector3::new(from_hold.si().x, from_hold.si().y, 0.0);
    let longest = FRICTION * push / stiffness;
    if stretch.norm() > longest {
        stretch *= longest / stretch.norm();
    }
    *hold = Some(place - ned_to_ecef * Vec3::<Ned, Position>::from_si(stretch));
    stiffness * (depth * depth + stretch.norm_squared()) / 2.0
}

/// Lets a vehicle fall for 10 s, by when it has come to rest. No step adds energy.
///
/// The position is rounded to 1 nm along each axis, which is worth 0.1 uJ for the 11 kg of the Aerosonde. The gravity
/// gets stronger by 3e-6 of itself per metre, which this leaves out: with 2 kg that fall by 50 mm in a step, 1 m up,
/// that is worth 0.3 uJ.
fn check_that_it_comes_to_rest<F: Airframe<4>>(airframe: F, actuators: &F::Actuators, start: BodyState) {
    let mut energy = Energy::new(&airframe, &start);
    let mut dynamics = over_grass(airframe, calm(), start);
    let mut before = energy.after_step_to(&start);
    while dynamics.time() < Micros(10_000_000) {
        dynamics.step(actuators, STEP).unwrap();
        let now = energy.after_step_to(dynamics.state());
        let time = dynamics.time();
        assert!(now - before < 1e-6, "{} J more at {time:?}, with {now} J", now - before);
        before = now;
    }
    let speed = dynamics.state().velocity.norm();
    assert!(
        speed < Velocity::new::<velocity::micrometer_per_second>(1.0),
        "{speed:?}"
    );
}

#[test]
fn an_x500_that_falls_from_1_m_comes_to_rest() {
    for attitude in [[0.0, 0.0, 0.0], [30.0, 20.0, 40.0], [170.0, 0.0, 40.0]] {
        check_that_it_comes_to_rest(x500(), &motors_off(), body(1.227, attitude, [0.0; 3]));
    }
}

#[test]
fn an_aerosonde_that_falls_from_1_m_comes_to_rest() {
    for attitude in [[0.0, 0.0, 0.0], [30.0, 20.0, 40.0], [175.0, 0.0, 40.0]] {
        let start = body(1.12, attitude, [0.0; 3]);
        check_that_it_comes_to_rest(aerosonde(), &FixedWingActuators::default(), start);
    }
}

#[test]
fn a_vehicle_that_starts_below_the_ground_comes_out_of_it() {
    check_that_it_comes_to_rest(x500(), &motors_off(), body(0.0, [10.0, 0.0, 40.0], [0.0; 3]));
    check_that_it_comes_to_rest(
        aerosonde(),
        &FixedWingActuators::default(),
        body(0.0, [10.0, 0.0, 40.0], [0.0; 3]),
    );
}

#[test]
fn a_vehicle_that_hits_the_ground_at_50_m_per_s_comes_to_rest() {
    for velocity in [[0.0, 0.0, 50.0], [40.0, 0.0, 30.0]] {
        check_that_it_comes_to_rest(x500(), &motors_off(), body(1.0, [5.0, 0.0, 0.0], velocity));
        let start = body(1.0, [5.0, 0.0, 0.0], velocity);
        check_that_it_comes_to_rest(aerosonde(), &FixedWingActuators::default(), start);
    }
}

/// How much of its speed `airframe` keeps when it hits the ground. There is no gravity, so that nothing but the ground
/// changes the speed.
fn left_after_a_bounce<F: Airframe<4>>(airframe: F, actuators: &F::Actuators, start: BodyState) -> f64 {
    let nowhere = Environment {
        earth: Earth {
            gravity: |_| Vec3::zeros(),
            ..Earth::wgs84()
        },
        ..calm()
    };
    let mut dynamics = over_grass(airframe, nowhere, start);
    pass(&mut dynamics, actuators, STEP, seconds(1));
    assert!(height(dynamics.state()) > height(&start), "it isn't back up");
    (dynamics.state().velocity.norm() / start.velocity.norm()).value
}

#[test]
fn a_level_bounce_leaves_30_percent_of_the_speed() {
    for speed in [0.1, 1.0, 10.0] {
        let start = body(0.23, [0.0; 3], [0.0, 0.0, speed]);
        let left = left_after_a_bounce(x500(), &motors_off(), start);
        assert!((left - BOUNCE).abs() < 1e-2, "{left} of {speed} m/s");
    }
}

/// Lets `airframe` fall on each of its points in turn, with the centre of mass straight above it. This leaves out a
/// point if another one would then be lower.
///
/// The spring was made for the mass `load`, and now has the whole `mass` on it. That makes its damping the part
/// `z = sqrt(load / mass) / 2` of the critical one. The ground stops pushing when `exp(-2 z acos(z) / sqrt(1 - z^2))`
/// of the speed is left.
fn check_bounces_on_one_point<F: Airframe<4> + Copy>(airframe: F, actuators: &F::Actuators) {
    let lowest = |point: &ContactPoint| {
        let down = point.place.si().normalize();
        let mut depths = airframe.contact_points().map(|other| other.place.si().dot(&down));
        depths.all(|depth| depth < point.place.norm().value + 1e-9)
    };
    for point in airframe.contact_points().filter(lowest) {
        let place = *point.place.si();
        let mut start = body(place.norm() + 0.001, [0.0; 3], [0.0, 0.0, 0.1]);
        let to_ned = UnitQuaternion::rotation_between(&place, &Vector3::z()).unwrap();
        let ned_to_ecef = Geodetic::from_ecef(&start.position).unwrap().ned_to_ecef();
        start.attitude = ned_to_ecef * Rot::from_raw(to_ned);
        start.rate = start.attitude.inverse() * earth_rate();

        let load = point.damping.value.powi(2) / point.stiffness.value;
        let z = (load / airframe.mass(&SVector::zeros()).unwrap().mass().value).sqrt() / 2.0;
        let expected = (-2.0 * z * z.acos() / (1.0 - z * z).sqrt()).exp();
        let left = left_after_a_bounce(airframe, actuators, start);
        assert!((left - expected).abs() < 1e-2, "{left} and not {expected} at {place:?}");
        assert!(left < 2.0 / 3.0, "{left}");
    }
}

#[test]
fn a_bounce_on_one_point_leaves_up_to_two_thirds_of_the_speed() {
    check_bounces_on_one_point(x500(), &motors_off());
    check_bounces_on_one_point(aerosonde(), &FixedWingActuators::default());
}

// Sliding.

/// The plate at rest on the grass.
fn plate_at_rest() -> BodyState {
    body(-SINK, [0.0; 3], [0.0; 3])
}

fn plate(start: BodyState, ground: Ground) -> FlightDynamics<Plate, 1> {
    FlightDynamics::new(Plate::new(), calm(), start, SVector::zeros(), Micros(0))
        .with_ground(ground)
        .unwrap()
}

/// A push of `share` of what the friction can hold.
fn push(share: f64) -> Force {
    let weight = 2.0 * gravity(&plate_at_rest().position).norm().value;
    Force::new::<force::newton>(share * FRICTION * weight)
}

/// How far a body is to the north of where the plate started, in m, and how fast it goes there, in m/s.
fn northward(state: &BodyState) -> (f64, f64) {
    let start = plate_at_rest();
    let to_ned = Geodetic::from_ecef(&start.position).unwrap().ned_to_ecef().inverse();
    let offset = to_ned * (state.position - start.position);
    (offset.si().x, (to_ned * state.velocity).si().x)
}

/// The springs along the ground are as stiff as those that carry the weight. So a push gives way by its share of the
/// weight times [`SINK`].
#[test]
fn a_push_below_the_friction_moves_a_vehicle_only_as_far_as_its_springs_give() {
    for share in [0.5, 0.99] {
        let mut dynamics = plate(plate_at_rest(), grass());
        pass(&mut dynamics, &push(share), STEP, seconds(5));
        let (gave, _) = northward(dynamics.state());
        let expected = share * FRICTION * SINK;
        assert!((gave - expected).abs() < 1e-3 * expected, "{gave} m and not {expected}");
        pass(&mut dynamics, &push(share), STEP, seconds(60));
        let (later, _) = northward(dynamics.state());
        assert!((later - gave).abs() < 1e-8, "it creeps by {} m", later - gave);
    }
}

#[test]
fn a_push_above_the_friction_makes_a_vehicle_slide() {
    for share in [1.01, 1.5] {
        let mut dynamics = plate(plate_at_rest(), grass());
        pass(&mut dynamics, &push(share), STEP, seconds(5));
        let (_, before) = northward(dynamics.state());
        pass(&mut dynamics, &push(share), STEP, seconds(5));
        let (_, after) = northward(dynamics.state());
        let expected = (share - 1.0) * FRICTION * gravity(&dynamics.state().position).norm().value;
        let found = (after - before) / 5.0;
        assert!(
            (found / expected - 1.0).abs() < 1e-3,
            "{found} m/s^2 and not {expected}"
        );
    }
}

/// The Aerosonde touches down level at 20 m/s and slides until it stops.
///
/// Friction alone would stop it after `v^2 / (2 friction g)`, which are 45.3 m. Two things make that shorter:
///
/// - The air brakes with a drag of `D`, and carries a part `L` of the weight. Both go with the square of the speed, so
///   the aircraft slows down with `friction g + (D - friction L) / m`, and comes 2.6 m less far.
/// - Until the vehicle no longer sinks, the ground pushes harder than the weight. That takes up the sink rate and
///   gives back 30 % of it, so the friction takes up to `1.3 friction` times the sink rate off the speed: 0.18 m/s,
///   and 0.7 m.
///
/// The springs along the ground stretch by 2 mm at the end.
#[test]
fn an_aircraft_that_touches_down_at_20_m_per_s_stops_where_friction_says() {
    let (speed, sink_rate) = (20.0, 0.3);
    let start = body(0.12, [0.0; 3], [speed, 0.0, sink_rate]);
    let gliding = FixedWingActuators::default();

    let through_air = AirRelative {
        velocity: Vec3::forward_right_down::<velocity::meter_per_second>(speed, 0.0, 0.0),
        air: standard_atmosphere(grass().height).unwrap(),
    };
    let from_air = aerosonde().loads(&SVector::zeros(), &moving_through(through_air)).force;
    let (drag, lift) = (-from_air.si().x, -from_air.si().z);
    let from_friction = FRICTION * gravity(&start.position).norm().value;
    // In m/s^2 for each (m/s)^2.
    let brake = (drag - FRICTION * lift) / aerosonde().mass(&SVector::zeros()).unwrap().mass().value / (speed * speed);
    let distance = |speed: f64| (brake * speed * speed / from_friction).ln_1p() / (2.0 * brake);

    let mut dynamics = over_grass(aerosonde(), calm(), start);
    pass(&mut dynamics, &gliding, STEP, seconds(10));
    assert!(dynamics.state().velocity.norm().value < 1e-6);
    let stopped = (dynamics.state().position - start.position).norm().value;
    let longest = distance(speed) + 0.002;
    let shortest = distance(speed - (1.0 + BOUNCE) * FRICTION * sink_rate) - 0.002;
    assert!(
        (shortest..longest).contains(&stopped),
        "{stopped} m, not {shortest} to {longest}"
    );
    assert!((42.0..43.0).contains(&longest), "{longest} m");
}

// Steps.

/// How far apart two bodies are, in m.
fn apart(one: &BodyState, other: &BodyState) -> f64 {
    (one.position - other.position).norm().value
}

/// Checks that a landing with steps of 1 ms ends near those with shorter steps.
///
/// Contact begins somewhere within a step, and the damper then pushes at once. A step can't tell when that was, so it
/// catches the vehicle up to one step's fall too low, and bounces can make the difference larger. How much larger
/// depends on the landing, so the limit isn't calculated but measured. In 300 random landings of each vehicle, up to
/// 10 degrees askew and at 0.3 to 1.5 m/s, steps of 1 ms and of 0.1 ms ended up to 3.5 mm apart in 99 of 100. The limit
/// is twice as much.
fn check_steps<F: Airframe<4> + Copy>(airframe: F, actuators: &F::Actuators, start: BodyState) {
    let land = |step| {
        let mut dynamics = over_grass(airframe, calm(), start);
        pass(&mut dynamics, actuators, Micros(step), seconds(8));
        // It is at rest: a step doesn't move it by half the 0.93 nm to which each axis of its position is rounded.
        let moves = dynamics.state().velocity.norm().value * Micros(step).as_seconds();
        assert!(moves < 0.81e-9, "{moves} m in a step");
        *dynamics.state()
    };
    let with_default = land(1_000);
    for step in [500, 250] {
        let off = apart(&with_default, &land(step));
        assert!(off < 0.007, "{step} us: {off} m");
    }
}

#[test]
fn an_x500_lands_in_the_same_place_with_shorter_steps() {
    for (roll, pitch, sink_rate) in [(5.0, 3.0, 1.0), (-9.0, 2.0, 0.4), (3.0, -7.0, 1.5), (-1.0, -4.0, 0.7)] {
        let start = body(0.3, [roll, pitch, 40.0], [0.5, 0.0, sink_rate]);
        check_steps(x500(), &motors_off(), start);
    }
}

#[test]
fn an_aerosonde_lands_in_the_same_place_with_shorter_steps() {
    for (roll, pitch, sink_rate) in [(0.0, 5.0, 1.5), (-9.0, 2.0, 0.4), (3.0, -4.0, 1.0), (7.0, 4.0, 0.7)] {
        let start = body(0.35, [roll, pitch, 0.0], [20.0, 0.0, sink_rate]);
        check_steps(aerosonde(), &FixedWingActuators::default(), start);
    }
}

/// The fastest motion of a vehicle on its springs is that of the x500 as it rocks on its feet: a disturbance dies out
/// with up to 250 per second. The method is stable for steps of up to 2.8 of those times, 11 ms.
#[test]
fn the_contact_is_not_too_stiff_for_steps_that_are_eight_times_as_long() {
    let long = Micros(8_000);
    let mut landed = over_grass(x500(), calm(), body(0.5, [5.0, 3.0, 40.0], [0.5, 0.0, 1.0]));
    pass(&mut landed, &motors_off(), long, seconds(8));
    assert!(landed.state().velocity.norm().value < 1e-6);
    let mut landed = over_grass(aerosonde(), calm(), body(0.5, [5.0, 3.0, 40.0], [10.0, 0.0, 1.0]));
    pass(&mut landed, &FixedWingActuators::default(), long, seconds(16));
    assert!(landed.state().velocity.norm().value < 1e-6);
}

// Errors.

/// Flies until `end`, and returns the events of that time.
fn fly(simulator: &mut Simulator<Multirotor, 4>, end: Micros) -> Vec<SensorEvent> {
    let mut events = Vec::new();
    while let Some(left) = end.since(simulator.time()).filter(|left| *left > Micros(0)) {
        let next = simulator.time().0.checked_add(left.0.min(STEP.0)).unwrap();
        simulator.advance(Micros(next)).unwrap();
        events.extend(std::iter::from_fn(|| simulator.next().unwrap()));
    }
    events
}

/// The x500 lands with some speed to the side. In the middle of its slide, a command isn't a number.
#[test]
fn a_slide_goes_on_after_an_error_as_if_there_had_been_none() {
    let start = body(0.25, [0.0; 3], [2.0, 1.0, 0.5]);
    let sensors = SensorSuite::new(SensorErrors::new(ImuErrors::bmi088()), Seed::single(1)).unwrap();
    let dynamics = over_grass(x500(), windy(5.0), start);
    let mut spared = Simulator::new(dynamics, sensors, motors_off(), SimulatorConfig::default()).unwrap();
    fly(&mut spared, Micros(202_000));
    let speed = spared.state().velocity.norm().value;
    assert!((0.5..2.0).contains(&speed), "{speed} m/s");
    let mut failed = spared.clone();

    let not_a_number = AngularVelocity::new::<angular_velocity::radian_per_second>(f64::NAN);
    failed.command(&[not_a_number; 4]).unwrap();
    let error = NavError::NonFinite {
        what: "state of the simulated body",
    };
    assert_eq!(failed.advance(Micros(300_000)), Err(error));
    failed.command(&motors_off()).unwrap();

    let events = [&mut spared, &mut failed].map(|simulator| fly(simulator, Micros(2_202_000)));
    assert_eq!(events[0].len(), 500);
    assert_eq!(events[0], events[1]);
    // This has every digit, and where the feet hold on.
    assert_eq!(format!("{failed:?}"), format!("{spared:?}"));
}

// What is refused.

/// The error of a [`Plate`] with these points on this ground.
fn refused(points: Vec<ContactPoint>, ground: Ground) -> NavError {
    let start = body(0.0, [0.0; 3], [0.0; 3]);
    FlightDynamics::new(Plate::with_points(points), calm(), start, SVector::zeros(), Micros(0))
        .with_ground(ground)
        .map(|_| ())
        .unwrap_err()
}

#[test]
fn numbers_of_the_ground_that_make_no_sense_are_named() {
    let friction = |friction| refused(Vec::new(), Ground { friction, ..grass() });
    assert_eq!(
        friction(-0.1),
        NavError::Invalid {
            what: "ground friction"
        }
    );
    assert_eq!(
        friction(f64::NAN),
        NavError::NonFinite {
            what: "ground friction"
        }
    );
    let nowhere = Ground::grass(meters(f64::NAN));
    assert_eq!(
        refused(Vec::new(), nowhere),
        NavError::NonFinite { what: "ground height" }
    );
}

#[test]
fn contact_points_that_make_no_sense_are_named() {
    let good = Plate::new().points[0];
    let stiffness = |number| {
        let stiffness = SurfaceTension::new::<surface_tension::newton_per_meter>(number);
        refused(vec![good, ContactPoint { stiffness, ..good }], grass())
    };
    let damping = |number| {
        let damping = MassRate::new::<mass_rate::kilogram_per_second>(number);
        refused(vec![good, ContactPoint { damping, ..good }], grass())
    };
    let what = "contact point: stiffness";
    assert_eq!(stiffness(-1.0), NavError::Invalid { what });
    assert_eq!(stiffness(f64::NAN), NavError::NonFinite { what });
    let what = "contact point: damping";
    assert_eq!(damping(-1.0), NavError::Invalid { what });
    assert_eq!(damping(f64::INFINITY), NavError::NonFinite { what });

    let place = Vec3::forward_right_down::<length::meter>(0.0, f64::NAN, 0.0);
    let what = "contact point: place";
    assert_eq!(
        refused(vec![ContactPoint { place, ..good }], grass()),
        NavError::NonFinite { what }
    );
    // One without a mass on it, or that doesn't sink in, has no stiffness.
    let massless = ContactPoint::new(good.place, Mass::new::<mass::kilogram>(-1.0), meters(SINK));
    let rigid = ContactPoint::new(good.place, Mass::new::<mass::kilogram>(1.0), meters(0.0));
    let what = "contact point: stiffness";
    assert_eq!(refused(vec![massless], grass()), NavError::Invalid { what });
    assert_eq!(refused(vec![rigid], grass()), NavError::NonFinite { what });

    let what = "contact points: more than 8";
    assert_eq!(refused(vec![good; 9], grass()), NavError::Invalid { what });
}

/// Without friction or stiffness, there is nothing to divide by.
#[test]
fn ground_without_friction_and_points_without_stiffness_are_no_error() {
    let no_push = Force::default();
    let smooth = Ground {
        friction: 0.0,
        ..grass()
    };
    let mut sliding = plate(body(0.1, [0.0; 3], [1.0, 0.0, 0.0]), smooth);
    pass(&mut sliding, &no_push, STEP, seconds(5));
    let speed = sliding.state().velocity.norm().value;
    assert!((speed - 1.0).abs() < 1e-3, "{speed} m/s");

    let mut limp = Plate::new();
    for point in &mut limp.points {
        point.stiffness = SurfaceTension::default();
    }
    let start = body(0.0, [0.0; 3], [0.0; 3]);
    // The dampers alone let it sink at a constant speed.
    let expected = 2.0 * gravity(&start.position).norm().value / (4.0 * limp.points[0].damping.value);
    let mut sinking = FlightDynamics::new(limp, calm(), start, SVector::zeros(), Micros(0))
        .with_ground(grass())
        .unwrap();
    pass(&mut sinking, &no_push, STEP, seconds(5));
    let speed = sinking.state().velocity.norm().value;
    assert!((speed - expected).abs() < 1e-3, "{speed} m/s and not {expected}");
}
