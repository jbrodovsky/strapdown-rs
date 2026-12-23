//! A vehicle that starts on the ground lies still from the first step on, and the simulator says when it touches.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::{Matrix3, SVector};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Mass, SurfaceTension};
use strapdown::uom::si::{angle, angular_velocity, length, mass, velocity};
use strapdown::{
    AngularRate, Body, Geodetic, LatitudeLongitude, Micros, NavError, Plant, RollPitchHeading, Rot, SensorSource, Vec3,
    earth_rate, gravity,
};
use strapdown_physics::{
    Aerosonde, AirRelative, Airframe, BodyState, ContactPoint, Earth, Environment, FixedWingActuators, FlightDynamics,
    Ground, ImuErrors, Launcher, Loads, MassProperties, Multirotor, SensorErrors, SensorSuite, Simulator,
    SimulatorConfig, Touchdown, Wind,
};

const STEP: Micros = Micros(1_000);

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// Grass, 100 m above the ellipsoid.
fn grass() -> Ground {
    Ground::grass(meters(100.0))
}

fn somewhere() -> LatitudeLongitude {
    LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    }
}

fn calm() -> Environment {
    Environment {
        earth: Earth::wgs84(),
        wind: Wind::Calm,
        magnetic_field: Vec3::zeros(),
    }
}

fn x500() -> Multirotor {
    Multirotor::x500().unwrap()
}

fn aerosonde() -> Aerosonde {
    Aerosonde::new().unwrap()
}

fn rotors_at(speed: f64) -> [AngularVelocity; 4] {
    [AngularVelocity::new::<angular_velocity::radian_per_second>(speed); 4]
}

/// `airframe` on the grass, with a heading of 40 degrees and with its motors off.
fn on_grass<F: Airframe<4>>(airframe: F) -> FlightDynamics<F, 4> {
    let still = SVector::zeros();
    FlightDynamics::on_ground(airframe, calm(), grass(), somewhere(), degrees(40.0), still, Micros(0)).unwrap()
}

/// How high the centre of mass is above the grass, in m, and the attitude.
fn pose(state: &BodyState) -> (f64, RollPitchHeading) {
    let place = Geodetic::from_ecef(&state.position).unwrap();
    let to_ned = place.ned_to_ecef().inverse();
    let height = (place.height() - grass().height).value;
    (height, (to_ned * state.attitude).roll_pitch_heading())
}

/// How high the lowest point of `airframe` is above the grass, in m.
fn lowest_point<F: Airframe<4>>(airframe: &F, state: &BodyState) -> f64 {
    let heights = airframe.contact_points().map(|point| {
        let place = Geodetic::from_ecef(&(state.position + state.attitude * point.place)).unwrap();
        (place.height() - grass().height).value
    });
    heights.fold(f64::INFINITY, f64::min)
}

// Starting at rest.

/// Checks a second from the first step on.
///
/// The vehicle does move, but by less than 0.1 um. Gravity isn't quite square to the ellipsoid: at 45 degrees, 1.5e-5
/// m/s^2 of it are along the ground. The springs of the x500 give 29 nm and 0.1 urad against that, and swing by up to
/// twice as much. The position is rounded, so speeds of up to 0.8 um/s don't move it at all. In the 23 ms that the
/// dampers take, that leaves it up to 18 nm off.
///
/// So the IMU's sum is off by up to 0.8 um/s for that speed, and by 3 um/s because gravity comes from 0.3 urad aside.
fn check_that_it_starts_at_rest<F: Airframe<4>>(airframe: F, actuators: &F::Actuators) {
    let mut dynamics = on_grass(airframe);
    let start = *dynamics.state();
    assert!(dynamics.is_on_ground());
    for _ in 0..1_000 {
        dynamics.step(actuators, STEP).unwrap();
        let moved = (dynamics.state().position - start.position).norm().value;
        assert!(moved < 1e-7, "{moved} m");
        let turned = (start.attitude.inverse() * dynamics.state().attitude).raw().angle();
        assert!(turned < 3e-7, "{turned} rad");
    }
    assert!(dynamics.is_on_ground());
    assert_eq!(dynamics.last_touchdown(), None);

    let sum = dynamics.take_increment().unwrap();
    let to_body = start.attitude.inverse();
    let off = (sum.velocity.si() + (to_body * gravity(&start.position)).si()).norm();
    assert!(off < 4e-6, "{off} m/s");
    let off = (sum.angle.si() - (to_body * earth_rate()).si()).norm();
    assert!(off < 3e-7, "{off} rad");
}

#[test]
fn an_x500_starts_at_rest_on_its_feet() {
    check_that_it_starts_at_rest(x500(), &rotors_at(0.0));
    let (height, attitude) = pose(on_grass(x500()).state());
    // Its feet are 227 mm down, and sink in by 5 mm.
    assert!((height - 0.222).abs() < 1e-6, "{height} m");
    assert!(attitude.roll.abs() < degrees(1e-6), "{attitude:?}");
    assert!(attitude.pitch.abs() < degrees(1e-6), "{attitude:?}");
    assert!((attitude.heading - degrees(40.0)).abs() < degrees(1e-6), "{attitude:?}");
}

/// It leans to the right, as any vehicle does that can't stand level.
#[test]
fn an_aerosonde_starts_at_rest_on_its_belly_and_a_wing_tip() {
    check_that_it_starts_at_rest(aerosonde(), &FixedWingActuators::default());

    // One that is let go just above the grass falls into the same pose, but for what the friction holds.
    let (height, attitude) = pose(on_grass(aerosonde()).state());
    let mut start = *on_grass(aerosonde()).state();
    let place = Geodetic::new(somewhere(), grass().height + meters(0.13)).unwrap();
    let banked = RollPitchHeading {
        roll: degrees(2.0),
        heading: degrees(40.0),
        ..RollPitchHeading::default()
    };
    start.position = place.to_ecef();
    start.attitude = place.ned_to_ecef() * Rot::from_roll_pitch_heading(banked);
    let mut fallen = FlightDynamics::new(aerosonde(), calm(), start, SVector::zeros(), Micros(0))
        .with_ground(grass())
        .unwrap();
    for _ in 0..10_000 {
        fallen.step(&FixedWingActuators::default(), STEP).unwrap();
    }
    let (fallen_height, fallen_attitude) = pose(fallen.state());
    assert!((height - fallen_height).abs() < 0.001, "{height} m, {fallen_height} m");
    let apart = (attitude.roll - fallen_attitude.roll).abs() + (attitude.pitch - fallen_attitude.pitch).abs();
    assert!(apart < degrees(0.2), "{attitude:?}, {fallen_attitude:?}");
    assert!((attitude.roll - degrees(8.5)).abs() < degrees(0.2), "{attitude:?}");
    assert!((attitude.heading - degrees(40.0)).abs() < degrees(1e-6), "{attitude:?}");
}

/// The feet of a vehicle that is set down by hand hold on from the start too.
#[test]
fn ground_that_is_put_under_a_vehicle_holds_it_at_once() {
    let start = *on_grass(x500()).state();
    let dynamics = FlightDynamics::new(x500(), calm(), start, SVector::zeros(), Micros(0));
    assert!(!dynamics.is_on_ground());
    assert!(dynamics.with_ground(grass()).unwrap().is_on_ground());
}

/// The rail carries it, even if its belly is below the grass.
#[test]
fn an_aircraft_on_a_launcher_is_not_on_the_ground() {
    let launcher = Launcher {
        place: Geodetic::new(somewhere(), grass().height).unwrap(),
        elevation: degrees(10.0),
        course: degrees(0.0),
        length: meters(3.0),
        speed: strapdown::uom::si::f64::Velocity::new::<velocity::meter_per_second>(20.0),
    };
    let idle = FixedWingActuators::default();
    let mut waiting = FlightDynamics::on_launcher(aerosonde(), calm(), launcher, SVector::zeros(), Micros(0))
        .unwrap()
        .with_ground(grass())
        .unwrap();
    assert!(!waiting.is_on_ground());
    waiting.step(&idle, STEP).unwrap();
    assert!(!waiting.is_on_ground());
}

// Touching.

/// It jumps: full thrust for 0.2 s, and then the motors stop. It comes down, and bounces.
fn jump(time: Micros) -> [AngularVelocity; 4] {
    rotors_at(if time < Micros(200_000) { 1_000.0 } else { 0.0 })
}

/// The touchdowns of a jump, taken after every step, and how the vehicle was before each step that ended one.
fn touchdowns_of_a_jump() -> Vec<Touchdown> {
    let mut dynamics = on_grass(x500());
    let mut touchdowns = Vec::new();
    while dynamics.time() < Micros(3_000_000) {
        let before = Touchdown {
            time: dynamics.time(),
            state: *dynamics.state(),
        };
        let was_on_ground = dynamics.is_on_ground();
        dynamics.step(&jump(before.time), STEP).unwrap();

        let touches = lowest_point(&x500(), dynamics.state()) < 0.0;
        assert_eq!(dynamics.is_on_ground(), touches, "{:?}", dynamics.time());
        if !was_on_ground && touches {
            assert_eq!(dynamics.last_touchdown(), Some(&before));
            touchdowns.push(before);
        }
        assert_eq!(dynamics.last_touchdown(), touchdowns.last());
    }
    touchdowns
}

#[test]
fn every_touchdown_is_noted_with_the_last_state_in_the_air() {
    let touchdowns = touchdowns_of_a_jump();
    assert!((2..10).contains(&touchdowns.len()), "{touchdowns:?}");
    let mut sink_rates = Vec::new();
    for Touchdown { time, state } in &touchdowns {
        let to_ned = Geodetic::from_ecef(&state.position).unwrap().ned_to_ecef().inverse();
        let sink_rate = (to_ned * state.velocity).si().z;
        let left = lowest_point(&x500(), state);
        assert!(
            (0.0..=sink_rate * 0.001 + 1e-5).contains(&left),
            "{left} m left at {time:?}"
        );
        sink_rates.push(sink_rate);
    }
    // The first is the hardest.
    assert!(sink_rates.is_sorted_by(|one, next| one > next), "{sink_rates:?}");
    assert!(sink_rates[0] > 1.0, "{sink_rates:?}");
}

/// The simulator takes four steps at a time here.
#[test]
fn the_simulator_reports_the_same_touchdowns() {
    let sensors = SensorSuite::new(SensorErrors::new(ImuErrors::perfect()), 1).unwrap();
    let config = SimulatorConfig::default();
    let mut simulator = Simulator::new(on_grass(x500()), sensors, rotors_at(0.0), config).unwrap();
    assert!(simulator.is_on_ground());
    assert_eq!(simulator.last_touchdown(), None);

    let mut touchdowns = Vec::new();
    let mut was_in_the_air = false;
    while simulator.time() < Micros(3_000_000) {
        simulator.command(&jump(simulator.time())).unwrap();
        let next = simulator.time().0.checked_add(4_000).unwrap();
        simulator.advance(Micros(next)).unwrap();
        while simulator.next().unwrap().is_some() {}
        was_in_the_air |= !simulator.is_on_ground();
        let last = simulator.last_touchdown().copied();
        if last != touchdowns.last().copied() {
            touchdowns.extend(last);
        }
    }
    assert!(was_in_the_air);
    assert_eq!(touchdowns, touchdowns_of_a_jump());
}

// What is refused.

/// A box of 1 kg with these points.
struct Box(MassProperties, Vec<ContactPoint>);

impl Airframe<0> for Box {
    type Actuators = ();

    fn mass(&self) -> &MassProperties {
        &self.0
    }

    fn lag_rate(&self, _: &SVector<f64, 0>, (): &()) -> SVector<f64, 0> {
        SVector::zeros()
    }

    fn loads(&self, _: &Vec3<Body, AngularRate>, _: &SVector<f64, 0>, _: &AirRelative) -> Loads {
        Loads {
            force: Vec3::zeros(),
            torque: Vec3::zeros(),
        }
    }

    fn contact_points(&self) -> impl Iterator<Item = ContactPoint> {
        self.1.iter().copied()
    }
}

/// A [`Box`] with a heading in degrees.
fn boxed(points: Vec<ContactPoint>, ground: Ground, heading: f64) -> Result<FlightDynamics<Box, 0>, NavError> {
    let mass = MassProperties::new(Mass::new::<mass::kilogram>(1.0), Matrix3::identity() * 0.01).unwrap();
    let airframe = Box(mass, points);
    FlightDynamics::on_ground(
        airframe,
        calm(),
        ground,
        somewhere(),
        degrees(heading),
        SVector::zeros(),
        Micros(0),
    )
}

#[test]
fn a_vehicle_that_cannot_stand_is_refused_by_name() {
    let refused = |points, ground, heading| boxed(points, ground, heading).map(|_| ()).unwrap_err();
    let place = Vec3::forward_right_down::<length::meter>(0.0, 0.0, 0.1);
    let foot = ContactPoint::new(place, Mass::new::<mass::kilogram>(1.0), meters(0.005));
    let nothing = NavError::Invalid {
        what: "contact points: none that carries the vehicle",
    };
    assert_eq!(refused(vec![], grass(), 0.0), nothing);
    let limp = ContactPoint {
        stiffness: SurfaceTension::default(),
        ..foot
    };
    assert_eq!(refused(vec![limp], grass(), 0.0), nothing);

    assert_eq!(
        refused(vec![foot], grass(), f64::NAN),
        NavError::NonFinite { what: "heading" }
    );
    let nowhere = Ground::grass(meters(f64::NAN));
    assert_eq!(
        refused(vec![foot], nowhere, 0.0),
        NavError::NonFinite { what: "ground height" }
    );
}

/// It falls over, and hangs from its foot. That is where it is at rest, since only its points touch the ground.
#[test]
fn a_box_on_one_foot_hangs_from_it() {
    let place = Vec3::forward_right_down::<length::meter>(0.0, 0.0, 0.1);
    let foot = ContactPoint::new(place, Mass::new::<mass::kilogram>(1.0), meters(0.005));
    let (height, _) = pose(boxed(vec![foot], grass(), 0.0).unwrap().state());
    assert!((height + 0.105).abs() < 1e-6, "{height} m");
}
