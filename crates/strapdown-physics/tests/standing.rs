//! A vehicle that starts on the ground lies still from the first step on, and the simulator says when it touches.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::{Matrix3, SVector};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Mass, SurfaceTension};
use strapdown::uom::si::{angle, angular_velocity, length, mass, velocity};
use strapdown::{
    Geodetic, LatitudeLongitude, Micros, NavError, Plant, RollPitchHeading, Rot, SensorSource, Vec3, earth_rate,
    gravity,
};
use strapdown_physics::{
    Aerosonde, Airframe, BodyState, Conditions, ContactPoint, Earth, Environment, FixedWingActuators, FlightDynamics,
    Ground, ImuErrors, Launcher, Loads, MassProperties, Multirotor, Seed, SensorErrors, SensorSuite, Simulator,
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
    assert_eq!(dynamics.take_touchdown(), None);

    let sum = dynamics.take_increment().unwrap();
    let to_body = start.attitude.inverse();
    let off = (sum.velocity.si() + (to_body * gravity(&start.position)).si()).norm();
    assert!(off < 4e-6, "{off} m/s");
    let off = (sum.angle.si() - (to_body * earth_rate()).si()).norm();
    assert!(off < 3e-7, "{off} rad");
}

/// Lets a vehicle go at this height, in m, with a bank of 2 degrees to the right. After 10 s it lies as one that starts
/// on the ground does, but for what the friction holds. Returns the attitude of the one that starts there.
fn check_that_it_falls_into_the_same_pose<F: Airframe<4>>(
    airframe: impl Fn() -> F,
    actuators: &F::Actuators,
    height: f64,
) -> RollPitchHeading {
    let mut start = *on_grass(airframe()).state();
    let (resting_height, resting) = pose(&start);
    let place = Geodetic::new(somewhere(), grass().height + meters(height)).unwrap();
    let banked = RollPitchHeading {
        roll: degrees(2.0),
        heading: degrees(40.0),
        ..RollPitchHeading::default()
    };
    start.position = place.to_ecef();
    start.attitude = place.ned_to_ecef() * Rot::from_roll_pitch_heading(banked);
    let mut fallen = FlightDynamics::new(airframe(), calm(), start, SVector::zeros(), Micros(0))
        .with_ground(grass())
        .unwrap();
    for _ in 0..10_000 {
        fallen.step(actuators, STEP).unwrap();
    }
    let (fallen_height, fallen) = pose(fallen.state());
    assert!(
        (resting_height - fallen_height).abs() < 0.001,
        "{resting_height} m, {fallen_height} m"
    );
    let apart = (resting.roll - fallen.roll).abs() + (resting.pitch - fallen.pitch).abs();
    assert!(apart < degrees(0.2), "{resting:?}, {fallen:?}");
    resting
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

/// It leans to the right, and not to the left.
#[test]
fn an_aerosonde_starts_at_rest_on_its_belly_and_a_wing_tip() {
    check_that_it_starts_at_rest(aerosonde(), &FixedWingActuators::default());

    let attitude = check_that_it_falls_into_the_same_pose(aerosonde, &FixedWingActuators::default(), 0.13);
    assert!((attitude.roll - degrees(8.5)).abs() < degrees(0.2), "{attitude:?}");
    assert!((attitude.heading - degrees(40.0)).abs() < degrees(1e-6), "{attitude:?}");
}

/// An x500 with its centre of mass 90 mm behind the middle of its feet, which is 35 mm in front of the rear ones.
struct TailHeavy(Multirotor);

impl Airframe<4> for TailHeavy {
    type Actuators = [AngularVelocity; 4];

    fn mass(&self, states: &SVector<f64, 4>) -> Result<MassProperties, NavError> {
        self.0.mass(states)
    }

    fn state_rate(
        &self,
        lag: &SVector<f64, 4>,
        actuators: &Self::Actuators,
        conditions: &Conditions,
    ) -> SVector<f64, 4> {
        self.0.state_rate(lag, actuators, conditions)
    }

    fn loads(&self, lag: &SVector<f64, 4>, conditions: &Conditions) -> Loads {
        self.0.loads(lag, conditions)
    }

    fn contact_points(&self) -> impl Iterator<Item = ContactPoint> {
        let forward = Vec3::forward_right_down::<length::meter>(0.090, 0.0, 0.0);
        self.0.contact_points().map(move |point| ContactPoint {
            place: point.place + forward,
            ..point
        })
    }
}

/// It stands, although it is not far from tipping over backwards.
#[test]
fn a_vehicle_with_its_weight_far_back_can_stand() {
    let airframe = || TailHeavy(x500());
    let attitude = check_that_it_falls_into_the_same_pose(airframe, &rotors_at(0.0), 0.235);
    // Its nose is up, because the rear feet carry most of the weight and sink in further.
    assert!((attitude.pitch - degrees(1.8)).abs() < degrees(0.1), "{attitude:?}");
    assert!(attitude.roll.abs() < degrees(1e-6), "{attitude:?}");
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

/// After this time, a vehicle that has jumped lies still again.
const JUMP: Micros = Micros(3_000_000);

/// Jumps from the ground, and waits until the vehicle lies still again.
fn jump_once(dynamics: &mut FlightDynamics<Multirotor, 4>) {
    for time in (0..JUMP.0).step_by(1_000) {
        dynamics.step(&jump(Micros(time)), STEP).unwrap();
    }
}

/// The touchdowns of a jump, taken after every step. Each is how the vehicle was before the step that ended it.
fn touchdowns_of_a_jump() -> Vec<Touchdown> {
    let mut dynamics = on_grass(x500());
    let mut touchdowns = Vec::new();
    while dynamics.time() < JUMP {
        let before = Touchdown {
            time: dynamics.time(),
            state: *dynamics.state(),
        };
        let was_on_ground = dynamics.is_on_ground();
        dynamics.step(&jump(before.time), STEP).unwrap();

        let touches = lowest_point(&x500(), dynamics.state()) < 0.0;
        assert_eq!(dynamics.is_on_ground(), touches, "{:?}", dynamics.time());
        let touchdown = (!was_on_ground && touches).then_some(before);
        assert_eq!(dynamics.take_touchdown(), touchdown);
        touchdowns.extend(touchdown);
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

/// The bounces after it are softer, and would hide a hard landing.
#[test]
fn a_landing_is_judged_by_its_first_touch() {
    let mut dynamics = on_grass(x500());
    jump_once(&mut dynamics);
    let first = touchdowns_of_a_jump()[0];
    assert_eq!(dynamics.take_touchdown(), Some(first));
    assert_eq!(dynamics.take_touchdown(), None);
}

/// A vehicle that hops at take-off has touched down before it lands. Taking that away when the landing begins leaves
/// the first touch of the landing.
#[test]
fn a_hop_at_take_off_is_not_taken_for_the_landing() {
    let mut dynamics = on_grass(x500());
    jump_once(&mut dynamics);
    let landing_begins = dynamics.time();
    let hop = dynamics.take_touchdown().unwrap();
    assert!(hop.time < landing_begins);
    jump_once(&mut dynamics);
    let landing = dynamics.take_touchdown().unwrap();
    // Both jumps are the same, but for how still the vehicle stood before.
    let first = landing_begins.0 + touchdowns_of_a_jump()[0].time.0;
    assert!(
        landing.time.0.abs_diff(first) <= STEP.0,
        "{:?}, not {first} us",
        landing.time
    );
}

/// Neither the one that waits to be taken, nor the one that the step would have found.
#[test]
fn a_step_that_fails_leaves_the_touchdown_as_it_was() {
    let mut dynamics = on_grass(x500());
    let not_a_number = rotors_at(f64::NAN);
    let [first, second] = touchdowns_of_a_jump()[..2] else {
        panic!("it bounces")
    };
    while dynamics.time() < first.time {
        dynamics.step(&jump(dynamics.time()), STEP).unwrap();
    }
    dynamics.step(&not_a_number, STEP).unwrap_err();
    assert_eq!(dynamics.clone().take_touchdown(), None);
    while dynamics.time() < second.time {
        dynamics.step(&jump(dynamics.time()), STEP).unwrap();
    }
    dynamics.step(&not_a_number, STEP).unwrap_err();
    assert_eq!(dynamics.take_touchdown(), Some(first));
    dynamics.step(&not_a_number, STEP).unwrap_err();
    assert_eq!(dynamics.take_touchdown(), None);
    dynamics.step(&jump(dynamics.time()), STEP).unwrap();
    assert_eq!(dynamics.take_touchdown(), Some(second));
}

/// The simulator takes four steps at a time here.
#[test]
fn the_simulator_reports_the_same_touchdowns() {
    let sensors = SensorSuite::new(SensorErrors::new(ImuErrors::perfect()), Seed::single(1)).unwrap();
    let config = SimulatorConfig::default();
    let mut simulator = Simulator::new(on_grass(x500()), sensors, rotors_at(0.0), config).unwrap();
    assert!(simulator.is_on_ground());

    let mut touchdowns = Vec::new();
    let mut was_in_the_air = false;
    while simulator.time() < JUMP {
        simulator.command(&jump(simulator.time())).unwrap();
        let next = simulator.time().0.checked_add(4_000).unwrap();
        simulator.advance(Micros(next)).unwrap();
        while simulator.next().unwrap().is_some() {}
        was_in_the_air |= !simulator.is_on_ground();
        touchdowns.extend(simulator.take_touchdown());
    }
    assert!(was_in_the_air);
    assert_eq!(touchdowns, touchdowns_of_a_jump());
}

// What is refused.

/// A box of 1 kg with these points.
struct Box(MassProperties, Vec<ContactPoint>);

impl Airframe<0> for Box {
    type Actuators = ();

    fn mass(&self, _: &SVector<f64, 0>) -> Result<MassProperties, NavError> {
        Ok(self.0)
    }

    fn state_rate(&self, _: &SVector<f64, 0>, (): &(), _: &Conditions) -> SVector<f64, 0> {
        SVector::zeros()
    }

    fn loads(&self, _: &SVector<f64, 0>, _: &Conditions) -> Loads {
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

/// A foot of the [`Box`] this far to the front and to the right, in m.
fn foot(front: f64, right: f64) -> ContactPoint {
    let place = Vec3::forward_right_down::<length::meter>(front, right, 0.1);
    ContactPoint::new(place, Mass::new::<mass::kilogram>(1.0), meters(0.005))
}

#[test]
fn a_vehicle_that_cannot_stand_is_refused_by_name() {
    let refused = |points, ground, heading| boxed(points, ground, heading).map(|_| ()).unwrap_err();
    let nothing = NavError::Invalid {
        what: "contact points: none that carries the vehicle",
    };
    assert_eq!(refused(vec![], grass(), 0.0), nothing);
    let limp = ContactPoint {
        stiffness: SurfaceTension::default(),
        ..foot(0.0, 0.0)
    };
    assert_eq!(refused(vec![limp], grass(), 0.0), nothing);
    let like_stone = [foot(0.1, 0.1), foot(0.1, -0.1), foot(-0.2, 0.0)].map(|foot| ContactPoint {
        stiffness: foot.stiffness * 1e6,
        ..foot
    });
    let too_stiff = NavError::Invalid {
        what: "contact points: too stiff to find out how the vehicle stands",
    };
    assert_eq!(refused(like_stone.to_vec(), grass(), 0.0), too_stiff);

    assert_eq!(
        refused(vec![foot(0.0, 0.0)], grass(), f64::NAN),
        NavError::NonFinite { what: "heading" }
    );
    let nowhere = Ground::grass(meters(f64::NAN));
    assert_eq!(
        refused(vec![foot(0.0, 0.0)], nowhere, 0.0),
        NavError::NonFinite { what: "ground height" }
    );
}

/// Its feet have to be around its centre of mass. On fewer than three, it is balanced at best.
#[test]
fn a_vehicle_that_falls_over_is_refused() {
    let falls_over = NavError::Invalid {
        what: "contact points: the vehicle falls over on them",
    };
    for (name, feet) in [
        ("one foot", vec![foot(0.0, 0.0)]),
        ("two side by side", vec![foot(0.0, 0.1), foot(0.0, -0.1)]),
        ("two in a row", vec![foot(0.1, 0.0), foot(-0.1, 0.0)]),
        ("two on a diagonal", vec![foot(0.1, 0.1), foot(-0.1, -0.1)]),
        ("two on the other diagonal", vec![foot(0.1, -0.1), foot(-0.1, 0.1)]),
        ("three in front", vec![foot(0.1, 0.1), foot(0.1, -0.1), foot(0.2, 0.0)]),
    ] {
        assert_eq!(boxed(feet, grass(), 0.0).map(|_| ()), Err(falls_over), "{name}");
    }

    let around = vec![foot(0.1, 0.1), foot(0.1, -0.1), foot(-0.2, 0.0)];
    let (height, attitude) = pose(boxed(around, grass(), 0.0).unwrap().state());
    // Each of the three carries a third of what it is made for.
    assert!((height - (0.1 - 0.005 / 3.0)).abs() < 1e-6, "{height} m");
    assert!(
        attitude.roll.abs() + attitude.pitch.abs() < degrees(1e-6),
        "{attitude:?}"
    );
}
