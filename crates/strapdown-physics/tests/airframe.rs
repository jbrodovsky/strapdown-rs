//! What an airframe is told, and what it can do with it: burn its fuel, and feel the ground.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::{Matrix3, SVector, Vector1, Vector2};
use strapdown::uom::si::f64::{Angle, Length, Mass};
use strapdown::uom::si::{angle, length, mass, velocity};
use strapdown::{Geodetic, LatitudeLongitude, Micros, NavError, RollPitchHeading, Rot, Vec3, earth_rate};
use strapdown_physics::{
    Airframe, BodyState, Conditions, Earth, Environment, FlightDynamics, Ground, Loads, MassProperties, Wind,
};

const STEP: Micros = Micros(1_000);

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn calm() -> Environment {
    Environment {
        earth: Earth::wgs84(),
        wind: Wind::Calm,
        magnetic_field: Vec3::zeros(),
    }
}

/// A body at this height above the ellipsoid that heads north at this speed, in m/s, and is banked by 0.2 rad.
fn body(height: f64, north: f64) -> BodyState {
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    let place = Geodetic::new(below, meters(height)).unwrap();
    let attitude = place.ned_to_ecef() * banked();
    BodyState {
        position: place.to_ecef(),
        velocity: place.ned_to_ecef() * Vec3::north_east_down::<velocity::meter_per_second>(north, 0.0, 0.0),
        attitude,
        rate: attitude.inverse() * earth_rate(),
    }
}

fn banked() -> Rot<strapdown::Body, strapdown::Ned> {
    Rot::from_roll_pitch_heading(RollPitchHeading {
        roll: Angle::new::<angle::radian>(0.2),
        pitch: Angle::default(),
        heading: Angle::default(),
    })
}

/// A sphere of this mass, in kg.
fn sphere(kilograms: f64) -> Result<MassProperties, NavError> {
    MassProperties::new(
        Mass::new::<mass::kilogram>(kilograms),
        Matrix3::identity() * (0.01 * kilograms),
    )
}

/// A rocket whose one state is the fuel that is left, in kg. It burns that until it is told to stop.
struct Rocket;

impl Rocket {
    /// Without fuel, in kg.
    const EMPTY: f64 = 1.0;
    /// In kg/s.
    const BURN_RATE: f64 = 0.5;
    /// In N.
    const THRUST: f64 = 100.0;
}

impl Airframe<1> for Rocket {
    /// Whether the motor burns.
    type Actuators = bool;

    fn mass(&self, fuel: &Vector1<f64>) -> Result<MassProperties, NavError> {
        sphere(Self::EMPTY + fuel.x)
    }

    fn state_rate(&self, _: &Vector1<f64>, burns: &bool, _: &Conditions) -> Vector1<f64> {
        Vector1::new(if *burns { -Self::BURN_RATE } else { 0.0 })
    }

    fn loads(&self, _: &Vector1<f64>, _: &Conditions) -> Loads {
        Loads {
            force: Vec3::from_si(SVector::from([Self::THRUST, 0.0, 0.0])),
            torque: Vec3::zeros(),
        }
    }
}

/// Tsiolkovsky's equation: the specific force adds up to the exhaust velocity times the logarithm of the mass ratio.
#[test]
fn a_rocket_gets_faster_as_its_fuel_burns() {
    let mut flight = FlightDynamics::new(Rocket, calm(), body(1_000.0, 0.0), Vector1::new(2.0), Micros(0));
    for _ in 0..3_000 {
        flight.step(&true, STEP).unwrap();
    }
    let gained = flight.take_increment().unwrap().velocity.si().x;
    let exhaust_velocity = Rocket::THRUST / Rocket::BURN_RATE;
    let expected = exhaust_velocity * (3.0_f64 / 1.5).ln();
    assert!((gained - expected).abs() < 1e-9, "{gained} m/s and not {expected}");
}

/// Here the airframe burns more than there is, which is its mistake. It must not go unnoticed.
#[test]
fn a_mass_that_cannot_be_ends_the_flight_and_changes_nothing() {
    let mut flight = FlightDynamics::new(Rocket, calm(), body(1_000.0, 0.0), Vector1::new(-0.9993), Micros(0));
    let before = *flight.state();
    assert_eq!(flight.step(&true, STEP), Ok(()));
    let after_one = *flight.state();
    assert_ne!(after_one, before);
    assert_eq!(flight.step(&true, STEP), Err(NavError::Invalid { what: "mass" }));
    assert_eq!((*flight.state(), flight.time()), (after_one, STEP));
}

/// A craft that the ground holds up, as a cushion of air would. Its states are the distance that it has come through
/// the air, and the time that it has been over ground.
struct Hovercraft;

impl Hovercraft {
    /// Where the cushion carries its weight, in m.
    const HEIGHT: f64 = 0.5;
}

impl Airframe<2> for Hovercraft {
    type Actuators = ();

    fn mass(&self, _: &Vector2<f64>) -> Result<MassProperties, NavError> {
        sphere(1.0)
    }

    fn state_rate(&self, _: &Vector2<f64>, (): &(), conditions: &Conditions) -> Vector2<f64> {
        let over_ground = if conditions.ground.is_some() { 1.0 } else { 0.0 };
        Vector2::new(conditions.air.velocity.norm().value, over_ground)
    }

    fn loads(&self, _: &Vector2<f64>, conditions: &Conditions) -> Loads {
        let Some(ground) = conditions.ground else {
            return Loads {
                force: Vec3::zeros(),
                torque: Vec3::zeros(),
            };
        };
        // The weight of 1 kg at its height, and critical damping, straight up however it is banked.
        let sink_rate = (ground.attitude * conditions.body.attitude.inverse() * conditions.body.velocity)
            .si()
            .z;
        let weight = 9.806;
        let up = weight * Self::HEIGHT / ground.height.value + 2.0 * (weight / Self::HEIGHT).sqrt() * sink_rate;
        let up = Vec3::<strapdown::Ned, _>::from_si(SVector::from([0.0, 0.0, -up]));
        Loads {
            force: ground.attitude.inverse() * up,
            torque: Vec3::zeros(),
        }
    }
}

#[test]
fn an_airframe_can_feel_the_ground_and_the_air() {
    let start = body(101.0, 10.0);
    let flight = FlightDynamics::new(Hovercraft, calm(), start, Vector2::zeros(), Micros(0));
    let mut flight = flight.with_ground(Ground::grass(meters(100.0))).unwrap();
    for _ in 0..10_000 {
        flight.step(&(), STEP).unwrap();
    }
    let height = flight.conditions().unwrap().ground.unwrap().height;
    assert!((height - meters(Hovercraft::HEIGHT)).abs() < meters(1e-3), "{height:?}");
}

#[test]
fn the_conditions_say_where_the_ground_is() {
    let start = body(130.0, 10.0);
    let flight = FlightDynamics::new(Hovercraft, calm(), start, Vector2::zeros(), Micros(0));
    let conditions = flight.conditions().unwrap();
    assert_eq!(conditions.ground, None);
    assert_eq!((conditions.body, Ok(conditions.air)), (start, flight.air()));

    let flight = flight.with_ground(Ground::grass(meters(100.0))).unwrap();
    let ground = flight.conditions().unwrap().ground.unwrap();
    assert!((ground.height - meters(30.0)).abs() < meters(1e-6), "{ground:?}");
    assert!((ground.friction - 0.45).abs() < f64::EPSILON);
    let off = ground.attitude.raw().angle_to(banked().raw());
    assert!(off < 1e-9, "{off} rad");
}

/// The states of an airframe go on with the motion, in a rail's part of a step too.
#[test]
fn the_states_of_an_airframe_depend_on_the_conditions() {
    /// Its one state is how far it has come through the air.
    struct Odometer;

    impl Airframe<1> for Odometer {
        type Actuators = ();

        fn mass(&self, distance: &Vector1<f64>) -> Result<MassProperties, NavError> {
            // The only way to see the state from outside is what it does.
            sphere(1.0 + distance.x)
        }

        fn state_rate(&self, _: &Vector1<f64>, (): &(), conditions: &Conditions) -> Vector1<f64> {
            Vector1::new(conditions.air.velocity.norm().value)
        }

        fn loads(&self, _: &Vector1<f64>, _: &Conditions) -> Loads {
            Loads {
                force: Vec3::from_si(SVector::from([0.0, 1.0, 0.0])),
                torque: Vec3::zeros(),
            }
        }
    }

    let start = body(1_000.0, 0.0);
    let mut flight = FlightDynamics::new(Odometer, calm(), start, Vector1::zeros(), Micros(0));
    for _ in 0..1_000 {
        flight.step(&(), STEP).unwrap();
    }
    // It falls 4.9 m in the first second. The mass that it has then says that it has noticed.
    flight.take_increment();
    flight.step(&(), Micros(1)).unwrap();
    let specific_force = flight.take_increment().unwrap().velocity.si().y / 1e-6;
    let fallen = (flight.state().position - start.position).norm().value;
    assert!(
        (1.0 / specific_force - 1.0 - fallen).abs() < 0.05,
        "{specific_force}, {fallen}"
    );
}
