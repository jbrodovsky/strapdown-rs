//! A command that isn't finite is an error for every vehicle, and leaves it as it was.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::SVector;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length};
use strapdown::uom::si::{angle, angular_velocity, force, length};
use strapdown::{Geodetic, LatitudeLongitude, Micros, NavError, Rot, Vec3};
use strapdown_physics::{
    Aerosonde, Airframe, Boat, BoatActuators, BodyState, Car, CarActuators, Earth, Environment, FixedWingActuators,
    FlightDynamics, Multirotor, QuadPlane, QuadPlaneActuators, Wind,
};

const NOT_FINITE: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

/// Gives each of the numbers that aren't finite to `airframe` with `command`, after a good one.
fn refuses<F: Airframe<A> + Clone, const A: usize>(airframe: &F, command: impl Fn(f64) -> F::Actuators) {
    let degrees = Angle::new::<angle::degree>;
    let below = LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    };
    let place = Geodetic::new(below, Length::new::<length::meter>(100.0)).unwrap();
    let start = BodyState {
        position: place.to_ecef(),
        velocity: Vec3::zeros(),
        attitude: place.ned_to_ecef() * Rot::level_north(),
        rate: Vec3::zeros(),
    };
    let calm = Environment {
        earth: Earth::wgs84(),
        wind: Wind::Calm,
        magnetic_field: Vec3::zeros(),
    };
    let mut vehicle = FlightDynamics::new(airframe.clone(), calm, start, SVector::zeros(), Micros(0));
    let step = Micros(1_000);
    vehicle.step(&command(0.1), step).unwrap();
    let (state, states) = (*vehicle.state(), *vehicle.states());
    for wrong in NOT_FINITE {
        let error = vehicle.step(&command(wrong), step).unwrap_err();
        assert!(matches!(error, NavError::NonFinite { .. }), "{wrong}: {error}");
        assert_eq!((*vehicle.state(), *vehicle.states()), (state, states), "{wrong}");
    }
    vehicle.step(&command(0.1), step).unwrap();
}

#[test]
fn a_command_that_is_not_finite_is_an_error() {
    let turning = AngularVelocity::new::<angular_velocity::radian_per_second>;
    let angle = Angle::new::<angle::radian>;
    let push = Force::new::<force::newton>;

    refuses(&Multirotor::x500().unwrap(), |number| {
        [turning(number), turning(1.0), turning(1.0), turning(1.0)]
    });
    let wing = FixedWingActuators::default();
    let surfaces: [fn(f64) -> FixedWingActuators; 4] = [
        |number| FixedWingActuators {
            elevator: Angle::new::<angle::radian>(number),
            ..FixedWingActuators::default()
        },
        |number| FixedWingActuators {
            aileron: Angle::new::<angle::radian>(number),
            ..FixedWingActuators::default()
        },
        |number| FixedWingActuators {
            rudder: Angle::new::<angle::radian>(number),
            ..FixedWingActuators::default()
        },
        |number| FixedWingActuators {
            throttle: number,
            ..FixedWingActuators::default()
        },
    ];
    for surface in surfaces {
        refuses(&Aerosonde::new().unwrap(), surface);
    }
    refuses(&QuadPlane::new().unwrap(), |number| QuadPlaneActuators {
        rotors: [0.5, 0.5, number, 0.5],
        wing,
    });
    let car = Car::f1tenth().unwrap();
    let still = CarActuators::default();
    refuses(&car, |number| CarActuators {
        steering: angle(number),
        ..still
    });
    refuses(&car, |number| CarActuators {
        drive: push(number),
        ..still
    });
    refuses(&car, |number| CarActuators {
        brake: push(number),
        ..still
    });
    let boat = Boat::otter().unwrap();
    refuses(&boat, |number| BoatActuators {
        left: turning(number),
        right: turning(0.0),
    });
    refuses(&boat, |number| BoatActuators {
        left: turning(0.0),
        right: turning(number),
    });
}
