//! Several vehicles in one run.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::SVector;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length};
use strapdown::uom::si::{angle, length, velocity};
use strapdown::{Geodetic, LatitudeLongitude, Micros, Plant, SensorEvent, SensorSource, Vec3};
use strapdown_physics::{
    Earth, Environment, FlightDynamics, Ground, GustConditions, Gusts, ImuErrors, ImuGrade, ImuModel, Multirotor, Seed,
    SensorErrors, SensorSuite, SimulatedPlant, Simulator, SimulatorConfig, VehicleId, Wind,
};

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// This many degrees east of the first vehicle, on the same parallel.
fn below(east: f64) -> LatitudeLongitude {
    LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0 + east),
    }
}

fn gusts(seed: Seed) -> Wind {
    let conditions = GustConditions {
        mean: Vec3::north_east_down::<velocity::meter_per_second>(3.0, 0.0, 0.0),
        speed_at_20_feet: strapdown::uom::si::f64::Velocity::new::<velocity::knot>(30.0),
        height_above_ground: meters(50.0),
        airspeed: strapdown::uom::si::f64::Velocity::new::<velocity::meter_per_second>(10.0),
    };
    Wind::Gusts(Gusts::new(conditions, seed).unwrap())
}

/// An x500 that stands on the ground, with its motors off.
fn standing(seed: Seed, east: f64) -> Simulator<Multirotor, 4> {
    standing_with(ImuErrors::bmi088(), seed, east)
}

fn standing_with(imu: ImuErrors, seed: Seed, east: f64) -> Simulator<Multirotor, 4> {
    let environment = Environment {
        earth: Earth::wgs84(),
        wind: gusts(seed),
        magnetic_field: Vec3::zeros(),
    };
    let dynamics = FlightDynamics::on_ground(
        Multirotor::x500().unwrap(),
        environment,
        Ground::grass(meters(100.0)),
        below(east),
        Angle::default(),
        SVector::zeros(),
        Micros(0),
    )
    .unwrap();
    let sensors = SensorSuite::new(SensorErrors::new(imu), seed).unwrap();
    let motors_off = [AngularVelocity::default(); 4];
    Simulator::new(dynamics, sensors, motors_off, SimulatorConfig::default()).unwrap()
}

/// What the sensors of a vehicle say in its first 20 ms.
fn events(mut vehicle: Simulator<Multirotor, 4>) -> Vec<SensorEvent> {
    vehicle.advance(Micros(20_000)).unwrap();
    core::iter::from_fn(|| vehicle.next().unwrap()).collect()
}

fn range(one: &impl SimulatedPlant, other: &impl SimulatedPlant) -> Length {
    assert_eq!(one.time(), other.time());
    (one.true_state().position - other.true_state().position).norm()
}

/// Each vehicle starts at a place of its own, and nothing has to be told where the other one is.
#[test]
fn the_true_states_of_two_vehicles_are_in_one_frame() {
    let east = 0.01;
    let [one, other] = [(1, 0.0), (2, east)].map(|(vehicle, east)| {
        let vehicle = VehicleId(vehicle);
        standing(Seed { run: 1, vehicle }, east)
    });
    let place = |east| Geodetic::new(below(east), meters(100.0)).unwrap().to_ecef();
    let expected = (place(0.0) - place(east)).norm();
    // They stand 0.2 m above the ground, which spreads them by 0.03 mm.
    let off = (range(&one, &other) - expected).abs();
    assert!(expected > meters(700.0) && off < meters(1e-4), "{off:?}");
    assert_eq!(one.true_state(), *one.state());
}

/// Otherwise, all the vehicles of a swarm would have the same errors at the same time.
#[test]
fn vehicles_of_one_run_have_errors_and_gusts_of_their_own() {
    let seed = |run, vehicle| Seed {
        run,
        vehicle: VehicleId(vehicle),
    };
    let first = events(standing(seed(1, 1), 0.0));
    assert_eq!(first.len(), 5);
    assert_eq!(events(standing(seed(1, 1), 0.0)), first);
    for other in [seed(1, 0), seed(1, 2), seed(2, 1)] {
        for (event, of_the_other) in first.iter().zip(events(standing(other, 0.0))) {
            assert_ne!(event.sample, of_the_other.sample, "{other:?}");
        }
    }
}

#[test]
fn the_gusts_of_two_vehicles_differ() {
    let wind = |vehicle| {
        let seed = Seed {
            run: 1,
            vehicle: VehicleId(vehicle),
        };
        standing(seed, 0.0).air().unwrap().velocity
    };
    assert_eq!(wind(1), wind(1));
    assert!((wind(1) - wind(2)).norm().value > 0.01);
}

/// Whoever scores an estimate gets the biases that the sensors have.
#[test]
fn a_vehicle_knows_the_true_biases_of_its_imu() {
    let imu = ImuModel::Typical(ImuGrade::Consumer).uncalibrated();
    let mut vehicle = standing_with(imu, Seed::single(3), 0.0);
    vehicle.advance(Micros(20_000)).unwrap();
    let biases = vehicle.true_imu_biases().unwrap();
    assert_eq!(biases, vehicle.sensors().imu_biases());
    assert!(biases.0 != Vec3::zeros() && biases.1 != Vec3::zeros());
}
