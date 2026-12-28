//! A multirotor and a boat on ground and water that are nowhere on the Earth.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::{SVector, Vector3};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, length, time, velocity};
use strapdown::{
    Geodetic, ImuIncrement, LatitudeLongitude, LinearVelocity, Micros, NavError, Ned, Plant, SensorEvent, SensorSample,
    SensorSource, SourceId, TangentPlane, Vec3,
};
use strapdown_physics::{
    BaroErrors, Boat, BoatActuators, Earth, Environment, FlightDynamics, GnssErrors, Ground, ImuErrors, Launcher,
    MagErrors, Multirotor, PoseErrors, RangeErrors, Seed, SensorErrors, SensorSuite, Simulator, SimulatorConfig,
    StartPlace, Water, Waves, Wind,
};

const STEP: Micros = Micros(1_000);
/// The standard gravity, in m/s^2.
const GRAVITY: f64 = 9.806_65;

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn north_east_down(north: f64, east: f64, down: f64) -> Vec3<Ned, LinearVelocity> {
    Vec3::north_east_down::<velocity::meter_per_second>(north, east, down)
}

/// Air that rests over this surface.
fn calm(earth: Earth) -> Environment {
    Environment {
        earth,
        wind: Wind::Calm,
        magnetic_field: Vec3::north_east_down::<strapdown::uom::si::magnetic_flux_density::microtesla>(20.0, 0.0, 45.0),
    }
}

fn in_the_room(north: f64, east: f64) -> StartPlace {
    StartPlace::Local {
        north: meters(north),
        east: meters(east),
    }
}

fn on_the_earth() -> LatitudeLongitude {
    LatitudeLongitude {
        latitude: degrees(63.4),
        longitude: degrees(10.4),
    }
}

/// An x500 on a floor at `height`, with its nose to the east.
fn x500_at(height: f64, below: impl Into<StartPlace>, earth: Earth) -> Result<FlightDynamics<Multirotor, 4>, NavError> {
    FlightDynamics::on_ground(
        Multirotor::x500().unwrap(),
        calm(earth),
        Ground::grass(meters(height)),
        below,
        degrees(90.0),
        SVector::zeros(),
        Micros(0),
    )
}

fn otter_on(water: Water, below: impl Into<StartPlace>, earth: Earth) -> Result<FlightDynamics<Boat, 2>, NavError> {
    FlightDynamics::afloat(
        Boat::otter().unwrap(),
        calm(earth),
        water,
        below,
        degrees(30.0),
        SVector::zeros(),
        Micros(0),
    )
}

fn turning_at(speed: f64) -> AngularVelocity {
    AngularVelocity::new::<angular_velocity::radian_per_second>(speed)
}

/// The turn rate and the specific force that an IMU without errors reads.
fn rates(increment: ImuIncrement) -> (Vector3<f64>, Vector3<f64>) {
    let seconds = increment.interval.as_seconds();
    (increment.angle.si() / seconds, increment.velocity.si() / seconds)
}

#[test]
fn an_x500_stands_on_a_floor_and_feels_standard_gravity_and_no_turn() {
    for height in [0.0, 12.5] {
        let mut x500 = x500_at(height, in_the_room(3.0, -2.0), Earth::local()).unwrap();
        let start = *x500.state();
        let above = -start.position.si().z - height;
        assert!((0.01..0.5).contains(&above), "{above} m above the floor");
        assert_eq!((start.position.si().x, start.position.si().y), (3.0, -2.0));
        for _ in 0..2_000 {
            x500.step(&[turning_at(0.0); 4], STEP).unwrap();
        }
        assert!(x500.is_on_ground());
        let moved = x500.state().position - start.position;
        assert!(moved.si().norm() < 1e-6, "{moved:?}");
        let (rate, force) = rates(x500.take_increment().unwrap());
        assert!(rate.norm() < 1e-9, "{rate}");
        assert!((force - Vector3::new(0.0, 0.0, -GRAVITY)).norm() < 1e-6, "{force}");
        // The nose is to the east.
        let nose = x500.state().attitude * Vec3::forward_right_down::<length::meter>(1.0, 0.0, 0.0);
        assert!((nose.si() - Vector3::y()).norm() < 1e-9, "{nose:?}");
    }
}

/// How a vehicle has moved from its start, along north, east and down where that was.
fn way(from: &strapdown_physics::BodyState, to: &strapdown_physics::BodyState, plane: &TangentPlane) -> Vector3<f64> {
    *(plane.axes().inverse() * (to.position - from.position)).si()
}

#[test]
fn an_x500_flies_in_a_room_as_it_does_on_the_earth() {
    // Gravity is that of its place, so the thrust is a little different: the two are only about the same.
    let fly = |mut x500: FlightDynamics<Multirotor, 4>, plane: &TangentPlane| {
        let start = *x500.state();
        for _ in 0..1_500 {
            // The faster motors on the right and at the front tip it a little.
            x500.step(&[805.0, 800.0, 800.3, 800.0].map(turning_at), STEP).unwrap();
        }
        way(&start, x500.state(), plane)
    };
    let place = Geodetic::new(on_the_earth(), meters(0.0)).unwrap();
    let in_a_room = fly(
        x500_at(0.0, in_the_room(0.0, 0.0), Earth::local()).unwrap(),
        &TangentPlane::local(),
    );
    let outside = fly(
        x500_at(0.0, on_the_earth(), Earth::wgs84()).unwrap(),
        &TangentPlane::new(place),
    );
    assert!(in_a_room.z < -1.0, "it climbs: {in_a_room}");
    let sideways = in_a_room.xy().norm();
    assert!(sideways > 0.1, "it goes sideways: {in_a_room}");
    // 0.15 % of gravity over 1.5 s is 2 cm.
    assert!((in_a_room - outside).norm() < 0.05, "{in_a_room} and {outside}");
}

/// Runs the boat for so many seconds with propellers that turn it to the right.
fn drive(boat: &mut FlightDynamics<Boat, 2>, seconds: u32) {
    let command = BoatActuators {
        left: turning_at(100.0),
        right: turning_at(80.0),
    };
    let end = Micros::from_seconds(f64::from(seconds)).unwrap();
    while boat.time() < end {
        boat.step(&command, STEP).unwrap();
    }
}

/// A sea at this level, with a current and waves on `plane`.
fn rough_sea(level: f64, plane: TangentPlane) -> Water {
    let period = Time::new::<time::second>(3.0);
    let waves = Waves::on_plane(plane, degrees(70.0), meters(0.3), period, Seed::single(4)).unwrap();
    Water {
        current: north_east_down(0.2, -0.1, 0.0),
        waves: Some(waves),
        ..Water::sea(meters(level))
    }
}

#[test]
fn a_boat_floats_still_on_a_pond_without_a_place() {
    let mut boat = otter_on(Water::fresh(meters(1.5)), in_the_room(-4.0, 6.0), Earth::local()).unwrap();
    let start = *boat.state();
    for _ in 0..5_000 {
        let still = BoatActuators {
            left: turning_at(0.0),
            right: turning_at(0.0),
        };
        boat.step(&still, STEP).unwrap();
    }
    let moved = way(&start, boat.state(), &TangentPlane::local());
    assert!(moved.norm() < 0.02, "{moved}");
    let depth = -boat.state().position.si().z - 1.5;
    assert!(depth.abs() < 0.5, "{depth} m from the surface");
}

#[test]
fn a_boat_goes_on_local_water_as_it_does_on_the_earth() {
    let place = Geodetic::new(on_the_earth(), meters(40.0)).unwrap();
    let planes = [TangentPlane::local(), TangentPlane::new(place)];
    let starts = [in_the_room(0.0, 0.0), on_the_earth().into()];
    let earths = [Earth::local(), Earth::wgs84()];
    // A boat that is thrown about by waves ends elsewhere if anything is a little different, so that is shorter.
    for (is_rough, seconds) in [(false, 20), (true, 6)] {
        let ways = [0, 1].map(|index| {
            let plane = planes[index];
            // On the Earth, the plane of the waves touches the water at its level, and the local one is at zero.
            let water = if is_rough {
                rough_sea(40.0, plane)
            } else {
                Water::sea(meters(40.0))
            };
            let mut boat = otter_on(water, starts[index], earths[index]).unwrap();
            let start = *boat.state();
            drive(&mut boat, seconds);
            way(&start, boat.state(), &plane)
        });
        let [local, earth] = ways;
        assert!(local.xy().norm() > 5.0, "it goes somewhere: {local}");
        assert!((local - earth).norm() < 0.02, "{local} and {earth}");
    }
}

#[test]
fn a_start_and_its_surroundings_are_both_on_the_earth_or_neither() {
    let error = NavError::Invalid {
        what: "start: on the Earth, but the environment isn't, or the other way round",
    };
    assert_eq!(x500_at(0.0, on_the_earth(), Earth::local()).unwrap_err(), error);
    assert_eq!(x500_at(0.0, in_the_room(0.0, 0.0), Earth::wgs84()).unwrap_err(), error);
    let water = || Water::sea(meters(0.0));
    assert_eq!(otter_on(water(), on_the_earth(), Earth::local()).unwrap_err(), error);
    assert_eq!(
        otter_on(water(), in_the_room(0.0, 0.0), Earth::wgs84()).unwrap_err(),
        error
    );
    let nowhere = x500_at(0.0, in_the_room(f64::NAN, 0.0), Earth::local()).unwrap_err();
    assert_eq!(nowhere, NavError::NonFinite { what: "start" });
}

#[test]
fn waves_and_their_surroundings_are_both_on_the_earth_or_neither() {
    let error = NavError::Invalid {
        what: "waves: on the Earth, but the environment isn't, or the other way round",
    };
    let place = Geodetic::new(on_the_earth(), meters(0.0)).unwrap();
    let on_earth = rough_sea(0.0, TangentPlane::new(place));
    assert_eq!(
        otter_on(on_earth, in_the_room(0.0, 0.0), Earth::local()).unwrap_err(),
        error
    );
    let local = rough_sea(0.0, TangentPlane::local());
    assert_eq!(otter_on(local, on_the_earth(), Earth::wgs84()).unwrap_err(), error);
}

#[test]
fn a_launcher_needs_a_place_on_the_earth() {
    let launcher = Launcher {
        place: Geodetic::new(on_the_earth(), meters(0.0)).unwrap(),
        course: degrees(0.0),
        elevation: degrees(10.0),
        length: meters(2.0),
        speed: Velocity::new::<velocity::meter_per_second>(15.0),
    };
    let x500 = Multirotor::x500().unwrap();
    let launched = FlightDynamics::on_launcher(x500, calm(Earth::local()), launcher, SVector::zeros(), Micros(0));
    let error = NavError::Invalid {
        what: "launcher: it is on the Earth, but the environment isn't",
    };
    assert_eq!(launched.unwrap_err(), error);
}

/// An x500 on the floor of a room, with every sensor that works there.
fn simulator(errors: &SensorErrors) -> Result<Simulator<Multirotor, 4>, NavError> {
    let x500 = x500_at(2.0, in_the_room(1.0, -1.0), Earth::local())?;
    let sensors = SensorSuite::new(*errors, Seed::single(1))?;
    Simulator::new(x500, sensors, [turning_at(0.0); 4], SimulatorConfig::default())
}

#[test]
fn the_sensors_of_a_simulated_x500_know_that_it_is_in_a_room() {
    let range = RangeErrors {
        noise: meters(0.01),
        bias: meters(0.0),
        bias_time_constant: Time::new::<time::hour>(1.0),
        limit: meters(8.0),
        interval: Micros(20_000),
        first_at: Micros(0),
        delay: Micros(0),
    };
    let pose = PoseErrors {
        source: SourceId(1),
        position: meters(0.002),
        heading: Some(degrees(0.5)),
        lever_arm: Vec3::zeros(),
        interval: Micros(10_000),
        first_at: Micros(0),
        delay: Micros(5_000),
    };
    let errors = SensorErrors {
        baro: Some(BaroErrors::bmp388()),
        mag: Some(MagErrors::rm3100()),
        range: Some(range),
        pose: Some(pose),
        ..SensorErrors::new(ImuErrors::perfect())
    };
    let mut world = simulator(&errors).unwrap();
    let mut events: Vec<SensorEvent> = Vec::new();
    for tick in 1..=100 {
        world.advance(Micros(tick * 10_000)).unwrap();
        events.extend(std::iter::from_fn(|| world.next().unwrap()));
    }
    let mut kinds = [0; 5];
    for event in &events {
        match event.sample {
            SensorSample::Imu(sample) => {
                kinds[0] += 1;
                let (rate, force) = rates(sample);
                assert!(rate.norm() < 1e-6, "{rate}");
                assert!((force.z + GRAVITY).abs() < 1e-3, "{force}");
            }
            SensorSample::Position(fix) => {
                kinds[1] += 1;
                let off = fix.position - world.state().position;
                assert!(off.si().norm() < 0.02, "{off:?}");
            }
            SensorSample::Heading(fix) => {
                kinds[2] += 1;
                assert!((fix.heading - degrees(90.0)).abs() < degrees(3.0), "{:?}", fix.heading);
            }
            SensorSample::Range(sample) => {
                kinds[3] += 1;
                assert!(sample.distance.value.abs() < 0.5, "{:?}", sample.distance);
            }
            SensorSample::Baro(_) => kinds[4] += 1,
            _ => {}
        }
    }
    assert!(kinds.iter().all(|count| *count > 5), "{kinds:?}");
}

#[test]
fn a_gnss_receiver_has_no_satellites_in_a_room() {
    let errors = SensorErrors {
        gnss: Some(GnssErrors::single_frequency()),
        ..SensorErrors::new(ImuErrors::perfect())
    };
    assert!(matches!(simulator(&errors).unwrap_err(), NavError::Invalid { .. }));
}
