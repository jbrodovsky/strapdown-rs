//! The boat: it does what the published model does, goes where the current goes, rides the waves, and carries every sensor.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::{SVector, Vector3};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Time};
use strapdown::uom::si::{angle, angular_velocity, force, length, magnetic_flux_density, time, velocity};
use strapdown::{
    Geodetic, LatitudeLongitude, LinearVelocity, Micros, NavError, Ned, Plant, SensorSample, SensorSource,
    TangentPlane, Vec3,
};
use strapdown_physics::{
    BaroErrors, Boat, BoatActuators, Car, CarActuators, Earth, Environment, FlightDynamics, GnssErrors, Ground,
    ImuErrors, MagErrors, Seed, SensorErrors, SensorSuite, Simulator, SimulatorConfig, Water, Waves, Wind,
};

/// The step that the simulator takes by default, and that of the reference.
const STEP: Micros = Micros(1_000);
/// Of the water, above the ellipsoid.
const LEVEL: f64 = 40.0;

type Dynamics = FlightDynamics<Boat, 2>;

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn propellers(left: f64, right: f64) -> BoatActuators {
    let speed = AngularVelocity::new::<angular_velocity::radian_per_second>;
    BoatActuators {
        left: speed(left),
        right: speed(right),
    }
}

fn below() -> LatitudeLongitude {
    LatitudeLongitude {
        latitude: degrees(63.4),
        longitude: degrees(10.4),
    }
}

fn sea() -> Water {
    Water::sea(meters(LEVEL))
}

fn current(north: f64, east: f64) -> Vec3<Ned, LinearVelocity> {
    Vec3::north_east_down::<velocity::meter_per_second>(north, east, 0.0)
}

fn environment() -> Environment {
    Environment {
        earth: Earth::wgs84(),
        wind: Wind::Calm,
        magnetic_field: Vec3::north_east_down::<magnetic_flux_density::microtesla>(14.0, 1.0, 50.0),
    }
}

/// The Otter at rest on `water` with its nose to the north.
fn otter(water: Water) -> Dynamics {
    let boat = Boat::otter().unwrap();
    let still = SVector::zeros();
    FlightDynamics::afloat(boat, environment(), water, below(), degrees(0.0), still, Micros(0)).unwrap()
}

/// Where the middle of the boat is and how it moves, on a plane that touches the still water where the boat started.
struct Seen {
    /// To the north, the east and down, in m.
    place: Vector3<f64>,
    /// Roll, pitch and heading, in rad.
    attitude: [f64; 3],
    /// Along the body, relative to the Earth, in m/s.
    velocity: Vector3<f64>,
    /// In rad/s.
    rate: Vector3<f64>,
}

fn seen(boat: &Dynamics) -> Seen {
    let plane = TangentPlane::new(Geodetic::new(below(), meters(LEVEL)).unwrap());
    let state = boat.state();
    let to_plane = plane.axes().inverse() * state.attitude;
    let middle = Boat::otter().unwrap().middle;
    let place = plane.to_local(&state.position) + to_plane * middle;
    let attitude = to_plane.raw().euler_angles();
    let rate = *boat.conditions().unwrap().water.unwrap().rate.si();
    Seen {
        place: *place.si(),
        attitude: attitude.into(),
        velocity: (state.attitude.inverse() * state.velocity).si() + rate.cross(middle.si()),
        rate,
    }
}

/// Runs until `seconds`, each step with what `command` says for the heading of the moment in rad.
fn run(boat: &mut Dynamics, seconds: f64, mut command: impl FnMut(f64) -> BoatActuators) {
    let to_plane = Geodetic::new(below(), meters(LEVEL)).unwrap().ned_to_ecef().inverse();
    let end = Micros::from_seconds(seconds).unwrap();
    while boat.time() < end {
        let forward = to_plane * boat.state().attitude * Vec3::forward_right_down::<length::meter>(1.0, 0.0, 0.0);
        boat.step(&command(forward.si().y.atan2(forward.si().x)), STEP).unwrap();
    }
}

/// The left propeller is the faster one, so the boat turns to the right.
fn turning(_heading: f64) -> BoatActuators {
    propellers(100.0, 60.0)
}

/// Turns the other way whenever the boat has turned by 20 degrees.
fn zigzag() -> impl FnMut(f64) -> BoatActuators {
    let mut side = 1.0;
    move |heading| {
        if side * heading.to_degrees() >= 20.0 {
            side = -side;
        }
        if side > 0.0 {
            propellers(100.0, 60.0)
        } else {
            propellers(60.0, 100.0)
        }
    }
}

/// Runs beside a reference, which `tests/fixtures/otter/reference.py` made with the published model. Returns the largest
/// differences: of the place in m, the heading in degrees, the speed in m/s and the yaw rate in degrees/s.
fn against(reference: &str, water: Water, mut command: impl FnMut(f64) -> BoatActuators) -> [f64; 4] {
    let mut boat = otter(water);
    // The centre of mass starts at the origin, and the middle of the hulls behind it.
    let start = seen(&boat).place;
    let mut worst = [0.0_f64; 4];
    for line in reference.lines().skip(1) {
        let row: Vec<f64> = line.split(',').map(|number| number.parse().unwrap()).collect();
        let [seconds, north, east, yaw, forward, right, yaw_rate] = row.try_into().unwrap();
        run(&mut boat, seconds, &mut command);
        let Seen {
            place,
            attitude: [_, _, heading],
            velocity,
            rate,
        } = seen(&boat);
        let turned = heading - yaw;
        let turned = turned.sin().atan2(turned.cos());
        let off = [
            (place.x - start.x - north).hypot(place.y - start.y - east),
            turned.abs().to_degrees(),
            (velocity.x - forward).hypot(velocity.y - right),
            (rate.z - yaw_rate).abs().to_degrees(),
        ];
        for (worst, off) in worst.iter_mut().zip(off) {
            *worst = worst.max(off);
        }
    }
    worst
}

fn assert_within(worst: [f64; 4], limits: [f64; 4]) {
    assert!(
        worst.iter().zip(limits).all(|(worst, limit)| *worst < limit),
        "{worst:?} against {limits:?}"
    );
}

#[test]
fn it_turns_the_circle_of_the_published_model() {
    let worst = against(include_str!("fixtures/otter/turn.csv"), sea(), turning);
    assert_within(worst, [0.01, 0.1, 0.002, 0.02]);
}

#[test]
fn it_does_the_zigzag_of_the_published_model() {
    let worst = against(include_str!("fixtures/otter/zigzag.csv"), sea(), zigzag());
    // Each turns round at the first step past 20 degrees, and their steps aren't equally long.
    assert_within(worst, [0.02, 0.3, 0.003, 0.6]);
}

#[test]
fn it_drifts_as_the_published_model_does() {
    let fjord = Water {
        current: current(0.0, 0.5),
        ..sea()
    };
    let worst = against(include_str!("fixtures/otter/drift.csv"), fjord, |_| {
        propellers(0.0, 0.0)
    });
    assert_within(worst, [0.01, 0.1, 0.002, 0.02]);
}

#[test]
fn it_lies_still_in_still_water_and_deeper_in_fresh() {
    for (water, sinks) in [
        (sea(), 0.0),
        (Water::fresh(meters(LEVEL)), 0.08 / 0.75 - 80.0 / 1_025.0 / 0.75),
    ] {
        let mut boat = otter(water);
        run(&mut boat, 60.0, |_| propellers(0.0, 0.0));
        let now = seen(&boat);
        assert!((now.place.z - sinks).abs() < 1e-3, "{}", now.place.z);
        assert!(now.velocity.norm() < 1e-4 && now.attitude.iter().all(|angle| angle.abs() < 0.01));
    }
}

/// The water doesn't know that it flows.
#[test]
fn a_current_only_carries_the_turn_along() {
    let [mut still, mut carried] = [(0.0, 0.0), (0.4, -0.7)].map(|(north, east)| {
        otter(Water {
            current: current(north, east),
            ..sea()
        })
    });
    // Once both have forgotten the start.
    let [before, off] = [20.0, 45.0].map(|seconds| {
        let [still, carried] = [&mut still, &mut carried].map(|boat| {
            run(boat, seconds, turning);
            seen(boat)
        });
        // The start turned one of them a little, so only the middles of their circles compare.
        let middle = |seen: &Seen, flow: [f64; 2]| {
            let (sin, cos) = seen.attitude[2].sin_cos();
            let north = cos * seen.velocity.x - sin * seen.velocity.y - flow[0];
            let east = sin * seen.velocity.x + cos * seen.velocity.y - flow[1];
            [seen.place.x - east / seen.rate.z, seen.place.y + north / seen.rate.z]
        };
        let (still, carried) = (middle(&still, [0.0; 2]), middle(&carried, [0.4, -0.7]));
        [carried[0] - still[0], carried[1] - still[1]]
    });
    assert!((off[0] - before[0] - 0.4 * 25.0).abs() < 0.02, "{before:?} {off:?}");
    assert!((off[1] - before[1] + 0.7 * 25.0).abs() < 0.02, "{before:?} {off:?}");
}

/// Waves to the east with this height in m and this period in s.
fn waves(height: f64, period: f64) -> Water {
    let origin = Geodetic::new(below(), meters(LEVEL)).unwrap();
    let period = Time::new::<time::second>(period);
    Water {
        waves: Some(Waves::new(origin, degrees(90.0), meters(height), period, Seed::single(5)).unwrap()),
        ..sea()
    }
}

/// The boat lies across waves that are long compared to it.
#[test]
fn it_rides_the_waves_and_goes_hardly_anywhere() {
    let mut boat = otter(waves(0.5, 5.0));
    let (mut lift, mut above, mut off_square, mut roll) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let rests_at = boat.conditions().unwrap().water.unwrap().height.value;
    for tick in 1..=1_200_u32 {
        run(&mut boat, f64::from(tick) * 0.1, |_| propellers(0.0, 0.0));
        if tick < 100 {
            continue;
        }
        let now = seen(&boat);
        let water = boat.conditions().unwrap().water.unwrap();
        let pull = water.pull.si().normalize();
        lift = lift.max(now.place.z.abs());
        above = above.max((water.height.value - rests_at).abs());
        off_square = off_square.max(pull.x.hypot(pull.y));
        roll = roll.max(now.attitude[0].abs());
    }
    // It goes up and down with the surface, and leans with its slope.
    assert!((0.2..0.6).contains(&lift), "{lift}");
    assert!(above < 0.1 * lift, "{above} {lift}");
    assert!(roll > 0.05 && off_square < 0.5 * roll, "{off_square} {roll}");
    let place = seen(&boat).place;
    assert!(place.x.hypot(place.y) < 6.0, "{place}");
}

/// The waves come from behind or from ahead, or at an angle, so it pitches with the slope, and rolls only in the last case.
#[test]
fn it_pitches_in_waves_along_its_keel() {
    for (nose, rolls) in [(90.0_f64, false), (-90.0, false), (45.0, true)] {
        let water = waves(0.5, 5.0);
        let mut boat = FlightDynamics::afloat(
            Boat::otter().unwrap(),
            environment(),
            water,
            below(),
            degrees(nose),
            SVector::zeros(),
            Micros(0),
        )
        .unwrap();
        let (mut roll, mut pitch, mut off_square) = (0.0_f64, 0.0_f64, 0.0_f64);
        for tick in 100..=600_u32 {
            run(&mut boat, f64::from(tick) * 0.1, |_| propellers(0.0, 0.0));
            let [rolled, pitched, _] = seen(&boat).attitude;
            let pull = boat.conditions().unwrap().water.unwrap().pull.si().normalize();
            (roll, pitch) = (roll.max(rolled.abs()), pitch.max(pitched.abs()));
            off_square = off_square.max(pull.x.hypot(pull.y));
        }
        assert!(pitch > 0.04 && off_square < 0.5 * pitch, "{nose}: {pitch} {off_square}");
        assert_eq!(roll > 0.5 * pitch, rolls, "{nose}: {roll} {pitch}");
    }
}

/// Only a boat asks how the water is.
#[test]
fn a_car_does_not_notice_the_water() {
    let drive = |water: Option<Water>| {
        let ground = Ground::grass(meters(LEVEL - 1.0));
        let car = Car::f1tenth().unwrap();
        let states = SVector::zeros();
        let car =
            FlightDynamics::on_ground(car, environment(), ground, below(), degrees(0.0), states, Micros(0)).unwrap();
        let mut car = match water {
            Some(water) => car.with_water(water).unwrap(),
            None => car,
        };
        let command = CarActuators {
            steering: degrees(5.0),
            drive: Force::new::<force::newton>(3.0),
            brake: Force::default(),
        };
        for _ in 0..1_000 {
            car.step(&command, STEP).unwrap();
        }
        *car.state()
    };
    assert_eq!(drive(Some(waves(0.3, 3.0))), drive(None));
}

#[test]
fn a_boat_that_is_dropped_splashes_and_floats() {
    let mut start = *otter(sea()).state();
    let up = Geodetic::new(below(), meters(LEVEL)).unwrap().ned_to_ecef()
        * Vec3::north_east_down::<length::meter>(0.0, 0.0, -1.0);
    start.position = start.position + up;
    let boat = Boat::otter().unwrap();
    let mut boat = FlightDynamics::new(boat, environment(), start, SVector::zeros(), Micros(0));
    assert!(boat.conditions().unwrap().water.is_none());
    for _ in 0..100 {
        boat.step(&propellers(100.0, 100.0), STEP).unwrap();
    }
    let speed = boat.state().velocity.norm().get::<velocity::meter_per_second>();
    assert!((speed - 0.98).abs() < 0.01, "{speed}");

    let mut boat = boat.with_water(sea()).unwrap();
    // Its propellers are in the air.
    run(&mut boat, 0.2, |_| propellers(100.0, 100.0));
    assert!(
        seen(&boat).velocity.x.abs() < 1e-3,
        "{} {}",
        seen(&boat).velocity,
        seen(&boat).place
    );
    let mut deepest = 0.0_f64;
    for tick in 1..=100_u32 {
        run(&mut boat, 0.2 + 0.05 * f64::from(tick), |_| propellers(0.0, 0.0));
        deepest = deepest.max(seen(&boat).place.z);
    }
    assert!((0.1..1.0).contains(&deepest), "{deepest}");
    run(&mut boat, 30.0, |_| propellers(0.0, 0.0));
    assert!(seen(&boat).place.z.abs() < 1e-3, "{}", seen(&boat).place);
}

#[test]
fn its_propellers_are_limited_and_push_less_backwards() {
    let speed = |command: BoatActuators| {
        let mut boat = otter(sea());
        run(&mut boat, 20.0, |_| command);
        (seen(&boat).velocity.x, *boat.states())
    };
    let (ahead, turning) = speed(propellers(1_000.0, 1_000.0));
    // The published model gets to 3.09 m/s, veers off by itself, and then goes round a circle at 3.008 m/s.
    assert!((ahead - 3.008).abs() < 0.002, "{ahead}");
    assert!((turning.x - 103.93).abs() < 0.01, "{turning}");
    let (astern, turning) = speed(propellers(-1_000.0, -1_000.0));
    // The drag at this speed takes the thrust of 13.6 kg.
    assert!((astern + 6.0 * 0.5144 * 13.6 / 24.4).abs() < 0.02, "{astern}");
    assert!((turning.y + 101.74).abs() < 0.01, "{turning}");
}

#[test]
fn what_cannot_float_or_be_water_is_refused() {
    let car = Car::f1tenth().unwrap();
    let north = degrees(0.0);
    let refused = FlightDynamics::afloat(car, environment(), sea(), below(), north, SVector::zeros(), Micros(0));
    let error = refused.map(|_| ()).unwrap_err();
    assert_eq!(
        error,
        NavError::Invalid {
            what: "airframe: it doesn't float"
        }
    );
    let boat = Boat::otter().unwrap();
    let afloat = |water: Water, heading: Angle| {
        FlightDynamics::afloat(
            boat,
            environment(),
            water,
            below(),
            heading,
            SVector::zeros(),
            Micros(0),
        )
        .map(|_| ())
    };
    let nowhere = Err(NavError::NonFinite { what: "water" });
    assert_eq!(afloat(Water::sea(meters(f64::NAN)), north), nowhere);
    let not_a_heading = Err(NavError::NonFinite { what: "heading" });
    assert_eq!(afloat(sea(), degrees(f64::INFINITY)), not_a_heading);
}

/// Its nose points north and its motors are off, but the receiver sees it go east, while the IMU feels nothing but gravity.
#[test]
fn its_sensors_notice_that_it_drifts() {
    let fjord = Water {
        current: current(0.0, 0.8),
        ..sea()
    };
    let mut errors = SensorErrors::new(ImuErrors::bmi088());
    errors.gnss = Some(GnssErrors::zed_f9p_rtk());
    errors.baro = Some(BaroErrors::bmp388());
    errors.mag = Some(MagErrors::rm3100());
    let sensors = SensorSuite::new(errors, Seed::single(1)).unwrap();
    let boat = otter(fjord);
    let mut simulator = Simulator::new(boat, sensors, BoatActuators::default(), SimulatorConfig::default()).unwrap();
    let (mut baro_count, mut mag_count) = (0_u32, 0_u32);
    let mut fixes = Vec::new();
    let mut pushes = Vector3::zeros();
    while simulator.time() < Micros(40_000_000) {
        while let Some(event) = simulator.next().unwrap() {
            let is_drifting = simulator.time() >= Micros(20_000_000);
            match event.sample {
                SensorSample::Imu(increment) if is_drifting => pushes += increment.velocity.si() / 20.0,
                SensorSample::Gnss(fix) if is_drifting => fixes.push((event.measured_at.as_seconds(), fix.position)),
                SensorSample::Baro(_) => baro_count += 1,
                SensorSample::Mag(_) => mag_count += 1,
                _ => {}
            }
        }
        simulator.advance(Micros(simulator.time().0 + 4_000)).unwrap();
    }
    assert!(baro_count > 5 && mag_count > 5, "{baro_count} {mag_count}");
    let [(began, first), .., (ended, last)] = fixes.as_slice() else {
        panic!("no fixes")
    };
    let to_ned = Geodetic::new(below(), meters(LEVEL)).unwrap().ned_to_ecef().inverse();
    let went = to_ned * (*last - *first);
    let drift = went.si() / (ended - began);
    assert!((drift - Vector3::new(0.0, 0.8, 0.0)).norm() < 0.02, "{drift}");
    assert!((pushes - Vector3::new(0.0, 0.0, -9.82)).norm() < 0.2, "{pushes}");
}

/// Its propellers turn already, and its IMU feels that it doesn't move.
#[test]
fn a_moored_boat_stays_until_it_is_let_go() {
    let fjord = Water {
        current: current(0.0, 0.8),
        ..waves(0.3, 3.0)
    };
    let mut boat = otter(fjord).moored();
    let still = *boat.state();
    let ahead = propellers(50.0, 50.0);
    for _ in 0..5_000 {
        boat.step(&ahead, Micros(1_000)).unwrap();
    }
    assert_eq!(boat.state().position, still.position);
    assert_eq!(boat.state().velocity, Vec3::zeros());
    assert!(boat.states().iter().all(|speed| *speed > 49.0), "{}", boat.states());
    let felt = boat.take_increment().unwrap().velocity.si() / 5.0;
    assert!((felt - Vector3::new(0.0, 0.0, -9.81)).norm() < 0.02, "{felt}");

    boat.launch().unwrap();
    assert!(boat.launch().is_err());
    for _ in 0..5_000 {
        boat.step(&ahead, Micros(1_000)).unwrap();
    }
    let went = (boat.state().position - still.position).norm();
    assert!(went > meters(3.0), "{went:?}");
}
