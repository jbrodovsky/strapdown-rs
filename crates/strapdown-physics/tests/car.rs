//! The car: it turns as its wheels point, slides when it is too fast for its tyres, and carries every sensor.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use core::time::Duration;

use strapdown::nalgebra::{SVector, Vector2, Vector3};
use strapdown::uom::si::f64::{Angle, Force, Length};
use strapdown::uom::si::{angle, force, length};
use strapdown::{Geodetic, LatitudeLongitude, Micros, Plant, SensorSample, SensorSource, Vec3, gravity};
use strapdown_physics::{
    Airframe, BaroErrors, Car, CarActuators, Earth, Environment, FlightDynamics, GnssErrors, Ground, ImuErrors,
    MagErrors, Seed, SensorErrors, SensorSuite, Simulator, SimulatorConfig, Tyres, Wind,
};

/// The step that the simulator takes by default.
const STEP: Micros = Micros(1_000);
/// The friction of the ground on which the tyres of the F1TENTH car were measured.
const FRICTION: f64 = 1.0489;
const GRAVITY: f64 = 9.806;

type Dynamics = FlightDynamics<Car, 3>;

fn command(steering_degrees: f64, drive: f64, brake: f64) -> CarActuators {
    CarActuators {
        steering: Angle::new::<angle::degree>(steering_degrees),
        drive: Force::new::<force::newton>(drive),
        brake: Force::new::<force::newton>(brake),
    }
}

/// `car` at rest with its nose to the north.
fn standing(car: &Car) -> Dynamics {
    let degrees = Angle::new::<angle::degree>;
    let below = LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    };
    let floor = Ground {
        height: Length::new::<length::meter>(100.0),
        friction: FRICTION,
    };
    let environment = Environment {
        earth: Earth::wgs84(),
        wind: Wind::Calm,
        magnetic_field: Vec3::north_east_down::<strapdown::uom::si::magnetic_flux_density::microtesla>(22.0, 1.0, 42.0),
    };
    FlightDynamics::on_ground(
        *car,
        environment,
        floor,
        below,
        degrees(0.0),
        SVector::zeros(),
        Micros(0),
    )
    .unwrap()
}

fn f1tenth() -> Dynamics {
    standing(&Car::f1tenth().unwrap())
}

/// The velocity along the body, in m/s.
fn velocity(car: &Dynamics) -> Vector3<f64> {
    let state = car.state();
    *(state.attitude.inverse() * state.velocity).si()
}

/// How fast the car turns to the right over the ground, in rad/s.
fn turn(car: &Dynamics) -> f64 {
    car.conditions().unwrap().ground.unwrap().rate.si().z
}

/// The time in `seconds` from now.
fn after(car: &Dynamics, seconds: f64) -> Micros {
    let micros = Duration::from_secs_f64(seconds).as_micros();
    Micros(car.time().0.saturating_add(u64::try_from(micros).unwrap()))
}

fn drive(car: &mut Dynamics, command: CarActuators, seconds: f64) {
    let end = after(car, seconds);
    while car.time() < end {
        car.step(&command, STEP).unwrap();
    }
}

/// Drives for `seconds` while the motor keeps the forward speed at `speed`, in m/s.
fn drive_at(car: &mut Dynamics, speed: f64, steering_degrees: f64, seconds: f64) {
    let end = after(car, seconds);
    while car.time() < end {
        let push = 40.0 * (speed - velocity(car).x);
        car.step(&command(steering_degrees, push, 0.0), STEP).unwrap();
    }
}

/// How far the car went to the north and to the east of `start`, in m.
fn moved(car: &Dynamics, start: &strapdown_physics::BodyState) -> Vector2<f64> {
    let to_ned = car.conditions().unwrap().ground.unwrap().attitude * car.state().attitude.inverse();
    (to_ned * (car.state().position - start.position)).si().xy()
}

/// Gravity isn't quite square to the ellipsoid in this model of the Earth. It is off by some 1.5e-6 rad here.
#[test]
fn it_stands_still_with_its_brakes_on_and_hardly_rolls_without() {
    let after_a_minute = |brake: f64| {
        let mut car = f1tenth();
        let start = *car.state();
        drive(&mut car, command(0.0, 0.0, brake), 60.0);
        assert!(car.is_on_ground());
        let stands_at = car.conditions().unwrap().ground.unwrap().height.value;
        assert!((stands_at - 0.074).abs() < 5e-4, "{stands_at}");
        moved(&car, &start).norm()
    };
    let place = Geodetic::from_ecef(&f1tenth().state().position).unwrap();
    let down = place.ned_to_ecef().inverse() * gravity(&place.to_ecef());
    let rolls = down.si().xy().norm() * 60.0 * 60.0 / 2.0;
    assert!(
        (after_a_minute(0.0) - rolls).abs() < 0.01 * rolls,
        "{} {rolls}",
        after_a_minute(0.0)
    );
    assert!(after_a_minute(10.0) < 1e-4, "{}", after_a_minute(10.0));
}

/// The radius from the path itself: half the distance between two places on opposite sides of the circle.
#[test]
fn a_slow_car_drives_the_circle_that_its_steering_gives() {
    // On both sides of 0.5 m/s, from where on the slip is that of the equations. Backwards, too.
    for (steering, speed) in [
        (-20.0_f64, 0.4),
        (5.0, 0.4),
        (10.0, 0.4),
        (20.0, 0.4),
        (10.0, 0.8),
        (-20.0, 0.8),
        (10.0, -0.8),
        (-20.0, -0.8),
    ] {
        let mut car = f1tenth();
        let expected = car_radius(steering);
        drive_at(&mut car, speed, steering, 3.0);
        let start = *car.state();
        let half_a_turn = core::f64::consts::PI / turn(&car).abs();
        drive_at(&mut car, speed, steering, half_a_turn);
        let across = moved(&car, &start);
        // The centre of mass is in front of the rear axle, so it goes round a circle that is a little larger.
        let found = (across.norm_squared() / 4.0 - 0.171_45_f64.powi(2)).sqrt();
        assert!(
            (found / expected - 1.0).abs() < 0.02,
            "{steering} deg, {speed} m/s: {found} m and not {expected} m"
        );
        assert_eq!(
            turn(&car) > 0.0,
            steering * speed > 0.0,
            "positive is to the right, and backwards the nose goes the other way"
        );
    }
}

fn car_radius(steering: f64) -> f64 {
    let car = Car::f1tenth().unwrap();
    car.turning_radius(Angle::new::<angle::degree>(steering)).value
}

/// At 10 degrees the circle has a radius of 1.87 m. The grip of 1.05 g is enough for 4.4 m/s there.
#[test]
fn it_slides_when_a_turn_is_faster_than_its_grip_allows() {
    let grip = FRICTION * GRAVITY;
    let radius = car_radius(10.0);
    let fastest = (grip * radius).sqrt();
    // How far the car goes wide, and how hard it turns as a part of its grip.
    let wide = |share: f64| {
        let mut car = f1tenth();
        let speed = share * fastest;
        drive_at(&mut car, speed, 0.0, 4.0);
        drive_at(&mut car, speed, 10.0, 6.0);
        let across = velocity(&car).xy().norm() * turn(&car);
        (velocity(&car).xy().norm() / turn(&car) / radius, across / grip)
    };
    let (easy, _) = wide(0.3);
    let (too_fast, used) = wide(1.5);
    assert!((easy - 1.0).abs() < 0.05, "{easy}");
    assert!(too_fast > 2.0, "{too_fast}");
    // The motor takes the rest, because it tries to keep the speed.
    assert!((0.7..=1.01).contains(&used), "{used}");
}

/// The rear tyres are the stiffer ones. With the front ones stiffer instead, the car spins.
#[test]
fn a_car_with_soft_rear_tyres_spins() {
    let car = Car::f1tenth().unwrap();
    let tail_happy = Car {
        tyres: Tyres { front: 5.5, rear: 2.0 },
        ..car
    };
    let sideways = |car: &Car| {
        let mut car = standing(car);
        drive_at(&mut car, 6.0, 0.0, 3.0);
        let mut most: f64 = 0.0;
        for _ in 0..30 {
            drive(&mut car, command(6.0, 0.0, 0.0), 0.1);
            let velocity = velocity(&car);
            most = most.max(velocity.y.atan2(velocity.x).abs().to_degrees());
        }
        most
    };
    assert!(sideways(&car) < 15.0, "{}", sideways(&car));
    assert!(sideways(&tail_happy) > 60.0, "{}", sideways(&tail_happy));
}

/// `v^2 / (2 a)`, where `a` is what the brakes can do, or `mu g` if they lock the wheels. Forwards and backwards.
#[test]
fn it_brakes_as_hard_as_its_brakes_or_its_tyres_allow() {
    let car = Car::f1tenth().unwrap();
    let strong = Car {
        max_brake: Force::new::<force::newton>(200.0),
        ..car
    };
    // The brakes lag by 20 ms, but strong ones soon have the little that the tyres take.
    for (car, most, late) in [(car, 9.51, 0.02), (strong, FRICTION * GRAVITY, 0.004)] {
        for wanted in [5.0, -5.0] {
            let mut car = standing(&car);
            drive_at(&mut car, wanted, 0.0, 4.0);
            let start = *car.state();
            let speed = velocity(&car).x.abs();
            drive(&mut car, command(0.0, 0.0, 1_000.0), 3.0);
            let distance = moved(&car, &start).norm();
            let expected = speed * speed / (2.0 * most) + speed * late;
            assert!(
                (distance - expected).abs() < 0.03,
                "{wanted} m/s: {distance} m and not {expected} m"
            );
            assert!(velocity(&car).norm() < 1e-3);
        }
    }
}

/// Steering alone moves nothing, and it then drives off in the direction in which its wheels point.
#[test]
fn a_car_that_stands_can_steer() {
    for steering in [-20.0, 20.0] {
        let mut car = f1tenth();
        let start = *car.state();
        drive(&mut car, command(steering, 0.0, 0.0), 1.0);
        assert!(moved(&car, &start).norm() < 1e-4, "{}", moved(&car, &start));
        assert!(turn(&car).abs() < 1e-4, "{}", turn(&car));
        drive(&mut car, command(steering, 2.0, 0.0), 1.0);
        assert!(velocity(&car).x > 0.3, "{}", velocity(&car));
        assert_eq!(turn(&car) > 0.0, steering > 0.0);
    }
}

/// Braking takes the grip that a turn needs.
#[test]
fn a_car_that_brakes_with_all_its_grip_does_not_turn() {
    let turned = |brake: f64| {
        let car = Car::f1tenth().unwrap();
        let strong = Car {
            max_brake: Force::new::<force::newton>(200.0),
            ..car
        };
        let mut car = standing(&strong);
        drive_at(&mut car, 4.0, 0.0, 3.0);
        drive(&mut car, command(8.0, 0.0, brake), 0.3);
        turn(&car)
    };
    assert!(turned(0.0) > 1.0, "{}", turned(0.0));
    assert!(turned(200.0).abs() < 0.1, "{}", turned(200.0));
}

#[test]
fn the_power_of_the_motor_limits_its_force_at_high_speed() {
    // So low that its nose doesn't rise, and the front wheels don't lose their grip.
    let low = Car {
        height: Length::new::<length::meter>(0.01),
        ..Car::f1tenth().unwrap()
    };
    let accelerates = |speed: f64| {
        let mut car = standing(&low);
        drive_at(&mut car, speed, 0.0, 5.0);
        let before = velocity(&car).x;
        drive(&mut car, command(0.0, 1_000.0, 0.0), 0.2);
        let middle = velocity(&car).x;
        drive(&mut car, command(0.0, 1_000.0, 0.0), 0.1);
        assert!(middle > before);
        (velocity(&car).x - middle) / 0.1
    };
    // 9.51 m/s^2 up to 7.3 m/s.
    assert!((accelerates(3.0) - 9.51).abs() < 0.2, "{}", accelerates(3.0));
    let fast = accelerates(14.0);
    assert!((3.5..5.2).contains(&fast), "{fast}");
}

#[test]
fn longer_steps_take_it_to_the_same_place() {
    let place = |step: Micros| {
        let mut car = f1tenth();
        let start = *car.state();
        while car.time() < Micros(4_000_000) {
            let steering = if car.time() < Micros(2_000_000) { 8.0 } else { -12.0 };
            car.step(&command(steering, 6.0, 0.0), step).unwrap();
        }
        moved(&car, &start)
    };
    let exact = place(Micros(100));
    let (short, long) = ((place(STEP) - exact).norm(), (place(Micros(5_000)) - exact).norm());
    assert!(short < 1e-3, "{short}");
    assert!(long < 0.02, "{long}");
}

/// It lies on its roof, and its wheels have no grip up there.
#[test]
fn a_car_on_its_back_goes_nowhere() {
    let mut car = f1tenth();
    let mut start = *car.state();
    let over = strapdown::nalgebra::UnitQuaternion::from_euler_angles(core::f64::consts::PI, 0.0, 0.0);
    start.attitude = start.attitude * strapdown::Rot::from_raw(over);
    car = FlightDynamics::new(
        *Car::f1tenth().as_ref().unwrap(),
        car.environment().clone(),
        start,
        SVector::zeros(),
        Micros(0),
    )
    .with_ground(*car.ground().unwrap())
    .unwrap();
    drive(&mut car, command(0.0, 0.0, 0.0), 2.0);
    let lies = *car.state();
    drive(&mut car, command(10.0, 30.0, 0.0), 5.0);
    assert!(car.is_on_ground());
    assert!(moved(&car, &lies).norm() < 1e-2, "{}", moved(&car, &lies));
}

#[test]
fn it_carries_the_sensors_of_an_aircraft() {
    let mut errors = SensorErrors::new(ImuErrors::bmi088());
    errors.gnss = Some(GnssErrors::zed_f9p_rtk());
    errors.baro = Some(BaroErrors::bmp388());
    errors.mag = Some(MagErrors::rm3100());
    let sensors = SensorSuite::new(errors, Seed::single(1)).unwrap();
    let mut simulator =
        Simulator::new(f1tenth(), sensors, CarActuators::default(), SimulatorConfig::default()).unwrap();
    let mut counts = [0_u32; 4];
    simulator.command(&command(10.0, 1.0, 0.0)).unwrap();
    while simulator.time() < Micros(2_000_000) {
        while let Some(event) = simulator.next().unwrap() {
            match event.sample {
                SensorSample::Imu(_) => counts[0] += 1,
                SensorSample::Gnss(_) => counts[1] += 1,
                SensorSample::Baro(_) => counts[2] += 1,
                SensorSample::Mag(_) => counts[3] += 1,
                _ => {}
            }
        }
        simulator.advance(Micros(simulator.time().0 + 4_000)).unwrap();
    }
    assert!(counts.iter().all(|count| *count > 5), "{counts:?}");
    assert!(simulator.is_on_ground());
}

/// Such numbers make no sense, but they must not stop the program with a panic.
#[test]
fn commands_and_limits_that_make_no_sense_do_not_panic() {
    let car = Car {
        max_steering: Angle::new::<angle::radian>(f64::NAN),
        max_drive: Force::new::<force::newton>(-1.0),
        ..Car::f1tenth().unwrap()
    };
    let mut dynamics = standing(&car);
    let refused = (0..100).any(|_| dynamics.step(&command(f64::NAN, f64::NAN, f64::NAN), STEP).is_err());
    assert!(refused);
}

#[test]
fn the_ground_carries_its_wheels_and_says_how_they_move() {
    let mut car = f1tenth();
    drive_at(&mut car, 2.0, 0.0, 3.0);
    let conditions = car.conditions().unwrap();
    let contacts: Vec<_> = Car::f1tenth()
        .unwrap()
        .contact_points()
        .filter_map(|point| {
            let contact = point.touch(&conditions);
            assert_eq!(contact.is_some(), point.is_wheel, "only the wheels touch");
            contact
        })
        .collect();
    let load: f64 = contacts.iter().map(|contact| contact.push.value).sum();
    assert!((load - 3.74 * GRAVITY).abs() < 0.01, "{load}");
    for contact in contacts {
        let off = contact.velocity.si() - Vector3::new(2.0, 0.0, 0.0);
        assert!(off.norm() < 1e-3, "{off}");
    }
}
