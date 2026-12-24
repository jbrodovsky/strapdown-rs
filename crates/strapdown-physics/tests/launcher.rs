//! The launcher: an aircraft lies still on its rail, leaves it with the speed and the direction of the rail, and flies.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::{Vector3, Vector4};
use strapdown::uom::si::f64::{Angle, Length, Velocity};
use strapdown::uom::si::{angle, length, velocity};
use strapdown::{
    Ecef, Geodetic, LatitudeLongitude, LinearVelocity, Micros, NavError, Plant, RollPitchHeading, SensorSample,
    SensorSource, Vec3, earth_rate, gravity,
};
use strapdown_physics::{
    Aerosonde, Airframe, BodyState, Conditions, Earth, Environment, FixedWingActuators, FlightDynamics, Ground,
    ImuErrors, Launcher, Loads, MassProperties, Seed, SensorErrors, SensorSuite, Simulator, SimulatorConfig, Wind,
};

/// The step that the simulator takes by default.
const STEP: Micros = Micros(1_000);
/// How long the aircraft is on the rail of [`launcher`] after the launch: `2 length / speed`.
const ON_THE_RAIL: Micros = Micros(300_000);

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// A rail of 3 m that points up by 15 degrees, and to the east-northeast. It ends at 20 m/s.
fn launcher() -> Launcher {
    let below = LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    };
    Launcher {
        place: Geodetic::new(below, meters(101.5)).unwrap(),
        elevation: degrees(15.0),
        course: degrees(60.0),
        length: meters(3.0),
        speed: Velocity::new::<velocity::meter_per_second>(20.0),
    }
}

/// The same with a rail that ends 238.095 ms after the launch, inside a step.
fn uneven_launcher() -> Launcher {
    Launcher {
        length: meters(2.5),
        speed: Velocity::new::<velocity::meter_per_second>(21.0),
        ..launcher()
    }
}

/// Along the rail of [`launcher`], at its speed.
fn launch_velocity() -> Vec3<Ecef, LinearVelocity> {
    let (up, forward) = 15.0_f64.to_radians().sin_cos();
    let (east, north) = 60.0_f64.to_radians().sin_cos();
    let along =
        Vec3::north_east_down::<velocity::meter_per_second>(20.0 * forward * north, 20.0 * forward * east, -20.0 * up);
    launcher().place.ned_to_ecef() * along
}

/// With 8 m/s of wind from the west.
fn windy() -> Environment {
    Environment {
        earth: Earth::wgs84(),
        wind: Wind::Steady(Vec3::north_east_down::<velocity::meter_per_second>(0.0, 8.0, 0.0)),
        magnetic_field: Vec3::zeros(),
    }
}

/// The controls that keep the Aerosonde about level at 25 m/s.
fn cruise() -> FixedWingActuators {
    FixedWingActuators {
        elevator: degrees(-7.8),
        aileron: degrees(0.4),
        rudder: degrees(0.0),
        throttle: 0.8,
    }
}

type Flight = FlightDynamics<Aerosonde, 4>;

/// The Aerosonde on `launcher`, with its motor on.
fn waiting_on(launcher: Launcher) -> Flight {
    let settled = Aerosonde::settled(&cruise());
    FlightDynamics::on_launcher(Aerosonde::new().unwrap(), windy(), launcher, settled, Micros(0)).unwrap()
}

/// Takes steps of `step` until `duration` has passed.
fn pass<F: Airframe<4, Actuators = FixedWingActuators>>(
    flight: &mut FlightDynamics<F, 4>,
    step: Micros,
    duration: Micros,
) {
    for _ in 0..duration.0.checked_div(step.0).unwrap() {
        flight.step(&cruise(), step).unwrap();
    }
}

/// On the Earth's axes, in m/s.
fn speed_between(one: &BodyState, other: &BodyState) -> f64 {
    (one.velocity - other.velocity).norm().value
}

/// In m.
fn apart(one: &BodyState, other: &BodyState) -> f64 {
    (one.position - other.position).norm().value
}

// On the rail.

/// An IMU at rest measures gravity's reaction and the Earth's rate. 60 000 additions round its 589 m/s to 6e-14 each,
/// and its 4.4 mrad to 4e-19.
#[test]
fn an_aircraft_lies_still_until_the_launch() {
    let mut flight = waiting_on(launcher());
    let start = *flight.state();
    let position = launcher().place.to_ecef();
    assert_eq!(start.position, position);
    let angles = (launcher().place.ned_to_ecef().inverse() * start.attitude).roll_pitch_heading();
    let RollPitchHeading { roll, pitch, heading } = angles;
    for (found, expected) in [(roll, 0.0), (pitch, 15.0), (heading, 60.0)] {
        assert!((found - degrees(expected)).abs().value < 1e-12, "{angles:?}");
    }

    pass(&mut flight, STEP, Micros(60_000_000));
    assert_eq!(flight.state().position, start.position);
    assert_eq!(flight.state().velocity, Vec3::zeros());
    let sum = flight.take_increment().unwrap();
    let to_body = start.attitude.inverse();
    let expected = (to_body * gravity(&position)).si() * -60.0;
    let off = (sum.velocity.si() - expected).norm();
    assert!(off < 4e-9, "{off} m/s");
    let expected = (to_body * earth_rate()).si() * 60.0;
    let off = (sum.angle.si() - expected).norm();
    assert!(off < 3e-14, "{off} rad");
}

/// Each step rounds the position to 0.93 nm, which is up to 0.8 nm in all.
#[test]
fn it_leaves_the_rail_with_its_speed_and_direction() {
    let mut flight = waiting_on(launcher());
    let start = *flight.state();
    pass(&mut flight, STEP, Micros(2_000_000));
    flight.launch().unwrap();

    // Halfway in time, it has half the speed and a quarter of the way behind it.
    let way = launch_velocity().si() / 20.0 * 3.0;
    let half = Micros(150_000);
    for (speed, distance) in [(0.5, 0.25), (1.0, 1.0)] {
        pass(&mut flight, STEP, half);
        let now = flight.state();
        let off = (now.velocity.si() - launch_velocity().si() * speed).norm();
        assert!(off < 1e-12, "{off} m/s");
        let off = ((now.position - start.position).si() - way * distance).norm();
        assert!(off < 300.0 * 0.8e-9, "{off} m");
        let turned = (start.attitude.inverse() * now.attitude).raw().angle();
        assert!(turned < 1e-12, "{turned} rad");
        assert_eq!(now.rate, start.rate);
    }
    assert_eq!(flight.time(), Micros(2_300_000));

    // Now the air slows it down.
    pass(&mut flight, STEP, STEP);
    assert_ne!(flight.state().velocity.si(), launch_velocity().si());
}

/// It measures what makes it faster, against gravity and the Coriolis acceleration.
#[test]
fn the_imu_feels_the_push_of_the_rail() {
    let mut flight = waiting_on(launcher());
    let start = *flight.state();
    flight.launch().unwrap();
    pass(&mut flight, STEP, ON_THE_RAIL);

    let sum = flight.take_increment().unwrap();
    let way = flight.state().position - start.position;
    // The aircraft gets faster, so on average over the time it is a third of the way along.
    let average = start.position + way / 3.0;
    let from_gravity = gravity(&average).si() * ON_THE_RAIL.as_seconds();
    let from_coriolis = earth_rate().si().cross(way.si()) * -2.0;
    let expected = start.attitude.inverse().raw() * (launch_velocity().si() - from_gravity - from_coriolis);
    let off = (sum.velocity.si() - expected).norm();
    assert!(off < 1e-9, "{off} m/s");
    // That is 20 m/s forward, and the reaction to gravity: up, and back along the rail.
    let rough = Vector3::new(20.0 + 0.76, 0.0, -2.84);
    assert!((sum.velocity.si() - rough).norm() < 0.01, "{:?}", sum.velocity);

    let expected = start.rate.si() * ON_THE_RAIL.as_seconds();
    assert!((sum.angle.si() - expected).norm() < 1e-16, "{:?}", sum.angle);
}

/// With and without motor and wind, it takes the same way.
#[test]
fn the_rail_takes_up_the_forces_of_motor_and_air() {
    let calm = Environment {
        wind: Wind::Calm,
        ..windy()
    };
    let idle = FixedWingActuators::default();
    let aerosonde = Aerosonde::new().unwrap();
    let still = Aerosonde::settled(&idle);
    let mut gliding = FlightDynamics::on_launcher(aerosonde, calm, launcher(), still, Micros(0)).unwrap();
    let mut driven = waiting_on(launcher());
    gliding.launch().unwrap();
    driven.launch().unwrap();
    for _ in 0..300 {
        gliding.step(&idle, STEP).unwrap();
        driven.step(&cruise(), STEP).unwrap();
        assert_eq!(gliding.state(), driven.state());
    }
}

/// One starts with its motor and surfaces at rest, and the other with those of [`cruise`]. The slowest of them lags by
/// 0.1 s, so after 10 s on the rail there is no difference left.
#[test]
fn the_motor_and_the_surfaces_follow_their_commands_on_the_rail() {
    let aerosonde = Aerosonde::new().unwrap();
    let still = Aerosonde::settled(&FixedWingActuators::default());
    let from_still = FlightDynamics::on_launcher(aerosonde, windy(), launcher(), still, Micros(0)).unwrap();
    let fly = |mut flight: Flight| {
        pass(&mut flight, STEP, Micros(10_000_000));
        flight.launch().unwrap();
        pass(&mut flight, STEP, Micros(1_300_000));
        *flight.state()
    };
    let off = apart(&fly(from_still), &fly(waiting_on(launcher())));
    assert!(off < 1e-6, "{off} m");
}

// Off the rail.

/// The aircraft gets no push, only another acceleration: 6.8 g on the rail, and at most 2 g after it.
#[test]
fn the_flight_goes_on_without_a_jump() {
    let mut flight = waiting_on(launcher());
    flight.launch().unwrap();
    pass(&mut flight, STEP, Micros(290_000));
    let step = STEP.as_seconds();
    for _ in 0..20 {
        let before = *flight.state();
        let acceleration = if flight.time() < ON_THE_RAIL { 67.0 } else { 20.0 };
        flight.step(&cruise(), STEP).unwrap();
        let after = flight.state();
        assert!(speed_between(&before, after) < acceleration * step);
        let mean = (before.velocity + after.velocity) * 0.5;
        let off = (after.position - before.position).si() - mean.si() * step;
        assert!(off.norm() < 1e-7, "{off:?} m");
        let turned = (before.attitude.inverse() * after.attitude).raw().angle();
        assert!(turned < 1e-3, "{turned} rad");
    }
}

/// Were the aircraft let go at the beginning of the step in which the rail ends, it would be 8 mm/s too slow, and at
/// the end of that step 80 mm/s too fast. After a second, it would be off by 6 mm or more.
///
/// The short steps round the position 20 000 times by up to 0.8 nm.
#[test]
fn a_rail_can_end_in_the_middle_of_a_step() {
    let fly = |step| {
        let mut flight = waiting_on(uneven_launcher());
        flight.launch().unwrap();
        pass(&mut flight, step, Micros(1_000_000));
        *flight.state()
    };
    let (default, fine) = (fly(STEP), fly(Micros(50)));
    let off = apart(&default, &fine);
    assert!(off < 20_000.0 * 0.8e-9, "{off} m");
}

/// Launched low and with its motor off, the aircraft comes down on its belly and slides to a stop.
#[test]
fn an_aircraft_that_is_launched_over_ground_can_land_on_it() {
    let low = Launcher {
        elevation: degrees(0.0),
        ..launcher()
    };
    let idle = FixedWingActuators::default();
    let mut flight = FlightDynamics::on_launcher(
        Aerosonde::new().unwrap(),
        windy(),
        low,
        Aerosonde::settled(&idle),
        Micros(0),
    )
    .unwrap()
    .with_ground(Ground::grass(meters(100.0)))
    .unwrap();
    flight.launch().unwrap();
    for _ in 0..20_000 {
        flight.step(&idle, STEP).unwrap();
    }
    assert!(flight.state().velocity.norm().value < 1e-6);
    let height = Geodetic::from_ecef(&flight.state().position).unwrap().height();
    assert!((height - meters(100.1)).abs() < meters(0.1), "{height:?}");
}

// Errors.

#[test]
fn only_an_aircraft_that_waits_on_a_launcher_can_be_launched() {
    let nothing_waits = Err(NavError::Invalid {
        what: "launch: no aircraft waits on a launcher",
    });
    let mut flight = waiting_on(launcher());
    assert_eq!(flight.launch(), Ok(()));
    assert_eq!(flight.launch(), nothing_waits);
    pass(&mut flight, STEP, Micros(150_000));
    assert_eq!(flight.launch(), nothing_waits);
    pass(&mut flight, STEP, Micros(1_000_000));
    assert_eq!(flight.launch(), nothing_waits);

    let start = *flight.state();
    let settled = Aerosonde::settled(&cruise());
    let mut free = FlightDynamics::new(Aerosonde::new().unwrap(), windy(), start, settled, Micros(0));
    assert_eq!(free.launch(), nothing_waits);
}

/// The error of an aircraft on this launcher.
fn refused(launcher: Launcher) -> NavError {
    let settled = Aerosonde::settled(&cruise());
    FlightDynamics::on_launcher(Aerosonde::new().unwrap(), windy(), launcher, settled, Micros(0))
        .map(|_| ())
        .unwrap_err()
}

#[test]
fn a_launcher_that_makes_no_sense_is_refused_by_name() {
    let elevation = |number| {
        refused(Launcher {
            elevation: degrees(number),
            ..launcher()
        })
    };
    let what = "launcher: elevation";
    assert_eq!(elevation(91.0), NavError::Invalid { what });
    assert_eq!(elevation(-91.0), NavError::Invalid { what });
    assert_eq!(elevation(f64::NAN), NavError::NonFinite { what });

    let course = |number| {
        refused(Launcher {
            course: degrees(number),
            ..launcher()
        })
    };
    let what = "launcher: course";
    assert_eq!(course(f64::NAN), NavError::NonFinite { what });

    let length = |number| {
        refused(Launcher {
            length: meters(number),
            ..launcher()
        })
    };
    let what = "launcher: length";
    assert_eq!(length(0.0), NavError::Invalid { what });
    assert_eq!(length(-3.0), NavError::Invalid { what });
    assert_eq!(length(f64::NAN), NavError::NonFinite { what });

    let speed = |number| {
        refused(Launcher {
            speed: Velocity::new::<velocity::meter_per_second>(number),
            ..launcher()
        })
    };
    let what = "launcher: speed";
    assert_eq!(speed(0.0), NavError::Invalid { what });
    assert_eq!(speed(-20.0), NavError::Invalid { what });
    assert_eq!(speed(f64::INFINITY), NavError::NonFinite { what });
}

/// The steps before the launch, on the rail, across its end and after it.
#[test]
fn a_step_that_fails_changes_nothing() {
    let not_a_number = FixedWingActuators {
        throttle: f64::NAN,
        ..cruise()
    };
    let mut flight = waiting_on(uneven_launcher());
    for steps_to_the_next in [10, 100, 138, 5, 1] {
        let before = format!("{flight:?}");
        assert!(flight.step(&not_a_number, STEP).is_err());
        assert_eq!(format!("{flight:?}"), before);
        if flight.time() == Micros(10_000) {
            flight.launch().unwrap();
        }
        for _ in 0..steps_to_the_next {
            flight.step(&cruise(), STEP).unwrap();
        }
    }
}

/// An Aerosonde whose loads aren't finite.
#[derive(Debug)]
struct Broken(Aerosonde);

impl Airframe<4> for Broken {
    type Actuators = FixedWingActuators;

    fn mass(&self, states: &Vector4<f64>) -> Result<MassProperties, NavError> {
        self.0.mass(states)
    }

    fn state_rate(
        &self,
        states: &Vector4<f64>,
        actuators: &FixedWingActuators,
        conditions: &Conditions,
    ) -> Vector4<f64> {
        self.0.state_rate(states, actuators, conditions)
    }

    fn loads(&self, _: &Vector4<f64>, _: &Conditions) -> Loads {
        Loads {
            force: Vec3::from_si(Vector3::repeat(f64::NAN)),
            torque: Vec3::zeros(),
        }
    }
}

/// The rail holds the aircraft whatever its loads are. So loads that aren't finite are an error only at the end of the
/// rail, after the first part of the step has gone well.
#[test]
fn a_step_that_fails_after_the_rail_changes_nothing() {
    let settled = Aerosonde::settled(&cruise());
    let broken = Broken(Aerosonde::new().unwrap());
    let mut flight = FlightDynamics::on_launcher(broken, windy(), uneven_launcher(), settled, Micros(0)).unwrap();
    flight.launch().unwrap();
    pass(&mut flight, STEP, Micros(238_000));
    let before = format!("{flight:?}");
    assert!(flight.step(&cruise(), STEP).is_err());
    assert_eq!(format!("{flight:?}"), before);
}

// In the simulator.

/// As a mission does it: align while the aircraft lies still, and then launch.
#[test]
fn a_program_launches_the_aircraft_when_it_is_ready() {
    let sensors = SensorSuite::new(SensorErrors::new(ImuErrors::perfect()), Seed::single(1)).unwrap();
    let mut simulator = Simulator::new(waiting_on(launcher()), sensors, cruise(), SimulatorConfig::default()).unwrap();
    let mut speeds = Vec::new();
    while simulator.time() < Micros(1_400_000) {
        if simulator.time() == Micros(1_000_000) {
            simulator.launch().unwrap();
        }
        let next = simulator.time().0.checked_add(4_000).unwrap();
        simulator.advance(Micros(next)).unwrap();
        while let Some(event) = simulator.next().unwrap() {
            if let SensorSample::Imu(sample) = event.sample {
                speeds.push(sample.velocity.si().x);
            }
        }
    }
    // Forward, it feels a part of gravity's reaction, and then 6.8 g more for 0.3 s.
    let lying = 9.8 * 15.0_f64.to_radians().sin() * 0.004;
    let pushed = lying + 400.0 / 6.0 * 0.004;
    let (before, after) = speeds.split_at(250);
    let (on_the_rail, flying) = after.split_at(75);
    assert!(before.iter().all(|speed| (speed - lying).abs() < 1e-4), "{before:?}");
    assert!(
        on_the_rail.iter().all(|speed| (speed - pushed).abs() < 1e-4),
        "{on_the_rail:?}"
    );
    assert!(flying.iter().all(|speed| speed.abs() < 0.02), "{flying:?}");
    assert!(simulator.launch().is_err());
}
