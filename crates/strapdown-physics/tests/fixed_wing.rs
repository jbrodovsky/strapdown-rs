//! The Aerosonde: its loads against numbers worked out by hand, its steady flight and how it moves about that.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

mod trim;

use core::f64::consts::PI;

use strapdown::nalgebra::{Matrix3, SVector, UnitQuaternion, Vector3, Vector4};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Mass, Velocity};
use strapdown::uom::si::{angle, angular_velocity, force, length, mass, torque, velocity};
use strapdown::{
    AngularRate, Body, Geodetic, LatitudeLongitude, LinearAcceleration, LinearVelocity, Micros, RollPitchHeading, Rot,
    Vec3, earth_rate, standard_atmosphere,
};
use strapdown_physics::{
    Aerosonde, AirRelative, Airframe, BodyState, Conditions, Earth, Environment, FixedWingActuators, FlightDynamics,
    Loads, Wind,
};

use trim::{GRAVITY, HEIGHT, Trim, trim};

/// The step that the simulator takes by default.
const STEP: Micros = Micros(1_000);
/// Of the wing, in m^2.
const WING_AREA: f64 = 0.55;

// Helpers.

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn meters_per_second(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

fn aerosonde() -> Aerosonde {
    Aerosonde::new().unwrap()
}

/// The surfaces in degrees.
fn controls(elevator: f64, aileron: f64, rudder: f64, throttle: f64) -> FixedWingActuators {
    FixedWingActuators {
        elevator: degrees(elevator),
        aileron: degrees(aileron),
        rudder: degrees(rudder),
        throttle,
    }
}

/// The velocity through the air at `speed` in m/s, with the two angles in degrees.
fn through_air(speed: f64, angle_of_attack: f64, sideslip: f64) -> Vector3<f64> {
    let (alpha, beta) = (angle_of_attack.to_radians(), sideslip.to_radians());
    Vector3::new(alpha.cos() * beta.cos(), beta.sin(), alpha.sin() * beta.cos()) * speed
}

/// The conditions of a body that moves through the air like this, and turns at this rate.
fn turning_in(air: AirRelative, rate: Vec3<Body, AngularRate>) -> Conditions {
    Conditions {
        body: BodyState {
            position: Vec3::zeros(),
            velocity: Vec3::zeros(),
            attitude: Rot::from_raw(UnitQuaternion::identity()),
            rate,
        },
        air,
        ground: None,
        water: None,
    }
}

/// The conditions of a body at rest at sea level.
fn still_air() -> Conditions {
    let air = AirRelative {
        velocity: Vec3::zeros(),
        air: standard_atmosphere(meters(0.0)).unwrap(),
    };
    turning_in(air, Vec3::zeros())
}

/// The force in N and the torque in N m at sea level, with a `velocity` through the air in m/s, a `rate` in rad/s
/// and actuators that everything has caught up with.
fn loads(velocity: Vector3<f64>, rate: [f64; 3], actuators: &FixedWingActuators) -> (Vector3<f64>, Vector3<f64>) {
    let [x, y, z] = rate;
    let rate = Vec3::<Body, AngularRate>::forward_right_down::<angular_velocity::radian_per_second>(x, y, z);
    let air = AirRelative {
        velocity: Vec3::<Body, LinearVelocity>::from_si(velocity),
        air: standard_atmosphere(meters(0.0)).unwrap(),
    };
    let conditions = turning_in(air, rate);
    let Loads { force, torque } = aerosonde().loads(&Aerosonde::settled(actuators), &conditions);
    (force.get::<force::newton>(), torque.get::<torque::newton_meter>())
}

/// A flat Earth that stands still, below the place where the equator meets the zero meridian. Up is the first
/// axis. The air is the same at every height, so that a climb is steady too.
fn flat_earth() -> Earth {
    Earth {
        rate: AngularVelocity::new::<angular_velocity::radian_per_second>(0.0),
        gravity: |_| Vec3::<_, LinearAcceleration>::from_si(Vector3::new(-GRAVITY, 0.0, 0.0)),
        height: |_| Ok(meters(HEIGHT)),
        is_local: false,
    }
}

/// A place by its latitude and longitude in degrees and its height in m.
fn at(latitude: f64, longitude: f64, height: f64) -> Geodetic {
    let below = LatitudeLongitude {
        latitude: degrees(latitude),
        longitude: degrees(longitude),
    };
    Geodetic::new(below, meters(height)).unwrap()
}

/// The place on the [`flat_earth`] where the flights start.
fn origin() -> Geodetic {
    at(0.0, 0.0, HEIGHT)
}

/// 45 degrees north and 10 degrees east on the real Earth.
fn place(height: f64) -> Geodetic {
    at(45.0, 10.0, height)
}

fn fly(earth: Earth, start: BodyState, lag: Vector4<f64>) -> FlightDynamics<Aerosonde, 4> {
    let calm = Environment {
        earth,
        wind: Wind::Calm,
        magnetic_field: Vec3::zeros(),
    };
    FlightDynamics::new(aerosonde(), calm, start, lag, Micros(0))
}

/// The flight `trim` over the [`flat_earth`].
fn fly_over_flat_earth(trim: &Trim) -> FlightDynamics<Aerosonde, 4> {
    fly(
        flat_earth(),
        trim.start(&origin(), degrees(0.0), &flat_earth()),
        trim.lag,
    )
}

fn steps(dynamics: &mut FlightDynamics<Aerosonde, 4>, actuators: &FixedWingActuators, seconds: u32) {
    for _ in 0..seconds {
        for _ in 0..1_000 {
            dynamics.step(actuators, STEP).unwrap();
        }
    }
}

/// Straight ahead and level.
fn level(airspeed: f64) -> Trim {
    trim(meters_per_second(airspeed), degrees(0.0), None)
}

/// The angle of attack in rad, and the speed through the air in m/s.
fn airflow(dynamics: &FlightDynamics<Aerosonde, 4>) -> (f64, f64) {
    let velocity = *dynamics.air().unwrap().velocity.si();
    (velocity.z.atan2(velocity.x), velocity.norm())
}

// The mass. Steady flight doesn't show a wrong inertia.

#[test]
fn the_aircraft_has_the_published_mass_and_inertia() {
    let aircraft = aerosonde();
    let properties = aircraft.mass(&SVector::zeros()).unwrap();
    assert_eq!(properties.mass(), Mass::new::<mass::kilogram>(11.0));
    // The product of inertia of the forward and the down axis has a minus sign in the matrix.
    let inertia = Matrix3::new(0.8244, 0.0, -0.1204, 0.0, 1.135, 0.0, -0.1204, 0.0, 1.759);
    assert_eq!(properties.inertia_kg_m2(), &inertia);
}

// The loads.

#[track_caller]
fn assert_near(found: Vector3<f64>, expected: [f64; 3]) {
    let expected = Vector3::from(expected);
    assert!(
        (found - expected).amax() < 2e-3,
        "found {found:?}, expected {expected:?}"
    );
}

/// Straight ahead at 25 m/s with 4 degrees of angle of attack and a throttle of 0.8.
///
/// ```text
/// pressure times area         0.5 * 1.225 * 25^2 * 0.55                    = 210.547 N
/// lift                        0.23 + 5.61 * 0.069813                       = 0.62165  -> 130.887 N
/// drag                        0.043 + 0.62165^2 / (pi * 0.9 * 15.2445)     = 0.051966 ->  10.941 N
/// pitch                       0.0135 - 2.74 * 0.069813                     = -0.17779 ->  -7.110 N m
/// speed along the propeller   25 cos(4)                                    = 24.9391 m/s
/// torque constant             60 / (2 pi * 145)                            = 0.0658574 N m/A
/// motor and propeller         2.16748e-4 n^2 + 0.659009 n - 57.267 = 0     -> n = 84.544 per second
/// thrust                      1.225 * 0.508^4 * (0.09357 n^2 - 0.06044 n * 49.093 - 0.1079 * 49.093^2) = 12.882 N
/// torque of the propeller     1.225 * 0.508^5 * (0.00523 n^2 + 0.00497 n * 49.093 - 0.01664 * 49.093^2) = 0.7421 N m
/// ```
///
/// Lift and drag, turned to the body's axes by 4 degrees, and the thrust give the force.
#[test]
fn straight_flight_has_the_loads_worked_out_by_hand() {
    let (force, torque) = loads(through_air(25.0, 4.0, 0.0), [0.0; 3], &controls(0.0, 0.0, 0.0, 0.8));
    assert_near(force, [11.0977, 0.0, -131.3312]);
    assert_near(torque, [-0.7421, -7.1100, 0.0]);
}

/// Everything at once at 30 m/s: 2 degrees of angle of attack, 5 of sideslip, rates of 0.5, 0.2 and -0.3 rad/s,
/// the elevator at -3, the aileron at 5 and the rudder at -4 degrees, and a throttle of 0.9.
///
/// ```text
/// pressure times area   303.1875 N    chord / 2V   0.00316567 s    span / 2V   0.04826 s
/// lift          0.42583 + 7.95 * 0.00063313 - 0.13 * 0.05236                              =  0.42405
/// drag          0.043 + 0.42583^2 / 43.103 + 0.0135 * 0.05236                             =  0.047914
/// pitch         0.0135 - 2.74 * 0.034907 - 38.21 * 0.00063313 + 0.99 * 0.05236            = -0.054500
/// side          -0.83 * 0.087266 + 0.075 * 0.087266 - 0.19 * 0.069813                     = -0.079151
/// roll          -0.13 * 0.087266 - 0.51 * 0.02413 - 0.25 * 0.014478 + 0.17 * 0.087266 - 0.0024 * 0.069813
///                                                                                         = -0.0126027
/// yaw            0.073 * 0.087266 - 0.069 * 0.02413 + 0.095 * 0.014478 - 0.011 * 0.087266 + 0.069 * 0.069813
///                                                                                         =  0.0099381
/// propeller     29.8676 m/s along it, 95.281 turns per second, 11.2497 N and 0.73773 N m
/// ```
#[test]
fn a_turn_with_sideslip_has_the_loads_worked_out_by_hand() {
    let actuators = controls(-3.0, 5.0, -4.0, 0.9);
    let (force, torque) = loads(through_air(30.0, 2.0, 5.0), [0.5, 0.2, -0.3], &actuators);
    assert_near(force, [1.2186, -23.9975, -128.9961]);
    assert_near(torque, [-11.8018, -3.1385, 8.7247]);
}

/// Far past the stall at 15 m/s, with 60 degrees of angle of attack and the throttle closed. Lift and drag are those
/// of a flat plate, and the pitching torque follows the sine of the angle.
///
/// ```text
/// pressure times area   75.7969 N
/// lift                  2 sin(60)^2 cos(60)                   = 0.75
/// drag                  0.043 + 2 sin(60)^3                   = 1.34204
/// pitch                 0.0135 - 2.74 sin(60)                 = -2.35941
/// propeller             7.5 m/s along it, which hardly turns it: -1.9244 N and -0.15007 N m
/// ```
#[test]
fn a_stalled_aircraft_has_the_loads_worked_out_by_hand() {
    let (force, torque) = loads(through_air(15.0, 60.0, 0.0), [0.0; 3], &controls(0.0, 0.0, 0.0, 0.0));
    assert_near(force, [-3.5540, 0.0, -116.5179]);
    assert_near(torque, [0.1501, -33.9681, 0.0]);
}

/// At rest with full throttle, the propeller alone pushes:
/// `2.16748e-4 n^2 + 0.648829 n - 69.5224 = 0` gives 103.565 turns per second, and 0.09357 and 0.00523 of
/// `1.225 n^2 0.508^4` and `1.225 n^2 0.508^5` are 81.875 N and 2.3248 N m.
#[test]
fn at_rest_only_the_propeller_pushes() {
    let full = controls(20.0, 20.0, 20.0, 1.0);
    for rate in [[0.0; 3], [3.0, -2.0, 1.0]] {
        let (force, torque) = loads(Vector3::zeros(), rate, &full);
        assert_near(force, [81.8751, 0.0, 0.0]);
        assert_near(torque, [-2.3248, 0.0, 0.0]);
    }
    // Nothing turns without throttle.
    let (force, torque) = loads(Vector3::zeros(), [0.0; 3], &controls(0.0, 0.0, 0.0, 0.0));
    assert_eq!((force, torque), (Vector3::zeros(), Vector3::zeros()));
}

#[test]
fn lift_falls_past_the_stall() {
    // With what the propeller adds to it, which is little.
    let lift = |angle_of_attack: f64| {
        let closed = controls(0.0, 0.0, 0.0, 0.0);
        let (force, _) = loads(through_air(20.0, angle_of_attack, 0.0), [0.0; 3], &closed);
        let (sine, cosine) = angle_of_attack.to_radians().sin_cos();
        force.x * sine - force.z * cosine
    };
    let best = (0..90)
        .max_by(|a, b| lift(f64::from(*a)).total_cmp(&lift(f64::from(*b))))
        .unwrap();
    // The stall is centred on 0.47 rad, 27 degrees.
    assert!((20..27).contains(&best), "most lift at {best} degrees");
    assert!(lift(35.0) < lift(f64::from(best)) / 3.0);
    // The same upside down.
    assert!(lift(-35.0) > lift(-f64::from(best)) / 3.0);
}

#[test]
fn the_surfaces_turn_the_aircraft_as_their_docs_say() {
    let torque = |actuators| loads(through_air(25.0, 3.0, 0.0), [0.0; 3], &actuators).1;
    let without = torque(controls(0.0, 0.0, 0.0, 0.8));
    assert!(
        torque(controls(1.0, 0.0, 0.0, 0.8)).y < without.y,
        "elevator down, nose down"
    );
    assert!(
        torque(controls(0.0, 1.0, 0.0, 0.8)).x > without.x,
        "aileron, to the right"
    );
    assert!(
        torque(controls(0.0, 0.0, 1.0, 0.8)).z < without.z,
        "rudder to the left, nose to the left"
    );
}

#[test]
fn a_demand_past_a_limit_has_the_effect_of_the_limit() {
    let limits = [
        (controls(90.0, -90.0, 31.0, 1.5), controls(30.0, -30.0, 30.0, 1.0)),
        (controls(-31.0, 90.0, -90.0, -0.5), controls(-30.0, 30.0, -30.0, 0.0)),
    ];
    let still = still_air();
    for (past, limit) in limits {
        assert_eq!(Aerosonde::settled(&past), Aerosonde::settled(&limit));
        let lag = Vector4::new(0.1, 0.2, -0.1, 0.5);
        let rate = |actuators| aerosonde().state_rate(&lag, actuators, &still);
        assert_eq!(rate(&past), rate(&limit));
    }
    let within = controls(29.0, -29.0, 12.0, 0.99);
    let radians = [within.elevator, within.aileron, within.rudder].map(|surface| surface.get::<angle::radian>());
    assert_eq!(
        Aerosonde::settled(&within),
        Vector4::new(radians[0], radians[1], radians[2], 0.99)
    );
}

/// After one time constant, 1 - 1/e of the way is done: 20 ms for the surfaces and 100 ms for the throttle.
#[test]
fn surfaces_and_motor_lag() {
    let start = level(25.0);
    let wanted = controls(10.0, -10.0, 5.0, 1.0);
    let still = still_air();
    for (milliseconds, lagging) in [(20, 0..3), (100, 3..4)] {
        let mut lag = start.lag;
        for _ in 0..milliseconds * 100 {
            lag += aerosonde().state_rate(&lag, &wanted, &still) * 1e-5;
        }
        for index in lagging {
            let done = (lag[index] - start.lag[index]) / (Aerosonde::settled(&wanted)[index] - start.lag[index]);
            assert!((done - 0.632).abs() < 1e-3, "number {index} has done {done}");
        }
    }
}

// Every angle and speed.

/// Every ten degrees of angle of attack and sideslip.
fn every_angle() -> impl Iterator<Item = (f64, f64)> {
    (-18..=18).flat_map(|alpha| (-9..=9).map(move |beta| (f64::from(alpha) * 10.0, f64::from(beta) * 10.0)))
}

#[test]
fn the_loads_stay_within_bounds_at_every_angle_and_speed() {
    for speed in [0.0, 1e-12, 1e-3, 1.0, 10.0, 40.0] {
        for (alpha, beta) in every_angle() {
            for [sign, throttle] in [[1.0, 0.0], [-1.0, 0.0], [1.0, 1.0], [-1.0, 1.0]] {
                let actuators = controls(sign * 30.0, sign * 30.0, sign * 30.0, throttle);
                let rate = [3.0 * sign, -3.0, 3.0];
                let (force, torque) = loads(through_air(speed, alpha, beta), rate, &actuators);
                // The largest coefficients are 2.5 for the lift at the stall, 2 for a flat plate and 1.5 for the
                // side, so all of them together stay under 4. The damping has up to 3.2 N m for each m/s. The
                // propeller has at most 82 N and 2.4 N m.
                let force_scale = 0.5 * 1.225 * speed * speed * WING_AREA;
                let most = 4.0 * force_scale + 5.0 * speed + 82.0;
                assert!(
                    force.norm() <= most,
                    "{force:?} at {speed} m/s, {alpha} and {beta} degrees"
                );
                assert!(
                    torque.norm() <= most,
                    "{torque:?} at {speed} m/s, {alpha} and {beta} degrees"
                );
            }
        }
    }
}

#[test]
fn without_a_motor_the_air_only_slows_the_aircraft_down() {
    for (alpha, beta) in every_angle() {
        let velocity = through_air(20.0, alpha, beta);
        let (force, _) = loads(velocity, [0.0; 3], &controls(0.0, 0.0, 0.0, 0.0));
        assert!(force.dot(&velocity) < 0.0, "at {alpha} and {beta} degrees");
    }
}

#[test]
fn an_aircraft_that_flies_tail_first_has_no_jump_in_its_loads() {
    let closed = controls(0.0, 0.0, 0.0, 0.0);
    let (over, over_torque) = loads(through_air(20.0, 179.999, 0.0), [0.0; 3], &closed);
    let (under, under_torque) = loads(through_air(20.0, -179.999, 0.0), [0.0; 3], &closed);
    assert!((over - under).amax() < 1e-2, "{over:?} and {under:?}");
    assert!(
        (over_torque - under_torque).amax() < 1e-2,
        "{over_torque:?} and {under_torque:?}"
    );
    // From the side of the wing, the tail turns the nose into the air that comes.
    let pitch = |alpha| loads(through_air(20.0, alpha, 0.0), [0.0; 3], &closed).1.y;
    assert!(pitch(90.0) < 0.0 && pitch(-90.0) > 0.0);
}

/// Let go at rest, 1 km up: with full throttle and level, as from a launcher that gives nothing, and with the
/// motor off and the nose straight up, so that it falls tail first.
#[test]
fn an_aircraft_let_go_at_rest_flies_after_a_while() {
    for (pitch, throttle) in [(0.0, 1.0), (90.0, 0.0), (90.0, 1.0), (-90.0, 0.0)] {
        let angles = RollPitchHeading {
            pitch: degrees(pitch),
            ..RollPitchHeading::default()
        };
        let attitude = place(1_000.0).ned_to_ecef() * Rot::from_roll_pitch_heading(angles);
        let start = BodyState {
            position: place(1_000.0).to_ecef(),
            velocity: Vec3::zeros(),
            attitude,
            rate: attitude.inverse() * earth_rate(),
        };
        let actuators = controls(-7.8, 0.4, -0.1, throttle);
        let mut dynamics = fly(Earth::wgs84(), start, Aerosonde::settled(&actuators));
        steps(&mut dynamics, &actuators, 15);
        let (alpha, speed) = airflow(&dynamics);
        println!(
            "pitch {pitch}, throttle {throttle}: {} degrees, {speed} m/s",
            alpha.to_degrees()
        );
        assert!(
            alpha.abs() < 0.3 && (15.0..60.0).contains(&speed),
            "{alpha} rad, {speed} m/s"
        );
    }
}

// Steady flight.

/// The flights that a controller needs numbers for: airspeed in m/s, climb in degrees and radius of the turn in m.
const FLIGHTS: [(f64, f64, Option<f64>); 5] = [
    (25.0, 0.0, None),
    (30.0, 0.0, None),
    (25.0, 5.0, None),
    (25.0, 0.0, Some(120.0)),
    (25.0, 0.0, Some(-120.0)),
];

/// The steady flight of each of [`FLIGHTS`].
fn trims() -> impl Iterator<Item = Trim> {
    FLIGHTS
        .into_iter()
        .map(|(airspeed, climb, radius)| trim(meters_per_second(airspeed), degrees(climb), radius.map(meters)))
}

/// For each of [`FLIGHTS`]: roll, pitch, angle of attack, elevator, aileron and rudder in degrees, and throttle.
///
/// They come from another program, in Python with SciPy's solver, that was written from the same equations. So this
/// test checks both. A controller takes its numbers from this table.
const STEADY: [[f64; 7]; 5] = [
    [-0.031, 3.086, 3.086, -7.759, 0.361, -0.057, 0.7807],
    [-0.042, 1.379, 1.379, -3.035, 0.336, -0.054, 0.9279],
    [-0.052, 8.039, 3.039, -7.629, 0.592, -0.094, 0.8680],
    [28.333, 3.356, 3.811, -10.594, -0.625, -0.699, 0.7856],
    [-28.390, 3.354, 3.811, -10.595, 1.373, 0.579, 0.7856],
];

#[test]
fn steady_flight_needs_these_attitudes_and_controls() {
    println!("m/s climb radius |   roll  pitch attack | elevator aileron rudder throttle");
    for ((flight, trim), expected) in FLIGHTS.into_iter().zip(trims()).zip(STEADY) {
        let angles = trim.attitude.roll_pitch_heading();
        let controls = trim.actuators;
        let [roll, pitch, attack, elevator, aileron, rudder] = [
            angles.roll,
            angles.pitch,
            trim.angle_of_attack(),
            controls.elevator,
            controls.aileron,
            controls.rudder,
        ]
        .map(|angle| angle.get::<angle::degree>());
        let throttle = controls.throttle;
        println!(
            "{:3} {:5} {:6} | {roll:6.3} {pitch:6.3} {attack:6.3} | {elevator:8.3} {aileron:7.3} {rudder:6.3} {throttle:8.4}",
            flight.0,
            flight.1,
            flight.2.unwrap_or(f64::INFINITY),
        );
        let found = [roll, pitch, attack, elevator, aileron, rudder, 10.0 * throttle];
        for (index, (found, expected)) in found.into_iter().zip(expected).enumerate() {
            let expected = if index == 6 { 10.0 * expected } else { expected };
            assert!(
                (found - expected).abs() < 1e-3,
                "number {index} of {flight:?}: {found}, not {expected}"
            );
        }
        // The aircraft can do it.
        assert_eq!(trim.lag, Aerosonde::settled(&trim.actuators));
    }
}

/// The published motor and battery end the level flight at 32.4 m/s, and the elevator at 16.0 m/s.
#[test]
fn level_flight_has_a_lowest_and_a_highest_airspeed() {
    let throttle = |airspeed| level(airspeed).actuators.throttle;
    assert!(throttle(32.0) < 1.0 && throttle(33.0) > 1.0);
    // The aircraft was said to cruise at 35 m/s. It can't with these numbers.
    assert!((throttle(35.0) - 1.078).abs() < 1e-3, "{}", throttle(35.0));
    let elevator = |airspeed| level(airspeed).actuators.elevator.get::<angle::degree>();
    assert!(elevator(16.2) > -30.0 && elevator(15.8) < -30.0);
}

/// At 25 m/s, full throttle is enough for a climb of 13.8 degrees.
#[test]
fn a_climb_has_a_steepest_angle() {
    let throttle = |climb| trim(meters_per_second(25.0), degrees(climb), None).actuators.throttle;
    assert!(throttle(13.7) < 1.0 && throttle(13.9) > 1.0);
}

/// Over a flat Earth that stands still, the airframe's own part of the matter.
#[test]
fn steady_flight_has_no_acceleration() {
    for trim in trims() {
        let mut dynamics = fly_over_flat_earth(&trim);
        let motion = |dynamics: &FlightDynamics<Aerosonde, 4>| {
            (*dynamics.air().unwrap().velocity.si(), *dynamics.state().rate.si())
        };
        let (velocity, rate) = motion(&dynamics);
        steps(&mut dynamics, &trim.actuators, 1);
        let (velocity_after, rate_after) = motion(&dynamics);
        // Over one second, so in m/s^2 and rad/s^2.
        let off = (velocity_after - velocity).amax().max((rate_after - rate).amax());
        assert!(off < 1e-6, "{off} in {trim:?}");
    }
}

/// A small push at the start stays small for a minute: 1 degree per second of roll and of pitch, over the flat Earth.
/// A bank does grow, but too slowly to matter by then.
///
/// Without the push, rounding would hold even an unstable aircraft in its trim, like a needle on its tip.
///
/// **Over the real Earth, these trims are up to 3 m off after a minute, without any push.** They are for a flat Earth
/// that stands still, so they leave out the local gravity, the Coriolis force and the turning of the level plane.
#[test]
fn a_small_push_stays_small_for_a_minute_without_control() {
    for trim in [level(25.0), level(30.0)] {
        for push in [1.0, -1.0] {
            let mut start = trim.start(&origin(), degrees(0.0), &flat_earth());
            start.rate = start.rate + Vec3::forward_right_down::<angular_velocity::degree_per_second>(push, push, 0.0);
            let mut dynamics = fly(flat_earth(), start, trim.lag);
            for second in 1..=60 {
                steps(&mut dynamics, &trim.actuators, 1);
                // Up is the first axis.
                let off = (dynamics.state().position - start.position).si().x;
                assert!(off.abs() < 1.0, "{off} m after {second} s with a push of {push}");
            }
        }
    }
}

// How it moves about steady flight.

/// The swing of the nose about the path at 25 m/s, from the coefficients:
///
/// ```text
/// lift turns the path     208.53 N * (5.61 + 0.05) / (11 kg * 25 m/s)               = 4.29 per second
/// damping of the pitch    1.2133 * 25 * 0.55 / 4 * 0.18994^2 * 38.21 / 1.135        = 5.07 per second
/// stiffness               208.53 N * 0.18994 m * 2.74 / 1.135 kg m^2                = 95.6 per second^2
/// it dies out with        (4.29 + 5.07) / 2                                         = 4.68 per second
/// and swings with         sqrt(95.6 + 4.29 * 5.07 - 4.68^2)                         = 9.77 rad/s
/// ```
#[test]
fn a_kick_in_pitch_swings_and_dies_out() {
    let trim = level(25.0);
    let mut start = trim.start(&origin(), degrees(0.0), &flat_earth());
    start.rate = start.rate + Vec3::forward_right_down::<angular_velocity::degree_per_second>(0.0, 10.0, 0.0);
    let mut dynamics = fly(flat_earth(), start, trim.lag);
    let steady = airflow(&dynamics).0;
    // The angle of attack beyond the steady one, every millisecond for a second.
    let swing: Vec<f64> = (0..1_000)
        .map(|_| {
            dynamics.step(&trim.actuators, STEP).unwrap();
            airflow(&dynamics).0 - steady
        })
        .collect();

    // It starts at zero, so it is back there after each half of a swing.
    let half = swing.iter().position(|off| *off < 0.0).unwrap();
    let whole = half + swing[half..].iter().position(|off| *off > 0.0).unwrap();
    let expected = 1_000.0 * PI / 9.77;
    assert!(
        (half as f64 / expected - 1.0).abs() < 0.05,
        "{half} ms, expected {expected}"
    );
    let largest = |part: &[f64]| part.iter().fold(0.0_f64, |most, off| most.max(off.abs()));
    let kept = largest(&swing[half..whole]) / largest(&swing[..half]);
    let expected = (-4.68 * PI / 9.77_f64).exp();
    assert!((kept / expected - 1.0).abs() < 0.1, "{kept} kept, expected {expected}");
    let left = largest(&swing[900..]) / largest(&swing);
    assert!(left < 0.03, "{left} left after a second");
}
