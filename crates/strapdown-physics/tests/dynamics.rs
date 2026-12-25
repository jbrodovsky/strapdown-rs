//! The rigid body, checked against what physics says about it and against the mechanization of `strapdown`.
//!
//! Two small airframes are enough: a body with a motor and drag, and one that shakes itself.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::{Matrix3, UnitQuaternion, Vector1, Vector2, Vector3, Vector4};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Mass, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, mass, velocity};
use strapdown::{
    Body, Geodetic, ImuIncrement, LatitudeLongitude, LinearVelocity, Micros, Motion, NavError, NavState, NavState15,
    Ned, RollPitchHeading, Rot, Vec3, earth_rate, gravity, mechanize,
};
use strapdown_physics::{
    Airframe, BodyState, Conditions, Earth, Environment, FlightDynamics, GustConditions, Gusts, Loads, MassProperties,
    Multirotor, Seed, Wind,
};

/// The step that the simulator takes by default.
const STEP: Micros = Micros(1_000);
/// In rad/s.
const EARTH_RATE: f64 = 7.292_115e-5;

// Airframes.

/// A body with drag, and with a motor that pushes and twists it.
///
/// The actuator is the setting of the motor, and the one lag state is what the motor does. At 1 it gives `full`.
#[derive(Clone, Copy)]
struct Pushed {
    mass: MassProperties,
    full: Loads,
    /// In N for each m/s.
    drag: f64,
}

impl Airframe<1> for Pushed {
    type Actuators = f64;

    fn mass(&self, _: &Vector1<f64>) -> Result<MassProperties, NavError> {
        Ok(self.mass)
    }

    fn state_rate(&self, lag: &Vector1<f64>, setting: &f64, _: &Conditions) -> Vector1<f64> {
        // A time constant of 0.2 s.
        Vector1::new((setting - lag.x) / 0.2)
    }

    fn loads(&self, lag: &Vector1<f64>, conditions: &Conditions) -> Loads {
        Loads {
            force: self.full.force * lag.x + Vec3::from_si(conditions.air.velocity.si() * -self.drag),
            torque: self.full.torque * lag.x,
        }
    }
}

/// A body that shakes itself three times a second, held up against its weight.
///
/// Its lag states are the cosine and the sine of the shaking. The axis of its rate goes round the forward and
/// the right axis with them, which is coning, and so does a part of its force.
struct Shaken {
    mass: MassProperties,
}

impl Shaken {
    /// The shaking, in rad/s.
    const FREQUENCY: f64 = 3.0 * core::f64::consts::TAU;
    /// The rate about the axis that goes round, in rad/s.
    const RATE: f64 = 2.0;

    /// Where the shaking starts.
    fn start() -> Vector2<f64> {
        Vector2::new(1.0, 0.0)
    }
}

impl Airframe<2> for Shaken {
    type Actuators = ();

    fn mass(&self, _: &Vector2<f64>) -> Result<MassProperties, NavError> {
        Ok(self.mass)
    }

    fn state_rate(&self, lag: &Vector2<f64>, (): &(), _: &Conditions) -> Vector2<f64> {
        Vector2::new(-lag.y, lag.x) * Self::FREQUENCY
    }

    fn loads(&self, lag: &Vector2<f64>, _: &Conditions) -> Loads {
        let (cosine, sine) = (lag.x, lag.y);
        let angular_acceleration = Vector3::new(-sine, cosine, 0.0) * (Self::RATE * Self::FREQUENCY);
        // In m/s^2.
        let specific_force = Vector3::new(4.0 * cosine, 4.0 * sine, 4.0 * sine - 9.8);
        Loads {
            force: Vec3::from_si(specific_force * self.mass.mass().get::<mass::kilogram>()),
            torque: Vec3::from_si(self.mass.inertia_kg_m2() * angular_acceleration),
        }
    }
}

// Helpers.

fn kilograms(number: f64) -> Mass {
    Mass::new::<mass::kilogram>(number)
}

/// Two kilograms that turn equally well about every axis.
fn ball() -> MassProperties {
    MassProperties::new(kilograms(2.0), Matrix3::identity() * 0.02).unwrap()
}

/// Two kilograms that turn differently about every axis, none of which is a principal axis.
fn uneven() -> MassProperties {
    let inertia = Matrix3::new(0.02, -0.003, 0.001, -0.003, 0.05, 0.002, 0.001, 0.002, 0.06);
    MassProperties::new(kilograms(2.0), inertia).unwrap()
}

/// A force in N and a torque in N m.
fn loads(force: [f64; 3], torque: [f64; 3]) -> Loads {
    Loads {
        force: Vec3::from_si(force.into()),
        torque: Vec3::from_si(torque.into()),
    }
}

fn no_loads() -> Loads {
    loads([0.0; 3], [0.0; 3])
}

/// A body that nothing but gravity acts on.
fn free(mass: MassProperties) -> Pushed {
    Pushed {
        mass,
        full: no_loads(),
        drag: 0.0,
    }
}

/// A body with a drag of 1 m/s^2 for each m/s.
fn draggy() -> Pushed {
    Pushed {
        drag: 2.0,
        ..free(ball())
    }
}

fn environment(wind: Wind) -> Environment {
    Environment {
        earth: Earth::wgs84(),
        wind,
        magnetic_field: Vec3::zeros(),
    }
}

fn wind(north: f64, east: f64, down: f64) -> Vec3<Ned, LinearVelocity> {
    Vec3::north_east_down::<velocity::meter_per_second>(north, east, down)
}

/// Light turbulence, 50 m up.
fn gusts(seed: u64) -> Wind {
    let conditions = GustConditions {
        mean: wind(5.0, 0.0, 0.0),
        speed_at_20_feet: Velocity::new::<velocity::meter_per_second>(7.5),
        height_above_ground: Length::new::<length::meter>(50.0),
        airspeed: Velocity::new::<velocity::meter_per_second>(15.0),
    };
    Wind::Gusts(Gusts::new(conditions, Seed::single(seed)).unwrap())
}

/// 45 degrees north, 10 degrees east and 5 km up.
fn place() -> Geodetic {
    Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(45.0),
            longitude: Angle::new::<angle::degree>(10.0),
        },
        Length::new::<length::kilometer>(5.0),
    )
    .unwrap()
}

/// A body at [`place`], tilted, with a velocity along north, east and down in m/s and a rate relative to the
/// Earth in rad/s.
fn body(velocity: [f64; 3], rate: [f64; 3]) -> BodyState {
    let angles = RollPitchHeading {
        roll: Angle::new::<angle::radian>(0.1),
        pitch: Angle::new::<angle::radian>(-0.2),
        heading: Angle::new::<angle::radian>(1.0),
    };
    let to_ecef = place().ned_to_ecef();
    let attitude = to_ecef * Rot::<Body, Ned>::from_roll_pitch_heading(angles);
    let ([north, east, down], [x, y, z]) = (velocity, rate);
    BodyState {
        position: place().to_ecef(),
        velocity: to_ecef * wind(north, east, down),
        attitude,
        rate: Vec3::forward_right_down::<angular_velocity::radian_per_second>(x, y, z)
            + attitude.inverse() * earth_rate(),
    }
}

/// The flight of `airframe` with its motor at `setting` from the start.
fn fly(airframe: Pushed, wind: Wind, start: BodyState, setting: f64) -> FlightDynamics<Pushed, 1> {
    let lag = Vector1::new(setting);
    FlightDynamics::new(airframe, environment(wind), start, lag, Micros(0))
}

/// Takes steps of `step` until `duration` has passed.
fn steps<F: Airframe<A>, const A: usize>(
    dynamics: &mut FlightDynamics<F, A>,
    actuators: F::Actuators,
    step: Micros,
    duration: Micros,
) {
    for _ in 0..duration.0.checked_div(step.0).unwrap() {
        dynamics.step(&actuators, step).unwrap();
    }
}

const SECOND: Micros = Micros(1_000_000);

// What a free body keeps.

/// The potential of [`gravity`], the centrifugal acceleration included, in J/kg.
fn potential(position: &Vector3<f64>) -> f64 {
    let (constant, radius, j2) = (3.986_004_418e14, 6_378_137.0, 1.082_627e-3);
    let distance = position.norm();
    let sine = position.z / distance;
    let oblateness = j2 * (radius / distance).powi(2) * (3.0 * sine * sine - 1.0) / 2.0;
    let from_axis_squared = position.x * position.x + position.y * position.y;
    -constant / distance * (1.0 - oblateness) - EARTH_RATE * EARTH_RATE * from_axis_squared / 2.0
}

/// What stays the same while no force but gravity acts on a body.
struct Kept {
    /// The energy of the path relative to the turning Earth, in J/kg. The potential has the centrifugal part,
    /// since the Earth's axes turn. The Coriolis acceleration does no work.
    path_energy: f64,
    /// The angular momentum of the path about the Earth's axis, relative to inertial space, in m^2/s. The pull of
    /// an Earth that is round about its axis has no torque about it. This one needs the Coriolis acceleration.
    path_momentum: f64,
    /// The energy of the turning relative to inertial space, in J.
    turning_energy: f64,
    /// The angular momentum about the centre of mass, along axes that don't turn, in N m s.
    turning_momentum: Vector3<f64>,
}

impl Kept {
    fn of(state: &BodyState, mass: &MassProperties, seconds: f64) -> Self {
        let (p, v, rate) = (state.position.si(), state.velocity.si(), state.rate.si());
        let momentum = mass.inertia_kg_m2() * rate;
        let to_inertial = UnitQuaternion::from_scaled_axis(Vector3::z() * (EARTH_RATE * seconds));
        Self {
            path_energy: v.norm_squared() / 2.0 + potential(p),
            path_momentum: p.x * v.y - p.y * v.x + EARTH_RATE * (p.x * p.x + p.y * p.y),
            turning_energy: rate.dot(&momentum) / 2.0,
            turning_momentum: to_inertial * state.attitude.raw() * momentum,
        }
    }
}

#[test]
fn a_free_body_keeps_its_energy_and_its_angular_momentum() {
    let start = body([50.0, 30.0, -300.0], [1.0, -2.0, 3.0]);
    let mut dynamics = fly(free(uneven()), Wind::Calm, start, 0.0);
    let first = Kept::of(&start, &uneven(), 0.0);
    // The potential is counted from the centre of the Earth, which would hide an error behind a large number.
    let path_energy = start.velocity.si().norm_squared() / 2.0;
    for second in 1..=60 {
        steps(&mut dynamics, 0.0, STEP, SECOND);
        let now = Kept::of(dynamics.state(), &uneven(), f64::from(second));
        let off = [
            (now.path_energy - first.path_energy) / path_energy,
            now.path_momentum / first.path_momentum - 1.0,
            now.turning_energy / first.turning_energy - 1.0,
            (now.turning_momentum - first.turning_momentum).norm() / first.turning_momentum.norm(),
        ];
        assert!(off.iter().all(|off| off.abs() < 1e-10), "after {second} s: {off:?}");
    }
}

#[test]
fn a_body_whose_weight_is_carried_stays_where_it_is() {
    let start = body([0.0; 3], [0.0; 3]);
    let weight = start.attitude.inverse() * gravity(&start.position);
    // It has two kilograms.
    let carried = Pushed {
        full: loads((weight.si() * -2.0).into(), [0.0; 3]),
        ..free(ball())
    };
    let mut dynamics = fly(carried, Wind::Calm, start, 1.0);
    for second in 1..=60 {
        steps(&mut dynamics, 1.0, STEP, SECOND);
        let off = (dynamics.state().position - start.position).norm();
        assert!(
            off < Length::new::<length::millimeter>(1.0),
            "after {second} s: {off:?}"
        );
        // An IMU at rest feels what carries it, and turns with the Earth.
        let read = dynamics.take_increment().unwrap();
        assert_eq!(read.interval, SECOND);
        let force = read.velocity / SECOND.as_time() + weight;
        assert!(force.norm().get::<acceleration::meter_per_second_squared>() < 1e-9);
        let rate = read.angle / SECOND.as_time() - start.attitude.inverse() * earth_rate();
        assert!(rate.norm().get::<angular_velocity::radian_per_second>() < 1e-12);
    }
}

// The method.

/// A body that tumbles through a wind that depends on the height, while its motor starts: position, velocity,
/// attitude and rate after 5 s in steps of `step`, and then the two integrals of the increment, in SI units.
fn tumble(step: Micros) -> [Vector3<f64>; 6] {
    let airframe = Pushed {
        mass: uneven(),
        full: loads([1.0, 2.0, -20.0], [0.01, -0.02, 0.005]),
        drag: 0.2,
    };
    let shear = Wind::Shear {
        ground: wind(0.0, 0.0, 0.0),
        aloft: wind(10.0, -20.0, 0.0),
        height: Length::new::<length::kilometer>(5.0),
    };
    let start = body([10.0, 5.0, 0.0], [1.0, -2.0, 3.0]);
    let mut dynamics = fly(airframe, shear, start, 0.0);
    steps(&mut dynamics, 1.0, step, Micros(5_000_000));
    let increment = dynamics.take_increment().unwrap();
    let state = dynamics.state();
    [
        *state.position.si(),
        *state.velocity.si(),
        (start.attitude.inverse() * state.attitude).raw().scaled_axis(),
        *state.rate.si(),
        *increment.velocity.si(),
        *increment.angle.si(),
    ]
}

#[test]
fn halving_the_step_cuts_the_error_sixteen_times() {
    let exact = tumble(STEP);
    let coarse = tumble(Micros(20_000));
    let fine = tumble(Micros(10_000));
    for (index, exact) in exact.iter().enumerate() {
        let ratio = (coarse[index] - exact).norm() / (fine[index] - exact).norm();
        assert!((12.0..20.0).contains(&ratio), "number {index}: {ratio}");
    }
}

/// The documentation of `FlightDynamics::step` says so. The motors make the x500 the more demanding of the two vehicles.
#[test]
fn steps_of_10_ms_take_an_x500_to_the_same_place() {
    let turned_to_and_fro = |step: Micros| {
        let level = BodyState {
            attitude: place().ned_to_ecef() * Rot::level_north(),
            ..body([0.0; 3], [0.0; 3])
        };
        // In rad/s. The first number carries the vehicle.
        let speed = |number| AngularVelocity::new::<angular_velocity::radian_per_second>(number);
        let turning = Vector4::repeat(757.0);
        let calm = environment(Wind::Calm);
        let mut dynamics = FlightDynamics::new(Multirotor::x500().unwrap(), calm, level, turning, Micros(0));
        for quarter in 0..20 {
            let signs = match quarter % 4 {
                0 => [1.0, -1.0, -1.0, 1.0],
                1 => [-1.0, 1.0, 1.0, -1.0],
                2 => [1.0, -1.0, 1.0, -1.0],
                _ => [-1.0, 1.0, -1.0, 1.0],
            };
            steps(
                &mut dynamics,
                signs.map(|sign| speed(757.0 + 40.0 * sign)),
                step,
                Micros(200_000),
            );
        }
        *dynamics.state()
    };
    let (fine, coarse) = (turned_to_and_fro(STEP), turned_to_and_fro(Micros(10_000)));
    let degrees = (fine.attitude.inverse() * coarse.attitude).raw().angle().to_degrees();
    assert!((coarse.position - fine.position).norm() < Length::new::<length::millimeter>(1.0));
    assert!(degrees < 0.005, "{degrees}");
}

// The increments.

/// The weight lies along the axis of the cone. The mechanization's correction for coning leaves an error of the
/// attitude about that axis, which doesn't move the position. With the axis level and the weight across it, the
/// same error of the attitude is worth 3.8 mm and not 0.1.
#[test]
fn the_mechanization_follows_a_coning_body() {
    let start = body([10.0, 5.0, 0.0], [Shaken::RATE, 0.0, 0.0]);
    let calm = environment(Wind::Calm);
    let mut dynamics = FlightDynamics::new(Shaken { mass: ball() }, calm, start, Shaken::start(), Micros(0));
    let mut found: NavState15<f64> = NavState::new(start.position, start.velocity, start.attitude);
    let mut previous: Option<ImuIncrement> = None;
    let mut peak = 0.0_f64;
    // An IMU at 500 Hz.
    let interval = Micros(2_000);
    for _ in 0..60_000_000 / interval.0 {
        steps(&mut dynamics, (), STEP, interval);
        let current = dynamics.take_increment().unwrap();
        assert_eq!(current.interval, interval);
        found = mechanize(&found, &Motion::corrected(previous.as_ref(), &current));
        previous = Some(current);
        let error = (found.position - dynamics.state().position).norm();
        let error = error.get::<length::millimeter>();
        // `f64::max` would drop a NaN.
        assert!(error.is_finite());
        peak = peak.max(error);
    }
    assert!(peak < 1.0, "{peak} mm");

    // The correction takes the rate as linear over two samples. On a cone, that leaves this much turn at every
    // sample, in radians, and at the first one, which has none before it, the whole correction. The width of the
    // cone and the simulator's own steps are worth 3 % of that.
    let (cone, turn) = (
        Shaken::RATE / Shaken::FREQUENCY,
        Shaken::FREQUENCY * interval.as_seconds(),
    );
    let samples = 60.0 / interval.as_seconds();
    let calculated = cone.powi(2) * (samples * turn.powi(5) / 60.0 + turn.powi(3) / 12.0);
    let error = (found.attitude.inverse() * dynamics.state().attitude).raw().angle();
    assert!((error / calculated - 1.0).abs() < 0.1, "{error} is not {calculated}");
}

#[test]
fn there_is_no_increment_without_a_step() {
    let mut dynamics = fly(free(ball()), Wind::Calm, body([0.0; 3], [0.0; 3]), 0.0);
    assert_eq!(dynamics.take_increment(), None);
    steps(&mut dynamics, 0.0, STEP, Micros(3_000));
    assert_eq!(dynamics.take_increment().unwrap().interval, Micros(3_000));
    assert_eq!(dynamics.time(), Micros(3_000));
    assert_eq!(dynamics.take_increment(), None);
}

#[test]
fn an_increment_that_was_only_looked_at_is_still_there() {
    let mut dynamics = fly(free(ball()), Wind::Calm, body([0.0; 3], [1.0, 0.0, 0.0]), 0.0);
    assert_eq!(dynamics.increment(), None);
    steps(&mut dynamics, 0.0, STEP, Micros(3_000));
    let seen = dynamics.increment();
    assert_eq!(seen.unwrap().interval, Micros(3_000));
    assert_eq!(dynamics.take_increment(), seen);
    assert_eq!(dynamics.increment(), None);
}

// The air.

#[test]
fn the_wind_takes_a_body_with_drag_along() {
    let steady = Wind::Steady(wind(-3.0, 8.0, 0.0));
    let mut dynamics = fly(draggy(), steady, body([0.0; 3], [0.0; 3]), 0.0);
    // It stands still, so the air comes at it as fast as the wind blows.
    let before = dynamics.air().unwrap().velocity.norm();
    assert!((before.get::<velocity::meter_per_second>() - 73.0_f64.sqrt()).abs() < 1e-12);
    steps(&mut dynamics, 0.0, STEP, Micros(20_000_000));
    let over_ground = place().ned_to_ecef().inverse() * dynamics.state().velocity;
    // The Coriolis acceleration, up to 2e-3 m/s^2 at 13 m/s, holds it off the wind's velocity by as many m/s.
    let off = over_ground.si().xy() - Vector2::new(-3.0, 8.0);
    assert!(off.norm() < 3e-3, "{over_ground:?}");
}

#[test]
fn a_seed_gives_the_same_flight_again() {
    let flight = |seed| {
        let mut dynamics = fly(draggy(), gusts(seed), body([0.0; 3], [0.0; 3]), 0.0);
        steps(&mut dynamics, 0.0, STEP, SECOND);
        *dynamics.state()
    };
    assert_eq!(flight(1), flight(1));
    assert_ne!(flight(1), flight(2));
}

// What is refused.

#[test]
fn a_step_that_fails_changes_nothing() {
    // The standard atmosphere ends at 20 km.
    let below = LatitudeLongitude {
        latitude: place().latitude(),
        longitude: place().longitude(),
    };
    let high = Geodetic::new(below, Length::new::<length::kilometer>(20.1)).unwrap();
    let here = body([0.0; 3], [0.0; 3]);
    let above = BodyState {
        position: high.to_ecef(),
        ..here
    };
    let too_high = NavError::Invalid {
        what: "height in the standard atmosphere",
    };
    let not_a_number = NavError::NonFinite {
        what: "state of the simulated body",
    };
    let cases = [(above, 0.0, too_high), (here, f64::NAN, not_a_number)];
    for (start, setting, error) in cases {
        let mut dynamics = fly(free(ball()), Wind::Calm, start, 0.0);
        assert_eq!(dynamics.step(&setting, STEP), Err(error));
        assert_eq!(dynamics.state(), &start);
        assert_eq!(dynamics.time(), Micros(0));
        assert_eq!(dynamics.take_increment(), None);
    }
}

#[test]
fn a_flight_goes_on_after_a_failed_step_as_if_there_had_been_none() {
    let mut dynamics = fly(draggy(), gusts(1), body([0.0; 3], [0.0; 3]), 0.0);
    steps(&mut dynamics, 0.0, STEP, SECOND);
    let mut spared = dynamics.clone();
    assert!(dynamics.step(&f64::NAN, STEP).is_err());
    for flight in [&mut dynamics, &mut spared] {
        steps(flight, 0.0, STEP, SECOND);
    }
    assert_eq!(dynamics.state(), spared.state());
    // This has the gust of the moment.
    assert_eq!(dynamics.air(), spared.air());
    assert_eq!(dynamics.time(), spared.time());
    assert_eq!(dynamics.take_increment(), spared.take_increment());
}

#[test]
fn a_wind_that_is_not_finite_is_named() {
    let nowhere = Wind::Shear {
        ground: wind(0.0, 5.0, 0.0),
        aloft: wind(0.0, 10.0, 0.0),
        height: Length::new::<length::meter>(0.0),
    };
    let mut dynamics = fly(draggy(), nowhere, body([0.0; 3], [0.0; 3]), 0.0);
    let error = NavError::NonFinite { what: "wind" };
    assert_eq!(dynamics.air(), Err(error));
    assert_eq!(dynamics.step(&0.0, STEP), Err(error));
}
