//! The simulator as a whole, driven as an autopilot drives it.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::fmt::Debug;

use strapdown::nalgebra::{Matrix3, Vector3, Vector6};
use strapdown::uom::si::f64::{Angle, Length, MagneticFluxDensity, Mass, Pressure, Time, Velocity};
use strapdown::uom::si::{angle, length, magnetic_flux_density, mass, pressure, time, velocity};
use strapdown::{
    Body, FixVelocity, Geodetic, ImuIncrement, LatitudeLongitude, LinearVelocity, MagneticField, Micros, Motion,
    NavError, NavState, NavState15, Ned, Plant, RollPitchHeading, Rot, SensorEvent, SensorSample, SensorSource, Vec3,
    earth_rate, mechanize,
};
use strapdown_physics::{
    Airframe, BodyState, Conditions, Earth, Environment, FlightDynamics, GnssErrors, Ground, GustConditions, Gusts,
    ImuErrors, Loads, MassProperties, ReadingErrors, Seed, SensorErrors, SensorSuite, Simulator, SimulatorConfig, Wind,
};

/// The time at which every flight starts. It isn't zero, so a mistake that takes it for zero shows.
const START: Micros = Micros(2_000_000);
const STEP: Micros = Micros(1_000);
const IMU_INTERVAL: Micros = Micros(4_000);
const SECOND: Micros = Micros(1_000_000);
/// The time from one command to the next.
const COMMAND_INTERVAL: Micros = Micros(20_000);

// The vehicle.

/// A ball of 2 kg whose actuators push and twist it as they are told, a little late.
///
/// The air holds it back, which keeps its speed and its spin within bounds.
#[derive(Clone, Debug)]
struct Craft {
    mass: MassProperties,
}

impl Craft {
    fn new() -> Self {
        let mass = Mass::new::<mass::kilogram>(2.0);
        Self {
            mass: MassProperties::new(mass, Matrix3::identity() * 0.02).unwrap(),
        }
    }
}

impl Airframe<6> for Craft {
    type Actuators = Loads;

    fn mass(&self, _: &Vector6<f64>) -> Result<MassProperties, NavError> {
        Ok(self.mass)
    }

    fn state_rate(&self, states: &Vector6<f64>, asked: &Loads, _: &Conditions) -> Vector6<f64> {
        // A time constant of 0.05 s.
        (lagging(asked) - states) / 0.05
    }

    fn loads(&self, states: &Vector6<f64>, conditions: &Conditions) -> Loads {
        let (push, twist) = (states.fixed_rows::<3>(0), states.fixed_rows::<3>(3));
        Loads {
            force: Vec3::from_si(push - conditions.air.velocity.si() * 0.4),
            torque: Vec3::from_si(twist - conditions.body.rate.si() * 0.05),
        }
    }
}

/// The numbers that lag behind the actuators, once they have reached `loads`.
fn lagging(loads: &Loads) -> Vector6<f64> {
    let (push, twist) = (loads.force.si(), loads.torque.si());
    Vector6::new(push.x, push.y, push.z, twist.x, twist.y, twist.z)
}

/// A force in N and a torque in N m.
fn loads(force: [f64; 3], torque: [f64; 3]) -> Loads {
    Loads {
        force: Vec3::from_si(force.into()),
        torque: Vec3::from_si(torque.into()),
    }
}

/// What the actuators are told at `time`: to carry about the weight, and to push and twist in turns.
fn asked(time: Micros) -> Loads {
    let seconds = time.as_seconds();
    let wave = |amplitude: f64, rate: f64| amplitude * (rate * seconds).sin();
    loads(
        [wave(12.0, 0.7), wave(6.0, 0.4), wave(8.0, 0.9) - 19.6],
        [wave(0.04, 0.8), wave(0.03, 0.5), wave(0.05, 0.3)],
    )
}

// Where and in what it flies.

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn north_east_down(north: f64, east: f64, down: f64) -> Vec3<Ned, LinearVelocity> {
    Vec3::north_east_down::<velocity::meter_per_second>(north, east, down)
}

fn magnetic_field() -> Vec3<Ned, MagneticField> {
    Vec3::north_east_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0)
}

/// Light turbulence, from a seed of its own.
fn gusts() -> Wind {
    let conditions = GustConditions {
        mean: north_east_down(5.0, -2.0, 0.0),
        speed_at_20_feet: Velocity::new::<velocity::meter_per_second>(7.5),
        height_above_ground: meters(50.0),
        airspeed: Velocity::new::<velocity::meter_per_second>(20.0),
    };
    Wind::Gusts(Gusts::new(conditions, Seed::single(3)).unwrap())
}

/// A body this high above the ellipsoid that flies level to the north-east at 20 m/s and doesn't turn.
fn body(height: Length) -> BodyState {
    let place = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    let place = Geodetic::new(place, height).unwrap();
    let heading = RollPitchHeading {
        heading: Angle::new::<angle::degree>(45.0),
        ..RollPitchHeading::default()
    };
    let attitude = place.ned_to_ecef() * Rot::<Body, Ned>::from_roll_pitch_heading(heading);
    BodyState {
        position: place.to_ecef(),
        velocity: attitude * Vec3::forward_right_down::<velocity::meter_per_second>(20.0, 0.0, 0.0),
        attitude,
        rate: attitude.inverse() * earth_rate(),
    }
}

/// The flight of a [`Craft`] from this height, whose actuators do what [`asked`] says for the start.
fn dynamics_from(height: Length, wind: Wind) -> FlightDynamics<Craft, 6> {
    let environment = Environment {
        earth: Earth::wgs84(),
        wind,
        magnetic_field: magnetic_field(),
    };
    FlightDynamics::new(Craft::new(), environment, body(height), lagging(&asked(START)), START)
        .with_ground(ground())
        .unwrap()
}

/// A [`Craft`] has no points to stand on it with, so it falls through. The range finder sees it.
fn ground() -> Ground {
    Ground::grass(meters(120.0))
}

fn dynamics() -> FlightDynamics<Craft, 6> {
    dynamics_from(meters(5_000.0), gusts())
}

// Its sensors.

/// A reading every `interval`, the first one `after` the start, with errors in units of `one`.
fn reading<T>(one: T, limit: T, interval: Micros, after: Micros, delay: Micros) -> ReadingErrors<T>
where
    T: Copy + std::ops::Mul<f64, Output = T>,
{
    ReadingErrors {
        noise: one,
        bias: one * 2.0,
        bias_time_constant: Time::new::<time::minute>(10.0),
        limit,
        interval,
        first_at: later(START, after),
        delay,
    }
}

/// Every sensor there is, and all but the IMU and the airspeed sensor report late.
fn every_sensor() -> SensorErrors {
    SensorErrors {
        gnss: Some(GnssErrors {
            sky: None,
            position_ned: [1.5, 2.0, 3.0].map(meters),
            velocity_ned: [0.1, 0.15, 0.2].map(Velocity::new::<velocity::meter_per_second>),
            interval: Micros(100_000),
            first_at: START,
            lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.1, -0.2),
            lasting: None,
            gaps: None,
        }),
        gnss_delay: Micros(126_000),
        baro: Some(reading(
            Pressure::new::<pressure::pascal>(2.0),
            Pressure::new::<pressure::pascal>(125_000.0),
            Micros(20_000),
            Micros(3_000),
            Micros(12_000),
        )),
        mag: Some(reading(
            MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(0.5),
            MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(4_900.0),
            Micros(20_000),
            Micros(0),
            Micros(5_000),
        )),
        airspeed: Some(reading(
            Pressure::new::<pressure::pascal>(3.0),
            Pressure::new::<pressure::pascal>(4_000.0),
            Micros(10_000),
            Micros(1_000),
            Micros(0),
        )),
        range: Some(reading(
            meters(0.03),
            meters(10_000.0),
            Micros(50_000),
            Micros(7_000),
            Micros(40_000),
        )),
        ..SensorErrors::new(ImuErrors::bmi088())
    }
}

/// `errors` without an error in any reading. The times stay the same, but nothing comes late.
fn exact<T: Copy + std::ops::Mul<f64, Output = T>>(errors: ReadingErrors<T>) -> ReadingErrors<T> {
    ReadingErrors {
        noise: errors.noise * 0.0,
        bias: errors.bias * 0.0,
        delay: Micros(0),
        ..errors
    }
}

fn every_sensor_exact() -> SensorErrors {
    let errors = every_sensor();
    SensorErrors {
        gnss: errors.gnss.map(|gnss| GnssErrors {
            position_ned: [meters(0.0); 3],
            velocity_ned: [Velocity::new::<velocity::meter_per_second>(0.0); 3],
            lever_arm: Vec3::zeros(),
            ..gnss
        }),
        gnss_delay: Micros(0),
        baro: errors.baro.map(exact),
        mag: errors.mag.map(exact),
        airspeed: errors.airspeed.map(exact),
        range: errors.range.map(exact),
        ..SensorErrors::new(ImuErrors::perfect())
    }
}

fn perfect_imu() -> SensorErrors {
    SensorErrors::new(ImuErrors::perfect())
}

// The two together.

fn config() -> SimulatorConfig {
    SimulatorConfig {
        step: STEP,
        imu_interval: IMU_INTERVAL,
    }
}

fn simulator_of(dynamics: FlightDynamics<Craft, 6>, errors: &SensorErrors) -> Simulator<Craft, 6> {
    let sensors = SensorSuite::new(*errors, Seed::single(7)).unwrap();
    Simulator::new(dynamics, sensors, asked(START), config()).unwrap()
}

fn simulator(errors: &SensorErrors) -> Simulator<Craft, 6> {
    simulator_of(dynamics(), errors)
}

fn later(time: Micros, by: Micros) -> Micros {
    Micros(time.0.saturating_add(by.0))
}

/// Takes every event that is available.
fn take(simulator: &mut Simulator<Craft, 6>) -> Vec<SensorEvent> {
    std::iter::from_fn(|| simulator.next().unwrap()).collect()
}

/// Closes the loop for `duration`: takes the events, gives a command if it is time for one, and lets time pass by
/// `call`. Returns the events.
fn fly(simulator: &mut Simulator<Craft, 6>, call: Micros, duration: Micros) -> Vec<SensorEvent> {
    let end = later(simulator.time(), duration);
    let mut events = Vec::new();
    while simulator.time() < end {
        events.extend(take(simulator));
        let now = simulator.time();
        if now.0.is_multiple_of(COMMAND_INTERVAL.0) {
            simulator.command(&asked(now)).unwrap();
        }
        simulator.advance(later(now, call)).unwrap();
    }
    assert_eq!(simulator.time(), end);
    events.extend(take(simulator));
    events
}

/// Every digit of `value`, and the signs of its zeros too, which `==` leaves out.
fn bytes(value: &impl Debug) -> String {
    format!("{value:?}")
}

/// The samples of the IMU in `events`, with their times.
fn imu_samples(events: &[SensorEvent]) -> Vec<(Micros, ImuIncrement)> {
    let samples = events.iter().filter_map(|event| match event.sample {
        SensorSample::Imu(sample) => Some((event.measured_at, sample)),
        _ => None,
    });
    samples.collect()
}

/// Every `interval` from `first` on, up to `duration` after the start.
fn times(first: Micros, interval: Micros, duration: Micros) -> Vec<Micros> {
    let end = later(START, duration).0;
    let every = usize::try_from(interval.0).unwrap();
    (first.0..=end).step_by(every).map(Micros).collect()
}

// A flight.

#[test]
fn it_flies_as_the_dynamics_do_when_they_are_stepped_by_hand() {
    let mut simulator = simulator(&perfect_imu());
    let events = fly(&mut simulator, IMU_INTERVAL, SECOND);

    let mut by_hand = dynamics();
    let mut increments = Vec::new();
    let mut command = asked(START);
    for _ in 0..SECOND.0 / STEP.0 {
        let now = by_hand.time();
        if now.0.is_multiple_of(COMMAND_INTERVAL.0) {
            command = asked(now);
        }
        by_hand.step(&command, STEP).unwrap();
        if by_hand.time().0.is_multiple_of(IMU_INTERVAL.0) {
            increments.push((by_hand.time(), by_hand.take_increment().unwrap()));
        }
    }
    assert_eq!(bytes(simulator.state()), bytes(by_hand.state()));
    assert_eq!(bytes(&simulator.air()), bytes(&by_hand.air()));
    assert_eq!(simulator.time(), by_hand.time());
    assert_eq!(bytes(&imu_samples(&events)), bytes(&increments));
}

#[test]
fn a_flight_is_the_same_again_however_time_is_cut_up() {
    let flight = |errors, seed, call| {
        let sensors = SensorSuite::new(errors, Seed::single(seed)).unwrap();
        let mut simulator = Simulator::new(dynamics(), sensors, asked(START), config()).unwrap();
        let events = fly(&mut simulator, Micros(call), SECOND);
        (bytes(&events), bytes(simulator.state()))
    };
    let first = flight(every_sensor(), 1, 4_000);
    for call in [4_000, 1_000, 20_000] {
        assert!(flight(every_sensor(), 1, call) == first, "calls of {call} us differ");
    }
    let other = flight(every_sensor(), 2, 4_000);
    assert_ne!(other.0, first.0, "the seed changes what the sensors report");
    assert_eq!(
        other.1, first.1,
        "but not the flight, whose actuators don't depend on it"
    );
}

/// The limit is that of the plan for the mechanization over a minute.
///
/// This flight should stay well inside it. It turns and pushes at 1 rad/s and 10 m/s^2 with changes that take
/// about a second, so with an interval `T` of 4 ms, there are three errors to expect:
///
/// - The mechanization takes the velocity to change linearly over a sample, which leaves the position off by
///   `T^2 / 12` times the change in acceleration since the start, 0.03 mm.
/// - The first sample has none before it, so it lacks a correction of its velocity of about `T^3 / 12` times
///   10 m/s^3. That is 5e-8 m/s, and 0.003 mm after a minute.
/// - It also lacks that of its rotation, `T^3 / 12` times 1 rad/s^3 or less. That is 5e-9 rad, which turns 1 g by
///   5e-8 m/s^2, worth 0.1 mm after a minute.
#[test]
fn the_mechanization_follows_the_truth_on_the_samples_of_a_perfect_imu() {
    let minute = Micros(60_000_000);
    let mut simulator = simulator(&perfect_imu());
    let start = *simulator.state();
    let mut found: NavState15<f64> = NavState::new(start.position, start.velocity, start.attitude);
    let mut previous: Option<ImuIncrement> = None;
    let (mut sample_times, mut turned, mut peak) = (Vec::new(), 0.0, 0.0_f64);
    while simulator.time() < later(START, minute) {
        for (time, sample) in imu_samples(&fly(&mut simulator, IMU_INTERVAL, IMU_INTERVAL)) {
            found = mechanize(&found, &Motion::corrected(previous.as_ref(), &sample));
            previous = Some(sample);
            sample_times.push(time);
            turned += sample.angle.si().norm();
            assert_eq!(sample.interval, IMU_INTERVAL);
        }
        let error = (found.position - simulator.state().position).norm();
        // `f64::max` would drop a NaN.
        assert!(error.value.is_finite());
        peak = peak.max(error.get::<length::millimeter>());
    }
    assert_eq!(sample_times, times(later(START, IMU_INTERVAL), IMU_INTERVAL, minute));
    assert!(turned > 20.0, "it hardly turned: {turned} rad");
    assert!(peak < 1.0, "{peak} mm");
}

/// Checks what the exact sensor behind `sample` reads against the state of `simulator`.
fn check_reading(sample: &SensorSample, simulator: &Simulator<Craft, 6>) {
    let (state, air) = (simulator.state(), simulator.air().unwrap());
    let place = Geodetic::from_ecef(&state.position).unwrap();
    let to_ned = place.ned_to_ecef().inverse() * state.attitude;
    let (found, expected) = match sample {
        SensorSample::Gnss(fix) => {
            assert_eq!(fix.position, state.position);
            let FixVelocity::Full { velocity, .. } = fix.velocity else {
                panic!("{fix:?} has no velocity along all axes");
            };
            (*velocity.si(), *state.velocity.si())
        }
        SensorSample::Baro(sample) => (
            Vector3::repeat(sample.pressure.value),
            Vector3::repeat(air.air.pressure.value),
        ),
        SensorSample::Mag(sample) => (*sample.field.si(), *(to_ned.inverse() * magnetic_field()).si()),
        SensorSample::Airspeed(sample) => {
            let forward = air.velocity.si().x;
            assert!(forward > 0.0, "it flies backwards");
            let expected = air.air.density.value * forward * forward / 2.0;
            (
                Vector3::repeat(sample.dynamic_pressure.value),
                Vector3::repeat(expected),
            )
        }
        SensorSample::Range(sample) => {
            let cosine_of_tilt = (to_ned.raw() * Vector3::z()).z;
            let height = (place.height() - ground().height).value;
            (
                Vector3::repeat(sample.distance.value),
                Vector3::repeat(height / cosine_of_tilt),
            )
        }
        _ => panic!("{sample:?} is not expected"),
    };
    let off = (found - expected).norm() / expected.norm();
    assert!(off < 1e-12, "{sample:?} is off by {off}");
}

#[test]
fn every_sensor_reads_the_truth_at_its_times() {
    let mut simulator = simulator(&every_sensor_exact());
    let mut found = [const { Vec::new() }; 5];
    loop {
        for event in take(&mut simulator) {
            assert_eq!(event.measured_at, simulator.time());
            let index = match event.sample {
                SensorSample::Imu(_) => continue,
                SensorSample::Gnss(_) => 0,
                SensorSample::Baro(_) => 1,
                SensorSample::Mag(_) => 2,
                SensorSample::Airspeed(_) => 3,
                _ => 4,
            };
            found[index].push(event.measured_at);
            check_reading(&event.sample, &simulator);
        }
        let now = simulator.time();
        if now == later(START, SECOND) {
            break;
        }
        simulator.command(&asked(now)).unwrap();
        simulator.advance(later(now, STEP)).unwrap();
    }
    // The interval and the first time after the start of each, in ms.
    let schedule = [(100, 0), (20, 3), (20, 0), (10, 1), (50, 7)];
    let expected = schedule.map(|(interval, after)| {
        let first = later(START, Micros(after * 1_000));
        times(first, Micros(interval * 1_000), SECOND)
    });
    assert_eq!(found, expected);
}

#[test]
fn the_imu_measures_nothing_of_what_was_before_the_simulator() {
    let mut dynamics = dynamics();
    for _ in 0..3 {
        dynamics.step(&asked(START), STEP).unwrap();
    }
    let mut simulator = simulator_of(dynamics, &perfect_imu());
    let start = simulator.time();
    simulator.advance(later(start, IMU_INTERVAL)).unwrap();
    let samples = imu_samples(&take(&mut simulator));
    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].0, later(start, IMU_INTERVAL));
    assert_eq!(samples[0].1.interval, IMU_INTERVAL);
}

// Commands.

#[test]
fn a_command_acts_from_the_present_time_until_the_next() {
    let command = loads([5.0, 0.0, -30.0], [0.0, 0.1, 0.0]);
    let mut without = simulator(&perfect_imu());
    let mut with = without.clone();
    for simulator in [&mut without, &mut with] {
        simulator.advance(later(START, Micros(10_000))).unwrap();
    }
    with.command(&command).unwrap();
    assert_eq!(with.time(), without.time());
    assert_eq!(bytes(with.state()), bytes(without.state()));

    let mut repeated = with.clone();
    for simulator in [&mut without, &mut with] {
        simulator.advance(later(START, Micros(11_000))).unwrap();
    }
    assert_ne!(with.state(), without.state());

    // Repeating it at every step changes nothing.
    let end = later(START, Micros(50_000));
    with.advance(end).unwrap();
    while repeated.time() < end {
        repeated.command(&command).unwrap();
        repeated.advance(later(repeated.time(), STEP)).unwrap();
    }
    assert_eq!(bytes(with.state()), bytes(repeated.state()));
}

// Time.

#[test]
fn time_passes_in_whole_steps_and_never_back() {
    let mut simulator = simulator(&every_sensor());
    let now = later(START, Micros(10_000));
    simulator.advance(now).unwrap();
    take(&mut simulator);
    let before = bytes(&simulator);

    simulator.advance(now).unwrap();
    let past = NavError::TimeMismatch {
        expected: now,
        found: START,
    };
    assert_eq!(simulator.advance(START), Err(past));
    let between = NavError::Invalid {
        what: "time to advance to: not a whole number of steps from now",
    };
    assert_eq!(simulator.advance(later(now, Micros(1_500))), Err(between));
    assert_eq!(bytes(&simulator), before);
}

#[test]
fn intervals_that_cannot_be_used_are_named() {
    let refused = |config| {
        let sensors = SensorSuite::new(every_sensor(), Seed::single(7)).unwrap();
        Simulator::new(dynamics(), sensors, asked(START), config).unwrap_err()
    };
    let invalid = |what| NavError::Invalid { what };
    let zero = Micros(0);
    assert_eq!(
        refused(SimulatorConfig { step: zero, ..config() }),
        invalid("simulator step: zero")
    );
    let config_with = |imu_interval| SimulatorConfig {
        imu_interval,
        ..config()
    };
    assert_eq!(refused(config_with(zero)), invalid("imu interval: zero"));
    for uneven in [Micros(500), Micros(4_500)] {
        assert_eq!(
            refused(config_with(uneven)),
            invalid("imu interval: not a whole number of simulator steps")
        );
    }
}

// Errors, after which nothing may be missing.

/// Flies for a second, once with the events taken after every step, and once with them taken only when there is no
/// room for more. Both have to give the same. Returns the times at which there was no room.
fn fly_without_room(errors: &SensorErrors) -> Vec<Micros> {
    let end = later(START, SECOND);
    let mut spared = simulator(errors);
    let mut full = spared.clone();

    let mut expected = take(&mut spared);
    while spared.time() < end {
        spared.advance(later(spared.time(), STEP)).unwrap();
        expected.extend(take(&mut spared));
    }

    let mut found = Vec::new();
    let mut stops = Vec::new();
    while let Err(error) = full.advance(end) {
        let what = "sensor events: too many wait to be taken";
        assert_eq!(error, NavError::Invalid { what });
        // It stays where it is until they are taken.
        let stop = bytes(&full);
        assert_eq!(full.advance(end), Err(error));
        assert_eq!(bytes(&full), stop);
        stops.push(full.time());
        found.extend(take(&mut full));
    }
    found.extend(take(&mut full));

    assert_eq!(bytes(&found), bytes(&expected));
    assert_eq!(bytes(full.state()), bytes(spared.state()));
    stops
}

#[test]
fn nothing_is_lost_if_too_many_events_wait() {
    assert!(fly_without_room(&every_sensor()).len() > 5);
    // With the IMU alone, it is always a sample of the IMU that has to wait.
    let stops = fly_without_room(&perfect_imu());
    assert_eq!(stops.len(), 7);
    assert!(stops.iter().all(|stop| stop.0.is_multiple_of(IMU_INTERVAL.0)));
}

/// The docs promise this for sensors that are no faster than the IMU. These are as fast, and their delays are the
/// longest that a [`SensorSuite`] accepts.
#[test]
fn there_is_room_if_the_events_are_taken_once_per_imu_interval() {
    fn fast<T>(errors: ReadingErrors<T>) -> ReadingErrors<T> {
        ReadingErrors {
            interval: IMU_INTERVAL,
            delay: Micros(16_000),
            ..errors
        }
    }
    let slow = every_sensor();
    let errors = |gnss_delay| SensorErrors {
        gnss: slow.gnss.map(|gnss| GnssErrors {
            interval: IMU_INTERVAL,
            ..gnss
        }),
        gnss_delay,
        baro: slow.baro.map(fast),
        mag: slow.mag.map(fast),
        airspeed: slow.airspeed.map(fast),
        range: slow.range.map(fast),
        ..slow
    };
    assert!(SensorSuite::new(errors(Micros(20_001)), Seed::single(7)).is_err());
    let mut simulator = simulator(&errors(Micros(20_000)));
    let events = fly(&mut simulator, IMU_INTERVAL, SECOND);
    assert!(events.len() > 6 * 240);
}

#[test]
fn a_command_that_is_not_a_number_can_be_replaced() {
    let bad = loads([f64::NAN, 0.0, 0.0], [0.0; 3]);
    let mut spared = simulator(&every_sensor());
    let mut failed = spared.clone();
    let mut events = [&mut spared, &mut failed].map(|simulator| fly(simulator, STEP, Micros(38_000)));
    failed.command(&bad).unwrap();
    let error = NavError::NonFinite {
        what: "state of the simulated body",
    };
    assert_eq!(failed.advance(later(START, SECOND)), Err(error));
    for (simulator, events) in [&mut spared, &mut failed].into_iter().zip(&mut events) {
        simulator.command(&asked(simulator.time())).unwrap();
        events.extend(fly(simulator, STEP, SECOND));
    }
    let [spared_events, failed_events] = events;
    assert_eq!(bytes(&failed_events), bytes(&spared_events));
    assert_eq!(bytes(&failed), bytes(&spared));
}

/// Flies `dynamics` until it fails, once in the simulator and once by hand. Both have to end with `error` at the
/// same place, after more than a second.
fn check_end(dynamics: FlightDynamics<Craft, 6>, command: &Loads, error: NavError) {
    let mut by_hand = dynamics.clone();
    let by_hand_failure = loop {
        if let Err(failure) = by_hand.step(command, STEP) {
            break failure;
        }
    };
    assert_eq!(by_hand_failure, error);

    let mut simulator = simulator_of(dynamics, &perfect_imu());
    simulator.command(command).unwrap();
    let mut events = Vec::new();
    let failure = loop {
        let result = simulator.advance(later(simulator.time(), Micros(20_000)));
        events.extend(take(&mut simulator));
        if let Err(failure) = result {
            break failure;
        }
    };
    assert_eq!(failure, error);
    assert_eq!(simulator.time(), by_hand.time());
    assert_eq!(bytes(simulator.state()), bytes(by_hand.state()));

    // The IMU has reported all of it.
    let duration = simulator.time().since(START).unwrap();
    assert!(duration > SECOND);
    let sample_times: Vec<_> = events.iter().map(|event| event.measured_at).collect();
    assert_eq!(sample_times, times(later(START, IMU_INTERVAL), IMU_INTERVAL, duration));

    let before = bytes(&simulator);
    assert_eq!(simulator.advance(later(simulator.time(), SECOND)), Err(error));
    assert_eq!(bytes(&simulator), before);
}

const TOO_LOW: NavError = NavError::Invalid {
    what: "height in the standard atmosphere",
};

#[test]
fn a_flight_ends_below_the_atmosphere() {
    let push_down = loads([0.0, 0.0, 20.0], [0.0; 3]);
    check_end(dynamics_from(meters(-900.0), Wind::Calm), &push_down, TOO_LOW);
}

#[test]
fn a_flight_ends_where_the_wind_is_not_finite() {
    // It grows by 0.1 m/s for each metre. At 180 m, the height is more than the largest number times `height`.
    let wind = Wind::Shear {
        ground: north_east_down(0.0, 0.0, 0.0),
        aloft: north_east_down(0.0, 1e-307, 0.0),
        height: meters(1e-306),
    };
    let push_up = loads([0.0, 0.0, -60.0], [0.0; 3]);
    let dynamics = dynamics_from(meters(100.0), wind);
    check_end(dynamics, &push_up, NavError::NonFinite { what: "wind" });
}

/// Inside a step, the method looks at places near the end of the step, but not at the end itself. While a push down
/// fades, the end is lower than all of them. So the vehicle can take a step after which it is too low for its
/// sensors.
#[test]
fn a_flight_ends_if_a_step_leads_out_of_the_atmosphere() {
    let step = Micros(40_000);
    let falling_from = |height| {
        let environment = Environment {
            earth: Earth::wgs84(),
            wind: Wind::Calm,
            magnetic_field: magnetic_field(),
        };
        let push = lagging(&loads([0.0, 0.0, 2_000.0], [0.0; 3]));
        FlightDynamics::new(Craft::new(), environment, body(height), push, START)
    };
    let released = loads([0.0; 3], [0.0; 3]);
    let height_after_step = |height| {
        let mut dynamics = falling_from(height);
        dynamics.step(&released, step).unwrap();
        Geodetic::from_ecef(&dynamics.state().position).unwrap().height()
    };
    let drop = meters(-900.0) - height_after_step(meters(-900.0));
    let start = meters(-1_000.02) + drop;
    assert!(height_after_step(start) < meters(-1_000.0));

    let sensors = SensorSuite::new(perfect_imu(), Seed::single(7)).unwrap();
    let config = SimulatorConfig {
        step,
        imu_interval: step,
    };
    let mut simulator = Simulator::new(falling_from(start), sensors, released, config).unwrap();
    for _ in 0..2 {
        assert_eq!(simulator.advance(later(START, SECOND)), Err(TOO_LOW));
        assert_eq!(simulator.time(), later(START, step));
        assert_eq!(simulator.air(), Err(TOO_LOW));
        assert_eq!(simulator.next(), Ok(None));
    }
}
