//! What the autopilot does when a part fails or a sensor sends nothing, or nonsense.

use std::array;
use std::cell::Cell;
use std::ops::Range;
use std::rc::Rc;

use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::pressure;
use strapdown::{
    BaroSample, Body, Estimator, MeasurementReport, Micros, NavError, NavSolution, SensorEvent, SensorSample,
    TorqueVector, Vec3, standard_atmosphere,
};
use strapdown_autopilot::orientate::vehicle::path::LineOfSight;
use strapdown_autopilot::regulate::geometric::{AttitudeController, AttitudeReference, AttitudeState};
use strapdown_autopilot::regulate::{ControlError, Controller};
use strapdown_autopilot::{
    Allocated, AttitudeLaw, AttitudeThrust, ControlFault, CourseLaw, Failure, FlightState, FromPath, Leg, Multirotor,
    Status, TorqueThrust, Vehicle,
};
use strapdown_physics as physics;
use strapdown_physics::{Aerosonde, Airframe, Simulator};

use crate::consistency::every_flight;
use crate::fixed_wing;
use crate::flight::{
    Flight, HEIGHT_LIMIT, Moment, SAMPLE, assert_all_healthy, assert_healthy, cross_track, height_of, point, rms,
};
use crate::multirotor::{CROSS_TRACK_LIMIT, World, climb, flight, geometric, line_of_sight, world, x500};
use crate::sensing::{InsWith, State, ekf, ins, meters, meters_per_second, pascals, steady_wind};

/// A part that fails for as long as its switch is on, and works like the one inside it otherwise.
struct Unreliable<P> {
    part: P,
    fails: Rc<Cell<bool>>,
    /// The events that came while it failed, if it is an estimator.
    missed: Vec<SensorEvent>,
}

impl<P> Unreliable<P> {
    fn new(part: P, fails: &Rc<Cell<bool>>) -> Self {
        Self {
            part,
            fails: Rc::clone(fails),
            missed: Vec::new(),
        }
    }

    fn check<E>(&self, error: E) -> Result<(), E> {
        if self.fails.get() { Err(error) } else { Ok(()) }
    }
}

const PART_ERROR: ControlError = ControlError::NotConverged;

/// While it fails it falls behind: it takes the events, but its solution gets old. Afterwards it catches up.
impl<E: Estimator> Estimator for Unreliable<E> {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.missed.push(*event);
        if self.fails.get() {
            return Ok(());
        }
        self.missed
            .drain(..)
            .try_for_each(|event| self.part.handle(&event, report))
    }

    fn solution(&self) -> NavSolution {
        self.part.solution()
    }
}

impl<A: AttitudeLaw> Controller for Unreliable<A> {
    type Scalar = f64;
    type Setpoint = AttitudeReference<f64>;
    type Measurement = AttitudeState<f64>;
    type Output = Vector3<f64>;

    fn update(
        &mut self,
        wanted: &AttitudeReference<f64>,
        now: &AttitudeState<f64>,
        elapsed: f64,
    ) -> Result<Vector3<f64>, ControlError> {
        self.check(PART_ERROR)?;
        self.part.update(wanted, now, elapsed)
    }

    fn reset(&mut self) {
        self.part.reset();
    }
}

impl<A: AttitudeLaw> AttitudeLaw for Unreliable<A> {
    fn hold_integrals(&mut self, missing: &Vec3<Body, TorqueVector>) {
        self.part.hold_integrals(missing);
    }
}

impl<V: Vehicle> Vehicle for Unreliable<V> {
    type Command = V::Command;
    type Actuators = V::Actuators;

    fn attitude_and_thrust(
        &mut self,
        command: &V::Command,
        now: &FlightState,
        elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault> {
        self.check(PART_ERROR)?;
        self.part.attitude_and_thrust(command, now, elapsed)
    }

    fn allocate(&mut self, demand: &TorqueThrust, now: &FlightState) -> Result<Allocated<V::Actuators>, ControlFault> {
        self.check(PART_ERROR)?;
        self.part.allocate(demand, now)
    }

    fn max_course_rate(&self, speed: Velocity, height: Length) -> Result<AngularVelocity, ControlFault> {
        self.part.max_course_rate(speed, height)
    }
}

/// A vehicle whose outer loop fails for as long as the switch is on. Its actuators still get their settings.
struct UnreliableOuterLoop<V>(Unreliable<V>);

impl<V: Vehicle> Vehicle for UnreliableOuterLoop<V> {
    type Command = V::Command;
    type Actuators = V::Actuators;

    fn attitude_and_thrust(
        &mut self,
        command: &V::Command,
        now: &FlightState,
        elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault> {
        self.0.attitude_and_thrust(command, now, elapsed)
    }

    fn allocate(&mut self, demand: &TorqueThrust, now: &FlightState) -> Result<Allocated<V::Actuators>, ControlFault> {
        self.0.part.allocate(demand, now)
    }

    fn max_course_rate(&self, speed: Velocity, height: Length) -> Result<AngularVelocity, ControlFault> {
        self.0.part.max_course_rate(speed, height)
    }
}

/// When a part starts to fail: just after the first command that knows of the fix of this second. The fix has moved the
/// estimate, so the vehicle has begun to turn to another attitude.
const FAILS_FROM: Micros = Micros(15_024_000);
const FAILS_UNTIL: Micros = Micros(15_074_000);
/// The first command after it. Only then does the status know that the vehicle works again.
const HEALTHY_FROM: Micros = Micros(15_080_000);
const COMPARED_UNTIL: Micros = Micros(20_024_000);

/// The status at the last step at which the part fails, and the positions from the first one until 5 s later.
fn fly_with_a_failure<E, A, V>(
    world: World,
    estimator: E,
    attitude_law: A,
    vehicle: V,
    fails: &Cell<bool>,
) -> (Status, Vec<Vector3<f64>>)
where
    E: Estimator,
    A: AttitudeLaw,
    V: Vehicle<Actuators = [AngularVelocity; 4], Command: FromPath>,
{
    let mut flight = flight(world, estimator, line_of_sight(), attitude_law, vehicle);
    flight.follow(climb());
    let mut last_failure = Status::default();
    let mut positions = Vec::new();
    while flight.world.time() < COMPARED_UNTIL {
        let failing = (FAILS_FROM..FAILS_UNTIL).contains(&flight.world.time());
        fails.set(failing);
        let moment = flight.step();
        if failing {
            last_failure = moment.output.status;
        } else if !(FAILS_UNTIL..HEALTHY_FROM).contains(&moment.time) {
            assert_healthy(&moment.output.status);
        }
        if moment.time >= FAILS_FROM {
            positions.push(moment.position);
        }
    }
    (last_failure, positions)
}

/// Checks that the two flights are never farther apart than `limit`, in metres, but not the same.
fn check_distance(name: &str, positions: &[Vector3<f64>], undisturbed: &[Vector3<f64>], limit: f64) {
    let distances = positions
        .iter()
        .zip(undisturbed)
        .map(|(position, expected)| (position - expected).norm());
    let largest = distances.fold(0.0, f64::max);
    println!("{name}: {largest:.4} m away");
    assert!(largest > 0.0 && largest < limit, "{name}: {largest}");
}

/// How far a failure of 50 ms may take the vehicle from the flight without it, in metres. The test below calculates it.
const FAILURE_LIMIT: f64 = 0.03;

/// An attitude law or a vehicle that fails leaves the rotors at their speeds for 13 samples, 52 ms. A flight of the
/// same seed without a failure shows what that changes.
///
/// A fix moves the estimate by about 0.14 m, for which the vehicle wants 0.14 / (0.6 * 0.2) = 1.2 m/s^2, or 7 degrees
/// of tilt. The torque for that is 3 N m/rad * 0.12 = 0.37 N m, and it turns the vehicle at 17 rad/s^2. If it stays for
/// 52 ms, that makes 0.88 rad/s and 0.023 rad too much. The attitude control, critically damped at 11.8 rad/s, takes
/// them back. Until then their integral is 0.88 / 11.8^2 + 2 * 0.023 / 11.8 = 0.010 rad s, and gravity makes 0.10 m/s
/// of it. The position control, at 2.9 rad/s and with a damping of 0.87, lets that become 0.015 m. The limit is twice
/// that, since a fix may move the estimate by two standard deviations.
///
/// While the estimator fails, the vehicle gets no torque instead. It goes on at the rate that it had, which is no more
/// than the one here, so the same limit holds.
#[test]
fn a_part_that_fails_for_50_ms_does_not_disturb_the_flight() {
    let fails = Rc::new(Cell::new(false));
    let new_world = || world(1);
    let new_ins = |world: &World| ins(ekf, world);

    let world = new_world();
    let estimator = new_ins(&world);
    let (_, undisturbed) = fly_with_a_failure(world, estimator, geometric(), x500(), &Cell::new(false));
    let check = |name: &str, positions: &[Vector3<f64>]| check_distance(name, positions, &undisturbed, FAILURE_LIMIT);
    let failure = |since, fault| Some(Failure { since, fault });

    let world = new_world();
    let estimator = Unreliable::new(new_ins(&world), &fails);
    let (status, positions) = fly_with_a_failure(world, estimator, geometric(), x500(), &fails);
    check("estimator", &positions);
    let too_old = NavError::TimeMismatch {
        expected: Micros(15_072_000),
        found: Micros(15_020_000),
    };
    assert_eq!(
        (status.event, status.state),
        (None, failure(FAILS_FROM, too_old.into()))
    );

    let world = new_world();
    let estimator = new_ins(&world);
    let attitude_law = Unreliable::new(geometric(), &fails);
    let (status, positions) = fly_with_a_failure(world, estimator, attitude_law, x500(), &fails);
    check("attitude law", &positions);
    assert_eq!(status.attitude, failure(FAILS_FROM, PART_ERROR.into()));

    let world = new_world();
    let estimator = new_ins(&world);
    let vehicle = Unreliable::new(x500(), &fails);
    let (status, positions) = fly_with_a_failure(world, estimator, geometric(), vehicle, &fails);
    check("vehicle", &positions);
    // The first command after 15.024 s is due at 15.040 s.
    assert_eq!(status.command, failure(Micros(15_040_000), PART_ERROR.into()));
    assert_eq!(status.allocation, failure(FAILS_FROM, PART_ERROR.into()));
}

type FlightOf<V> = Flight<physics::Multirotor, InsWith<Ekf<State>>, LineOfSight<f64>, AttitudeController<f64>, V>;

/// The flight of `vehicle` at 15 s, just as it comes to a corner of 90 degrees.
fn at_a_corner<V>(seed: u64, vehicle: V) -> FlightOf<V>
where
    V: Vehicle<Actuators = [AngularVelocity; 4], Command: FromPath>,
{
    let world = world(seed);
    let estimator = ins(ekf, &world);
    let mut flight = flight(world, estimator, line_of_sight(), geometric(), vehicle);
    flight.follow(Leg::Line {
        from: point(0.0, 0.0, 250.0),
        to: point(500.0, 0.0, 250.0),
    });
    let _ = flight.fly(15);
    flight.follow(Leg::Line {
        from: point(70.0, 0.0, 250.0),
        to: point(70.0, 500.0, 250.0),
    });
    flight
}

/// The way of the vehicle through a corner, for 5 s. Its outer loop fails during `failing`.
fn positions_in_a_corner(failing: Range<Micros>) -> Vec<Vector3<f64>> {
    let fails = Rc::new(Cell::new(false));
    let mut flight = at_a_corner(1, UnreliableOuterLoop(Unreliable::new(x500(), &fails)));
    let mut positions = Vec::new();
    while flight.world.time() < Micros(20_000_000) {
        let failing = failing.contains(&flight.world.time());
        fails.set(failing);
        let moment = flight.step();
        positions.push(moment.position);
        assert_eq!(moment.output.status.state, None);
    }
    positions
}

/// The first command after the corner wants another attitude at once. From the second one on, the outer loop fails for
/// 100 ms, and the vehicle holds that attitude. Its direction hardly changes in this time, but its thrust should: it is
/// what a level vehicle needs, its weight. At the 45 degrees of tilt that the corner takes, that is 1 - sin 45 = 0.29 g
/// too little to the side, and as much too little upwards.
///
/// In the 0.12 s until the next command, this makes 0.34 m/s in both directions. The turn takes 5 * sqrt(2) / 9.8 =
/// 0.72 s at this tilt, and before its end the vehicle has nothing to spare to the side: 0.34 * 0.72 = 0.25 m. Then the
/// position control, at 2.9 rad/s and with a damping of 0.87, lets 0.34 m/s become another 0.05 m. Upwards it is only
/// these. Together that is sqrt(0.30^2 + 0.05^2) = 0.30 m.
#[test]
fn an_outer_loop_that_fails_in_a_corner_does_not_turn_the_vehicle_over() {
    let undisturbed = positions_in_a_corner(Micros(0)..Micros(0));
    let disturbed = positions_in_a_corner(Micros(15_004_000)..Micros(15_104_000));
    check_distance("outer loop in a corner", &disturbed, &undisturbed, 0.30);
}

/// An event that the estimator refuses changes nothing in it, and the IMU sample after it still counts. So the
/// actuators must do the same as without the event.
#[test]
fn an_event_that_the_estimator_refuses_does_not_stop_control() {
    let new_flight = || {
        let world = world(1);
        let estimator = ins(ekf, &world);
        let mut flight = flight(world, estimator, line_of_sight(), geometric(), x500());
        flight.follow(climb());
        flight
    };
    let (mut flight, mut undisturbed) = (new_flight(), new_flight());
    flight.fly(10);
    undisturbed.fly(10);
    let since = flight.world.time();
    for _ in 0..250 {
        let now = flight.world.time();
        let sample = SensorSample::Baro(BaroSample {
            pressure: pascals(100_000.0),
            sigma: pascals(0.0),
        });
        let refused = SensorEvent {
            measured_at: now,
            available_at: now,
            sample,
        };
        let moment = flight.step_with(|events| events.insert(0, refused));
        let fault = ControlFault::Navigation(NavError::Invalid {
            what: "barometer sigma",
        });
        assert_eq!(moment.output.status.event, Some(Failure { since, fault }));
        assert_eq!(moment.output.status.state, None);
        assert_eq!(moment.output.actuators, undisturbed.step().output.actuators);
    }
    assert_healthy(&flight.step().output.status);
}

/// The flight along the climbing line, at its start.
fn climbing(seed: u64) -> FlightOf<Multirotor> {
    let world = world(seed);
    let estimator = ins(ekf, &world);
    let mut flight = flight(world, estimator, line_of_sight(), geometric(), x500());
    flight.follow(climb());
    flight
}

/// How far the vehicle gets from the flight without the change within 10 s after `changed`, in metres. All the time but
/// then, no part may fail.
fn distance_after<F, E, L, A, V>(
    before: &Flight<F, E, L, A, V>,
    changed: Range<Micros>,
    change: fn(&mut Vec<SensorEvent>),
) -> f64
where
    F: Airframe<4>,
    E: Estimator,
    L: CourseLaw,
    A: AttitudeLaw,
    V: Vehicle<Command: FromPath>,
    Flight<F, E, L, A, V>: Clone,
{
    let end = Micros(changed.end.0.saturating_add(10_000_000));
    let positions = |changed| before.clone().fly_with_changed_events(changed, end, change);
    let (undisturbed, disturbed) = (positions(end..end), positions(changed));
    let distances = undisturbed
        .iter()
        .zip(&disturbed)
        .map(|(expected, moment)| (moment.position - expected.position).norm());
    distances.fold(0.0, f64::max)
}

fn lose_imu_sample(events: &mut Vec<SensorEvent>) {
    events.retain(|event| !matches!(event.sample, SensorSample::Imu(_)));
}

fn spoil_imu_sample(events: &mut Vec<SensorEvent>) {
    for event in events {
        if let SensorSample::Imu(increment) = &mut event.sample {
            increment.angle = increment.angle * f64::NAN;
        }
    }
}

const FAR_AHEAD: Micros = Micros(60_000_000);

fn stamp_imu_sample_with_the_future(events: &mut Vec<SensorEvent>) {
    for event in events {
        if matches!(event.sample, SensorSample::Imu(_)) {
            event.measured_at = FAR_AHEAD;
        }
    }
}

/// Many drivers take the difference of two stamps for the interval. So it fits the wrong stamp.
fn stamp_imu_sample_with_the_future_and_an_interval_that_fits(events: &mut Vec<SensorEvent>) {
    for event in events {
        if let SensorSample::Imu(increment) = &mut event.sample {
            let start = event.measured_at.since(increment.interval).unwrap();
            increment.interval = FAR_AHEAD.since(start).unwrap();
            event.measured_at = FAR_AHEAD;
        }
    }
}

/// How far one lost sample may take the vehicle from the flight without the loss, in metres. The flights with many
/// seeds below say where it comes from.
const LOST_SAMPLE_LIMIT: f64 = 0.05;

#[test]
fn a_bad_imu_sample_is_as_harmless_as_a_lost_one() {
    let mut before = climbing(1);
    let _ = before.fly(15);
    let one_sample = FAILS_FROM..Micros(15_028_000);
    for (name, change) in [
        ("missing", lose_imu_sample as fn(&mut Vec<SensorEvent>)),
        ("NaN", spoil_imu_sample),
        ("from the future", stamp_imu_sample_with_the_future),
        (
            "fits the future",
            stamp_imu_sample_with_the_future_and_an_interval_that_fits,
        ),
    ] {
        let distance = distance_after(&before, one_sample.clone(), change);
        println!("{name}: {distance:.4} m away");
        assert!(distance > 0.0 && distance < LOST_SAMPLE_LIMIT, "{name}: {distance}");
    }
}

/// A gap that would last until the next minute isn't believed, and the IMU data go on.
#[test]
fn a_gap_that_ends_in_the_future_changes_nothing() {
    let mut before = climbing(1);
    let _ = before.fly(15);
    let distance = distance_after(&before, FAILS_FROM..Micros(15_028_000), |events| {
        let now = events.last().unwrap().available_at;
        events.push(SensorEvent {
            measured_at: now,
            available_at: now,
            sample: SensorSample::ImuGap { until: FAR_AHEAD },
        });
    });
    assert_eq!(distance, 0.0);
}

/// 40 ms without IMU data, with a barometer sample inside that the filter fails on, and then a bad IMU sample.
///
/// The [`Ins`](strapdown::Ins) looks at the barometer sample when it has got across the hole, and for that it needs the
/// next IMU sample. So there are two steps with an error, first that of the bad sample and then the filter's. After the
/// second, there is a state again.
#[test]
fn an_error_inside_a_hole_does_not_stop_the_estimator() {
    let mut flight = climbing(1);
    let _ = flight.fly_with_changed_events(FAILS_FROM..FAILS_FROM, FAILS_FROM, lose_imu_sample);
    let hole = FAILS_FROM..Micros(15_064_000);
    let mut spoiled = 0_usize;
    while flight.world.time() < hole.end {
        let _ = flight.step_with(|events| {
            lose_imu_sample(events);
            for event in events {
                if let SensorSample::Baro(sample) = &mut event.sample {
                    // The filter squares this.
                    sample.sigma = pascals(1e160);
                    spoiled = spoiled.saturating_add(1);
                }
            }
        });
    }
    assert_eq!(spoiled, 1);
    let status = flight.step_with(spoil_imu_sample).output.status;
    assert!(status.event.is_some() && status.state.is_some());
    let status = flight.step().output.status;
    assert!(status.event.is_some() && status.state.is_none());
    assert_all_healthy(&flight.fly(5));
}

/// Flies with 50 seeds. For each distance that `fly` gives, these are the sorted ones of all flights.
fn with_many_seeds<const N: usize>(fly: impl Fn(u64) -> [f64; N] + Sync) -> [Vec<f64>; N] {
    let flights = every_flight(50, fly);
    array::from_fn(|distance| {
        let mut distances: Vec<f64> = flights.iter().map(|flight| flight[distance]).collect();
        distances.sort_by(f64::total_cmp);
        distances
    })
}

/// Checks the median and the largest of some sorted distances, in metres.
fn check_spread(name: &str, distances: &[f64], median_limit: f64, limit: f64) {
    let (median, largest) = (distances[distances.len() / 2], *distances.last().unwrap());
    println!("{name}: median {median:.3} m, at most {largest:.3} m");
    assert!(median < median_limit, "{name}: median {median}");
    assert!(largest < limit, "{name}: {largest}");
}

/// **These limits guard a measured spread. They don't come from a calculation.** With 300 seeds, one lost sample took
/// the vehicle 0.012 m from the flight without the loss (median), and 0.030 m at most. It is the same whether the
/// sample is lost after a fix or just before the next one.
///
/// Ten lost samples made 0.036 m (median), and 0.25 m at most. The spread is that wide because a fix has just moved the
/// estimate: the vehicle turns to correct for it, and the filter can't tell this turn from one that began inside the
/// gap. If the vehicle went on with its last torque, it would be 0.074 m and 0.70 m.
#[test]
fn lost_imu_samples_move_the_vehicle_no_farther_than_measured() {
    let [after_a_fix, before_a_fix, ten] = with_many_seeds(|seed| {
        let mut before = climbing(seed);
        let _ = before.fly(15);
        [
            FAILS_FROM..Micros(15_028_000),
            Micros(15_996_000)..Micros(16_000_000),
            FAILS_FROM..Micros(15_064_000),
        ]
        .map(|lost| distance_after(&before, lost, lose_imu_sample))
    });
    check_spread("one lost after a fix", &after_a_fix, 0.02, LOST_SAMPLE_LIMIT);
    check_spread("one lost before a fix", &before_a_fix, 0.02, LOST_SAMPLE_LIMIT);
    check_spread("ten lost", &ten, 0.05, 0.35);
}

/// 60 ms are missing, from 20 ms after a corner on. The vehicle gets no torque for all this time, and goes on turning
/// as fast as it did. After it, the filter must know the attitude well enough for the vehicle to fly on.
///
/// These limits guard a measured spread too. With 1000 seeds, the vehicle got 0.42 m from the flight without the loss
/// (median), and 1.5 m at most. With its last torque, it would turn ever faster, and it would be 0.77 m and 2.6 m.
#[test]
fn a_hole_in_a_corner_moves_the_vehicle_no_farther_than_measured() {
    let hole = Micros(15_020_000)..Micros(15_080_000);
    let [distances] = with_many_seeds(|seed| {
        [distance_after(
            &at_a_corner(seed, x500()),
            hole.clone(),
            lose_imu_sample,
        )]
    });
    check_spread("60 ms lost in a corner", &distances, 0.6, 2.0);
}

/// One IMU sample in four is lost, for a minute. The vehicle stays within the limits of a flight without a loss, and
/// the status says how much is missing.
#[test]
fn it_flies_on_with_three_quarters_of_the_imu_data() {
    let [cross_tracks, heights] = with_many_seeds(|seed| {
        let mut flight = climbing(seed);
        let mut moments = Vec::new();
        let mut without_imu_data = 0.0;
        while flight.world.time() < Micros(60_000_000) {
            let is_lost = flight.world.time().0 % 16_000 == 4_000;
            let moment = if is_lost {
                flight.step_with(lose_imu_sample)
            } else {
                flight.step()
            };
            assert_eq!(moment.output.status.state.is_some(), is_lost);
            without_imu_data += moment.output.status.without_imu_data.as_seconds();
            moments.push(moment);
        }
        assert!((without_imu_data - 15.0).abs() < 0.01, "{without_imu_data} s");
        let off = |moment: &Moment<_>| moment.height - height_of(&climb(), &moment.position);
        [
            rms(moments.iter().map(|moment| cross_track(&climb(), &moment.position))),
            rms(moments.iter().map(off)),
        ]
    });
    check_spread(
        "one in four lost, from the leg",
        &cross_tracks,
        CROSS_TRACK_LIMIT,
        CROSS_TRACK_LIMIT,
    );
    check_spread("one in four lost, in height", &heights, HEIGHT_LIMIT, HEIGHT_LIMIT);
}

/// An aircraft loses as much of its motion with a sample as a multirotor. With 300 seeds it got 0.007 m away from the
/// flight without the loss (median), and 0.021 m at most. So the same limit guards it.
#[test]
fn one_lost_imu_sample_moves_an_aircraft_no_farther_than_a_multirotor() {
    let [_, wind] = fixed_wing::WINDS;
    let mut before = fixed_wing::flight(ekf, fixed_wing::line_of_sight(), fixed_wing::geometric(), wind);
    before.follow(fixed_wing::climb());
    let _ = before.fly(15);
    let distance = distance_after(&before, FAILS_FROM..Micros(15_028_000), lose_imu_sample);
    println!("missing, fixed-wing: {distance:.4} m away");
    assert!(distance > 0.0 && distance < LOST_SAMPLE_LIMIT, "{distance}");
}

fn stick_airspeed_at_zero(events: &mut Vec<SensorEvent>) {
    for event in events {
        if let SensorSample::Airspeed(reading) = &mut event.sample {
            reading.dynamic_pressure = pascals(0.0);
        }
    }
}

/// At sea level, an airspeed of 50 m/s has this dynamic pressure.
fn stick_airspeed_at_50_meters_per_second(events: &mut Vec<SensorEvent>) {
    for event in events {
        if let SensorSample::Airspeed(reading) = &mut event.sample {
            reading.dynamic_pressure = pascals(1_531.0);
        }
    }
}

fn lose_airspeed(events: &mut Vec<SensorEvent>) {
    events.retain(|event| !matches!(event.sample, SensorSample::Airspeed(_)));
}

/// The pitot tube fails after 20 s of a climb, for 40 s, and then it works again. All the time, the aircraft keeps to
/// the usual limits, and only the status of the airspeed shows the failure.
#[test]
fn without_an_airspeed_the_aircraft_stays_on_its_leg_and_fast_enough() {
    // With the step after it, the next good reading comes.
    let failure = Micros(20_000_000)..Micros(60_004_000);
    // A dead sensor is noticed once its last reading is 0.3 s old. There is one every 20 ms.
    let stuck = (
        "airspeed stuck at zero",
        stick_airspeed_at_zero as fn(&mut Vec<SensorEvent>),
        ControlFault::AirspeedNotBelieved,
        Micros(20_000_000),
    );
    let far_too_high = (
        "airspeed stuck at 50 m/s",
        stick_airspeed_at_50_meters_per_second as fn(&mut Vec<SensorEvent>),
        ControlFault::AirspeedNotBelieved,
        Micros(20_000_000),
    );
    let dead = (
        "no airspeed",
        lose_airspeed as fn(&mut Vec<SensorEvent>),
        ControlFault::AirspeedMissing,
        Micros(20_280_000),
    );
    for (name, change, fault, noticed) in [stuck, far_too_high, dead] {
        for wind in fixed_wing::WINDS {
            let mut flight = fixed_wing::flight(ekf, fixed_wing::line_of_sight(), fixed_wing::geometric(), wind);
            flight.follow(fixed_wing::climb());
            let mut moments = flight.fly_with_changed_events(failure.clone(), Micros(80_000_000), change);
            fixed_wing::check_flight(&format!("{name}, wind {wind:?}"), &moments, fixed_wing::climb());

            let failures: Vec<_> = moments
                .iter_mut()
                .filter_map(|moment| moment.output.status.airspeed.take())
                .collect();
            assert_all_healthy(&moments);
            let first = failures.first().unwrap();
            let late = first.since.since(noticed).unwrap();
            assert!(late < Micros(20_000), "{name}: {first:?}");
            assert_eq!(first.fault, fault);
            assert!(failures.iter().all(|failure| failure == first), "{name}");
            // From then on until the sensor works again.
            let lasted = Micros(60_004_000).since(first.since).unwrap();
            assert_eq!(failures.len(), usize::try_from(lasted.0 / SAMPLE.0).unwrap(), "{name}");
        }
    }
}

/// Water or ice blocks the front of the pitot tube after 20 s of a climb, and its static port stays open. So the tube
/// holds the pressure that it has. That of the air around falls with each metre, and the reading grows.
///
/// While it is believed, the aircraft takes itself for too fast and flies too low. The limits are those of a failure
/// that a person on the ground can still handle: never more than 40 m too low, and back to 10 m at the `end`. The
/// aircraft in `world` is on its `leg` already, with this `airspeed` in m/s.
fn check_blocked_tube(name: &str, world: Simulator<Aerosonde, 4>, airspeed: f64, leg: Leg, end: Micros) {
    let air = |height: f64| standard_atmosphere(meters(height)).unwrap();
    let static_pressure = |height: f64| air(height).pressure.get::<pressure::pascal>();
    let estimator = ins(ekf, &world);
    let mut flight = fixed_wing::flight_in(world, estimator, fixed_wing::line_of_sight(), fixed_wing::geometric());
    flight.leg_speed = meters_per_second(airspeed);
    flight.follow(leg);
    let mut moments = flight.fly(20);
    let mut height = moments.last().unwrap().height;
    let held = static_pressure(height) + air(height).density.value / 2.0 * airspeed * airspeed;
    while flight.world.time() < end {
        let reading = held - static_pressure(height);
        let moment = flight.step_with(|events| {
            for event in events {
                if let SensorSample::Airspeed(sample) = &mut event.sample {
                    sample.dynamic_pressure = pascals(reading);
                }
            }
        });
        height = moment.height;
        moments.push(moment);
    }

    let below = |moment: &Moment<_>| height_of(&leg, &moment.position) - moment.height;
    let lowest = moments.iter().map(below).fold(0.0, f64::max);
    let last = moments.last().unwrap();
    let airspeeds = moments.iter().map(|moment| moment.airspeed);
    let slowest = airspeeds.fold(f64::INFINITY, f64::min);
    let failure = last.output.status.airspeed;
    println!(
        "{name}: {lowest:.1} m too low at most, {:.1} m at the end, {slowest:.1} m/s at least, noticed at {:?}",
        below(last),
        failure.map(|failure| failure.since),
    );
    assert!(lowest < 40.0, "{name}: {lowest} m too low");
    assert!(below(last).abs() < 10.0, "{name}: {} m too low", below(last));
    assert!(slowest > fixed_wing::SLOWEST, "{name}: {slowest} m/s");
    assert_eq!(failure.unwrap().fault, ControlFault::AirspeedNotBelieved, "{name}");
}

#[test]
fn a_pitot_tube_that_blocks_in_a_climb_is_found_out() {
    for wind in fixed_wing::WINDS {
        let world = fixed_wing::world(1, wind, steady_wind(wind));
        let name = format!("blocked, wind {wind:?}");
        check_blocked_tube(
            &name,
            world,
            fixed_wing::AIRSPEED,
            fixed_wing::climb(),
            Micros(120_000_000),
        );
    }
}

/// The motor pulls less there, so the aircraft has no power left to climb at a lower reading than near the ground. If
/// that reading is still believed, the aircraft stops climbing, the reading stops growing, and nobody notices.
///
/// 28 m/s in 2.5 km has the dynamic pressure of 25 m/s in 250 m. The aircraft climbs by 7 m in 100 m, which is about as
/// steep as its motor allows there with the wind from behind.
#[test]
fn a_pitot_tube_that_blocks_in_a_climb_in_thin_air_is_found_out() {
    let airspeed = 28.0;
    let leg = Leg::Line {
        from: point(0.0, 0.0, 2_500.0),
        to: point(6_000.0, 0.0, 2_920.0),
    };
    for wind in fixed_wing::WINDS {
        let world = fixed_wing::world_at(2_500.0, airspeed, 1, wind, steady_wind(wind));
        let name = format!("blocked in thin air, wind {wind:?}");
        check_blocked_tube(&name, world, airspeed, leg, Micros(160_000_000));
    }
}
