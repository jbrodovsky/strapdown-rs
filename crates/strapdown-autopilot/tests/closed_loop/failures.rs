//! What the autopilot does when a part fails or a sensor sends nothing, or nonsense.

use std::cell::Cell;
use std::rc::Rc;

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{AngularVelocity, Time};
use strapdown::{
    BaroSample, Body, Estimator, MeasurementReport, Micros, NavError, NavSolution, SensorEvent, SensorSample,
    TorqueVector, Vec3,
};
use strapdown_autopilot::regulate::geometric::{AttitudeReference, AttitudeState};
use strapdown_autopilot::regulate::{ControlError, Controller};
use strapdown_autopilot::{
    Allocated, AttitudeLaw, AttitudeThrust, ControlFault, Failure, FlightState, FromPath, Status, TorqueThrust, Vehicle,
};

use crate::flight::assert_healthy;
use crate::multirotor::{World, climb, flight, geometric, line_of_sight, world, x500};
use crate::sensing::{ekf, ins, pascals};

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
    fn hold(&mut self, missing: &Vec3<Body, TorqueVector>) {
        self.part.hold(missing);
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

/// Any of these failures leaves the rotors at their speeds for 13 samples, 52 ms. A flight of the same seed without a
/// failure shows what that changes.
///
/// A fix moves the estimate by about 0.14 m, for which the vehicle wants 0.14 / (0.6 * 0.2) = 1.2 m/s^2, or 7 degrees
/// of tilt. The torque for that is 3 N m/rad * 0.12 = 0.37 N m, and it turns the vehicle at 17 rad/s^2. If it stays for
/// 52 ms, that makes 0.88 rad/s and 0.023 rad too much. The attitude control, critically damped at 11.8 rad/s, takes
/// them back. Until then their integral is 0.88 / 11.8^2 + 2 * 0.023 / 11.8 = 0.010 rad s, and gravity makes 0.10 m/s
/// of it. The position control, at 2.9 rad/s and with a damping of 0.87, lets that become 0.015 m. The limit is twice
/// that, since a fix may move the estimate by two standard deviations.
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
    assert_eq!(status.estimator, failure(FAILS_FROM, too_old.into()));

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
        assert_eq!(moment.output.status.estimator, Some(Failure { since, fault }));
        assert_eq!(moment.output.actuators, undisturbed.step().output.actuators);
    }
    assert_healthy(&flight.step().output.status);
}

/// Where the vehicle is during the climb, until [`COMPARED_UNTIL`]. From [`FAILS_FROM`] to `until`, `change` changes
/// the events of each step.
fn multirotor_with_changed_events(until: Micros, change: fn(&mut Vec<SensorEvent>)) -> Vec<Vector3<f64>> {
    let world = world(1);
    let estimator = ins(ekf, &world);
    let mut flight = flight(world, estimator, line_of_sight(), geometric(), x500());
    flight.follow(climb());
    let moments = flight.fly_with_changed_events(FAILS_FROM..until, COMPARED_UNTIL, change);
    moments.iter().map(|moment| moment.position).collect()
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

fn stamp_imu_sample_with_the_future(events: &mut Vec<SensorEvent>) {
    for event in events {
        if matches!(event.sample, SensorSample::Imu(_)) {
            event.measured_at = Micros(60_000_000);
        }
    }
}

/// The rotors keep their speeds until the next sample, and the estimate goes on at its last velocity and attitude. The
/// limit has two parts:
///
/// - The motion that is lost. After a usual fix the vehicle wants 1.2 m/s^2, and its torque turns it at 17 rad/s^2, as
///   calculated above. In 4 ms that makes 0.005 m/s and 17 * 0.004^2 / 2 = 0.00014 rad. The next fix is up to 1 s away,
///   and until then they become 0.005 + 9.8 * 0.00014 / 2 = 0.006 m. A fix of two standard deviations makes it twice
///   that.
/// - The next fix. [`Coast`](strapdown::Coast) has noise for gaps of a second, 5 m/s^2 per root hertz. After 4 ms of
///   it, the filter is unsure of its velocity by 0.3 m/s, and takes that of the fix, which is off by 0.1 m/s to the
///   north and to the east. Until the fix after that, this makes 0.1 m, and 3 standard deviations are 0.3 m.
const LOST_SAMPLE_LIMIT: f64 = 2.0 * 0.006 + 0.3;

#[test]
fn one_bad_or_missing_imu_sample_moves_a_multirotor_by_a_third_of_a_metre_at_most() {
    let undisturbed = multirotor_with_changed_events(FAILS_FROM, lose_imu_sample);
    let next_sample = Micros(15_028_000);
    for (name, change) in [
        ("missing", lose_imu_sample as fn(&mut Vec<SensorEvent>)),
        ("NaN", spoil_imu_sample),
        ("from the future", stamp_imu_sample_with_the_future),
    ] {
        check_distance(
            name,
            &multirotor_with_changed_events(next_sample, change),
            &undisturbed,
            LOST_SAMPLE_LIMIT,
        );
    }
}

/// As with one sample, but for 40 ms:
///
/// - The motion that is lost makes 0.05 m/s and 17 * 0.04^2 / 2 = 0.014 rad. Until the next fix they become
///   0.05 + 9.8 * 0.014 / 2 = 0.12 m, and twice that after a fix of two standard deviations.
/// - The filter is unsure of its velocity by 1 m/s, and takes that of the next fix. This makes 0.3 m again.
#[test]
fn ten_missing_imu_samples_in_a_row_move_the_vehicle_by_half_a_metre_at_most() {
    const LIMIT: f64 = 2.0 * 0.12 + 0.3;
    let undisturbed = multirotor_with_changed_events(FAILS_FROM, lose_imu_sample);
    let ten_samples_later = Micros(15_064_000);
    let positions = multirotor_with_changed_events(ten_samples_later, lose_imu_sample);
    check_distance("ten missing", &positions, &undisturbed, LIMIT);
}
