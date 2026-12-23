//! What a gap in the IMU data does to the filter.
//!
//! The truth steers these flights. So they show the filter alone, and not how a vehicle flies on what it makes of a
//! gap, which `failures` shows. Each flight is recorded once, and then every filter gets it with every gap.
//!
//! **What is promised:** the filter is as wrong as it says at the end of a gap and after each of the next three fixes,
//! and its gates let good fixes pass. That holds for gaps of up to 300 ms while the vehicle flies straight ahead. Around
//! a corner it holds up to 80 ms, but for the first two of these exceptions:
//!
//! - **The turn begins in the last 20 ms of the gap.** The sample after it then shows only how the turn begins. The tilt
//!   can be 1.3 times as wrong as stated. The worst that was found are 40 ms from 28 ms before the corner on. The mean
//!   NEES of all states was 1.18 there.
//! - **An x500 loses 80 ms from 20 ms after the corner on.** After the second fix, its tilt is 1.2 times as wrong as
//!   stated.
//! - **An x500 loses 100 ms.** The filter isn't too sure at the end of the gap, but it gets so with the next fixes. After
//!   the second one, the tilt can be 1.6 times as wrong as stated. An Aerosonde turns more slowly and needs no exception.
//! - **The gap has 300 ms.** The attitude is lost. The solution states a tilt that is uncertain by more than 5 degrees,
//!   and an application has to start afresh.
//!
//! In the second and third of them, the magnetometer makes the filter too sure. The tilt is wrong by several degrees
//! then, which turns the measured field, and the filter [doesn't count that](strapdown::mag#what-the-model-leaves-out).
//! In these two, without a magnetometer, the tilt was at most as wrong as stated after each fix.
//!
//! **How it is measured:** the mean NEES over 200 flights has to be in the band that holds 99.9 % of such means if the
//! filter is right. More than 1,500 means are checked here, so that many would leave a band of 95 % by chance.

use std::array;
use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;

use strapdown::nalgebra::Matrix3;
use strapdown::uom::si::{angle, length};
use strapdown::{
    Covariance, Estimator, Geodetic, InsFilter, MeasurementKind, MeasurementReport, Micros, NavError, NavSolution,
    Outcome, SensorEvent, SensorSample,
};
use strapdown_autopilot::{AttitudeLaw, CourseLaw, FromPath, Leg, Vehicle};
use strapdown_physics::Airframe;

use crate::consistency::{Nees, band_of_all, band_of_the_tilt, drawn_start, every_flight, mean, true_state};
use crate::flight::{Flight, point};
use crate::sensing::{
    EXTRA_STATES, InsWith, STATES, State, StateCovariance, ekf, ins_from, moderate_gusts, plane, ukf,
};
use crate::{fixed_wing, multirotor};

const FLIGHTS: u32 = 200;

/// With what probability a mean NEES is in its band if the filter is right.
const PROBABILITY_OF_THE_BAND: f64 = 0.999;

/// How long the gaps are.
const LENGTHS: [Micros; 7] = [
    Micros(4_000),
    Micros(20_000),
    Micros(40_000),
    Micros(60_000),
    Micros(80_000),
    Micros(100_000),
    Micros(300_000),
];

/// If the solution states a tilt with a larger deviation than this, in degrees, the attitude is lost.
const LOST_TILT: f64 = 5.0;

/// When the vehicle turns from north to east.
const CORNER: Micros = Micros(9_000_000);

/// When the gaps begin, in milliseconds after the corner: first while the vehicle flies straight ahead, and then from
/// before the turn until the vehicle turns fast.
const STARTS: [i64; 8] = [STRAIGHT_AHEAD, -60, -40, -20, 0, 20, 40, 60];
const STRAIGHT_AHEAD: i64 = -4_000;

const X500: &str = "x500";
const AEROSONDE: &str = "Aerosonde";

/// An estimator that knows the truth.
struct Truthful(Rc<RefCell<NavSolution>>);

impl Estimator for Truthful {
    fn handle(&mut self, _: &SensorEvent, _: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        Ok(())
    }

    fn solution(&self) -> NavSolution {
        *self.0.borrow()
    }
}

/// `truth` as a solution. Nobody asks how uncertain it is.
fn solution_of(truth: &State, time: Micros) -> NavSolution {
    NavSolution {
        time,
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        accel_bias: truth.accel_bias(),
        gyro_bias: truth.gyro_bias(),
        position_covariance: Covariance::from_si(Matrix3::zeros()),
        velocity_covariance: Covariance::from_si(Matrix3::zeros()),
        attitude_covariance: Covariance::from_si(Matrix3::zeros()),
    }
}

/// The moment of an IMU sample.
struct Step {
    time: Micros,
    truth: State,
    /// What the sensors sent since the step before.
    events: Vec<SensorEvent>,
}

fn later(time: Micros, by: Micros) -> Micros {
    Micros(time.0.saturating_add(by.0))
}

/// How much later the corner and the gaps of the flight with this seed come. The fixes come once a second, so that over
/// 25 flights the gaps have every place between two of them.
fn delay(seed: u64) -> Micros {
    Micros((seed % 25).saturating_mul(40_000))
}

fn corner(seed: u64) -> Micros {
    later(CORNER, delay(seed))
}

/// Records a flight to the north and then to the east, until there have been three fixes after the last gap.
fn record<F, L, A, V>(mut flight: Flight<F, Truthful, L, A, V>, known: &RefCell<NavSolution>, seed: u64) -> Vec<Step>
where
    F: Airframe<4>,
    L: CourseLaw,
    A: AttitudeLaw,
    V: Vehicle<Command: FromPath>,
{
    let corner = corner(seed);
    let mut steps = Vec::new();
    flight.follow(line_from_here(&flight, [1.0, 0.0]));
    while flight.world.time() < later(corner, Micros(4_000_000)) {
        let time = flight.world.time();
        if time == corner {
            flight.follow(line_from_here(&flight, [0.0, 1.0]));
        }
        let truth = true_state(&flight.world);
        known.replace(solution_of(&truth, time));
        let mut events = Vec::new();
        let _ = flight.step_with(|sent| events.clone_from(sent));
        steps.push(Step { time, truth, events });
    }
    steps
}

/// A level line of 5 km from where the vehicle is, in this direction to the north and to the east.
fn line_from_here<F, E, L, A, V>(flight: &Flight<F, E, L, A, V>, [north, east]: [f64; 2]) -> Leg
where
    F: Airframe<4>,
    V: Vehicle,
{
    let position = flight.world.state().position;
    let here = plane().to_local(&position).get::<length::meter>();
    let height = Geodetic::from_ecef(&position).unwrap().height().get::<length::meter>();
    Leg::Line {
        from: point(here.x, here.y, height),
        to: point(here.x + 5_000.0 * north, here.y + 5_000.0 * east, height),
    }
}

fn record_a_multirotor(seed: u64) -> Vec<Step> {
    let world = multirotor::world_in(seed, moderate_gusts(multirotor::WIND, 5.0, seed));
    let known = Rc::new(RefCell::new(solution_of(&true_state(&world), world.time())));
    let flight = multirotor::flight(
        world,
        Truthful(Rc::clone(&known)),
        multirotor::line_of_sight(),
        multirotor::geometric(),
        multirotor::x500(),
    );
    record(flight, &known, seed)
}

fn record_an_aircraft(seed: u64) -> Vec<Step> {
    let [_, wind] = fixed_wing::WINDS;
    let world = fixed_wing::world(seed, wind, moderate_gusts(wind, 25.0, seed));
    let known = Rc::new(RefCell::new(solution_of(&true_state(&world), world.time())));
    let flight = fixed_wing::flight_in(
        world,
        Truthful(Rc::clone(&known)),
        fixed_wing::line_of_sight(),
        fixed_wing::geometric(),
    );
    record(flight, &known, seed)
}

/// What a filter makes of a gap.
#[derive(Default)]
struct AfterGap {
    /// At the end of the gap, and after each of the next three fixes.
    nees: Vec<Nees>,
    /// The deviation of the tilt that the solution states at the end of the gap, in degrees: the larger of the two.
    stated_tilt: f64,
    /// How many positions and velocities of the three fixes were rejected.
    rejected: usize,
}

/// Goes on with a copy of `ins`, over a gap that is told when the IMU data come back. `steps` begin where the gap does.
fn cross<K>(mut ins: InsWith<K>, steps: &[Step], gap: &Range<Micros>) -> AfterGap
where
    K: InsFilter<f64, EXTRA_STATES, STATES>,
{
    let mut after = AfterGap::default();
    let mut fixes = 0_usize;
    let mut announcement = Some(SensorEvent {
        measured_at: gap.start,
        available_at: gap.end,
        sample: SensorSample::ImuGap { until: gap.end },
    });
    for step in steps {
        for event in &step.events {
            let is_imu = matches!(event.sample, SensorSample::Imu(_));
            if is_imu && event.measured_at <= gap.end {
                continue;
            }
            if let Some(gap) = announcement.take_if(|_| is_imu) {
                ins.handle(&gap, &mut |_| {}).unwrap();
            }
            let is_fix = matches!(event.sample, SensorSample::Gnss(_)) && event.measured_at > gap.end;
            fixes = fixes.saturating_add(usize::from(is_fix));
            ins.handle(event, &mut |report| {
                let is_of_a_fix = matches!(
                    report.kind,
                    MeasurementKind::GnssPosition | MeasurementKind::GnssVelocity
                );
                let is_rejected = is_of_a_fix && report.outcome != Outcome::Accepted;
                after.rejected = after.rejected.saturating_add(usize::from(is_rejected));
            })
            .unwrap();
        }
        // The filter is at the end of the gap first, and later at every third step.
        let truth = steps.iter().find(|step| step.time == ins.filter_time());
        if let Some(step) = truth.filter(|step| step.time >= gap.end && after.nees.len() <= fixes) {
            if after.nees.is_empty() {
                let [north, east, _] = ins
                    .solution()
                    .attitude_covariance
                    .standard_deviations::<angle::degree>();
                after.stated_tilt = north.max(east);
            }
            after.nees.push(Nees::new(&ins, &step.truth));
        }
        if after.nees.len() > 3 {
            break;
        }
    }
    after
}

/// One filter in one flight: what it makes of each of [`LENGTHS`], from each of [`STARTS`] on.
fn cross_all<K>(filter: fn(State, &StateCovariance) -> K, steps: &[Step], seed: u64) -> [Vec<AfterGap>; STARTS.len()]
where
    K: InsFilter<f64, EXTRA_STATES, STATES>,
    InsWith<K>: Clone,
{
    let first = steps.first().unwrap();
    let mut ins = ins_from(filter, &drawn_start(&first.truth, first.time, seed));
    let mut begun = 0;
    STARTS.map(|after_the_corner| {
        let start = Micros(
            corner(seed)
                .0
                .saturating_add_signed(after_the_corner.saturating_mul(1_000)),
        );
        let begins = steps.iter().position(|step| step.time > start).unwrap();
        for event in steps[begun..begins].iter().flat_map(|step| &step.events) {
            ins.handle(event, &mut |_| {}).unwrap();
        }
        begun = begins;
        let gaps = LENGTHS.map(|length| start..later(start, length));
        gaps.iter()
            .map(|gap| cross(ins.clone(), &steps[begins..], gap))
            .collect()
    })
}

/// The largest mean NEES that is allowed.
#[derive(Clone, Copy)]
struct Largest {
    of_all: f64,
    of_the_tilt: f64,
}

/// How wrong a filter may be after a gap. The numbers are over 200 flights.
struct Limits {
    at_the_end: Largest,
    /// After each of the three fixes.
    after_a_fix: Largest,
    /// How many of the 1,200 positions and velocities of the three fixes are rejected.
    rejected: usize,
}

impl Limits {
    /// Those for a gap that begins `start` milliseconds after the corner. `None` if the attitude is lost.
    fn after(vehicle: &str, start: i64, length: Micros) -> Option<Self> {
        let right = Largest {
            of_all: *band_of_all(FLIGHTS, PROBABILITY_OF_THE_BAND).end(),
            of_the_tilt: *band_of_the_tilt(FLIGHTS, PROBABILITY_OF_THE_BAND).end(),
        };
        let tilt = |of_the_tilt| Largest { of_the_tilt, ..right };
        let both = |of_all, of_the_tilt| Largest { of_all, of_the_tilt };
        // The comments give the largest numbers measured, first for all states and then for the tilt.
        let (at_the_end, after_a_fix) = match (vehicle, start, length.0 / 1_000) {
            (_, STRAIGHT_AHEAD, _) => (right, right),
            (_, _, 300) => return None,
            // The turn begins in the last 20 ms: 1.08 and 1.62.
            (X500, -60, 80) | (X500, -40, 60) | (X500, -20, 40) => (both(1.1, 1.7), both(1.1, 1.7)),
            // The same: 1.03 and 1.33.
            (AEROSONDE, -60, 80) | (AEROSONDE, -40, 60) => (tilt(1.4), tilt(1.4)),
            // The magnetometer: 1.04 and 1.41.
            (X500, 20, 80) => (right, tilt(1.45)),
            // The magnetometer: 1.17 and 1.74.
            (X500, -60 | -40 | 0, 100) => (right, both(1.2, 1.8)),
            // The magnetometer: 1.12 and 1.13.
            (X500, -20, 100) => (right, Largest { of_all: 1.2, ..right }),
            // The magnetometer: 1.26 and 2.57.
            (X500, 20, 100) => (right, both(1.3, 2.7)),
            // The magnetometer: 1.08 and 1.85.
            (X500, 40, 100) => (right, tilt(1.95)),
            _ => (right, right),
        };
        let rejected = match (vehicle, start, length.0 / 1_000) {
            // 10 were measured.
            (X500, 20, 100) => 10,
            // It should be 1.2 of them, and it is more than 5 in one of 700 cases.
            _ => 5,
        };
        Some(Self {
            at_the_end,
            after_a_fix,
            rejected,
        })
    }

    /// What a filter has to keep, and whether it did. The means are those at the end of the gap and after each fix.
    fn promises(&self, of_all: &[f64; 4], of_the_tilt: &[f64; 4], rejected: usize) -> Vec<(&'static str, bool)> {
        let least_of_all = *band_of_all(FLIGHTS, PROBABILITY_OF_THE_BAND).start();
        let after_fixes = |means: &[f64; 4], limit: f64| means[1..].iter().all(|mean| *mean <= limit);
        vec![
            ("too sure at the end", of_all[0] <= self.at_the_end.of_all),
            (
                "too sure of the tilt at the end",
                of_the_tilt[0] <= self.at_the_end.of_the_tilt,
            ),
            ("too sure after a fix", after_fixes(of_all, self.after_a_fix.of_all)),
            (
                "too sure of the tilt after a fix",
                after_fixes(of_the_tilt, self.after_a_fix.of_the_tilt),
            ),
            ("too careful after three fixes", of_all[3] >= least_of_all),
            ("good fixes rejected", rejected <= self.rejected),
        ]
    }
}

/// What is wrong with what a filter made of one gap in all flights, if anything.
fn faults(name: &str, gaps: &[&AfterGap], limits: Option<Limits>) -> Vec<String> {
    let of_all: [f64; 4] = array::from_fn(|look| mean(gaps.iter().map(|gap| gap.nees[look].all)));
    let of_the_tilt: [f64; 4] = array::from_fn(|look| mean(gaps.iter().map(|gap| gap.nees[look].tilt)));
    let rejected: usize = gaps.iter().map(|gap| gap.rejected).sum();
    let tilts = || gaps.iter().map(|gap| gap.stated_tilt);
    let (least, most) = (tilts().fold(f64::INFINITY, f64::min), tilts().fold(0.0, f64::max));
    println!(
        "{name}: NEES {of_all:.2?}, of the tilt {of_the_tilt:.2?}, {rejected} rejected, a tilt of {least:.1} to \
         {most:.1} degrees stated"
    );

    let promises = limits.map_or_else(
        || vec![("the tilt is stated as if it were known", least > LOST_TILT)],
        |limits| limits.promises(&of_all, &of_the_tilt, rejected),
    );
    let broken = promises.into_iter().filter(|(_, is_kept)| !is_kept);
    broken.map(|(fault, _)| format!("{name}: {fault}")).collect()
}

fn check_vehicle(vehicle: &str, record: fn(u64) -> Vec<Step>) {
    let flights = every_flight(FLIGHTS, |seed| {
        let steps = record(seed);
        [cross_all(ekf, &steps, seed), cross_all(ukf, &steps, seed)]
    });
    let mut all_faults = Vec::new();
    for (filter, filter_name) in ["EKF", "UKF"].into_iter().enumerate() {
        for (place, start) in STARTS.into_iter().enumerate() {
            for (index, length) in LENGTHS.into_iter().enumerate() {
                let name = format!("{vehicle}, {filter_name}, {} ms from {start} ms", length.0 / 1_000);
                let gaps: Vec<_> = flights.iter().map(|flight| &flight[filter][place][index]).collect();
                all_faults.extend(faults(&name, &gaps, Limits::after(vehicle, start, length)));
            }
        }
    }
    assert!(all_faults.is_empty(), "{all_faults:#?}");
}

#[test]
fn after_a_gap_the_filter_of_a_multirotor_is_as_wrong_as_it_says() {
    check_vehicle(X500, record_a_multirotor);
}

#[test]
fn after_a_gap_the_filter_of_an_aircraft_is_as_wrong_as_it_says() {
    check_vehicle(AEROSONDE, record_an_aircraft);
}
