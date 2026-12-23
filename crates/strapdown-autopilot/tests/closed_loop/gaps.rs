//! What a gap in the IMU data does to the filter.
//!
//! The truth steers these flights. So they show the filter alone, and not how a vehicle flies on what it makes of a
//! gap, which `failures` shows. Each flight is recorded once, and then every filter gets it with every gap.
//!
//! **What is promised:** after a gap of up to 100 ms, and of up to 300 ms while the vehicle flies straight ahead, the
//! filter is as wrong as it says, and its gates let good fixes pass. After 300 ms in a corner that nobody measured, the
//! attitude is lost. The solution then states a tilt that is uncertain by more than 5 degrees, and an application has to
//! start afresh.
//!
//! **How it is measured:** the band for the mean NEES is that of 100 flights. It holds 95 % of such means, and there
//! are 36 of them here, so one or two would be outside by chance. That is why the means are over 200 flights.
//!
//! Over 600 flights, the mean NEES was between 0.98 and 1.04 of what it should be after three fixes, and at most 1.04 at
//! the end of a gap. For the x500 after 300 ms straight ahead, it was 0.94 after three fixes: there the filter is a
//! little too careful.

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

use crate::consistency::{Nees, band_of_all, drawn_start, every_flight, gusts, mean, true_state};
use crate::flight::{Flight, point};
use crate::sensing::{EXTRA_STATES, InsWith, STATES, State, StateCovariance, ekf, ins_from, plane, ukf};
use crate::{fixed_wing, multirotor};

const FLIGHTS: u32 = 200;
const FLIGHTS_OF_THE_BAND: u32 = 100;

/// How long the gaps are.
const LENGTHS: [Micros; 5] = [
    Micros(4_000),
    Micros(20_000),
    Micros(60_000),
    Micros(100_000),
    Micros(300_000),
];

/// After a longer gap in a corner, the attitude is lost.
const LONGEST_IN_A_CORNER: Micros = Micros(100_000);

/// If the solution states a tilt with a larger deviation than this, in degrees, the attitude is lost.
const LOST_TILT: f64 = 5.0;

/// How many of the 1,200 positions and velocities after 200 gaps the gates may reject. It should be 1.2 of them, and it
/// is more than 5 in one of 700 cases.
const MOST_REJECTED: usize = 5;

/// When the vehicle turns from north to east, and when the gap begins that comes before that.
const CORNER: Micros = Micros(9_000_000);
const STRAIGHT: Micros = Micros(5_000_000);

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

/// When the gap in the corner begins: 20, 40 or 60 ms after the corner.
fn in_the_corner(seed: u64) -> Micros {
    let after = Micros((seed / 25 % 3).saturating_add(1).saturating_mul(20_000));
    later(later(CORNER, delay(seed)), after)
}

/// Records a flight to the north and then to the east, until there have been three fixes after the last gap.
fn record<F, L, A, V>(mut flight: Flight<F, Truthful, L, A, V>, known: &RefCell<NavSolution>, seed: u64) -> Vec<Step>
where
    F: Airframe<4>,
    L: CourseLaw,
    A: AttitudeLaw,
    V: Vehicle<Command: FromPath>,
{
    let corner = later(CORNER, delay(seed));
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
    let world = multirotor::world_in(gusts(multirotor::WIND, 5.0, seed), seed);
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
    let world = fixed_wing::world_in(wind, gusts(wind, 25.0, seed), seed);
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
    /// The NEES of all states at the end of the gap, and after each of the next three fixes.
    nees: Vec<f64>,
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
            after.nees.push(Nees::new(&ins, &step.truth).all);
        }
        if after.nees.len() > 3 {
            break;
        }
    }
    after
}

/// One filter in one flight: what it makes of each of [`LENGTHS`], straight ahead and in the corner.
fn cross_all<K>(filter: fn(State, &StateCovariance) -> K, steps: &[Step], seed: u64) -> [Vec<AfterGap>; 2]
where
    K: InsFilter<f64, EXTRA_STATES, STATES>,
    InsWith<K>: Clone,
{
    let first = steps.first().unwrap();
    let mut ins = ins_from(filter, &drawn_start(&first.truth, first.time, seed));
    let mut begun = 0;
    [later(STRAIGHT, delay(seed)), in_the_corner(seed)].map(|start| {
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

/// What is wrong with what a filter made of one gap in all flights, if anything.
fn faults(name: &str, gaps: &[&AfterGap], attitude_is_lost: bool) -> Vec<String> {
    let nees: [f64; 4] = array::from_fn(|look| mean(gaps.iter().map(|gap| gap.nees[look])));
    let rejected: usize = gaps.iter().map(|gap| gap.rejected).sum();
    let tilts = || gaps.iter().map(|gap| gap.stated_tilt);
    let (least, most) = (tilts().fold(f64::INFINITY, f64::min), tilts().fold(0.0, f64::max));
    println!("{name}: NEES {nees:.2?}, {rejected} rejected, a tilt of {least:.1} to {most:.1} degrees stated");

    let [at_the_end, .., after_three_fixes] = nees;
    let band = band_of_all(FLIGHTS_OF_THE_BAND);
    let promises = if attitude_is_lost {
        vec![("the tilt is stated as if it were known", least > LOST_TILT)]
    } else {
        vec![
            ("too sure at the end", at_the_end <= *band.end()),
            ("out of the band after three fixes", band.contains(&after_three_fixes)),
            ("good fixes rejected", rejected <= MOST_REJECTED),
        ]
    };
    let broken = promises.into_iter().filter(|(_, is_kept)| !is_kept);
    broken.map(|(fault, _)| format!("{name}: {fault}")).collect()
}

fn check_vehicle(name: &str, record: fn(u64) -> Vec<Step>) {
    let flights = every_flight(FLIGHTS, |seed| {
        let steps = record(seed);
        [cross_all(ekf, &steps, seed), cross_all(ukf, &steps, seed)]
    });
    let mut all_faults = Vec::new();
    for (filter, filter_name) in ["EKF", "UKF"].into_iter().enumerate() {
        for (place, place_name) in ["straight ahead", "in a corner"].into_iter().enumerate() {
            for (index, length) in LENGTHS.into_iter().enumerate() {
                let name = format!("{name}, {filter_name}, {} ms {place_name}", length.0 / 1_000);
                let gaps: Vec<_> = flights.iter().map(|flight| &flight[filter][place][index]).collect();
                all_faults.extend(faults(&name, &gaps, place == 1 && length > LONGEST_IN_A_CORNER));
            }
        }
    }
    assert!(all_faults.is_empty(), "{all_faults:#?}");
}

#[test]
fn after_a_gap_the_filter_of_a_multirotor_is_as_wrong_as_it_says() {
    check_vehicle("x500", record_a_multirotor);
}

#[test]
fn after_a_gap_the_filter_of_an_aircraft_is_as_wrong_as_it_says() {
    check_vehicle("Aerosonde", record_an_aircraft);
}
