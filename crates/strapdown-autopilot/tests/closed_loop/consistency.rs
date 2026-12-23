//! Whether the filter is as wrong as it says while the autopilot flies on what it estimates.
//!
//! The measure is the normalised estimation error squared (NEES): the error of the state, against the covariance that
//! the filter states. If that is right, the NEES follows a chi-squared distribution, and its mean over many flights is
//! the number of states. The band in which the mean should be comes from the number of flights.
//!
//! With other seeds, a look is outside its band now and then, since that holds 95 % of them. Over 400 flights of each
//! vehicle, the mean over all looks was 0.97 of what it should be, and the gates rejected 1 good fix in 1,100.
//!
//! **The bias of the magnetometer is left out.** The filter allows for 5 uT that no model explains, and in these flights
//! there is no such field. So it knows this bias better than it says: after a minute, the NEES of its three states is a
//! third of what it should be. For the same reason the heading is better than stated while the vehicle turns. It
//! counts all the same, since that is too little to take all states together out of the band.

use std::cell::RefCell;
use std::ops::RangeInclusive;
use std::rc::Rc;
use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::consistency::{chi_squared_bounds, projected_nees};
use strapdown::nalgebra::{SMatrix, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::Velocity;
use strapdown::uom::si::{length, velocity};
use strapdown::{
    Estimator, Geodetic, InsFilter, MeasurementKind, MeasurementReport, Micros, NavError, NavSolution, Outcome, Rot,
    SensorEvent, StartState, Vec3, pressure_height,
};
use strapdown_autopilot::{AttitudeLaw, CourseLaw, FromPath, Leg, PathPoint, Turn, Vehicle};
use strapdown_physics::{Airframe, GustConditions, Gusts, Simulator, Wind};

use crate::flight::{Flight, point};
use crate::sensing::{
    EXTRA_STATES, InsWith, STATES, State, StateCovariance, ekf, ins_from, meters, meters_per_second, plane,
    start_sigmas, ukf,
};
use crate::{fixed_wing, multirotor};

const FLIGHTS: u32 = 100;

/// All states but the bias of the magnetometer, which comes last.
const COUNTED: usize = STATES - 3;

/// The largest share of the fixes that the gates may reject: 1 in 1,000, with room for chance. There are 6,600 positions
/// and velocities in 100 flights.
const MOST_REJECTED: f64 = 0.002;

/// Moderate gusts around this `mean`, to the north and to the east in m/s, for a vehicle that flies at `airspeed`.
pub(crate) fn gusts([north, east]: [f64; 2], airspeed: f64, seed: u64) -> Wind {
    let conditions = GustConditions {
        mean: Vec3::north_east_down::<velocity::meter_per_second>(north, east, 0.0),
        speed_at_20_feet: Velocity::new::<velocity::knot>(30.0),
        height_above_ground: meters(50.0),
        airspeed: meters_per_second(airspeed),
    };
    Wind::Gusts(Gusts::new(conditions, seed).unwrap())
}

/// Everything that the filter estimates, as it really is.
pub(crate) fn true_state<F: Airframe<4>>(world: &Simulator<F, 4>) -> State {
    let (body, sensors) = (world.state(), world.sensors());
    let height = Geodetic::from_ecef(&body.position).unwrap().height();
    let measured_pressure = world.air().unwrap().air.pressure + sensors.baro_bias().unwrap();
    let (accel_bias, gyro_bias) = sensors.imu_biases();
    State::new(body.position, body.velocity, body.attitude)
        .with_biases(accel_bias, gyro_bias)
        .with_baro_bias(pressure_height(measured_pressure).unwrap() - height)
        .with_mag_bias(sensors.mag_bias().unwrap())
}

/// The true state at the start, moved by random errors with the deviations of [`start_sigmas`]. The biases start at
/// zero, and the true ones are random.
pub(crate) fn drawn_start(truth: &State, time: Micros, seed: u64) -> StartState {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    // The simulation uses streams 0 to 2 and 4 to 7 of the same seed, and leaves this one to the start.
    rng.set_stream(3);
    let mut draw = || Vector3::from_fn(|_, _| StandardNormal.sample(&mut rng));
    let sigmas = start_sigmas();
    let position = truth.position + Vec3::from_si(draw() * sigmas.position.value);
    let velocity = truth.velocity + Vec3::from_si(draw() * sigmas.velocity.value);
    let about_ned = Vector3::new(sigmas.tilt.value, sigmas.tilt.value, sigmas.heading.value);
    let turn = plane().axes().raw() * draw().component_mul(&about_ned);
    StartState {
        time,
        position,
        velocity,
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(turn) * truth.attitude.raw()),
        sigmas,
    }
}

/// An estimator that the test can look into while the autopilot flies on it. A clone is the same estimator.
struct Watched<K> {
    ins: Rc<RefCell<InsWith<K>>>,
    reports: Rc<RefCell<Vec<MeasurementReport>>>,
}

impl<K> Clone for Watched<K> {
    fn clone(&self) -> Self {
        Self {
            ins: Rc::clone(&self.ins),
            reports: Rc::clone(&self.reports),
        }
    }
}

impl<K: InsFilter<f64, EXTRA_STATES, STATES>> Estimator for Watched<K> {
    fn handle(&mut self, event: &SensorEvent, _: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let mut reports = self.reports.borrow_mut();
        self.ins.borrow_mut().handle(event, &mut |report| reports.push(report))
    }

    fn solution(&self) -> NavSolution {
        self.ins.borrow().solution()
    }
}

/// The NEES of some of the states, each over its degrees of freedom. So each should be 1.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Nees {
    pub(crate) position: f64,
    pub(crate) velocity: f64,
    /// Of the attitude about the horizontal axes.
    pub(crate) tilt: f64,
    pub(crate) heading: f64,
    /// Of all states but the bias of the magnetometer.
    pub(crate) all: f64,
}

impl Nees {
    /// That of `ins`, whose filter must be at the time of `truth`.
    pub(crate) fn new<K>(ins: &InsWith<K>, truth: &State) -> Self
    where
        K: InsFilter<f64, EXTRA_STATES, STATES>,
    {
        let to_ned = plane().axes().inverse().raw().to_rotation_matrix().into_inner();
        let attitude_along_ned = to_ned * three_from(6);
        Self {
            position: nees_of(&three_from(0), ins, truth),
            velocity: nees_of(&three_from(3), ins, truth),
            tilt: nees_of(&attitude_along_ned.fixed_rows::<2>(0).into(), ins, truth),
            heading: nees_of(&attitude_along_ned.fixed_rows::<1>(2).into(), ins, truth),
            all: nees_of(&SMatrix::<f64, COUNTED, STATES>::identity(), ins, truth),
        }
    }
}

/// Picks three states, from `first` on.
fn three_from(first: usize) -> SMatrix<f64, 3, STATES> {
    let mut picks = SMatrix::<f64, 3, STATES>::zeros();
    picks.fixed_columns_mut::<3>(first).fill_with_identity();
    picks
}

/// The NEES of what the rows of `picks` pick from the states, over their number.
fn nees_of<K, const R: usize>(picks: &SMatrix<f64, R, STATES>, ins: &InsWith<K>, truth: &State) -> f64
where
    K: InsFilter<f64, EXTRA_STATES, STATES>,
{
    projected_nees(picks, &ins.state(), &ins.covariance(), truth).unwrap() / R as f64
}

/// Where the mean over so many `flights` of a NEES of so many `states` over their number lies with this `probability`,
/// if the filter is right.
fn band(flights: u32, states: u32, probability: f64) -> RangeInclusive<f64> {
    let (low, high) = chi_squared_bounds::<f64>(flights, states, probability).unwrap();
    low / f64::from(states)..=high / f64::from(states)
}

/// The band for [`Nees::all`].
pub(crate) fn band_of_all(flights: u32, probability: f64) -> RangeInclusive<f64> {
    band(flights, u32::try_from(COUNTED).unwrap(), probability)
}

/// The band for [`Nees::tilt`].
pub(crate) fn band_of_the_tilt(flights: u32, probability: f64) -> RangeInclusive<f64> {
    band(flights, 2, probability)
}

pub(crate) fn mean(numbers: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = numbers.len() as f64;
    numbers.sum::<f64>() / count
}

/// What `fly` gives for the seed of each of the `flights`, on as many threads as the machine has.
pub(crate) fn every_flight<R: Send>(flights: u32, fly: impl Fn(u64) -> R + Sync) -> Vec<R> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let fly = &fly;
    thread::scope(|scope| {
        // Every worker is started before the first is waited for.
        let mut workers = Vec::new();
        for first in 0..threads {
            let seeds = (0..u64::from(flights)).skip(first).step_by(threads);
            workers.push(scope.spawn(move || seeds.map(fly).collect::<Vec<_>>()));
        }
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    })
}

/// When the legs after the first begin: to the east, round an orbit and up.
const LATER_LEGS: [Micros; 3] = [Micros(8_000_000), Micros(16_000_000), Micros(26_000_000)];

/// When the NEES is taken: once in each part of the flight, and also when the corner has just begun.
const LOOKS: [(&str, Micros); 5] = [
    ("straight ahead", Micros(7_500_000)),
    ("100 ms after the corner", Micros(8_100_000)),
    ("1 s after the corner", Micros(9_000_000)),
    ("in the orbit", Micros(21_000_000)),
    ("in the climb", Micros(33_000_000)),
];

/// How much later these legs of the flight with this seed begin, and its NEES is taken. The fixes come once a second, so
/// that over 25 flights the corner has every place between two of them.
fn delay(seed: u64) -> Micros {
    Micros((seed % 25).saturating_mul(40_000))
}

fn after(time: Micros, seed: u64) -> Micros {
    Micros(time.0.saturating_add(delay(seed).0))
}

/// The leg with this index, which begins at the true place of the vehicle. The orbit has this `radius` in metres.
fn leg<F: Airframe<4>>(index: usize, world: &Simulator<F, 4>, radius: f64) -> Leg {
    let position = world.state().position;
    let local = plane().to_local(&position).get::<length::meter>();
    let (north, east) = (local.x, local.y);
    let height = Geodetic::from_ecef(&position).unwrap().height().get::<length::meter>();
    let line_to = |to: PathPoint| Leg::Line {
        from: point(north, east, height),
        to,
    };
    match index {
        0 => line_to(point(north + 5_000.0, east, height)),
        1 => line_to(point(north, east + 5_000.0, height)),
        2 => Leg::Orbit {
            center: point(north - radius, east, height),
            radius: meters(radius),
            turn: Turn::Right,
        },
        _ => line_to(point(north + 3_000.0, east + 4_000.0, height + 500.0)),
    }
}

/// What one flight gives.
struct Outcomes {
    /// At each of [`LOOKS`].
    nees: Vec<Nees>,
    reports: Vec<MeasurementReport>,
}

/// Flies all legs, the orbit with this `radius` in metres.
fn fly<K, F, L, A, V>(
    mut flight: Flight<F, Watched<K>, L, A, V>,
    watched: &Watched<K>,
    radius: f64,
    seed: u64,
) -> Outcomes
where
    K: InsFilter<f64, EXTRA_STATES, STATES>,
    F: Airframe<4>,
    L: CourseLaw,
    A: AttitudeLaw,
    V: Vehicle<Command: FromPath>,
{
    flight.follow(leg(0, &flight.world, radius));
    let mut later_legs = (1..).zip(LATER_LEGS).peekable();
    let mut looks = LOOKS.iter().peekable();
    let mut nees = Vec::new();
    while looks.peek().is_some() {
        let now = flight.world.time();
        if let Some((index, _)) = later_legs.next_if(|(_, begin)| after(*begin, seed) <= now) {
            flight.follow(leg(index, &flight.world, radius));
        }
        let truth = true_state(&flight.world);
        let _ = flight.step();
        let ins = watched.ins.borrow();
        // The filter follows every third sample.
        if ins.filter_time() == now && looks.next_if(|(_, look)| after(*look, seed) <= now).is_some() {
            nees.push(Nees::new(&ins, &truth));
        }
    }
    Outcomes {
        nees,
        reports: watched.reports.take(),
    }
}

/// An estimator that starts wrong by random errors.
fn watched<K, F>(filter: fn(State, &StateCovariance) -> K, world: &Simulator<F, 4>, seed: u64) -> Watched<K>
where
    K: InsFilter<f64, EXTRA_STATES, STATES>,
    F: Airframe<4>,
{
    let start = drawn_start(&true_state(world), world.time(), seed);
    Watched {
        ins: Rc::new(RefCell::new(ins_from(filter, &start))),
        reports: Rc::default(),
    }
}

fn fly_a_multirotor<K>(filter: fn(State, &StateCovariance) -> K, seed: u64) -> Outcomes
where
    K: InsFilter<f64, EXTRA_STATES, STATES>,
{
    let world = multirotor::world_in(gusts(multirotor::WIND, 5.0, seed), seed);
    let estimator = watched(filter, &world, seed);
    let flight = multirotor::flight(
        world,
        estimator.clone(),
        multirotor::line_of_sight(),
        multirotor::geometric(),
        multirotor::x500(),
    );
    fly(flight, &estimator, 20.0, seed)
}

fn fly_an_aircraft<K>(filter: fn(State, &StateCovariance) -> K, seed: u64) -> Outcomes
where
    K: InsFilter<f64, EXTRA_STATES, STATES>,
{
    let [_, wind] = fixed_wing::WINDS;
    let world = fixed_wing::world_in(wind, gusts(wind, 25.0, seed), seed);
    let estimator = watched(filter, &world, seed);
    let flight = fixed_wing::flight_in(
        world,
        estimator.clone(),
        fixed_wing::line_of_sight(),
        fixed_wing::geometric(),
    );
    fly(flight, &estimator, 120.0, seed)
}

/// Checks the NEES of all states at every look, and that of the position, the velocity and the tilt on average over the
/// looks.
///
/// Among so many numbers, a few are outside a band of 95 % by chance. So those of the parts are averaged over the
/// looks. Such a mean varies less than a single look, for which the band is made.
fn check(name: &str, flights: &[Outcomes]) {
    println!("{name}: NEES over the degrees of freedom");
    println!("{:<24} position velocity  tilt heading  all", "");
    let mean_of = |look: usize, part: fn(&Nees) -> f64| mean(flights.iter().map(|flight| part(&flight.nees[look])));
    for (look, (when, _)) in LOOKS.iter().enumerate() {
        let [position, velocity, tilt, heading, all] = [
            |nees: &Nees| nees.position,
            |nees: &Nees| nees.velocity,
            |nees: &Nees| nees.tilt,
            |nees: &Nees| nees.heading,
            |nees: &Nees| nees.all,
        ]
        .map(|part| mean_of(look, part));
        println!("{when:<24} {position:>8.2} {velocity:>8.2} {tilt:>5.2} {heading:>7.2} {all:>4.2}");
        assert!(band_of_all(FLIGHTS, 0.95).contains(&all), "{name}, {when}: {all}");
    }
    for (part, states, nees) in [
        ("position", 3, (|nees| nees.position) as fn(&Nees) -> f64),
        ("velocity", 3, |nees| nees.velocity),
        ("tilt", 2, |nees| nees.tilt),
    ] {
        let mean = mean((0..LOOKS.len()).map(|look| mean_of(look, nees)));
        assert!(band(FLIGHTS, states, 0.95).contains(&mean), "{name}, {part}: {mean}");
    }
}

/// Checks that the gates let good fixes pass.
fn check_gates(name: &str, flights: &[Outcomes]) {
    let outcomes: Vec<Outcome> = flights
        .iter()
        .flat_map(|flight| &flight.reports)
        .filter(|report| {
            matches!(
                report.kind,
                MeasurementKind::GnssPosition | MeasurementKind::GnssVelocity
            )
        })
        .map(|report| report.outcome)
        .collect();
    let rejected = outcomes.iter().filter(|outcome| **outcome != Outcome::Accepted).count();
    println!(
        "{name}: {rejected} of {} positions and velocities rejected",
        outcomes.len()
    );
    assert!(
        rejected as f64 <= MOST_REJECTED * outcomes.len() as f64,
        "{name}: {rejected}"
    );
}

#[test]
fn the_filter_of_a_multirotor_is_as_wrong_as_it_says() {
    let with_ekf = every_flight(FLIGHTS, |seed| fly_a_multirotor(ekf, seed));
    check("x500, EKF", &with_ekf);
    check_gates("x500, EKF", &with_ekf);
    let with_ukf = every_flight(FLIGHTS, |seed| fly_a_multirotor(ukf, seed));
    check("x500, UKF", &with_ukf);
    check_gates("x500, UKF", &with_ukf);
}

#[test]
fn the_filter_of_an_aircraft_is_as_wrong_as_it_says() {
    let with_ekf = every_flight(FLIGHTS, |seed| fly_an_aircraft(ekf, seed));
    check("Aerosonde, EKF", &with_ekf);
    check_gates("Aerosonde, EKF", &with_ekf);
    let with_ukf = every_flight(FLIGHTS, |seed| fly_an_aircraft(ukf, seed));
    check("Aerosonde, UKF", &with_ukf);
    check_gates("Aerosonde, UKF", &with_ukf);
}
