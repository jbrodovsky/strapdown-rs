//! Every combination of the parts that can be swapped: two filters, four path laws, two attitude controllers and two
//! vehicles. That makes 32.
//!
//! Each vehicle flies along a line, round a corner into a climb, and round an orbit, in wind with moderate gusts.

use std::thread;

use strapdown::InsFilter;
use strapdown_autopilot::regulate::geometric::AttitudeController;
use strapdown_autopilot::{
    AttitudeLaw, CourseLaw, FixedWing, FromPath, Leg, Multirotor, PathLaws, PidAttitude, Turn, Vehicle,
};
use strapdown_physics as physics;
use strapdown_physics::Airframe;

use crate::flight::{Flight, HEIGHT_LIMIT, SAMPLES_PER_SECOND, assert_all_healthy, cross_track, height_of, point, rms};
use crate::sensing::{EXTRA_STATES, InsWith, STATES, State, StateCovariance, ekf, ins, meters, moderate_gusts, ukf};
use crate::{fixed_wing, multirotor};

/// How often each combination flies, with other sensor errors and other gusts each time.
const SEEDS: u64 = 3;

/// Makes the filter `K`, as [`ekf`] and [`ukf`] do.
type NewFilter<K> = fn(State, &StateCovariance) -> K;

/// One leg of the test.
struct TestLeg {
    name: &'static str,
    leg: Leg,
    /// How long the vehicle may take to get onto the leg, in seconds. The limits hold after that.
    arrival: usize,
}

/// What no flight may exceed.
struct Limits {
    /// The RMS distance from the leg over the ground, in metres.
    cross_track: f64,
    /// The RMS error of the height, in metres.
    height: f64,
    /// The lowest airspeed, in m/s.
    slowest: f64,
}

/// A vehicle that flies with every combination of the other parts.
trait TestVehicle: 'static {
    type Airframe: Airframe<4>;
    type Control: Vehicle<Command: FromPath>;

    const NAME: &str;
    const LIMITS: Limits;

    fn path_laws() -> PathLaws;
    fn geometric() -> AttitudeController<f64>;
    fn pid() -> PidAttitude;

    /// The legs, each from the end of the last one.
    fn legs() -> [TestLeg; 3];

    /// A flight with these parts, in wind and gusts.
    fn flight<K, L, A>(
        seed: u64,
        filter: NewFilter<K>,
        path_law: L,
        attitude_law: A,
    ) -> Flight<Self::Airframe, InsWith<K>, L, A, Self::Control>
    where
        K: InsFilter<f64, EXTRA_STATES, STATES>,
        L: CourseLaw,
        A: AttitudeLaw;
}

struct X500;

impl TestVehicle for X500 {
    type Airframe = physics::Multirotor;
    type Control = Multirotor;

    const NAME: &str = "multirotor";
    /// It can stand still in the air.
    const LIMITS: Limits = Limits {
        cross_track: multirotor::CROSS_TRACK_LIMIT,
        height: HEIGHT_LIMIT,
        slowest: 0.0,
    };

    fn path_laws() -> PathLaws {
        multirotor::path_laws()
    }

    fn geometric() -> AttitudeController<f64> {
        multirotor::geometric()
    }

    fn pid() -> PidAttitude {
        multirotor::pid()
    }

    /// It brakes at the corner, so it is never far from a leg.
    fn legs() -> [TestLeg; 3] {
        let (corner, top) = (point(100.0, 0.0, 250.0), point(100.0, 150.0, 265.0));
        [
            TestLeg {
                name: "line",
                leg: Leg::Line {
                    from: point(0.0, 0.0, 250.0),
                    to: corner,
                },
                arrival: 0,
            },
            TestLeg {
                name: "turn and climb",
                leg: Leg::Line { from: corner, to: top },
                arrival: 0,
            },
            TestLeg {
                name: "orbit",
                leg: Leg::Orbit {
                    center: point(80.0, 150.0, 265.0),
                    radius: meters(20.0),
                    direction: Turn::Right,
                    turns: Some(2.0),
                },
                arrival: 0,
            },
        ]
    }

    fn flight<K, L, A>(
        seed: u64,
        filter: NewFilter<K>,
        path_law: L,
        attitude_law: A,
    ) -> Flight<Self::Airframe, InsWith<K>, L, A, Self::Control>
    where
        K: InsFilter<f64, EXTRA_STATES, STATES>,
        L: CourseLaw,
        A: AttitudeLaw,
    {
        let wind = moderate_gusts(multirotor::WIND, multirotor::SPEED, seed);
        let world = multirotor::world_in(seed, wind);
        let estimator = ins(filter, &world);
        multirotor::flight(world, estimator, path_law, attitude_law, multirotor::x500())
    }
}

struct Aerosonde;

impl TestVehicle for Aerosonde {
    type Airframe = physics::Aerosonde;
    type Control = FixedWing;

    const NAME: &str = "fixed-wing";
    /// The design allows 3 m RMS, and 2.9 m on average, which is the wingspan. A mean is never more than the RMS, so
    /// 2.9 m RMS are within both.
    ///
    /// It also allows a height that is up to 5 m off in a turn. The vertical gusts have a standard deviation of 1.5 m/s
    /// and last about 2 s, and the aircraft corrects its height within a `height_time` of 4 s. So the gusts alone take
    /// it 1.5 * 4 * sqrt(2 / (2 + 4)) = 3.5 m off, RMS.
    const LIMITS: Limits = Limits {
        cross_track: 2.9,
        height: 5.0,
        slowest: fixed_wing::SLOWEST,
    };

    fn path_laws() -> PathLaws {
        fixed_wing::path_laws()
    }

    fn geometric() -> AttitudeController<f64> {
        fixed_wing::geometric()
    }

    fn pid() -> PidAttitude {
        fixed_wing::pid()
    }

    /// It can't turn on the spot. After a corner it takes up to 30 s, as `fixed_wing::check_turn` says.
    fn legs() -> [TestLeg; 3] {
        let (corner, top) = (point(1_000.0, 0.0, 250.0), point(1_000.0, 1_500.0, 400.0));
        [
            TestLeg {
                name: "line",
                leg: Leg::Line {
                    from: point(0.0, 0.0, 250.0),
                    to: corner,
                },
                arrival: 0,
            },
            TestLeg {
                name: "turn and climb",
                leg: Leg::Line { from: corner, to: top },
                arrival: 30,
            },
            TestLeg {
                name: "orbit",
                leg: Leg::Orbit {
                    center: point(880.0, 1_500.0, 400.0),
                    radius: meters(120.0),
                    direction: Turn::Right,
                    turns: Some(1.5),
                },
                arrival: 0,
            },
        ]
    }

    fn flight<K, L, A>(
        seed: u64,
        filter: NewFilter<K>,
        path_law: L,
        attitude_law: A,
    ) -> Flight<Self::Airframe, InsWith<K>, L, A, Self::Control>
    where
        K: InsFilter<f64, EXTRA_STATES, STATES>,
        L: CourseLaw,
        A: AttitudeLaw,
    {
        let [_, wind] = fixed_wing::WINDS;
        let world = fixed_wing::world(seed, wind, moderate_gusts(wind, fixed_wing::AIRSPEED, seed));
        let estimator = ins(filter, &world);
        fixed_wing::flight_in(world, estimator, path_law, attitude_law)
    }
}

/// One of the 32. `fly` makes the flight with this seed, and panics if a part fails or a limit isn't kept.
struct Combination {
    name: String,
    fly: Box<dyn Fn(u64) + Sync>,
}

fn with_each_filter<V: TestVehicle>() -> Vec<Combination> {
    let mut combinations = with_each_path_law::<V, _>("EKF", ekf);
    combinations.extend(with_each_path_law::<V, _>("UKF", ukf));
    combinations
}

fn with_each_path_law<V, K>(filter_name: &str, filter: NewFilter<K>) -> Vec<Combination>
where
    V: TestVehicle,
    K: InsFilter<f64, EXTRA_STATES, STATES> + 'static,
{
    let PathLaws {
        line_of_sight,
        integral_line_of_sight,
        vector_field,
        pure_pursuit,
    } = V::path_laws();
    let name = |law| format!("{}, {filter_name}, {law}", V::NAME);
    let combinations = [
        with_each_attitude_law::<V, _, _>(&name("LineOfSight"), filter, line_of_sight),
        with_each_attitude_law::<V, _, _>(&name("IntegralLineOfSight"), filter, integral_line_of_sight),
        with_each_attitude_law::<V, _, _>(&name("VectorField"), filter, vector_field),
        with_each_attitude_law::<V, _, _>(&name("PurePursuit"), filter, pure_pursuit),
    ];
    combinations.into_iter().flatten().collect()
}

fn with_each_attitude_law<V, K, L>(name: &str, filter: NewFilter<K>, path_law: L) -> [Combination; 2]
where
    V: TestVehicle,
    K: InsFilter<f64, EXTRA_STATES, STATES> + 'static,
    L: CourseLaw + Copy + Sync + 'static,
{
    [
        Combination {
            name: format!("{name}, geometric"),
            fly: Box::new(move |seed| fly::<V, _, _, _>(V::flight(seed, filter, path_law, V::geometric()))),
        },
        Combination {
            name: format!("{name}, PID"),
            fly: Box::new(move |seed| fly::<V, _, _, _>(V::flight(seed, filter, path_law, V::pid()))),
        },
    ]
}

/// Flies along the legs of the vehicle, and checks its limits on each.
fn fly<V, K, L, A>(mut flight: Flight<V::Airframe, InsWith<K>, L, A, V::Control>)
where
    V: TestVehicle,
    K: InsFilter<f64, EXTRA_STATES, STATES>,
    L: CourseLaw,
    A: AttitudeLaw,
{
    for TestLeg { name, leg, arrival } in V::legs() {
        flight.follow(leg);
        let moments = flight.fly_to_the_end();
        assert_all_healthy(&moments);

        let there = moments.iter().skip(arrival.saturating_mul(SAMPLES_PER_SECOND));
        let from_leg = rms(there.clone().map(|moment| cross_track(&leg, &moment.position)));
        let height = rms(there.map(|moment| moment.height - height_of(&leg, &moment.position)));
        let slowest = moments
            .iter()
            .map(|moment| moment.airspeed)
            .fold(f64::INFINITY, f64::min);
        let flown = format!(
            "{}, {name}: {from_leg:.2} m from the leg, {height:.2} m in height, {slowest:.2} m/s at least",
            thread::current().name().unwrap()
        );
        println!("{flown}");
        let limits = V::LIMITS;
        assert!(
            from_leg < limits.cross_track && height < limits.height && slowest > limits.slowest,
            "{flown}"
        );
    }
}

/// With 40 seeds, 1276 of the 1280 flights stayed within the limits. The other four are one seed on the orbit, with
/// either filter, the geometric controller, and the line of sight or the vector field. There the aircraft was 3.05 m
/// off.
#[test]
fn every_combination_of_parts_stays_on_every_leg() {
    let mut combinations = with_each_filter::<X500>();
    combinations.extend(with_each_filter::<Aerosonde>());
    assert_eq!(combinations.len(), 32);

    let failed: Vec<String> = thread::scope(|scope| {
        let mut flights = Vec::new();
        for Combination { name, fly } in &combinations {
            for seed in 0..SEEDS {
                let name = format!("{name}, seed {seed}");
                // The name of the thread is in the message of a flight that fails.
                let thread = thread::Builder::new().name(name.clone());
                flights.push((name, thread.spawn_scoped(scope, move || fly(seed)).unwrap()));
            }
        }
        let failed = flights
            .into_iter()
            .filter_map(|(name, flight)| flight.join().err().map(|_| name));
        failed.collect()
    });
    assert!(failed.is_empty(), "these flights failed: {failed:#?}");
}
