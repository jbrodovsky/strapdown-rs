//! The mission of the design's demo, against the limits that the design has for it.

use strapdown::nalgebra::Vector3;
use strapdown_autopilot::{Manoeuvre, MissionItem, Mode};

use super::{BOTH, Knowledge, Landing, Moment, SEEDS, Trip, for_seeds, waypoint};
use crate::sensing::{meters, seconds};

/// Where the loiter is: to the north, to the east and up from the start, in metres.
const LOITER: [f64; 3] = [800.0, 300.0, 100.0];

/// How far the vehicle may be from there while it loiters, over the ground, in metres.
const LOITER_LIMIT: f64 = 3.0;

/// How much higher or lower it may be than its own state should be, in metres. The height of the state itself can be
/// off by more than that: in 13 of 198 hovers of a minute, it was more than 3 m.
const HEIGHT_LIMIT: f64 = 1.5;

fn demo() -> [MissionItem; 5] {
    let [north, east, height] = LOITER;
    [
        MissionItem::TakeOff { height: meters(60.0) },
        waypoint(north, east, height),
        MissionItem::Loiter {
            duration: seconds(60.0),
            radius: meters(120.0),
        },
        MissionItem::Return,
        MissionItem::Land,
    ]
}

/// The kinds of manoeuvre that the vehicle flies, in this order, with the mode and the item of the mission.
const STAGES: [(Mode, usize, &str); 6] = [
    (Mode::TakeOff, 1, "wait"),
    (Mode::TakeOff, 1, "take off"),
    (Mode::Mission, 2, "line"),
    (Mode::Mission, 3, "loiter"),
    (Mode::Return, 2, "line"),
    (Mode::Land, 1, "land"),
];

const fn name(manoeuvre: &Manoeuvre) -> &'static str {
    match manoeuvre {
        Manoeuvre::Wait => "wait",
        Manoeuvre::TakeOff { .. } => "take off",
        Manoeuvre::Line { .. } => "line",
        Manoeuvre::Loiter { .. } => "loiter",
        Manoeuvre::Climb { .. } => "climb",
        Manoeuvre::Land { .. } => "land",
        Manoeuvre::Descend => "descend",
    }
}

#[derive(Debug)]
struct Flown {
    stages: Vec<(Mode, usize, &'static str)>,
    /// How far the vehicle moved while it waited for its navigation, in metres.
    moved: f64,
    /// How long it loitered, in seconds.
    loiter_time: f64,
    /// How far it got from the place of the loiter, over the ground, in metres.
    loiter_distance: f64,
    /// How far its own height got from that of the loiter, in metres.
    loiter_height: f64,
    landing: Landing,
}

fn fly(knowledge: Knowledge, seed: u64) -> Flown {
    let mut trip = Trip::armed(knowledge, seed, &demo());
    let landing = trip.go_on_to_the_end();
    let during = |wanted: &'static str| {
        let moments = trip.moments.iter();
        moments.filter(move |moment| moment.armed.is_some_and(|doing| name(&doing.manoeuvre) == wanted))
    };
    let farthest = |moments: &mut dyn Iterator<Item = f64>| moments.fold(0.0, f64::max);
    let mut stages: Vec<_> = trip
        .moments
        .iter()
        .filter_map(|moment| moment.armed)
        .map(|doing| (doing.mode, doing.item, name(&doing.manoeuvre)))
        .collect();
    stages.dedup();
    let from_loiter = |moment: &Moment| moment.place - Vector3::from(LOITER);
    Flown {
        stages,
        moved: farthest(&mut during("wait").map(|moment| moment.place.norm())),
        loiter_time: during("loiter").count() as f64 / 250.0,
        loiter_distance: farthest(&mut during("loiter").map(|moment| from_loiter(moment).xy().norm())),
        loiter_height: farthest(&mut during("loiter").map(|moment| (moment.known_height - LOITER[2]).abs())),
        landing,
    }
}

#[test]
fn it_flies_the_demo_mission() {
    for knowledge in BOTH {
        let flights = for_seeds(SEEDS, |seed| fly(knowledge, seed));
        for (seed, flown) in (1..).zip(&flights) {
            let context = format!("{knowledge:?} {seed}: {flown:.3?}");
            assert_eq!(flown.stages, STAGES, "{context}");
            assert!(flown.moved < 0.01, "{context}");
            assert!((flown.loiter_time - 60.0).abs() < 0.1, "{context}");
            assert!(flown.loiter_distance < LOITER_LIMIT, "{context}");
            assert!(flown.loiter_height < HEIGHT_LIMIT, "{context}");
            flown.landing.check(&context);
        }
        let most = |number: fn(&Flown) -> f64| flights.iter().map(number).fold(0.0, f64::max);
        println!(
            "{knowledge:?} state: at most {:.2} m from the loiter, and {:.2} m from its height",
            most(|flown| flown.loiter_distance),
            most(|flown| flown.loiter_height),
        );
        Landing::print_worst(
            &format!("{knowledge:?} state"),
            flights.iter().map(|flown| flown.landing),
        );
    }
}
