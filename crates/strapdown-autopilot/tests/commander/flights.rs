//! Whole flights, from disarmed to disarmed, and what the vehicle is told meanwhile.

use strapdown::uom::si::{angle, length, time};
use strapdown::{Doubt, Micros, NavQuantity, RangeSample, SensorSample};
use strapdown_autopilot::{
    ControlFault, Failsafe, Failure, LASTING_DOUBT, LASTING_FAILURE, Manoeuvre, Mode, PathPoint, Progress, Request,
};

use crate::bench::{Bench, HEADING, SAMPLE, after, armed, demo_mission, disarmed, in_words, is_disarmed, meters};
use crate::listener::{Told, listen};
use crate::stand_in::{StandIn, Word};

/// What a flight of the demo mission says of itself, what its actuators do meanwhile, and for how many seconds. At
/// first, it waits until its estimator is sure.
const DEMO: [(&str, &str, f64); 9] = [
    ("TakeOff 1, wait, on the ground", "idle", 0.5),
    ("TakeOff 1, take off, on the ground", "take off", 0.25),
    ("TakeOff 1, take off, in the air", "take off", 0.75),
    ("Mission 2, line, in the air", "follow a leg", 1.0),
    ("Mission 3, loiter, in the air", "stay", 1.0),
    ("Return 2, line, in the air", "follow a leg", 1.0),
    ("Land 1, land, in the air", "land", 0.5),
    ("Land 1, land, committed", "land", 0.25),
    ("Land 1, land, on the ground", "land", 0.25),
];

/// Everything that a flight says of itself until it is disarmed, in order, each with the actuators at its end and for
/// how many seconds it said so.
fn log(bench: &mut Bench) -> Vec<(String, &'static str, f64)> {
    let mut log: Vec<(String, &'static str, f64)> = Vec::new();
    loop {
        let output = bench.step();
        if is_disarmed(&output.status) {
            assert_eq!(output.actuators, Word("off"));
            assert_eq!(disarmed(&output.status).event, None);
            return log;
        }
        let words = in_words(&output.status);
        if log.last().is_none_or(|(last, ..)| *last != words) {
            log.push((words, "", 0.0));
        }
        let (_, actuators, duration) = log.last_mut().unwrap();
        *actuators = output.actuators.0;
        *duration += SAMPLE.as_seconds();
    }
}

fn assert_log(found: &[(String, &'static str, f64)], expected: &[(&str, &str, f64)]) {
    let without_durations: Vec<_> = found.iter().map(|(words, does, _)| (words.as_str(), *does)).collect();
    let expected_ones: Vec<_> = expected.iter().map(|(words, does, _)| (*words, *does)).collect();
    assert_eq!(without_durations, expected_ones);
    for ((words, _, duration), (.., expected)) in found.iter().zip(expected) {
        assert!((duration - expected).abs() < 0.02, "{words}: {duration} s");
    }
}

#[test]
fn it_flies_the_demo_mission_and_then_flies_again() {
    let mut bench = Bench::ready();
    for _ in 0..2 {
        bench.commander.request(Request::Arm).unwrap();
        assert_log(&log(&mut bench), &DEMO);
        // It has to stand for a while before the next one.
        let landed_at = bench.time;
        bench.get_ready();
        let aligned_for = bench.time.since(landed_at).unwrap();
        assert!(aligned_for >= Micros(10_000_000), "{aligned_for:?}");
    }
}

/// It holds in the middle of each manoeuvre in the air, and later flies the rest of it. Only the landing begins anew.
#[test]
fn it_goes_on_where_it_was_held() {
    for index in 2..7 {
        let (held, does, duration) = DEMO[index];
        let mut bench = Bench::ready();
        bench.commander.request(Request::Arm).unwrap();
        bench.go_on_until(|status| in_words(status) == held);
        let before = *armed(&bench.go_on(0.25).status);
        assert_eq!(before.held, None);

        bench.commander.request(Request::Hold).unwrap();
        let output = bench.go_on(3.0);
        assert_eq!(output.actuators, Word("stay"));
        let hold = armed(&output.status);
        assert_eq!((hold.stage.mode, hold.stage.item), (Mode::Hold, before.stage.item));
        assert_eq!(hold.held, Some(before.stage));

        bench.commander.request(Request::Continue).unwrap();
        let mut rest = DEMO[index..].to_vec();
        if before.stage.mode != Mode::Land {
            rest[0] = (held, does, duration - 0.25);
        }
        assert_log(&log(&mut bench), &rest);
    }
}

/// The vehicle never moves, so it is always at its start, 200 m above the ellipsoid. A return is flown 80 m higher.
#[test]
fn a_return_and_a_landing_begin_where_the_vehicle_is() {
    let on_its_way = |request| {
        let mut bench = Bench::ready();
        bench.commander.request(Request::Arm).unwrap();
        bench.go_on_until(|status| in_words(status) == "Mission 2, line, in the air");
        bench.commander.request(request).unwrap();
        bench
    };
    let is_at = |place: PathPoint, height: f64| {
        let off = [place.north, place.east, place.height - meters(height)];
        assert!(off.iter().all(|off| off.abs() < meters(0.01)), "{place:?}");
    };

    let mut bench = on_its_way(Request::Return);
    let stage = armed(&bench.step().status).stage;
    let Manoeuvre::Climb { to } = stage.manoeuvre else {
        panic!("{stage:?}")
    };
    is_at(to, 280.0);
    let expected = [
        ("Return 2, climb, in the air", "climb", 1.0),
        DEMO[5],
        DEMO[6],
        DEMO[7],
        DEMO[8],
    ];
    assert_log(&log(&mut bench), &expected);

    let mut bench = on_its_way(Request::Land);
    let stage = armed(&bench.step().status).stage;
    let Manoeuvre::Land { place } = stage.manoeuvre else {
        panic!("{stage:?}")
    };
    is_at(place, 200.0);
    let expected = [
        ("Land 2, land, in the air", "land", 0.5),
        ("Land 2, land, committed", "land", 0.25),
        ("Land 2, land, on the ground", "land", 0.25),
    ];
    assert_log(&log(&mut bench), &expected);
}

/// The estimator isn't sure of its position for a minute.
#[test]
fn it_gives_up_if_its_navigation_is_not_trusted_in_time() {
    let mut bench = Bench::with(StandIn::default(), Micros(60_000_000));
    bench.commander.load(demo_mission()).unwrap();
    bench.get_ready();
    bench.commander.request(Request::Arm).unwrap();
    let armed_at = bench.time;
    let doubts = armed(&bench.step().status).doubts;
    let position = doubts.iter().next().unwrap();
    assert_eq!((position.quantity, position.since), (NavQuantity::Position, armed_at));
    assert_eq!(position.to_string(), "the position is too uncertain");

    let expected = [("TakeOff 1, wait, on the ground", "idle", LASTING_DOUBT.as_seconds())];
    assert_log(&log(&mut bench), &expected);
    let gave_up = disarmed(&bench.step().status).gave_up.unwrap();
    let doubted: Vec<_> = gave_up
        .iter()
        .map(|doubted| (doubted.quantity, doubted.doubt))
        .collect();
    let expected = [NavQuantity::Position, NavQuantity::Height].map(|quantity| (quantity, Doubt::TooUncertain));
    assert_eq!(doubted, expected);

    // It says so until it is armed again.
    bench.get_ready();
    assert!(disarmed(&bench.step().status).gave_up.is_some());
    bench.commander.request(Request::Arm).unwrap();
    bench.step();
    bench.commander.request(Request::Disarm).unwrap();
    assert!(disarmed(&bench.step().status).gave_up.is_none());
}

/// Whether the path has been worked out since the manoeuvre began, the time since then, and what the vehicle remembers
/// are all new with each manoeuvre. After a hold, the time and the memory of a line go on. Those of a landing don't.
#[test]
fn every_manoeuvre_begins_afresh_unless_it_was_held() {
    let (mut bench, script) = listen();
    for held in ["Mission 2, line, in the air", "Land 1, land, in the air"] {
        bench.go_on_until(|status| in_words(status) == held);
        bench.go_on(0.25);
        bench.commander.request(Request::Hold).unwrap();
        bench.go_on(1.0);
        bench.commander.request(Request::Continue).unwrap();
    }
    bench.go_on_until(is_disarmed);

    let told = script.told.borrow();
    let manoeuvres: Vec<_> = told
        .chunk_by(|first, second| first.manoeuvre == second.manoeuvre)
        .collect();
    // The line and the landing are flown in two parts, with a hold between them.
    let begins_at = [0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(manoeuvres.len(), begins_at.len());
    for (part, begins_at) in manoeuvres.iter().zip(begins_at) {
        let elapsed = |told: &Told| told.situation.elapsed.get::<time::second>();
        assert!((elapsed(&part[0]) - begins_at).abs() < 0.01, "{:?}", part[0].manoeuvre);
        let remembered = |told: &Told| f64::from(told.memory) * SAMPLE.as_seconds();
        assert!(
            (remembered(&part[0]) - begins_at).abs() < 0.01,
            "{:?}",
            part[0].manoeuvre
        );
        let goes_on = |pair: &[Told]| pair[1].memory == pair[0].memory.saturating_add(1);
        assert!(part.windows(2).all(goes_on), "{:?}", part[0].manoeuvre);

        // Once a leg has a setpoint, it keeps one. So it was given to the autopilot only once.
        let has_setpoint: Vec<bool> = part.iter().map(|told| told.situation.setpoint.is_some()).collect();
        assert!(!has_setpoint[0]);
        assert!(has_setpoint.is_sorted(), "{:?}", part[0].manoeuvre);
        let is_line = matches!(part[0].manoeuvre, Manoeuvre::Line { .. });
        assert_eq!(has_setpoint.last(), Some(&is_line));
    }
}

#[test]
fn the_vehicle_knows_the_newest_good_reading_of_its_range_finder() {
    let (mut bench, script) = listen();
    let range = |distance| {
        let sigma = meters(0.05);
        let distance = meters(distance);
        SensorSample::Range(RangeSample { distance, sigma })
    };
    let height = || script.told.borrow().last().unwrap().situation.height_above_ground;
    bench.go_on(0.1);
    assert_eq!(height(), None);
    // It has to agree with itself for 0.2 s.
    for _ in 0..50 {
        bench.late = vec![(range(5.0), Micros(0)), (range(f64::NAN), Micros(0))];
        bench.step();
        assert_eq!(height(), None);
    }
    bench.late = vec![(range(5.0), Micros(0)), (range(f64::NAN), Micros(0))];
    // A step is told of what was measured until the one before.
    bench.step();
    assert_eq!(height(), None);
    // This one was measured before the other, and comes after it.
    bench.late = vec![(range(9.0), Micros(200_000))];
    for _ in 0..2 {
        bench.step();
        assert!((height().unwrap() - meters(5.0)).abs() < meters(1e-3), "{:?}", height());
    }
    bench.go_on(0.28);
    assert!(height().is_some());
    bench.go_on(0.02);
    assert_eq!(height(), None);
}

#[test]
fn the_vehicle_knows_its_start_and_how_uncertain_its_height_is() {
    let (mut bench, script) = listen();
    bench.go_on(1.0);
    let told = script.told.borrow();
    let (first, last) = (told[0].situation, told.last().unwrap().situation);
    assert_eq!(first.start, last.start);
    assert_eq!((first.start.north, first.start.east), (meters(0.0), meters(0.0)));
    assert!((first.start.height - meters(200.0)).abs() < meters(1e-3), "{first:?}");
    let heading = first.start_heading.get::<angle::degree>();
    assert!((heading - HEADING).abs() < 1e-3, "{heading}");
    // The estimator is sure after half a second.
    let deviations = [first, last].map(|situation| situation.height_deviation.get::<length::meter>());
    assert!(
        (deviations[0] - 10.0).abs() < 1e-9 && (deviations[1] - 0.1).abs() < 1e-9,
        "{deviations:?}"
    );
}

/// In the middle of a line, the vehicle asks for a speed of zero. Then it stays on the line that it was on, but its
/// setpoint isn't shown to it as that of the new one.
#[test]
fn a_leg_that_is_refused_shows_and_has_no_setpoint() {
    let (mut bench, script) = listen();
    bench.go_on_until(|status| in_words(status) == "Mission 2, line, in the air");
    let has_setpoint = || script.told.borrow().last().unwrap().situation.setpoint.is_some();
    let output = bench.go_on(0.2);
    assert_eq!(armed(&output.status).refused_leg, None);
    assert!(has_setpoint());

    script.speed.set(0.0);
    let output = bench.step();
    let failure = Failure {
        since: bench.time,
        fault: ControlFault::Path("the speed is not positive"),
    };
    assert_eq!(armed(&output.status).refused_leg, Some(failure));
    for _ in 0..30 {
        let output = bench.step();
        let armed = armed(&output.status);
        assert_eq!(armed.refused_leg, Some(failure));
        assert!(armed.autopilot.setpoint.is_some() && !has_setpoint());
        assert_eq!(output.actuators, Word("follow a leg"));
    }
    // When that has lasted for long enough, it comes down.
    let output = bench.go_on_until(|status| in_words(status) == "Descend 2, descend, in the air");
    assert!(bench.time.since(failure.since).unwrap() <= after(LASTING_FAILURE, Micros(30_000)));
    let armed = armed(&output.status);
    assert_eq!(armed.refused_leg, None);
    assert_eq!(armed.failsafe, Some(Failsafe::CannotFollow(failure)));
}

/// GNSS is lost as the vehicle begins to take off. On its launcher it gives up, and in the air it flies on.
#[test]
fn a_doubt_that_lasts_ends_a_take_off_that_is_still_on_the_ground() {
    for progress in [Progress::OnTheGround, Progress::InTheAir] {
        let (mut bench, script) = listen();
        bench.go_on_until(|status| in_words(status).starts_with("TakeOff 1, take off"));
        script.progress.set(Some(progress));
        bench.without_gnss = bench.time..Micros(u64::MAX);
        let output = bench.go_on_until(|status| armed(status).doubts.iter().next().is_some());
        let doubted = *armed(&output.status).doubts.iter().next().unwrap();
        assert_eq!((doubted.quantity, doubted.since), (NavQuantity::Position, bench.time));

        let output = bench.go_on(LASTING_DOUBT.since(SAMPLE).unwrap().as_seconds());
        assert!(!is_disarmed(&output.status));
        let output = bench.step();
        if progress == Progress::OnTheGround {
            assert_eq!(output.actuators, Word("off"));
            let gave_up = disarmed(&output.status).gave_up.unwrap();
            assert_eq!(gave_up.iter().next().unwrap().since, doubted.since);
        } else {
            assert_eq!(in_words(&output.status), "TakeOff 1, take off, in the air");
        }
    }
}
