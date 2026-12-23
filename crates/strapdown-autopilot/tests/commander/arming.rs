//! When a vehicle can be armed, and all that keeps it from that.

use strapdown::{HealthLimits, Micros, NavError};
use strapdown_autopilot::orientate::vehicle::path::LineOfSight;
use strapdown_autopilot::{
    Commander, CommanderConfig, ControlFault, Mission, MissionItem, PathFollower, Refusal, Request,
};

use crate::bench::{
    Bench, MakeEstimator, NoTorque, after, alignment, config, demo_mission, demo_mission_with_radius, disarmed, meters,
    waypoint,
};
use crate::stand_in::StandIn;

const NO_FIX: &str = "nothing from GNSS in the last 5 s";
const NO_MISSION: &str = "there is no mission";
const TOO_TIGHT: &str = "item 3 of the mission can't be flown: path: the circle is too tight";
const TOO_STEEP: &str = "the way back from item 2 of the mission can't be flown: path: the line is too steep";

/// Up to a height at which the way back goes down too steeply.
fn high_mission() -> Mission {
    let items = [
        MissionItem::TakeOff { height: meters(60.0) },
        waypoint(800.0, 300.0, 200.0),
        MissionItem::Land,
    ];
    Mission::new(&items).unwrap()
}

#[test]
fn it_says_all_that_keeps_it_from_arming() {
    let tight = demo_mission_with_radius(50.0);
    let cases = [
        (true, Some(demo_mission()), vec![]),
        (false, Some(demo_mission()), vec![NO_FIX]),
        (true, None, vec![NO_MISSION]),
        (true, Some(tight), vec![TOO_TIGHT]),
        (true, Some(high_mission()), vec![TOO_STEEP]),
        (false, None, vec![NO_FIX, NO_MISSION]),
        (false, Some(tight), vec![NO_FIX, TOO_TIGHT]),
    ];
    for (has_gnss, mission, expected) in cases {
        let mut bench = Bench::new();
        if !has_gnss {
            bench.without_gnss = Micros(0)..Micros(u64::MAX);
        }
        if let Some(mission) = mission {
            bench.commander.load(mission).unwrap();
        }
        let ready = disarmed(&bench.go_on(20.0).status).ready;
        let reasons = ready.err().map_or(Vec::new(), |not_ready| {
            not_ready.reasons().map(|reason| reason.to_string()).collect()
        });
        assert_eq!(reasons, expected);

        // The answer to a request is the same.
        let answer = bench.commander.request(Request::Arm);
        assert_eq!(answer, ready.map_err(Refusal::NotReady));
        if let Err(refusal) = answer {
            let message = format!("the vehicle isn't ready: {}", expected.join("; "));
            assert_eq!(refusal.to_string(), message);
            disarmed(&bench.step().status);
        }
    }
}

#[test]
fn before_the_first_event_it_is_not_ready() {
    let mut bench = Bench::new();
    let refusal = bench.commander.request(Request::Arm).unwrap_err();
    assert!(refusal.to_string().ends_with(NO_MISSION), "{refusal}");
}

#[test]
fn a_new_mission_replaces_the_old_one_also_if_it_cannot_be_flown() {
    let mut bench = Bench::ready();
    bench.commander.load(demo_mission_with_radius(50.0)).unwrap();
    assert!(disarmed(&bench.step().status).ready.is_err());
}

/// An event that the alignment refuses shows, and the vehicle can't be armed for a while.
#[test]
fn a_refused_event_shows_while_it_is_disarmed() {
    let mut bench = Bench::ready();
    bench.time = after(bench.time, Micros(1_000));
    let status = bench.step().status;
    let disarmed = disarmed(&status);
    assert!(
        matches!(disarmed.event, Some(NavError::TimeMismatch { .. })),
        "{disarmed:?}"
    );
    assert!(disarmed.ready.is_err());
}

#[test]
fn without_an_estimator_it_stays_disarmed() {
    let error = NavError::Invalid { what: "start" };
    let make_estimator: MakeEstimator = Box::new(move |_| Err(error));
    let follower = PathFollower::new(LineOfSight::new(20.0).unwrap());
    let vehicle = StandIn::default();
    let mut bench = Bench::new();
    bench.commander = Commander::new(alignment(), make_estimator, follower, NoTorque, vehicle, config()).unwrap();
    bench.commander.load(demo_mission()).unwrap();
    bench.get_ready();
    let refusal = bench.commander.request(Request::Arm).unwrap_err();
    assert_eq!(refusal, Refusal::Fault(error.into()));
    assert_eq!(
        refusal.to_string(),
        "the vehicle can't start: navigation: invalid start"
    );
    assert_eq!(disarmed(&bench.step().status).ready, Ok(()));
}

#[test]
fn settings_that_cannot_work_are_refused() {
    let cases = [
        (
            CommanderConfig {
                samples_per_command: 0,
                ..config()
            },
            ControlFault::Setting("samples_per_command is zero"),
        ),
        (
            CommanderConfig {
                return_height: meters(-1.0),
                ..config()
            },
            ControlFault::Setting("return_height isn't zero or more"),
        ),
        (
            CommanderConfig {
                return_height: meters(f64::NAN),
                ..config()
            },
            ControlFault::Setting("return_height isn't zero or more"),
        ),
        (
            CommanderConfig {
                health_limits: HealthLimits {
                    position: meters(0.0),
                    ..HealthLimits::default()
                },
                ..config()
            },
            ControlFault::Navigation(NavError::Invalid { what: "position limit" }),
        ),
    ];
    for (config, fault) in cases {
        let make_estimator: MakeEstimator = Box::new(|_| Err(NavError::NearEarthCentre));
        let follower = PathFollower::new(LineOfSight::new(20.0).unwrap());
        let refused = Commander::new(
            alignment(),
            make_estimator,
            follower,
            NoTorque,
            StandIn::default(),
            config,
        );
        assert_eq!(refused.err(), Some(fault));
    }
}
