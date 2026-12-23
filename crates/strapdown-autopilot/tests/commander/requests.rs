//! What is refused, and that it changes nothing.

use strapdown_autopilot::{Mode, Refusal, Request};

use crate::bench::{Bench, armed, demo_mission, disarmed, in_words};
use crate::stand_in::Word;

/// Two commanders get the same events. One of them is asked for all that it has to refuse, and gives the same output
/// as the other in every step.
#[test]
fn a_refused_request_changes_nothing() {
    use Request::{Arm, Continue, Disarm, Hold, Land, Return};
    let on_the_ground = [Hold, Continue, Return, Land].map(|request| (request, Refusal::OnTheGround));
    let committed = [Disarm, Hold, Continue, Return, Land].map(|request| (request, Refusal::Committed));
    let line = [(Disarm, Refusal::InTheAir), (Continue, Refusal::NothingHeld)];
    let cases = [
        ("TakeOff 1, wait, on the ground", &on_the_ground[..]),
        ("TakeOff 1, take off, on the ground", &on_the_ground),
        ("Mission 2, line, in the air", &line),
        (
            "Return 2, line, in the air",
            &[(Return, Refusal::Already(Mode::Return))],
        ),
        ("Land 1, land, in the air", &[(Land, Refusal::Already(Mode::Land))]),
        ("Land 1, land, committed", &committed),
        ("Land 1, land, on the ground", &on_the_ground),
    ];
    let (mut asked, mut left_alone) = (Bench::ready(), Bench::ready());
    asked.commander.request(Arm).unwrap();
    left_alone.commander.request(Arm).unwrap();
    for (when, refused) in cases {
        loop {
            let output = asked.step();
            assert_eq!(output, left_alone.step());
            if in_words(&output.status) == when {
                break;
            }
            armed(&output.status);
        }
        for (request, refusal) in refused {
            assert_eq!(asked.commander.request(*request), Err(*refusal), "{when}: {request:?}");
        }
        assert_eq!(asked.commander.request(Arm), Err(Refusal::Armed));
        assert_eq!(asked.commander.load(demo_mission()), Err(Refusal::Armed));
    }
    let landed = asked.go_on(1.0);
    assert_eq!(landed, left_alone.go_on(1.0));
    disarmed(&landed.status);
}

#[test]
fn a_disarmed_vehicle_can_only_be_armed() {
    let mut bench = Bench::ready();
    for request in [
        Request::Disarm,
        Request::Hold,
        Request::Continue,
        Request::Return,
        Request::Land,
    ] {
        assert_eq!(bench.commander.request(request), Err(Refusal::Disarmed));
    }
    disarmed(&bench.step().status);
}

#[test]
fn on_the_ground_it_can_be_disarmed_before_and_after_the_flight() {
    for when in [
        "TakeOff 1, wait, on the ground",
        "TakeOff 1, take off, on the ground",
        "Land 1, land, on the ground",
    ] {
        let mut bench = Bench::ready();
        bench.commander.request(Request::Arm).unwrap();
        bench.go_on_until(|status| in_words(status) == when);
        bench.commander.request(Request::Disarm).unwrap();
        let output = bench.step();
        assert_eq!(output.actuators, Word("off"));
        // It aligns again.
        let disarmed = disarmed(&output.status);
        assert!(disarmed.ready.is_err());
        assert_eq!(disarmed.event, None);
    }
}
