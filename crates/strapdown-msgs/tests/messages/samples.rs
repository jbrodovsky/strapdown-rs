//! Messages of every kind, with everything that can be in them.

use strapdown_msgs::message::{
    Armed, CommanderStatus, Disarmed, Doubt, Doubted, Doubts, Failsafe, Failure, Failures, Fault, HiddenMovement,
    Manoeuvre, Missing, MissionAnswer, MissionItem, MissionRefusal, Mode, NotReady, NumberedItem, Obstacle, Refusal,
    Request, RequestAnswer, SensorProblem, Solution, Stage, Status,
};
use strapdown_msgs::{FromVehicle, Message, ToVehicle};

/// A time after an hour of flight.
const HOUR_US: u64 = 3_600_000_000;

/// The message of each kind that comes most often.
pub(crate) const USUAL: [(&str, Message); 7] = [
    ("Heartbeat", Message::ToVehicle(ToVehicle::Heartbeat)),
    ("Request", Message::ToVehicle(ToVehicle::Request(Request::Hold))),
    ("Mission item", item(waypoint(800.0))),
    ("Answer to a request", answer(Request::Hold, Ok(()))),
    ("Answer to a mission", mission_answer(Ok(()))),
    ("Status", armed(&FLYING)),
    ("Solution", solution(HOUR_US, 1.0)),
];

/// The longest message of each kind, in the same order.
pub(crate) const LONGEST: [(&str, Message); 7] = [
    ("Heartbeat", Message::ToVehicle(ToVehicle::Heartbeat)),
    ("Request", Message::ToVehicle(ToVehicle::Request(Request::Land))),
    ("Mission item", item(waypoint(f64::MAX))),
    (
        "Answer to a request",
        answer(Request::Arm, Err(Refusal::NotReady(LONGEST_NOT_READY))),
    ),
    (
        "Answer to a mission",
        mission_answer(Err(MissionRefusal::NotNow(Refusal::NotReady(LONGEST_NOT_READY)))),
    ),
    ("Status", armed(&LONGEST_ARMED)),
    ("Solution", solution(u64::MAX, f32::MAX)),
];

const FLYING: Armed = Armed {
    stage: Stage {
        mode: Mode::Mission,
        item: 2,
        manoeuvre: Manoeuvre::Line,
    },
    held: None,
    failsafe: None,
    is_on_the_ground: false,
    is_committed: false,
    doubts: same_doubts(None),
    refused_leg: None,
    failures: same_failures(None),
};

const LONGEST_ARMED: Armed = Armed {
    stage: LONGEST_STAGE,
    held: Some(LONGEST_STAGE),
    failsafe: Some(Failsafe::CannotFollow(LONGEST_FAILURE)),
    is_on_the_ground: true,
    is_committed: false,
    doubts: LONGEST_DOUBTS,
    refused_leg: Some(LONGEST_FAILURE),
    failures: same_failures(Some(LONGEST_FAILURE)),
};

const LONGEST_STAGE: Stage = Stage {
    mode: Mode::Descend,
    item: u8::MAX,
    manoeuvre: Manoeuvre::Descend,
};

const LONGEST_FAILURE: Failure = Failure {
    since_us: u64::MAX,
    fault: Fault::AirspeedNotBelieved,
};

const LONGEST_DOUBTS: Doubts = same_doubts(Some(Doubted {
    since_us: u64::MAX,
    doubt: Doubt::NotMeasured { since_us: u64::MAX },
}));

const LONGEST_NOT_READY: NotReady = NotReady([Some(Obstacle::Alignment(MOVING)); 5]);

const MOVING: Missing = Missing::Moving {
    accel_spread_m_s2: f32::MIN,
    accel_offset_m_s2: f32::MAX,
    gyro_spread_deg_s: f32::INFINITY,
    gyro_mean_deg_s: f32::MIN_POSITIVE,
};

const fn waypoint(north_m: f64) -> MissionItem {
    MissionItem::Waypoint {
        north_m,
        east_m: 300.5,
        height_m: 100.0,
    }
}

const fn item(item: MissionItem) -> Message {
    Message::ToVehicle(ToVehicle::MissionItem(NumberedItem {
        mission: 0xfedc_ba98,
        count: 5,
        number: 2,
        item,
    }))
}

const fn answer(request: Request, result: Result<(), Refusal>) -> Message {
    Message::FromVehicle(FromVehicle::RequestAnswer(RequestAnswer { request, result }))
}

const fn mission_answer(result: Result<(), MissionRefusal>) -> Message {
    let mission = 0xfedc_ba98;
    Message::FromVehicle(FromVehicle::MissionAnswer(MissionAnswer { mission, result }))
}

const fn status(commander: &CommanderStatus) -> Message {
    Message::FromVehicle(FromVehicle::Status(Status {
        time_us: HOUR_US,
        commander: *commander,
    }))
}

const fn armed(armed: &Armed) -> Message {
    status(&CommanderStatus::Armed(*armed))
}

const fn disarmed(ready: Result<(), NotReady>, gave_up: Option<Doubts>) -> Message {
    status(&CommanderStatus::Disarmed(Disarmed {
        ready,
        gave_up,
        failed: None,
    }))
}

const fn solution(time_us: u64, number: f32) -> Message {
    Message::FromVehicle(FromVehicle::Solution(Solution {
        time_us,
        latitude_deg: 45.123_456_789,
        longitude_deg: -120.987_654_321,
        height_m: number,
        velocity_ned_m_s: [number, -number, 0.0],
        roll_deg: 10.0,
        pitch_deg: -5.0,
        heading_deg: 179.5,
        position_sigma_ned_m: [number; 3],
        velocity_sigma_ned_m_s: [0.05; 3],
        attitude_sigma_ned_deg: [0.2, 0.2, number],
    }))
}

const fn same_doubts(doubted: Option<Doubted>) -> Doubts {
    Doubts {
        position: doubted,
        height: doubted,
        velocity: doubted,
        tilt: doubted,
        heading: doubted,
    }
}

const fn same_failures(failure: Option<Failure>) -> Failures {
    Failures {
        event: failure,
        state: failure,
        path: failure,
        command: failure,
        attitude: failure,
        allocation: failure,
        airspeed: failure,
    }
}

pub(crate) const REQUESTS: [Request; 6] = [
    Request::Arm,
    Request::Disarm,
    Request::Hold,
    Request::Continue,
    Request::Return,
    Request::Land,
];

const MODES: [Mode; 6] = [
    Mode::TakeOff,
    Mode::Mission,
    Mode::Hold,
    Mode::Return,
    Mode::Land,
    Mode::Descend,
];

const MANOEUVRES: [Manoeuvre; 7] = [
    Manoeuvre::Wait,
    Manoeuvre::TakeOff,
    Manoeuvre::Line,
    Manoeuvre::Loiter,
    Manoeuvre::Climb,
    Manoeuvre::Land,
    Manoeuvre::Descend,
];

const FAULTS: [Fault; 7] = [
    Fault::Control,
    Fault::Guidance,
    Fault::Navigation,
    Fault::Path,
    Fault::Setting,
    Fault::AirspeedMissing,
    Fault::AirspeedNotBelieved,
];

const FAILSAFES: [Failsafe; 5] = [
    Failsafe::PartFails(LONGEST_FAILURE),
    Failsafe::NavigationLost,
    Failsafe::CannotFollow(LONGEST_FAILURE),
    Failsafe::LosesHeight,
    Failsafe::OutsideFence { fence: 8 },
];

const DOUBTS: [Doubt; 4] = [
    Doubt::Stopped { since_us: HOUR_US },
    Doubt::Rejected,
    Doubt::NotMeasured { since_us: 0 },
    Doubt::TooUncertain,
];

const ITEMS: [MissionItem; 5] = [
    MissionItem::TakeOff { height_m: 60.0 },
    waypoint(-0.125),
    MissionItem::Loiter {
        duration_s: 60.0,
        radius_m: 120.0,
    },
    MissionItem::Return,
    MissionItem::Land,
];

const MOVEMENTS: [HiddenMovement; 4] = [
    HiddenMovement::Speed { speed_m_s: 1.5 },
    HiddenMovement::Tilt { tilt_deg: 0.7 },
    HiddenMovement::Distance { distance_m: 12.0 },
    HiddenMovement::FieldChange { change_ut: -3.5 },
];

const PROBLEMS: [SensorProblem; 3] = [
    SensorProblem::Silent,
    SensorProblem::HeardFor { heard_us: 3_000_000 },
    SensorProblem::Disagrees { distance_m: 40.0 },
];

/// Every reason that an alignment can give, and [`Missing::Other`] as the last one.
pub(crate) fn all_missing() -> Vec<Missing> {
    let mut all = vec![
        Missing::ImuData,
        MOVING,
        Missing::ImuSilent { since_us: HOUR_US },
        Missing::MagneticModel,
        Missing::FieldTooWeak { sigma_deg: 40.0 },
        Missing::MagBiasTooLarge { sigma_deg: 20.0 },
        Missing::Disturbed {
            horizontal_ut: 3.1,
            vertical_ut: -2.6,
        },
    ];
    let time = |after| Missing::Time {
        stood_us: 4_000_000,
        after,
    };
    all.push(time(None));
    all.extend(MOVEMENTS.map(|movement| time(Some(movement))));
    all.extend(MOVEMENTS.map(Missing::HiddenMovement));
    all.extend(PROBLEMS.map(Missing::Fixes));
    all.extend(PROBLEMS.map(Missing::BaroSamples));
    all.extend(PROBLEMS.map(Missing::MagSamples));
    all.push(Missing::Other);
    all
}

const fn not_ready(obstacle: Obstacle) -> NotReady {
    NotReady([Some(obstacle), None, None, None, Some(Obstacle::NoMission)])
}

/// What a vehicle says when something goes wrong.
fn failsafes() -> Vec<Message> {
    let mut all = FAILSAFES
        .map(|failsafe| {
            armed(&Armed {
                failsafe: Some(failsafe),
                ..FLYING
            })
        })
        .to_vec();
    all.push(status(&CommanderStatus::Disarmed(Disarmed {
        ready: Err(not_ready(Obstacle::CrossesFence { item: 3, fence: 2 })),
        gave_up: None,
        failed: Some(LONGEST_FAILURE),
    })));
    all
}

/// Every kind of message, with every variant of everything that can be in it.
pub(crate) fn all() -> Vec<Message> {
    let mut refusals = vec![
        Refusal::Disarmed,
        Refusal::Armed,
        Refusal::OnTheGround,
        Refusal::InTheAir,
        Refusal::Committed,
        Refusal::NothingHeld,
        Refusal::OutsideFence,
    ];
    refusals.extend(MODES.map(Refusal::Already));
    refusals.extend(FAULTS.map(Refusal::Fault));
    refusals.push(Refusal::NotReady(not_ready(Obstacle::NoMission)));

    let mut all: Vec<Message> = USUAL.iter().chain(&LONGEST).map(|(_, message)| *message).collect();
    all.extend(REQUESTS.map(|request| Message::ToVehicle(ToVehicle::Request(request))));
    all.extend(ITEMS.map(item));
    all.extend(
        refusals
            .into_iter()
            .map(|refusal| answer(Request::Continue, Err(refusal))),
    );
    all.push(mission_answer(Err(MissionRefusal::WrongChecksum)));
    all.push(mission_answer(Err(MissionRefusal::Invalid { item: None })));
    all.push(mission_answer(Err(MissionRefusal::Invalid { item: Some(32) })));
    all.push(disarmed(Ok(()), None));
    for missing in all_missing() {
        all.push(disarmed(Err(not_ready(Obstacle::Alignment(missing))), None));
    }
    for ((index, manoeuvre), mode) in MANOEUVRES.into_iter().enumerate().zip(MODES.into_iter().cycle()) {
        let stage = Stage {
            mode,
            item: 3,
            manoeuvre,
        };
        let failure = Some(Failure {
            since_us: 17,
            fault: FAULTS[index],
        });
        all.push(disarmed(
            Err(not_ready(Obstacle::CannotFly {
                stage,
                fault: FAULTS[index],
            })),
            None,
        ));
        all.push(armed(&Armed {
            stage,
            refused_leg: failure,
            ..FLYING
        }));
    }
    for doubt in DOUBTS {
        let since_us = 1_234_567;
        let doubts = same_doubts(Some(Doubted { since_us, doubt }));
        all.push(disarmed(Ok(()), Some(doubts)));
        all.push(armed(&Armed { doubts, ..FLYING }));
    }
    all.extend(failsafes());
    // One at a time, here and below, so that no two of the fields can change places.
    all.push(armed(&Armed {
        is_on_the_ground: true,
        ..FLYING
    }));
    all.push(armed(&Armed {
        is_committed: true,
        ..FLYING
    }));
    all.push(armed(&Armed {
        held: Some(LONGEST_STAGE),
        ..FLYING
    }));
    for index in 0..7 {
        let only = |wanted| (wanted == index).then_some(LONGEST_FAILURE);
        let failures = Failures {
            event: only(0),
            state: only(1),
            path: only(2),
            command: only(3),
            attitude: only(4),
            allocation: only(5),
            airspeed: only(6),
        };
        all.push(armed(&Armed { failures, ..FLYING }));
        let doubted = Doubted {
            since_us: 5,
            doubt: Doubt::Rejected,
        };
        let only = |wanted| (wanted == index).then_some(doubted);
        let doubts = Doubts {
            position: only(0),
            height: only(1),
            velocity: only(2),
            tilt: only(3),
            heading: only(4),
        };
        all.push(armed(&Armed { doubts, ..FLYING }));
    }
    all
}
