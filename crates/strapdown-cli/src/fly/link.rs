//! The serial line between the two computers of a vehicle, and a small program at its other end.
//!
//! The commander is on the microcontroller. The [`Companion`] stands for the Linux computer: it brings the mission over,
//! and has the vehicle armed when that is ready. Here both run in one program, but **every message goes over the line as
//! bytes**, as it would on a real vehicle.

use strapdown::Micros;
use strapdown_autopilot::{CommanderStatus, Mission};
use strapdown_msgs::message::{self, Doubts, Manoeuvre, Refusal, Request, RequestAnswer, Status};
use strapdown_msgs::vehicle_end::Decides;
use strapdown_msgs::{FromVehicle, LONGEST_FRAME, Message, Reader, ToVehicle, VehicleEnd, upload, write};

use super::error::BadEnd;

/// The time from one status of the vehicle to the next.
const STATUS_INTERVAL: Micros = Micros(100_000);
/// The time from one heartbeat of Linux to the next.
const HEARTBEAT_INTERVAL: Micros = Micros(1_000_000);

/// Both ends of the line, and the bytes on their way.
#[derive(Debug)]
pub(super) struct Link {
    vehicle: VehicleEnd,
    companion: Companion,
    to_companion: Vec<u8>,
    next_status: Micros,
}

impl Link {
    /// A line to a companion that wants `mission` flown.
    pub(super) const fn new(mission: &Mission) -> Self {
        Self {
            vehicle: VehicleEnd::new(),
            companion: Companion::new(mission),
            to_companion: Vec::new(),
            next_status: Micros(0),
        }
    }

    pub(super) const fn companion(&self) -> &Companion {
        &self.companion
    }

    /// Brings to the other end what each side has to say at the time `now`, after the commander's step.
    pub(super) fn exchange(
        &mut self,
        now: Micros,
        status: &CommanderStatus,
        commander: &mut impl Decides,
    ) -> Result<(), BadEnd> {
        if now >= self.next_status {
            self.next_status = Micros(now.0.saturating_add(STATUS_INTERVAL.0));
            self.answer(&FromVehicle::Status(Status::new(now, status)))?;
        }
        let mut to_vehicle = Vec::new();
        for message in self.companion.listen(now, &self.to_companion)? {
            send(&Message::ToVehicle(message), &mut to_vehicle)?;
        }
        self.to_companion.clear();
        for byte in to_vehicle {
            if let Some(answer) = self.vehicle.receive(byte, now, commander)? {
                self.answer(&answer)?;
            }
        }
        Ok(())
    }

    fn answer(&mut self, message: &FromVehicle) -> Result<(), BadEnd> {
        send(&Message::FromVehicle(*message), &mut self.to_companion)
    }
}

/// Adds the bytes of `message` to those that are on the `line`.
fn send(message: &Message, line: &mut Vec<u8>) -> Result<(), BadEnd> {
    line.extend_from_slice(write(message, &mut [0; LONGEST_FRAME])?);
    Ok(())
}

/// What the companion waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Waiting {
    /// Nothing: it hasn't sent the mission yet.
    Nothing,
    /// The answer to the mission.
    MissionAnswer,
    /// That the vehicle can be armed.
    Ready,
    /// The answer to its request to arm.
    ArmAnswer,
    /// The end of the flight.
    Landing,
}

/// The program on Linux. All that it knows of the vehicle is what came over the line.
#[derive(Debug)]
pub(super) struct Companion {
    mission: Mission,
    reader: Reader,
    waiting: Waiting,
    next_heartbeat: Micros,
    /// What keeps the vehicle from being armed, by its last status.
    not_ready: Option<message::NotReady>,
    /// Since when the vehicle has been ready to leave the ground, and has trusted its navigation.
    taking_off_since: Option<Micros>,
}

impl Companion {
    const fn new(mission: &Mission) -> Self {
        Self {
            mission: *mission,
            reader: Reader::new(),
            waiting: Waiting::Nothing,
            next_heartbeat: Micros(0),
            not_ready: None,
            taking_off_since: None,
        }
    }

    /// What keeps the vehicle from being armed, by its last status.
    pub(super) const fn not_ready(&self) -> Option<message::NotReady> {
        self.not_ready
    }

    /// For how long the vehicle has said that it can leave the ground and doubts nothing, at the time `now`.
    pub(super) fn takes_off_for(&self, now: Micros) -> Option<Micros> {
        now.since(self.taking_off_since?)
    }

    /// Reads the `bytes` that came, and says what to send.
    fn listen(&mut self, now: Micros, bytes: &[u8]) -> Result<Vec<ToVehicle>, BadEnd> {
        let mut answers = Vec::new();
        if now >= self.next_heartbeat {
            self.next_heartbeat = Micros(now.0.saturating_add(HEARTBEAT_INTERVAL.0));
            answers.push(ToVehicle::Heartbeat);
        }
        if self.waiting == Waiting::Nothing {
            self.waiting = Waiting::MissionAnswer;
            answers.extend(upload(&self.mission));
        }
        for byte in bytes {
            if let Some(Message::FromVehicle(message)) = self.reader.push(*byte).transpose()? {
                answers.extend(self.hear(now, &message)?);
            }
        }
        Ok(answers)
    }

    /// Takes in one `message` of the vehicle, and says what to ask for after that.
    fn hear(&mut self, now: Micros, message: &FromVehicle) -> Result<Option<ToVehicle>, BadEnd> {
        match (self.waiting, message) {
            (Waiting::MissionAnswer, FromVehicle::MissionAnswer(answer)) => {
                answer.result.map_err(BadEnd::MissionRefused)?;
                self.waiting = Waiting::Ready;
            }
            (Waiting::ArmAnswer, FromVehicle::RequestAnswer(RequestAnswer { result, .. })) => match result {
                Ok(()) => self.waiting = Waiting::Landing,
                // It was ready a moment ago, and will be again.
                Err(Refusal::NotReady(_)) => self.waiting = Waiting::Ready,
                Err(refusal) => return Err(BadEnd::NotArmed(*refusal)),
            },
            (_, FromVehicle::Status(status)) => return Ok(self.look_at(now, &status.commander)),
            _ => {}
        }
        Ok(None)
    }

    fn look_at(&mut self, now: Micros, status: &message::CommanderStatus) -> Option<ToVehicle> {
        match status {
            message::CommanderStatus::Disarmed(disarmed) => {
                self.taking_off_since = None;
                self.not_ready = disarmed.ready.err();
                if self.waiting == Waiting::Ready && disarmed.ready.is_ok() {
                    self.waiting = Waiting::ArmAnswer;
                    return Some(ToVehicle::Request(Request::Arm));
                }
            }
            message::CommanderStatus::Armed(armed) if waits_for_its_launch(armed) => {
                self.taking_off_since.get_or_insert(now);
            }
            message::CommanderStatus::Armed(_) => self.taking_off_since = None,
        }
        None
    }
}

/// Whether an aircraft on its launcher would now start its motor when it is launched, and could fly.
fn waits_for_its_launch(armed: &message::Armed) -> bool {
    armed.stage.manoeuvre == Manoeuvre::TakeOff && armed.is_on_the_ground && armed.doubts == Doubts::default()
}

#[cfg(test)]
mod tests {
    use strapdown::uom::si::f64::Length;
    use strapdown::uom::si::length;
    use strapdown_autopilot::{Disarmed, MissionItem, Refusal as Refused, Request as Requested};
    use strapdown_msgs::message::{MissionAnswer, Obstacle};

    use super::*;

    /// Stands in for the commander, and remembers what it was asked.
    #[derive(Default)]
    struct Desk {
        takes_missions: bool,
        missions: Vec<Mission>,
        requests: Vec<Requested>,
    }

    impl Decides for Desk {
        fn request(&mut self, request: Requested) -> Result<(), Refused> {
            self.requests.push(request);
            Ok(())
        }

        fn load(&mut self, mission: Mission) -> Result<(), Refused> {
            self.missions.push(mission);
            if self.takes_missions {
                Ok(())
            } else {
                Err(Refused::Armed)
            }
        }
    }

    fn mission() -> Mission {
        let height = Length::new::<length::meter>(60.0);
        Mission::new(&[MissionItem::TakeOff { height }, MissionItem::Land]).unwrap()
    }

    /// Lets both ends talk for 3 s beside a vehicle that is ready.
    fn talk(link: &mut Link, desk: &mut Desk) -> Result<(), BadEnd> {
        let ready = CommanderStatus::Disarmed(Disarmed {
            ready: Ok(()),
            event: None,
            gave_up: None,
            failed: None,
        });
        for step in 0..750_u64 {
            link.exchange(Micros(step.saturating_mul(4_000)), &ready, desk)?;
        }
        Ok(())
    }

    #[test]
    fn the_mission_comes_over_once_and_then_the_vehicle_is_armed_once() {
        let mut link = Link::new(&mission());
        let mut desk = Desk {
            takes_missions: true,
            ..Desk::default()
        };
        talk(&mut link, &mut desk).unwrap();
        assert_eq!(desk.missions, [mission()]);
        assert_eq!(desk.requests, [Requested::Arm]);
        assert!(link.vehicle.last_heard().unwrap() >= Micros(2_000_000));
    }

    #[test]
    fn a_mission_that_the_vehicle_does_not_take_ends_the_flight() {
        let mut desk = Desk::default();
        let error = talk(&mut Link::new(&mission()), &mut desk).unwrap_err();
        assert!(matches!(error, BadEnd::MissionRefused(_)), "{error}");
        assert_eq!(desk.requests, []);
    }

    /// What the companion says after it has heard `message`, without its heartbeats.
    fn say(companion: &mut Companion, now: Micros, message: &FromVehicle) -> Vec<ToVehicle> {
        let mut line = Vec::new();
        send(&Message::FromVehicle(*message), &mut line).unwrap();
        let mut answers = companion.listen(now, &line).unwrap();
        answers.retain(|answer| *answer != ToVehicle::Heartbeat);
        answers
    }

    fn disarmed(ready: Result<(), message::NotReady>) -> FromVehicle {
        FromVehicle::Status(Status {
            time_us: 0,
            commander: message::CommanderStatus::Disarmed(message::Disarmed {
                ready,
                gave_up: None,
                failed: None,
            }),
        })
    }

    fn on_the_launcher(doubts: Doubts) -> FromVehicle {
        let stage = message::Stage {
            mode: message::Mode::TakeOff,
            item: 1,
            manoeuvre: Manoeuvre::TakeOff,
        };
        FromVehicle::Status(Status {
            time_us: 0,
            commander: message::CommanderStatus::Armed(message::Armed {
                stage,
                held: None,
                failsafe: None,
                is_on_the_ground: true,
                is_committed: false,
                doubts,
                refused_leg: None,
                failures: message::Failures::default(),
            }),
        })
    }

    #[test]
    fn an_aircraft_that_doubts_its_position_is_not_launched() {
        let doubted = message::Doubted {
            since_us: 0,
            doubt: message::Doubt::TooUncertain,
        };
        let doubts = Doubts {
            position: Some(doubted),
            ..Doubts::default()
        };
        let mut companion = Companion::new(&mission());
        say(&mut companion, Micros(1), &on_the_launcher(Doubts::default()));
        assert_eq!(companion.takes_off_for(Micros(5)), Some(Micros(4)));
        say(&mut companion, Micros(6), &on_the_launcher(doubts));
        assert_eq!(companion.takes_off_for(Micros(7)), None);
        say(&mut companion, Micros(8), &on_the_launcher(Doubts::default()));
        assert_eq!(companion.takes_off_for(Micros(10)), Some(Micros(2)));
    }

    #[test]
    fn it_asks_again_if_the_vehicle_was_not_ready_after_all() {
        let mut companion = Companion::new(&mission());
        let not_ready = message::NotReady([Some(Obstacle::NoMission), None, None, None, None]);
        let now = Micros(1);
        assert_eq!(say(&mut companion, now, &disarmed(Err(not_ready))).len(), 2);
        assert_eq!(companion.not_ready(), Some(not_ready));
        // It has no answer to its mission yet.
        assert_eq!(say(&mut companion, now, &disarmed(Ok(()))), []);
        let taken = MissionAnswer {
            mission: 0,
            result: Ok(()),
        };
        assert_eq!(say(&mut companion, now, &FromVehicle::MissionAnswer(taken)), []);

        let arm = [ToVehicle::Request(Request::Arm)];
        assert_eq!(say(&mut companion, now, &disarmed(Ok(()))), arm);
        assert_eq!(say(&mut companion, now, &disarmed(Ok(()))), []);
        let answer = |result| {
            FromVehicle::RequestAnswer(RequestAnswer {
                request: Request::Arm,
                result,
            })
        };
        let too_early = answer(Err(Refusal::NotReady(not_ready)));
        assert_eq!(say(&mut companion, now, &too_early), []);
        assert_eq!(say(&mut companion, now, &disarmed(Ok(()))), arm);
        assert_eq!(say(&mut companion, now, &answer(Ok(()))), []);
        assert_eq!(say(&mut companion, now, &disarmed(Ok(()))), []);
    }
}
