//! What a vehicle is doing, and what it says to a request.
//!
//! An armed vehicle is always in one of six [`Mode`]s. One follows the other by itself, as the mission says:
//!
//! | Mode | What the vehicle does | What comes after |
//! |---|---|---|
//! | [`TakeOff`](Mode::TakeOff) | It waits on the ground until its navigation can be trusted, and climbs to a height | The next item of the mission |
//! | [`Mission`](Mode::Mission) | It flies to a waypoint, or stays there for a while | The next item |
//! | [`Hold`](Mode::Hold) | It stays where it is | Nothing: it waits for a request |
//! | [`Return`](Mode::Return) | It flies the waypoints backwards to the start | `Land` |
//! | [`Land`](Mode::Land) | It lands | It disarms |
//! | [`Descend`](Mode::Descend) | It comes down level, without knowing where it is | It disarms |
//!
//! A person or a computer on board changes that with a [`Request`]. The answer comes at once, and depends on nothing
//! but this:
//!
//! | | Arm | Disarm | Hold | Continue | Return | Land |
//! |---|---|---|---|---|---|---|
//! | Disarmed | **Arms**, if it is ready | no | no | no | no | no |
//! | Armed, still or again on the ground | no | **Disarms** | no | no | no | no |
//! | In the air: `TakeOff`, `Mission` | no | no | **Holds** | no | **Returns** | **Lands** |
//! | In the air: `Hold` | no | no | no | **Goes on** where it was, but a landing begins anew | **Returns** | **Lands** |
//! | In the air: `Return` | no | no | **Holds** | no | no | **Lands** |
//! | In the air: `Land` | no | no | **Holds** | no | **Returns** | no |
//! | In the air: `Descend` | no | no | no | no | no | no |
//! | In the air: anything that it can't break off now | no | no | no | no | no | no |
//!
//! Each "no" is a [`Refusal`] with the reason, and changes nothing.
//!
//! On the wrong side of a [fence](crate::Fences), a vehicle can't be asked to hold or to go on. When something goes
//! wrong, the vehicle can change its mode by itself: [`failsafe`](crate::failsafe) has the table.
//!
//! The vehicle itself says when it can't break off what it does, with
//! [`Progress::Committed`](crate::Progress::Committed). The last seconds before a touchdown are an example.

use core::fmt;

use strapdown::NavQuantity;

use crate::{ControlFault, NotReady};

/// What an armed vehicle is doing. The [module](self) has a table of all.
///
/// Each vehicle does it in its own way: to hold, a multirotor hovers and a fixed-wing circles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// It takes off, or waits on the ground until it can.
    TakeOff,
    /// It flies to a waypoint of its mission, or loiters there.
    Mission,
    /// It stays where it is until it is told to go on.
    Hold,
    /// It flies back to the start.
    Return,
    /// It lands.
    Land,
    /// It comes down level, without knowing where it is.
    Descend,
}

impl Mode {
    /// Which parts of the navigation solution it needs. Without one of them, it can't be flown.
    pub const fn needs(self) -> &'static [NavQuantity] {
        match self {
            Self::TakeOff | Self::Mission | Self::Hold | Self::Return | Self::Land => &[
                NavQuantity::Position,
                NavQuantity::Height,
                NavQuantity::Velocity,
                NavQuantity::Tilt,
                NavQuantity::Heading,
            ],
            Self::Descend => &[NavQuantity::Height, NavQuantity::Tilt],
        }
    }
}

/// It prints as what goes on after "the vehicle is".
impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TakeOff => "taking off",
            Self::Mission => "on its mission",
            Self::Hold => "holding",
            Self::Return => "returning",
            Self::Land => "landing",
            Self::Descend => "coming down",
        })
    }
}

/// What a vehicle can be asked to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Request {
    /// Arm, and fly the mission as soon as the navigation can be trusted.
    Arm,
    /// Disarm on the ground.
    Disarm,
    /// Stay where it is.
    Hold,
    /// Go on with what a [`Hold`](Self::Hold) has interrupted.
    Continue,
    /// Fly back to the start and land there.
    Return,
    /// Land where it is.
    Land,
}

/// What a vehicle is doing, as far as the answer to a [`Request`] depends on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Activity {
    Disarmed,
    /// It is armed, but hasn't left the ground yet or is back on it.
    OnTheGround,
    /// It is in the air, and can't break off what it does.
    Committed,
    InTheAir(Mode),
}

/// What follows from a [`Request`] that isn't refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Decision {
    /// Arm if the vehicle is ready.
    Arm,
    Disarm,
    Hold,
    /// Go on with what is held.
    GoOn,
    Return,
    Land,
}

/// The answer to `request`. This is the table of the [module](self).
pub(crate) const fn answer(activity: Activity, request: Request) -> Result<Decision, Refusal> {
    use Activity::{Committed, Disarmed, InTheAir, OnTheGround};
    match (activity, request) {
        (Disarmed, Request::Arm) => Ok(Decision::Arm),
        (Disarmed, _) => Err(Refusal::Disarmed),
        (_, Request::Arm) => Err(Refusal::Armed),

        (OnTheGround, Request::Disarm) => Ok(Decision::Disarm),
        (OnTheGround, _) => Err(Refusal::OnTheGround),
        (Committed, _) => Err(Refusal::Committed),
        (InTheAir(_), Request::Disarm) => Err(Refusal::InTheAir),

        (InTheAir(mode @ Mode::Descend), _)
        | (InTheAir(mode @ Mode::Hold), Request::Hold)
        | (InTheAir(mode @ Mode::Return), Request::Return)
        | (InTheAir(mode @ Mode::Land), Request::Land) => Err(Refusal::Already(mode)),

        (InTheAir(_), Request::Hold) => Ok(Decision::Hold),
        (InTheAir(_), Request::Return) => Ok(Decision::Return),
        (InTheAir(_), Request::Land) => Ok(Decision::Land),
        (InTheAir(Mode::Hold), Request::Continue) => Ok(Decision::GoOn),
        (InTheAir(_), Request::Continue) => Err(Refusal::NothingHeld),
    }
}

/// Why a vehicle doesn't do what it was asked to do. It goes on as if nothing had been asked.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Refusal {
    /// It is disarmed.
    Disarmed,
    /// It is armed already.
    Armed,
    /// It is armed, but still or again on the ground.
    OnTheGround,
    /// It is in the air.
    InTheAir,
    /// It is in the air, and can't break off what it does now. A little later, it may do what it was asked.
    Committed,
    /// It doesn't hold, so there is nothing to go on with.
    NothingHeld,
    /// It is where a fence forbids it to be, so it can't stay there.
    OutsideFence,
    /// It is doing that already, or it comes down and can do nothing else.
    Already(Mode),
    /// It can't be armed yet, for all these reasons.
    NotReady(NotReady),
    /// Its estimator or its autopilot couldn't be made. A setting is wrong.
    Fault(ControlFault),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disarmed => write!(f, "the vehicle is disarmed"),
            Self::Armed => write!(f, "the vehicle is already armed"),
            Self::OnTheGround => write!(f, "the vehicle is on the ground"),
            Self::InTheAir => write!(f, "the vehicle is in the air"),
            Self::Committed => write!(f, "the vehicle can't break off what it does now"),
            Self::NothingHeld => write!(f, "the vehicle holds nothing that could go on"),
            Self::OutsideFence => write!(f, "the vehicle is on the wrong side of a fence"),
            Self::Already(mode) => write!(f, "the vehicle is already {mode}"),
            Self::NotReady(reasons) => write!(f, "the vehicle isn't ready: {reasons}"),
            Self::Fault(fault) => write!(f, "the vehicle can't start: {fault}"),
        }
    }
}

impl core::error::Error for Refusal {}

#[cfg(test)]
mod tests {
    use super::{Activity, Decision, Mode, Refusal, Request, answer};
    use std::iter::once;
    use std::string::{String, ToString};
    use std::vec::Vec;
    use strapdown::NavQuantity;

    /// What a request does to a vehicle, in capitals, or why it is refused.
    const ANSWERS: &str = "
        when      | Arm   | Disarm   | Hold            | Continue        | Return          | Land
        disarmed  | ARMS  | disarmed | disarmed        | disarmed        | disarmed        | disarmed
        on ground | armed | DISARMS  | on ground       | on ground       | on ground       | on ground
        committed | armed | not now  | not now         | not now         | not now         | not now
        TakeOff   | armed | in air   | HOLDS           | nothing held    | RETURNS         | LANDS
        Mission   | armed | in air   | HOLDS           | nothing held    | RETURNS         | LANDS
        Hold      | armed | in air   | already Hold    | GOES ON         | RETURNS         | LANDS
        Return    | armed | in air   | HOLDS           | nothing held    | already Return  | LANDS
        Land      | armed | in air   | HOLDS           | nothing held    | RETURNS         | already Land
        Descend   | armed | in air   | already Descend | already Descend | already Descend | already Descend";

    /// The rows of a table, each with its cells.
    fn cells(table: &str) -> Vec<Vec<String>> {
        let rows = table.lines().skip(1);
        rows.map(|row| row.split('|').map(|cell| cell.trim().to_string()).collect())
            .collect()
    }

    fn in_words(answer: Result<Decision, Refusal>) -> String {
        match answer {
            Ok(Decision::Arm) => "ARMS".to_string(),
            Ok(Decision::Disarm) => "DISARMS".to_string(),
            Ok(Decision::Hold) => "HOLDS".to_string(),
            Ok(Decision::GoOn) => "GOES ON".to_string(),
            Ok(Decision::Return) => "RETURNS".to_string(),
            Ok(Decision::Land) => "LANDS".to_string(),
            Err(Refusal::Disarmed) => "disarmed".to_string(),
            Err(Refusal::Armed) => "armed".to_string(),
            Err(Refusal::OnTheGround) => "on ground".to_string(),
            Err(Refusal::InTheAir) => "in air".to_string(),
            Err(Refusal::Committed) => "not now".to_string(),
            Err(Refusal::NothingHeld) => "nothing held".to_string(),
            Err(Refusal::Already(mode)) => std::format!("already {mode:?}"),
            Err(Refusal::OutsideFence | Refusal::NotReady(_) | Refusal::Fault(_)) => "something else".to_string(),
        }
    }

    #[test]
    fn every_request_has_its_answer_at_any_time() {
        let requests = [
            Request::Arm,
            Request::Disarm,
            Request::Hold,
            Request::Continue,
            Request::Return,
            Request::Land,
        ];
        let modes = [
            Mode::TakeOff,
            Mode::Mission,
            Mode::Hold,
            Mode::Return,
            Mode::Land,
            Mode::Descend,
        ];
        let mut activities = std::vec![
            ("disarmed".to_string(), Activity::Disarmed),
            ("on ground".to_string(), Activity::OnTheGround),
            ("committed".to_string(), Activity::Committed),
        ];
        activities.extend(modes.map(|mode| (std::format!("{mode:?}"), Activity::InTheAir(mode))));

        let names = requests.map(|request| std::format!("{request:?}"));
        let mut table: Vec<Vec<String>> = std::vec![once("when".to_string()).chain(names).collect()];
        for (name, activity) in activities {
            let answers = requests.map(|request| in_words(answer(activity, request)));
            table.push(once(name).chain(answers).collect());
        }
        assert_eq!(table, cells(ANSWERS));
    }

    #[test]
    fn only_a_descent_can_do_without_a_position() {
        for mode in [Mode::TakeOff, Mode::Mission, Mode::Hold, Mode::Return, Mode::Land] {
            for quantity in [
                NavQuantity::Position,
                NavQuantity::Height,
                NavQuantity::Velocity,
                NavQuantity::Tilt,
                NavQuantity::Heading,
            ] {
                assert!(mode.needs().contains(&quantity), "{mode:?} without {quantity:?}");
            }
        }
        assert_eq!(Mode::Descend.needs(), [NavQuantity::Height, NavQuantity::Tilt]);
    }

    #[test]
    fn a_refusal_says_why() {
        let refusals = [
            (Refusal::Disarmed, "the vehicle is disarmed"),
            (Refusal::Armed, "the vehicle is already armed"),
            (Refusal::OnTheGround, "the vehicle is on the ground"),
            (Refusal::InTheAir, "the vehicle is in the air"),
            (Refusal::Committed, "the vehicle can't break off what it does now"),
            (Refusal::NothingHeld, "the vehicle holds nothing that could go on"),
            (Refusal::OutsideFence, "the vehicle is on the wrong side of a fence"),
            (Refusal::Already(Mode::TakeOff), "the vehicle is already taking off"),
            (Refusal::Already(Mode::Mission), "the vehicle is already on its mission"),
            (Refusal::Already(Mode::Hold), "the vehicle is already holding"),
            (Refusal::Already(Mode::Return), "the vehicle is already returning"),
            (Refusal::Already(Mode::Land), "the vehicle is already landing"),
            (Refusal::Already(Mode::Descend), "the vehicle is already coming down"),
        ];
        for (refusal, message) in refusals {
            assert_eq!(refusal.to_string(), message);
        }
    }
}
