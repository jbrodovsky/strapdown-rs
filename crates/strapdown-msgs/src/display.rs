//! What the refusals and doubts say to a person. Where `strapdown` has words for it, these are the same.

use core::fmt;

use strapdown::NavQuantity;
use strapdown_autopilot as autopilot;

use crate::message::{Doubts, Failsafe, Fault, Missing, MissionRefusal, Mode, NotReady, Obstacle, Refusal};

/// Writes each of `items`, with "; " in between.
fn write_list(f: &mut fmt::Formatter<'_>, items: impl Iterator<Item: fmt::Display>) -> fmt::Result {
    for (index, item) in items.enumerate() {
        let separator = if index == 0 { "" } else { "; " };
        write!(f, "{separator}{item}")?;
    }
    Ok(())
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let original = match *self {
            Self::NotReady(reasons) => return write!(f, "the vehicle isn't ready: {reasons}"),
            Self::Fault(fault) => return write!(f, "the vehicle can't start: {fault}"),
            Self::Disarmed => autopilot::Refusal::Disarmed,
            Self::Armed => autopilot::Refusal::Armed,
            Self::OnTheGround => autopilot::Refusal::OnTheGround,
            Self::InTheAir => autopilot::Refusal::InTheAir,
            Self::Committed => autopilot::Refusal::Committed,
            Self::NothingHeld => autopilot::Refusal::NothingHeld,
            Self::OutsideFence => autopilot::Refusal::OutsideFence,
            Self::Already(mode) => autopilot::Refusal::Already(mode.into()),
        };
        write!(f, "{original}")
    }
}

impl core::error::Error for Refusal {}

impl fmt::Display for MissionRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongChecksum => write!(f, "the mission was damaged on the way"),
            Self::Invalid { item: Some(item) } => write!(f, "item {item} of the mission is wrong"),
            Self::Invalid { item: None } => write!(f, "the mission as a whole is wrong"),
            Self::NotNow(refusal) => write!(f, "{refusal}"),
        }
    }
}

impl core::error::Error for MissionRefusal {}

impl NotReady {
    /// Each reason.
    pub fn reasons(&self) -> impl Iterator<Item = &Obstacle> {
        self.0.iter().flatten()
    }
}

impl fmt::Display for NotReady {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_list(f, self.reasons())
    }
}

impl core::error::Error for NotReady {}

impl fmt::Display for Obstacle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Alignment(missing) => write!(f, "{missing}"),
            Self::NoMission => write!(f, "{}", autopilot::Obstacle::NoMission),
            Self::CannotFly { stage, fault } => {
                let way_back = if stage.mode == Mode::Return {
                    "the way back from "
                } else {
                    ""
                };
                write!(
                    f,
                    "{way_back}item {} of the mission can't be flown: {fault}",
                    stage.item
                )
            }
            Self::CrossesFence { item, fence } => {
                let (item, fence) = (usize::from(*item), usize::from(*fence));
                write!(f, "{}", autopilot::Obstacle::CrossesFence { item, fence })
            }
        }
    }
}

impl fmt::Display for Failsafe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PartFails(failure) => write!(f, "a part of the autopilot fails: {}", failure.fault),
            Self::NavigationLost => write!(f, "the navigation is lost"),
            Self::CannotFollow(failure) => write!(f, "the vehicle can't follow its path: {}", failure.fault),
            Self::LosesHeight => write!(f, "{}", autopilot::Failsafe::LosesHeight),
            Self::OutsideFence { fence } => {
                let fence = usize::from(*fence);
                write!(f, "{}", autopilot::Failsafe::OutsideFence { fence })
            }
        }
    }
}

impl fmt::Display for Missing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.as_strapdown() {
            Some(missing) => write!(f, "{missing}"),
            None => write!(
                f,
                "something is missing that this version of the protocol has no word for"
            ),
        }
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Control => "a controller or the allocation failed",
            Self::Guidance => "a guidance law failed",
            Self::Navigation => "the navigation solution or a sensor event can't be used",
            Self::Path => "there is no leg to follow, or one that the vehicle can't fly",
            Self::Setting => "a setting can't work",
            Self::AirspeedMissing => "there is no reading of the airspeed, or only an old one",
            Self::AirspeedNotBelieved => "the vehicle doesn't believe the reading of the airspeed",
        })
    }
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", autopilot::Mode::from(*self))
    }
}

/// It prints as nothing if there is no doubt.
impl fmt::Display for Doubts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let all = [
            (NavQuantity::Position, self.position),
            (NavQuantity::Height, self.height),
            (NavQuantity::Velocity, self.velocity),
            (NavQuantity::Tilt, self.tilt),
            (NavQuantity::Heading, self.heading),
        ];
        let sentences = all.into_iter().filter_map(|(quantity, doubted)| {
            let doubted = doubted?;
            Some(autopilot::Doubted {
                quantity,
                doubt: doubted.doubt.into(),
                since: strapdown::Micros(doubted.since_us),
            })
        });
        write_list(f, sentences)
    }
}
