//! What a vehicle needs before it can be armed: a state to start from, and a mission that it can fly.

use core::fmt;

use strapdown::uom::si::f64::Length;
use strapdown::{Geodetic, Missing, NotAligned, StartState};

use crate::route::Route;
use crate::{ControlFault, Manoeuvres, Mission, Mode, Stage};

/// One thing that keeps a vehicle from being armed. It prints as a sentence for whoever waits for it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Obstacle {
    /// The [`Alignment`](strapdown::Alignment) can't say yet where the vehicle is and how it stands.
    Alignment(Missing),
    /// No mission was loaded.
    NoMission,
    /// The vehicle can't fly a part of its mission, or of the way back from there. This is the first such part.
    CannotFly {
        /// The part.
        stage: Stage,
        /// What the vehicle says about it.
        fault: ControlFault,
    },
    /// The mission leads across a fence.
    CrossesFence {
        /// The number of the item that does. It is 1 if the start is in a forbidden place.
        item: usize,
        /// The number of the fence.
        fence: usize,
    },
}

impl fmt::Display for Obstacle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Alignment(missing) => write!(f, "{missing}"),
            Self::NoMission => write!(f, "there is no mission"),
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
            Self::CrossesFence { item, fence } => write!(f, "item {item} of the mission leads across fence {fence}"),
        }
    }
}

/// All that keeps a vehicle from being armed. It is never empty.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NotReady {
    alignment: Option<NotAligned>,
    mission: Option<Obstacle>,
}

impl NotReady {
    /// Each thing that is in the way, once.
    pub fn reasons(&self) -> impl Iterator<Item = Obstacle> {
        let missing = self.alignment.iter().flat_map(NotAligned::reasons);
        missing.map(Obstacle::Alignment).chain(self.mission)
    }
}

impl fmt::Display for NotReady {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, reason) in self.reasons().enumerate() {
            let separator = if index == 0 { "" } else { "; " };
            write!(f, "{separator}{reason}")?;
        }
        Ok(())
    }
}

impl core::error::Error for NotReady {}

/// What `vehicle` starts from and what it flies, or all that keeps it from that. `return_height` is above the start, and
/// `crossed_fence` is what the fences say to the mission.
///
/// While the height of the start isn't known, the mission is checked as if that was on the ellipsoid.
pub(crate) fn check(
    aligned: Result<StartState, NotAligned>,
    mission: Option<&Mission>,
    crossed_fence: Option<Obstacle>,
    return_height: Length,
    vehicle: &impl Manoeuvres,
) -> Result<(StartState, Route), NotReady> {
    let position = aligned.as_ref().ok().map(|start| start.position);
    let place = position.and_then(|position| Geodetic::from_ecef(&position).ok());
    let height = place.map_or_else(Length::default, |place| place.height());
    let route = mission.ok_or(Obstacle::NoMission).and_then(|mission| {
        let route = Route::new(mission, height, return_height);
        let cannot_fly = |(stage, fault)| Obstacle::CannotFly { stage, fault };
        route.check(vehicle).map_err(cannot_fly)?;
        crossed_fence.map_or(Ok(route), Err)
    });
    match (aligned, route) {
        (Ok(start), Ok(route)) => Ok((start, route)),
        (aligned, route) => Err(NotReady {
            alignment: aligned.err(),
            mission: route.err(),
        }),
    }
}
