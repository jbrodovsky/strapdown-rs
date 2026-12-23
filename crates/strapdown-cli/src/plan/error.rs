//! Why there is no route.

use std::fmt;
use std::ops::RangeInclusive;

use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::uom::si::length::meter;
use strapdown::uom::si::velocity::meter_per_second;
use strapdown_autopilot::ControlFault;

/// Why there is no route.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum RouteError {
    /// A number of the request can't be. The text says which.
    #[error("{0}")]
    BadNumber(&'static str),
    /// The vehicle can't fly at this speed.
    #[error("the speed: at a height of {:.0} m above the ellipsoid and in a wind of {:.1} m/s, the vehicle can fly {}",
        height.get::<meter>(), wind_speed.get::<meter_per_second>(), what_flies(possible, *speed))]
    Speed {
        /// That of the request.
        speed: Velocity,
        /// The greatest height that the route could need.
        height: Length,
        /// That of the request.
        wind_speed: Velocity,
        /// The speeds at which the vehicle can fly there. There may be none.
        possible: RangeInclusive<Velocity>,
    },
    /// Nobody can say what the vehicle can do at the greatest height that the route could need.
    #[error("at a height of {:.0} m above the ellipsoid, the autopilot fails: {fault}", height.get::<meter>())]
    Height {
        /// That height.
        height: Length,
        /// What the autopilot says.
        fault: ControlFault,
    },
    /// The route can't begin at the start, or can't end at the goal.
    #[error("{end} {problem}")]
    BadPlace {
        /// Which of them.
        end: RouteEnd,
        /// What is wrong with it.
        problem: PlaceProblem,
    },
    /// There is nothing to fly.
    #[error("the goal is at the start")]
    NoLength,
    /// There is no route that the vehicle can fly, as far as the search can see. It misses a gap that is only a little
    /// wider than the vehicle needs, and a way that needs more turns than its grid has.
    #[error("there is no way from the start to the goal: {obstacle}")]
    NoWay {
        /// What is in the way.
        obstacle: Obstacle,
    },
}

/// What a message says about the speeds that a vehicle can fly at.
fn what_flies(possible: &RangeInclusive<Velocity>, speed: Velocity) -> String {
    if possible.is_empty() {
        return "at no speed".to_owned();
    }
    let [slowest, fastest, speed] =
        [*possible.start(), *possible.end(), speed].map(|speed| speed.get::<meter_per_second>());
    format!("at {slowest:.2} to {fastest:.2} m/s, and not at {speed:.2} m/s")
}

/// One end of a route, or what the vehicle does there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteEnd {
    /// Where it begins.
    Start,
    /// Where it ends.
    Goal,
    /// The circle round the goal.
    Loiter,
    /// All around the start, where a landing leads.
    LandingArea,
}

impl fmt::Display for RouteEnd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Start => "the start",
            Self::Goal => "the goal",
            Self::Loiter => "the circle round the goal",
            Self::LandingArea => "the area round the start in which the vehicle takes off and lands",
        })
    }
}

/// What is wrong with the start or the goal of a route. Fences are counted from 1.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PlaceProblem {
    /// It isn't on the map of the ground.
    #[error("isn't on the map")]
    OffTheMap,
    /// The vehicle could get to where nobody knows the ground.
    #[error("is less than {:.0} m from the edge of the map", distance.get::<meter>())]
    NearTheEdge {
        /// It is far enough away with this.
        distance: Length,
    },
    /// The vehicle must not be there.
    #[error("is at a place that fence {fence} forbids")]
    Forbidden {
        /// Which fence forbids it.
        fence: usize,
    },
    /// The vehicle could get too close to a fence there.
    #[error("is {:.1} m from the border of fence {fence}, and needs {:.1} m: the clearance of {:.1} m, and the rest to turn",
        distance.get::<meter>(), room.get::<meter>(), clearance.get::<meter>())]
    NearFence {
        /// Which fence.
        fence: usize,
        /// How far it is from the border.
        distance: Length,
        /// How far it has to be.
        room: Length,
        /// How much of that is the clearance.
        clearance: Length,
    },
    /// The vehicle could get too close to the ground there.
    #[error("is at a height of {:.1} m above the ellipsoid, and has to be at {:.1} m or more, {:.1} m higher", height.get::<meter>(),
        least_height.get::<meter>(), (*least_height - *height).get::<meter>())]
    TooLow {
        /// Its height above the ellipsoid.
        height: Length,
        /// The least one, which is above all ground that is close enough to matter.
        least_height: Length,
    },
    /// The vehicle comes down to the ground there, so the ground has to be level.
    #[error("isn't level: within {:.0} m, the ground gets {:.1} m higher than the start", distance.get::<meter>(),
        rise.get::<meter>())]
    Hilly {
        /// How far from the start the ground counts.
        distance: Length,
        /// How much higher it gets.
        rise: Length,
    },
}

/// What is in the way if there is no route. Fences are counted from 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Obstacle {
    /// The vehicle can't climb and descend steeply enough. High above the hills, there would be a way.
    Climb,
    /// Without this fence, there would be a way high above the hills.
    Fence {
        /// Which one.
        number: usize,
    },
    /// Without any single fence there is still no way. Several of them are in the way, or the edge of the map is.
    Several,
}

impl fmt::Display for Obstacle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Climb => f.write_str("the vehicle can't climb or descend as steeply as it would have to"),
            Self::Fence { number } => write!(f, "fence {number} is in the way"),
            Self::Several => f.write_str("no single fence is in the way, but several are, or the edge of the map"),
        }
    }
}
