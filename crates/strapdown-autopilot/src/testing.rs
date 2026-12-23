//! Short names for the quantities that several unit tests need.

use strapdown::uom::si::f64::{Length, Time};
use strapdown::uom::si::{length, time};

use crate::MissionItem;

pub(crate) fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

pub(crate) fn seconds(number: f64) -> Time {
    Time::new::<time::second>(number)
}

pub(crate) fn waypoint(north: f64, east: f64, height: f64) -> MissionItem {
    MissionItem::Waypoint {
        north: meters(north),
        east: meters(east),
        height: meters(height),
    }
}

/// The mission of the design's demo.
pub(crate) fn demo_mission() -> [MissionItem; 5] {
    [
        MissionItem::TakeOff { height: meters(60.0) },
        waypoint(800.0, 300.0, 100.0),
        MissionItem::Loiter {
            duration: seconds(60.0),
            radius: meters(120.0),
        },
        MissionItem::Return,
        MissionItem::Land,
    ]
}
