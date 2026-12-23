//! What a vehicle is to do on a flight, item by item.
//!
//! A mission says what, and the vehicle decides how: it has its own speeds, and its own way to take off, to stay at a
//! place and to land. So both a multirotor and a fixed-wing can fly the same one.

use core::fmt;

use strapdown::uom::si::f64::{Length, Time};
use strapdown::uom::si::length;

use crate::PathPoint;

/// How many items a [`Mission`] can have.
pub const MOST_ITEMS: usize = 32;

const TOO_CLOSE: &str = "it is less than 1 m from the place before, which is too short a way to fly";

/// One part of a [`Mission`].
///
/// Places are given from the start, which is where the vehicle stands when it is armed, and so are heights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MissionItem {
    /// Take off, and climb to a height above the start.
    TakeOff {
        /// The height.
        height: Length,
    },
    /// Fly straight from the place before to this one. The height changes evenly on the way.
    Waypoint {
        /// How far it is to the north of the start.
        north: Length,
        /// How far it is to the east of the start.
        east: Length,
        /// Its height above the start.
        height: Length,
    },
    /// Stay at the place before for a while. A multirotor hovers there, and a fixed-wing circles round it.
    Loiter {
        /// For how long.
        duration: Time,
        /// The radius of the circle.
        radius: Length,
    },
    /// Fly the waypoints backwards to the start.
    Return,
    /// Land at the place before. After a [`Return`](Self::Return), that is the start.
    Land,
}

impl MissionItem {
    /// The place that the vehicle has reached with this item, for a start at the height `start` above the ellipsoid.
    /// `None` if the item doesn't lead to a new one.
    pub(crate) fn place(&self, start: Length) -> Option<PathPoint> {
        let zero = Length::new::<length::meter>(0.0);
        let (north, east, height) = match *self {
            Self::TakeOff { height } => (zero, zero, height),
            Self::Waypoint { north, east, height } => (north, east, height),
            Self::Loiter { .. } | Self::Return | Self::Land => return None,
        };
        let height = start + height;
        Some(PathPoint { north, east, height })
    }

    /// What is wrong with its numbers, whatever the other items are.
    fn wrong_number(&self) -> Option<&'static str> {
        let (numbers, height) = match self {
            Self::TakeOff { height } => ([height.value, 0.0, 0.0], Some(height)),
            Self::Waypoint { north, east, height } => ([north.value, east.value, height.value], Some(height)),
            Self::Loiter { duration, radius } => ([duration.value, radius.value, 0.0], None),
            Self::Return | Self::Land => ([0.0; 3], None),
        };
        match self {
            _ if !numbers.iter().all(|number| number.is_finite()) => Some("a number of it isn't finite"),
            _ if height.is_some_and(|height| height.value <= 0.0) => Some("its height isn't above zero"),
            Self::Loiter { duration, .. } if duration.value <= 0.0 => Some("it has no duration"),
            Self::Loiter { radius, .. } if radius.value <= 0.0 => Some("it has no radius"),
            _ => None,
        }
    }

    /// What is wrong with its place in a mission: after the item `before`, and with or without others after it.
    const fn wrong_order(&self, before: Option<&Self>, is_last: bool) -> Option<&'static str> {
        match (before, self) {
            (None, Self::TakeOff { .. }) if !is_last => None,
            (None, Self::TakeOff { .. }) => Some("a mission ends with a landing"),
            (None, _) => Some("a mission begins with a take-off"),
            (_, Self::TakeOff { .. }) => Some("only the first item can be a take-off"),
            (_, Self::Land) if is_last => None,
            (Some(Self::Return), _) => Some("after a return, only the landing can follow"),
            (_, Self::Land) => Some("only the last item can be a landing"),
            _ if is_last => Some("a mission ends with a landing"),
            _ => None,
        }
    }
}

/// What a vehicle is to do from its take-off to its landing: up to 32 [`MissionItem`]s, checked once.
///
/// Whether a certain vehicle can fly it is another question.
///
/// # Examples
///
/// ```
/// use strapdown_autopilot::strapdown::uom::si::f64::{Length, Time};
/// use strapdown_autopilot::strapdown::uom::si::{length, time};
/// use strapdown_autopilot::{Mission, MissionItem};
///
/// let meters = Length::new::<length::meter>;
/// let there_and_back = [
///     MissionItem::TakeOff { height: meters(60.0) },
///     MissionItem::Waypoint { north: meters(800.0), east: meters(300.0), height: meters(100.0) },
///     MissionItem::Loiter { duration: Time::new::<time::second>(60.0), radius: meters(120.0) },
///     MissionItem::Return,
///     MissionItem::Land,
/// ];
/// assert!(Mission::new(&there_and_back).is_ok());
///
/// let refused = Mission::new(&there_and_back[..3]).unwrap_err();
/// assert_eq!(refused.to_string(), "item 3: a mission ends with a landing");
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mission {
    /// Those after the last one are landings, and mean nothing.
    items: [MissionItem; MOST_ITEMS],
    count: usize,
}

impl Mission {
    /// A mission of these items.
    ///
    /// # Errors
    ///
    /// Returns a [`MissionError`] with the first thing that is wrong:
    ///
    /// - there is no item, or there are more than [`MOST_ITEMS`];
    /// - the mission doesn't begin with its only take-off, or doesn't end with its only landing;
    /// - anything but the landing comes after a return;
    /// - a number isn't finite, a height isn't above zero, or a loiter has no duration or no radius;
    /// - a waypoint is less than 1 m from the place before over the ground. That is too short for a
    ///   [`Leg`](crate::Leg).
    pub fn new(items: &[MissionItem]) -> Result<Self, MissionError> {
        check(items)?;
        let mut kept = [MissionItem::Land; MOST_ITEMS];
        kept.iter_mut().zip(items).for_each(|(kept, item)| *kept = *item);
        Ok(Self {
            items: kept,
            count: items.len(),
        })
    }

    /// Its items, from the take-off to the landing.
    pub fn items(&self) -> &[MissionItem] {
        self.items.get(..self.count).unwrap_or_default()
    }
}

/// Checks everything about a mission that doesn't depend on the vehicle.
fn check(items: &[MissionItem]) -> Result<(), MissionError> {
    let whole = |problem| Err(MissionError { item: None, problem });
    if items.is_empty() {
        return whole("the mission has no items");
    }
    if items.len() > MOST_ITEMS {
        return whole("the mission has more than 32 items");
    }

    let start = Length::new::<length::meter>(0.0);
    let mut before = None;
    let mut place: Option<PathPoint> = None;
    for (number, item) in (1..).zip(items) {
        let next_place = item.place(start);
        let is_too_close = place.zip(next_place).is_some_and(|(from, to)| from.is_beside(&to));
        let problem = item
            .wrong_number()
            .or_else(|| item.wrong_order(before, number == items.len()))
            .or_else(|| is_too_close.then_some(TOO_CLOSE));
        if let Some(problem) = problem {
            let item = Some(number);
            return Err(MissionError { item, problem });
        }
        before = Some(item);
        place = next_place.or(place);
    }
    Ok(())
}

/// Why a [`Mission`] can't be right for any vehicle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissionError {
    /// The number of the item that is wrong. The take-off is number 1. `None` if it is the mission as a whole.
    pub item: Option<usize>,
    /// What is wrong.
    pub problem: &'static str,
}

impl fmt::Display for MissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(item) = self.item {
            write!(f, "item {item}: ")?;
        }
        write!(f, "{}", self.problem)
    }
}

impl core::error::Error for MissionError {}

#[cfg(test)]
mod tests {
    use super::{MOST_ITEMS, Mission, MissionItem, TOO_CLOSE};
    use crate::testing::{meters, seconds};
    use std::string::ToString;
    use std::vec;
    use std::vec::Vec;

    const LAND: MissionItem = MissionItem::Land;
    const RETURN: MissionItem = MissionItem::Return;

    fn take_off() -> MissionItem {
        MissionItem::TakeOff { height: meters(60.0) }
    }

    fn waypoint(north: f64, east: f64, height: f64) -> MissionItem {
        MissionItem::Waypoint {
            north: meters(north),
            east: meters(east),
            height: meters(height),
        }
    }

    fn loiter(duration: f64, radius: f64) -> MissionItem {
        MissionItem::Loiter {
            duration: seconds(duration),
            radius: meters(radius),
        }
    }

    /// A take-off, `items` and a landing.
    fn between(items: &[MissionItem]) -> Vec<MissionItem> {
        let mut all = vec![take_off()];
        all.extend_from_slice(items);
        all.push(LAND);
        all
    }

    #[test]
    fn a_good_mission_keeps_its_items() {
        let far = waypoint(800.0, 300.0, 100.0);
        let missions = [
            // That of the design's demo.
            vec![take_off(), far, loiter(60.0, 120.0), RETURN, LAND],
            // The shortest one.
            vec![take_off(), LAND],
            // It lands somewhere else.
            vec![take_off(), far, LAND],
            // Two loiters in one place, and twice the same way.
            between(&[
                loiter(1.0, 50.0),
                far,
                loiter(1.0, 50.0),
                loiter(2.0, 60.0),
                waypoint(0.0, 0.0, 50.0),
                far,
            ]),
            // The longest one.
            between(&[loiter(1.0, 50.0); MOST_ITEMS - 2]),
        ];
        for items in missions {
            assert_eq!(Mission::new(&items).unwrap().items(), items);
        }
    }

    #[test]
    fn a_bad_mission_is_refused_with_the_item_and_the_reason() {
        let far = waypoint(800.0, 300.0, 100.0);
        let cases = [
            (vec![], "the mission has no items"),
            (
                between(&[loiter(1.0, 50.0); MOST_ITEMS - 1]),
                "the mission has more than 32 items",
            ),
            (vec![far, LAND], "item 1: a mission begins with a take-off"),
            (vec![LAND], "item 1: a mission begins with a take-off"),
            (
                between(&[far, take_off()]),
                "item 3: only the first item can be a take-off",
            ),
            (vec![take_off()], "item 1: a mission ends with a landing"),
            (vec![take_off(), far, RETURN], "item 3: a mission ends with a landing"),
            (between(&[LAND, far]), "item 2: only the last item can be a landing"),
            (
                between(&[RETURN, far]),
                "item 3: after a return, only the landing can follow",
            ),
            (
                between(&[far, RETURN, RETURN]),
                "item 4: after a return, only the landing can follow",
            ),
            (
                vec![MissionItem::TakeOff { height: meters(0.0) }, LAND],
                "item 1: its height isn't above zero",
            ),
            (
                between(&[waypoint(800.0, 300.0, -5.0)]),
                "item 2: its height isn't above zero",
            ),
            (between(&[far, loiter(0.0, 120.0)]), "item 3: it has no duration"),
            (between(&[far, loiter(60.0, -1.0)]), "item 3: it has no radius"),
            (
                vec![
                    MissionItem::TakeOff {
                        height: meters(f64::NAN),
                    },
                    LAND,
                ],
                "item 1: a number of it isn't finite",
            ),
            (
                between(&[waypoint(f64::INFINITY, 0.0, 50.0)]),
                "item 2: a number of it isn't finite",
            ),
            (
                between(&[waypoint(5.0, f64::NAN, 50.0)]),
                "item 2: a number of it isn't finite",
            ),
            (
                between(&[loiter(f64::INFINITY, 50.0)]),
                "item 2: a number of it isn't finite",
            ),
            (between(&[loiter(1.0, f64::NAN)]), "item 2: a number of it isn't finite"),
        ];
        for (items, message) in cases {
            assert_eq!(Mission::new(&items).unwrap_err().to_string(), message, "{items:?}");
        }
    }

    #[test]
    fn two_places_need_a_way_between_them() {
        let far = waypoint(800.0, 300.0, 100.0);
        let cases = [
            // From the start, from the last waypoint, and with a loiter between them.
            (between(&[waypoint(0.5, 0.5, 90.0)]), 2),
            (between(&[far, waypoint(800.0, 300.9, 20.0)]), 3),
            (between(&[far, loiter(1.0, 50.0), far]), 4),
        ];
        for (items, number) in cases {
            let refused = Mission::new(&items).unwrap_err();
            assert_eq!(refused.item, Some(number), "{items:?}");
            assert_eq!(refused.problem, TOO_CLOSE);
        }
        assert!(Mission::new(&between(&[far, waypoint(800.0, 301.0, 100.0)])).is_ok());
    }
}
