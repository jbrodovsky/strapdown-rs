//! Which manoeuvre comes after which.
//!
//! A flight is a row of [`Stage`]s. The first follows from the mission, and each one from the one before, with nothing
//! else to remember. This is the flight of a mission that goes to one waypoint, loiters there, returns and lands:
//!
//! | Mode | Item | Manoeuvre |
//! |---|---|---|
//! | `TakeOff` | 1 | `Wait` |
//! | `TakeOff` | 1 | `TakeOff` to the place above the start |
//! | `Mission` | 2 | `Line` from there to the waypoint |
//! | `Mission` | 3 | `Loiter` at the waypoint |
//! | `Return` | 3 | `Climb`, if it is below the return height |
//! | `Return` | 2 | `Line` from the waypoint to the place above the start |
//! | `Land` | 1 | `Land` at the start |
//!
//! **The way back is the way there, backwards.** For each waypoint that the vehicle has passed or was on its way to, it
//! flies the line that led there from its end to its start. Neither end is lower than the return height. If it turns
//! back in the middle of a line, it is on the way back already. Before the first waypoint there is none, and it lands.

use core::iter;

use strapdown::uom::si::f64::Length;

use crate::{ControlFault, Manoeuvre, Manoeuvres, Mission, MissionItem, Mode, PathPoint};

/// How far a flight is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stage {
    /// What the vehicle is doing.
    pub mode: Mode,
    /// The number of the mission's item that it flies, or was flying when it was told to do something else. The
    /// take-off is number 1.
    ///
    /// On the way back, this is the waypoint that the vehicle comes from, so it counts down. A landing keeps the number
    /// of the item that led to its place, and not that of [`MissionItem::Land`]. So the landing at the start, after a
    /// return, has number 1.
    pub item: usize,
    /// The manoeuvre that it flies for that.
    pub manoeuvre: Manoeuvre,
}

/// A mission from the place where a vehicle stands.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Route {
    mission: Mission,
    /// The height of the start above the ellipsoid.
    start: Length,
    /// The height above the ellipsoid from which on the way back is flown.
    return_height: Length,
}

impl Route {
    /// `start` is the height of the start above the ellipsoid, and `return_height` is above the start.
    pub(crate) fn new(mission: &Mission, start: Length, return_height: Length) -> Self {
        Self {
            mission: *mission,
            start,
            return_height: start + return_height,
        }
    }

    /// The beginning of the flight.
    pub(crate) fn first(&self) -> Stage {
        self.begin_item(1)
    }

    /// What comes when the manoeuvre of `stage` is over. `None` if that ends the flight.
    pub(crate) fn next(&self, stage: &Stage) -> Option<Stage> {
        let Stage { mode, item, manoeuvre } = *stage;
        match (mode, manoeuvre) {
            (Mode::TakeOff, Manoeuvre::Wait) => {
                let to = self.place_after(item);
                let manoeuvre = Manoeuvre::TakeOff { to };
                Some(Stage { manoeuvre, ..*stage })
            }
            (Mode::TakeOff | Mode::Mission, _) => Some(self.begin_item(item.saturating_add(1))),
            (Mode::Hold, _) => Some(*stage),
            (Mode::Return, Manoeuvre::Climb { .. }) => Some(self.fly_back(item)),
            (Mode::Return, _) => Some(self.fly_back(item.saturating_sub(1))),
            (Mode::Land | Mode::Descend, _) => None,
        }
    }

    /// Stays at the place `here`, for a vehicle that has come to `item`.
    pub(crate) const fn hold(item: usize, here: PathPoint) -> Stage {
        Stage {
            mode: Mode::Hold,
            item,
            manoeuvre: Manoeuvre::Loiter {
                center: here,
                radius: None,
                duration: None,
            },
        }
    }

    /// Turns back at the place `here`, for a vehicle that has come to `item`.
    pub(crate) fn turn_back(&self, item: usize, here: PathPoint) -> Stage {
        if here.height >= self.return_height || !self.has_way_back(item) {
            return self.fly_back(item);
        }
        let height = self.return_height;
        Stage {
            mode: Mode::Return,
            item,
            manoeuvre: Manoeuvre::Climb {
                to: PathPoint { height, ..here },
            },
        }
    }

    /// Comes down level, for a vehicle that has come to `item`.
    pub(crate) const fn descend(item: usize) -> Stage {
        Stage {
            mode: Mode::Descend,
            item,
            manoeuvre: Manoeuvre::Descend,
        }
    }

    /// Climbs at the place `here`, before a vehicle goes on with `stage` after it had to come down. `None` if it is high
    /// enough already.
    pub(crate) fn climb_back(&self, stage: &Stage, here: PathPoint) -> Option<Stage> {
        let height = match stage.manoeuvre {
            Manoeuvre::Line { from, to } => from.height.max(to.height),
            Manoeuvre::Loiter { center: to, .. } | Manoeuvre::TakeOff { to } | Manoeuvre::Climb { to } => to.height,
            Manoeuvre::Wait | Manoeuvre::Land { .. } | Manoeuvre::Descend => self.return_height,
        };
        let height = height.max(self.return_height);
        let to = PathPoint { height, ..here };
        let climb = Stage {
            manoeuvre: Manoeuvre::Climb { to },
            ..*stage
        };
        (here.height < height).then_some(climb)
    }

    /// Lands below the place `here`, for a vehicle that has come to `item`.
    pub(crate) const fn land(&self, item: usize, here: PathPoint) -> Stage {
        let height = self.start;
        Stage {
            mode: Mode::Land,
            item,
            manoeuvre: Manoeuvre::Land {
                place: PathPoint { height, ..here },
            },
        }
    }

    /// Asks `vehicle` whether it can fly all manoeuvres of the mission, and those of the way back from its last place.
    ///
    /// # Errors
    ///
    /// Returns the first stage that it can't fly, with the reason.
    pub(crate) fn check(&self, vehicle: &impl Manoeuvres) -> Result<(), (Stage, ControlFault)> {
        // The last item is the landing.
        let last = self.mission.items().len().saturating_sub(1);
        let way_back = self.turn_back(last, self.place_after(last));
        self.all_from(self.first())
            .chain(self.all_from(way_back))
            .try_for_each(|stage| vehicle.check(&stage.manoeuvre).map_err(|fault| (stage, fault)))
    }

    /// `stage`, and all that come after it. A hold goes on for ever.
    fn all_from(&self, stage: Stage) -> impl Iterator<Item = Stage> {
        iter::successors(Some(stage), |stage| self.next(stage))
    }

    /// Begins an item of the mission at the place that the vehicle has reached with the one before.
    fn begin_item(&self, item: usize) -> Stage {
        let before = item.saturating_sub(1);
        let here = self.place_after(before);
        let (mode, manoeuvre) = match self.mission.items().get(before) {
            Some(MissionItem::TakeOff { .. }) => (Mode::TakeOff, Manoeuvre::Wait),
            Some(MissionItem::Waypoint { .. }) => {
                let to = self.place_after(item);
                (Mode::Mission, Manoeuvre::Line { from: here, to })
            }
            Some(MissionItem::Loiter { duration, radius }) => {
                let loiter = Manoeuvre::Loiter {
                    center: here,
                    radius: Some(*radius),
                    duration: Some(*duration),
                };
                (Mode::Mission, loiter)
            }
            Some(MissionItem::Return) => return self.turn_back(before, here),
            Some(MissionItem::Land) | None => return self.land(before, here),
        };
        Stage { mode, item, manoeuvre }
    }

    /// Flies back along the last line that led to a waypoint, among those up to `item`. If there is none, the vehicle
    /// is at the start, and lands.
    fn fly_back(&self, item: usize) -> Stage {
        let mut places = self.places_back_from(item);
        let (Some((item, from)), Some((_, to))) = (places.next(), places.next()) else {
            return self.land(1, self.place_after(0));
        };
        let raised = |place: PathPoint| PathPoint {
            height: place.height.max(self.return_height),
            ..place
        };
        Stage {
            mode: Mode::Return,
            item,
            manoeuvre: Manoeuvre::Line {
                from: raised(from),
                to: raised(to),
            },
        }
    }

    fn has_way_back(&self, item: usize) -> bool {
        self.places_back_from(item).nth(1).is_some()
    }

    /// Where the vehicle is after `item`. After none, that is the start.
    fn place_after(&self, item: usize) -> PathPoint {
        let last = self.places_back_from(item).next();
        last.map_or_else(|| PathPoint::start(self.start), |(_, place)| place)
    }

    /// The places that the items up to `item` lead to, each with the number of its item. The last one comes first, and
    /// then they go back to the one above the start.
    fn places_back_from(&self, item: usize) -> impl Iterator<Item = (usize, PathPoint)> {
        let items = self.mission.items().iter().enumerate().take(item).rev();
        items.filter_map(|(index, item)| Some((index.saturating_add(1), item.place(self.start)?)))
    }
}

#[cfg(test)]
mod tests {
    use super::{Route, Stage};
    use crate::testing::{demo_mission, meters, seconds, waypoint};
    use crate::{Manoeuvre, Mission, MissionItem, PathPoint};
    use std::string::String;
    use std::vec::Vec;
    use std::{format, vec};

    /// The start is 200 m above the ellipsoid, and a return is at least 80 m above the start.
    fn route(items: &[MissionItem]) -> Route {
        Route::new(&Mission::new(items).unwrap(), meters(200.0), meters(80.0))
    }

    fn point(north: f64, east: f64, height: f64) -> PathPoint {
        PathPoint {
            north: meters(north),
            east: meters(east),
            height: meters(height),
        }
    }

    /// Up to B, and down to C, where the vehicle lands.
    fn three_waypoints() -> [MissionItem; 6] {
        let loiter = MissionItem::Loiter {
            duration: seconds(5.0),
            radius: meters(50.0),
        };
        [
            MissionItem::TakeOff { height: meters(60.0) },
            waypoint(100.0, 0.0, 70.0),
            waypoint(200.0, 0.0, 120.0),
            loiter,
            waypoint(200.0, 300.0, 50.0),
            MissionItem::Land,
        ]
    }

    fn in_words(stage: &Stage) -> String {
        let place = |point: PathPoint| format!("({}, {}, {})", point.north.value, point.east.value, point.height.value);
        let manoeuvre = match stage.manoeuvre {
            Manoeuvre::Wait => "wait".into(),
            Manoeuvre::TakeOff { to } => format!("take off to {}", place(to)),
            Manoeuvre::Line { from, to } => format!("line {} to {}", place(from), place(to)),
            Manoeuvre::Loiter {
                center,
                radius: Some(radius),
                duration: Some(duration),
            } => format!("{} s at {}, radius {}", duration.value, place(center), radius.value),
            Manoeuvre::Loiter { center, .. } => format!("stay at {}", place(center)),
            Manoeuvre::Climb { to } => format!("climb to {}", place(to)),
            Manoeuvre::Land { place: ground } => format!("land at {}", place(ground)),
            Manoeuvre::Descend => "descend".into(),
        };
        format!("{:?} {}: {manoeuvre}", stage.mode, stage.item)
    }

    /// `stage` and all that come after it, each in words.
    fn all_from(route: &Route, stage: Stage) -> Vec<String> {
        route.all_from(stage).map(|stage| in_words(&stage)).collect()
    }

    #[test]
    fn the_demo_mission_goes_there_and_back() {
        let route = route(&demo_mission());
        assert_eq!(
            all_from(&route, route.first()),
            [
                "TakeOff 1: wait",
                "TakeOff 1: take off to (0, 0, 260)",
                "Mission 2: line (0, 0, 260) to (800, 300, 300)",
                "Mission 3: 60 s at (800, 300, 300), radius 120",
                "Return 2: line (800, 300, 300) to (0, 0, 280)",
                "Land 1: land at (0, 0, 200)",
            ]
        );
    }

    #[test]
    fn without_a_return_the_vehicle_lands_at_the_last_place() {
        let route = route(&three_waypoints());
        assert_eq!(
            all_from(&route, route.first()),
            [
                "TakeOff 1: wait",
                "TakeOff 1: take off to (0, 0, 260)",
                "Mission 2: line (0, 0, 260) to (100, 0, 270)",
                "Mission 3: line (100, 0, 270) to (200, 0, 320)",
                "Mission 4: 5 s at (200, 0, 320), radius 50",
                "Mission 5: line (200, 0, 320) to (200, 300, 250)",
                "Land 5: land at (200, 300, 200)",
            ]
        );
    }

    #[test]
    fn a_return_flies_back_from_any_item() {
        let route = route(&three_waypoints());
        let (land, first, second, third) = (
            "Land 1: land at (0, 0, 200)",
            "Return 2: line (100, 0, 280) to (0, 0, 280)",
            "Return 3: line (200, 0, 320) to (100, 0, 280)",
            "Return 5: line (200, 300, 280) to (200, 0, 320)",
        );
        let cases = [
            // Before the first waypoint, there is no way back to fly.
            (1, point(0.0, 0.0, 215.0), vec![land]),
            // In the middle of each leg, high enough and not.
            (2, point(50.0, 0.0, 290.0), vec![first, land]),
            (
                2,
                point(50.0, 1.0, 265.0),
                vec!["Return 2: climb to (50, 1, 280)", first, land],
            ),
            (3, point(150.0, 0.0, 295.0), vec![second, first, land]),
            // In the loiter, 50 m off its centre.
            (4, point(150.0, 0.0, 320.0), vec![second, first, land]),
            (
                5,
                point(200.0, 290.0, 252.0),
                vec!["Return 5: climb to (200, 290, 280)", third, second, first, land],
            ),
        ];
        for (item, here, expected) in cases {
            let stage = route.turn_back(item, here);
            assert_eq!(all_from(&route, stage), expected, "from item {item}");
        }
    }

    #[test]
    fn the_way_back_that_a_mission_asks_for_begins_with_a_climb_if_it_is_low() {
        let route = route(&[
            MissionItem::TakeOff { height: meters(10.0) },
            waypoint(100.0, 0.0, 20.0),
            MissionItem::Return,
            MissionItem::Land,
        ]);
        assert_eq!(
            all_from(&route, route.first())[3..],
            [
                "Return 2: climb to (100, 0, 280)",
                "Return 2: line (100, 0, 280) to (0, 0, 280)",
                "Land 1: land at (0, 0, 200)",
            ]
        );
    }

    #[test]
    fn after_a_descent_the_vehicle_climbs_to_where_it_goes_on() {
        let route = route(&three_waypoints());
        let to_the_second = route.begin_item(3);
        let climb = |height| {
            route
                .climb_back(&to_the_second, point(150.0, 5.0, height))
                .map(|stage| in_words(&stage))
        };
        assert_eq!(climb(220.0).unwrap(), "Mission 3: climb to (150, 5, 320)");
        assert_eq!(climb(320.0), None);
        // A landing begins anew, from the height of a return.
        let landing = route.land(3, point(150.0, 5.0, 220.0));
        let climb = route.climb_back(&landing, point(150.0, 5.0, 220.0)).unwrap();
        assert_eq!(in_words(&climb), "Land 3: climb to (150, 5, 280)");
    }

    #[test]
    fn a_hold_has_no_end_and_a_landing_ends_the_flight() {
        let route = route(&three_waypoints());
        let here = point(150.0, 5.0, 295.0);
        let hold = Route::hold(3, here);
        assert_eq!(in_words(&hold), "Hold 3: stay at (150, 5, 295)");
        assert_eq!(route.next(&hold), Some(hold));
        assert_eq!(all_from(&route, route.land(3, here)), ["Land 3: land at (150, 5, 200)"]);
    }
}
