//! All the fences of a vehicle.

use strapdown::uom::si::f64::Length;

use crate::{Geofence, GeofenceError, Mission, MissionItem, Obstacle, Place};

/// How many [`Fences`] a vehicle can have.
pub const MOST_FENCES: usize = 8;

/// All areas that a vehicle has to stay inside of, or outside of. With none, it may fly anywhere.
///
/// **They are in metres from where the vehicle is armed,** as the places of a [`Mission`] are, and not fixed to the Earth.
/// If it is armed for another flight somewhere else, its fences are somewhere else, too. So give it new ones before that.
///
/// Give them to a [`Commander`](crate::Commander) with [`set_fences`](crate::Commander::set_fences).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Fences([Option<Geofence>; MOST_FENCES]);

impl Fences {
    /// These `fences`.
    ///
    /// # Errors
    ///
    /// Returns [`GeofenceError::TooManyFences`] if there are more than [`MOST_FENCES`].
    pub fn new(fences: &[Geofence]) -> Result<Self, GeofenceError> {
        let mut places = [None; MOST_FENCES];
        let used = places.get_mut(..fences.len()).ok_or(GeofenceError::TooManyFences)?;
        for (place, fence) in used.iter_mut().zip(fences) {
            *place = Some(*fence);
        }
        Ok(Self(places))
    }

    /// The number of the first fence that forbids `place`. The first of all is number 1.
    pub(crate) fn forbidding(&self, place: Place) -> Option<usize> {
        self.numbered()
            .find_map(|(number, fence)| (!fence.allows(place)).then_some(number))
    }

    /// Checks that no part of `mission` is forbidden. A return follows the same lines backwards.
    ///
    /// A circle of a loiter isn't checked, because not every vehicle circles. A line may come as close to a fence as it
    /// likes.
    ///
    /// # Errors
    ///
    /// Returns the first item that leads across a fence.
    pub(crate) fn check(&self, mission: &Mission) -> Result<(), Obstacle> {
        let start = Place {
            north: Length::default(),
            east: Length::default(),
        };
        if let Some(fence) = self.forbidding(start) {
            return Err(Obstacle::CrossesFence { item: 1, fence });
        }
        let mut from = start;
        for (item, content) in (1..).zip(mission.items()) {
            let MissionItem::Waypoint { north, east, .. } = *content else {
                continue;
            };
            let to = Place { north, east };
            if let Some(fence) = self.crossed_by(from, to) {
                return Err(Obstacle::CrossesFence { item, fence });
            }
            from = to;
        }
        Ok(())
    }

    /// The number of the first fence whose border is on the way between two places.
    fn crossed_by(&self, from: Place, to: Place) -> Option<usize> {
        self.numbered().find_map(|(number, fence)| {
            let is_crossed = fence.distance_from_border(from, to) <= Length::default();
            is_crossed.then_some(number)
        })
    }

    fn numbered(&self) -> impl Iterator<Item = (usize, &Geofence)> {
        (1..).zip(self.0.iter().flatten())
    }
}

#[cfg(test)]
mod tests {
    use super::{Fences, MOST_FENCES};
    use crate::testing::{demo_mission, meters};
    use crate::{Geofence, GeofenceError, Mission, Obstacle, Place};
    use std::vec;

    fn place(north: f64, east: f64) -> Place {
        Place {
            north: meters(north),
            east: meters(east),
        }
    }

    /// The corners of a square with sides of 100 m.
    fn square(north: f64, east: f64) -> [Place; 4] {
        [[-50.0, -50.0], [50.0, -50.0], [50.0, 50.0], [-50.0, 50.0]].map(|[n, e]| place(north + n, east + e))
    }

    #[test]
    fn a_place_must_be_allowed_by_all_of_them() {
        let near = Geofence::keep_out(&square(200.0, 0.0)).unwrap();
        let far = Geofence::keep_out(&square(900.0, 0.0)).unwrap();
        let fences = Fences::new(&[near, far]).unwrap();
        assert_eq!(fences.forbidding(place(0.0, 0.0)), None);
        assert_eq!(fences.forbidding(place(210.0, 10.0)), Some(1));
        assert_eq!(fences.forbidding(place(900.0, 0.0)), Some(2));
        assert_eq!(Fences::default().forbidding(place(900.0, 0.0)), None);
    }

    /// The demo mission goes to a waypoint 800 m to the north and 300 m to the east, which is its item 2.
    #[test]
    fn a_mission_may_not_lead_across_a_fence() {
        let mission = Mission::new(&demo_mission()).unwrap();
        let check = |fence: Geofence| Fences::new(&[fence]).unwrap().check(&mission);
        let crossed = |item| Err(Obstacle::CrossesFence { item, fence: 1 });
        assert_eq!(check(Geofence::keep_out(&square(400.0, 0.0)).unwrap()), Ok(()));
        // In the middle of the line, at its end and at the start.
        assert_eq!(check(Geofence::keep_out(&square(400.0, 150.0)).unwrap()), crossed(2));
        assert_eq!(check(Geofence::keep_in(&square(0.0, 0.0)).unwrap()), crossed(2));
        assert_eq!(check(Geofence::keep_out(&square(0.0, 0.0)).unwrap()), crossed(1));
    }

    #[test]
    fn there_is_room_for_eight() {
        let fence = Geofence::keep_out(&square(0.0, 0.0)).unwrap();
        assert!(Fences::new(&vec![fence; MOST_FENCES]).is_ok());
        let refused = Fences::new(&vec![fence; MOST_FENCES + 1]);
        assert_eq!(refused, Err(GeofenceError::TooManyFences));
    }
}
