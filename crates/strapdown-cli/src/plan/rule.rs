//! The one rule for what a vehicle can fly.

use strapdown::uom::si::f64::{Length, Ratio, Time};
use strapdown::uom::si::{ratio, time};
use strapdown_autopilot::{Geofence, PathPoint};

use super::error::PlaceProblem;
use super::ground::GroundMap;
use super::{RouteRequest, way_between};
use crate::fly::Abilities;

/// Behind a corner, the vehicle flies straight on for so many seconds, until it has the bank or the tilt to turn.
const TURN_DELAY: f64 = 1.5;
/// A leg is at least so many times as long as the vehicle swings out behind the corner at its beginning.
const LEG_PER_SWING: f64 = 2.0;

/// Says whether a vehicle can fly along a straight leg. The search asks it for each of its steps, and again for each leg
/// that leaves out some of them.
///
/// A leg can be flown if
///
/// 1. it stays far enough from the border of every fence, on the right side of it;
/// 2. it stays high enough above the ground;
/// 3. it isn't too steep, whichever way it is flown;
/// 4. it is long enough for the vehicle to be back on it before the next corner.
///
/// **Behind a corner, a vehicle swings out**, because it begins to turn when it has passed the end of a leg. If it has to
/// turn round, it ends up two turn radii beside the new leg. The wind from behind makes the turn wider. So for the first
/// two points, the vehicle can be anywhere within this swing of its leg, and there it still needs the clearance.
///
/// The simulated x500 and Aerosonde flew zigzags of random corners by this rule, with all four path laws and in a wind of a
/// quarter of the Aerosonde's airspeed. They got away from their legs by up to 0.95 of the swing, also if each leg was only
/// 1.5 times as long as that.
#[derive(Debug, Clone)]
pub(super) struct FlightRule {
    fences: Vec<Geofence>,
    /// The highest ground within `room` of each place, and of all others on the same piece of a leg.
    ground: GroundMap,
    /// A leg is looked at in pieces that are no longer than this.
    piece: Length,
    /// How far a leg has to stay from a fence: the swing and the clearance.
    room: Length,
    clearance: Length,
    shortest_leg: Length,
    steepest_slope: Ratio,
}

/// The part of the steepest slope that a route uses. The rest is for heights that are rounded to a millimetre when they
/// are written to a file: a leg must not be too steep because of that.
const PART_OF_SLOPE: f64 = 0.999;

impl FlightRule {
    pub(super) fn new(request: &RouteRequest, abilities: &Abilities) -> Self {
        let ground_speed = abilities.fastest_ground_speed;
        let turn_radius = ground_speed / abilities.course_rate;
        let swing = 2.0 * turn_radius + ground_speed * Time::new::<time::second>(TURN_DELAY);
        let room = swing + request.clearance;
        let piece = request.ground.spacing();
        Self {
            fences: request.fences.clone(),
            ground: request.ground.highest_within(room + piece / 2.0),
            piece,
            room,
            clearance: request.clearance,
            shortest_leg: LEG_PER_SWING * swing,
            steepest_slope: PART_OF_SLOPE * abilities.climb_rate / ground_speed,
        }
    }

    pub(super) fn fences(&self) -> &[Geofence] {
        &self.fences
    }

    pub(super) const fn piece(&self) -> Length {
        self.piece
    }

    pub(super) const fn shortest_leg(&self) -> Length {
        self.shortest_leg
    }

    /// The most height for each metre of way.
    pub(super) const fn steepest_slope(&self) -> Ratio {
        self.steepest_slope
    }

    /// Whether the vehicle can fly from one place straight to the other, as a leg of a longer route. It can then also fly
    /// back.
    pub(super) fn can_fly(&self, from: PathPoint, to: PathPoint) -> bool {
        way_between(from, to) >= self.shortest_leg && self.can_fly_alone(from, to)
    }

    /// The same for a route of only this leg. It has no corners, so it can be as short as it likes.
    pub(super) fn can_fly_alone(&self, from: PathPoint, to: PathPoint) -> bool {
        let climb = (to.height - from.height).abs();
        climb <= self.steepest_slope * way_between(from, to) && self.check_room(from, to).is_ok()
    }

    /// Checks that the vehicle has enough room on all of a leg, and says what is wrong if it doesn't. The start or the goal
    /// of a route is a leg of no length.
    pub(super) fn check_room(&self, from: PathPoint, to: PathPoint) -> Result<(), PlaceProblem> {
        self.check_ground(from, to)?;
        let mut fences = (1..).zip(&self.fences);
        fences.try_for_each(|(number, fence)| self.check_fence(number, fence, from, to))
    }

    /// Checks each piece of the leg against the highest ground that the vehicle could be over while it is on that piece.
    fn check_ground(&self, from: PathPoint, to: PathPoint) -> Result<(), PlaceProblem> {
        let pieces = (way_between(from, to) / self.piece).get::<ratio::ratio>();
        let pieces = pieces.ceil().max(1.0);
        let mut numbers = (0..).map(f64::from).take_while(|number| *number < pieces);
        numbers.try_for_each(|number| {
            let [begin, middle, end] = [0.0, 0.5, 1.0].map(|part| point_between(from, to, (number + part) / pieces));
            self.check_height(begin.height.min(end.height), middle)
        })
    }

    /// Checks the lowest `height` on a piece of a leg with this `middle`.
    fn check_height(&self, height: Length, middle: PathPoint) -> Result<(), PlaceProblem> {
        let ground = self.ground.height_at(middle.into()).ok_or_else(|| {
            // The map takes the ground up to half a piece and a cell further away.
            let distance = self.room + 1.5 * self.piece;
            PlaceProblem::NearTheEdge { distance }
        })?;
        let least_height = ground + self.clearance;
        if height >= least_height {
            Ok(())
        } else {
            Err(PlaceProblem::TooLow { height, least_height })
        }
    }

    fn check_fence(&self, number: usize, fence: &Geofence, from: PathPoint, to: PathPoint) -> Result<(), PlaceProblem> {
        // If the leg doesn't touch the border, all of it is on the same side.
        if !fence.allows(from.into()) {
            return Err(PlaceProblem::Forbidden { fence: number });
        }
        let distance = fence.distance_from_border(from.into(), to.into());
        if distance >= self.room {
            Ok(())
        } else {
            Err(PlaceProblem::NearFence {
                fence: number,
                distance,
                room: self.room,
                clearance: self.clearance,
            })
        }
    }

    /// Checks that the vehicle can fly anywhere within `radius` of `place`, at its height. It needs its `room` beyond
    /// that. `ground` is the one of the request.
    pub(super) fn check_around(
        &self,
        place: PathPoint,
        radius: Length,
        ground: &GroundMap,
    ) -> Result<(), PlaceProblem> {
        let wider = Self {
            fences: self.fences.clone(),
            room: self.room + radius,
            ground: ground.highest_within(self.room + radius + self.piece / 2.0),
            ..*self
        };
        wider.check_room(place, place)
    }

    /// The same rule for a world without one of the fences, which are counted from 1.
    pub(super) fn without_fence(&self, number: usize) -> Self {
        let others = (1..).zip(&self.fences).filter(|(other, _)| *other != number);
        Self {
            fences: others.map(|(_, fence)| *fence).collect(),
            ..self.clone()
        }
    }
}

/// The place on a straight leg after such a `part` of it.
fn point_between(from: PathPoint, to: PathPoint, part: f64) -> PathPoint {
    let between = |from: Length, to: Length| from + part * (to - from);
    PathPoint {
        north: between(from.north, to.north),
        east: between(from.east, to.east),
        height: between(from.height, to.height),
    }
}
