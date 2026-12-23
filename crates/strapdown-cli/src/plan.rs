//! Plans a route around forbidden areas and hills that a vehicle can really follow.
//!
//! [`plan_route`] takes a [`RouteRequest`]: where the start and the goal are, how high the [ground](GroundMap) is, the
//! [fences](Geofence), and which vehicle flies, how fast, and in how much wind. The route is a list of places, with a
//! straight leg from each to the next. An autopilot can follow these legs as they are.
//!
//! [`plan_mission`] makes a whole mission of it: a take-off, the route, a loiter at the goal and the way back. This is what
//! `strapdown plan` does with a [`RouteConfig`](crate::config::RouteConfig).
//!
//! **One rule says what the vehicle can fly**, in `plan/rule.rs`. Each step of the search is a leg by this rule, and so is
//! each leg of the route.
//!
//! 1. If the vehicle can fly straight from the start to the goal, that is the route.
//! 2. Otherwise an A* search goes from the start to the goal in steps over the places of a grid, as `plan/search.rs` says.
//!    It finds the steps with the least way and climb.
//! 3. Then each place is left out that the vehicle can fly past.
//! 4. If there is no way, more searches say what is in the way: first one high above the hills, and then one without each
//!    fence.
//!
//! The same request gives the same route, bit for bit.

mod error;
mod ground;
mod mission;
mod rule;
mod search;

use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::uom::si::length::meter;
use strapdown_autopilot::{Geofence, PathPoint};

use crate::config::VehicleKind;
use crate::fly::Abilities;

pub use error::{Obstacle, PlaceProblem, RouteEnd, RouteError};
pub use ground::{GroundError, GroundMap, Hill};
pub use mission::{PlanError, plan_mission, write_mission};

use rule::FlightRule;
use search::Search;

/// What a route is planned for. All places are on one tangent plane, and all heights are above the ellipsoid.
#[derive(Debug, Clone)]
pub struct RouteRequest {
    /// The vehicle that will fly the route.
    pub vehicle: VehicleKind,
    /// How fast it will fly: through the air for a fixed-wing aircraft, and over the ground for a multirotor.
    pub speed: Velocity,
    /// The most wind to expect, from anywhere.
    pub wind_speed: Velocity,
    /// Where the ground is.
    pub ground: GroundMap,
    /// Where the vehicle may be.
    pub fences: Vec<Geofence>,
    /// Where the route begins.
    pub start: PathPoint,
    /// Where it ends.
    pub goal: PathPoint,
    /// How close the vehicle may come to the ground and to the border of a fence. This has to cover the errors of its
    /// navigation, and what it is off its height. How far it swings out behind a corner comes on top.
    pub clearance: Length,
    /// The radius of the circle that the vehicle flies round the goal at the end. It is zero if it flies none.
    pub loiter_radius: Length,
    /// How far from the start the vehicle comes down to the ground, or takes off. The fences have to leave it the room to
    /// turn beyond that, and the ground has to be level. It is zero for a route that begins and ends in the air.
    pub landing_area: Length,
}

/// Plans a route from the start to the goal of `request`. It begins with the one and ends with the other.
///
/// Every leg can be flown both ways, so a vehicle can also return along the route.
///
/// # Errors
///
/// Returns a [`RouteError`] that says why there is no route: a number of the request that can't be, a speed or a height that
/// isn't for the vehicle, what is wrong with the start or the goal, or what is in the way.
///
/// # Examples
///
/// Past an area that is forbidden, and over flat ground:
///
/// ```
/// use strapdown_autopilot::strapdown::uom::si::f64::{Length, Velocity};
/// use strapdown_autopilot::strapdown::uom::si::{length, velocity};
/// use strapdown_autopilot::{Geofence, PathPoint, Place};
/// use strapdown_cli::config::VehicleKind;
/// use strapdown_cli::plan::{GroundMap, RouteRequest, plan_route};
///
/// let meters = Length::new::<length::meter>;
/// let place = |north, east| Place { north: meters(north), east: meters(east) };
/// let point = |north, east, height| PathPoint { north: meters(north), east: meters(east), height: meters(height) };
/// let forbidden = [place(400.0, -300.0), place(600.0, -300.0), place(600.0, 100.0), place(400.0, 100.0)];
///
/// let route = plan_route(&RouteRequest {
///     vehicle: VehicleKind::Multirotor,
///     speed: Velocity::new::<velocity::meter_per_second>(8.0),
///     wind_speed: Velocity::new::<velocity::meter_per_second>(4.0),
///     ground: GroundMap::with_hills(place(-500.0, -1_000.0), place(1_500.0, 1_000.0), meters(0.0), &[])?,
///     fences: vec![Geofence::keep_out(&forbidden)?],
///     start: point(0.0, 0.0, 50.0),
///     goal: point(1_000.0, 0.0, 60.0),
///     clearance: meters(20.0),
///     loiter_radius: meters(0.0),
///     landing_area: meters(0.0),
/// })?;
///
/// assert!(route.len() > 2);
/// assert_eq!(route.last(), Some(&point(1_000.0, 0.0, 60.0)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn plan_route(request: &RouteRequest) -> Result<Vec<PathPoint>, RouteError> {
    check_numbers(request)?;
    let highest = highest_need(request);
    let rule = FlightRule::new(request, &abilities_at(request, highest)?);
    let ends = [request.start, request.goal];
    check_end(request, &rule, RouteEnd::Start, request.start)?;
    check_end(request, &rule, RouteEnd::Goal, request.goal)?;
    check_loiter(request, &rule)?;
    check_landing_area(request, &rule)?;
    if way_between(request.start, request.goal) == Length::default() {
        return Err(RouteError::NoLength);
    }
    let route = Search::new(&rule, ends, highest).route();
    route.ok_or_else(|| RouteError::NoWay {
        obstacle: obstacle(&rule, ends, highest),
    })
}

/// Checks the numbers of `request` that the vehicle has no say in.
fn check_numbers(request: &RouteRequest) -> Result<(), RouteError> {
    let is_positive = |number: f64| number > 0.0 && number.is_finite();
    if !is_positive(request.speed.value) {
        return Err(RouteError::BadNumber("the speed has to be a finite number above zero"));
    }
    if !(request.wind_speed.value == 0.0 || is_positive(request.wind_speed.value)) {
        return Err(RouteError::BadNumber(
            "the wind speed has to be zero or a finite number above it",
        ));
    }
    let is_zero_or_more = |way: Length| way.is_finite() && way >= Length::default();
    if !(is_zero_or_more(request.loiter_radius) && is_zero_or_more(request.landing_area)) {
        return Err(RouteError::BadNumber(
            "the loiter's radius and the landing area have to be zero or finite numbers above it",
        ));
    }
    if !is_positive(request.clearance.value) {
        return Err(RouteError::BadNumber(
            "the clearance has to be a finite number above zero",
        ));
    }
    Ok(())
}

/// Checks that the route can begin or end at `place`.
fn check_end(request: &RouteRequest, rule: &FlightRule, end: RouteEnd, place: PathPoint) -> Result<(), RouteError> {
    let is_on_the_map = request.ground.height_at(place.into()).is_some();
    let checked = if is_on_the_map {
        rule.check_room(place, place)
    } else {
        Err(PlaceProblem::OffTheMap)
    };
    checked.map_err(|problem| RouteError::BadPlace { end, problem })
}

/// Checks that the vehicle can circle round the goal.
fn check_loiter(request: &RouteRequest, rule: &FlightRule) -> Result<(), RouteError> {
    let end = RouteEnd::Loiter;
    rule.check_around(request.goal, request.loiter_radius, &request.ground)
        .map_err(|problem| RouteError::BadPlace { end, problem })
}

/// Checks that the vehicle has the room and the level ground that it needs to take off and to land.
fn check_landing_area(request: &RouteRequest, rule: &FlightRule) -> Result<(), RouteError> {
    let RouteRequest {
        start,
        landing_area,
        ground,
        ..
    } = request;
    let end = RouteEnd::LandingArea;
    if *landing_area == Length::default() {
        return Ok(());
    }
    rule.check_around(*start, *landing_area, ground)
        .map_err(|problem| RouteError::BadPlace { end, problem })?;
    let highest = ground.highest_within(*landing_area).height_at((*start).into());
    let rise = highest
        .zip(ground.height_at((*start).into()))
        .map(|(highest, here)| highest - here);
    match rise {
        Some(rise) if rise > Length::default() => Err(RouteError::BadPlace {
            end,
            problem: PlaceProblem::Hilly {
                distance: *landing_area,
                rise,
            },
        }),
        _ => Ok(()),
    }
}

/// What is in the way if there is no route between the `ends`. It looks for one at the `highest` height, where the vehicle
/// needs no climb and no hill is in the way.
fn obstacle(rule: &FlightRule, ends: [PathPoint; 2], highest: Length) -> Obstacle {
    let ends = ends.map(|end| PathPoint { height: highest, ..end });
    let has_a_way = |rule: &FlightRule| Search::new(rule, ends, highest).route().is_some();
    if has_a_way(rule) {
        return Obstacle::Climb;
    }
    let mut numbers = 1..=rule.fences().len();
    let in_the_way = numbers.find(|number| has_a_way(&rule.without_fence(*number)));
    in_the_way.map_or(Obstacle::Several, |number| Obstacle::Fence { number })
}

/// The greatest height that a route can need: that of its ends, or one from which the vehicle can fly over everything.
fn highest_need(request: &RouteRequest) -> Length {
    let RouteRequest {
        ground,
        start,
        goal,
        clearance,
        ..
    } = request;
    let above_the_ground = ground.highest().map(|height| height + *clearance);
    [Some(goal.height), above_the_ground]
        .into_iter()
        .flatten()
        .fold(start.height, Length::max)
}

/// What the vehicle can do at this `height`. It climbs, descends and turns no worse further down, where the air is thicker.
fn abilities_at(request: &RouteRequest, height: Length) -> Result<Abilities, RouteError> {
    let RouteRequest {
        vehicle,
        speed,
        wind_speed,
        ..
    } = *request;
    let abilities =
        Abilities::new(vehicle, speed, height, wind_speed).map_err(|fault| RouteError::Height { height, fault })?;
    if abilities.speeds.contains(&speed) {
        Ok(abilities)
    } else {
        Err(RouteError::Speed {
            speed,
            height,
            wind_speed,
            possible: abilities.speeds,
        })
    }
}

/// The way over the ground from one place to another.
fn way_between(from: PathPoint, to: PathPoint) -> Length {
    length_of(to.north - from.north, to.east - from.east)
}

/// The length of a way that goes so far to the north and to the east. `libm` gives the same number on every platform.
fn length_of(north: Length, east: Length) -> Length {
    Length::new::<meter>(libm::hypot(north.get::<meter>(), east.get::<meter>()))
}
