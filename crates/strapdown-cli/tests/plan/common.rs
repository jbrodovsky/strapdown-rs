//! A map that a test can write down in metres, and the request that it makes.

use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::uom::si::{length, velocity};
use strapdown_autopilot::{Geofence, PathPoint, Place};
use strapdown_cli::config::VehicleKind;
use strapdown_cli::plan::{GroundMap, Hill, RouteError, RouteRequest, plan_route};

pub(crate) fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// A place in metres to the north and to the east.
pub(crate) fn place([north, east]: [f64; 2]) -> Place {
    Place {
        north: meters(north),
        east: meters(east),
    }
}

/// A fence, with its corners in metres to the north and to the east.
#[derive(Clone, Debug)]
pub(crate) struct Fence {
    pub(crate) is_keep_in: bool,
    pub(crate) corners: Vec<[f64; 2]>,
}

impl Fence {
    pub(crate) fn keep_in(corners: &[[f64; 2]]) -> Self {
        Self {
            is_keep_in: true,
            corners: corners.to_vec(),
        }
    }

    pub(crate) fn keep_out(corners: &[[f64; 2]]) -> Self {
        Self {
            is_keep_in: false,
            corners: corners.to_vec(),
        }
    }
}

/// The corners of a rectangle, from one corner to the opposite one.
pub(crate) const fn rectangle([south, west]: [f64; 2], [north, east]: [f64; 2]) -> [[f64; 2]; 4] {
    [[south, west], [north, west], [north, east], [south, east]]
}

/// A hill, in metres.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mound {
    pub(crate) top: [f64; 2],
    pub(crate) height: f64,
    pub(crate) width: f64,
}

/// A square of flat ground at height zero, with hills and fences on it, and a vehicle that has to cross it. Everything is in
/// metres and m/s. The start and the goal have a height too.
#[derive(Clone, Debug)]
pub(crate) struct Map {
    pub(crate) vehicle: VehicleKind,
    pub(crate) speed: f64,
    pub(crate) wind: f64,
    /// From its south-western corner to its north-eastern one.
    pub(crate) corners: [[f64; 2]; 2],
    pub(crate) hills: Vec<Mound>,
    pub(crate) fences: Vec<Fence>,
    pub(crate) start: [f64; 3],
    pub(crate) goal: [f64; 3],
    pub(crate) clearance: f64,
    pub(crate) loiter_radius: f64,
    pub(crate) landing_area: f64,
}

impl Map {
    /// An empty map of 5 km by 5 km with a way of 4 km to the north through the middle of it, at a height of 100 m. The
    /// x500 flies at 10 m/s and the Aerosonde at 25 m/s, and the wind has a quarter of the aircraft's speed.
    pub(crate) fn empty(vehicle: VehicleKind) -> Self {
        Self {
            vehicle,
            speed: match vehicle {
                VehicleKind::Multirotor => 10.0,
                VehicleKind::FixedWing => 25.0,
            },
            wind: 6.25,
            corners: [[-500.0, -2_500.0], [4_500.0, 2_500.0]],
            hills: Vec::new(),
            fences: Vec::new(),
            start: [0.0, 0.0, 100.0],
            goal: [4_000.0, 0.0, 100.0],
            clearance: 20.0,
            loiter_radius: 0.0,
            landing_area: 0.0,
        }
    }

    pub(crate) fn request(&self) -> RouteRequest {
        let [south_west, north_east] = self.corners.map(place);
        let hill = |mound: &Mound| Hill {
            top: place(mound.top),
            height: meters(mound.height),
            width: meters(mound.width),
        };
        let hills: Vec<_> = self.hills.iter().map(hill).collect();
        let fence = |fence: &Fence| {
            let corners: Vec<_> = fence.corners.iter().copied().map(place).collect();
            let made = if fence.is_keep_in {
                Geofence::keep_in(&corners)
            } else {
                Geofence::keep_out(&corners)
            };
            made.unwrap()
        };
        let point = |[north, east, height]: [f64; 3]| PathPoint {
            north: meters(north),
            east: meters(east),
            height: meters(height),
        };
        RouteRequest {
            vehicle: self.vehicle,
            speed: Velocity::new::<velocity::meter_per_second>(self.speed),
            wind_speed: Velocity::new::<velocity::meter_per_second>(self.wind),
            ground: GroundMap::with_hills(south_west, north_east, meters(0.0), &hills).unwrap(),
            fences: self.fences.iter().map(fence).collect(),
            start: point(self.start),
            goal: point(self.goal),
            clearance: meters(self.clearance),
            loiter_radius: meters(self.loiter_radius),
            landing_area: meters(self.landing_area),
        }
    }

    /// The places of the route in metres, from the start to the goal.
    pub(crate) fn plan(&self) -> Result<Vec<[f64; 3]>, RouteError> {
        let numbers = |point: &PathPoint| [point.north, point.east, point.height].map(|way| way.get::<length::meter>());
        plan_route(&self.request()).map(|route| route.iter().map(numbers).collect())
    }
}

/// How far it is from one place to another over the ground, in metres.
pub(crate) fn distance(from: &[f64], to: &[f64]) -> f64 {
    (to[0] - from[0]).hypot(to[1] - from[1])
}

/// The length of a route over the ground, in metres.
pub(crate) fn length(route: &[[f64; 3]]) -> f64 {
    route.windows(2).map(|leg| distance(&leg[0], &leg[1])).sum()
}
