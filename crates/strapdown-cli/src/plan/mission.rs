//! A whole mission along a planned route.

use std::io::Write as _;
use std::iter;
use std::path::Path;

use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::uom::si::length::{meter, millimeter};
use strapdown::uom::si::velocity::meter_per_second;
use strapdown_autopilot::{MissionError, PathPoint, Place};

use super::{GroundError, GroundMap, Hill, RouteError, RouteRequest, abilities_at, plan_route};
use crate::config::{ConfigError, FenceError, ItemConfig, MissionConfig, RouteConfig, geofences};
use crate::files::{FileError, Unfinished, io_error};
use crate::fly::mission_style;

/// Why there is no mission.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PlanError {
    /// The route file cannot be used.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// The start, the goal or the loiter can't be a part of a mission.
    #[error("take-off, goal, loiter, return, land: {0}")]
    Mission(#[from] MissionError),
    /// A fence can't be one.
    #[error(transparent)]
    Fence(#[from] FenceError),
    /// The ground or a hill can't be.
    #[error(transparent)]
    Ground(#[from] GroundError),
    /// There is no route.
    #[error(transparent)]
    Route(#[from] RouteError),
    /// The route has so many places that it isn't a mission any more.
    #[error("the route is too long: {0}")]
    TooLong(MissionError),
    /// The mission file could not be written.
    #[error(transparent)]
    File(#[from] FileError),
}

/// Plans a mission to the goal of `config` and back: take off, fly along a route around fences and hills, loiter at the
/// goal, return the same way and land. The mission gets the fences of `config` too.
///
/// [`plan_route`] finds the route. All that depends on the vehicle, such as its speed and the area that it needs to land,
/// comes from its autopilot.
///
/// # Errors
///
/// Returns a [`PlanError`] if a number of `config` can't be used, or if there is no route.
pub fn plan_mission(config: &RouteConfig) -> Result<MissionConfig, PlanError> {
    let loiter = ItemConfig::Loiter {
        seconds: config.goal.loiter_s,
        radius_m: config.goal.loiter_radius_m,
    };
    let with_waypoints = |waypoints: Vec<ItemConfig>| {
        let take_off = ItemConfig::TakeOff {
            height_m: config.start.take_off_height_m,
        };
        let way_back = [loiter, ItemConfig::Return {}, ItemConfig::Land {}];
        MissionConfig {
            item: iter::once(take_off).chain(waypoints).chain(way_back).collect(),
            fence: config.fence.clone(),
        }
    };
    // This checks the numbers before anything is planned with them.
    let goal = ItemConfig::Waypoint {
        north_m: config.goal.north_m,
        east_m: config.goal.east_m,
        height_m: config.goal.height_m,
    };
    with_waypoints(vec![goal]).mission()?;

    let route = plan_route(&request(config)?)?;
    let start_height = meters(config.start.height_above_ellipsoid_m);
    // The first place is where the take-off ends.
    let waypoints = route.iter().skip(1).map(|place| waypoint(place, start_height));
    let mission = with_waypoints(waypoints.collect());
    mission.mission().map_err(PlanError::TooLong)?;
    Ok(mission)
}

/// Writes `mission` to a file at `path`, as TOML. An older file is replaced only once the new one is complete.
///
/// # Errors
///
/// Returns a [`PlanError::File`] if that doesn't work.
pub fn write_mission(mission: &MissionConfig, path: &Path) -> Result<(), PlanError> {
    let (unfinished, mut file) = Unfinished::create(path)?;
    write!(file, "{mission}").map_err(io_error(path))?;
    drop(file);
    unfinished.put_in_place()?;
    Ok(())
}

fn request(config: &RouteConfig) -> Result<RouteRequest, PlanError> {
    let RouteConfig { start, goal, .. } = config;
    let vehicle = config.vehicle.kind;
    let style = mission_style(vehicle);
    let start_height = meters(start.height_above_ellipsoid_m);
    let take_off_height = meters(start.take_off_height_m);
    let mut request = RouteRequest {
        vehicle,
        speed: style.speed,
        wind_speed: Velocity::new::<meter_per_second>(config.wind_m_s),
        ground: ground(config)?,
        fences: geofences(&config.fence)?,
        start: PathPoint {
            north: Length::default(),
            east: Length::default(),
            height: start_height + take_off_height,
        },
        goal: PathPoint {
            north: meters(goal.north_m),
            east: meters(goal.east_m),
            height: start_height + meters(goal.height_m),
        },
        clearance: meters(config.clearance_m),
        loiter_radius: if style.circles {
            meters(goal.loiter_radius_m)
        } else {
            Length::default()
        },
        landing_area: style.landing_area,
    };
    if style.circles {
        // It climbs straight ahead after its launch, whichever way that points.
        let abilities = abilities_at(&request, request.start.height)?;
        let climb_out = take_off_height * (abilities.fastest_ground_speed / abilities.climb_rate);
        request.landing_area = request.landing_area.max(climb_out);
    }
    Ok(request)
}

fn ground(config: &RouteConfig) -> Result<GroundMap, GroundError> {
    let ground = config.ground;
    let place = |north_m, east_m| Place {
        north: meters(north_m),
        east: meters(east_m),
    };
    let hills = config.hill.iter().map(|hill| Hill {
        top: place(hill.north_m, hill.east_m),
        height: meters(hill.height_m),
        width: meters(hill.width_m),
    });
    GroundMap::with_hills(
        place(ground.south_m, ground.west_m),
        place(ground.north_m, ground.east_m),
        meters(config.start.height_above_ellipsoid_m),
        &hills.collect::<Vec<_>>(),
    )
}

/// The item that leads to `place`, for a start at this height. Nobody needs to know it better than to a millimetre.
fn waypoint(place: &PathPoint, start_height: Length) -> ItemConfig {
    let rounded = |way: Length| way.get::<millimeter>().round() / 1e3;
    ItemConfig::Waypoint {
        north_m: rounded(place.north),
        east_m: rounded(place.east),
        height_m: rounded(place.height - start_height),
    }
}

fn meters(number: f64) -> Length {
    Length::new::<meter>(number)
}
