//! The legs of a flight: where each begins and ends, and whether the vehicle can fly it.

use std::f64::consts::TAU;

use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::{Angle, Length, Time, Velocity};
use strapdown::uom::si::{angle, length, velocity};
use strapdown::{LinearVelocity, Ned, Vec3};
use strapdown_autopilot::{Leg, PathFollower, PathPoint, Turn, Vehicle};

use super::error::{FlightError, Section};
use super::limits::{check_climb, check_speed};
use super::parts::AnyCourseLaw;
use super::vehicle::SimulatedVehicle;
use crate::config::{GuidanceConfig, LegConfig, OrbitDirection};

/// How many straight lines a plot has for an orbit.
const LINES_PER_ORBIT: u8 = 90;

/// One leg of a flight, and what comes before and after it.
#[derive(Clone, Debug)]
pub(super) struct PlannedLeg {
    pub(super) leg: Leg,
    pub(super) speed: Velocity,
    /// The height at the end of the last leg.
    begin_height: Length,
    /// Where the leg ends if it is flown exactly.
    end: PathPoint,
    /// Points along the leg, north and east in metres, that a plot can join with straight lines.
    pub(super) outline: Vec<Vector2<f64>>,
    /// How long the leg is over the ground, with the way from the end of the last one.
    length: Length,
}

/// The legs that `configs` ask for, one after the other from `start`. Their numbers can be used, but whether a vehicle can
/// fly them is for [`follower`] to say.
pub(super) fn plan(configs: &[LegConfig], start: PathPoint) -> Result<Vec<PlannedLeg>, FlightError> {
    if configs.is_empty() {
        return Err(Section::new("[[leg]]").refuse("there is none, and a flight needs at least one"));
    }
    let mut last_end = start;
    let mut legs = Vec::new();
    for (config, number) in configs.iter().zip(1..) {
        let leg = PlannedLeg::new(config, last_end, &Section::leg(number))?;
        last_end = leg.end;
        legs.push(leg);
    }
    Ok(legs)
}

impl PlannedLeg {
    /// The leg that `config` asks for, after one that ends at `last_end`.
    fn new(config: &LegConfig, last_end: PathPoint, section: &Section) -> Result<Self, FlightError> {
        let (LegConfig::Line {
            north_m,
            east_m,
            height_m,
            speed_m_s,
        }
        | LegConfig::Orbit {
            north_m,
            east_m,
            height_m,
            speed_m_s,
            ..
        }) = *config;
        let place = PathPoint {
            north: meters(section.finite("north_m", north_m)?),
            east: meters(section.finite("east_m", east_m)?),
            height: section.height(height_m)?,
        };
        let speed = section.more_than_zero("speed_m_s", speed_m_s)?;
        let speed = Velocity::new::<velocity::meter_per_second>(speed);
        match *config {
            LegConfig::Line { .. } => Ok(Self::line(last_end, place, speed)),
            LegConfig::Orbit {
                radius_m,
                direction,
                turns,
                ..
            } => {
                let radius = section.more_than_zero("radius_m", radius_m)?;
                let turns = section.more_than_zero("turns", turns)?;
                Self::orbit(last_end, place, radius, direction, turns, speed).map_err(|problem| section.refuse(problem))
            }
        }
    }

    fn line(begin: PathPoint, end: PathPoint, speed: Velocity) -> Self {
        Self {
            leg: Leg::Line { from: begin, to: end },
            speed,
            begin_height: begin.height,
            end,
            outline: vec![ground(&begin), ground(&end)],
            length: meters((ground(&end) - ground(&begin)).norm()),
        }
    }

    /// An orbit with a radius in metres. It begins at the point of the circle that is closest to `last_end`.
    fn orbit(
        last_end: PathPoint,
        center: PathPoint,
        radius: f64,
        direction: OrbitDirection,
        turns: f64,
        speed: Velocity,
    ) -> Result<Self, String> {
        let from_center = ground(&last_end) - ground(&center);
        let distance = from_center.norm();
        if distance < 1e-3 {
            return Err(
                "north_m, east_m: the orbit is around the end of the last leg, so no way leads onto it".to_owned(),
            );
        }
        let (direction, sign) = match direction {
            OrbitDirection::Right => (Turn::Right, 1.0),
            OrbitDirection::Left => (Turn::Left, -1.0),
        };
        let length = meters((distance - radius).abs() + turns * TAU * radius);
        if !length.is_finite() {
            return Err("radius_m, turns: the orbit is too long".to_owned());
        }
        // The place after so many turns.
        let after = |turns: f64| {
            let bearing = libm::atan2(from_center.y, from_center.x) + sign * turns * TAU;
            PathPoint {
                north: center.north + meters(radius * libm::cos(bearing)),
                east: center.east + meters(radius * libm::sin(bearing)),
                height: center.height,
            }
        };
        // The second turn is where the first one was.
        let part = turns.min(1.0) / f64::from(LINES_PER_ORBIT);
        let outline = (0..=LINES_PER_ORBIT).map(|line| ground(&after(part * f64::from(line))));
        Ok(Self {
            leg: Leg::Orbit {
                center,
                radius: meters(radius),
                direction,
                turns: Some(turns),
            },
            speed,
            begin_height: last_end.height,
            end: after(turns),
            outline: outline.collect(),
            length,
        })
    }

    /// How long the leg takes in this `wind`. An orbit counts as if the wind were always against the vehicle.
    pub(super) fn duration<V: SimulatedVehicle>(&self, control: &V::Control, wind: Vec3<Ned, LinearVelocity>) -> Time {
        let ground_speed = match &self.leg {
            Leg::Line { from, to } => {
                let way = ground(to) - ground(from);
                let course = Angle::new::<angle::radian>(libm::atan2(way.y, way.x));
                V::steady_flight(control, course, self.speed, wind).velocity.norm()
            }
            Leg::Orbit { .. } => V::least_ground_speed(self.speed, wind.norm()),
        };
        self.length / ground_speed
    }

    /// The height of its highest point, where the air is thinnest.
    fn highest(&self) -> Length {
        self.begin_height.max(self.end.height)
    }
}

/// The path follower for `legs`, with the law that `guidance` asks for.
///
/// Refuses a leg that the vehicle can't fly in this `wind`: at its speed, as tightly or as steeply.
pub(super) fn follower<V: SimulatedVehicle>(
    legs: &[PlannedLeg],
    guidance: &GuidanceConfig,
    control: &V::Control,
    wind: Vec3<Ned, LinearVelocity>,
) -> Result<PathFollower<AnyCourseLaw>, FlightError> {
    let mut fastest = Velocity::default();
    for (leg, number) in legs.iter().zip(1..) {
        check_speed::<V>(control, &Section::leg(number), leg.speed, leg.highest(), wind.norm())?;
        fastest = fastest.max(leg.speed);
    }
    let section = Section::new("[guidance]");
    let laws = V::path_laws(fastest).map_err(|fault| section.refuse(fault))?;
    let law = AnyCourseLaw::new(guidance, &laws)?;
    let follower = PathFollower::new(law);
    for (leg, number) in legs.iter().zip(1..) {
        let course_rate = control.max_course_rate(leg.speed);
        let refuse = |fault| {
            // The numbers and the speed are checked already, so only the size of the leg is left.
            let problem = match leg.leg {
                Leg::Line { .. } => format!("north_m, east_m: {fault}"),
                Leg::Orbit { .. } => {
                    let least = (leg.speed / course_rate).value;
                    format!("radius_m: {fault}: at this speed it must be {least:.1} m or more")
                }
            };
            Section::leg(number).refuse(problem)
        };
        follower
            .clone()
            .start(leg.leg, leg.speed, course_rate)
            .map_err(refuse)?;
        let climb_rate = (leg.end.height - leg.begin_height) / leg.duration::<V>(control, wind);
        check_climb::<V>(control, &Section::leg(number), climb_rate, leg.speed, leg.highest())?;
    }
    Ok(follower)
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// North and east, in metres.
fn ground(point: &PathPoint) -> Vector2<f64> {
    Vector2::new(point.north.get::<length::meter>(), point.east.get::<length::meter>())
}
