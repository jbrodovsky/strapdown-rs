//! How a vehicle lies on the ground when nothing but its weight presses it down.
//!
//! No flight is simulated for this. Its height and its attitude are moved a little way to where its weight and the
//! springs of its [contact points](crate::ContactPoint) push them, again and again, until they no longer push. The x500
//! takes some 400 rounds, and the Aerosonde, which first has to tip over onto a wing, 20 000. That is less work than
//! 0.1 s of flight.

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Acceleration, Angle, Force, Length, Mass};
use strapdown::uom::si::{acceleration, angle, length};
use strapdown::{Geodetic, LatitudeLongitude, NavError, RollPitchHeading, Rot, Vec3};

use crate::ground::Footing;
use crate::{BodyState, Earth};

/// The bank to the right with which the search starts, in degrees. So a vehicle that can't stand level always leans to
/// that side, and rounding doesn't decide it.
const FIRST_BANK: f64 = 1.0;

/// The search ends when a round moves the vehicle by less than this, in m and in rad.
const SMALLEST_MOVE: f64 = 1e-12;

/// If there is still no rest after so many rounds, there is none.
const MOST_ROUNDS: usize = 1_000_000;

/// The state of a vehicle of this `mass` that lies on the points of `footing`, above the place `below` and with this
/// `heading`.
pub(crate) fn state(
    footing: &Footing,
    mass: Mass,
    earth: &Earth,
    below: LatitudeLongitude,
    heading: Angle,
) -> Result<BodyState, NavError> {
    if !heading.is_finite() {
        return Err(NavError::NonFinite { what: "heading" });
    }
    let ground_height = footing.ground().height;
    let surface = Geodetic::new(below, ground_height)?;
    let gravity = surface.ned_to_ecef().inverse() * (earth.gravity)(&surface.to_ecef());
    let weight = mass * Acceleration::new::<acceleration::meter_per_second_squared>(gravity.si().z);
    let Pose { height, roll, pitch } = Pose::find(weight, footing)?;

    let place = Geodetic::new(below, ground_height + height)?;
    let attitude = place.ned_to_ecef() * Rot::from_roll_pitch_heading(RollPitchHeading { roll, pitch, heading });
    Ok(BodyState {
        position: place.to_ecef(),
        velocity: Vec3::zeros(),
        attitude,
        rate: attitude.inverse() * earth.rate_vector(),
    })
}

/// How a vehicle lies on the ground.
struct Pose {
    /// Of the centre of mass above the ground.
    height: Length,
    roll: Angle,
    pitch: Angle,
}

impl Pose {
    /// How a vehicle of this `weight` lies on the points of `footing`.
    fn find(weight: Force, footing: &Footing) -> Result<Self, NavError> {
        let stiffness = footing.points().map(|point| point.stiffness.value).sum::<f64>();
        if stiffness <= 0.0 {
            return Err(NavError::Invalid {
                what: "contact points: none that carries the vehicle",
            });
        }
        // At least 1 mm, because this divides below.
        let farthest = footing
            .points()
            .map(|point| point.place.norm().value)
            .fold(0.001, f64::max);
        // The springs are at their stiffest if all of them are at the farthest point. Half the way that would then be
        // right is never too far, although the height and the attitude both move at once.
        let rise_per_force = 0.5 / stiffness;
        let turn_per_torque = rise_per_force / (farthest * farthest);

        let (sin, cos) = libm::sincos(FIRST_BANK.to_radians());
        // Which way is down, along the body's axes.
        let mut down = Vector3::new(0.0, sin, cos);
        let mut height = 0.0;
        for _ in 0..MOST_ROUNDS {
            let mut push = 0.0;
            let mut pushed_places = Vector3::zeros();
            for point in footing.points() {
                let place = point.place.si();
                let depth = (place.dot(&down) - height).max(0.0);
                push += point.stiffness.value * depth;
                pushed_places += place * (point.stiffness.value * depth);
            }
            let rise = (push - weight.value) * rise_per_force;
            // The pushes don't turn the vehicle if their centre is straight below the centre of mass.
            let beside = pushed_places - down * pushed_places.dot(&down);
            let turn = beside * turn_per_torque;
            height += rise;
            down = (down - turn).normalize();
            if rise.abs() < SMALLEST_MOVE && turn.norm() < SMALLEST_MOVE {
                return Ok(Self::new(height, &down));
            }
        }
        Err(NavError::Invalid {
            what: "contact points: no rest on them",
        })
    }

    /// The pose at this height, in m, in which `down` is down along the body's axes.
    fn new(height: f64, down: &Vector3<f64>) -> Self {
        Self {
            height: Length::new::<length::meter>(height),
            roll: Angle::new::<angle::radian>(libm::atan2(down.y, down.z)),
            pitch: Angle::new::<angle::radian>(-libm::asin(down.x.clamp(-1.0, 1.0))),
        }
    }
}
