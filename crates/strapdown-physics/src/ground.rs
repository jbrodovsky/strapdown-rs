//! Flat ground that a vehicle can stand on, land on and slide over.
//!
//! The ground is a [`Ground`]: how high it is, and how much friction it has. A vehicle touches it with a few
//! [`ContactPoint`]s, such as its feet, which its [`Airframe`](crate::Airframe) names. Only these points touch.
//! Everything between them goes through the ground.
//!
//! # Equations
//!
//! Each point is on two springs with dampers. One pushes it up, out of the ground. The other pulls it along the
//! ground, back to the place where it holds on. For a point that is `d` below the ground and `s` away from that place,
//! and that moves down at `w` and along the ground at `v`:
//!
//! ```text
//! push = stiffness d + damping w           straight up, and never less than zero
//! grip = -(stiffness s + damping v)        along the ground, and never more than friction * push
//! ```
//!
//! Up is square to the ellipsoid. A point that isn't below the ground has neither force.
//!
//! # Where a point holds on
//!
//! A point holds on where it touched down. If the spring along the ground would then have to pull with more than the
//! friction, the point slides, and drags that place along behind it. So a vehicle that is pushed a little gives by a
//! few millimetres and stays there, for as long as it takes. If the grip only grew with the speed, it would creep.
//!
//! The places change between the [steps](crate::FlightDynamics::step) of the motion, and stay where they are during
//! one. A step looks at the forces four times, twice of them at guesses of where the vehicle will be. A guess must not
//! drag anything along. A step that fails also has nothing to undo then.
//!
//! # What to expect of it
//!
//! - **A vehicle that starts below the ground** starts with its springs pressed together, and they throw it out. It
//!   can fly up many times as high as it was deep. So start with the points at the height of the ground, or up to
//!   what they [sink in](ContactPoint::new) below it.
//! - **A vehicle on its back** lies on whichever points are then the lowest. If it had none up there, it would hang
//!   from its feet, with the rest of it below the ground.
//! - **A hard landing breaks nothing.** The springs take any speed, and throw the vehicle back with less than a third
//!   of it. At 50 m/s, that takes them half a metre into the ground, where a real vehicle would be a wreck. Whether a
//!   landing was too hard is for the user of the simulator to say.
//!
//! # Examples
//!
//! An x500 that is dropped from 1 m, and lies still after a second:
//!
//! ```
//! use strapdown::nalgebra::SVector;
//! use strapdown::uom::si::f64::{Angle, AngularVelocity, Length};
//! use strapdown::uom::si::{angle, length, velocity};
//! use strapdown::{Geodetic, LatitudeLongitude, Micros, Rot, Vec3, earth_rate};
//! use strapdown_physics::{BodyState, Earth, Environment, FlightDynamics, Ground, Multirotor, Wind};
//!
//! let meters = Length::new::<length::meter>;
//! let below = LatitudeLongitude {
//!     latitude: Angle::new::<angle::degree>(45.0),
//!     longitude: Angle::new::<angle::degree>(10.0),
//! };
//! let place = Geodetic::new(below, meters(101.227))?;
//! let attitude = place.ned_to_ecef() * Rot::identity();
//! let start = BodyState {
//!     position: place.to_ecef(),
//!     velocity: Vec3::zeros(),
//!     attitude,
//!     rate: attitude.inverse() * earth_rate(),
//! };
//! let calm = Environment { earth: Earth::wgs84(), wind: Wind::Calm, magnetic_field: Vec3::zeros() };
//! let motors_off = [AngularVelocity::default(); 4];
//!
//! let mut x500 = FlightDynamics::new(Multirotor::x500()?, calm, start, SVector::zeros(), Micros(0))
//!     .with_ground(Ground::grass(meters(100.0)))?;
//! for _ in 0..1_500 {
//!     x500.step(&motors_off, Micros(1_000))?;
//! }
//! assert!(x500.state().velocity.norm().get::<velocity::millimeter_per_second>() < 1.0);
//! // Its feet are 227 mm below its centre of mass, and sink in by 5 mm.
//! let height = Geodetic::from_ecef(&x500.state().position)?.height();
//! assert!((height - meters(100.222)).abs() < meters(0.001));
//! # Ok::<(), strapdown::NavError>(())
//! ```

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Length, Mass, MassRate, SurfaceTension};
use strapdown::uom::si::{acceleration, mass_rate, surface_tension};
use strapdown::{AngularRate, Body, Ecef, LinearVelocity, NavError, Ned, Position, Rot, Vec3};

use crate::environment::Place;
use crate::{BodyState, Loads};

/// The most points with which a vehicle can touch the ground.
const MAX_POINTS: usize = 8;

/// Flat ground at one height.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ground {
    /// The height above the ellipsoid.
    pub height: Length,
    /// The coefficient of friction: how hard the ground can hold on to a point, over how hard it pushes it up.
    pub friction: f64,
}

impl Ground {
    /// A meadow at `height`, with a friction of 0.45.
    ///
    /// That was measured on a natural rugby pitch, with a sled on two steel tubes that weighed 3 to 55 kg: N. P.
    /// Linthorne and J. E. Cooper, "Effect of the coefficient of friction of a running surface on sprint time in a
    /// sled-towing exercise", *Sports Biomechanics* 12(2), 2013, table I.
    pub const fn grass(height: Length) -> Self {
        Self { height, friction: 0.45 }
    }
}

/// A point of a vehicle that the ground can push on. The [module](self) has the equations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactPoint {
    /// Where it is, from the centre of mass.
    pub place: Vec3<Body, Position>,
    /// The force for each metre that the ground gives. `uom` files N/m under surface tension.
    pub stiffness: SurfaceTension,
    /// The force for each m/s. The unit kg/s is N per m/s.
    pub damping: MassRate,
}

impl ContactPoint {
    /// A point at `place` that sinks in by `sink` when it carries the weight of `load`, and that bounces back from the
    /// ground with 30 % of its speed.
    ///
    /// This holds for a mass of `load` on the point alone. The spring has the stiffness `k = load g / sink`. Its
    /// damping is `sqrt(k load)`, half of what would stop the bounce altogether. Then the speed after a bounce, which
    /// ends when the ground stops pushing, is `exp(-2 pi / sqrt(27))` = 0.298 times that before.
    pub fn new(place: Vec3<Body, Position>, load: Mass, sink: Length) -> Self {
        let stiffness = load * Acceleration::new::<acceleration::standard_gravity>(1.0) / sink;
        let damping = libm::sqrt((stiffness * load).value);
        Self {
            place,
            stiffness: SurfaceTension::new::<surface_tension::newton_per_meter>(stiffness.value),
            damping: MassRate::new::<mass_rate::kilogram_per_second>(damping),
        }
    }

    fn check(&self) -> Result<(), NavError> {
        if !self.place.si().iter().all(|number| number.is_finite()) {
            return Err(NavError::NonFinite {
                what: "contact point: place",
            });
        }
        check_zero_or_more(self.stiffness.value, "contact point: stiffness")?;
        check_zero_or_more(self.damping.value, "contact point: damping")
    }
}

/// Checks that `number` is finite and not negative. An error calls it `what`.
fn check_zero_or_more(number: f64, what: &'static str) -> Result<(), NavError> {
    if !number.is_finite() {
        return Err(NavError::NonFinite { what });
    }
    if number < 0.0 {
        return Err(NavError::Invalid { what });
    }
    Ok(())
}

/// The points of a vehicle on the ground, and where each of them holds on.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Footing {
    ground: Ground,
    feet: [Option<Foot>; MAX_POINTS],
}

/// A point and its memory.
#[derive(Debug, Clone, Copy)]
struct Foot {
    point: ContactPoint,
    /// Where it holds on to the ground. `None` in the air.
    holds_at: Option<Vec3<Ecef, Position>>,
}

impl Footing {
    /// The `points` of a vehicle that has not touched `ground` yet.
    pub(crate) fn new(ground: Ground, points: impl Iterator<Item = ContactPoint>) -> Result<Self, NavError> {
        if !ground.height.value.is_finite() {
            return Err(NavError::NonFinite { what: "ground height" });
        }
        check_zero_or_more(ground.friction, "ground friction")?;

        let mut points = points.fuse();
        let feet = [(); MAX_POINTS].map(|()| points.next().map(|point| Foot { point, holds_at: None }));
        if points.next().is_some() {
            return Err(NavError::Invalid {
                what: "contact points: more than 8",
            });
        }
        feet.iter().flatten().try_for_each(|foot| foot.point.check())?;
        Ok(Self { ground, feet })
    }

    pub(crate) const fn ground(&self) -> &Ground {
        &self.ground
    }

    /// What the ground does to `body`, which is in `place`.
    pub(crate) fn loads(&self, body: &BodyState, place: &Place, earth_rate: AngularVelocity) -> Loads {
        let above = AboveGround::new(&self.ground, body, place, earth_rate);
        let mut loads = Loads {
            force: Vec3::zeros(),
            torque: Vec3::zeros(),
        };
        for foot in self.feet.iter().flatten() {
            let Some(touch) = above.touch(foot) else { continue };
            let force = above.to_ned.inverse() * Vec3::from_si(touch.force(&foot.point, self.ground.friction));
            loads.force = loads.force + force;
            loads.torque = loads.torque + foot.point.place.cross(force);
        }
        loads
    }

    /// After a step that has brought the vehicle to `body`, its points let go, take hold, or drag along the place where
    /// they hold.
    pub(crate) fn take_hold(&mut self, body: &BodyState, place: &Place, earth_rate: AngularVelocity) {
        let above = AboveGround::new(&self.ground, body, place, earth_rate);
        for foot in self.feet.iter_mut().flatten() {
            foot.holds_at = above.touch(foot).map(|touch| {
                let dragged = Vec3::<Ned, Position>::from_si(touch.dragged(&foot.point, self.ground.friction));
                foot.holds_at.unwrap_or(touch.position) + above.ned_to_ecef * dragged
            });
        }
    }
}

/// Where a body is above the ground, and how it moves over it.
struct AboveGround {
    /// Of the centre of mass.
    position: Vec3<Ecef, Position>,
    /// Of the centre of mass, in m.
    height: f64,
    to_ned: Rot<Body, Ned>,
    ned_to_ecef: Rot<Ned, Ecef>,
    velocity: Vec3<Ned, LinearVelocity>,
    /// Relative to the ground, which turns with the Earth.
    rate: Vec3<Body, AngularRate>,
}

/// A point below the ground. All vectors are along north, east and down, in SI units.
struct Touch {
    depth: f64,
    velocity: Vector3<f64>,
    /// How far it is along the ground from where it holds on.
    stretch: Vector3<f64>,
    /// Where it is.
    position: Vec3<Ecef, Position>,
}

impl AboveGround {
    fn new(ground: &Ground, body: &BodyState, place: &Place, earth_rate: AngularVelocity) -> Self {
        let ecef_to_ned = place.ned_to_ecef.inverse();
        let earth_rate = Vec3::<Ecef, AngularRate>::from_si(Vector3::new(0.0, 0.0, earth_rate.value));
        Self {
            position: body.position,
            height: (place.height - ground.height).value,
            to_ned: ecef_to_ned * body.attitude,
            ned_to_ecef: place.ned_to_ecef,
            velocity: ecef_to_ned * body.velocity,
            rate: body.rate - body.attitude.inverse() * earth_rate,
        }
    }

    /// How `foot` touches the ground, or `None` if it is in the air.
    fn touch(&self, foot: &Foot) -> Option<Touch> {
        let arm = self.to_ned * foot.point.place;
        let depth = arm.si().z - self.height;
        if depth <= 0.0 {
            return None;
        }
        let velocity = self.velocity + self.to_ned * self.rate.cross(foot.point.place);
        let position = self.position + self.ned_to_ecef * arm;
        let from_hold = foot.holds_at.map_or_else(Vec3::zeros, |held_at| position - held_at);
        let stretch = *(self.ned_to_ecef.inverse() * from_hold).si();
        Some(Touch {
            depth,
            velocity: *velocity.si(),
            stretch: Vector3::new(stretch.x, stretch.y, 0.0),
            position,
        })
    }
}

impl Touch {
    /// How hard the ground pushes the point up, in N.
    fn push(&self, point: &ContactPoint) -> f64 {
        (point.stiffness.value * self.depth + point.damping.value * self.velocity.z).max(0.0)
    }

    /// The force of the ground on the point, in N.
    fn force(&self, point: &ContactPoint, friction: f64) -> Vector3<f64> {
        let push = self.push(point);
        let along_ground = Vector3::new(self.velocity.x, self.velocity.y, 0.0);
        let hold = self.stretch * -point.stiffness.value - along_ground * point.damping.value;
        let grip = shortened(hold, friction * push);
        Vector3::new(grip.x, grip.y, -push)
    }

    /// How far the point drags along the place where it holds on, in m: as far as the spring is stretched beyond what
    /// the friction holds.
    fn dragged(&self, point: &ContactPoint, friction: f64) -> Vector3<f64> {
        let longest = friction * self.push(point) / point.stiffness.value;
        self.stretch - shortened(self.stretch, longest)
    }
}

/// `vector`, or as much of it as has the length `longest`.
fn shortened(vector: Vector3<f64>, longest: f64) -> Vector3<f64> {
    let length = vector.norm();
    if length > longest {
        vector * (longest / length)
    } else {
        vector
    }
}
