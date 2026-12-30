//! Ground that a vehicle can stand on, land on and slide over. It is flat, unless somebody moves it.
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
//! Up is square to the ellipsoid, or to the [local plane](crate::Earth::local), or to a [slope](self#uneven-ground). A point that isn't below the ground has
//! neither force.
//!
//! A [wheel](ContactPoint::wheel) has no grip from here, because a tyre holds on in another way than a foot. Its airframe
//! works out what the tyre does, from how hard the ground [pushes](ContactPoint::touch). The [`Car`](crate::Car) does so.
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
//! # Uneven ground
//!
//! [`FlightDynamics::move_ground`](crate::FlightDynamics::move_ground) says how high the ground below the vehicle is, and
//! its [`Incline`]. From then on, the ground is a plane through that place. The equations above hold square to that plane
//! and along it, in place of up and level. So a vehicle leans with a slope, rolls and slides down on it, and needs a
//! push to climb.
//!
//! # What to expect of it
//!
//! - **A vehicle that starts on the ground** lies still from the first step on if
//!   [`FlightDynamics::on_ground`](crate::FlightDynamics::on_ground) puts it there.
//! - **A vehicle that starts below the ground** starts with its springs pressed together, and they throw it out. It
//!   can fly up many times as high as it was deep.
//! - **A vehicle on its back** lies on whichever points are then the lowest. If it had none up there, it would hang
//!   from its feet, with the rest of it below the ground.
//! - **A landing bounces.** The vehicle comes back up with about 30 % of the speed that it came down with if it lands
//!   level, and with up to two thirds if a single point below its centre of mass takes it all.
//! - **A hard landing breaks nothing.** The springs take any speed. At 50 m/s, the points sink half a metre into the
//!   ground, where a real vehicle would be a wreck. Whether a landing was too hard is for the user of the simulator to
//!   say.
//!
//! # Examples
//!
//! An x500 that stands on grass, takes a jump, and comes down again:
//!
//! ```
//! use strapdown::nalgebra::SVector;
//! use strapdown::uom::si::f64::{Angle, AngularVelocity, Length};
//! use strapdown::uom::si::{angle, length, velocity};
//! use strapdown::{LatitudeLongitude, Micros, Vec3};
//! use strapdown_physics::{Earth, Environment, FlightDynamics, Ground, Multirotor, Wind};
//!
//! let meters = Length::new::<length::meter>;
//! let below = LatitudeLongitude {
//!     latitude: Angle::new::<angle::degree>(45.0),
//!     longitude: Angle::new::<angle::degree>(10.0),
//! };
//! let grass = Ground::grass(meters(100.0));
//! let north = Angle::default();
//! let calm = Environment { earth: Earth::wgs84(), wind: Wind::Calm, magnetic_field: Vec3::zeros() };
//! let motors_off = SVector::zeros();
//!
//! let vehicle = Multirotor::x500()?;
//! let full_speed = [vehicle.rotors.max_speed; 4];
//! let mut x500 = FlightDynamics::on_ground(vehicle, calm, grass, below, north, motors_off, Micros(0))?;
//! assert!(x500.is_on_ground());
//! for _ in 0..200 {
//!     x500.step(&full_speed, Micros(1_000))?;
//! }
//! assert!(!x500.is_on_ground());
//! while !x500.is_on_ground() {
//!     x500.step(&[AngularVelocity::default(); 4], Micros(1_000))?;
//! }
//! if let Some(touchdown) = x500.take_touchdown() {
//!     let speed = touchdown.state.velocity.norm();
//!     assert!(speed > x500.state().velocity.norm(), "the ground already slows it down");
//! }
//! # Ok::<(), strapdown::NavError>(())
//! ```

use strapdown::nalgebra::{Quaternion, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Acceleration, Force, Length, Mass, MassRate, SurfaceTension};
use strapdown::uom::si::{acceleration, force, length, mass_rate, surface_tension};
use strapdown::{AngularRate, Body, Ecef, LinearVelocity, Micros, NavError, Ned, Position, Rot, Vec3};

use crate::environment::Place;
use crate::sensors::check_magnitudes;
use crate::{BodyState, Conditions, GroundRelative, Loads};

/// The most points with which a vehicle can touch the ground.
const MAX_POINTS: usize = 8;

/// Ground at one height, at first the same everywhere. The [module](self#uneven-ground) says how it gets uneven.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ground {
    /// The height above the ellipsoid, or above the origin of a [local plane](crate::Earth::local).
    pub height: Length,
    /// The coefficient of friction: how hard the ground can hold on to a point, over how hard it pushes it up.
    pub friction: f64,
}

/// How the ground rises: so many metres up for each metre to the north, and for each to the east.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Incline {
    /// Of 0.2, the ground is 20 cm higher one metre to the north. It is negative where the ground falls to the north.
    pub north: f64,
    /// The same to the east.
    pub east: f64,
}

impl Incline {
    /// Level ground.
    pub const LEVEL: Self = Self { north: 0.0, east: 0.0 };

    /// The rotation from axes that lean with the ground, the third of them square into it, to north, east and down. It
    /// turns about a level axis.
    fn to_level(self) -> Rot<Ned, Ned> {
        let into_ground = Vector3::new(self.north, self.east, 1.0).normalize();
        // With the third axis, this is half way of the turn.
        let half_way = Quaternion::new(1.0 + into_ground.z, -into_ground.y, into_ground.x, 0.0);
        Rot::from_raw(UnitQuaternion::from_quaternion(half_way))
    }
}

/// Where the ground was said to have an incline.
#[derive(Debug, Clone, Copy)]
struct Slant {
    incline: Incline,
    to_level: Rot<Ned, Ned>,
    /// The place of the vehicle then. The height of the ground is that below it.
    seen_at: Vec3<Ecef, Position>,
}

impl Ground {
    /// A meadow at `height`, with a friction of 0.45.
    ///
    /// That was measured on a natural rugby pitch, with a sled on two steel tubes that weighed 3 to 55 kg: N. P.
    /// Linthorne and J. E. Cooper, "Effect of the coefficient of friction of a running surface on sprint time in a
    /// sled-towing exercise", *Sports Biomechanics* 12(2), 2013, table I.
    ///
    /// The sled was moving. Here, the same number says how hard the ground can hold on to a point that stands still,
    /// although a thing that stands is usually a little harder to move than one that slides.
    pub const fn grass(height: Length) -> Self {
        Self { height, friction: 0.45 }
    }

    /// Where `body`, which is in `place`, is above this ground.
    fn relative_to(&self, place: &Place, body: &BodyState, earth_rate: Vec3<Ecef, AngularRate>) -> GroundRelative {
        GroundRelative {
            height: place.height - self.height,
            attitude: place.ned_to_ecef.inverse() * body.attitude,
            rate: body.rate - body.attitude.inverse() * earth_rate,
            friction: self.friction,
        }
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
    /// Whether it is a wheel. Then the ground only pushes it up, and the [`Airframe`](crate::Airframe) itself has to add
    /// the force of its tyre along the ground. If it doesn't, the vehicle slides as on ice.
    pub is_wheel: bool,
}

/// How a [`ContactPoint`] touches the ground.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contact {
    /// How hard the ground pushes the point up, square to itself. Never less than zero.
    pub push: Force,
    /// How the point moves over the ground, along the axes of [`GroundRelative::attitude`].
    pub velocity: Vec3<Ned, LinearVelocity>,
}

impl ContactPoint {
    /// A point at `place` that sinks in by `sink` when it carries the weight of `load`, and that bounces back from the
    /// ground with 30 % of its speed.
    ///
    /// This holds for a mass of `load` on the point alone. The spring has the stiffness `k = load g / sink`. Its
    /// damping is `sqrt(k load)`, half of the critical damping. Then the speed after a bounce, which ends when the
    /// ground stops pushing, is `exp(-2 pi / sqrt(27))` = 0.298 times that before.
    pub fn new(place: Vec3<Body, Position>, load: Mass, sink: Length) -> Self {
        let stiffness = load * Acceleration::new::<acceleration::standard_gravity>(1.0) / sink;
        let damping = libm::sqrt((stiffness * load).value);
        Self {
            place,
            stiffness: SurfaceTension::new::<surface_tension::newton_per_meter>(stiffness.value),
            damping: MassRate::new::<mass_rate::kilogram_per_second>(damping),
            is_wheel: false,
        }
    }

    /// The same as [`new`](Self::new), but for a [wheel](Self::is_wheel).
    pub fn wheel(place: Vec3<Body, Position>, load: Mass, sink: Length) -> Self {
        Self {
            is_wheel: true,
            ..Self::new(place, load, sink)
        }
    }

    /// How this point of a vehicle in these `conditions` touches the ground. `None` if it is in the air.
    ///
    /// An airframe can work out from this what its tyres do.
    pub fn touch(&self, conditions: &Conditions) -> Option<Contact> {
        let ground = conditions.ground?;
        let body = &conditions.body;
        let depth = (ground.attitude * self.place).si().z - ground.height.value;
        if depth <= 0.0 {
            return None;
        }
        let along_body = body.attitude.inverse() * body.velocity + ground.rate.cross(self.place);
        let velocity = ground.attitude * along_body;
        Some(Contact {
            push: Force::new::<force::newton>(self.push(depth, velocity.si().z)),
            velocity,
        })
    }

    /// How hard the ground pushes the point up, in N, at this depth in m, while it moves down at this speed in m/s.
    fn push(&self, depth: f64, down: f64) -> f64 {
        (self.stiffness.value * depth + self.damping.value * down).max(0.0)
    }

    /// The friction between this point and a ground with the friction `ground`.
    const fn friction(&self, ground: f64) -> f64 {
        if self.is_wheel { 0.0 } else { ground }
    }

    fn check(&self) -> Result<(), NavError> {
        if !self.place.si().iter().all(|number| number.is_finite()) {
            return Err(NavError::NonFinite {
                what: "contact point: place",
            });
        }
        check_magnitudes("contact point: stiffness", &[self.stiffness.value])?;
        check_magnitudes("contact point: damping", &[self.damping.value])
    }
}

/// How a vehicle came down from the air onto the ground.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Touchdown {
    /// The time of `state`. The first point touched less than one step later.
    pub time: Micros,
    /// The last state in the air, with the speed and the attitude that the ground had not changed yet.
    pub state: BodyState,
}

/// The points of a vehicle on the ground, and where each of them holds on.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Footing {
    ground: Ground,
    /// `None` on level ground.
    slant: Option<Slant>,
    feet: [Option<Foot>; MAX_POINTS],
    /// The first since the last call of `take_touchdown`.
    touchdown: Option<Touchdown>,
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
        check_magnitudes("ground friction", &[ground.friction])?;

        let mut points = points.fuse();
        let feet = [(); MAX_POINTS].map(|()| points.next().map(|point| Foot { point, holds_at: None }));
        if points.next().is_some() {
            return Err(NavError::Invalid {
                what: "contact points: more than 8",
            });
        }
        feet.iter().flatten().try_for_each(|foot| foot.point.check())?;
        Ok(Self {
            ground,
            slant: None,
            feet,
            touchdown: None,
        })
    }

    pub(crate) const fn ground(&self) -> &Ground {
        &self.ground
    }

    /// Moves the ground below a vehicle at `seen_at` to this height. Both numbers have to be [checked](check_surface).
    pub(crate) fn move_ground(&mut self, height: Length, incline: Incline, seen_at: Vec3<Ecef, Position>) {
        self.ground.height = height;
        self.slant = (incline != Incline::LEVEL).then(|| Slant {
            incline,
            to_level: incline.to_level(),
            seen_at,
        });
    }

    /// How high the ground is straight below `position`, which is in `place`.
    pub(crate) fn height_below(&self, position: &Vec3<Ecef, Position>, place: &Place) -> Length {
        self.slant.map_or(self.ground.height, |slant| {
            let moved = place.ned_to_ecef.inverse() * (*position - slant.seen_at);
            let Incline { north, east } = slant.incline;
            self.ground.height + Length::new::<length::meter>(moved.si().x * north + moved.si().y * east)
        })
    }

    /// `place` as it is over ground that leans: its height square to the ground, and axes that lean with it.
    fn over_ground(&self, position: &Vec3<Ecef, Position>, place: &Place) -> Place {
        let Some(slant) = self.slant else { return *place };
        let above = place.height - self.height_below(position, place);
        let straightness = (slant.to_level * Vec3::<Ned, Position>::from_si(Vector3::z())).si().z;
        Place {
            height: self.ground.height + above * straightness,
            ned_to_ecef: place.ned_to_ecef * slant.to_level,
        }
    }

    /// Where `body`, which is in `place`, is above the ground.
    pub(crate) fn relative_to(
        &self,
        place: &Place,
        body: &BodyState,
        earth_rate: Vec3<Ecef, AngularRate>,
    ) -> GroundRelative {
        let place = self.over_ground(&body.position, place);
        self.ground.relative_to(&place, body, earth_rate)
    }

    pub(crate) fn points(&self) -> impl Iterator<Item = &ContactPoint> {
        self.feet.iter().flatten().map(|foot| &foot.point)
    }

    /// Whether any of the points touches the ground.
    pub(crate) fn is_on_ground(&self) -> bool {
        self.feet.iter().flatten().any(|foot| foot.holds_at.is_some())
    }

    pub(crate) const fn take_touchdown(&mut self) -> Option<Touchdown> {
        self.touchdown.take()
    }

    /// What the ground does to `body`, which is in `place`.
    pub(crate) fn loads(&self, body: &BodyState, place: &Place, earth_rate: Vec3<Ecef, AngularRate>) -> Loads {
        let above = AboveGround::new(&self.ground, body, &self.over_ground(&body.position, place), earth_rate);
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

    /// Follows a step that has brought the vehicle from `before` to `body`.
    pub(crate) fn follow(
        &mut self,
        before: Touchdown,
        body: &BodyState,
        place: &Place,
        earth_rate: Vec3<Ecef, AngularRate>,
    ) {
        let was_on_ground = self.is_on_ground();
        self.take_hold(body, place, earth_rate);
        if !was_on_ground && self.is_on_ground() {
            self.touchdown.get_or_insert(before);
        }
    }

    /// With the vehicle at `body`, its points let go, take hold, or drag along the place where they hold.
    pub(crate) fn take_hold(&mut self, body: &BodyState, place: &Place, earth_rate: Vec3<Ecef, AngularRate>) {
        let above = AboveGround::new(&self.ground, body, &self.over_ground(&body.position, place), earth_rate);
        for foot in self.feet.iter_mut().flatten() {
            foot.holds_at = above.touch(foot).map(|touch| {
                let dragged = Vec3::<Ned, Position>::from_si(touch.dragged(&foot.point, self.ground.friction));
                foot.holds_at.unwrap_or(touch.position) + above.ned_to_ecef * dragged
            });
        }
    }
}

/// Checks where somebody wants the ground to be.
pub(crate) const fn check_surface(height: Length, incline: Incline) -> Result<(), NavError> {
    if !height.value.is_finite() {
        return Err(NavError::NonFinite { what: "ground height" });
    }
    if !(incline.north.is_finite() && incline.east.is_finite()) {
        return Err(NavError::NonFinite { what: "ground incline" });
    }
    Ok(())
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

/// A point below the ground. The bare numbers are in SI units, and along north, east and down, or axes that lean with the
/// ground.
struct Touch {
    /// Where it is on the Earth.
    position: Vec3<Ecef, Position>,
    depth: f64,
    velocity: Vector3<f64>,
    /// How far it is along the ground from where it holds on.
    stretch: Vector3<f64>,
}

impl AboveGround {
    fn new(ground: &Ground, body: &BodyState, place: &Place, earth_rate: Vec3<Ecef, AngularRate>) -> Self {
        let GroundRelative {
            height, attitude, rate, ..
        } = ground.relative_to(place, body, earth_rate);
        Self {
            position: body.position,
            height: height.value,
            to_ned: attitude,
            ned_to_ecef: place.ned_to_ecef,
            velocity: place.ned_to_ecef.inverse() * body.velocity,
            rate,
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
            position,
            depth,
            velocity: *velocity.si(),
            stretch: Vector3::new(stretch.x, stretch.y, 0.0),
        })
    }
}

impl Touch {
    /// How hard the ground pushes the point up, in N.
    fn push(&self, point: &ContactPoint) -> f64 {
        point.push(self.depth, self.velocity.z)
    }

    /// The force of the ground on the point, in N.
    fn force(&self, point: &ContactPoint, friction: f64) -> Vector3<f64> {
        let push = self.push(point);
        let along_ground = Vector3::new(self.velocity.x, self.velocity.y, 0.0);
        let hold = self.stretch * -point.stiffness.value - along_ground * point.damping.value;
        let grip = shortened(hold, point.friction(friction) * push);
        Vector3::new(grip.x, grip.y, -push)
    }

    /// How far the point drags along the place where it holds on, in m: as far as the spring is stretched beyond what
    /// the friction holds.
    fn dragged(&self, point: &ContactPoint, friction: f64) -> Vector3<f64> {
        let longest = point.friction(friction) * self.push(point) / point.stiffness.value;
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
