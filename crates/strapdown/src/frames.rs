//! Reference frames, vectors and rotations that carry their frame in the type, and the local
//! tangent plane.

use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, Div, Mul, Neg, Sub};

use nalgebra::{UnitQuaternion, Vector3};

use crate::quantity::{Cross, Quantity, Scalar, UnitOf, scalar_from_si};
use crate::{Geodetic, Position};

/// Marks a type as a reference frame for [`Vec3`] and [`Rot`].
pub trait Frame {}

/// Earth-centred, Earth-fixed: origin at the Earth's centre, axes turning with the Earth.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Ecef;

/// North, east, down (geodetic) at the vehicle, moving with it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Ned;

/// Local tangent plane: north, east, down at a fixed point.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Ltp;

/// The vehicle's own axes: forward, right, down.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Body;

impl Frame for Ecef {}
impl Frame for Ned {}
impl Frame for Ltp {}
impl Frame for Body {}

/// A three-component vector of the quantity `Q`, resolved along the axes of frame `F`.
///
/// Vectors add and subtract only within one frame and one quantity. A rate times a
/// [`Time`](uom::si::f64::Time) is a change, a change divided by one is a rate, and some
/// [cross products](Self::cross) have a quantity too: [`quantity`](crate::quantity) lists them all. A
/// [`Rot`] takes a vector from one frame to another.
///
/// # Examples
///
/// Numbers go in and out with their unit, which also settles the quantity:
///
/// ```
/// use strapdown::nalgebra::Vector3;
/// use strapdown::uom::si::length;
/// use strapdown::{Body, Position, Vec3};
///
/// let lever_arm: Vec3<Body, Position> = Vec3::new::<length::centimeter>(50.0, -25.0, -100.0);
/// assert_eq!(lever_arm.get::<length::meter>(), Vector3::new(0.5, -0.25, -1.0));
/// ```
///
/// A unit of something else does not compile:
///
/// ```compile_fail,E0308
/// use strapdown::uom::si::angle;
/// use strapdown::{Body, Position, Vec3};
///
/// let lever_arm: Vec3<Body, Position> = Vec3::new::<angle::degree>(50.0, -25.0, -100.0);
/// ```
///
/// A velocity over a minute is a way, which adds to a position:
///
/// ```
/// use strapdown::uom::si::f64::Time;
/// use strapdown::uom::si::{length, time, velocity};
/// use strapdown::{Ecef, Vec3};
///
/// let position = Vec3::<Ecef, _>::new::<length::kilometer>(6378.0, 0.0, 0.0);
/// let velocity = Vec3::<Ecef, _>::new::<velocity::meter_per_second>(0.0, 50.0, 0.0);
/// let later = position + velocity * Time::new::<time::second>(60.0);
/// assert_eq!(later, Vec3::new::<length::kilometer>(6378.0, 3.0, 0.0));
/// ```
///
/// The velocity itself does not:
///
/// ```compile_fail,E0308
/// use strapdown::uom::si::{length, velocity};
/// use strapdown::{Ecef, Vec3};
///
/// let position = Vec3::<Ecef, _>::new::<length::kilometer>(6378.0, 0.0, 0.0);
/// let velocity = Vec3::<Ecef, _>::new::<velocity::meter_per_second>(0.0, 50.0, 0.0);
/// let later = position + velocity;
/// ```
///
/// Nor does a vector in another frame:
///
/// ```compile_fail,E0308
/// use strapdown::uom::si::f64::Time;
/// use strapdown::uom::si::{length, time, velocity};
/// use strapdown::{Ecef, Ned, Vec3};
///
/// let position = Vec3::<Ecef, _>::new::<length::kilometer>(6378.0, 0.0, 0.0);
/// let velocity = Vec3::<Ned, _>::new::<velocity::meter_per_second>(0.0, 50.0, 0.0);
/// let later = position + velocity * Time::new::<time::second>(60.0);
/// ```
pub struct Vec3<F: Frame, Q: Quantity> {
    /// In the SI unit of `Q`.
    components: Vector3<f64>,
    marker: PhantomData<(F, Q)>,
}

impl<F: Frame, Q: Quantity> Vec3<F, Q> {
    /// The vector with components `x`, `y` and `z` along the axes of `F`, in the unit `U`.
    pub fn new<U: UnitOf<Q>>(x: f64, y: f64, z: f64) -> Self {
        Self::from_si(Vector3::new(x, y, z).map(U::to_si))
    }

    /// The components along the axes of `F`, in the unit `U`.
    pub fn get<U: UnitOf<Q>>(self) -> Vector3<f64> {
        self.components.map(U::from_si)
    }

    /// The zero vector.
    pub fn zeros() -> Self {
        Self::from_si(Vector3::zeros())
    }

    /// Declares that `components` are along the axes of `F` and in the SI unit of `Q`. Nothing checks that
    /// they are.
    ///
    /// This is for constants and for matrix arithmetic. [`new`](Self::new) names the unit.
    pub const fn from_si(components: Vector3<f64>) -> Self {
        Self {
            components,
            marker: PhantomData,
        }
    }

    /// The components in the SI unit of `Q`, without their frame and their quantity.
    ///
    /// This is for matrix arithmetic. [`get`](Self::get) names the unit.
    pub const fn si(&self) -> &Vector3<f64> {
        &self.components
    }

    /// The Euclidean length.
    pub fn norm(self) -> Scalar<Q> {
        scalar_from_si::<Q>(self.components.norm())
    }

    /// The cross product `self` × `other`, for the pairs of quantities that
    /// [`quantity`](crate::quantity) lists.
    #[must_use]
    pub fn cross<R: Quantity>(self, other: Vec3<F, R>) -> Vec3<F, Q::Output>
    where
        Q: Cross<R>,
    {
        Vec3::from_si(self.components.cross(&other.components))
    }
}

// The trait impls below are written out because deriving them would require them of `F` and `Q` too.

impl<F: Frame, Q: Quantity> Clone for Vec3<F, Q> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: Frame, Q: Quantity> Copy for Vec3<F, Q> {}

impl<F: Frame, Q: Quantity> fmt::Debug for Vec3<F, Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Vec3").field(&self.components).finish()
    }
}

impl<F: Frame, Q: Quantity> PartialEq for Vec3<F, Q> {
    fn eq(&self, other: &Self) -> bool {
        self.components == other.components
    }
}

impl<F: Frame, Q: Quantity> Add for Vec3<F, Q> {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::from_si(self.components + other.components)
    }
}

impl<F: Frame, Q: Quantity> Sub for Vec3<F, Q> {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self::from_si(self.components - other.components)
    }
}

impl<F: Frame, Q: Quantity> Neg for Vec3<F, Q> {
    type Output = Self;

    fn neg(self) -> Self {
        Self::from_si(-self.components)
    }
}

impl<F: Frame, Q: Quantity> Mul<f64> for Vec3<F, Q> {
    type Output = Self;

    fn mul(self, factor: f64) -> Self {
        Self::from_si(self.components * factor)
    }
}

impl<F: Frame, Q: Quantity> Div<f64> for Vec3<F, Q> {
    type Output = Self;

    fn div(self, divisor: f64) -> Self {
        Self::from_si(self.components / divisor)
    }
}

/// The rotation that takes vectors resolved in `Source` to vectors resolved in `Target`.
///
/// Rotations compose only where the frames meet: `Rot<B, C> * Rot<A, B>` is a `Rot<A, C>`.
///
/// # Examples
///
/// ```
/// use strapdown::nalgebra::UnitQuaternion;
/// use strapdown::uom::si::f64::Length;
/// use strapdown::uom::si::length;
/// use strapdown::{Body, Ned, Rot, Vec3};
///
/// // A vehicle heading east: a quarter turn about the down axis.
/// let yaw = core::f64::consts::FRAC_PI_2;
/// let attitude: Rot<Body, Ned> = Rot::from_raw(UnitQuaternion::from_euler_angles(0.0, 0.0, yaw));
/// let forward = attitude * Vec3::<Body, _>::new::<length::meter>(1.0, 0.0, 0.0);
/// let east = Vec3::<Ned, _>::new::<length::meter>(0.0, 1.0, 0.0);
/// assert!((forward - east).norm() < Length::new::<length::meter>(1e-15));
/// ```
///
/// A rotation takes only vectors resolved in its source frame, so this compiles:
///
/// ```
/// use strapdown::uom::si::length;
/// use strapdown::{Ecef, Ned, Rot, Vec3};
///
/// let right = Rot::<Ned, Ecef>::identity() * Vec3::<Ned, _>::new::<length::meter>(1.0, 0.0, 0.0);
/// ```
///
/// and this does not:
///
/// ```compile_fail,E0277
/// use strapdown::uom::si::length;
/// use strapdown::{Body, Ecef, Ned, Rot, Vec3};
///
/// let wrong = Rot::<Ned, Ecef>::identity() * Vec3::<Body, _>::new::<length::meter>(1.0, 0.0, 0.0);
/// ```
pub struct Rot<Source: Frame, Target: Frame> {
    quaternion: UnitQuaternion<f64>,
    frames: PhantomData<(Source, Target)>,
}

impl<Source: Frame, Target: Frame> Rot<Source, Target> {
    /// The rotation between two frames whose axes coincide.
    pub fn identity() -> Self {
        Self::from_raw(UnitQuaternion::identity())
    }

    /// Declares that `quaternion` takes `Source` to `Target`. Nothing checks that it does.
    pub const fn from_raw(quaternion: UnitQuaternion<f64>) -> Self {
        Self {
            quaternion,
            frames: PhantomData,
        }
    }

    /// The quaternion without its frames.
    pub const fn raw(&self) -> &UnitQuaternion<f64> {
        &self.quaternion
    }

    /// The rotation the other way, from `Target` to `Source`.
    #[must_use]
    pub fn inverse(self) -> Rot<Target, Source> {
        Rot::from_raw(self.quaternion.inverse())
    }
}

impl<Source: Frame, Target: Frame> Clone for Rot<Source, Target> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Source: Frame, Target: Frame> Copy for Rot<Source, Target> {}

impl<Source: Frame, Target: Frame> fmt::Debug for Rot<Source, Target> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Rot").field(&self.quaternion).finish()
    }
}

impl<Source: Frame, Target: Frame> PartialEq for Rot<Source, Target> {
    fn eq(&self, other: &Self) -> bool {
        self.quaternion == other.quaternion
    }
}

impl<A: Frame, B: Frame, C: Frame> Mul<Rot<A, B>> for Rot<B, C> {
    type Output = Rot<A, C>;

    fn mul(self, first: Rot<A, B>) -> Rot<A, C> {
        Rot::from_raw(self.quaternion * first.quaternion)
    }
}

impl<Source: Frame, Target: Frame, Q: Quantity> Mul<Vec3<Source, Q>> for Rot<Source, Target> {
    type Output = Vec3<Target, Q>;

    fn mul(self, vector: Vec3<Source, Q>) -> Vec3<Target, Q> {
        Vec3::from_si(self.quaternion * vector.components)
    }
}

/// A flat north, east, down frame touching the ellipsoid at a fixed origin.
///
/// Unlike [`Ned`], it does not move with the vehicle: its axes stay those of the origin.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::angle;
/// use strapdown::uom::si::length;
/// use strapdown::{Geodetic, TangentPlane};
///
/// let origin = Geodetic::new(
///     Angle::new::<angle::degree>(40.0),
///     Angle::new::<angle::degree>(-75.0),
///     Length::new::<length::meter>(100.0),
/// )?;
/// let plane = TangentPlane::new(origin);
/// let height = origin.height() + Length::new::<length::meter>(10.0);
/// let above = Geodetic::new(origin.latitude(), origin.longitude(), height)?;
/// let local = plane.to_local(&above.to_ecef()).get::<length::meter>();
/// assert!((local.z + 10.0).abs() < 1e-8); // Down is positive.
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TangentPlane {
    origin: Vec3<Ecef, Position>,
    axes: Rot<Ltp, Ecef>,
}

impl TangentPlane {
    /// The tangent plane whose origin is `origin`.
    pub fn new(origin: Geodetic) -> Self {
        Self {
            origin: origin.to_ecef(),
            axes: Rot::from_raw(*origin.ned_to_ecef().raw()),
        }
    }

    /// The coordinates on this plane of an Earth-fixed `position`.
    pub fn to_local(&self, position: &Vec3<Ecef, Position>) -> Vec3<Ltp, Position> {
        self.axes.inverse() * (*position - self.origin)
    }

    /// The Earth-fixed position of the point `local` on this plane.
    pub fn to_ecef(&self, local: &Vec3<Ltp, Position>) -> Vec3<Ecef, Position> {
        self.origin + self.axes * *local
    }

    /// The rotation from the plane's axes to the Earth-fixed axes.
    pub const fn axes(&self) -> Rot<Ltp, Ecef> {
        self.axes
    }
}

#[cfg(test)]
mod tests {
    use super::{Body, Ecef, Ltp, Ned, Rot, TangentPlane, Vec3};
    use crate::Geodetic;
    use crate::quantity::{AngularRate, LinearVelocity, Position};
    use nalgebra::{UnitQuaternion, Vector3};
    use uom::si::f64::{Angle, Length};
    use uom::si::{angle, length};

    fn place(latitude_degrees: f64, longitude_degrees: f64, height_meters: f64) -> Geodetic {
        Geodetic::new(
            Angle::new::<angle::degree>(latitude_degrees),
            Angle::new::<angle::degree>(longitude_degrees),
            Length::new::<length::meter>(height_meters),
        )
        .unwrap()
    }

    /// A tag with no derives: the wrappers must not ask anything of their frame but `Frame`.
    struct Bare;
    impl super::Frame for Bare {}

    #[test]
    fn rotations_compose_and_invert() {
        let a: Rot<Body, Ned> = Rot::from_raw(UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3));
        let b: Rot<Ned, Ecef> = Rot::from_raw(UnitQuaternion::from_euler_angles(-1.0, 0.4, 2.0));
        let v = Vec3::<Body, Position>::new::<length::meter>(1.0, 2.0, 3.0);
        assert!(((b * a) * v - b * (a * v)).norm().get::<length::meter>() < 1e-14);
        assert!(((b * a).inverse() * ((b * a) * v) - v).norm().get::<length::meter>() < 1e-14);
    }

    #[test]
    fn vector_arithmetic_matches_nalgebra() {
        let a = Vec3::<Ned, Position>::new::<length::meter>(1.0, 2.0, 3.0);
        let b = Vec3::<Ned, Position>::new::<length::meter>(-4.0, 5.0, 0.5);
        assert_eq!(a + b, Vec3::new::<length::meter>(-3.0, 7.0, 3.5));
        assert_eq!(a - b, Vec3::new::<length::meter>(5.0, -3.0, 2.5));
        assert_eq!(-a, Vec3::new::<length::meter>(-1.0, -2.0, -3.0));
        assert_eq!(a * 2.0, Vec3::new::<length::meter>(2.0, 4.0, 6.0));
        assert_eq!(a / 2.0, Vec3::new::<length::meter>(0.5, 1.0, 1.5));
        let rate = Vec3::<Ned, AngularRate>::from_si(*a.si());
        let turned: Vec3<Ned, LinearVelocity> = rate.cross(b);
        assert_eq!(turned.si(), &Vector3::new(-14.0, -12.5, 13.0));
        let diagonal = Vec3::<Ned, Position>::new::<length::meter>(2.0, 3.0, 6.0);
        assert_eq!(diagonal.norm(), Length::new::<length::meter>(7.0));
    }

    #[test]
    fn raw_values_pass_through_unchanged() {
        let raw = Vector3::new(1.0, -2.0, 3.0);
        assert_eq!(Vec3::<Ecef, Position>::from_si(raw).si(), &raw);
        assert_eq!(Vec3::<Ecef, Position>::zeros().si(), &Vector3::zeros());
        let quaternion = UnitQuaternion::from_euler_angles(0.1, 0.2, 0.3);
        assert_eq!(Rot::<Body, Ned>::from_raw(quaternion).raw(), &quaternion);
    }

    #[test]
    fn identity_leaves_a_vector_alone() {
        let v = Vec3::<Body, Position>::new::<length::meter>(1.0, 2.0, 3.0);
        assert_eq!(
            Rot::<Body, Ned>::identity() * v,
            Vec3::new::<length::meter>(1.0, 2.0, 3.0)
        );
    }

    #[test]
    fn wrappers_are_copy_and_comparable_whatever_the_tag_implements() {
        fn check<T: Clone + Copy + core::fmt::Debug + PartialEq>() {}
        check::<Vec3<Bare, Position>>();
        check::<Rot<Bare, Bare>>();
    }

    #[test]
    fn plane_round_trip() {
        let plane = TangentPlane::new(place(40.0, -75.0, 100.0));
        for local in [
            Vec3::<Ltp, Position>::new::<length::meter>(100e3, 0.0, 0.0),
            Vec3::new::<length::meter>(-60e3, 80e3, -500.0),
            Vec3::zeros(),
        ] {
            assert!(
                (plane.to_local(&plane.to_ecef(&local)) - local)
                    .norm()
                    .get::<length::meter>()
                    < 1e-8
            );
        }
    }

    #[test]
    fn plane_axes_are_north_east_down_at_the_origin() {
        let origin = place(-33.5, 151.25, 2500.0);
        let plane = TangentPlane::new(origin);
        assert_eq!(plane.axes().raw(), origin.ned_to_ecef().raw());
        assert_eq!(plane.to_ecef(&Vec3::zeros()), origin.to_ecef());
        let height = origin.height() + Length::new::<length::meter>(10.0);
        let above = Geodetic::new(origin.latitude(), origin.longitude(), height).unwrap();
        let local = plane.to_local(&above.to_ecef());
        assert!(
            (local - Vec3::new::<length::meter>(0.0, 0.0, -10.0))
                .norm()
                .get::<length::meter>()
                < 1e-8
        );
    }
}
