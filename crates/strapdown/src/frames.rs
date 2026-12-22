//! Reference frames, and vectors and rotations that carry their frame in the type.

use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, Div, Mul, Neg, Sub};

use nalgebra::{UnitQuaternion, Vector3};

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

/// A three-component vector resolved along the axes of frame `F`.
///
/// Vectors add and subtract only within one frame; a [`Rot`] takes a vector from one frame to
/// another.
///
/// # Examples
///
/// ```
/// use strapdown::{Ned, Vec3};
///
/// let sum = Vec3::<Ned>::new(1.0, 0.0, 0.0) + Vec3::<Ned>::new(0.0, 2.0, 0.0);
/// assert_eq!(sum, Vec3::new(1.0, 2.0, 0.0));
/// ```
///
/// Mixing frames does not compile:
///
/// ```compile_fail,E0308
/// use strapdown::{Ecef, Ned, Vec3};
///
/// let sum = Vec3::<Ned>::new(1.0, 0.0, 0.0) + Vec3::<Ecef>::new(0.0, 2.0, 0.0);
/// ```
pub struct Vec3<F: Frame> {
    components: Vector3<f64>,
    frame: PhantomData<F>,
}

impl<F: Frame> Vec3<F> {
    /// The vector with components `x`, `y` and `z` along the axes of `F`.
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self::from_raw(Vector3::new(x, y, z))
    }

    /// The zero vector.
    pub fn zeros() -> Self {
        Self::from_raw(Vector3::zeros())
    }

    /// Declares that `components` are resolved in `F`. Nothing checks that they are.
    pub const fn from_raw(components: Vector3<f64>) -> Self {
        Self {
            components,
            frame: PhantomData,
        }
    }

    /// The components without their frame, for matrix arithmetic.
    pub const fn raw(&self) -> &Vector3<f64> {
        &self.components
    }

    /// The Euclidean length.
    pub fn norm(self) -> f64 {
        self.components.norm()
    }

    /// The dot product with `other`.
    pub fn dot(self, other: Self) -> f64 {
        self.components.dot(&other.components)
    }

    /// The cross product `self` × `other`.
    #[must_use]
    pub fn cross(self, other: Self) -> Self {
        Self::from_raw(self.components.cross(&other.components))
    }
}

// The trait impls below are written out because deriving them would require them of `F` too.

impl<F: Frame> Clone for Vec3<F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: Frame> Copy for Vec3<F> {}

impl<F: Frame> fmt::Debug for Vec3<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Vec3").field(&self.components).finish()
    }
}

impl<F: Frame> PartialEq for Vec3<F> {
    fn eq(&self, other: &Self) -> bool {
        self.components == other.components
    }
}

impl<F: Frame> Add for Vec3<F> {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::from_raw(self.components + other.components)
    }
}

impl<F: Frame> Sub for Vec3<F> {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self::from_raw(self.components - other.components)
    }
}

impl<F: Frame> Neg for Vec3<F> {
    type Output = Self;

    fn neg(self) -> Self {
        Self::from_raw(-self.components)
    }
}

impl<F: Frame> Mul<f64> for Vec3<F> {
    type Output = Self;

    fn mul(self, factor: f64) -> Self {
        Self::from_raw(self.components * factor)
    }
}

impl<F: Frame> Div<f64> for Vec3<F> {
    type Output = Self;

    fn div(self, divisor: f64) -> Self {
        Self::from_raw(self.components / divisor)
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
/// use strapdown::{Body, Ned, Rot, Vec3};
///
/// // A vehicle heading east: a quarter turn about the down axis.
/// let yaw = core::f64::consts::FRAC_PI_2;
/// let attitude: Rot<Body, Ned> = Rot::from_raw(UnitQuaternion::from_euler_angles(0.0, 0.0, yaw));
/// let forward = attitude * Vec3::<Body>::new(1.0, 0.0, 0.0);
/// assert!((forward - Vec3::new(0.0, 1.0, 0.0)).norm() < 1e-15);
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

impl<Source: Frame, Target: Frame> Mul<Vec3<Source>> for Rot<Source, Target> {
    type Output = Vec3<Target>;

    fn mul(self, vector: Vec3<Source>) -> Vec3<Target> {
        Vec3::from_raw(self.quaternion * vector.components)
    }
}

#[cfg(test)]
mod tests {
    use super::{Body, Ecef, Ned, Rot, Vec3};
    use nalgebra::{UnitQuaternion, Vector3};

    /// A tag with no derives: the wrappers must not ask anything of their frame but `Frame`.
    struct Bare;
    impl super::Frame for Bare {}

    #[test]
    fn rotations_compose_and_invert() {
        let a: Rot<Body, Ned> = Rot::from_raw(UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3));
        let b: Rot<Ned, Ecef> = Rot::from_raw(UnitQuaternion::from_euler_angles(-1.0, 0.4, 2.0));
        let v = Vec3::<Body>::new(1.0, 2.0, 3.0);
        assert!(((b * a) * v - b * (a * v)).norm() < 1e-14);
        assert!(((b * a).inverse() * ((b * a) * v) - v).norm() < 1e-14);
    }

    #[test]
    fn vector_arithmetic_matches_nalgebra() {
        let a = Vec3::<Ned>::new(1.0, 2.0, 3.0);
        let b = Vec3::<Ned>::new(-4.0, 5.0, 0.5);
        assert_eq!(a + b, Vec3::new(-3.0, 7.0, 3.5));
        assert_eq!(a - b, Vec3::new(5.0, -3.0, 2.5));
        assert_eq!(-a, Vec3::new(-1.0, -2.0, -3.0));
        assert_eq!(a * 2.0, Vec3::new(2.0, 4.0, 6.0));
        assert_eq!(a / 2.0, Vec3::new(0.5, 1.0, 1.5));
        assert_eq!(a.dot(b).to_bits(), 7.5_f64.to_bits());
        assert_eq!(a.cross(b), Vec3::new(-14.0, -12.5, 13.0));
        assert_eq!(Vec3::<Ned>::new(2.0, 3.0, 6.0).norm().to_bits(), 7.0_f64.to_bits());
    }

    #[test]
    fn raw_values_pass_through_unchanged() {
        let raw = Vector3::new(1.0, -2.0, 3.0);
        assert_eq!(Vec3::<Ecef>::from_raw(raw).raw(), &raw);
        assert_eq!(Vec3::<Ecef>::zeros().raw(), &Vector3::zeros());
        let quaternion = UnitQuaternion::from_euler_angles(0.1, 0.2, 0.3);
        assert_eq!(Rot::<Body, Ned>::from_raw(quaternion).raw(), &quaternion);
    }

    #[test]
    fn identity_leaves_a_vector_alone() {
        let v = Vec3::<Body>::new(1.0, 2.0, 3.0);
        assert_eq!(Rot::<Body, Ned>::identity() * v, Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn wrappers_are_copy_and_comparable_whatever_the_tag_implements() {
        fn check<T: Clone + Copy + core::fmt::Debug + PartialEq>() {}
        check::<Vec3<Bare>>();
        check::<Rot<Bare, Bare>>();
    }
}
