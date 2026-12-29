//! Reference frames, vectors and rotations that carry their frame in the type, and the local
//! tangent plane.

use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, Div, Mul, Neg, Sub};

use nalgebra::{UnitQuaternion, Vector3};
use uom::si::angle;
use uom::si::f64::Angle;

use crate::gnss::is_finite;
use crate::quantity::{Cross, Quantity, Scalar, UnitOf, scalar_from_si};
use crate::{Geodetic, NavError, Position};

/// Marks a type as a reference frame for [`Vec3`] and [`Rot`].
///
/// Anyone may implement it, for a frame of their own such as that of a runway or of a camera.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::length;
/// use strapdown::{Body, Frame, Position, Rot, Vec3};
///
/// /// Right, down and forwards, as image coordinates have it.
/// struct Camera;
/// impl Frame for Camera {}
///
/// /// Where something that the camera saw is, seen from the vehicle.
/// fn from_the_vehicle(mounting: Rot<Camera, Body>, seen: Vec3<Camera, Position>) -> Vec3<Body, Position> {
///     mounting * seen
/// }
/// # let ahead = Vec3::from_si(strapdown::nalgebra::Vector3::z());
/// # // Its right, down and forwards are the vehicle's right, down and forwards, in another order.
/// # let axes = strapdown::nalgebra::Quaternion::new(0.5, 0.5, 0.5, 0.5);
/// # let mounting = Rot::from_raw(strapdown::nalgebra::UnitQuaternion::from_quaternion(axes));
/// # let found = from_the_vehicle(mounting, ahead);
/// # assert_eq!(found, Vec3::forward_right_down::<length::meter>(1.0, 0.0, 0.0));
/// ```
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
///
/// They are the IMU's own axes instead, whichever way those point, in a log from an IMU whose mounting isn't
/// known, such as that of a phone. An attitude is then that of the IMU. [`Vec3::imu_axes`] makes a vector from
/// such data, and [`Vec3::forward_right_down`] one along the axes of a vehicle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Body;

impl Frame for Ecef {}
impl Frame for Ned {}
impl Frame for Ltp {}
impl Frame for Body {}

/// A frame whose axes point north, east and down, so that roll, pitch and heading have a meaning: [`Ned`]
/// and [`Ltp`].
///
/// Anyone may implement it, for a local frame of their own with these axes, such as one with its origin at the
/// place of a test. Nothing checks that the axes are these.
#[diagnostic::on_unimplemented(
    message = "the axes of `{Self}` do not point north, east and down",
    note = "a `Rot` turns a vector to other axes: `Geodetic::ned_to_ecef` has the one to the Earth-fixed axes"
)]
pub trait NorthEastDown: Frame {}

impl NorthEastDown for Ned {}
impl NorthEastDown for Ltp {}

/// A three-component vector of the quantity `Q`, resolved along the axes of frame `F`.
///
/// Vectors add and subtract only within one frame and one quantity. A rate times a [`Time`] is a change, a
/// change divided by one is a rate, and some [cross products](Self::cross) have a quantity too:
/// [`quantity`](crate::quantity) lists them all. A [`Rot`] takes a vector from one frame to another.
///
/// The constructor names the axes that the numbers are along:
///
/// | Frame | Constructor |
/// |---|---|
/// | [`Ned`], [`Ltp`] | [`north_east_down`](Self::north_east_down) |
/// | [`Body`], of a vehicle | [`forward_right_down`](Self::forward_right_down) |
/// | [`Body`], of an IMU whose mounting isn't known | [`imu_axes`](Self::imu_axes) |
/// | [`Ecef`] | [`earth_fixed`](Self::earth_fixed) |
/// | One of your own | [`north_east_down`](Self::north_east_down) if it is [`NorthEastDown`], else [`from_si`](Self::from_si) |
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
/// let lever_arm: Vec3<Body, Position> = Vec3::forward_right_down::<length::centimeter>(50.0, -25.0, -100.0);
/// assert_eq!(lever_arm.get::<length::meter>(), Vector3::new(0.5, -0.25, -1.0));
/// ```
///
/// A unit of something else does not compile:
///
/// ```compile_fail,E0308
/// use strapdown::uom::si::angle;
/// use strapdown::{Body, Position, Vec3};
///
/// let lever_arm: Vec3<Body, Position> = Vec3::forward_right_down::<angle::degree>(50.0, -25.0, -100.0);
/// ```
///
/// A velocity over a minute is a displacement, which adds to a position:
///
/// ```
/// use strapdown::Vec3;
/// use strapdown::uom::si::f64::Time;
/// use strapdown::uom::si::{length, time, velocity};
///
/// let position = Vec3::earth_fixed::<length::kilometer>(6378.0, 0.0, 0.0);
/// let velocity = Vec3::earth_fixed::<velocity::meter_per_second>(0.0, 50.0, 0.0);
/// let later = position + velocity * Time::new::<time::second>(60.0);
/// assert_eq!(later, Vec3::earth_fixed::<length::kilometer>(6378.0, 3.0, 0.0));
/// ```
///
/// The velocity itself does not:
///
/// ```compile_fail,E0308
/// use strapdown::Vec3;
/// use strapdown::uom::si::{length, velocity};
///
/// let position = Vec3::earth_fixed::<length::kilometer>(6378.0, 0.0, 0.0);
/// let velocity = Vec3::earth_fixed::<velocity::meter_per_second>(0.0, 50.0, 0.0);
/// let later = position + velocity;
/// ```
///
/// Nor does a vector in another frame:
///
/// ```compile_fail,E0308
/// use strapdown::uom::si::f64::Time;
/// use strapdown::uom::si::{length, time, velocity};
/// use strapdown::{Ned, Vec3};
///
/// let position = Vec3::earth_fixed::<length::kilometer>(6378.0, 0.0, 0.0);
/// let velocity = Vec3::<Ned, _>::north_east_down::<velocity::meter_per_second>(0.0, 50.0, 0.0);
/// let later = position + velocity * Time::new::<time::second>(60.0);
/// ```
///
/// [`Time`]: https://docs.rs/uom/0.38.0/uom/si/f64/type.Time.html
pub struct Vec3<F: Frame, Q: Quantity> {
    /// In the SI unit of `Q`.
    components: Vector3<f64>,
    marker: PhantomData<(F, Q)>,
}

impl<F: NorthEastDown, Q: Quantity> Vec3<F, Q> {
    /// The vector with these components along north, east and down, in the unit `U`.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::uom::si::velocity;
    /// use strapdown::{LinearVelocity, Ned, Vec3};
    ///
    /// // To the south-east, and climbing.
    /// let velocity: Vec3<Ned, LinearVelocity> =
    ///     Vec3::north_east_down::<velocity::kilometer_per_hour>(-30.0, 40.0, -5.0);
    /// ```
    pub fn north_east_down<U: UnitOf<Q>>(north: f64, east: f64, down: f64) -> Self {
        Self::in_unit::<U>(north, east, down)
    }
}

impl<Q: Quantity> Vec3<Body, Q> {
    /// The vector with these components along the axes of a vehicle, in the unit `U`: `forward`, to the
    /// `right`, and `down` through its floor.
    ///
    /// [`imu_axes`](Self::imu_axes) is for the numbers of an IMU whose mounting isn't known.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::Vec3;
    /// use strapdown::uom::si::length;
    ///
    /// // An antenna on the roof, half a metre ahead of the IMU and a metre above it.
    /// let lever_arm = Vec3::forward_right_down::<length::centimeter>(50.0, 0.0, -100.0);
    /// ```
    pub fn forward_right_down<U: UnitOf<Q>>(forward: f64, right: f64, down: f64) -> Self {
        Self::in_unit::<U>(forward, right, down)
    }

    /// The vector with components `x`, `y` and `z` along an IMU's own axes, in the unit `U`.
    ///
    /// This is for data whose body axes are those of the IMU, whichever way it is mounted, such as a
    /// recording that a phone made. The attitude that belongs to them is that of the IMU too. See [`Body`].
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::Vec3;
    /// use strapdown::uom::si::acceleration;
    ///
    /// // At rest on its back, a phone reads 1 g along its z axis, which points out of the screen.
    /// let force = Vec3::imu_axes::<acceleration::meter_per_second_squared>(0.0, 0.0, 9.81);
    /// ```
    pub fn imu_axes<U: UnitOf<Q>>(x: f64, y: f64, z: f64) -> Self {
        Self::in_unit::<U>(x, y, z)
    }
}

impl<Q: Quantity> Vec3<Ecef, Q> {
    /// The vector with components `x`, `y` and `z` along the Earth-fixed axes, in the unit `U`.
    ///
    /// From the Earth's centre, `x` points to where the equator crosses the prime meridian, `y` to the
    /// equator at 90 degrees east, and `z` to the North Pole. So these are not a vehicle's north, east and
    /// down: [`Geodetic::ned_to_ecef`] has the rotation from those.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::Vec3;
    /// use strapdown::uom::si::length;
    ///
    /// let north_pole = Vec3::earth_fixed::<length::kilometer>(0.0, 0.0, 6356.752);
    /// ```
    pub fn earth_fixed<U: UnitOf<Q>>(x: f64, y: f64, z: f64) -> Self {
        Self::in_unit::<U>(x, y, z)
    }
}

impl<F: Frame, Q: Quantity> Vec3<F, Q> {
    /// The vector with components `x`, `y` and `z` along the axes of `F`, in the unit `U`. The public
    /// constructors say which axes those are.
    fn in_unit<U: UnitOf<Q>>(x: f64, y: f64, z: f64) -> Self {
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
    /// This is for constants, for matrix arithmetic and for frames of your own. The other constructors name
    /// the axes and the unit.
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

    /// The Euclidean length, as a single number with its unit.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::Vec3;
    /// use strapdown::uom::si::length;
    ///
    /// let lever_arm = Vec3::forward_right_down::<length::meter>(2.0, -3.0, -6.0);
    /// assert_eq!(lever_arm.norm().get::<length::meter>(), 7.0);
    /// ```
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
        f.write_str("Vec3(")?;
        <[f64; 3]>::from(self.components).fmt(f)?;
        write!(f, " {})", Q::SI_UNIT)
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

/// The attitude of a vehicle as three angles against north, east and down.
///
/// Turn a level vehicle that heads north by the heading about its down axis, then by the pitch about its
/// right axis, and then by the roll about its forward axis. [`Rot::from_roll_pitch_heading`] makes the
/// rotation. The default is level and heading north.
///
/// # Examples
///
/// Each angle has its name and its unit:
///
/// ```
/// use strapdown::RollPitchHeading;
/// use strapdown::uom::si::angle;
/// use strapdown::uom::si::f64::Angle;
///
/// let east = RollPitchHeading {
///     heading: Angle::new::<angle::degree>(90.0),
///     ..RollPitchHeading::default()
/// };
/// ```
///
/// A bare number does not say whether it is in degrees or in radians:
///
/// ```compile_fail,E0308
/// use strapdown::RollPitchHeading;
///
/// let east = RollPitchHeading {
///     heading: 90.0,
///     ..RollPitchHeading::default()
/// };
/// ```
#[derive(Clone, Copy, Default, PartialEq)]
pub struct RollPitchHeading {
    /// About the forward axis, positive with the right side down.
    pub roll: Angle,
    /// The angle of the forward axis above the horizontal.
    pub pitch: Angle,
    /// The direction of the forward axis, from north towards east.
    pub heading: Angle,
}

impl fmt::Debug for RollPitchHeading {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RollPitchHeading")
            .field("roll", &in_degrees(self.roll))
            .field("pitch", &in_degrees(self.pitch))
            .field("heading", &in_degrees(self.heading))
            .finish()
    }
}

/// A number that `{:?}` shows with its unit.
pub(crate) struct Shown(pub f64, pub &'static str);

impl fmt::Debug for Shown {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)?;
        f.write_str(self.1)
    }
}

/// `angle` as `{:?}` shows it: `uom` would print it in radians, and without saying so.
pub(crate) fn in_degrees(angle: Angle) -> Shown {
    Shown(angle.get::<angle::degree>(), "°")
}

/// Up to this cosine of the pitch, the forward axis is vertical as far as rounding can tell.
const VERTICAL: f64 = 1e-12;

/// The rotation that takes vectors resolved in `Source` to vectors resolved in `Target`.
///
/// Rotations compose only where the frames meet: `Rot<B, C> * Rot<A, B>` is a `Rot<A, C>`.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
/// use strapdown::{Body, Ned, RollPitchHeading, Rot, Vec3};
///
/// // A vehicle heading east: a quarter turn about the down axis.
/// let east_heading = RollPitchHeading {
///     heading: Angle::new::<angle::degree>(90.0),
///     ..RollPitchHeading::default()
/// };
/// let attitude = Rot::<Body, Ned>::from_roll_pitch_heading(east_heading);
/// let forward = attitude * Vec3::forward_right_down::<length::meter>(1.0, 0.0, 0.0);
/// let east = Vec3::north_east_down::<length::meter>(0.0, 1.0, 0.0);
/// assert!((forward - east).norm() < Length::new::<length::meter>(1e-15));
/// ```
///
/// A rotation takes only vectors resolved in its source frame, so this compiles:
///
/// ```
/// use strapdown::uom::si::length;
/// use strapdown::{Ecef, Ned, Position, Rot, Vec3};
///
/// fn one_metre_north(to_ecef: Rot<Ned, Ecef>) -> Vec3<Ecef, Position> {
///     to_ecef * Vec3::north_east_down::<length::meter>(1.0, 0.0, 0.0)
/// }
/// ```
///
/// and this does not:
///
/// ```compile_fail,E0277
/// use strapdown::uom::si::length;
/// use strapdown::{Ecef, Ned, Position, Rot, Vec3};
///
/// fn one_metre_ahead(to_ecef: Rot<Ned, Ecef>) -> Vec3<Ecef, Position> {
///     to_ecef * Vec3::forward_right_down::<length::meter>(1.0, 0.0, 0.0)
/// }
/// ```
pub struct Rot<Source: Frame, Target: Frame> {
    quaternion: UnitQuaternion<f64>,
    frames: PhantomData<(Source, Target)>,
}

impl<Local: NorthEastDown> Rot<Body, Local> {
    /// The attitude of a level vehicle that heads north: its forward, right and down axes point north, east and
    /// down.
    ///
    /// # Examples
    ///
    /// A [`NavState`](crate::NavState) holds the attitude against the Earth-fixed axes. [`Geodetic::ned_to_ecef`]
    /// takes it there:
    ///
    /// ```
    /// use strapdown::uom::si::f64::{Angle, Length};
    /// use strapdown::uom::si::{angle, length};
    /// use strapdown::{Body, Ecef, Geodetic, LatitudeLongitude, Rot};
    ///
    /// let place = Geodetic::new(
    ///     LatitudeLongitude {
    ///         latitude: Angle::new::<angle::degree>(45.0),
    ///         longitude: Angle::new::<angle::degree>(-75.0),
    ///     },
    ///     Length::new::<length::meter>(100.0),
    /// )?;
    /// let attitude: Rot<Body, Ecef> = place.ned_to_ecef() * Rot::level_north();
    /// # Ok::<(), strapdown::NavError>(())
    /// ```
    pub fn level_north() -> Self {
        Self::from_raw(UnitQuaternion::identity())
    }

    /// The attitude of a vehicle with these `angles`.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::uom::si::f64::{Angle, Length};
    /// use strapdown::uom::si::{angle, length};
    /// use strapdown::{Body, Ned, RollPitchHeading, Rot, Vec3};
    ///
    /// let east = RollPitchHeading {
    ///     heading: Angle::new::<angle::degree>(90.0),
    ///     ..RollPitchHeading::default()
    /// };
    /// let forward = Vec3::forward_right_down::<length::meter>(1.0, 0.0, 0.0);
    /// let pointed = Rot::<Body, Ned>::from_roll_pitch_heading(east) * forward;
    /// let off = pointed - Vec3::north_east_down::<length::meter>(0.0, 1.0, 0.0);
    /// assert!(off.norm() < Length::new::<length::meter>(1e-15));
    /// ```
    pub fn from_roll_pitch_heading(angles: RollPitchHeading) -> Self {
        let RollPitchHeading { roll, pitch, heading } = angles;
        Self::from_raw(UnitQuaternion::from_euler_angles(
            roll.value,
            pitch.value,
            heading.value,
        ))
    }

    /// The angles of this attitude: roll and heading from -180 to 180 degrees, pitch from -90 to 90.
    ///
    /// With the forward axis straight up or down, roll and heading turn about the same axis, and only one
    /// number is left for both. The heading then comes back as zero and the roll holds the whole turn: straight
    /// up the roll minus the heading that the attitude was made from, straight down their sum. Close to the
    /// vertical, small changes of the attitude move roll and heading a long way. The angles still give the same
    /// attitude again.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::uom::si::angle;
    /// use strapdown::uom::si::f64::Angle;
    /// use strapdown::{Body, Ned, RollPitchHeading, Rot};
    ///
    /// let straight_up = RollPitchHeading {
    ///     roll: Angle::new::<angle::degree>(30.0),
    ///     pitch: Angle::new::<angle::degree>(90.0),
    ///     heading: Angle::new::<angle::degree>(100.0),
    /// };
    /// let found = Rot::<Body, Ned>::from_roll_pitch_heading(straight_up).roll_pitch_heading();
    /// assert_eq!(found.heading.get::<angle::degree>(), 0.0);
    /// assert!((found.roll.get::<angle::degree>() + 70.0).abs() < 1e-9);
    /// ```
    pub fn roll_pitch_heading(self) -> RollPitchHeading {
        let matrix = self.quaternion.to_rotation_matrix();
        // Without its sign, since the pitch is within 90 degrees.
        let cos_pitch = libm::hypot(matrix[(0, 0)], matrix[(1, 0)]);
        let pitch = libm::atan2(-matrix[(2, 0)], cos_pitch);
        // A NaN fails this comparison, so it goes to the second branch and stays a NaN.
        let (roll, heading) = if cos_pitch <= VERTICAL {
            // `-matrix[(2, 0)]` is 1 straight up and -1 straight down.
            (libm::atan2(-matrix[(2, 0)] * matrix[(0, 1)], matrix[(1, 1)]), 0.0)
        } else {
            let roll = libm::atan2(matrix[(2, 1)], matrix[(2, 2)]);
            let (sin_roll, cos_roll) = libm::sincos(roll);
            // With the roll undone, the second column is (-sin heading, cos heading, 0).
            let heading = libm::atan2(
                sin_roll * matrix[(0, 2)] - cos_roll * matrix[(0, 1)],
                cos_roll * matrix[(1, 1)] - sin_roll * matrix[(1, 2)],
            );
            (roll, heading)
        };
        RollPitchHeading {
            roll: Angle::new::<angle::radian>(roll),
            pitch: Angle::new::<angle::radian>(pitch),
            heading: Angle::new::<angle::radian>(heading),
        }
    }
}

impl<F: Frame> Rot<F, F> {
    /// The rotation from a frame to itself, which changes nothing.
    ///
    /// # Examples
    ///
    /// Between two different frames there is none, even if it would fit the type that is asked for:
    ///
    /// ```compile_fail,E0308
    /// use strapdown::{Body, Ecef, Rot};
    ///
    /// let attitude: Rot<Body, Ecef> = Rot::identity();
    /// ```
    ///
    /// [`level_north`](Rot::level_north) is the attitude of a level vehicle that heads north. For two other
    /// frames whose axes point the same way, [`from_raw`](Rot::from_raw) declares that they do.
    pub fn identity() -> Self {
        Self::from_raw(UnitQuaternion::identity())
    }
}

impl<Source: Frame, Target: Frame> Rot<Source, Target> {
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

/// A flat north, east, down frame with a fixed origin.
///
/// Unlike [`Ned`], it does not move with the vehicle: its axes stay those of the origin.
///
/// # On the Earth, or nowhere on it
///
/// [`new`](Self::new) makes a plane that touches the ellipsoid at a place. A robot in a building may not know that
/// place, nor need it. [`local`](Self::local) makes a plane for it that is nowhere on the Earth: the floor of a room, a
/// map, the frame of a motion capture system. Its axes are only called north, east and down. North is where you want
/// it, and down is where things fall.
///
/// **On a local plane, what has [`Ecef`] in its type isn't fixed to the Earth.** A `Vec3<Ecef, Position>` holds
/// coordinates along the axes of the plane, and a `Rot<Body, Ecef>` is the attitude relative to those.
/// [`to_ecef`](Self::to_ecef) and [`to_local`](Self::to_local) only add and subtract the origin.
///
/// A [`PlanarNavigator`](crate::PlanarNavigator) and a [`LocalNavigator`](crate::LocalNavigator) work on such a plane.
/// What needs a place on the Earth doesn't: a [`GnssFix`](crate::GnssFix), an [`Ins`](crate::Ins),
/// [`gravity`](crate::gravity) and [`Geodetic::from_ecef`]. That one refuses coordinates within 50 km of zero, but
/// takes larger ones for a place, so ask [`is_local`](Self::is_local) first.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
/// use strapdown::{Geodetic, LatitudeLongitude, TangentPlane};
///
/// let origin = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(40.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let plane = TangentPlane::new(origin);
/// let height = origin.height() + Length::new::<length::meter>(10.0);
/// let above = Geodetic::new(
///     LatitudeLongitude { latitude: origin.latitude(), longitude: origin.longitude() },
///     height,
/// )?;
/// let local = plane.to_local(&above.to_ecef()).get::<length::meter>();
/// assert!((local.z + 10.0).abs() < 1e-8); // Down is positive.
/// # Ok::<(), strapdown::NavError>(())
/// ```
///
/// A room:
///
/// ```
/// use strapdown::uom::si::length;
/// use strapdown::{TangentPlane, Vec3};
///
/// let room = TangentPlane::local();
/// let door = room.to_ecef(&Vec3::north_east_down::<length::meter>(3.0, -1.5, 0.0));
/// assert_eq!(door, Vec3::earth_fixed::<length::meter>(3.0, -1.5, 0.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TangentPlane {
    origin: Vec3<Ecef, Position>,
    axes: Rot<Ltp, Ecef>,
    /// Whether it is nowhere on the Earth. The axes don't tell: those at the South Pole can be the same.
    is_local: bool,
}

impl TangentPlane {
    /// The tangent plane whose origin is `origin`.
    pub fn new(origin: Geodetic) -> Self {
        Self {
            origin: origin.to_ecef(),
            axes: Rot::from_raw(*origin.ned_to_ecef().raw()),
            is_local: false,
        }
    }

    /// A plane that is [nowhere on the Earth](Self#on-the-earth-or-nowhere-on-it). A position is the same three numbers
    /// on the plane and in [`Ecef`].
    pub fn local() -> Self {
        Self {
            origin: Vec3::zeros(),
            axes: Rot::from_raw(UnitQuaternion::identity()),
            is_local: true,
        }
    }

    /// The same, with its origin at `origin` in a larger local frame, such as a map with several rooms. The axes are
    /// those of that frame.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if `origin` holds a NaN or an infinity.
    pub fn local_at(origin: Vec3<Ecef, Position>) -> Result<Self, NavError> {
        if !is_finite(origin.si()) {
            return Err(NavError::NonFinite {
                what: "origin of the local plane",
            });
        }
        Ok(Self {
            origin,
            ..Self::local()
        })
    }

    /// Whether it is [nowhere on the Earth](Self#on-the-earth-or-nowhere-on-it).
    pub const fn is_local(&self) -> bool {
        self.is_local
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
    use super::{Body, Ecef, Ltp, Ned, RollPitchHeading, Rot, TangentPlane, Vec3};
    use crate::quantity::{AngularRate, LinearVelocity, Position};
    use crate::{Geodetic, LatitudeLongitude, NavError};
    use nalgebra::{UnitQuaternion, Vector3};
    use rand_chacha::ChaCha12Rng;
    use rand_chacha::rand_core::{Rng, SeedableRng};
    use std::format;
    use uom::si::f64::{Angle, Length};
    use uom::si::{angle, length};

    fn degrees(roll: f64, pitch: f64, heading: f64) -> RollPitchHeading {
        RollPitchHeading {
            roll: Angle::new::<angle::degree>(roll),
            pitch: Angle::new::<angle::degree>(pitch),
            heading: Angle::new::<angle::degree>(heading),
        }
    }

    /// The angles in radians, in the order of the fields.
    fn radians(angles: RollPitchHeading) -> [f64; 3] {
        [angles.roll, angles.pitch, angles.heading].map(|angle| angle.get::<angle::radian>())
    }

    /// Where the attitude with `angles` points the body axis `axis`.
    fn pointed(angles: RollPitchHeading, axis: [f64; 3]) -> Vector3<f64> {
        let [x, y, z] = axis;
        (Rot::<Body, Ned>::from_roll_pitch_heading(angles) * Vec3::forward_right_down::<length::meter>(x, y, z))
            .get::<length::meter>()
    }

    /// Checks that the angles read from the attitude with `angles` are finite and give that attitude again.
    fn read_back(angles: RollPitchHeading, tolerance: f64) -> RollPitchHeading {
        let attitude = Rot::<Body, Ned>::from_roll_pitch_heading(angles);
        let found = attitude.roll_pitch_heading();
        assert!(radians(found).iter().all(|angle| angle.is_finite()), "{angles:?}");
        let again = Rot::<Body, Ned>::from_roll_pitch_heading(found);
        let off = (again.raw().to_rotation_matrix().matrix() - attitude.raw().to_rotation_matrix().matrix()).amax();
        assert!(off < tolerance, "{angles:?} came back as {found:?}, {off:e} off");
        found
    }

    fn place(latitude_degrees: f64, longitude_degrees: f64, height_meters: f64) -> Geodetic {
        Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(latitude_degrees),
                longitude: Angle::new::<angle::degree>(longitude_degrees),
            },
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
        let v = Vec3::forward_right_down::<length::meter>(1.0, 2.0, 3.0);
        assert!(((b * a) * v - b * (a * v)).norm().get::<length::meter>() < 1e-14);
        assert!(((b * a).inverse() * ((b * a) * v) - v).norm().get::<length::meter>() < 1e-14);
    }

    #[test]
    fn vector_arithmetic_matches_nalgebra() {
        let a = Vec3::<Ned, Position>::north_east_down::<length::meter>(1.0, 2.0, 3.0);
        let b = Vec3::<Ned, Position>::north_east_down::<length::meter>(-4.0, 5.0, 0.5);
        assert_eq!(a + b, Vec3::north_east_down::<length::meter>(-3.0, 7.0, 3.5));
        assert_eq!(a - b, Vec3::north_east_down::<length::meter>(5.0, -3.0, 2.5));
        assert_eq!(-a, Vec3::north_east_down::<length::meter>(-1.0, -2.0, -3.0));
        assert_eq!(a * 2.0, Vec3::north_east_down::<length::meter>(2.0, 4.0, 6.0));
        assert_eq!(a / 2.0, Vec3::north_east_down::<length::meter>(0.5, 1.0, 1.5));
        let rate = Vec3::<Ned, AngularRate>::from_si(*a.si());
        let turned: Vec3<Ned, LinearVelocity> = rate.cross(b);
        assert_eq!(turned.si(), &Vector3::new(-14.0, -12.5, 13.0));
        let diagonal = Vec3::<Ned, Position>::north_east_down::<length::meter>(2.0, 3.0, 6.0);
        assert_eq!(diagonal.norm(), Length::new::<length::meter>(7.0));
    }

    /// `north_east_down` also serves a local frame that someone else declares.
    #[test]
    fn a_constructor_puts_each_number_on_the_axis_it_names() {
        struct Runway;
        impl super::Frame for Runway {}
        impl super::NorthEastDown for Runway {}
        let meters = Vector3::new(1.0, 2.0, 3.0);
        let runway = Vec3::<Runway, _>::north_east_down::<length::kilometer>(0.001, 0.002, 0.003);
        assert_eq!(runway.si(), &meters);
        let local = Vec3::<Ltp, _>::north_east_down::<length::meter>(1.0, 2.0, 3.0);
        assert_eq!(local.si(), &meters);
        let vehicle = Vec3::forward_right_down::<length::meter>(1.0, 2.0, 3.0);
        assert_eq!(vehicle.si(), &meters);
        assert_eq!(Vec3::imu_axes::<length::meter>(1.0, 2.0, 3.0), vehicle);
        assert_eq!(Vec3::earth_fixed::<length::meter>(1.0, 2.0, 3.0).si(), &meters);
    }

    #[test]
    fn what_is_printed_says_its_unit() {
        let angles = degrees(10.5, -20.0, 130.0);
        assert_eq!(
            format!("{angles:?}"),
            "RollPitchHeading { roll: 10.5°, pitch: -20°, heading: 130° }"
        );
        let position = Vec3::earth_fixed::<length::kilometer>(1.0, -0.5, f64::NAN);
        assert_eq!(format!("{position:?}"), "Vec3([1000.0, -500.0, NaN] m)");
        let rate = Vec3::<Body, AngularRate>::from_si(Vector3::new(0.0, 0.25, 1.0));
        assert_eq!(format!("{rate:.1?}"), "Vec3([0.0, 0.2, 1.0] rad/s)");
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
        let v = Vec3::forward_right_down::<length::meter>(1.0, 2.0, 3.0);
        assert_eq!(Rot::<Body, Body>::identity() * v, v);
    }

    #[test]
    fn level_and_north_is_the_attitude_whose_angles_are_all_zero() {
        let expected = Rot::<Body, Ned>::from_roll_pitch_heading(RollPitchHeading::default());
        assert_eq!(Rot::<Body, Ned>::level_north(), expected);
        let v = Vec3::forward_right_down::<length::meter>(1.0, 2.0, 3.0);
        assert_eq!(
            Rot::<Body, Ltp>::level_north() * v,
            Vec3::north_east_down::<length::meter>(1.0, 2.0, 3.0)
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
            Vec3::<Ltp, Position>::north_east_down::<length::meter>(100e3, 0.0, 0.0),
            Vec3::north_east_down::<length::meter>(-60e3, 80e3, -500.0),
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
        let above = Geodetic::new(
            LatitudeLongitude {
                latitude: origin.latitude(),
                longitude: origin.longitude(),
            },
            height,
        )
        .unwrap();
        let local = plane.to_local(&above.to_ecef());
        assert!(
            (local - Vec3::north_east_down::<length::meter>(0.0, 0.0, -10.0))
                .norm()
                .get::<length::meter>()
                < 1e-8
        );
    }

    #[test]
    fn positions_on_a_local_plane_are_its_coordinates() {
        let plane = TangentPlane::local();
        let point = [1.25, -3.5, 0.1];
        let on_plane = Vec3::<Ltp, Position>::from_si(point.into());
        assert_eq!(plane.to_ecef(&on_plane).si(), on_plane.si());
        assert_eq!(plane.to_local(&plane.to_ecef(&on_plane)), on_plane);

        let origin = Vec3::from_si([10.0, 20.0, -4.0].into());
        let moved = TangentPlane::local_at(origin).unwrap();
        assert_eq!(moved.to_ecef(&Vec3::zeros()), origin);
        assert_eq!(moved.axes(), plane.axes());
        assert_eq!(*moved.to_ecef(&on_plane).si(), origin.si() + on_plane.si());
        assert_eq!(TangentPlane::local_at(Vec3::zeros()), Ok(plane));
    }

    /// The axes don't tell: at the South Pole, they are those of a local plane.
    #[test]
    fn only_a_plane_without_a_place_is_local() {
        let pole = TangentPlane::new(place(-90.0, 0.0, 0.0));
        let same_origin = TangentPlane::local_at(pole.to_ecef(&Vec3::zeros())).unwrap();
        assert!((pole.axes().raw().angle_to(same_origin.axes().raw())) < 1e-15);
        assert!(!pole.is_local());
        assert!(same_origin.is_local() && TangentPlane::local().is_local());
        assert_ne!(pole, same_origin);
    }

    #[test]
    fn a_local_plane_needs_a_finite_origin() {
        let origin = Vec3::from_si([0.0, f64::NAN, 0.0].into());
        let what = "origin of the local plane";
        assert_eq!(TangentPlane::local_at(origin), Err(NavError::NonFinite { what }));
    }

    #[test]
    fn heading_turns_right_pitch_lifts_the_nose_and_roll_lowers_the_right_side() {
        for (angles, axis, expected) in [
            (degrees(0.0, 0.0, 90.0), [1.0, 0.0, 0.0], Vector3::new(0.0, 1.0, 0.0)),
            (degrees(0.0, 90.0, 0.0), [1.0, 0.0, 0.0], Vector3::new(0.0, 0.0, -1.0)),
            (degrees(90.0, 0.0, 0.0), [0.0, 1.0, 0.0], Vector3::new(0.0, 0.0, 1.0)),
        ] {
            assert!((pointed(angles, axis) - expected).amax() < 1e-15, "{angles:?}");
        }
    }

    #[test]
    fn an_attitude_with_a_nan_has_no_angles() {
        let from_angles = Rot::<Body, Ned>::from_roll_pitch_heading(degrees(f64::NAN, 0.0, 0.0));
        let raw = UnitQuaternion::new_unchecked(nalgebra::Quaternion::new(1.0, 0.0, f64::NAN, 0.0));
        for attitude in [from_angles, Rot::from_raw(raw)] {
            let found = attitude.roll_pitch_heading();
            assert!(radians(found).iter().all(|angle| angle.is_nan()), "{found:?}");
        }
    }

    #[test]
    fn angles_come_back() {
        let angles = degrees(10.0, -20.0, 130.0);
        let back = Rot::<Body, Ned>::from_roll_pitch_heading(angles).roll_pitch_heading();
        for (found, expected) in radians(back).into_iter().zip(radians(angles)) {
            assert!((found - expected).abs() < 1e-15, "{back:?}");
        }
    }

    #[test]
    fn an_attitude_has_the_bits_of_the_quaternion_of_the_same_angles() {
        let mut rng = ChaCha12Rng::seed_from_u64(1);
        for _ in 0..1000 {
            // The top 53 bits, as a number from -4 to 4.
            let [roll, pitch, heading] = [(); 3].map(|()| (rng.next_u64() >> 11) as f64 / (1_u64 << 50) as f64 - 4.0);
            let angles = RollPitchHeading {
                roll: Angle::new::<angle::radian>(roll),
                pitch: Angle::new::<angle::radian>(pitch),
                heading: Angle::new::<angle::radian>(heading),
            };
            let found = Rot::<Body, Ltp>::from_roll_pitch_heading(angles);
            let expected = UnitQuaternion::from_euler_angles(roll, pitch, heading);
            let bits = |turn: &UnitQuaternion<f64>| turn.coords.map(f64::to_bits);
            assert_eq!(bits(found.raw()), bits(&expected), "{roll} {pitch} {heading}");
        }
    }

    /// Straight up, only roll minus heading turns the body, and straight down only their sum.
    #[test]
    fn straight_up_or_down_the_heading_is_zero_and_the_roll_holds_the_turn() {
        for (pitch, roll, heading, whole) in [
            (90.0, 0.0, 0.0, 0.0),
            (90.0, 30.0, 100.0, -70.0),
            (90.0, -170.0, 50.0, 140.0),
            (-90.0, 30.0, 100.0, 130.0),
            (-90.0, 100.0, 120.0, -140.0),
        ] {
            let found = read_back(degrees(roll, pitch, heading), 1e-12);
            for (found, expected) in radians(found).into_iter().zip(radians(degrees(whole, pitch, 0.0))) {
                assert!((found - expected).abs() < 1e-12, "{roll} {pitch} {heading}: {found}");
            }
        }
    }

    /// Rounding swamps the textbook formulas here.
    #[test]
    fn angles_near_straight_up_or_down_give_the_same_attitude_again() {
        for short in [1e-1, 6e-2, 5e-2, 1e-3, 1e-6, 1e-9, 1e-11, 1e-13, 1e-15, 0.0] {
            for pitch in [90.0 - short, -90.0 + short] {
                for (roll, heading) in [(0.0, 0.0), (30.0, 100.0), (-170.0, -95.0), (90.0, 180.0)] {
                    read_back(degrees(roll, pitch, heading), 1e-11);
                }
            }
        }
    }
}
