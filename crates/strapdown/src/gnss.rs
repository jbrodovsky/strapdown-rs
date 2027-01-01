//! GNSS fixes, and what a filter predicts each part of one to be.
//!
//! A fix is of the receiver's antenna, which sits at a lever arm from the point the navigation
//! state describes. Each part of a fix has its own `estimate` measurement model, so that its
//! normalised innovation squared has as many degrees of freedom as the part has numbers:
//! [`PositionModel`] three, or [`GroundPositionModel`] two if the receiver doesn't know its height,
//! [`VelocityModel`] three and [`GroundVelocityModel`] two. Phones report speed and bearing but no
//! vertical speed, and so give only the last kind of velocity.
//!
//! `estimate` calculates with plain numbers, so those that a model gives it are in SI units: a velocity in
//! m/s and its noise in (m/s)^2, and the noise of a position in m^2. The Jacobians are with respect to the
//! error state of [`NavState`].

use core::marker::PhantomData;

use estimate::FilterError;
use estimate::manifold::{Manifold, Tangent};
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Const, Matrix2, Matrix2x3, Matrix3, RealField, SMatrix, Vector2, Vector3};
use uom::si::f64::{Length, Time, Velocity};

use crate::process::attitude_matrix;
use crate::state::{Groups, narrow, wide};
use crate::{
    AngularRate, Body, Covariance, Ecef, Geodetic, LinearAcceleration, LinearVelocity, NavError, NavState, Ned,
    Position, PositionFix, Quantity, Vec3, earth_rate,
};

/// What a GNSS receiver reports at one time.
///
/// Its covariances must be symmetric and positive definite. An [`Ins`](crate::Ins) refuses a fix with any
/// other. It leaves room for rounding: the two elements that a pair of axes has may differ by a millionth of
/// the product of the two standard deviations.
///
/// A covariance that was calculated in `f32` can be further from symmetric than that. Average it with its
/// transpose first.
///
/// # Examples
///
/// Many receivers give an accuracy for each part of a fix:
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length, Velocity};
/// use strapdown::uom::si::{angle, length, velocity};
/// use strapdown::{Covariance, FixVelocity, Geodetic, GnssFix, LatitudeLongitude};
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(40.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let fix = GnssFix {
///     position: place.to_ecef(),
///     // The third is that of the height.
///     position_covariance: Covariance::from_standard_deviations::<length::meter>([4.0, 4.0, 6.0]),
///     has_height: true,
///     velocity: FixVelocity::Ground {
///         north: Velocity::new::<velocity::kilometer_per_hour>(-30.0),
///         east: Velocity::new::<velocity::kilometer_per_hour>(40.0),
///         covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.5, 0.5]),
///     },
/// };
/// # Ok::<(), strapdown::NavError>(())
/// ```
///
/// Others give a covariance. This one is from a receiver that calculates in `f32`, and its two halves
/// differ a little:
///
/// ```
/// use strapdown::nalgebra::Matrix3;
/// use strapdown::uom::si::length;
/// use strapdown::{Covariance, Ned, Position};
///
/// // In m^2, along north, east and down.
/// let reported = Matrix3::<f32>::new(4.0, 1.000_01, 0.0, 1.0, 4.0, 0.0, 0.0, 0.0, 9.0).cast::<f64>();
/// let covariance = Covariance::<Ned, Position>::new::<length::meter>((reported + reported.transpose()) / 2.0);
/// assert_eq!(covariance.si(), &covariance.si().transpose());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GnssFix {
    /// The antenna's position along the Earth-fixed axes. [`Geodetic::to_ecef`] gives it.
    pub position: Vec3<Ecef, Position>,
    /// The covariance of the position along north, east and down at the fix.
    pub position_covariance: Covariance<Ned, Position>,
    /// Whether the receiver knows its height. Some report a place without one, such as one that sees too few satellites.
    ///
    /// If this is false, the height of [`position`](Self::position) is only a stand-in, and the covariance needs
    /// good numbers only for north and east. The stand-in must be finite, so that the fix has a latitude. An
    /// [`Ins`](crate::Ins) then fuses the place alone, and the height stays what its other sensors make it. A stand-in
    /// that is fused won't do, however large its deviation: an hour of zeros with one of 1000 m pulls like a single fix
    /// with one of 16 m.
    pub has_height: bool,
    /// The antenna's velocity, if the receiver reports one. [`FixVelocity`] says along which axes it is.
    pub velocity: FixVelocity,
}

impl GnssFix {
    /// Whether the receiver states this fix to be better than `deviation` along some direction. The one along down doesn't
    /// matter for a fix without a height.
    ///
    /// A filter with [states](crate::NavState::gnss_error) for an error of the receiver that lasts takes such a fix to be
    /// worse than the receiver says, if `deviation` is that of the lasting error. More than a few such fixes mean that
    /// [`BlockNoise::gnss_error`](crate::BlockNoise::gnss_error) is too large for the receiver.
    pub fn states_less_than(&self, deviation: Length) -> bool {
        self.smallest_variance() < deviation.value * deviation.value
    }

    /// The smallest variance that the receiver states along any direction, without that along down if there is no height.
    pub(crate) fn smallest_variance(&self) -> f64 {
        let stated = self.position_covariance.si();
        if self.has_height {
            return stated.symmetric_eigenvalues().min();
        }
        let level = stated.fixed_view::<2, 2>(0, 0).into_owned();
        level.symmetric_eigenvalues().min()
    }

    /// Checks that the fix has finite numbers, covariances that can be one, and a latitude. The error names the
    /// part of the fix.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        let (position_covariance_finite, position_covariance_possible) = self.check_position_covariance();
        let (velocity_finite, velocity_covariance_finite, velocity_covariance_possible) = match &self.velocity {
            FixVelocity::None => (true, true, true),
            FixVelocity::Ground {
                north,
                east,
                covariance,
            } => (
                north.value.is_finite() && east.value.is_finite(),
                is_finite(covariance.si()),
                is_covariance(covariance.si()),
            ),
            FixVelocity::Full { velocity, covariance } => (
                is_finite(velocity.si()),
                is_finite(covariance.si()),
                is_covariance(covariance.si()),
            ),
        };
        for (finite, what) in [
            (is_finite(self.position.si()), "gnss position"),
            (position_covariance_finite, "gnss position covariance"),
            (velocity_finite, "gnss velocity"),
            (velocity_covariance_finite, "gnss velocity covariance"),
        ] {
            if !finite {
                return Err(NavError::NonFinite { what });
            }
        }
        for (possible, what) in [
            (position_covariance_possible, "gnss position covariance"),
            (velocity_covariance_possible, "gnss velocity covariance"),
        ] {
            if !possible {
                return Err(NavError::Invalid { what });
            }
        }
        Geodetic::from_ecef(&self.position).map(|_| ())
    }

    /// Whether the covariance of the position is finite, and whether it can be one. Without a height, only the part for
    /// north and east is used.
    fn check_position_covariance(&self) -> (bool, bool) {
        let covariance = self.position_covariance.si();
        if self.has_height {
            return (is_finite(covariance), is_covariance(covariance));
        }
        let place = covariance.fixed_view::<2, 2>(0, 0).into_owned();
        (is_finite(&place), is_covariance(&place))
    }
}

/// The velocity part of a [`GnssFix`]: the antenna's velocity relative to the Earth.
///
/// # Examples
///
/// A receiver gives all three components along north, east and down. The place of the fix turns them into the
/// Earth-fixed axes:
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length, velocity};
/// use strapdown::{Covariance, FixVelocity, Geodetic, LatitudeLongitude, Vec3};
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(40.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let velocity = FixVelocity::Full {
///     velocity: place.ned_to_ecef() * Vec3::north_east_down::<velocity::meter_per_second>(10.0, 0.0, 0.0),
///     covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.5, 0.5, 1.0]),
/// };
/// # Ok::<(), strapdown::NavError>(())
/// ```
///
/// Without that turn, it does not compile:
///
/// ```compile_fail,E0277
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length, velocity};
/// use strapdown::{Covariance, FixVelocity, Geodetic, LatitudeLongitude, Vec3};
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(40.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let velocity = FixVelocity::Full {
///     velocity: Vec3::north_east_down::<velocity::meter_per_second>(10.0, 0.0, 0.0),
///     covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.5, 0.5, 1.0]),
/// };
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FixVelocity {
    /// The receiver reports no velocity.
    None,
    /// Speed over the ground only, as from a speed and a bearing.
    Ground {
        /// The velocity to the north.
        north: Velocity,
        /// The velocity to the east.
        east: Velocity,
        /// The covariance of the velocity along north and east.
        covariance: Covariance<Ned, LinearVelocity, 2>,
    },
    /// All three components.
    Full {
        /// The velocity along the Earth-fixed axes, not along north, east and down as receivers give it. The
        /// examples show how to turn one.
        velocity: Vec3<Ecef, LinearVelocity>,
        /// The covariance of the velocity along north, east and down at the fix.
        covariance: Covariance<Ned, LinearVelocity>,
    },
}

/// A measured position: what [`PositionModel`] predicts.
///
/// The position stays in `f64` and the error is in the filter's scalar type `T`, so that an
/// `f32` filter subtracts the large coordinates before it rounds.
///
/// # Examples
///
/// ```
/// use strapdown::estimate::manifold::Manifold;
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
/// use strapdown::{EcefPoint, Geodetic, LatitudeLongitude, Vec3};
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(40.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let here = place.to_ecef();
/// let first: EcefPoint<f32> = EcefPoint::new(here);
/// let second = EcefPoint::new(here + Vec3::earth_fixed::<length::meter>(0.001, 0.0, 0.0));
/// assert!((second.boxminus(&first).x - 0.001).abs() < 1e-6);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EcefPoint<T: RealField + Copy> {
    /// The position.
    pub position: Vec3<Ecef, Position>,
    scalar: PhantomData<T>,
}

impl<T: RealField + Copy> EcefPoint<T> {
    /// The measurement that the position is `position`.
    pub const fn new(position: Vec3<Ecef, Position>) -> Self {
        Self {
            position,
            scalar: PhantomData,
        }
    }
}

impl<T: RealField + Copy> Manifold for EcefPoint<T> {
    type Scalar = T;
    type Dim = Const<3>;

    fn boxplus(&self, delta: &Tangent<Self>) -> Self {
        Self::new(self.position + Vec3::from_si(delta.map(wide)))
    }

    fn boxminus(&self, base: &Self) -> Tangent<Self> {
        (self.position - base.position).si().map(narrow)
    }
}

/// Predicts the position of a fix: that of the antenna.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositionModel<T: RealField + Copy> {
    /// From the point the state describes to the antenna, along the body axes.
    lever_arm: Arm,
    /// The covariance of the measured position, in m^2, along the Earth-fixed axes.
    noise: Matrix3<T>,
    stated: Covariance<Ned, Position>,
}

impl<T: RealField + Copy> PositionModel<T> {
    /// The model of the position of `fix`, from an antenna at `lever_arm`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if the fix's position holds a NaN or an infinity, and
    /// [`NavError::NearEarthCentre`] if it is within 50 km of the Earth's centre.
    pub fn new(fix: &GnssFix, lever_arm: Vec3<Body, Position>) -> Result<Self, NavError> {
        Self::at(&fix.position, &fix.position_covariance, Arm::of_gnss(lever_arm))
    }

    /// The model of a position from any other source, of the point at `lever_arm`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if the position holds a NaN or an infinity, and
    /// [`NavError::NearEarthCentre`] if it is within 50 km of the Earth's centre.
    pub fn of_other(fix: &PositionFix) -> Result<Self, NavError> {
        Self::at(&fix.position, &fix.covariance, Arm::fixed(fix.lever_arm))
    }

    /// The model of a `position` with this `covariance`, of the point at `lever_arm`.
    fn at(
        position: &Vec3<Ecef, Position>,
        covariance: &Covariance<Ned, Position>,
        lever_arm: Arm,
    ) -> Result<Self, NavError> {
        Ok(Self {
            lever_arm,
            noise: ned_covariance_in_ecef(position, covariance)?.si().map(narrow),
            stated: *covariance,
        })
    }

    /// The same model of a position that its source states to be this uncertain. An [`Ins`](crate::Ins) may fuse it with another covariance,
    /// because it knows more of the errors.
    pub(crate) const fn stated_as(mut self, covariance: Covariance<Ned, Position>) -> Self {
        self.stated = covariance;
        self
    }

    /// How uncertain the position is as its source states it, whatever a filter makes of that.
    pub const fn stated_covariance(&self) -> &Covariance<Ned, Position> {
        &self.stated
    }
}

/// Predicts where the antenna is over the ground, for a fix [without a height](GnssFix::has_height).
///
/// It predicts how far north and east of the fix the antenna is, in metres. What was measured is zero for both.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundPositionModel<T: RealField + Copy> {
    /// From the point the state describes to the antenna, along the body axes.
    lever_arm: Arm,
    /// The place that the receiver reports, at any height.
    place: Vec3<Ecef, Position>,
    /// Takes a distance along the Earth-fixed axes to its components north and east at that place.
    north_east: Matrix2x3<f64>,
    /// The covariance of the measured place, in m^2, along north and east.
    noise: Matrix2<T>,
    stated: Covariance<Ned, Position>,
}

impl<T: RealField + Copy> GroundPositionModel<T> {
    /// The model of the place of `fix`, from an antenna at `lever_arm`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if the fix's position holds a NaN or an infinity, and
    /// [`NavError::NearEarthCentre`] if it is within 50 km of the Earth's centre.
    pub fn new(fix: &GnssFix, lever_arm: Vec3<Body, Position>) -> Result<Self, NavError> {
        Ok(Self {
            lever_arm: Arm::of_gnss(lever_arm),
            place: fix.position,
            north_east: north_east_at(&Geodetic::from_ecef(&fix.position)?),
            noise: fix
                .position_covariance
                .si()
                .fixed_view::<2, 2>(0, 0)
                .into_owned()
                .map(narrow),
            stated: fix.position_covariance,
        })
    }

    /// As [`PositionModel::stated_as`].
    pub(crate) const fn stated_as(mut self, covariance: Covariance<Ned, Position>) -> Self {
        self.stated = covariance;
        self
    }

    /// As [`PositionModel::stated_covariance`]. Only north and east count.
    pub const fn stated_covariance(&self) -> &Covariance<Ned, Position> {
        &self.stated
    }
}

/// Predicts all three components of the antenna's velocity, in m/s along the Earth-fixed axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VelocityModel<T: RealField + Copy> {
    /// From the point the state describes to the antenna, along the body axes.
    lever_arm: Arm,
    /// What the gyroscope reads at the fix: relative to inertial space, with its bias.
    rate: Vec3<Body, AngularRate>,
    /// Of the vehicle, for a state with a delay.
    acceleration: Vec3<Ecef, LinearAcceleration>,
    /// The covariance of the measured velocity, in (m/s)^2, along the Earth-fixed axes.
    noise: Matrix3<T>,
}

impl<T: RealField + Copy> VelocityModel<T> {
    /// The model of a [`FixVelocity::Full`] velocity with `covariance`, measured at `fix_position` by the antenna of the
    /// GNSS receiver at `lever_arm` while the gyroscope reads `rate`. A state with a
    /// [block](crate::blocks::GNSS_LEVER_ARM) for the error of that lever arm adds it, as [`PositionModel::new`] does.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if `fix_position` holds a NaN or an infinity, and
    /// [`NavError::NearEarthCentre`] if it is within 50 km of the Earth's centre.
    pub fn new(
        fix_position: &Vec3<Ecef, Position>,
        covariance: &Covariance<Ned, LinearVelocity>,
        lever_arm: Vec3<Body, Position>,
        rate: Vec3<Body, AngularRate>,
    ) -> Result<Self, NavError> {
        Self::at(fix_position, covariance, Arm::of_gnss(lever_arm), rate)
    }

    /// As [`new`](Self::new), for a velocity from any other source than the GNSS receiver, of the point at `lever_arm`:
    /// no state corrects that lever arm.
    ///
    /// # Errors
    ///
    /// Those of [`new`](Self::new).
    pub fn of_other(
        position: &Vec3<Ecef, Position>,
        covariance: &Covariance<Ned, LinearVelocity>,
        lever_arm: Vec3<Body, Position>,
        rate: Vec3<Body, AngularRate>,
    ) -> Result<Self, NavError> {
        Self::at(position, covariance, Arm::fixed(lever_arm), rate)
    }

    /// The model of a velocity with this `covariance`, of the point at `lever_arm`.
    fn at(
        position: &Vec3<Ecef, Position>,
        covariance: &Covariance<Ned, LinearVelocity>,
        lever_arm: Arm,
        rate: Vec3<Body, AngularRate>,
    ) -> Result<Self, NavError> {
        Ok(Self {
            lever_arm,
            rate,
            acceleration: Vec3::zeros(),
            noise: ned_covariance_in_ecef(position, covariance)?.si().map(narrow),
        })
    }

    /// The same model for a vehicle with this `acceleration` relative to the Earth. Only a state with the
    /// [delay of the GNSS receiver](NavState::gnss_delay) needs it: the velocity was another one that long ago. Without it, the
    /// model takes the velocity for constant.
    #[must_use]
    pub const fn with_acceleration(self, acceleration: Vec3<Ecef, LinearAcceleration>) -> Self {
        Self { acceleration, ..self }
    }
}

/// Predicts the antenna's velocity to the north and to the east, in m/s.
///
/// The axes are those at the antenna's predicted position. If that has no latitude, being within
/// 50 km of the Earth's centre or not finite, the prediction is NaN and the Jacobian is an error,
/// so the filter refuses the update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundVelocityModel<T: RealField + Copy> {
    /// From the point the state describes to the antenna, along the body axes.
    lever_arm: Arm,
    /// What the gyroscope reads at the fix: relative to inertial space, with its bias.
    rate: Vec3<Body, AngularRate>,
    /// Of the vehicle, for a state with a delay.
    acceleration: Vec3<Ecef, LinearAcceleration>,
    /// The covariance of the measured velocity, in (m/s)^2, along north and east.
    noise: Matrix2<T>,
}

impl<T: RealField + Copy> GroundVelocityModel<T> {
    /// The model of a [`FixVelocity::Ground`] velocity with `covariance`, measured by the antenna of the GNSS receiver
    /// at `lever_arm` while the gyroscope reads `rate`. As [`VelocityModel::new`], it takes a state's error of that
    /// lever arm.
    pub fn new(
        covariance: &Covariance<Ned, LinearVelocity, 2>,
        lever_arm: Vec3<Body, Position>,
        rate: Vec3<Body, AngularRate>,
    ) -> Self {
        Self {
            lever_arm: Arm::of_gnss(lever_arm),
            rate,
            acceleration: Vec3::zeros(),
            noise: covariance.si().map(narrow),
        }
    }

    /// As [`new`](Self::new), for a velocity from any other source than the GNSS receiver.
    pub fn of_other(
        covariance: &Covariance<Ned, LinearVelocity, 2>,
        lever_arm: Vec3<Body, Position>,
        rate: Vec3<Body, AngularRate>,
    ) -> Self {
        Self {
            lever_arm: Arm::fixed(lever_arm),
            rate,
            acceleration: Vec3::zeros(),
            noise: covariance.si().map(narrow),
        }
    }

    /// The same model for a vehicle with this `acceleration` relative to the Earth. Only a state with the
    /// [delay of the GNSS receiver](NavState::gnss_delay) needs it: the velocity was another one that long ago. Without it, the
    /// model takes the velocity for constant.
    #[must_use]
    pub const fn with_acceleration(self, acceleration: Vec3<Ecef, LinearAcceleration>) -> Self {
        Self { acceleration, ..self }
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> MeasurementModel<NavState<T, E, N, B>>
    for PositionModel<T>
{
    type Z = EcefPoint<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> GaussianMeasurement<NavState<T, E, N, B>>
    for PositionModel<T>
{
    fn observe(&self, state: &NavState<T, E, N, B>) -> EcefPoint<T> {
        EcefPoint::new(antenna_position(state, self.lever_arm))
    }

    fn measurement_noise(&self, _: &NavState<T, E, N, B>) -> Matrix3<T> {
        self.noise
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> LinearizeMeasurement<NavState<T, E, N, B>>
    for PositionModel<T>
{
    fn observation_jacobian(&self, state: &NavState<T, E, N, B>) -> Result<SMatrix<T, 3, N>, FilterError> {
        Ok(position_jacobian(state, self.lever_arm).map(narrow))
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> MeasurementModel<NavState<T, E, N, B>>
    for GroundPositionModel<T>
{
    type Z = Vector2<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> GaussianMeasurement<NavState<T, E, N, B>>
    for GroundPositionModel<T>
{
    fn observe(&self, state: &NavState<T, E, N, B>) -> Vector2<T> {
        let from_fix = antenna_position(state, self.lever_arm) - self.place;
        (self.north_east * from_fix.si()).map(narrow)
    }

    fn measurement_noise(&self, _: &NavState<T, E, N, B>) -> Matrix2<T> {
        self.noise
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> LinearizeMeasurement<NavState<T, E, N, B>>
    for GroundPositionModel<T>
{
    fn observation_jacobian(&self, state: &NavState<T, E, N, B>) -> Result<SMatrix<T, 2, N>, FilterError> {
        Ok((self.north_east * position_jacobian(state, self.lever_arm)).map(narrow))
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> MeasurementModel<NavState<T, E, N, B>>
    for VelocityModel<T>
{
    type Z = Vector3<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> GaussianMeasurement<NavState<T, E, N, B>>
    for VelocityModel<T>
{
    fn observe(&self, state: &NavState<T, E, N, B>) -> Vector3<T> {
        antenna_velocity(state, self.lever_arm, self.rate, self.acceleration)
            .si()
            .map(narrow)
    }

    fn measurement_noise(&self, _: &NavState<T, E, N, B>) -> Matrix3<T> {
        self.noise
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> LinearizeMeasurement<NavState<T, E, N, B>>
    for VelocityModel<T>
{
    fn observation_jacobian(&self, state: &NavState<T, E, N, B>) -> Result<SMatrix<T, 3, N>, FilterError> {
        Ok(velocity_jacobian(state, self.lever_arm, self.rate, self.acceleration).map(narrow))
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> MeasurementModel<NavState<T, E, N, B>>
    for GroundVelocityModel<T>
{
    type Z = Vector2<T>;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> GaussianMeasurement<NavState<T, E, N, B>>
    for GroundVelocityModel<T>
{
    fn observe(&self, state: &NavState<T, E, N, B>) -> Vector2<T> {
        north_east_rows(state, self.lever_arm).map_or_else(
            || Vector2::repeat(narrow(f64::NAN)),
            |rows| (rows * antenna_velocity(state, self.lever_arm, self.rate, self.acceleration).si()).map(narrow),
        )
    }

    fn measurement_noise(&self, _: &NavState<T, E, N, B>) -> Matrix2<T> {
        self.noise
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> LinearizeMeasurement<NavState<T, E, N, B>>
    for GroundVelocityModel<T>
{
    fn observation_jacobian(&self, state: &NavState<T, E, N, B>) -> Result<SMatrix<T, 2, N>, FilterError> {
        // The dependence of the axes on position is left out. Moving north turns them by 1/R, about
        // 1 part in 6 million per metre. Moving east turns them by about tan(latitude)/R, which is
        // no more than that up to 45 degrees but grows without limit towards the poles.
        let rows = north_east_rows(state, self.lever_arm).ok_or(FilterError::NonFinite)?;
        Ok((rows * velocity_jacobian(state, self.lever_arm, self.rate, self.acceleration)).map(narrow))
    }
}

/// `covariance`, given along north, east and down at `position`, along the Earth-fixed axes.
pub(crate) fn ned_covariance_in_ecef<Q: Quantity>(
    position: &Vec3<Ecef, Position>,
    covariance: &Covariance<Ned, Q>,
) -> Result<Covariance<Ecef, Q>, NavError> {
    Ok(Geodetic::from_ecef(position)?.ned_to_ecef() * *covariance)
}

/// Where an antenna is against the IMU, and whether it is that of the GNSS receiver.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Arm {
    /// The lever arm that the settings or the fix give.
    stated: Vec3<Body, Position>,
    /// Whether a state's [error of the GNSS lever arm](NavState::gnss_lever_arm) counts for it.
    is_of_gnss: bool,
}

impl Arm {
    /// The antenna of the GNSS receiver.
    const fn of_gnss(stated: Vec3<Body, Position>) -> Self {
        Self {
            stated,
            is_of_gnss: true,
        }
    }

    /// Another antenna or sensor, whose lever arm no state corrects.
    const fn fixed(stated: Vec3<Body, Position>) -> Self {
        Self {
            stated,
            is_of_gnss: false,
        }
    }

    /// The lever arm for a filter at `state`: with the error that the state has for it, if it has one.
    fn at<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        &self,
        state: &NavState<T, E, N, B>,
    ) -> Vec3<Body, Position> {
        match state.gnss_lever_arm() {
            Some(error) if self.is_of_gnss => self.stated + error,
            _ => self.stated,
        }
    }

    /// The [lasting error](NavState::gnss_error) of the receiver's positions at `state`, along the axes of the Earth.
    /// Zero for another antenna, in a state without it, and where there is no north.
    fn lasting_error<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        &self,
        state: &NavState<T, E, N, B>,
    ) -> Vec3<Ecef, Position> {
        // The place is looked up only by a state that has the error: it costs thousands of instructions.
        let error = state.gnss_error().filter(|_| self.is_of_gnss);
        let along_earth = error.and_then(|error| Some((error, Geodetic::from_ecef(&state.position).ok()?)));
        along_earth.map_or_else(Vec3::zeros, |(error, place)| place.ned_to_ecef() * error)
    }

    /// The [delay](NavState::gnss_delay) of the receiver at `state`. `None` for another antenna and in a state without it.
    fn delay<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        &self,
        state: &NavState<T, E, N, B>,
    ) -> Option<Time> {
        state.gnss_delay().filter(|_| self.is_of_gnss)
    }

    /// Where the delay is in a state with `N` dimensions and the blocks of `B`, if it counts for this antenna.
    const fn delay_column<const N: usize, const B: u32>(&self) -> Option<usize> {
        if self.is_of_gnss {
            Groups::chosen::<N, B>().gnss_delay
        } else {
            None
        }
    }

    /// Where the states of the lasting error begin in a state with `N` dimensions and the blocks of `B`, if they count
    /// for this antenna.
    const fn lasting_column<const N: usize, const B: u32>(&self) -> Option<usize> {
        if self.is_of_gnss {
            Groups::chosen::<N, B>().gnss_error
        } else {
            None
        }
    }

    /// Where the states of the error begin in a state with `N` dimensions and the blocks of `B`, if they count for this
    /// antenna.
    const fn column<const N: usize, const B: u32>(&self) -> Option<usize> {
        if self.is_of_gnss {
            Groups::chosen::<N, B>().lever_arm
        } else {
            None
        }
    }
}

/// The position of an antenna at `lever_arm` now, with the lasting error of the receiver.
fn position_now<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    lever_arm: Arm,
) -> Vec3<Ecef, Position> {
    state.position + state.attitude * lever_arm.at(state) + lever_arm.lasting_error(state)
}

/// The position of an antenna at `lever_arm`, as a receiver with the delay of the state reports it.
fn antenna_position<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    lever_arm: Arm,
) -> Vec3<Ecef, Position> {
    let now = position_now(state, lever_arm);
    // The end of the lever arm has moved a little otherwise than the vehicle, by millimetres.
    lever_arm.delay(state).map_or(now, |delay| now - state.velocity * delay)
}

/// The derivative of [`antenna_position`] with respect to the error state.
fn position_jacobian<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    lever_arm: Arm,
) -> SMatrix<f64, 3, N> {
    let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
    let arm = state.attitude * lever_arm.at(state);
    let mut jacobian = SMatrix::<f64, 3, N>::zeros();
    jacobian.fixed_view_mut::<3, 3>(0, 0).fill_with_identity();
    jacobian
        .fixed_view_mut::<3, 3>(0, 6)
        .copy_from(&-arm.si().cross_matrix());
    if let Some(column) = lever_arm.column::<N, B>() {
        // A longer lever arm moves the antenna along the axes of the body.
        jacobian
            .fixed_view_mut::<3, 3>(0, column)
            .copy_from(&attitude_matrix(state));
    }
    let lasting = lever_arm
        .lasting_column::<N, B>()
        .and_then(|column| Some((column, Geodetic::from_ecef(&state.position).ok()?)));
    if let Some((column, place)) = lasting {
        // The lasting error is along north, east and down. How those turn with the position is left out: a metre of
        // error over the radius of the Earth.
        jacobian
            .fixed_view_mut::<3, 3>(0, column)
            .copy_from(place.ned_to_ecef().raw().to_rotation_matrix().matrix());
    }
    if let (Some(column), Some(delay)) = (lever_arm.delay_column::<N, B>(), lever_arm.delay(state)) {
        jacobian
            .fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&Matrix3::from_diagonal_element(-delay.value));
        jacobian
            .fixed_view_mut::<3, 1>(0, column)
            .copy_from(&-state.velocity.si());
    }
    jacobian
}

/// The velocity relative to the Earth of an antenna at `lever_arm`, while the gyroscope reads
/// `rate`. It is the velocity of the vehicle's reference point plus the cross product of the vehicle's
/// rate of turn relative to the Earth and the lever arm.
fn antenna_velocity<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    lever_arm: Arm,
    rate: Vec3<Body, AngularRate>,
    acceleration: Vec3<Ecef, LinearAcceleration>,
) -> Vec3<Ecef, LinearVelocity> {
    let now = state.velocity + state.attitude * turn_over_earth(state, rate).cross(lever_arm.at(state));
    lever_arm.delay(state).map_or(now, |delay| now - acceleration * delay)
}

/// How fast the vehicle turns relative to the Earth, while the gyroscope reads `rate`.
fn turn_over_earth<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    rate: Vec3<Body, AngularRate>,
) -> Vec3<Body, AngularRate> {
    // The gyroscope measures the turn relative to inertial space, which includes the Earth's.
    body_rate(state, rate) - state.attitude.inverse() * earth_rate()
}

/// The rate of turn relative to inertial space: `rate` with the gyroscope bias taken out.
fn body_rate<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    rate: Vec3<Body, AngularRate>,
) -> Vec3<Body, AngularRate> {
    rate - state.gyro_bias()
}

/// The derivative of [`antenna_velocity`] with respect to the error state.
fn velocity_jacobian<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    antenna: Arm,
    rate: Vec3<Body, AngularRate>,
    acceleration: Vec3<Ecef, LinearAcceleration>,
) -> SMatrix<f64, 3, N> {
    let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
    let lever_arm = antenna.at(state);
    let attitude = attitude_matrix(state);
    let arm = attitude * lever_arm.si();
    let swing = attitude * body_rate(state, rate).cross(lever_arm).si();
    let turn = earth_rate().si().cross_matrix() * arm.cross_matrix() - swing.cross_matrix();
    let mut jacobian = SMatrix::<f64, 3, N>::zeros();
    jacobian.fixed_view_mut::<3, 3>(0, 3).fill_with_identity();
    jacobian.fixed_view_mut::<3, 3>(0, 6).copy_from(&turn);
    if let Some(column) = Groups::chosen::<N, B>().gyro_bias {
        jacobian
            .fixed_view_mut::<3, 3>(0, column)
            .copy_from(&(attitude * lever_arm.si().cross_matrix()));
    }
    if let Some(column) = antenna.column::<N, B>() {
        // The end of a longer lever arm swings faster as the vehicle turns.
        jacobian
            .fixed_view_mut::<3, 3>(0, column)
            .copy_from(&(attitude * turn_over_earth(state, rate).si().cross_matrix()));
    }
    if let Some(column) = antenna.delay_column::<N, B>() {
        jacobian
            .fixed_view_mut::<3, 1>(0, column)
            .copy_from(&-acceleration.si());
    }
    jacobian
}

/// The matrix that takes an Earth-fixed velocity to its components north and east at the
/// antenna, or `None` if the antenna's position has no latitude.
fn north_east_rows<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    lever_arm: Arm,
) -> Option<SMatrix<f64, 2, 3>> {
    // In a delay of 0.2 s at 300 m/s, north turns by some 1e-5 rad.
    let antenna = Geodetic::from_ecef(&position_now(state, lever_arm)).ok()?;
    Some(north_east_at(&antenna))
}

/// The matrix that takes a vector along the Earth-fixed axes to its components north and east at `place`.
fn north_east_at(place: &Geodetic) -> Matrix2x3<f64> {
    let to_ned = place.ned_to_ecef().inverse();
    let rotation = to_ned.raw().to_rotation_matrix().into_inner();
    rotation.fixed_rows::<2>(0).into_owned()
}

/// Whether `matrix` holds no NaN and no infinity.
pub(crate) fn is_finite<const R: usize, const C: usize>(matrix: &SMatrix<f64, R, C>) -> bool {
    matrix.iter().all(|value| value.is_finite())
}

/// How far the two halves of a covariance may differ, as a correlation. Rounding to single precision
/// makes a tenth of that.
const LARGEST_ASYMMETRY: f64 = 1e-6;

/// Whether `matrix` can be a covariance: symmetric but for rounding, and positive definite.
pub(crate) fn is_covariance<const R: usize>(matrix: &SMatrix<f64, R, R>) -> bool {
    let variances = matrix.diagonal();
    let scales = variances * variances.transpose();
    let differences = matrix - matrix.transpose();
    let symmetric = differences
        .iter()
        .zip(&scales)
        .all(|(difference, scale)| difference * difference <= LARGEST_ASYMMETRY * LARGEST_ASYMMETRY * scale);
    symmetric && matrix.cholesky().is_some()
}

#[cfg(test)]
mod tests {
    use estimate::manifold::{Manifold, axioms};
    use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
    use nalgebra::{Matrix2, Matrix3, Vector2, Vector3};
    use uom::si::f64::{Angle, Length, Time};
    use uom::si::{angle, angular_velocity, length, velocity};

    use super::{
        EcefPoint, FixVelocity, GnssFix, GroundPositionModel, GroundVelocityModel, PositionModel, VelocityModel,
    };
    use crate::process::assert_jacobian_matches;
    use crate::{
        AngularRate, Body, Covariance, Ecef, Geodetic, LatitudeLongitude, LinearAcceleration, LinearVelocity, NavError,
        NavState, NavState15, Ned, Position, Rot, Vec3, earth_rate,
    };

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

    const LEVER_ARM: Vec3<Body, Position> = Vec3::from_si(Vector3::new(0.4, -0.2, -0.9));
    const RATE: Vec3<Body, AngularRate> = Vec3::from_si(Vector3::new(0.5, -1.0, 0.7));
    const ACCELERATION: Vec3<Ecef, LinearAcceleration> = Vec3::from_si(Vector3::new(2.0, -3.0, 1.5));

    /// A fix at latitude and longitude zero, where north is +z, east is +y and down is -x, with
    /// a different variance along each of north, east and down.
    fn fix_at_origin() -> GnssFix {
        GnssFix {
            position: place(0.0, 0.0, 0.0).to_ecef(),
            position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0, 2.0, 3.0]),
            has_height: true,
            velocity: FixVelocity::None,
        }
    }

    /// The covariance of a velocity whose every component is known to 1 m/s.
    fn unit_covariance<const D: usize>() -> Covariance<Ned, LinearVelocity, D> {
        Covariance::from_standard_deviations::<velocity::meter_per_second>([1.0; D])
    }

    #[test]
    fn measurement_jacobians_match_differences() {
        let position: PositionModel<f64> = PositionModel::new(&fix_at_origin(), LEVER_ARM).unwrap();
        assert_jacobian_matches!("position", &position);
        let place: GroundPositionModel<f64> = GroundPositionModel::new(&fix_at_origin(), LEVER_ARM).unwrap();
        assert_jacobian_matches!("place", &place);
        let velocity: VelocityModel<f64> =
            VelocityModel::new(&fix_at_origin().position, &unit_covariance(), LEVER_ARM, RATE)
                .unwrap()
                .with_acceleration(ACCELERATION);
        assert_jacobian_matches!("velocity", &velocity);
        // This one's largest difference, 7e-6, is close to the limit. The Jacobian leaves out how the
        // axes depend on position, on purpose, and what that misses grows with speed: a faster
        // sample state would exceed the limit without a bug.
        let ground: GroundVelocityModel<f64> =
            GroundVelocityModel::new(&unit_covariance(), LEVER_ARM, RATE).with_acceleration(ACCELERATION);
        assert_jacobian_matches!("ground velocity", &ground);
        // Those of the GNSS antenna, which a state's error of the lever arm counts for.
        assert_jacobian_matches!("antenna velocity", &velocity);
        assert_jacobian_matches!("antenna ground velocity", &ground);
    }

    /// Only the antenna of the GNSS receiver is where the state's error of the lever arm puts it.
    #[test]
    fn the_error_of_the_lever_arm_moves_the_gnss_antenna_and_no_other() {
        use crate::process::{WITH_THE_LEVER_ARM, sample_of};
        let state = sample_of::<3, 18, WITH_THE_LEVER_ARM>();
        let without = state.with_gnss_lever_arm(Vec3::zeros());
        let error = state.gnss_lever_arm().unwrap();
        let of_gnss: PositionModel<f64> = PositionModel::new(&fix_at_origin(), LEVER_ARM).unwrap();
        let moved = of_gnss.observe(&state).boxminus(&of_gnss.observe(&without));
        assert!((moved - (state.attitude * error).si()).amax() < 1e-9);
        let other = crate::PositionFix {
            source: crate::SourceId(1),
            is_reference: false,
            position: fix_at_origin().position,
            covariance: fix_at_origin().position_covariance,
            lever_arm: LEVER_ARM,
        };
        let of_other: PositionModel<f64> = PositionModel::of_other(&other).unwrap();
        assert_eq!(of_other.observe(&state), of_other.observe(&without));
        let velocity: VelocityModel<f64> =
            VelocityModel::new(&fix_at_origin().position, &unit_covariance(), LEVER_ARM, RATE).unwrap();
        assert_ne!(velocity.observe(&state), velocity.observe(&without));
        let of_other: VelocityModel<f64> =
            VelocityModel::of_other(&fix_at_origin().position, &unit_covariance(), LEVER_ARM, RATE).unwrap();
        assert_eq!(of_other.observe(&state), of_other.observe(&without));
        let ground: GroundVelocityModel<f64> = GroundVelocityModel::new(&unit_covariance(), LEVER_ARM, RATE);
        assert_ne!(ground.observe(&state), ground.observe(&without));
        let other_ground: GroundVelocityModel<f64> = GroundVelocityModel::of_other(&unit_covariance(), LEVER_ARM, RATE);
        assert_eq!(other_ground.observe(&state), other_ground.observe(&without));
    }

    /// The fix of a receiver with a delay is where the vehicle was, as fast as it was then. Other sources have no delay.
    #[test]
    fn the_delay_of_the_receiver_takes_its_fixes_back_in_time_and_no_others() {
        use crate::process::{WITH_THE_GNSS_DELAY, sample_of};
        let state = sample_of::<6, 18, WITH_THE_GNSS_DELAY>();
        let without = state.with_gnss_delay(Time::default());
        let delay = state.gnss_delay().unwrap();
        let of_gnss: PositionModel<f64> = PositionModel::new(&fix_at_origin(), LEVER_ARM).unwrap();
        let moved = of_gnss.observe(&state).boxminus(&of_gnss.observe(&without));
        assert!((moved + (state.velocity * delay).si()).amax() < 1e-8);
        let covariance = unit_covariance();
        let new: VelocityModel<f64> =
            VelocityModel::new(&fix_at_origin().position, &covariance, LEVER_ARM, RATE).unwrap();
        // Without an acceleration, the velocity is as it was.
        assert_eq!(new.observe(&state), new.observe(&without));
        let new = new.with_acceleration(ACCELERATION);
        let changed = new.observe(&state) - new.observe(&without);
        assert!((changed + (ACCELERATION * delay).si()).amax() < 1e-12);
        let other: VelocityModel<f64> =
            VelocityModel::of_other(&fix_at_origin().position, &covariance, LEVER_ARM, RATE).unwrap();
        let other = other.with_acceleration(ACCELERATION);
        assert_eq!(other.observe(&state), other.observe(&without));
    }

    /// A level vehicle heading north at latitude and longitude zero, moving at 1 m/s north,
    /// 2 m/s east and 3 m/s down.
    fn level_northbound() -> NavState15<f64> {
        let origin = place(0.0, 0.0, 0.0);
        NavState::new(
            origin.to_ecef(),
            Vec3::earth_fixed::<velocity::meter_per_second>(-3.0, 2.0, 1.0),
            Rot::from_raw(*origin.ned_to_ecef().raw()),
        )
        .with_biases(
            Vec3::zeros(),
            Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.0, 0.0, 0.5),
        )
    }

    /// The stand-in for the height doesn't show, and neither does the deviation down.
    #[test]
    fn a_fix_without_a_height_measures_north_and_east_whatever_its_height_says() {
        let state = level_northbound();
        // The antenna is 2 m north of the vehicle, which is 300 m below the stand-in and 7 m west of the place.
        let ahead = Vec3::forward_right_down::<length::meter>(2.0, 0.0, 0.0);
        let mut fix = fix_at_origin();
        fix.position = fix.position + Vec3::earth_fixed::<length::meter>(300.0, 7.0, 0.0);
        let model: GroundPositionModel<f64> = GroundPositionModel::new(&fix, ahead).unwrap();
        // North at the place is 7 m of 6378 km further around the Earth.
        assert!((model.observe(&state) - Vector2::new(2.0, -7.0)).norm() < 1e-3);
        assert_eq!(model.measurement_noise(&state), Matrix2::new(1.0, 0.0, 0.0, 4.0));
    }

    #[test]
    fn predictions_are_at_the_antenna() {
        let state = level_northbound();
        // An antenna 2 m ahead: 2 m north of the vehicle.
        let ahead = Vec3::forward_right_down::<length::meter>(2.0, 0.0, 0.0);
        let position: PositionModel<f64> = PositionModel::new(&fix_at_origin(), ahead).unwrap();
        let expected = state.position + Vec3::earth_fixed::<length::meter>(0.0, 0.0, 2.0);
        assert!(
            (position.observe(&state).position - expected)
                .norm()
                .get::<length::meter>()
                < 1e-8
        );
        // The gyroscope reads a turn to the right of 1.5 rad/s, of which 0.5 is bias, so the
        // antenna moves 2 m/s further east. The Earth's own rate is not a turn over the ground,
        // and is taken out: at the equator it is about the north axis, so it does not act on an
        // antenna to the north.
        let rate = Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.0, 0.0, 1.5);
        let velocity: VelocityModel<f64> =
            VelocityModel::new(&fix_at_origin().position, &unit_covariance(), ahead, rate).unwrap();
        assert!((velocity.observe(&state) - Vector3::new(-3.0, 4.0, 1.0)).norm() < 1e-9);
        let ground: GroundVelocityModel<f64> = GroundVelocityModel::new(&unit_covariance(), ahead, rate);
        // The axes at the antenna are 3e-7 rad from those at the vehicle, which turns up to 1e-6
        // m/s of the velocity downwards into north.
        assert!((ground.observe(&state) - Vector2::new(1.0, 4.0)).norm() < 2e-6);
    }

    #[test]
    fn the_earth_rate_is_taken_out_of_the_gyroscope_reading() {
        let NavState { position, attitude, .. } = level_northbound();
        let state: NavState15<f64> = NavState::new(position, Vec3::zeros(), attitude);
        // A gyroscope that reads only the Earth's rate: the vehicle is not turning over the
        // ground, so the antenna does not move.
        let rate = state.attitude.inverse() * earth_rate();
        let model: VelocityModel<f64> = VelocityModel::new(
            &fix_at_origin().position,
            &unit_covariance(),
            Vec3::forward_right_down::<length::meter>(0.0, 1000.0, 0.0),
            rate,
        )
        .unwrap();
        assert!(model.observe(&state).norm() < 1e-12);
    }

    #[test]
    fn receiver_covariances_are_turned_into_the_earth_fixed_axes() {
        // At longitude 90 degrees east on the equator, north is +z, east is -x and down is -y.
        // Unlike at longitude zero, turning the covariance the wrong way round gives another
        // answer here: diag(9, 1, 4).
        let fix = GnssFix {
            position: place(0.0, 90.0, 0.0).to_ecef(),
            ..fix_at_origin()
        };
        let expected = Matrix3::from_diagonal(&Vector3::new(4.0, 9.0, 1.0));
        let state = level_northbound();
        let position: PositionModel<f64> = PositionModel::new(&fix, LEVER_ARM).unwrap();
        assert!((position.measurement_noise(&state) - expected).amax() < 1e-12);
        let velocity_covariance = Covariance::from_standard_deviations::<velocity::meter_per_second>([1.0, 2.0, 3.0]);
        let velocity: VelocityModel<f64> =
            VelocityModel::new(&fix.position, &velocity_covariance, LEVER_ARM, RATE).unwrap();
        assert!((velocity.measurement_noise(&state) - expected).amax() < 1e-12);
        let covariance = Matrix2::new(1.0, 0.5, 0.5, 4.0);
        let ground: GroundVelocityModel<f64> =
            GroundVelocityModel::new(&Covariance::from_si(covariance), LEVER_ARM, RATE);
        assert_eq!(ground.measurement_noise(&state), covariance);
    }

    #[test]
    fn a_fix_without_a_latitude_is_refused() {
        let centre = GnssFix {
            position: Vec3::zeros(),
            ..fix_at_origin()
        };
        assert_eq!(
            PositionModel::<f64>::new(&centre, LEVER_ARM),
            Err(NavError::NearEarthCentre)
        );
        let lost = Vec3::earth_fixed::<length::meter>(f64::NAN, 0.0, 0.0);
        assert_eq!(
            VelocityModel::<f64>::new(&lost, &unit_covariance(), LEVER_ARM, RATE),
            Err(NavError::NonFinite { what: "position" })
        );
    }

    #[test]
    fn a_ground_velocity_cannot_be_predicted_at_the_earths_centre() {
        let mut state = level_northbound();
        state.position = Vec3::zeros();
        let model: GroundVelocityModel<f64> = GroundVelocityModel::new(&unit_covariance(), Vec3::zeros(), RATE);
        assert!(model.observe(&state).iter().all(|value| value.is_nan()));
        assert_eq!(
            model.observation_jacobian(&state),
            Err(estimate::FilterError::NonFinite)
        );
    }

    #[test]
    fn f32_position_measurement_keeps_millimetres() {
        let start = place(45.0, -75.0, 100.0).to_ecef();
        let base: EcefPoint<f32> = EcefPoint::new(start);
        let moved: EcefPoint<f32> = EcefPoint::new(start + Vec3::earth_fixed::<length::meter>(0.001, 0.0, 0.0));
        let innovation = moved.boxminus(&base);
        let error = (innovation.map(f64::from) - Vector3::new(0.001, 0.0, 0.0)).amax();
        assert!(error < 1e-6, "lost {error:e} m");
    }

    #[test]
    fn measured_positions_satisfy_the_manifold_axioms() {
        let base: EcefPoint<f64> = EcefPoint::new(place(45.0, -75.0, 100.0).to_ecef());
        let target = EcefPoint::new(base.position + Vec3::earth_fixed::<length::meter>(10.0, -20.0, 30.0));
        axioms::check(&base, &target, &Vector3::new(0.1, 0.2, -0.3), 1e-8).unwrap();
    }

    #[test]
    fn each_model_measures_what_its_type_says() {
        fn check<M: MeasurementModel<NavState15<f32>, Z = Z>, Z>() {}
        check::<PositionModel<f32>, EcefPoint<f32>>();
        check::<VelocityModel<f32>, Vector3<f32>>();
        check::<GroundVelocityModel<f32>, Vector2<f32>>();
    }
}
