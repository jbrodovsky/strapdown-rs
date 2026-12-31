//! The navigation state and its Earth-frame mechanization.
//!
//! Position and velocity are relative to the Earth and resolved in [`Ecef`], and the attitude
//! takes the body axes to the Earth-fixed axes (Groves section 5.3).

use estimate::manifold::so3::{Left, So3};
use estimate::manifold::{Manifold, Tangent};
use nalgebra::allocator::Allocator;
use nalgebra::{Const, DefaultAllocator, Matrix3, OMatrix, RealField, SVector, UnitQuaternion, Vector3};
use uom::si::f64::{Length, Time};
use uom::si::length;

use crate::surroundings::{OnEarth, Surroundings};
use crate::{
    AngularRate, Body, Ecef, LinearAcceleration, LinearVelocity, MagneticField, Motion, Ned, Position, Rot,
    RotationVector, StateLayout, Vec3,
};

/// The state of the navigation system.
///
/// Position, velocity and attitude are always `f64`. The sensor biases and the `E` extra states
/// have the filter's scalar type `T`. `N` is the number of dimensions of the error state and, without a
/// [list of blocks](Self#a-list-of-blocks), must be `15 + E`: three each for position, velocity, attitude, accelerometer bias and gyroscope
/// bias, then the [extra states](Self#extra-states), which `E` chooses. A program with another `E` or `N` does not build.
///
/// # Extra states
///
/// Four groups of states can be added, in this order. `E` is the sum of the states of those that are there:
///
/// | Group | States | Used by |
/// |---|---|---|
/// | **The bias of the barometer**, in metres: how far the height that its pressure gives is above the true one. It holds what the weather and the geoid do to [`pressure_height`](crate::pressure_height) | 1 | [`BaroModel`](crate::BaroModel) |
/// | **The bias of the magnetometer**, in teslas along forward, right and down: what it reads above the Earth's field. It holds the field of iron and currents on board, which turns with the vehicle | 3 | [`MagModel`](crate::MagModel) |
/// | **The wind** where the vehicle is, in m/s: how the air moves towards the north and the east. An airspeed sensor says nothing of the velocity over the ground without it | 2 | [`AirspeedModel`](crate::AirspeedModel) and [`SideslipModel`](crate::SideslipModel) |
/// | **The [calibration of the IMU](ImuCalibration)**: its scale errors and its misalignment | 18 | every motion |
///
/// Each can be there without the others, except that the bias of the magnetometer needs that of the barometer. So `E` is
/// 0, 1, 2 (the wind), 3 (barometer and wind), 4 (barometer and magnetometer) or 6, or one of these plus 18. An
/// [`Ins`](crate::Ins) fuses a sensor only if its states are there. There are short names for the common ones, such as
/// [`NavState19`] and [`NavState33`].
///
/// # A list of blocks
///
/// Without a fourth parameter, `N` alone says which states there are, as above, and the biases of the IMU are always
/// among them. A fourth parameter lists the blocks instead, as a sum of the constants of [`blocks`], and then every block
/// can be there without any other: a state without biases, as [`NavState9`], one with the bias of the gyroscope alone, or
/// one with the bias of the magnetometer and none for a barometer. `N` is then 9 and the states of the blocks, and `E`
/// those of the blocks other than the two biases of the IMU. A program in which they don't agree does not build.
///
/// ```
/// use strapdown::{NavState, blocks};
///
/// // The bias of the gyroscope and that of the magnetometer: 9 + 3 + 3 states, 3 of them extra.
/// type Compass = NavState<f64, 3, 15, { blocks::GYRO_BIAS | blocks::MAG_BIAS }>;
/// assert_eq!(Compass::layout().states().count(), 15);
/// ```
///
/// The [mechanization](mechanize), [`InsNoise`](crate::InsNoise) and every measurement model take any list, and so
/// does a filter of `estimate` with them. A state that lists the blocks of a standard one computes the same, bit for
/// bit. So does an [`Ins`](crate::Ins), also with a [rollback](crate::Ins::with_rollback) or a
/// [delayed horizon](crate::Ins::with_delayed_horizon): it takes its blocks from the state of its filter. For the start,
/// [`StartState::mean_with_blocks`](crate::StartState::mean_with_blocks) and
/// [`StartState::covariance_with_blocks`](crate::StartState::covariance_with_blocks) make the mean and the covariance. The navigators for
/// flat ground and for a room have states of their own, and the configs of the `strapdown` tool name the standard
/// states only, so far.
///
/// The [calibration of the IMU](ImuCalibration) is one block of eighteen states or up to four smaller ones: the scale errors
/// and the misalignment, of the accelerometer and of the gyroscope, each on its own. Their numbers keep the order that
/// they have in the whole, so all four together are the whole, bit for bit.
///
/// [`blocks::GNSS_ERROR`] is the [error of the GNSS position that lasts](Self::gnss_error) from fix to fix.
///
/// [`blocks::GNSS_DELAY`] is the [delay of the GNSS receiver](Self::gnss_delay), for one whose fixes are older than their stamps say.
///
/// [`blocks::WATER_CURRENT`] is the [current of the water](Self::water_current), which a filter needs for the speed of a boat
/// through it.
///
/// [`blocks::ODOMETER_SCALE`] is the [scale error of an odometer](Self::odometer_scale), for wheels whose size isn't known well.
///
/// [`blocks::GNSS_LEVER_ARM`] is the [error of the lever arm](Self::gnss_lever_arm) of the GNSS antenna, for an antenna
/// whose place nobody has measured well.
///
/// [`blocks::outside`] has room for [states that another crate brings](crate::outside).
///
/// A filter needs the deviation of each at the start, which are
/// [`StartSigmas::baro_bias`](crate::StartSigmas::baro_bias) and
/// [`StartSigmas::mag_bias`](crate::StartSigmas::mag_bias), and their random walks in [`InsNoise`](crate::InsNoise). A
/// filter with a magnetometer but no barometer has the first state too, with any deviation above zero. Nobody has to state
/// the wind: a [`StartState`](crate::StartState) takes it for zero, with a deviation of 10 m/s along each axis. Nor the
/// calibration, for which it takes the [deviations of a cheap IMU](crate::CalibrationSigmas).
///
/// # A block that is considered
///
/// A block can be there and not be estimated: its uncertainty enters every gain, and its estimate never moves (a
/// Schmidt-Kalman filter). That is for an error that is known to be there and that the measurements of a flight can't
/// tell from the rest, such as the bias of a magnetometer on a flight without turns. It is a setting of the covariance
/// and not of the state: wrap the covariance in `estimate`'s `Considered`, and mark the rows that
/// [`StateLayout::rows`](crate::StateLayout::rows) gives for the block. An [`Ins`](crate::Ins) takes such a filter as
/// any other, and with no row marked it gives the same bits as without the wrapper. A block is considered as a whole: all
/// calibration states of the gyroscope are one [`StateBlock`](crate::StateBlock), so its scale errors can't be considered
/// and its misalignment estimated.
///
/// # Error state
///
/// As a [`Manifold`], the state takes an error of `N` elements in the order position, velocity, attitude, accelerometer
/// bias, gyroscope bias, extra states. They are in SI units: metres, m/s, radians, m/s^2, rad/s, and metres, teslas
/// and m/s for the extra states. Those of the calibration have no unit: first the matrix of the accelerometer, column by
/// column, and then that of the gyroscope. All but the attitude add. The attitude error `psi` is a rotation vector about the Earth-fixed
/// axes: `q+ = Exp(psi) q`.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::length;
/// use strapdown::{Geodetic, NavState15, Rot, Vec3, units};
///
/// let position = Vec3::earth_fixed::<length::kilometer>(6378.137, 0.0, 0.0);
/// let attitude = Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north();
/// // An accelerometer that reads 20 mg too much along its forward axis.
/// let accel_bias = Vec3::forward_right_down::<units::milli_standard_gravity>(20.0, 0.0, 0.0);
/// let state: NavState15<f64> =
///     NavState15::new(position, Vec3::zeros(), attitude).with_biases(accel_bias, Vec3::zeros());
/// assert_eq!(state.accel_bias(), accel_bias);
/// # Ok::<(), strapdown::NavError>(())
/// ```
///
/// With one extra state there are 16 dimensions:
///
/// ```
/// use strapdown::uom::si::length;
/// use strapdown::{Geodetic, NavState, Rot, Vec3};
///
/// let position = Vec3::earth_fixed::<length::kilometer>(6378.137, 0.0, 0.0);
/// let attitude = Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north();
/// let state: NavState<f64, 1, 16> = NavState::new(position, Vec3::zeros(), attitude);
/// assert_eq!(state.gyro_bias(), Vec3::zeros());
/// # Ok::<(), strapdown::NavError>(())
/// ```
///
/// With 15, it does not build:
///
/// ```compile_fail,E0080
/// use strapdown::uom::si::length;
/// use strapdown::{Geodetic, NavState, Rot, Vec3};
///
/// let position = Vec3::earth_fixed::<length::kilometer>(6378.137, 0.0, 0.0);
/// let attitude = Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north();
/// let state: NavState<f64, 1, 15> = NavState::new(position, Vec3::zeros(), attitude);
/// assert_eq!(state.gyro_bias(), Vec3::zeros());
/// # Ok::<(), strapdown::NavError>(())
/// ```
///
/// Nor does it with five extra states, because no groups have that many:
///
/// ```compile_fail,E0080
/// use strapdown::uom::si::length;
/// use strapdown::{Geodetic, NavState, Rot, Vec3};
///
/// let position = Vec3::earth_fixed::<length::kilometer>(6378.137, 0.0, 0.0);
/// let attitude = Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north();
/// let state: NavState<f64, 5, 20> = NavState::new(position, Vec3::zeros(), attitude);
/// assert_eq!(state.gyro_bias(), Vec3::zeros());
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavState<T: RealField + Copy, const E: usize, const N: usize, const B: u32 = { blocks::STANDARD }> {
    /// Position.
    pub position: Vec3<Ecef, Position>,
    /// Velocity relative to the Earth.
    pub velocity: Vec3<Ecef, LinearVelocity>,
    /// The rotation from the body axes to the Earth-fixed axes.
    pub attitude: Rot<Body, Ecef>,
    /// In m/s^2, along the body axes. [`Vec3`] has no scalar type `T`, so the getter adds the type. Zero for good without
    /// [`blocks::ACCEL_BIAS`].
    accel_bias: Vector3<T>,
    /// In rad/s, along the body axes. Zero for good without [`blocks::GYRO_BIAS`].
    gyro_bias: Vector3<T>,
    /// The [extra states](Self#extra-states), of which [`Groups`] says where each is. The mechanization holds them
    /// constant.
    extra: SVector<T, E>,
}

/// A [`NavState`] of position, velocity and attitude alone, [without any block](blocks::NONE).
///
/// A filter with it takes the IMU for free of biases, so it is for an IMU whose biases don't count against its noise, or
/// for a first look at a filter.
pub type NavState9<T> = NavState<T, 0, 9, { blocks::NONE }>;

/// A [`NavState`] without extra states.
pub type NavState15<T> = NavState<T, 0, 15>;

/// A [`NavState`] with one extra state: the bias of a barometer.
pub type NavState16<T> = NavState<T, 1, 16>;

/// A [`NavState`] with four extra states: the biases of a barometer and of a magnetometer.
pub type NavState19<T> = NavState<T, 4, 19>;

/// A [`NavState`] with six extra states: the biases of a barometer and of a magnetometer, and the wind.
pub type NavState21<T> = NavState<T, 6, 21>;

/// A [`NavState`] with 18 extra states: the [calibration of the IMU](ImuCalibration).
pub type NavState33<T> = NavState<T, 18, 33>;

/// A [`NavState`] with 22 extra states: the biases of a barometer and of a magnetometer, and the [calibration of the
/// IMU](ImuCalibration).
pub type NavState37<T> = NavState<T, 22, 37>;

/// A [`NavState`] with all 24 extra states: the biases of a barometer and of a magnetometer, the wind, and the [calibration
/// of the IMU](ImuCalibration).
pub type NavState39<T> = NavState<T, 24, 39>;

/// The blocks of states that a [`NavState`] can have beside its position, velocity and attitude.
///
/// Each constant is one block, a bit of a `u32`. Join those that a state should have with `|`, and give the list as the last parameter of
/// [`NavState`]: `{ blocks::GYRO_BIAS | blocks::WIND }`. Their order in the error state is the order in which they are
/// listed here, whatever their order in the list. The four parts of the calibration are the exception: the numbers of
/// one sensor keep the order of its matrix, so its scale errors and its misalignment are not one after the other when both
/// are there. **Join them with `|` and not with `+`**: a block that is named twice is
/// then that block once, where a sum would name another block.
///
/// [`error_states`](blocks::error_states) and [`extra_states`](blocks::extra_states) count the states of a list, so nobody has to:
///
/// ```
/// use strapdown::{NavState, blocks};
///
/// const LIST: u32 = blocks::GYRO_BIAS | blocks::MAG_BIAS;
/// type Compass = NavState<f64, { blocks::extra_states(LIST) }, { blocks::error_states(LIST) }, LIST>;
///
/// assert_eq!(Compass::layout().states().count(), 15);
/// ```
///
/// # Examples
///
/// A state with the bias of the gyroscope and the wind, and nothing else. It has no states of the IMU beyond its biases
/// but the two of the wind, and 9 + 3 + 2 dimensions:
///
/// ```
/// use strapdown::uom::si::length;
/// use strapdown::{Geodetic, NavState, Rot, Vec3, blocks};
///
/// type Small = NavState<f64, 2, 14, { blocks::GYRO_BIAS | blocks::WIND }>;
///
/// let position = Vec3::earth_fixed::<length::kilometer>(6378.137, 0.0, 0.0);
/// let attitude = Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north();
/// let state = Small::new(position, Vec3::zeros(), attitude);
/// assert!(state.wind().is_some());
/// assert!(state.baro_bias().is_none());
/// # Ok::<(), strapdown::NavError>(())
/// ```
pub mod blocks {
    /// The blocks that the number of dimensions gives, as [`NavState`](crate::NavState) says under "Extra states". This is
    /// what a `NavState` without a list of blocks has.
    ///
    /// **A state with a list is another type than a standard state with the same states.** `NavState15<T>` and
    /// `NavState<T, 0, 15, { ACCEL_BIAS | GYRO_BIAS }>` have the same states in the same order and compute the same bits,
    /// but a function that takes one doesn't take the other.
    pub const STANDARD: u32 = 1 << 31;
    /// No blocks: position, velocity and attitude alone.
    pub const NONE: u32 = 0;
    /// The bias of the accelerometer: three states.
    pub const ACCEL_BIAS: u32 = 1;
    /// The bias of the gyroscope: three states.
    pub const GYRO_BIAS: u32 = 1 << 1;
    /// The bias of the barometer: one state.
    pub const BARO_BIAS: u32 = 1 << 2;
    /// The bias of the magnetometer: three states.
    pub const MAG_BIAS: u32 = 1 << 3;
    /// The wind towards the north and the east: two states.
    pub const WIND: u32 = 1 << 4;
    /// The scale errors and the misalignment of the IMU: eighteen states. It is the four blocks below at once, and a
    /// list has either this one or some of those.
    pub const IMU_CALIBRATION: u32 = 1 << 5;
    /// The scale errors of the accelerometer, which are the diagonal of
    /// [`ImuCalibration::accel`](crate::ImuCalibration::accel): three states.
    pub const ACCEL_SCALE: u32 = 1 << 6;
    /// The misalignment of the accelerometer, which is the rest of that matrix: six states.
    pub const ACCEL_MISALIGNMENT: u32 = 1 << 7;
    /// The scale errors of the gyroscope, which are the diagonal of
    /// [`ImuCalibration::gyro`](crate::ImuCalibration::gyro): three states.
    pub const GYRO_SCALE: u32 = 1 << 8;
    /// The misalignment of the gyroscope, which is the rest of that matrix: six states.
    pub const GYRO_MISALIGNMENT: u32 = 1 << 9;

    /// What the antenna of the GNSS receiver is farther from the IMU than the settings say, along the axes of the body:
    /// three states. See [`NavState::gnss_lever_arm`](crate::NavState::gnss_lever_arm).
    pub const GNSS_LEVER_ARM: u32 = 1 << 10;

    /// The error of the GNSS position that lasts from fix to fix, along north, east and down: three states. See
    /// [`NavState::gnss_error`](crate::NavState::gnss_error).
    pub const GNSS_ERROR: u32 = 1 << 11;

    /// The scale error of an odometer: one state. See
    /// [`NavState::odometer_scale`](crate::NavState::odometer_scale).
    pub const ODOMETER_SCALE: u32 = 1 << 12;

    /// The current of the water along north and east: two states. See
    /// [`NavState::water_current`](crate::NavState::water_current).
    pub const WATER_CURRENT: u32 = 1 << 13;

    /// The delay of the GNSS receiver: one state. See [`NavState::gnss_delay`](crate::NavState::gnss_delay).
    pub const GNSS_DELAY: u32 = 1 << 14;

    /// A block with this number of `states` that a crate outside of this one brings. It comes after all others.
    ///
    /// This library doesn't know what the numbers mean. An [`OutsideBlock`](crate::OutsideBlock) says how they change and
    /// how uncertain they start, and a [`CustomMeasurement`](crate::CustomMeasurement) sees them through
    /// [`NavState::outside`](crate::NavState::outside).
    ///
    /// **A list takes one of these.** Several quantities go into one block together. More than 31 states are none that a
    /// list can have, and [`error_states`] is then zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::blocks;
    ///
    /// const LIST: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::outside(2);
    /// assert_eq!((blocks::extra_states(LIST), blocks::error_states(LIST)), (2, 17));
    /// assert_eq!(blocks::error_states(blocks::outside(32)), 0);
    /// ```
    #[must_use]
    pub const fn outside(states: u32) -> u32 {
        if states > MOST_OUTSIDE {
            return NO_BLOCK;
        }
        states << OUTSIDE_SHIFT
    }

    /// The number of states of the [outside block](outside) in `list`.
    pub(crate) const fn outside_states(list: u32) -> usize {
        ((list >> OUTSIDE_SHIFT) & MOST_OUTSIDE) as usize
    }

    /// Where the number of outside states is in a list: in the five bits from here on.
    const OUTSIDE_SHIFT: u32 = 25;
    pub(crate) const MOST_OUTSIDE: u32 = 0b1_1111;
    /// A bit that is no block, so that a list with it is none.
    const NO_BLOCK: u32 = 1 << 30;

    /// The number of error states of a state with the blocks of `list`: the `N` of its [`NavState`](crate::NavState).
    ///
    /// It is zero if `list` is no list of blocks. [`STANDARD`] is none: the number of states says which blocks such a
    /// state has, and not the other way round.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::blocks;
    ///
    /// assert_eq!(blocks::error_states(blocks::NONE), 9);
    /// assert_eq!(blocks::error_states(blocks::GYRO_BIAS | blocks::WIND), 14);
    /// assert_eq!(blocks::error_states(blocks::STANDARD), 0);
    /// ```
    #[must_use]
    pub const fn error_states(list: u32) -> usize {
        match super::Groups::listed(list) {
            Some(groups) => groups.dimensions,
            None => 0,
        }
    }

    /// The number of [extra states](crate::NavState#extra-states) of a state with the blocks of `list`: the `E` of its
    /// [`NavState`](crate::NavState), which counts every block but the two biases of the IMU.
    ///
    /// It is zero if `list` is no list of blocks, as [`error_states`] is.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::blocks;
    ///
    /// assert_eq!(blocks::extra_states(blocks::ACCEL_BIAS | blocks::GYRO_BIAS), 0);
    /// assert_eq!(blocks::extra_states(blocks::GYRO_BIAS | blocks::WIND), 2);
    /// ```
    #[must_use]
    pub const fn extra_states(list: u32) -> usize {
        match super::Groups::listed(list) {
            Some(groups) => groups.dimensions.saturating_sub(groups.extra),
            None => 0,
        }
    }

    /// Every block that there is.
    pub(crate) const ALL: u32 = ACCEL_BIAS | GYRO_BIAS | BARO_BIAS | MAG_BIAS | WIND | IMU_CALIBRATION;
    /// Every constant that a list may name.
    pub(crate) const KNOWN: u32 = ALL
        | CALIBRATION_PARTS
        | GNSS_LEVER_ARM
        | GNSS_ERROR
        | ODOMETER_SCALE
        | WATER_CURRENT
        | GNSS_DELAY
        | outside(MOST_OUTSIDE);
    /// The parts of the calibration of the IMU, in the order of the bits of [`Groups::calibration_parts`](super::Groups).
    pub(crate) const CALIBRATION_PARTS: u32 = ACCEL_SCALE | ACCEL_MISALIGNMENT | GYRO_SCALE | GYRO_MISALIGNMENT;
}

/// The states of position, velocity and attitude, which every [`NavState`] has.
const BASE_STATES: usize = 9;

/// The number of states that a [`NavState`] with the [standard](blocks::STANDARD) blocks has at least.
const COMMON_STATES: usize = 15;

/// The number of states of a whole [`ImuCalibration`].
const CALIBRATION_STATES: usize = 18;

/// Every part of an [`ImuCalibration`], as [`Groups::calibration_parts`] has them: the scale errors and the misalignment of
/// the accelerometer, then those of the gyroscope.
const WHOLE_CALIBRATION: u8 = 0b1111;

/// Where each block of a [`NavState`] begins in the error state, if it is there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Groups {
    /// The bias of the accelerometer: three states.
    pub accel_bias: Option<usize>,
    /// The bias of the gyroscope: three states.
    pub gyro_bias: Option<usize>,
    /// The bias of the barometer.
    pub baro: Option<usize>,
    /// The bias of the magnetometer: three states.
    pub mag: Option<usize>,
    /// The wind: two states.
    pub wind: Option<usize>,
    /// The matrix of the accelerometer, column by column, and then that of the gyroscope, without the numbers of the
    /// parts that aren't there.
    pub calibration: Option<usize>,
    /// What the lever arm of the GNSS antenna is longer than the settings say: three states.
    pub lever_arm: Option<usize>,
    /// The lasting error of the GNSS position, along north, east and down: three states.
    pub gnss_error: Option<usize>,
    /// The scale error of an odometer: one state.
    pub odometer_scale: Option<usize>,
    /// The current of the water, along north and east: two states.
    pub water_current: Option<usize>,
    /// The delay of the GNSS receiver: one state.
    pub gnss_delay: Option<usize>,
    /// The states that a crate outside of this one brings.
    pub outside: Option<usize>,
    /// Which parts of the calibration are there: a bit each for the scale errors and the misalignment of the
    /// accelerometer, then for those of the gyroscope.
    pub calibration_parts: u8,
    /// Where the [extra states](NavState#extra-states) begin: after the biases of the IMU that are there.
    pub extra: usize,
    /// How many states there are in all.
    pub dimensions: usize,
}

impl Groups {
    /// No blocks.
    pub(crate) const NONE: Self = Self {
        accel_bias: None,
        gyro_bias: None,
        baro: None,
        mag: None,
        wind: None,
        calibration: None,
        lever_arm: None,
        gnss_error: None,
        odometer_scale: None,
        water_current: None,
        gnss_delay: None,
        outside: None,
        calibration_parts: 0,
        extra: BASE_STATES,
        dimensions: BASE_STATES,
    };

    /// The groups of a [standard](blocks::STANDARD) error state with `dimensions`, or `None` if there is no such state.
    const fn of(dimensions: usize) -> Option<Self> {
        let (others, calibration) = match dimensions.checked_sub(CALIBRATION_STATES) {
            Some(start) if start >= COMMON_STATES => (start, Some(start)),
            _ => (dimensions, None),
        };
        let (baro, mag, wind) = match others {
            15 => (None, None, None),
            16 => (Some(15), None, None),
            17 => (None, None, Some(15)),
            18 => (Some(15), None, Some(16)),
            19 => (Some(15), Some(16), None),
            21 => (Some(15), Some(16), Some(19)),
            _ => return None,
        };
        Some(Self {
            accel_bias: Some(9),
            gyro_bias: Some(12),
            baro,
            mag,
            wind,
            calibration,
            lever_arm: None,
            gnss_error: None,
            odometer_scale: None,
            water_current: None,
            gnss_delay: None,
            outside: None,
            calibration_parts: if calibration.is_some() { WHOLE_CALIBRATION } else { 0 },
            extra: COMMON_STATES,
            dimensions,
        })
    }

    /// The groups of the blocks in `list`, a sum of constants of [`blocks`], one after the other. `None` if the list
    /// names a block that there isn't.
    pub(crate) const fn listed(list: u32) -> Option<Self> {
        if list & !blocks::KNOWN != 0 {
            return None;
        }
        let mut next = BASE_STATES;
        let accel_bias = Self::place(list, blocks::ACCEL_BIAS, 3, &mut next);
        let gyro_bias = Self::place(list, blocks::GYRO_BIAS, 3, &mut next);
        let extra = next;
        let baro = Self::place(list, blocks::BARO_BIAS, 1, &mut next);
        let mag = Self::place(list, blocks::MAG_BIAS, 3, &mut next);
        let wind = Self::place(list, blocks::WIND, 2, &mut next);
        let Some(calibration_parts) = Self::parts_in(list) else {
            return None;
        };
        let calibration_states = Self::states_of(calibration_parts);
        let calibration = if calibration_states > 0 {
            let start = next;
            next = next.saturating_add(calibration_states);
            Some(start)
        } else {
            None
        };
        Some(Self {
            accel_bias,
            gyro_bias,
            baro,
            mag,
            wind,
            calibration,
            lever_arm: Self::place(list, blocks::GNSS_LEVER_ARM, 3, &mut next),
            gnss_error: Self::place(list, blocks::GNSS_ERROR, 3, &mut next),
            odometer_scale: Self::place(list, blocks::ODOMETER_SCALE, 1, &mut next),
            water_current: Self::place(list, blocks::WATER_CURRENT, 2, &mut next),
            gnss_delay: Self::place(list, blocks::GNSS_DELAY, 1, &mut next),
            outside: Self::place(
                list,
                blocks::outside(blocks::MOST_OUTSIDE),
                blocks::outside_states(list),
                &mut next,
            ),
            calibration_parts,
            extra,
            dimensions: next,
        })
    }

    /// The parts of the calibration that `list` names. `None` if it names the whole and a part of it.
    const fn parts_in(list: u32) -> Option<u8> {
        let parts = Self::part(list, blocks::ACCEL_SCALE, 0b0001)
            | Self::part(list, blocks::ACCEL_MISALIGNMENT, 0b0010)
            | Self::part(list, blocks::GYRO_SCALE, 0b0100)
            | Self::part(list, blocks::GYRO_MISALIGNMENT, 0b1000);
        match (list & blocks::IMU_CALIBRATION != 0, parts) {
            (true, 0) => Some(WHOLE_CALIBRATION),
            (true, _) => None,
            (false, parts) => Some(parts),
        }
    }

    /// The bit `part` if `list` has `block`.
    const fn part(list: u32, block: u32, part: u8) -> u8 {
        if list & block == 0 { 0 } else { part }
    }

    /// How many states these parts of the calibration have: three for each scale error, and six for each misalignment.
    const fn states_of(parts: u8) -> usize {
        let scales = (parts & 0b0101).count_ones() as usize;
        let misalignments = (parts & 0b1010).count_ones() as usize;
        scales.saturating_mul(3).saturating_add(misalignments.saturating_mul(6))
    }

    /// Whether the number `element` of an [`ImuCalibration`] is a state. The numbers are those of the accelerometer's matrix,
    /// column by column, and then those of the gyroscope's.
    const fn has_element(&self, element: usize) -> bool {
        // In a matrix of three by three, column by column, every fourth number is on the diagonal.
        let part = match (element < 9, (element % 9).is_multiple_of(4)) {
            (true, true) => 0b0001,
            (true, false) => 0b0010,
            (false, true) => 0b0100,
            (false, false) => 0b1000,
        };
        element < CALIBRATION_STATES && self.calibration_parts & part != 0
    }

    /// Where the number `element` of an [`ImuCalibration`] is in the error state, if it is a state. The numbers are counted
    /// as [`has_element`](Self::has_element) says.
    pub(crate) const fn calibration_element(&self, element: usize) -> Option<usize> {
        let Some(start) = self.calibration else {
            return None;
        };
        if !self.has_element(element) {
            return None;
        }
        let mut place = start;
        let mut earlier = 0;
        while earlier < element {
            if self.has_element(earlier) {
                place = place.saturating_add(1);
            }
            earlier = earlier.saturating_add(1);
        }
        Some(place)
    }

    /// Whether the scale errors of the accelerometer, or of the gyroscope, are there, and whether its misalignment is.
    pub(crate) const fn calibration_parts_of(&self, gyroscope: bool) -> (bool, bool) {
        let parts = if gyroscope {
            self.calibration_parts >> 2
        } else {
            self.calibration_parts
        };
        (parts & 0b01 != 0, parts & 0b10 != 0)
    }

    /// How many blocks there are, with the three that are always there.
    pub(crate) const fn blocks(&self) -> usize {
        let places = [
            self.accel_bias,
            self.gyro_bias,
            self.baro,
            self.mag,
            self.wind,
            self.lever_arm,
            self.gnss_error,
            self.odometer_scale,
            self.water_current,
            self.gnss_delay,
            self.outside,
        ];
        let mut count = 3_usize
            .saturating_add(self.has_calibration_of(false) as usize)
            .saturating_add(self.has_calibration_of(true) as usize);
        let mut left = places.as_slice();
        while let [place, others @ ..] = left {
            count = count.saturating_add(place.is_some() as usize);
            left = others;
        }
        count
    }

    /// Whether some of the matrix of the accelerometer, or of the gyroscope, is a state.
    pub(crate) const fn has_calibration_of(&self, gyroscope: bool) -> bool {
        let parts = if gyroscope { 0b1100 } else { 0b0011 };
        self.calibration.is_some() && self.calibration_parts & parts != 0
    }

    /// Where `block` begins if `list` has it, which is at `next`. Moves `next` past its `states`.
    const fn place(list: u32, block: u32, states: usize, next: &mut usize) -> Option<usize> {
        if list & block == 0 {
            return None;
        }
        let start = *next;
        *next = start.saturating_add(states);
        Some(start)
    }

    /// The groups of a state with `dimensions` and the blocks of `list`, or `None` if there is no such state.
    const fn with(dimensions: usize, list: u32) -> Option<Self> {
        if list == blocks::STANDARD {
            return Self::of(dimensions);
        }
        match Self::listed(list) {
            Some(groups) if groups.dimensions == dimensions => Some(groups),
            _ => None,
        }
    }

    /// The groups in a [standard](blocks::STANDARD) error state with `N` dimensions. Fails the build if there is no such
    /// state.
    pub(crate) const fn present<const N: usize>() -> Self {
        Self::chosen::<N, { blocks::STANDARD }>()
    }

    /// The groups in an error state with `N` dimensions and the blocks of `B`. Fails the build if there is no such state.
    pub(crate) const fn chosen<const N: usize, const B: u32>() -> Self {
        const {
            match Self::with(N, B) {
                Some(groups) => groups,
                None => panic!("no NavState has these blocks in this number of error states"),
            }
        }
    }

    /// The number of extra states before the one at `start` in the error state.
    const fn before(&self, start: usize) -> usize {
        start.saturating_sub(self.extra)
    }
}

/// What the scale errors and the misalignment of an IMU do to its readings.
///
/// Each matrix says what every axis of the true motion adds to every reading, as a part of it: the scale errors are on
/// the diagonal, and the misalignment is elsewhere. With a number of 0.003 in the first row and the second column of
/// `gyro`, a yaw or roll reads right, but a pitch of 100 degrees also reads as a roll of 0.3 degrees.
///
/// A [`NavState`] with [states](NavState#extra-states) for it learns it in flight, from how the vehicle turns and
/// accelerates while it has fixes.
///
/// **The numbers have to be small**, of a few percent at most. The mechanization multiplies the matrices by what the IMU reads
/// instead of by the true motion, which leaves out their squares: with 1 %, that is 0.01 % of the motion. For an IMU that is off
/// by more, correct the readings before the [`Ins`](crate::Ins) gets them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImuCalibration {
    /// That of the accelerometer, along forward, right and down.
    pub accel: Matrix3<f64>,
    /// That of the gyroscope, about forward, right and down.
    pub gyro: Matrix3<f64>,
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> NavState<T, E, N, B> {
    /// Fails the build if there is no such state. Every function that relies on `E` or `N` names this constant.
    pub(crate) const DIMENSIONS_AGREE: () = assert!(
        match Groups::with(N, B) {
            Some(groups) => N == groups.extra + E,
            None => false,
        },
        "a NavState needs 0, 1, 2, 3, 4 or 6 extra states or 18 more than that, and N == 15 + E. With a list of blocks, N \
         is 9 and the states of its blocks, and E those of the blocks other than the biases of the IMU"
    );

    /// Which states it has, in the order of the [error state](Self#error-state).
    pub const fn layout() -> StateLayout {
        let () = Self::DIMENSIONS_AGREE;
        StateLayout::on_earth(Groups::chosen::<N, B>())
    }

    /// The `COUNT` extra states of the group that begins at `start` in the error state, if it is there.
    fn group<const COUNT: usize>(&self, start: Option<usize>) -> Option<SVector<f64, COUNT>> {
        let mut numbers = SVector::<f64, COUNT>::zeros();
        for (number, state) in numbers
            .iter_mut()
            .zip(self.extra.iter().skip(Groups::chosen::<N, B>().before(start?)))
        {
            *number = wide(*state);
        }
        Some(numbers)
    }

    /// This state with other `numbers` in the group that begins at `start` in the error state, if it is there.
    fn with_group<'a>(mut self, start: Option<usize>, numbers: impl IntoIterator<Item = &'a f64>) -> Self {
        if let Some(start) = start {
            for (state, number) in self
                .extra
                .iter_mut()
                .skip(Groups::chosen::<N, B>().before(start))
                .zip(numbers)
            {
                *state = narrow(*number);
            }
        }
        self
    }

    /// The state with this position, velocity and attitude. Its biases and extra states are zero.
    pub fn new(
        position: Vec3<Ecef, Position>,
        velocity: Vec3<Ecef, LinearVelocity>,
        attitude: Rot<Body, Ecef>,
    ) -> Self {
        let () = Self::DIMENSIONS_AGREE;
        Self {
            position,
            velocity,
            attitude,
            accel_bias: Vector3::zeros(),
            gyro_bias: Vector3::zeros(),
            extra: SVector::zeros(),
        }
    }

    /// This state with other biases, rounded to `T`. The first is of the accelerometer and the second of the
    /// gyroscope: what each sensor reads above the truth. A bias for which the state has no
    /// [block](blocks) stays zero.
    #[must_use]
    pub fn with_biases(self, accel_bias: Vec3<Body, LinearAcceleration>, gyro_bias: Vec3<Body, AngularRate>) -> Self {
        let groups = Groups::chosen::<N, B>();
        Self {
            accel_bias: groups
                .accel_bias
                .map_or(self.accel_bias, |_| accel_bias.si().map(narrow)),
            gyro_bias: groups.gyro_bias.map_or(self.gyro_bias, |_| gyro_bias.si().map(narrow)),
            ..self
        }
    }

    /// This state with another [bias of the barometer](Self::baro_bias), rounded to `T`. One without that state stays
    /// as it is.
    #[must_use]
    pub fn with_baro_bias(self, bias: Length) -> Self {
        self.with_group(Groups::chosen::<N, B>().baro, &[bias.get::<length::meter>()])
    }

    /// This state with another [bias of the magnetometer](Self::mag_bias), rounded to `T`. One without those states
    /// stays as it is.
    #[must_use]
    pub fn with_mag_bias(self, bias: Vec3<Body, MagneticField>) -> Self {
        self.with_group(Groups::chosen::<N, B>().mag, bias.si())
    }

    /// This state with another [wind](Self::wind), rounded to `T`. What it has along down is left out. One without those
    /// states stays as it is.
    #[must_use]
    pub fn with_wind(self, wind: Vec3<Ned, LinearVelocity>) -> Self {
        self.with_group(Groups::chosen::<N, B>().wind, wind.si().iter().take(2))
    }

    /// This state with another [error of the lever arm](Self::gnss_lever_arm) of the GNSS antenna, rounded to `T`. One
    /// without those states stays as it is.
    #[must_use]
    pub fn with_gnss_lever_arm(self, error: Vec3<Body, Position>) -> Self {
        self.with_group(Groups::chosen::<N, B>().lever_arm, error.si())
    }

    /// This state with another [calibration of the IMU](Self::imu_calibration), rounded to `T`. One without those states
    /// stays as it is.
    #[must_use]
    pub fn with_imu_calibration(self, calibration: &ImuCalibration) -> Self {
        let groups = Groups::chosen::<N, B>();
        let mut state = self;
        for (element, number) in calibration.accel.iter().chain(&calibration.gyro).enumerate() {
            let place = groups.calibration_element(element).map(|place| groups.before(place));
            if let Some(extra) = place.and_then(|place| state.extra.get_mut(place)) {
                *extra = narrow(*number);
            }
        }
        state
    }

    /// Accelerometer bias: what the sensor reads above the truth. Zero without a [block](blocks) for it.
    pub fn accel_bias(&self) -> Vec3<Body, LinearAcceleration> {
        Vec3::from_si(self.accel_bias.map(wide))
    }

    /// Gyroscope bias: what the sensor reads above the truth. Zero without a [block](blocks) for it.
    pub fn gyro_bias(&self) -> Vec3<Body, AngularRate> {
        Vec3::from_si(self.gyro_bias.map(wide))
    }

    /// The bias of the barometer: how far the height that its pressure gives is above the true one. `None` without
    /// a [state](Self#extra-states) for it.
    pub fn baro_bias(&self) -> Option<Length> {
        let bias = self.group::<1>(Groups::chosen::<N, B>().baro)?;
        Some(Length::new::<length::meter>(bias.x))
    }

    /// Magnetometer bias: what the sensor reads above the Earth's field. `None` without
    /// [states](Self#extra-states) for it.
    pub fn mag_bias(&self) -> Option<Vec3<Body, MagneticField>> {
        self.group::<3>(Groups::chosen::<N, B>().mag).map(Vec3::from_si)
    }

    /// The wind where the vehicle is: how the air moves over the ground. It has no part along down. `None` without
    /// [states](Self#extra-states) for it.
    pub fn wind(&self) -> Option<Vec3<Ned, LinearVelocity>> {
        let wind = self.group::<2>(Groups::chosen::<N, B>().wind)?;
        Some(Vec3::from_si(Vector3::new(wind.x, wind.y, 0.0)))
    }

    /// This state with another [lasting error](Self::gnss_error) of the GNSS position, rounded to `T`. One without those
    /// states stays as it is.
    #[must_use]
    pub fn with_gnss_error(self, error: Vec3<Ned, Position>) -> Self {
        self.with_group(Groups::chosen::<N, B>().gnss_error, error.si())
    }

    /// How far the positions of the GNSS receiver are off for longer than a fix, along north, east and down. `None`
    /// without a [block](blocks::GNSS_ERROR) for it.
    ///
    /// The air above and the orbits and clocks of the satellites shift every fix of some minutes alike. The model of a
    /// GNSS position adds this to where the antenna is, and the [process model](crate::InsNoise) lets it wander about
    /// zero as a [Gauss-Markov process](crate::GaussMarkov) with the numbers of
    /// [`BlockNoise::gnss_error`](crate::BlockNoise::gnss_error). Fixes alone can't tell it from an error of the
    /// position. What the states do is keep the filter from counting a hundred fixes with the same error as a hundred
    /// independent ones.
    pub fn gnss_error(&self) -> Option<Vec3<Ned, Position>> {
        self.group::<3>(Groups::chosen::<N, B>().gnss_error).map(Vec3::from_si)
    }

    /// This state with another [current of the water](Self::water_current), rounded to `T`. What it has along down is left
    /// out. One without those states stays as it is.
    #[must_use]
    pub fn with_water_current(self, current: Vec3<Ned, LinearVelocity>) -> Self {
        self.with_group(Groups::chosen::<N, B>().water_current, current.si().iter().take(2))
    }

    /// The current of the water where the vehicle is: how the water moves over the ground. It has no part along down. `None`
    /// without a [block](blocks::WATER_CURRENT) for it.
    ///
    /// While there is GNSS, the velocity over the ground is known and the speed through the water shows the current along the
    /// way that the vehicle points. The [process model](crate::InsNoise) lets it wander about zero as a
    /// [Gauss-Markov process](crate::GaussMarkov) with the numbers of
    /// [`BlockNoise::water_current`](crate::BlockNoise::water_current).
    pub fn water_current(&self) -> Option<Vec3<Ned, LinearVelocity>> {
        let current = self.group::<2>(Groups::chosen::<N, B>().water_current)?;
        Some(Vec3::from_si(Vector3::new(current.x, current.y, 0.0)))
    }

    /// This state with another [delay of the GNSS receiver](Self::gnss_delay), rounded to `T`. One without that state stays as
    /// it is.
    #[must_use]
    pub fn with_gnss_delay(self, delay: Time) -> Self {
        self.with_group(Groups::chosen::<N, B>().gnss_delay, &[delay.value])
    }

    /// How much older the position and the velocity of a GNSS fix are than its stamp says. It is less than zero if they are
    /// newer. `None` without a [block](blocks::GNSS_DELAY) for it.
    ///
    /// Such a fix is where the antenna was: behind by the velocity times the delay. So the filter learns the delay
    /// while the acceleration changes, as when the vehicle speeds up and brakes, or turns to one side and then to the other. At a
    /// constant velocity it looks like an error of the position, and on a steady circle like one of the heading. The filter takes the delay for constant and the acceleration for constant during it, so this is for
    /// what is left of a delay, up to about 0.2 s. Put what you know of it into
    /// [`measured_at`](crate::SensorEvent::measured_at).
    pub fn gnss_delay(&self) -> Option<Time> {
        self.group::<1>(Groups::chosen::<N, B>().gnss_delay)
            .map(|delay| Time::new::<uom::si::time::second>(delay.x))
    }

    /// This state with other numbers in the [states from outside](Self::outside), rounded to `T`. One with another number of
    /// them stays as it is.
    #[must_use]
    pub fn with_outside<const COUNT: usize>(self, states: &SVector<f64, COUNT>) -> Self {
        self.with_group(Self::outside_start::<COUNT>(), states)
    }

    /// The states that a crate outside of this one [brings](crate::outside), in the units of that crate. `None` unless the
    /// list has [`blocks::outside(COUNT)`](blocks::outside).
    ///
    /// They are the last ones of the error state, so in the Jacobian of a measurement model they are its last `COUNT` columns.
    pub fn outside<const COUNT: usize>(&self) -> Option<SVector<f64, COUNT>> {
        self.group(Self::outside_start::<COUNT>())
    }

    /// Where the states from outside begin in the error state, if there are `COUNT` of them.
    const fn outside_start<const COUNT: usize>() -> Option<usize> {
        match Groups::chosen::<N, B>().outside {
            Some(start) if N.saturating_sub(start) == COUNT => Some(start),
            _ => None,
        }
    }

    /// This state with another [scale error of the odometer](Self::odometer_scale), rounded to `T`. One without that state
    /// stays as it is.
    #[must_use]
    pub fn with_odometer_scale(self, error: f64) -> Self {
        self.with_group(Groups::chosen::<N, B>().odometer_scale, &[error])
    }

    /// The scale error of the odometer, as a ratio: 0.01 if it reads one percent more than the vehicle moves. `None`
    /// without a [block](blocks::ODOMETER_SCALE) for it.
    ///
    /// Wheels have one if they are smaller or larger than stated. It counts for both speeds of every
    /// [`OdometrySample`](crate::OdometrySample), whichever source that is from, so a filter with this block should get
    /// the odometry of one sensor. While there is GNSS, the velocity is known and shows it. The filter takes it
    /// for constant.
    pub fn odometer_scale(&self) -> Option<f64> {
        self.group::<1>(Groups::chosen::<N, B>().odometer_scale)
            .map(|error| error.x)
    }

    /// What the antenna of the GNSS receiver is farther from the IMU along each axis of the body than the
    /// [settings](crate::InsConfig::gnss_lever_arm) say. `None` without a [block](blocks::GNSS_LEVER_ARM) for it.
    ///
    /// The models of a GNSS fix add it to the lever arm of the settings. A filter learns it while the vehicle turns: a
    /// vehicle that only goes straight can't tell it from an error of its position.
    pub fn gnss_lever_arm(&self) -> Option<Vec3<Body, Position>> {
        self.group::<3>(Groups::chosen::<N, B>().lever_arm).map(Vec3::from_si)
    }

    /// The scale errors and the misalignment of the IMU. `None` without [states](Self#extra-states) for them. With
    /// [some of its parts](blocks::ACCEL_SCALE) only, the numbers of the others are zero.
    pub fn imu_calibration(&self) -> Option<ImuCalibration> {
        let groups = Groups::chosen::<N, B>();
        groups.calibration?;
        let mut numbers = SVector::<f64, CALIBRATION_STATES>::zeros();
        for (element, number) in numbers.iter_mut().enumerate() {
            let place = groups.calibration_element(element).map(|place| groups.before(place));
            if let Some(extra) = place.and_then(|place| self.extra.get(place)) {
                *number = wide(*extra);
            }
        }
        Some(ImuCalibration {
            accel: Matrix3::from_iterator(numbers.iter().copied()),
            gyro: Matrix3::from_iterator(numbers.iter().skip(9).copied()),
        })
    }

    /// This state with its biases and extra states converted to the scalar type `U`, for example
    /// to compare an `f32` filter with `f64` truth.
    pub fn cast<U: RealField + Copy>(&self) -> NavState<U, E, N, B> {
        let () = Self::DIMENSIONS_AGREE;
        NavState {
            position: self.position,
            velocity: self.velocity,
            attitude: self.attitude,
            accel_bias: self.accel_bias.map(wide).map(narrow),
            gyro_bias: self.gyro_bias.map(wide).map(narrow),
            extra: self.extra.map(wide).map(narrow),
        }
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> Manifold for NavState<T, E, N, B> {
    type Scalar = T;
    type Dim = Const<N>;

    fn boxplus(&self, delta: &Tangent<Self>) -> Self {
        let () = Self::DIMENSIONS_AGREE;
        let groups = Groups::chosen::<N, B>();
        let part = |start| delta.fixed_rows::<3>(start).into_owned();
        let turn: Vector3<f64> = part(6).map(wide);
        let attitude = So3::<f64, Left>::from_unit_quaternion(*self.attitude.raw()).boxplus(&turn);
        Self {
            position: self.position + Vec3::from_si(part(0).map(wide)),
            velocity: self.velocity + Vec3::from_si(part(3).map(wide)),
            attitude: Rot::from_raw(*attitude.unit_quaternion()),
            accel_bias: groups
                .accel_bias
                .map_or(self.accel_bias, |start| self.accel_bias + part(start)),
            gyro_bias: groups
                .gyro_bias
                .map_or(self.gyro_bias, |start| self.gyro_bias + part(start)),
            extra: self.extra + delta.fixed_rows::<E>(groups.extra),
        }
    }

    fn boxminus(&self, base: &Self) -> Tangent<Self> {
        let () = Self::DIMENSIONS_AGREE;
        // The large coordinates are subtracted in `f64`, and only the differences narrowed.
        let attitude = |state: &Self| So3::<f64, Left>::from_unit_quaternion(*state.attitude.raw());
        let position = (self.position - base.position).si().map(narrow);
        let velocity = (self.velocity - base.velocity).si().map(narrow);
        let turn = attitude(self).boxminus(&attitude(base)).map(narrow);
        let mut error = SVector::<T, N>::zeros();
        error.fixed_rows_mut::<3>(0).copy_from(&position);
        error.fixed_rows_mut::<3>(3).copy_from(&velocity);
        error.fixed_rows_mut::<3>(6).copy_from(&turn);
        let groups = Groups::chosen::<N, B>();
        if let Some(start) = groups.accel_bias {
            let difference = self.accel_bias - base.accel_bias;
            error.fixed_rows_mut::<3>(start).copy_from(&difference);
        }
        if let Some(start) = groups.gyro_bias {
            let difference = self.gyro_bias - base.gyro_bias;
            error.fixed_rows_mut::<3>(start).copy_from(&difference);
        }
        error
            .fixed_rows_mut::<E>(groups.extra)
            .copy_from(&(self.extra - base.extra));
        error
    }

    /// Only the attitude is curved, so the rest is the identity. Without this, a filter would find it by moving the state
    /// along each of its dimensions, both ways.
    fn reset_jacobian(&self, correction: &Tangent<Self>) -> Option<OMatrix<T, Const<N>, Const<N>>>
    where
        DefaultAllocator: Allocator<Const<N>, Const<N>>,
    {
        let turn: Vector3<f64> = correction.fixed_rows::<3>(6).into_owned().map(wide);
        let mut jacobian = OMatrix::<T, Const<N>, Const<N>>::identity();
        let of_attitude = left_jacobian(&turn).map(narrow);
        jacobian.view_mut((6, 6), (3, 3)).copy_from(&of_attitude);
        Some(jacobian)
    }
}

/// How the rotation by `turn`, a rotation vector, changes if that changes a little: `exp(turn + small)` is
/// `exp(left_jacobian(turn) * small) * exp(turn)`.
fn left_jacobian(turn: &Vector3<f64>) -> Matrix3<f64> {
    /// Below this angle, the first terms of the series are exact in `f64`, and the closed form isn't.
    const SMALL: f64 = 1e-2;
    let angle_squared = turn.norm_squared();
    let angle = libm::sqrt(angle_squared);
    let (once, twice) = if angle < SMALL {
        let squared = angle_squared;
        (
            0.5 - squared / 24.0 + squared * squared / 720.0,
            1.0 / 6.0 - squared / 120.0 + squared * squared / 5_040.0,
        )
    } else {
        (
            (1.0 - libm::cos(angle)) / angle_squared,
            (angle - libm::sin(angle)) / (angle_squared * angle),
        )
    };
    let cross = turn.cross_matrix();
    Matrix3::identity() + cross * once + cross * cross * twice
}

/// `value` as an `f64`.
pub(crate) fn wide<T: RealField>(value: T) -> f64 {
    // `RealField` promises this conversion. It is exact for `f32` and `f64`, so the check that
    // "unchecked" skips has nothing to find.
    nalgebra::convert_unchecked(value)
}

/// `value` rounded to the filter's scalar type.
pub(crate) fn narrow<T: RealField>(value: f64) -> T {
    nalgebra::convert(value)
}

/// The state at the end of the interval of `motion`, starting from `state`.
///
/// The state's biases and its calibration of the IMU are removed from the motion first, and are themselves held
/// constant, as are the other extra states. Everything is computed in `f64`.
pub fn mechanize<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    motion: &Motion,
) -> NavState<T, E, N, B> {
    mechanize_in::<OnEarth, T, E, N, B>(state, motion)
}

/// [`mechanize`] in other surroundings.
pub(crate) fn mechanize_in<S: Surroundings, T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    motion: &Motion,
) -> NavState<T, E, N, B> {
    let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
    let duration = motion.duration;
    let (rotation, velocity_change) = remove_biases(state, motion);
    // The specific force is turned into the axes of the position at the middle of the interval, to
    // first order in how these turn.
    let turned = state.attitude * velocity_change;
    let specific_force_change = turned - S::rate().cross(turned) * (duration / 2.0);
    let velocity = advance_velocity::<S, T, E, N, B>(state, specific_force_change, duration);
    NavState {
        position: state.position + (state.velocity + velocity) * (duration / 2.0),
        velocity,
        attitude: advance_attitude::<S>(state.attitude, rotation, duration),
        ..*state
    }
}

/// The rotation and velocity change of `motion` with the biases and the calibration of `state` taken out.
pub(crate) fn remove_biases<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    motion: &Motion,
) -> (Vec3<Body, RotationVector>, Vec3<Body, LinearVelocity>) {
    let (bias_turn, bias_change) = sensor_errors(state, motion);
    let rotation = motion.rotation - bias_turn;
    // The last term takes the gyroscope's error out of the rotation correction already applied.
    let velocity = motion.velocity - bias_change - bias_turn.cross(motion.velocity) * 0.5;
    (rotation, velocity)
}

/// What the biases and the calibration of `state` have added to the rotation and to the velocity change of `motion`.
pub(crate) fn sensor_errors<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    motion: &Motion,
) -> (Vec3<Body, RotationVector>, Vec3<Body, LinearVelocity>) {
    let turn = state.gyro_bias() * motion.duration;
    let change = state.accel_bias() * motion.duration;
    // The matrices are for the true motion, but the measured one is off by so little that it does as well.
    state.imu_calibration().map_or((turn, change), |calibration| {
        (
            turn + Vec3::from_si(calibration.gyro * motion.rotation.si()),
            change + Vec3::from_si(calibration.accel * motion.velocity.si()),
        )
    })
}

/// The velocity at the end of an interval, with gravity taken at its middle position and the
/// Coriolis acceleration at its middle velocity.
fn advance_velocity<S: Surroundings, T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    state: &NavState<T, E, N, B>,
    specific_force_change: Vec3<Ecef, LinearVelocity>,
    duration: Time,
) -> Vec3<Ecef, LinearVelocity> {
    let start = state.velocity;
    let gravity = S::gravity(&(state.position + start * (duration / 2.0)));
    let acceleration_at = |velocity| gravity - S::rate().cross(velocity) * 2.0;
    let middle = start + (specific_force_change + acceleration_at(start) * duration) * 0.5;
    start + specific_force_change + acceleration_at(middle) * duration
}

/// The attitude after the body has turned by `rotation` relative to inertial space while the
/// surroundings turned for `duration`.
fn advance_attitude<S: Surroundings>(
    attitude: Rot<Body, Ecef>,
    rotation: Vec3<Body, RotationVector>,
    duration: Time,
) -> Rot<Body, Ecef> {
    let around = UnitQuaternion::from_scaled_axis(*(S::rate() * -duration).si());
    let body = UnitQuaternion::from_scaled_axis(*rotation.si());
    let turned = around * attitude.raw() * body;
    Rot::from_raw(UnitQuaternion::new_normalize(turned.into_inner()))
}

#[cfg(test)]
mod tests {
    use super::blocks::{ACCEL_BIAS, ALL, BARO_BIAS, GYRO_BIAS, IMU_CALIBRATION, MAG_BIAS, NONE, STANDARD, WIND};
    use super::{
        Groups, ImuCalibration, NavState, NavState15, NavState16, NavState19, NavState33, mechanize, narrow, wide,
    };
    use crate::{
        AngularRate, Body, Covariance, Ecef, EcefPoint, FixVelocity, Geodetic, GnssFix, ImuIncrement,
        LatitudeLongitude, LinearAcceleration, LinearVelocity, Micros, Motion, Ned, PositionModel, RollPitchHeading,
        Rot, Vec3, earth_rate, gravity,
    };
    use estimate::covariance::{Covariance as _, Dense};
    use estimate::filter::{Filter, Predict, Update};
    use estimate::gaussian::Ekf;
    use estimate::manifold::{Manifold, axioms};
    use nalgebra::{Matrix3, RealField, SMatrix, SVector, UnitQuaternion, Vector1, Vector3, Vector4};
    use uom::si::f64::{Angle, Length, Time};
    use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, time, velocity};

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

    /// The rotation by these angles, in radians.
    fn turn(roll: f64, pitch: f64, heading: f64) -> UnitQuaternion<f64> {
        let angles = RollPitchHeading {
            roll: Angle::new::<angle::radian>(roll),
            pitch: Angle::new::<angle::radian>(pitch),
            heading: Angle::new::<angle::radian>(heading),
        };
        *Rot::<Body, Ned>::from_roll_pitch_heading(angles).raw()
    }

    /// Checks both manifold axioms between two states that differ in every part.
    fn check_axioms<const E: usize, const N: usize, const B: u32>() {
        let mut base: NavState<f64, E, N, B> = NavState::new(
            place(45.0, -75.0, 100.0).to_ecef(),
            Vec3::earth_fixed::<velocity::meter_per_second>(200.0, -100.0, 50.0),
            Rot::from_raw(turn(0.3, -0.2, 1.1)),
        )
        .with_biases(
            Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.1, -0.2, 0.3),
            Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.01, 0.02, -0.03),
        );
        base.extra = SVector::repeat(2.0);
        let mut target = NavState::new(
            base.position + Vec3::earth_fixed::<length::meter>(-300.0, 20.0, 5.0),
            Vec3::earth_fixed::<velocity::meter_per_second>(-3.0, 4.0, 5.0),
            Rot::from_raw(turn(-1.0, 0.7, -2.0)),
        );
        target.extra = SVector::repeat(-1.0);
        let delta = SVector::<f64, N>::from_fn(|row, _| 0.1 * f64::from(u8::try_from(row).unwrap()) - 0.7);
        axioms::check(&base, &target, &delta, 1e-8).unwrap();
    }

    /// The Jacobian must be what the definition gives: move the correction along each dimension, both ways.
    #[test]
    fn the_reset_jacobian_is_that_of_small_steps() {
        const STEP: f64 = 1e-6;
        let position = place(48.0, 11.0, 500.0).to_ecef();
        let start = NavState19::<f64>::new(position, Vec3::zeros(), Rot::from_raw(turn(0.3, -0.2, 2.0)));
        for size in [0.0, 1e-9, 1e-4, 0.009_9, 0.010_1, 0.5, 3.0] {
            let mut correction = SVector::<f64, 19>::repeat(0.01);
            let along = Vector3::new(0.48, -0.6, 0.64);
            correction.fixed_rows_mut::<3>(6).copy_from(&(along * size));
            let end = start.boxplus(&correction);
            let exact = start.reset_jacobian(&correction).unwrap();
            for column in 0..19 {
                let mut small = SVector::<f64, 19>::zeros();
                small[column] = STEP;
                let ahead = start.boxplus(&(correction + small)).boxminus(&end);
                let behind = start.boxplus(&(correction - small)).boxminus(&end);
                let numerical = (ahead - behind) / (2.0 * STEP);
                // A position is only known to a nanometre, which is a thousandth of a step.
                let limit = if column < 3 { 2e-3 } else { 1e-8 };
                let error = (exact.column(column) - numerical).amax();
                assert!(error < limit, "{error} in column {column} after a turn by {size}");
            }
        }
    }

    #[test]
    fn the_error_state_satisfies_the_manifold_axioms() {
        check_axioms::<0, 15, STANDARD>();
        check_axioms::<1, 16, STANDARD>();
        check_axioms::<4, 19, STANDARD>();
        check_axioms::<6, 21, STANDARD>();
        check_axioms::<24, 39, STANDARD>();
    }

    #[test]
    fn a_state_with_any_list_of_blocks_satisfies_the_manifold_axioms() {
        check_axioms::<0, 9, NONE>();
        check_axioms::<0, 12, ACCEL_BIAS>();
        check_axioms::<2, 14, { GYRO_BIAS | WIND }>();
        check_axioms::<3, 15, { ACCEL_BIAS | MAG_BIAS }>();
        check_axioms::<18, 27, IMU_CALIBRATION>();
        check_axioms::<24, 39, { ALL }>();
    }

    /// The lists that name the blocks of each standard state, with its number of dimensions.
    const STANDARD_LISTS: [(usize, u32); 12] = [
        (15, BIASES),
        (16, BIASES | BARO_BIAS),
        (17, BIASES | WIND),
        (18, BIASES | BARO_BIAS | WIND),
        (19, BIASES | BARO_BIAS | MAG_BIAS),
        (21, BIASES | BARO_BIAS | MAG_BIAS | WIND),
        (33, BIASES | IMU_CALIBRATION),
        (34, BIASES | BARO_BIAS | IMU_CALIBRATION),
        (35, BIASES | WIND | IMU_CALIBRATION),
        (36, BIASES | BARO_BIAS | WIND | IMU_CALIBRATION),
        (37, BIASES | BARO_BIAS | MAG_BIAS | IMU_CALIBRATION),
        (39, ALL),
    ];
    const BIASES: u32 = ACCEL_BIAS | GYRO_BIAS;

    /// So a state that lists the blocks of a standard one computes what that one does.
    #[test]
    fn a_list_of_the_standard_blocks_puts_them_where_the_standard_state_has_them() {
        for (dimensions, list) in STANDARD_LISTS {
            assert_eq!(Groups::with(dimensions, list), Groups::of(dimensions), "{dimensions}");
            assert_eq!(
                Groups::with(dimensions, STANDARD),
                Groups::of(dimensions),
                "{dimensions}"
            );
        }
    }

    #[test]
    fn a_list_puts_its_blocks_one_after_the_other() {
        let groups = Groups::with(17, GYRO_BIAS | MAG_BIAS | WIND).unwrap();
        assert_eq!((groups.accel_bias, groups.gyro_bias), (None, Some(9)));
        assert_eq!((groups.baro, groups.mag, groups.wind), (None, Some(12), Some(15)));
        assert_eq!((groups.calibration, groups.extra, groups.dimensions), (None, 12, 17));
        assert_eq!(Groups::with(9, NONE), Some(Groups::NONE));
    }

    #[test]
    fn a_part_of_the_calibration_has_its_numbers_and_no_other() {
        use std::vec::Vec;

        use super::blocks::{ACCEL_MISALIGNMENT, ACCEL_SCALE, GYRO_MISALIGNMENT, GYRO_SCALE, IMU_CALIBRATION};
        let places = |groups: Groups| {
            (0..19)
                .map(|element| groups.calibration_element(element))
                .collect::<Vec<_>>()
        };
        let scales = Groups::with(15, ACCEL_SCALE | GYRO_SCALE).unwrap();
        let mut expected = [None; 19];
        for (place, element) in [0, 4, 8, 9, 13, 17].into_iter().enumerate() {
            expected[element] = Some(9 + place);
        }
        assert_eq!(places(scales), expected);
        let rest = Groups::with(18, GYRO_BIAS | GYRO_MISALIGNMENT).unwrap();
        let of_gyro: Vec<_> = places(rest).into_iter().skip(9).collect();
        let (x, o) = (None, |place| Some(place));
        assert_eq!(of_gyro, [x, o(12), o(13), o(14), x, o(15), o(16), o(17), x, x]);
        assert!(places(rest).iter().take(9).all(Option::is_none));
        assert!(rest.has_calibration_of(true) && !rest.has_calibration_of(false));
        let whole = Groups::with(27, IMU_CALIBRATION).unwrap();
        let parts = Groups::with(27, ACCEL_SCALE | ACCEL_MISALIGNMENT | GYRO_SCALE | GYRO_MISALIGNMENT);
        assert_eq!(parts, Some(whole));
        assert_eq!(
            places(whole).into_iter().flatten().collect::<Vec<_>>(),
            (9..27).collect::<Vec<_>>()
        );
        // The whole and a part of it at once is no list.
        assert_eq!(Groups::with(27, IMU_CALIBRATION | GYRO_SCALE), None);
        assert_eq!(Groups::with(30, IMU_CALIBRATION | GYRO_SCALE), None);
    }

    #[test]
    fn a_state_with_a_part_of_the_calibration_keeps_that_part() {
        use super::blocks::{ACCEL_BIAS, GYRO_SCALE};
        let full = crate::process::sample_state().imu_calibration().unwrap();
        let state = crate::process::sample_of::<3, 15, { ACCEL_BIAS | GYRO_SCALE }>();
        let kept = state.imu_calibration().unwrap();
        assert_eq!(kept.accel, Matrix3::zeros());
        assert_eq!(kept.gyro, Matrix3::from_diagonal(&full.gyro.diagonal()));
        let moved = state.boxplus(&SVector::<f64, 15>::from_fn(
            |row, _| if row == 13 { 1e-3 } else { 0.0 },
        ));
        let change = moved.imu_calibration().unwrap().gyro - kept.gyro;
        assert!((change - Matrix3::from_diagonal(&Vector3::new(0.0, 1e-3, 0.0))).amax() < 1e-15);
    }

    #[test]
    fn there_is_no_state_with_another_size_than_its_blocks_or_with_an_unknown_block() {
        assert_eq!(Groups::with(15, GYRO_BIAS | WIND), None);
        assert_eq!(Groups::with(9, 1 << 30), None);
        assert_eq!(Groups::with(20, STANDARD), None);
        assert_eq!(Groups::with(15, STANDARD | WIND), None);
    }

    #[test]
    fn the_states_of_a_list_are_counted_for_the_caller() {
        use super::blocks::{error_states, extra_states};
        const LIST: u32 = GYRO_BIAS | MAG_BIAS | WIND;
        type Counted = NavState<f64, { extra_states(LIST) }, { error_states(LIST) }, LIST>;
        assert_eq!(Counted::layout().states().count(), 17);
        assert_eq!((error_states(LIST), extra_states(LIST)), (17, 5));
        assert_eq!((error_states(NONE), extra_states(NONE)), (9, 0));
        assert_eq!(
            (error_states(super::blocks::ALL), extra_states(super::blocks::ALL)),
            (39, 24)
        );
        // Neither is a list of blocks.
        assert_eq!((error_states(STANDARD), error_states(1 << 30)), (0, 0));
        assert_eq!(error_states(super::blocks::outside(32)), 0);
        // Named twice, a block is there once.
        assert_eq!(error_states(GYRO_BIAS | GYRO_BIAS), 12);
    }

    #[test]
    fn a_bias_without_a_block_stays_zero() {
        let (accel_bias, gyro_bias) = biases();
        let at_rest = state_at(Vec3::zeros());
        let state = NavState::<f64, 0, 12, GYRO_BIAS>::new(at_rest.position, at_rest.velocity, at_rest.attitude)
            .with_biases(accel_bias, gyro_bias);
        assert_eq!(state.accel_bias(), Vec3::zeros());
        assert_eq!(state.gyro_bias(), gyro_bias);
        let moved = state.boxplus(&SVector::repeat(0.5));
        assert_eq!(moved.accel_bias(), Vec3::zeros());
        assert_eq!(
            moved.boxminus(&state).fixed_rows::<3>(9).into_owned(),
            Vector3::repeat(0.5)
        );
    }

    /// A filter of nine states takes a position fix and steps on.
    #[test]
    fn a_filter_without_any_block_runs() {
        let start = state_at(Vec3::earth_fixed::<velocity::meter_per_second>(20.0, -10.0, 5.0));
        let state = NavState::<f64, 0, 9, NONE>::new(start.position, start.velocity, start.attitude);
        let deviations = [10.0, 1.0, 0.1];
        let variances = SVector::<f64, 9>::from_fn(|row, _| deviations[row / 3] * deviations[row / 3]);
        let mut filter = Ekf::new(state, Dense::new(SMatrix::from_diagonal(&variances)).unwrap()).unwrap();
        let measured = start.position + Vec3::earth_fixed::<length::meter>(4.0, -3.0, 2.0);
        let fix = GnssFix {
            position: measured,
            position_covariance: Covariance::from_standard_deviations::<length::centimeter>([10.0; 3]),
            has_height: true,
            velocity: FixVelocity::None,
        };
        let model = PositionModel::<f64>::new(&fix, Vec3::zeros()).unwrap();
        filter.update(&model, &EcefPoint::new(measured)).unwrap();
        let motion = Motion {
            rotation: Vec3::zeros(),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 0.0, -0.0981),
            duration: Time::new::<time::second>(0.01),
        };
        filter.predict(&crate::process::tests::NOISE, &motion).unwrap();
        let belief = filter.belief();
        assert!((belief.mean().position - measured).si().norm() < 0.3);
        let sigma = belief.covariance().dense().diagonal().map(f64::sqrt);
        assert!(sigma.fixed_rows::<3>(0).amax() < 0.12, "{sigma}");
    }

    /// Checks that a state with these dimensions has the groups that `present` says, and that each can be set without the
    /// others.
    fn check_groups<const E: usize, const N: usize>(present: [bool; 4]) {
        let at_rest = state_at(Vec3::zeros());
        let empty = NavState::<f64, E, N>::new(at_rest.position, at_rest.velocity, at_rest.attitude);
        let baro = Length::new::<length::meter>(3.0);
        let mag = Vec3::forward_right_down::<magnetic_flux_density::tesla>(1e-6, -2e-6, 5e-7);
        let wind = Vec3::north_east_down::<velocity::meter_per_second>(4.0, -7.0, 0.0);
        let calibration = ImuCalibration {
            accel: Matrix3::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0) * 1e-3,
            gyro: Matrix3::new(9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0) * -1e-3,
        };
        let full = empty
            .with_imu_calibration(&calibration)
            .with_wind(wind)
            .with_mag_bias(mag)
            .with_baro_bias(baro);
        let [has_baro, has_mag, has_wind, has_calibration] = present;
        assert_eq!(full.baro_bias(), has_baro.then_some(baro), "{N}");
        assert_eq!(full.mag_bias(), has_mag.then_some(mag), "{N}");
        assert_eq!(full.wind(), has_wind.then_some(wind), "{N}");
        assert_eq!(full.imu_calibration(), has_calibration.then_some(calibration), "{N}");
        // Every extra state belongs to a group, since none is zero any more.
        assert!(full.extra.iter().all(|number| *number != 0.0), "{N}");
        assert_eq!(empty.boxplus(&full.boxminus(&empty)).extra, full.extra);
    }

    #[test]
    fn each_group_of_extra_states_can_be_there_without_the_others() {
        check_groups::<0, 15>([false, false, false, false]);
        check_groups::<1, 16>([true, false, false, false]);
        check_groups::<2, 17>([false, false, true, false]);
        check_groups::<3, 18>([true, false, true, false]);
        check_groups::<4, 19>([true, true, false, false]);
        check_groups::<6, 21>([true, true, true, false]);
        check_groups::<18, 33>([false, false, false, true]);
        check_groups::<19, 34>([true, false, false, true]);
        check_groups::<20, 35>([false, false, true, true]);
        check_groups::<21, 36>([true, false, true, true]);
        check_groups::<22, 37>([true, true, false, true]);
        check_groups::<24, 39>([true, true, true, true]);
    }

    #[test]
    fn the_calibration_takes_what_the_imu_adds_out_of_the_motion() {
        let calibration = ImuCalibration {
            accel: Matrix3::new(3.0, -1.0, 2.0, 0.5, -2.0, 1.0, 0.0, 2.0, 4.0) * 1e-3,
            gyro: Matrix3::new(-5.0, 4.0, 1.0, 2.0, 3.0, -4.0, 1.0, 0.0, 2.0) * 1e-3,
        };
        let at_rest = state_at(Vec3::zeros());
        let ideal = NavState33::<f64>::new(at_rest.position, at_rest.velocity, at_rest.attitude);
        let truth = Motion {
            rotation: Vec3::forward_right_down::<angle::radian>(0.02, -0.01, 0.03),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.05, 0.02, -0.1),
            duration: Time::new::<time::second>(0.01),
        };
        let measured = Motion {
            rotation: truth.rotation + Vec3::from_si(calibration.gyro * truth.rotation.si()),
            velocity: truth.velocity + Vec3::from_si(calibration.accel * truth.velocity.si()),
            ..truth
        };
        let expected = mechanize(&ideal, &truth);
        let errors = |state: &NavState33<f64>| {
            let error = state.boxminus(&expected);
            (error.fixed_rows::<3>(3).norm(), error.fixed_rows::<3>(6).norm())
        };
        let (velocity, attitude) = errors(&mechanize(&ideal, &measured));
        let corrected = mechanize(&ideal.with_imu_calibration(&calibration), &measured);
        let (velocity_left, attitude_left) = errors(&corrected);
        // What is left is of second order: the calibration times itself.
        assert!(
            velocity > 1e-4 && velocity_left < 0.02 * velocity,
            "{velocity} {velocity_left}"
        );
        assert!(
            attitude > 1e-4 && attitude_left < 0.02 * attitude,
            "{attitude} {attitude_left}"
        );
    }

    #[test]
    fn a_rotation_error_is_about_the_earth_fixed_axes() {
        let state = state_at(Vec3::zeros());
        let mut delta = SVector::<f64, 15>::zeros();
        delta.fixed_rows_mut::<3>(6).copy_from(&Vector3::new(0.1, -0.2, 0.05));
        let turned = state.boxplus(&delta);
        let turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.1, -0.2, 0.05));
        assert!(turned.attitude.raw().angle_to(&(turn * state.attitude.raw())) < 1e-12);
    }

    fn state_at(velocity: Vec3<crate::Ecef, LinearVelocity>) -> NavState15<f64> {
        NavState::new(
            place(45.0, -75.0, 100.0).to_ecef(),
            velocity,
            Rot::from_raw(turn(0.3, -0.2, 1.1)),
        )
    }

    /// Biases whose numbers have no exact `f32`.
    fn biases() -> (Vec3<Body, LinearAcceleration>, Vec3<Body, AngularRate>) {
        (
            Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.1, -0.2, 1e-7),
            Vec3::forward_right_down::<angular_velocity::degree_per_second>(0.3, 1e-5, -7.0),
        )
    }

    #[test]
    fn a_new_state_has_no_biases_and_no_extra_states() {
        let NavState { position, attitude, .. } = state_at(Vec3::zeros());
        let state: NavState16<f32> = NavState::new(position, Vec3::zeros(), attitude);
        assert_eq!(state.position, position);
        assert_eq!(state.accel_bias(), Vec3::zeros());
        assert_eq!(state.gyro_bias(), Vec3::zeros());
        assert_eq!(state.baro_bias(), Some(Length::default()));
    }

    #[test]
    fn the_extra_states_are_the_biases_of_the_barometer_and_the_magnetometer() {
        let baro = Length::new::<length::meter>(3.0);
        let mag = Vec3::forward_right_down::<magnetic_flux_density::tesla>(1e-6, -2e-6, 5e-7);
        let state = state_at(Vec3::zeros()).with_baro_bias(baro).with_mag_bias(mag);
        assert_eq!((state.baro_bias(), state.mag_bias()), (None, None));
        let NavState {
            position,
            velocity,
            attitude,
            ..
        } = state;
        let state = NavState16::<f64>::new(position, velocity, attitude)
            .with_baro_bias(baro)
            .with_mag_bias(mag);
        assert_eq!((state.baro_bias(), state.mag_bias()), (Some(baro), None));
        let without = NavState19::<f64>::new(position, velocity, attitude);
        let state = without.with_baro_bias(baro).with_mag_bias(mag);
        assert_eq!((state.baro_bias(), state.mag_bias()), (Some(baro), Some(mag)));
        // The order of the error state.
        let expected = Vector4::new(3.0, 1e-6, -2e-6, 5e-7);
        assert_eq!(state.boxminus(&without).fixed_rows::<4>(15).into_owned(), expected);
    }

    #[test]
    fn biases_are_read_as_they_were_given() {
        let bits = |vector: &Vector3<f64>| [vector.x, vector.y, vector.z].map(f64::to_bits);
        let (accel_bias, gyro_bias) = biases();
        let state = state_at(Vec3::zeros()).with_biases(accel_bias, gyro_bias);
        assert_eq!(bits(state.accel_bias().si()), bits(accel_bias.si()));
        assert_eq!(bits(state.gyro_bias().si()), bits(gyro_bias.si()));
    }

    #[test]
    fn a_single_precision_state_rounds_its_biases() {
        let (accel_bias, gyro_bias) = biases();
        let state = state_at(Vec3::zeros()).cast::<f32>().with_biases(accel_bias, gyro_bias);
        let near = |found: &Vector3<f64>, given: &Vector3<f64>| {
            found.iter().zip(given).all(|(found, given)| {
                assert_ne!(found.to_bits(), given.to_bits(), "nothing was rounded");
                (found - given).abs() < 1e-6 * given.abs()
            })
        };
        assert!(near(state.accel_bias().si(), accel_bias.si()));
        assert!(near(state.gyro_bias().si(), gyro_bias.si()));
    }

    #[test]
    fn a_single_precision_state_keeps_a_centimetre() {
        let state = state_at(Vec3::zeros()).cast::<f32>();
        let mut delta = SVector::<f32, 15>::zeros();
        delta[0] = 0.01;
        let moved = state.boxplus(&delta).boxminus(&state);
        let error = (moved - delta).amax();
        assert!(error < 1e-6, "lost {error:e} m");
    }

    /// The covariance diagonal and the size of the attitude correction after an `Ekf` with the
    /// scalar type `T` takes one position fix, whose antenna the attitude error moves.
    fn update_with_reset<T: RealField + Copy>() -> (SVector<f64, 15>, f64) {
        let start = state_at(Vec3::earth_fixed::<velocity::meter_per_second>(20.0, -10.0, 5.0));
        let lever_arm = Vec3::forward_right_down::<length::meter>(2.0, 0.5, -1.0);
        let turned = start.attitude.raw() * turn(0.2, -0.3, 0.4);
        let measured = start.position + Rot::<Body, Ecef>::from_raw(turned) * lever_arm;
        let deviations = [1.0, 1.0, 0.3, 0.1, 0.01];
        let variances = SVector::<T, 15>::from_fn(|row, _| narrow(deviations[row / 3] * deviations[row / 3]));
        let covariance = Dense::new(SMatrix::from_diagonal(&variances)).unwrap();
        let mut filter = Ekf::new(start.cast::<T>(), covariance)
            .unwrap()
            .with_covariance_reset(true);
        let fix = GnssFix {
            position: measured,
            position_covariance: Covariance::from_standard_deviations::<length::centimeter>([10.0; 3]),
            has_height: true,
            velocity: FixVelocity::None,
        };
        let model = PositionModel::new(&fix, lever_arm).unwrap();
        filter.update(&model, &EcefPoint::new(measured)).unwrap();
        let belief = filter.belief();
        let correction = belief.mean().attitude.raw().angle_to(start.attitude.raw());
        (belief.covariance().dense().diagonal().map(wide), correction)
    }

    #[test]
    fn the_covariance_reset_by_differences_holds_in_single_precision() {
        let (single, single_correction) = update_with_reset::<f32>();
        let (double, double_correction) = update_with_reset::<f64>();
        assert!(single_correction > 0.1 && double_correction > 0.1);
        for (row, (single, double)) in single.iter().zip(&double).enumerate() {
            let difference = (single - double).abs() / double;
            assert!(difference < 1e-3, "row {row}: {single:e} against {double:e}");
        }
    }

    /// Mechanizes 60 s of 100 Hz samples from a vehicle that holds its attitude and its
    /// Earth-relative velocity, so that its end position is known exactly.
    fn cruise_for_a_minute(start: NavState15<f64>) -> NavState15<f64> {
        let interval = Micros(10_000);
        let dt = interval.as_time();
        let to_body = start.attitude.inverse();
        let mut state = start;
        let mut previous = None;
        for step in 0..6000 {
            let middle = start.position + start.velocity * ((f64::from(step) + 0.5) * dt);
            let specific_force = earth_rate().cross(start.velocity) * 2.0 - gravity(&middle);
            let current = ImuIncrement {
                angle: to_body * (earth_rate() * dt),
                velocity: to_body * (specific_force * dt),
                interval,
            };
            state = mechanize(&state, &Motion::corrected(previous.as_ref(), &current));
            previous = Some(current);
        }
        state
    }

    #[test]
    fn standing_still_stays_still() {
        let start = state_at(Vec3::zeros());
        let end = cruise_for_a_minute(start);
        assert!((end.position - start.position).norm().get::<length::meter>() < 1e-4);
        assert!(end.velocity.norm().get::<velocity::meter_per_second>() < 1e-5);
        assert!(end.attitude.raw().angle_to(start.attitude.raw()) < 1e-10);
    }

    #[test]
    fn a_steady_cruise_follows_a_straight_earth_fixed_line() {
        let start = state_at(Vec3::earth_fixed::<velocity::meter_per_second>(200.0, -100.0, 50.0));
        let end = cruise_for_a_minute(start);
        let expected = start.position + start.velocity * Time::new::<time::second>(60.0);
        assert!((end.position - expected).norm().get::<length::meter>() < 1e-3);
        assert!(
            (end.velocity - start.velocity)
                .norm()
                .get::<velocity::meter_per_second>()
                < 1e-5
        );
        assert!(end.attitude.raw().angle_to(start.attitude.raw()) < 1e-10);
    }

    #[test]
    fn one_long_step_matches_many_short_ones() {
        let start = state_at(Vec3::earth_fixed::<velocity::meter_per_second>(200.0, -100.0, 50.0));
        let whole = Motion {
            rotation: Vec3::zeros(),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(2.0, 1.0, -1.5),
            duration: Time::new::<time::second>(0.1),
        };
        let part = Motion {
            velocity: whole.velocity / 1000.0,
            duration: whole.duration / 1000.0,
            ..whole
        };
        let long = mechanize(&start, &whole);
        let short = (0..1000).fold(start, |state, _| mechanize(&state, &part));
        assert!((long.position - short.position).norm().get::<length::meter>() < 1e-5);
        assert!(
            (long.velocity - short.velocity)
                .norm()
                .get::<velocity::meter_per_second>()
                < 1e-6
        );
    }

    #[test]
    fn biases_are_removed_from_the_motion() {
        let unbiased = state_at(Vec3::earth_fixed::<velocity::meter_per_second>(10.0, 0.0, 0.0));
        let accel_bias = Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.5, -0.4, 0.3);
        let gyro_bias = Vec3::forward_right_down::<angular_velocity::radian_per_second>(-0.2, 0.3, 0.1);
        let biased = unbiased.with_biases(accel_bias, gyro_bias);
        let duration = Time::new::<time::second>(0.01);
        let raw = Motion {
            rotation: Vec3::forward_right_down::<angle::radian>(0.02, -0.05, 0.01),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.1, 0.3, -0.98),
            duration,
        };
        let turned = (gyro_bias * duration).cross(raw.velocity);
        let clean = Motion {
            rotation: raw.rotation - gyro_bias * duration,
            velocity: raw.velocity - accel_bias * duration - turned * 0.5,
            duration,
        };
        let expected = mechanize(&unbiased, &clean).with_biases(accel_bias, gyro_bias);
        assert_eq!(mechanize(&biased, &raw), expected);
    }

    #[test]
    fn mechanizing_leaves_biases_and_extra_states_alone() {
        let start = place(0.0, 0.0, 0.0);
        let attitude = start.ned_to_ecef() * Rot::level_north();
        let mut state: NavState16<f32> = NavState::new(start.to_ecef(), Vec3::zeros(), attitude).with_biases(
            Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.1, 0.2, 0.3),
            Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.01, 0.02, 0.03),
        );
        state.extra = Vector1::new(4.0);
        let motion = Motion {
            rotation: Vec3::zeros(),
            velocity: Vec3::zeros(),
            duration: Time::new::<time::second>(0.01),
        };
        let next = mechanize(&state, &motion);
        assert_eq!(next.accel_bias(), state.accel_bias());
        assert_eq!(next.gyro_bias(), state.gyro_bias());
        assert_eq!(next.extra, state.extra);
        assert_ne!(next.velocity, state.velocity);
    }

    #[test]
    fn casting_changes_only_the_precision_of_biases_and_extra_states() {
        let mut double: NavState16<f64> = NavState::new(
            Vec3::earth_fixed::<length::meter>(1_000_000.1, -2.0, 3.0),
            Vec3::earth_fixed::<velocity::meter_per_second>(0.1, 0.2, 0.3),
            Rot::from_raw(turn(0.1, 0.2, 0.3)),
        )
        .with_biases(
            Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.5, -0.25, 0.1),
            Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.125, 0.2, -1.0),
        );
        double.extra = Vector1::new(0.3);
        let single = double.cast::<f32>();
        assert_eq!(single.position, double.position);
        assert_eq!(single.velocity, double.velocity);
        assert_eq!(single.attitude, double.attitude);
        assert_eq!(single.accel_bias, Vector3::new(0.5_f32, -0.25, 0.1));
        assert_eq!(single.gyro_bias, Vector3::new(0.125_f32, 0.2, -1.0));
        assert_eq!(single.extra, Vector1::new(0.3_f32));
        let back = single.cast::<f64>();
        assert!((back.accel_bias - double.accel_bias).norm() < 1e-7);
        assert!((back.gyro_bias - double.gyro_bias).norm() < 1e-7);
        assert!((back.extra - double.extra).norm() < 1e-7);
    }
}
