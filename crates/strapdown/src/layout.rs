//! Which states a filter has, in which order, and which of them each measurement shows.
//!
//! What a filter estimates follows from its settings. A program that prints a covariance, checks a config or draws an
//! error budget needs to know it, and can ask instead of repeating the rules:
//!
//! | Navigator | States | Measurements |
//! |---|---|---|
//! | [`Ins`](crate::Ins) | [`NavState::layout`](crate::NavState::layout) | [`InsConfig::observations`](crate::InsConfig::observations) |
//! | [`LocalNavigator`](crate::LocalNavigator) | [`layout`](crate::LocalNavigator::layout) | [`LocalConfig::observations`](crate::LocalConfig::observations) |
//! | [`PlanarNavigator`](crate::PlanarNavigator) | [`layout`](crate::PlanarNavigator::layout) | [`PlanarConfig::observations`](crate::PlanarConfig::observations) |
//! | [`RedundantIns`](crate::RedundantIns) | [`states`](crate::RedundantIns::states): those of one filter for each IMU | those of the filter |
//!
//! # Examples
//!
//! ```
//! use strapdown::NavState19;
//!
//! let layout = NavState19::<f64>::layout();
//! let bias = layout.states().nth(15).unwrap();
//! assert_eq!((bias.block.name(), bias.component, bias.unit), ("barometer bias", "up", "m"));
//! assert_eq!(bias.block.needed_by(), Some("barometer"));
//! ```

use estimate::blocks::{Block, BlockPlace, Component, Label, Layout};
use nalgebra::{RealField, SVector};

use crate::state::{Groups, blocks};
use crate::{MeasurementKind, NavState, OutsideStates, SourceId};

/// States that belong together, because they are one quantity along several axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateBlock {
    /// Where the vehicle is.
    Position,
    /// How fast it moves over the ground.
    Velocity,
    /// Which way the axes of the body point.
    Attitude,
    /// Which way the nose points, on a plane.
    Heading,
    /// How fast the vehicle turns, on a plane.
    TurnRate,
    /// How fast the speeds along the axes of the body change, on a plane.
    SpeedChange,
    /// What the accelerometer reads above the truth.
    AccelBias,
    /// What the gyroscope reads above the truth.
    GyroBias,
    /// How far the height of the barometer is above the true one.
    BaroBias,
    /// What the magnetometer reads above the Earth's field.
    MagBias,
    /// How the air moves.
    Wind,
    /// The scale errors and the misalignment of the accelerometer.
    AccelCalibration,
    /// The scale errors and the misalignment of the gyroscope.
    GyroCalibration,
    /// What the lever arm of the GNSS antenna is longer than the settings say.
    GnssLeverArm,
    /// How far the positions of the GNSS receiver are off for longer than a fix.
    GnssError,
    /// How much older a GNSS fix is than its stamp.
    GnssDelay,
    /// The scale error of an odometer.
    OdometerScale,
    /// The current of the water.
    WaterCurrent,
    /// What a crate outside of this one [brings](crate::OutsideBlock), with the name that it gives. The name is empty in a layout that
    /// wasn't [told](StateLayout::with_outside).
    Outside(&'static str),
}

impl StateBlock {
    /// The name for a table.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Position => "position",
            Self::Velocity => "velocity",
            Self::Attitude => "attitude",
            Self::Heading => "heading",
            Self::TurnRate => "turn rate",
            Self::SpeedChange => "speed change",
            Self::AccelBias => "accelerometer bias",
            Self::GyroBias => "gyroscope bias",
            Self::BaroBias => "barometer bias",
            Self::MagBias => "magnetometer bias",
            Self::Wind => "wind",
            Self::AccelCalibration => "accelerometer calibration",
            Self::GyroCalibration => "gyroscope calibration",
            Self::GnssLeverArm => "GNSS lever arm",
            Self::GnssError => "GNSS error",
            Self::GnssDelay => "GNSS delay",
            Self::OdometerScale => "odometer scale",
            Self::WaterCurrent => "water current",
            Self::Outside(name) => name,
        }
    }

    /// The sensor that the states are there for. `None` for those of the motion itself.
    pub const fn needed_by(self) -> Option<&'static str> {
        match self {
            Self::AccelBias | Self::AccelCalibration => Some("accelerometer"),
            Self::GyroBias | Self::GyroCalibration => Some("gyroscope"),
            Self::BaroBias => Some("barometer"),
            Self::GnssLeverArm | Self::GnssError | Self::GnssDelay => Some("GNSS receiver"),
            Self::MagBias => Some("magnetometer"),
            Self::Wind => Some("airspeed sensor"),
            Self::OdometerScale => Some("odometer"),
            Self::WaterCurrent => Some("water speed sensor"),
            Self::Position | Self::Velocity | Self::Attitude | Self::Heading | Self::TurnRate | Self::SpeedChange => {
                None
            }
            // Only the crate that brings them knows.
            Self::Outside(_) => None,
        }
    }
}

/// One element of the error state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateRow {
    /// Its place in the error state, and its row in the covariance.
    pub index: usize,
    /// What it is a part of.
    pub block: StateBlock,
    /// Which part: an axis. For a calibration, `right by forward` is what each unit along forward adds to the reading along
    /// right.
    pub component: &'static str,
    /// The unit of the error. Empty for a ratio.
    pub unit: &'static str,
}

/// The states of a block.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BlockRows {
    block: StateBlock,
    components: &'static [Component],
}

/// The components with these names, all in one unit.
macro_rules! components {
    ($unit:literal: $($name:literal),+) => {
        &[$(Component::new($name, $unit)),+]
    };
}

/// All of a calibration, column by column as in an [`ImuCalibration`](crate::ImuCalibration).
const CALIBRATION: &[Component] = components!("":
    "forward by forward",
    "right by forward",
    "down by forward",
    "forward by right",
    "right by right",
    "down by right",
    "forward by down",
    "right by down",
    "down by down"
);
/// Those on the diagonal of a calibration.
const SCALES: &[Component] = components!("": "forward by forward", "right by right", "down by down");
/// The others of a calibration.
const MISALIGNMENTS: &[Component] = components!("":
    "right by forward",
    "down by forward",
    "forward by right",
    "down by right",
    "forward by down",
    "right by down"
);
/// What the states from outside are called if nobody said.
const NAMELESS: &[Component] = &[Component::new("", ""); blocks::MOST_OUTSIDE as usize];

const fn rows(block: StateBlock, components: &'static [Component]) -> BlockRows {
    BlockRows { block, components }
}

/// The states that every [`NavState`] has, with the first three blocks along these axes.
macro_rules! common {
    ($($axis:literal),+) => {
        [
            rows(StateBlock::Position, components!("m": $($axis),+)),
            rows(StateBlock::Velocity, components!("m/s": $($axis),+)),
            rows(StateBlock::Attitude, components!("rad": $($axis),+)),
            rows(StateBlock::AccelBias, components!("m/s^2": "forward", "right", "down")),
            rows(StateBlock::GyroBias, components!("rad/s": "forward", "right", "down")),
        ]
    };
}

static ON_EARTH: [BlockRows; 5] = common!("x", "y", "z");
static IN_A_ROOM: [BlockRows; 5] = common!("north", "east", "down");
/// The order is that of the numbers in the planar filter's state.
static ON_A_PLANE: [BlockRows; 9] = [
    rows(StateBlock::Position, components!("m": "north", "east")),
    rows(StateBlock::Heading, components!("rad": "down")),
    rows(StateBlock::Velocity, components!("m/s": "forward", "right")),
    rows(StateBlock::TurnRate, components!("rad/s": "down")),
    rows(StateBlock::SpeedChange, components!("m/s^2": "forward", "right")),
    rows(StateBlock::GyroBias, components!("rad/s": "down")),
    rows(StateBlock::AccelBias, components!("m/s^2": "forward", "right")),
    rows(StateBlock::MagBias, components!("T": "forward", "right")),
    rows(StateBlock::GnssError, components!("m": "north", "east")),
];
/// The [extra states](NavState#extra-states), in their order.
static EXTRA: [BlockRows; 10] = [
    rows(StateBlock::BaroBias, components!("m": "up")),
    rows(StateBlock::MagBias, components!("T": "forward", "right", "down")),
    rows(StateBlock::Wind, components!("m/s": "north", "east")),
    rows(StateBlock::AccelCalibration, CALIBRATION),
    rows(StateBlock::GyroCalibration, CALIBRATION),
    rows(StateBlock::GnssLeverArm, components!("m": "forward", "right", "down")),
    rows(StateBlock::GnssError, components!("m": "north", "east", "down")),
    rows(StateBlock::OdometerScale, components!("": "error")),
    rows(StateBlock::WaterCurrent, components!("m/s": "north", "east")),
    rows(StateBlock::GnssDelay, components!("s": "delay")),
];

/// The states of a filter, in the order of its error state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateLayout {
    first: &'static [BlockRows],
    /// Which biases of the IMU are among the first blocks, and which of the [`EXTRA`] blocks follow. Those of a planar
    /// filter are none.
    extra: Groups,
    /// What the states from outside are called.
    outside: &'static OutsideStates,
}

/// The names of the states from outside in a layout that wasn't told.
static NOT_TOLD: OutsideStates = OutsideStates { name: "", states: &[] };

impl StateLayout {
    /// That of a [`NavState`](crate::NavState) with these extra states.
    pub(crate) const fn on_earth(extra: Groups) -> Self {
        Self {
            first: &ON_EARTH,
            extra,
            outside: &NOT_TOLD,
        }
    }

    /// That of a [`NavState`] with the blocks of `list`, which is joined from the constants of
    /// [`blocks`] and known only when the program runs. `None` if the list names a block that there
    /// isn't, as [`STANDARD`](crate::blocks::STANDARD) does, which is no list.
    ///
    /// [`NavState::layout`](crate::NavState::layout) gives the same for a list in a type.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::{NavState, StateBlock, StateLayout, blocks};
    ///
    /// let list = blocks::GYRO_BIAS | blocks::MAG_BIAS;
    /// let layout = StateLayout::of_blocks(list).ok_or("not a list")?;
    /// assert!(layout.has(StateBlock::MagBias) && !layout.has(StateBlock::BaroBias));
    /// assert_eq!(layout.states().count(), blocks::error_states(list));
    /// assert_eq!(layout, NavState::<f64, 3, 15, { blocks::GYRO_BIAS | blocks::MAG_BIAS }>::layout());
    /// assert_eq!(StateLayout::of_blocks(blocks::STANDARD), None);
    /// # Ok::<(), &str>(())
    /// ```
    #[must_use]
    pub const fn of_blocks(list: u32) -> Option<Self> {
        match Groups::listed(list) {
            Some(extra) => Some(Self::on_earth(extra)),
            None => None,
        }
    }

    /// That of a [`NavState`](crate::NavState) along the axes of a room.
    pub(crate) const fn in_a_room(extra: Groups) -> Self {
        Self {
            first: &IN_A_ROOM,
            extra,
            outside: &NOT_TOLD,
        }
    }

    /// That of the planar filter.
    pub(crate) const fn on_a_plane() -> Self {
        Self {
            first: &ON_A_PLANE,
            extra: Groups {
                gyro_bias: Some(8),
                accel_bias: Some(9),
                ..Groups::NONE
            },
            outside: &NOT_TOLD,
        }
    }

    /// This layout with names for the [states from outside](crate::outside), which are the
    /// [`STATES`](crate::OutsideBlock::STATES) of their block. `None` if there are more names than such states, or fewer.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::{OutsideStates, StateLayout, blocks};
    ///
    /// static MOUNTING: OutsideStates = OutsideStates {
    ///     name: "camera mounting",
    ///     states: &[("pitch", "rad"), ("heading", "rad")],
    /// };
    ///
    /// let layout = StateLayout::of_blocks(blocks::GYRO_BIAS | blocks::outside(2)).ok_or("not a list")?;
    /// let layout = layout.with_outside(&MOUNTING).ok_or("not two states")?;
    /// let last = layout.states().last().ok_or("no states")?;
    /// assert_eq!((last.index, last.block.name(), last.component), (13, "camera mounting", "heading"));
    /// # Ok::<(), &str>(())
    /// ```
    #[must_use]
    pub const fn with_outside(self, outside: &'static OutsideStates) -> Option<Self> {
        if outside.states.len() != self.outside_count() {
            return None;
        }
        Some(Self { outside, ..self })
    }

    /// How many states from outside there are.
    const fn outside_count(&self) -> usize {
        match self.extra.outside {
            Some(first) => self.extra.dimensions.saturating_sub(first),
            None => 0,
        }
    }

    /// Whether the filter has the states of this block.
    pub fn has(&self, block: StateBlock) -> bool {
        let is_outside = self.extra.outside.is_some() && block == StateBlock::Outside(self.outside.name);
        is_outside || self.blocks().any(|rows| rows.block == block)
    }

    fn blocks(&self) -> impl Iterator<Item = BlockRows> + use<> {
        let groups = self.extra;
        let is_there = move |rows: &&BlockRows| match rows.block {
            StateBlock::BaroBias => groups.baro.is_some(),
            StateBlock::MagBias => groups.mag.is_some(),
            StateBlock::Wind => groups.wind.is_some(),
            StateBlock::AccelBias => groups.accel_bias.is_some(),
            StateBlock::GyroBias => groups.gyro_bias.is_some(),
            StateBlock::AccelCalibration => groups.has_calibration_of(false),
            StateBlock::GyroCalibration => groups.has_calibration_of(true),
            StateBlock::GnssLeverArm => groups.lever_arm.is_some(),
            StateBlock::GnssError => groups.gnss_error.is_some(),
            StateBlock::GnssDelay => groups.gnss_delay.is_some(),
            StateBlock::OdometerScale => groups.odometer_scale.is_some(),
            StateBlock::WaterCurrent => groups.water_current.is_some(),
            _ => true,
        };
        // Only a planar filter has these among its first, and always.
        let is_first = move |rows: &&BlockRows| {
            matches!(rows.block, StateBlock::MagBias | StateBlock::GnssError) || is_there(rows)
        };
        let blocks = self.first.iter().filter(is_first).chain(EXTRA.iter().filter(is_there));
        blocks.map(move |rows| {
            // Of a calibration, only the parts that are there.
            let components = match rows.block {
                StateBlock::AccelCalibration => groups.calibration_parts_of(false),
                StateBlock::GyroCalibration => groups.calibration_parts_of(true),
                _ => (true, true),
            };
            BlockRows {
                block: rows.block,
                components: match components {
                    (true, false) => SCALES,
                    (false, true) => MISALIGNMENTS,
                    _ => rows.components,
                },
            }
        })
    }

    /// Each state, the first one first.
    pub fn states(&self) -> impl Iterator<Item = StateRow> + use<> {
        let states = self.blocks().flat_map(|BlockRows { block, components }| {
            components
                .iter()
                .map(move |component| (block, component.name, component.unit))
        });
        states
            .chain(self.outside_states())
            .enumerate()
            .map(|(index, (block, component, unit))| StateRow {
                index,
                block,
                component,
                unit,
            })
    }

    /// The block, the name and the unit of each state from outside.
    fn outside_states(&self) -> impl Iterator<Item = (StateBlock, &'static str, &'static str)> + use<> {
        let OutsideStates { name, states } = *self.outside;
        (0..self.outside_count()).map(move |number| {
            let (component, unit) = states.get(number).copied().unwrap_or_default();
            (StateBlock::Outside(name), component, unit)
        })
    }

    /// The rows of the error vector that belong to `blocks`, for a filter of `N` states: `true` for each of them.
    ///
    /// This is what `estimate`'s `Considered` asks for, to consider a block and not to estimate it. A block that the
    /// layout doesn't have marks no row.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::{NavState19, StateBlock};
    ///
    /// let rows = NavState19::<f64>::layout().rows::<19>(&[StateBlock::BaroBias]);
    /// assert_eq!(rows.iter().filter(|row| **row).count(), 1);
    /// assert!(rows[15]);
    /// ```
    #[must_use]
    pub fn rows<const N: usize>(&self, blocks: &[StateBlock]) -> SVector<bool, N> {
        let chosen = self.select_blocks(blocks);
        SVector::from_fn(|row, _| chosen.contains(row))
    }

    /// The states for which `wanted` holds.
    pub(crate) fn select(&self, wanted: impl Fn(&StateRow) -> bool) -> StateSet {
        let bits = self.states().filter(wanted).map(|state| bit(state.index));
        StateSet(bits.fold(0, |set, bit| set | bit))
    }

    /// The states of these blocks.
    #[must_use]
    pub fn select_blocks(&self, blocks: &[StateBlock]) -> StateSet {
        self.select(|state| blocks.contains(&state.block))
    }
}

/// A block whose place gets the name of another.
struct Unnamed;

impl Label for Unnamed {
    const NAME: &'static str = "";
    const COMPONENTS: &'static [Component] = &[Component::new("", "")];
}

/// The same blocks for the tools of `estimate`, such as its error budgets, by the [names](StateBlock::name) of a
/// [`StateBlock`]. The [states from outside](crate::outside) have no names here.
///
/// # Examples
///
/// ```
/// use strapdown::NavState19;
/// use strapdown::estimate::blocks::Layout;
///
/// let last = NavState19::<f64>::blocks().last().unwrap();
/// assert_eq!((last.name, last.start, last.components.len()), ("magnetometer bias", 16, 3));
/// ```
impl<T: RealField + Copy, const E: usize, const N: usize, const B: u32> Layout for NavState<T, E, N, B> {
    const BLOCKS: usize = Groups::chosen::<N, B>().blocks();

    fn block_at(index: usize) -> Option<BlockPlace> {
        let layout = Self::layout();
        let count = layout.outside_states().count();
        let outside = NAMELESS.get(..count).filter(|states| !states.is_empty());
        let outside = outside.map(|components| rows(StateBlock::Outside(layout.outside.name), components));
        let before = layout.blocks().chain(outside.clone()).take(index);
        let start = before.fold(0_usize, |start, rows| start.saturating_add(rows.components.len()));
        let BlockRows { block, components } = layout.blocks().chain(outside).nth(index)?;
        // `estimate` lets nobody else make a place, but any that it made can be changed.
        let mut place = Block::<Unnamed, SVector<f64, 1>>::block_at(0)?;
        place.name = block.name();
        place.start = start;
        place.components = components;
        Some(place)
    }
}

/// Some states of a [`StateLayout`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateSet(u64);

impl StateSet {
    /// Whether the state with this [index](StateRow::index) is one of them.
    pub fn contains(&self, index: usize) -> bool {
        self.0 & bit(index) != 0
    }
}

/// The bit of a state in a [`StateSet`]. A state after the 64th, of which only a list with every block has some, is in none.
fn bit(index: usize) -> u64 {
    u32::try_from(index)
        .ok()
        .and_then(|index| 1_u64.checked_shl(index))
        .unwrap_or(0)
}

/// What shows some states of a filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Observer {
    /// A measurement of this kind. Its [source](SourceId) is number 0, and stands for any.
    Measurement(MeasurementKind),
    /// The gyroscope of a [`PlanarNavigator`](crate::PlanarNavigator), which measures there as any other sensor does.
    Gyroscope,
    /// The accelerometer of a [`PlanarNavigator`](crate::PlanarNavigator).
    Accelerometer,
}

impl Observer {
    /// The name for a program to read.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Measurement(kind) => match kind {
                MeasurementKind::GnssPosition => "gnss_position",
                MeasurementKind::GnssVelocity => "gnss_velocity",
                MeasurementKind::BaroHeight => "baro_height",
                MeasurementKind::Range => "range",
                MeasurementKind::MagHeading => "mag_heading",
                MeasurementKind::Airspeed => "airspeed",
                MeasurementKind::Sideslip => "sideslip",
                MeasurementKind::Position(_) => "position",
                MeasurementKind::Velocity(_) => "velocity",
                MeasurementKind::Odometry(_) => "odometry",
                MeasurementKind::WaterSpeed(_) => "water_speed",
                MeasurementKind::Heading(_) => "heading",
                MeasurementKind::StandingStill => "standing_still",
                MeasurementKind::ImuAtRest => "imu_at_rest",
                MeasurementKind::Gravity => "gravity",
                MeasurementKind::Custom(_) => "custom",
            },
            Self::Gyroscope => "gyroscope",
            Self::Accelerometer => "accelerometer",
        }
    }

    /// What gives the measurement: a sensor, another source than a GNSS receiver, or an assumption about the vehicle, which
    /// needs no sensor.
    pub const fn given_by(self) -> Giver {
        match self {
            Self::Measurement(kind) => match kind {
                MeasurementKind::GnssPosition | MeasurementKind::GnssVelocity => Giver::Gnss,
                MeasurementKind::BaroHeight => Giver::Barometer,
                MeasurementKind::Range => Giver::RangeFinder,
                MeasurementKind::MagHeading => Giver::Magnetometer,
                MeasurementKind::Airspeed => Giver::AirspeedSensor,
                MeasurementKind::Position(_)
                | MeasurementKind::Velocity(_)
                | MeasurementKind::Odometry(_)
                | MeasurementKind::WaterSpeed(_)
                | MeasurementKind::Heading(_)
                | MeasurementKind::Custom(_) => Giver::OtherSource,
                MeasurementKind::Sideslip
                | MeasurementKind::StandingStill
                | MeasurementKind::ImuAtRest
                | MeasurementKind::Gravity => Giver::Assumption,
            },
            Self::Gyroscope | Self::Accelerometer => Giver::Imu,
        }
    }
}

/// What gives a filter a measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Giver {
    /// A GNSS receiver.
    Gnss,
    /// A barometer.
    Barometer,
    /// A magnetometer.
    Magnetometer,
    /// An airspeed sensor.
    AirspeedSensor,
    /// A range finder.
    RangeFinder,
    /// The IMU, where it is measured with and not navigated by.
    Imu,
    /// A source of positions, velocities or headings that is no GNSS receiver, or of measurements of the user's own.
    OtherSource,
    /// No sensor: what the filter takes the vehicle to do, such as to stand still.
    Assumption,
}

impl Giver {
    /// The name for a person to read.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gnss => "GNSS receiver",
            Self::Barometer => "barometer",
            Self::Magnetometer => "magnetometer",
            Self::AirspeedSensor => "airspeed sensor",
            Self::RangeFinder => "range finder",
            Self::Imu => "IMU",
            Self::OtherSource => "another source",
            Self::Assumption => "an assumption",
        }
    }
}

/// The states that a measurement shows directly: those that change what it should read. Through the correlations between the states, a
/// filter learns of others from it, too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Observation {
    /// The measurement.
    pub observer: Observer,
    /// The states. **A sensor beside the point that is navigated shows more:** its position also the attitude, and its velocity
    /// also the attitude and the turn rate or the bias of the gyroscope. That is in here for the lever arm of a GNSS antenna,
    /// which the settings have, and not for that of a [`PositionFix`](crate::PositionFix) or a [`VelocityFix`](crate::VelocityFix),
    /// which each fix brings.
    pub states: StateSet,
}

/// Any source, for the kinds that have one.
pub(crate) const ANY: SourceId = SourceId(0);

/// The observation by a measurement of this `kind`.
pub(crate) const fn by(kind: MeasurementKind, states: StateSet) -> Observation {
    Observation {
        observer: Observer::Measurement(kind),
        states,
    }
}

#[cfg(test)]
pub(crate) mod tests;
