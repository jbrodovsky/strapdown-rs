//! What a flight in the simulator does: the world that it is in, the autopilot's parts, and the legs or the mission to
//! fly.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Deserializer};

use super::sections::{numbered_sections, part_section};
use super::{ConfigError, Date, EstimatorConfig, Output, REPLAY, estimator_section, read};

/// The settings of a flight in the simulator.
///
/// The parts that a file leaves out, and their settings, are those with which the autopilot is tested.
///
/// # Examples
///
/// ```
/// use std::path::PathBuf;
///
/// use strapdown_cli::config::{
///     ControllerConfig, ControllerKind, Date, EstimatorConfig, EstimatorKind, FlightConfig, GuidanceConfig, LegConfig,
///     Output, SensorsConfig, SimulatorKind, SimulatorSource, StartConfig, VehicleConfig, VehicleKind, WindConfig,
/// };
///
/// let config = FlightConfig {
///     source: SimulatorSource {
///         kind: SimulatorKind::Simulator,
///         seed: 1,
///         date: Date { year: 2026, month: 6, day: 21 },
///         start: StartConfig {
///             latitude_deg: 45.0,
///             longitude_deg: 10.0,
///             height_m: 250.0,
///             course_deg: 0.0,
///             speed_m_s: None,
///         },
///         wind: WindConfig::Steady { to_north_m_s: 3.0, to_east_m_s: -4.0 },
///         sensors: SensorsConfig::default(),
///     },
///     vehicle: VehicleConfig { kind: VehicleKind::Multirotor },
///     estimator: EstimatorConfig::new(EstimatorKind::Ekf),
///     guidance: GuidanceConfig::LineOfSight { lookahead_m: None },
///     controller: ControllerConfig { kind: ControllerKind::Geometric },
///     leg: vec![LegConfig::Line { north_m: 200.0, east_m: 0.0, height_m: 260.0, speed_m_s: 5.0 }],
///     mission: None,
///     output: Output::new(PathBuf::from("target/flight")),
/// };
/// let file = r#"
///     [source]
///     kind = "simulator"
///     seed = 1
///     date = 2026-06-21
///
///     [source.start]
///     latitude_deg = 45.0
///     longitude_deg = 10.0
///     height_m = 250.0
///     course_deg = 0.0
///
///     [source.wind]
///     kind = "steady"
///     to_north_m_s = 3.0
///     to_east_m_s = -4.0
///
///     [vehicle]
///     kind = "multirotor"
///
///     [estimator]
///     kind = "ekf"
///
///     [guidance]
///     kind = "line-of-sight"
///
///     [controller]
///     kind = "geometric"
///
///     [[leg]]
///     kind = "line"
///     north_m = 200.0
///     east_m = 0.0
///     height_m = 260.0
///     speed_m_s = 5.0
///
///     [output]
///     folder = "target/flight"
/// "#;
/// assert_eq!(toml::from_str::<FlightConfig>(file)?, config);
/// # Ok::<(), toml::de::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlightConfig {
    /// The simulated world.
    pub source: SimulatorSource,
    /// The vehicle.
    pub vehicle: VehicleConfig,
    /// The one estimator that the autopilot flies with. To compare it with others, replay the flight's log.
    #[serde(deserialize_with = "estimator_section")]
    pub estimator: EstimatorConfig,
    /// The law that steers along a leg.
    pub guidance: GuidanceConfig,
    /// What holds the attitude.
    pub controller: ControllerConfig,
    /// The legs, in the order in which they are flown. A flight has legs or a mission, and not both.
    #[serde(default, deserialize_with = "leg_sections")]
    pub leg: Vec<LegConfig>,
    /// The mission to fly in place of legs, from the ground to the ground.
    #[serde(default)]
    pub mission: Option<MissionSource>,
    /// Where the results go.
    pub output: Output,
}

impl FlightConfig {
    /// Reads the config file at `path`.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if the file cannot be read, is not TOML, lacks a key, has a key or a part that is not
    /// known, or is for a replay. [`run`](crate::fly::run) checks the values.
    pub fn read(path: &Path) -> Result<Self, ConfigError> {
        read(path, REPLAY)
    }
}

/// Where a flight has its mission from.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MissionSource {
    /// The mission file, which [`MissionConfig`](super::MissionConfig) describes. The path is relative to the folder in
    /// which the program runs.
    pub file: PathBuf,
}

fn leg_sections<'de, D: Deserializer<'de>>(sections: D) -> Result<Vec<LegConfig>, D::Error> {
    numbered_sections(sections, "leg")
}

/// The simulated world: its random numbers, its date, the start, the wind and the sensors.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimulatorSource {
    /// What kind of source it is. A flight has only this one.
    pub kind: SimulatorKind,
    /// Which random numbers the sensors and the gusts get. The same config with the same seed gives the same flight, bit
    /// for bit.
    pub seed: u64,
    /// The day of the flight, for the [Earth's magnetic field](crate::magnetic_field).
    pub date: Date,
    /// Where the flight starts, and how.
    pub start: StartConfig,
    /// The wind.
    #[serde(default)]
    pub wind: WindConfig,
    /// The sensors.
    #[serde(default)]
    pub sensors: SensorsConfig,
}

/// The kind of a flight's source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SimulatorKind {
    /// The simulator.
    Simulator,
}

/// Where a flight starts, and how.
///
/// With legs, the vehicle is in the air already, in steady flight. With a mission, it stands on the ground: a multirotor
/// on its feet, and a fixed-wing on a launcher.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StartConfig {
    /// The latitude, in degrees.
    pub latitude_deg: f64,
    /// The longitude, in degrees.
    pub longitude_deg: f64,
    /// The height above the ellipsoid, in metres. With a mission, it is that of the ground.
    pub height_m: f64,
    /// The course over the ground, in degrees clockwise from north. The nose of a multirotor points there too, and so
    /// does the launcher of a fixed-wing.
    pub course_deg: f64,
    /// The speed, in m/s: over the ground for a multirotor, and through the air for a fixed-wing. `None` is 0 for the
    /// first, and 25 for the second.
    ///
    /// With a mission, it is how fast a fixed-wing leaves its launcher, over the ground, and `None` is 24. A multirotor
    /// has none then.
    #[serde(default)]
    pub speed_m_s: Option<f64>,
}

/// The wind. In a config file, `kind` says which. It is given by where it blows to, so one that comes from the west has
/// `to_east_m_s` above zero.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
// `remote` makes `Self::deserialize`, for the trait's method of the same name below.
#[serde(remote = "Self", rename_all = "lowercase", deny_unknown_fields)]
pub enum WindConfig {
    /// Still air. It has no keys, and the braces are what refuses any.
    None {},
    /// The same wind everywhere.
    Steady {
        /// How fast the air moves to the north, in m/s.
        to_north_m_s: f64,
        /// How fast it moves to the east, in m/s.
        to_east_m_s: f64,
    },
    /// A steady wind with [gusts](strapdown_physics::Gusts). They need one height above the ground and one airspeed for
    /// the whole flight.
    ///
    /// Both are stated here, and not taken from the start and the legs. A flight knows only its height above the
    /// ellipsoid, and the airspeed of a multirotor depends on where it flies. It also means that another leg doesn't
    /// change the gusts.
    Gusts {
        /// How fast the air moves to the north without the gusts, in m/s.
        to_north_m_s: f64,
        /// How fast it moves to the east, in m/s.
        to_east_m_s: f64,
        /// The wind speed at 20 feet above the ground, in m/s, which sets how strong the gusts are. They are light at 7.7,
        /// moderate at 15.4 and severe at 23.2.
        speed_at_20_feet_m_s: f64,
        /// The height of the flight above the ground, in metres: up to 304.8, which is 1000 feet.
        height_above_ground_m: f64,
        /// How fast the vehicle flies through the air, in m/s. For a multirotor that hovers, that is the speed of the
        /// wind.
        airspeed_m_s: f64,
    },
}

impl Default for WindConfig {
    fn default() -> Self {
        Self::None {}
    }
}

impl<'de> Deserialize<'de> for WindConfig {
    fn deserialize<D: Deserializer<'de>>(section: D) -> Result<Self, D::Error> {
        part_section(section, Self::deserialize)
    }
}

/// Which sensors the vehicle has besides its IMU, and the errors that are worth changing. The others are fixed.
///
/// Every measurement is available at once. An estimator can't use a late one yet, so there is no key for a delay before
/// [issue #450](https://github.com/jbrodovsky/strapdown-rs/issues/450) is done.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SensorsConfig {
    /// By how much the vehicle's vibration raises the noise of the IMU, a Bosch BMI088 at 250 Hz. 1 is one on a table.
    pub imu_vibration: f64,
    /// Whether there is a GNSS receiver.
    pub gnss: bool,
    /// The time from one fix to the next, in seconds.
    pub gnss_interval_s: f64,
    /// The standard deviations of a fix's position to the north, to the east and down, in metres.
    pub gnss_position_m: [f64; 3],
    /// The standard deviations of its velocity, in m/s.
    pub gnss_velocity_m_s: [f64; 3],
    /// From the centre of mass to the antenna, in metres forward, to the right and down. The key of the same name in
    /// the estimator is what the estimator believes.
    pub gnss_lever_arm_m: [f64; 3],
    /// A time in which the receiver gives nothing.
    pub gnss_outage: Option<OutageConfig>,
    /// Whether there is a barometer.
    pub baro: bool,
    /// Whether there is a magnetometer.
    pub mag: bool,
    /// Whether there is an airspeed sensor. `None` is yes for a fixed-wing, and no for a multirotor, which doesn't use it.
    pub airspeed: Option<bool>,
    /// Whether there is a range finder that looks down and sees the ground from 40 m on. `None` is yes for a mission,
    /// which needs one to land well, and no for legs.
    pub range: Option<bool>,
}

/// A time without GNSS.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutageConfig {
    /// When it begins, in seconds from the start of the simulation. A mission begins some time later than that, when the
    /// vehicle has found out how it stands.
    pub begin_s: f64,
    /// How long it is, in seconds.
    pub duration_s: f64,
}

impl Default for SensorsConfig {
    fn default() -> Self {
        Self {
            imu_vibration: 5.0,
            gnss: true,
            gnss_interval_s: 1.0,
            gnss_position_m: [1.5, 1.5, 3.0],
            gnss_velocity_m_s: [0.1, 0.1, 0.2],
            gnss_lever_arm_m: [0.0, 0.0, -0.1],
            gnss_outage: None,
            baro: true,
            mag: true,
            airspeed: None,
            range: None,
        }
    }
}

/// The vehicle that flies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VehicleConfig {
    /// Which one.
    pub kind: VehicleKind,
}

/// The vehicles to choose from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VehicleKind {
    /// PX4's x500, a quadrotor of 2 kg.
    Multirotor,
    /// The Aerosonde, a small aircraft with a wingspan of 2.9 m.
    FixedWing,
}

/// The law that steers along a leg. In a config file, `kind` says which.
///
/// Each setting has a default that suits the vehicle at the speed of the fastest leg.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(remote = "Self", rename_all = "kebab-case", deny_unknown_fields)]
pub enum GuidanceConfig {
    /// Crosses towards the leg at an angle that gets smaller the closer the vehicle is.
    VectorField {
        /// The angle far from the leg, in degrees.
        #[serde(default)]
        approach_angle_deg: Option<f64>,
        /// How soon the angle gets smaller, per metre. At a distance of 1 over this, it is half of the largest.
        #[serde(default)]
        gain_per_m: Option<f64>,
    },
    /// Aims at a point of the leg ahead of the vehicle.
    LineOfSight {
        /// How far ahead, in metres.
        #[serde(default)]
        lookahead_m: Option<f64>,
    },
    /// The same with an integral, which takes out a steady distance from the leg.
    IntegralLineOfSight {
        /// How far ahead, in metres.
        #[serde(default)]
        lookahead_m: Option<f64>,
        /// How quickly the integral grows, in m/s.
        #[serde(default)]
        integral_gain_m_s: Option<f64>,
    },
    /// Flies an arc to a point of the leg that is a fixed distance away.
    PurePursuit {
        /// How far away, in metres.
        #[serde(default)]
        lookahead_m: Option<f64>,
    },
}

impl<'de> Deserialize<'de> for GuidanceConfig {
    fn deserialize<D: Deserializer<'de>>(section: D) -> Result<Self, D::Error> {
        part_section(section, Self::deserialize)
    }
}

/// What holds the attitude.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControllerConfig {
    /// Which controller.
    pub kind: ControllerKind,
}

/// The attitude controllers to choose from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ControllerKind {
    /// The geometric controller, which knows the inertia and has no integral.
    Geometric,
    /// A PID for each axis.
    Pid,
}

/// A part of the path. In a config file, `kind` says which.
///
/// Places are in metres north and east of the start, and heights in metres above the ellipsoid. The speed is that over
/// the ground for a multirotor, and through the air for a fixed-wing.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(remote = "Self", rename_all = "lowercase", deny_unknown_fields)]
pub enum LegConfig {
    /// Straight from the end of the last leg, or from the start, to a point. The height changes evenly on the way.
    Line {
        /// How far north the end is.
        north_m: f64,
        /// How far east the end is.
        east_m: f64,
        /// The height at the end.
        height_m: f64,
        /// The speed, in m/s.
        speed_m_s: f64,
    },
    /// Round a centre, from the point of the circle that is closest to the end of the last leg.
    Orbit {
        /// How far north the centre is.
        north_m: f64,
        /// How far east the centre is.
        east_m: f64,
        /// The height of the whole orbit.
        height_m: f64,
        /// The speed, in m/s.
        speed_m_s: f64,
        /// The distance from the centre, in metres.
        radius_m: f64,
        /// Which way round.
        direction: OrbitDirection,
        /// How often to go round. It need not be a whole number.
        turns: f64,
    },
}

impl<'de> Deserialize<'de> for LegConfig {
    fn deserialize<D: Deserializer<'de>>(section: D) -> Result<Self, D::Error> {
        part_section(section, Self::deserialize)
    }
}

/// Which way an orbit is flown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OrbitDirection {
    /// To the right: clockwise, seen from above.
    Right,
    /// To the left: anticlockwise, seen from above.
    Left,
}
