//! What a simulation does: the vehicle, the weather, the sensors, their faults, and how many runs there are.
//!
//! `strapdown simulate` takes a [`Scenario`]. It is made in code or read from a TOML file, with the same result:
//!
//! ```toml
//! [runs]
//! count = 100
//! duration_s = 120.0
//!
//! [vehicle]
//! kind = "weave"
//!
//! [sensors]
//! imu = "bmi088"
//!
//! [sensors.gnss]
//!
//! [[fault]]
//! kind = "outage"
//! sensor = "gnss"
//! from_s = 60.0
//! until_s = 90.0
//!
//! [[estimator]]
//! kind = "ekf"
//! imu = "bmi088"
//! ```
//!
//! Everything else has a default, which the documentation of its field states. As in the config of a
//! [replay](crate::config), an unknown key is an error, and the name of a key ends in the unit of its number.

mod legs;
pub(crate) mod physics;
mod sensors;
mod truth;

pub use legs::Leg;
pub(crate) use legs::Path as LegsPath;
pub(crate) use truth::{TrueErrors, beyond_a_covariance};

use std::path::{Path, PathBuf};

use serde::Deserialize;
use strapdown_physics::{BaroErrors, GnssErrors, MagErrors};

use crate::config::{ConfigError, Date, EstimatorConfig, estimator_sections, read_file, read_file_with};

use crate::parts::{ImuPart, optional_part, part};
use crate::simulation::faults::Period;

pub(crate) use sensors::{lasting_errors, pascals_per_meter};

/// A vehicle with its sensors and estimators, and the seeds of the runs that it makes.
///
/// # Examples
///
/// ```
/// use strapdown_cli::scenario::Scenario;
///
/// let scenario = Scenario::from_toml(
///     r#"
///     runs = { count = 20, duration_s = 30.0 }
///     vehicle = { kind = "weave", speed_m_s = 15.0 }
///     sensors = { imu = "bmi088", gnss = { interval_s = 0.2 } }
///     estimator = [{ kind = "ekf", imu = "bmi088", gnss_lasting_error_ned_m = [0, 0, 0] }]
///     "#,
/// )?;
/// assert_eq!(scenario.runs.seeds(), Some(1..=20));
/// # Ok::<(), strapdown_cli::config::ConfigError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    /// How many runs there are, and how long each is.
    pub runs: Runs,
    /// The vehicle and how it moves.
    pub vehicle: Vehicle,
    /// Where the vehicle starts, and on which day.
    #[serde(default)]
    pub place: Place,
    /// The wind. `None` is a calm, and the only choice for a vehicle whose motion is prescribed, since no wind moves it.
    #[serde(default)]
    pub weather: Option<Weather>,
    /// A file of [parts](crate::parts) of your own, whose names the sensors and an estimator's `imu` can then have. It is read
    /// together with the scenario, and has no use in one that is made in code.
    #[serde(default)]
    pub parts: Option<PathBuf>,
    /// The sensors on board, and their errors.
    pub sensors: Sensors,
    /// How far off the start of the estimators is.
    #[serde(default)]
    pub start: StartDeviations,
    /// What goes wrong with the sensors.
    #[serde(default)]
    pub fault: Vec<Fault>,
    /// The estimators, which all get the same events. There must be at least one, and their names must differ. **What
    /// commands a vehicle knows the first one**; the others only listen.
    #[serde(default, deserialize_with = "estimator_sections")]
    pub estimator: Vec<EstimatorConfig>,
}

/// How many runs there are, how long each is, and when it is scored.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Runs {
    /// The seed of the first run. The others have the numbers after it. In a config file, the default is 1.
    #[serde(default = "first_seed")]
    pub first_seed: u64,
    /// How many runs there are, from 1 to 1 000 000.
    pub count: u32,
    /// How long each run is, in seconds. It ends with the last whole interval of the IMU.
    pub duration_s: f64,
    /// The errors before this time don't count, in seconds: the time that an estimator is given to settle. The default is 0.
    #[serde(default)]
    pub scored_from_s: f64,
    /// The time from one look at the errors to the next, in seconds. The default is 1.
    #[serde(default = "one")]
    pub scored_every_s: f64,
    /// At how many moments of a run the estimators are asked whether they are as wrong as they say. The moments are evenly
    /// spaced, and the last one is the end of the run. The default is 10.
    #[serde(default = "moments")]
    pub moments: u32,
}

/// A vehicle that can be simulated. In a config file, `kind` says which.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum Vehicle {
    /// One that stands still. Nothing commands it.
    Still {
        /// Where its nose points, clockwise from true north, in degrees. The default is 0.
        #[serde(default)]
        heading_deg: f64,
    },
    /// One that moves as a [`Weave`](strapdown_physics::Weave) does, whose numbers are the defaults here. Nothing
    /// commands it.
    Weave {
        /// The speed towards the north, in m/s.
        #[serde(default = "weave_speed")]
        speed_m_s: f64,
        /// The largest acceleration towards the east, in m/s^2.
        #[serde(default = "weave_acceleration")]
        acceleration_m_s2: f64,
        /// The time of one swing to the east and back, in seconds.
        #[serde(default = "weave_period")]
        period_s: f64,
        /// The largest roll rate, in rad/s.
        #[serde(default = "weave_roll_rate")]
        roll_rate_rad_s: f64,
        /// Swings from side to side and back per second.
        #[serde(default = "weave_roll_frequency")]
        roll_frequency_hz: f64,
    },
    /// One that follows a level path, one leg after the other, with its nose in the direction of travel. After the last leg it goes straight on.
    /// Nothing commands it.
    Legs {
        /// The speed at the start, in m/s. The default is 0.
        #[serde(default)]
        speed_m_s: f64,
        /// In which direction it starts, clockwise from true north, in degrees. The default is 0.
        #[serde(default)]
        heading_deg: f64,
        /// Whether it leans into its turns as an aircraft does. The default is no, as for a car.
        #[serde(default)]
        banks: bool,
        /// The legs, of which there must be at least one.
        legs: Vec<Leg>,
    },
    /// The [x500](strapdown_physics::Multirotor::x500), a quadrotor, which starts on the ground with its motors off. A
    /// program has to command it: see [`Scenario::x500`].
    X500 {
        /// Where its nose points, clockwise from true north, in degrees. The default is 0.
        #[serde(default)]
        heading_deg: f64,
    },
    /// One that the program makes.
    Own {},
}

/// Where and when the vehicle starts.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Place {
    /// The latitude, in degrees. The default is 45.
    pub latitude_deg: f64,
    /// The longitude, in degrees. The default is 10.
    pub longitude_deg: f64,
    /// The height of the start above the ellipsoid, in metres, which is also that of the ground. The default is 100.
    pub height_m: f64,
    /// The day, for the [Earth's magnetic field](crate::magnetic_field). Only a magnetometer needs it.
    pub date: Option<Date>,
}

/// The wind.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Weather {
    /// The velocity of the air towards the north, the east and down, in m/s. A west wind is positive in the second place.
    pub wind_ned_m_s: [f64; 3],
    /// What is added to it at random. `None` is a steady wind.
    #[serde(default)]
    pub gusts: Option<GustsConfig>,
}

/// The flight that the gusts are for, as in [`GustConditions`](strapdown_physics::GustConditions).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GustsConfig {
    /// The wind speed at 20 ft above the ground, which sets how strong the gusts are, in m/s. The turbulence is light at 7.7,
    /// moderate at 15 and severe at 23.
    pub speed_at_20_feet_m_s: f64,
    /// The height of the flight above the ground, in metres, up to 304.
    pub height_above_ground_m: f64,
    /// How fast the vehicle moves through the air, in m/s.
    pub airspeed_m_s: f64,
}

/// The sensors on board. A sensor that is `None` isn't there.
///
/// The biases that they have at the start are drawn with the deviations of [`StartDeviations`].
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sensors {
    /// The IMU, for its errors: a part, or a typical one of a grade, such as `tactical`. In a config file, its
    /// [name](strapdown_physics::ImuModel::name), or that of a part from the file that `parts` names.
    #[serde(deserialize_with = "part")]
    pub imu: ImuPart,
    /// What its noise is multiplied by, because the vehicle shakes it. The default is 1.
    #[serde(default = "one")]
    pub imu_noise_scale: f64,
    /// The time from one of its samples to the next, in seconds, which is a whole number of milliseconds for an x500. The
    /// default is 0.01. No other sensor can have a shorter one.
    #[serde(default = "imu_interval")]
    pub imu_interval_s: f64,
    /// The random walk of the accelerometer's bias, in m/s^2 per square root of a second. `None` is that of
    /// [`imu`](Self::imu), which is 0 for a part.
    #[serde(default)]
    pub accel_bias_walk_m_s2_per_sqrt_s: Option<f64>,
    /// The random walk of the gyroscope's bias, in rad/s per square root of a second. `None` is that of
    /// [`imu`](Self::imu), which is 0 for a part.
    #[serde(default)]
    pub gyro_bias_walk_rad_s_per_sqrt_s: Option<f64>,
    /// The GNSS receiver.
    #[serde(default)]
    pub gnss: Option<GnssSensor>,
    /// The barometer.
    #[serde(default)]
    pub baro: Option<BaroSensor>,
    /// The magnetometer.
    #[serde(default)]
    pub mag: Option<MagSensor>,
}

/// A GNSS receiver. Its noise is new in every fix. **Those of a real one last**, so set [`lasting`](Self::lasting) too, or
/// a filter does better here than it would.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GnssSensor {
    /// How many such receivers the vehicle has, from 1 to 3, each with noise of its own. `None` is 1. The first one sends
    /// a [`GnssFix`](strapdown::GnssFix). The others send a [`PositionFix`](strapdown::PositionFix) and a
    /// [`VelocityFix`](strapdown::VelocityFix) with the [source](strapdown::SourceId) 1 and 2, because a `GnssFix` doesn't say which
    /// receiver it is from. An estimator then needs no lever arm for them. With a [`sky`](Self::sky) there can be only one.
    pub receivers: Option<u8>,
    /// Which receiver it is, for its noise and its interval. In a config file, `zedf9p-rtk` or the name of a part from the file
    /// that `parts` names. It can't be had together with a [`sky`](Self::sky), which says itself how large the errors are.
    #[serde(deserialize_with = "optional_part")]
    pub model: Option<GnssErrors>,
    /// The standard deviations of the position along north, east and down, in metres. `None` is that of the `model`, or 1.5, 1.5
    /// and 3 without one and without a [`sky`](Self::sky).
    pub position_ned_m: Option<[f64; 3]>,
    /// The standard deviations of the velocity along north, east and down, in m/s. `None` is that of the `model`, or 0.1, 0.1
    /// and 0.2 without one and without a [`sky`](Self::sky).
    pub velocity_ned_m_s: Option<[f64; 3]>,
    /// The time from one fix to the next, in seconds. The first one comes after it too. `None` is that of the `model`, or 1.
    pub interval_s: Option<f64>,
    /// How long after it was measured a fix is available, in seconds. The default is 0.
    pub delay_s: f64,
    /// From the point that is navigated to the antenna, in metres forward, right and down. The default is 0. An estimator
    /// has to be told of it.
    pub lever_arm_m: [f64; 3],
    /// The satellites and the errors of the ranges to them. With this section, the defaults of `position_ned_m` and
    /// `velocity_ned_m_s` are 0, and any that are set come on top.
    pub sky: Option<SkySensor>,
    /// The errors that last from one fix to the next. Without this section there are none.
    pub lasting: Option<GnssLasting>,
    /// Times without a fix that come again and again. Without this section there are none.
    pub gaps: Option<Gaps>,
}

/// The satellites over a receiver, as in [`GnssSky`](strapdown_physics::GnssSky), whose [`open`](strapdown_physics::GnssSky::open)
/// sky has the defaults.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SkySensor {
    /// Whose satellites the receiver uses: `gps`, `gps_and_galileo` or `all`. The default is `gps_and_galileo`.
    pub systems: SkySystems,
    /// No satellite that is lower than this is used, in degrees from 0 to 90. The default is 10.
    pub mask_deg: Option<f64>,
    /// What the errors from reflected signals are multiplied by. The default is 2.
    pub multipath: Option<f64>,
    /// How long the errors from reflected signals last, in seconds. The default is 60.
    pub multipath_time_constant_s: Option<f64>,
    /// What is left of the delay in the ionosphere, straight up, in metres. The default is 1. A receiver for two frequencies has 0.
    pub ionosphere_m: Option<f64>,
    /// When the run begins in the days of the satellites, in hours. Without it, every run has a time of its own.
    pub starts_at_h: Option<f64>,
    /// The houses on both sides of a street. Without this section there are none.
    pub street: Option<StreetConfig>,
}

/// Whose satellites a receiver uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkySystems {
    /// GPS alone.
    Gps,
    /// GPS and Galileo.
    #[default]
    GpsAndGalileo,
    /// GPS, Galileo, GLONASS and `BeiDou`.
    All,
}

/// A street that goes where the vehicle goes, as in [`Street`](strapdown_physics::Street).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreetConfig {
    /// Where it leads, clockwise from true north, in degrees.
    pub direction_deg: f64,
    /// From house to house, in metres.
    pub width_m: f64,
    /// Of the houses, in metres.
    pub height_m: f64,
}

/// The errors of a receiver that last. After its time, all but 1/e of an error has made way for new error.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GnssLasting {
    /// The standard deviations of the position along north, east and down, in metres. The default is 3.5, 3.5 and 5.25,
    /// about what a phone has under an open sky.
    pub position_ned_m: [f64; 3],
    /// How long an error of the position lasts, in seconds. The default is 100.
    pub position_time_constant_s: f64,
    /// The standard deviations of the velocity along north, east and down, in m/s. The default is 0.
    pub velocity_ned_m_s: [f64; 3],
    /// How long an error of the velocity lasts, in seconds. The default is 10.
    pub velocity_time_constant_s: f64,
}

/// Times without a fix, such as under bridges. Every run has them at the same times.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gaps {
    /// When the first one begins, in seconds after the start.
    pub first_at_s: f64,
    /// How long each one takes, in seconds: more than zero and less than `every_s`.
    pub lasts_s: f64,
    /// The time from the beginning of one to that of the next, in seconds.
    pub every_s: f64,
}

/// A barometer. Without a `model`, it is [`BaroErrors::bmp388`](strapdown_physics::BaroErrors::bmp388).
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BaroSensor {
    /// Which barometer it is. In a config file, `bmp388` or the name of a part from the file that `parts` names.
    #[serde(deserialize_with = "optional_part")]
    pub model: Option<BaroErrors>,
    /// The standard deviation of its noise, in pascals. `None` is that of the model: 1.3 for a BMP388.
    pub noise_pa: Option<f64>,
    /// The time from one reading to the next, in seconds. `None` is that of the model: 0.02 for a BMP388.
    pub interval_s: Option<f64>,
}

/// A magnetometer. Without a `model`, it is [`MagErrors::rm3100`](strapdown_physics::MagErrors::rm3100).
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MagSensor {
    /// Which magnetometer it is. In a config file, `rm3100` or the name of a part from the file that `parts` names.
    #[serde(deserialize_with = "optional_part")]
    pub model: Option<MagErrors>,
    /// The standard deviation of its noise, in microteslas. `None` is that of the model: 0.015 for an RM3100.
    pub noise_ut: Option<f64>,
    /// The time from one reading to the next, in seconds. `None` is that of the model: 0.01 for an RM3100.
    pub interval_s: Option<f64>,
}

/// The standard deviations of the errors with which each run starts. They are drawn anew in every run, and the estimators
/// are told these deviations.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StartDeviations {
    /// Of the position along each axis, in metres. The default is 2.
    pub position_m: f64,
    /// Of the velocity along each axis, in m/s. The default is 0.2.
    pub velocity_m_s: f64,
    /// Of the tilt about north and about east, in degrees. The default is 1.
    pub tilt_deg: f64,
    /// Of the heading, in degrees. The default is 2.
    pub heading_deg: f64,
    /// Of the accelerometer's bias, in m/s^2. `None` is 0.03 for a part. For a grade, the bias is as large as is usual for it,
    /// and the estimators are also told of its scale error and misalignment, as
    /// [`ImuErrors::filter_noise`](strapdown_physics::ImuErrors::filter_noise) says.
    pub accel_bias_m_s2: Option<f64>,
    /// Of the gyroscope's bias, in rad/s. `None` is 0.001 for a part, and what is usual for a grade.
    pub gyro_bias_rad_s: Option<f64>,
    /// Of the barometer's bias, in metres. `None` is the accuracy of its [`model`](BaroSensor::model), or 4, which is about the 50 Pa
    /// of a BMP388, if there is none.
    pub baro_bias_m: Option<f64>,
    /// Of the magnetometer's bias, in microteslas. The default is 0.5.
    pub mag_bias_ut: f64,
}

/// The most GNSS receivers of a simulated vehicle.
pub(crate) const MOST_RECEIVERS: u8 = 3;

/// Something that goes wrong with a sensor, in every run at the same time. In a config file, `kind` says what.
///
/// What was measured after `from_s` and up to `until_s` is wrong. Both are in seconds from the start of a run, and
/// without an `until_s`, it stays wrong to the end.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Fault {
    /// A sensor is silent.
    Outage {
        /// Which one.
        sensor: SilentSensor,
        /// When it begins.
        from_s: f64,
        /// When it ends.
        #[serde(default)]
        until_s: Option<f64>,
    },
    /// The positions of the first GNSS receiver are off by the same distance, and it doesn't say so.
    GnssOffset {
        /// How far, in metres north, east and down.
        offset_ned_m: [f64; 3],
        /// When it begins.
        from_s: f64,
        /// When it ends.
        #[serde(default)]
        until_s: Option<f64>,
    },
    /// The positions of one GNSS receiver go off ever further, and it doesn't say so.
    GnssDrift {
        /// Which one: 0 is the first, and the default. The others have the number of their
        /// [source](GnssSensor::receivers).
        #[serde(default)]
        receiver: u8,
        /// How much further each second, in m/s north, east and down.
        drift_ned_m_s: [f64; 3],
        /// When it begins.
        from_s: f64,
        /// When it ends. The positions are then right at once.
        #[serde(default)]
        until_s: Option<f64>,
    },
    /// The IMU has another bias on top of its own.
    ImuBias {
        /// That of the accelerometer, in m/s^2 forward, right and down. The default is 0.
        #[serde(default)]
        accel_m_s2: [f64; 3],
        /// That of the gyroscope, in rad/s about forward, right and down. The default is 0.
        #[serde(default)]
        gyro_rad_s: [f64; 3],
        /// When it begins.
        from_s: f64,
        /// When it ends.
        #[serde(default)]
        until_s: Option<f64>,
    },
}

/// A sensor that can fall silent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SilentSensor {
    /// The GNSS receivers, all of them.
    Gnss,
    /// The barometer.
    Baro,
    /// The magnetometer.
    Mag,
}

const fn first_seed() -> u64 {
    1
}

const fn one() -> f64 {
    1.0
}

const fn moments() -> u32 {
    10
}

const fn imu_interval() -> f64 {
    0.01
}

const fn weave_speed() -> f64 {
    25.0
}

const fn weave_acceleration() -> f64 {
    6.0
}

const fn weave_period() -> f64 {
    12.0
}

const fn weave_roll_rate() -> f64 {
    0.6
}

const fn weave_roll_frequency() -> f64 {
    2.0
}

impl Default for Place {
    fn default() -> Self {
        Self {
            latitude_deg: 45.0,
            longitude_deg: 10.0,
            height_m: 100.0,
            date: None,
        }
    }
}

impl Default for GnssLasting {
    fn default() -> Self {
        Self {
            position_ned_m: [3.5, 3.5, 5.25],
            position_time_constant_s: 100.0,
            velocity_ned_m_s: [0.0; 3],
            velocity_time_constant_s: 10.0,
        }
    }
}

impl Default for StartDeviations {
    fn default() -> Self {
        Self {
            position_m: 2.0,
            velocity_m_s: 0.2,
            tilt_deg: 1.0,
            heading_deg: 2.0,
            accel_bias_m_s2: None,
            gyro_bias_rad_s: None,
            baro_bias_m: None,
            mag_bias_ut: 0.5,
        }
    }
}

impl Scenario {
    /// Reads the scenario file at `path`.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if the file cannot be read, is not TOML, lacks a key, or has a key or a part that is not
    /// known. A [simulation](crate::simulation) checks the values.
    pub fn read(path: &Path) -> Result<Self, ConfigError> {
        read_file(path)
    }

    /// As [`read`](Self::read), with this `number` under `key`, whether the file has one there or not.
    ///
    /// A key is the names of the sections and that of the number, with dots between them, such as `sensors.gnss.delay_s`. A key in
    /// `estimator` is that of every estimator.
    ///
    /// # Errors
    ///
    /// Those of [`read`](Self::read), and a [`ConfigError`] if the file has no such section, or a section can't have such a key.
    pub fn read_with(path: &Path, key: &str, number: f64) -> Result<Self, ConfigError> {
        read_file_with(path, key, number)
    }

    /// Reads a scenario from `text`, which is what a scenario file has in it.
    ///
    /// # Errors
    ///
    /// The same as [`read`](Self::read), but for the file. The error calls it `scenario`.
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        crate::config::from_toml(Path::new("scenario"), text)
    }

    /// What the files of its parts don't state and is made up for, a line for each sensor and estimator that this is about.
    pub fn gaps(&self) -> Vec<String> {
        let limit = |is_there: bool, key| if is_there { Vec::new() } else { vec![key] };
        let baro = self.sensors.baro.and_then(|baro| baro.model);
        let mag = self.sensors.mag.and_then(|mag| mag.model);
        let mut baro_gaps = baro.map_or_else(Vec::new, |baro| limit(baro.limit.value < f64::MAX, "range_hpa"));
        if self.start.baro_bias_m.is_none() && baro.is_some_and(|baro| baro.bias.value <= 0.0) {
            baro_gaps.push("accuracy_pa");
        }
        let mag_gaps = mag.map_or_else(Vec::new, |mag| limit(mag.limit.value < f64::MAX, "range_ut"));
        let walks = [
            (
                "accel.bias_walk_ug_per_sqrt_s",
                self.sensors.accel_bias_walk_m_s2_per_sqrt_s,
            ),
            (
                "gyro.bias_walk_deg_h_per_sqrt_s",
                self.sensors.gyro_bias_walk_rad_s_per_sqrt_s,
            ),
        ];
        let is_set = |key: &str| walks.iter().any(|(name, walk)| *name == key && walk.is_some());
        let mut imu_gaps = self.sensors.imu.gaps();
        // The grade is for a filter only.
        imu_gaps.retain(|key| *key != "grade" && !is_set(key));
        let sensors = [
            ("imu", imu_gaps, "A range has no limit then, and an error is zero"),
            (
                "baro",
                baro_gaps,
                "A range has no limit then, and the bias is one of 4 m",
            ),
            ("mag", mag_gaps, "A range has no limit then"),
        ];
        let sensors = sensors.into_iter().filter(|(_, gaps, _)| !gaps.is_empty());
        sensors
            .map(|(sensor, gaps, instead)| {
                let gaps = gaps.join("`, `");
                format!("sensors.{sensor}: the file of the part states no `{gaps}`. {instead}")
            })
            .chain(self.estimator.iter().flat_map(EstimatorConfig::gaps))
            .collect()
    }
}

impl Runs {
    /// The seeds of the runs, or `None` if there is no run or a seed would be larger than there are.
    pub fn seeds(&self) -> Option<std::ops::RangeInclusive<u64>> {
        let others = self.count.checked_sub(1)?;
        Some(self.first_seed..=self.first_seed.checked_add(u64::from(others))?)
    }
}

impl Fault {
    /// When the fault begins and ends. `None` if one of the times can't be used, or it would end before it begins.
    pub(crate) fn period(&self) -> Option<Period> {
        let (Self::Outage { from_s, until_s, .. }
        | Self::GnssOffset { from_s, until_s, .. }
        | Self::GnssDrift { from_s, until_s, .. }
        | Self::ImuBias { from_s, until_s, .. }) = *self;
        Period::from_seconds(from_s, until_s)
    }
}
