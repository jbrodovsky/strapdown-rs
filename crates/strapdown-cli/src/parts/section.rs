//! The sections of a file of parts, with the numbers in the units of a datasheet.

use serde::{Deserialize, Serialize};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Ratio, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, ratio, time, velocity,
};
use strapdown::{AccelBiasWalk, AccelNoise, GyroBiasWalk, GyroNoise, Micros, Vec3, units};
use strapdown_physics::{BaroErrors, GnssErrors, ImuErrors, ImuGrade, ImuModel, MagErrors};

/// The standard gravity, in m/s^2.
const GRAVITY: f64 = 9.806_65;
/// The median size of a normal error, in standard deviations.
const MEDIAN_OF_ONE: f64 = 0.674_489_750_196_081_7;
/// The median length of an error with two independent normal parts, in standard deviations of each.
const MEDIAN_OF_TWO: f64 = 1.177_410_022_515_474_7;
/// The time over which the bias of a barometer or a magnetometer changes: so long that it stays the same in a run.
const YEAR_IN_DAYS: f64 = 365.0;

/// What one piece costs, to a power of ten in US dollars.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub enum PriceClass {
    /// Less than 10.
    #[serde(rename = "under_10_usd")]
    Under10,
    /// From 10 to 100.
    #[serde(rename = "10_to_100_usd")]
    To100,
    /// From 100 to 1000.
    #[serde(rename = "100_to_1000_usd")]
    To1000,
    /// From 1000 to 10 000.
    #[serde(rename = "1000_to_10000_usd")]
    To10000,
    /// More than that.
    #[serde(rename = "over_10000_usd")]
    Over10000,
}

impl PriceClass {
    /// For a table.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Under10 => "< 10 USD",
            Self::To100 => "10-100 USD",
            Self::To1000 => "100-1000 USD",
            Self::To10000 => "1000-10000 USD",
            Self::Over10000 => "> 10000 USD",
        }
    }
}

/// An `[[imu]]` section.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ImuSection {
    /// What a config calls it.
    pub name: String,
    /// Where the numbers are from.
    pub source: String,
    /// In which conditions they hold.
    pub conditions: Option<String>,
    /// What it costs.
    pub price: Option<PriceClass>,
    /// Where the price is from.
    pub price_source: Option<String>,
    /// How good it is: `consumer`, `industrial`, `tactical`, `navigation` or `strategic`. A filter that estimates the calibration
    /// takes from it how large the scale errors usually are. Without it, that is `consumer`.
    pub grade: Option<Grade>,
    /// The accelerometer.
    pub accel: AccelSection,
    /// The gyroscope.
    pub gyro: GyroSection,
}

/// The name of an [`ImuGrade`] in a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Grade {
    /// [`ImuGrade::Consumer`].
    Consumer,
    /// [`ImuGrade::Industrial`].
    Industrial,
    /// [`ImuGrade::Tactical`].
    Tactical,
    /// [`ImuGrade::Navigation`].
    Navigation,
    /// [`ImuGrade::Strategic`].
    Strategic,
}

impl From<Grade> for ImuGrade {
    fn from(grade: Grade) -> Self {
        match grade {
            Grade::Consumer => Self::Consumer,
            Grade::Industrial => Self::Industrial,
            Grade::Tactical => Self::Tactical,
            Grade::Navigation => Self::Navigation,
            Grade::Strategic => Self::Strategic,
        }
    }
}

impl From<ImuGrade> for Grade {
    fn from(grade: ImuGrade) -> Self {
        match grade {
            ImuGrade::Consumer => Self::Consumer,
            ImuGrade::Industrial => Self::Industrial,
            ImuGrade::Tactical => Self::Tactical,
            ImuGrade::Navigation => Self::Navigation,
            ImuGrade::Strategic => Self::Strategic,
        }
    }
}

/// The accelerometer of an IMU. The noise and the misalignment have two keys each, since datasheets differ. A part has one of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct AccelSection {
    /// The highest output rate.
    pub max_rate_hz: Option<f64>,
    /// The widest filter that one can choose.
    pub bandwidth_hz: Option<f64>,
    /// The largest reading on either side of zero.
    pub range_g: Option<f64>,
    /// The density of the white noise.
    pub noise_ug_per_sqrt_hz: Option<f64>,
    /// The same as a random walk of the velocity.
    #[serde(skip_serializing)]
    pub velocity_random_walk_m_s_per_sqrt_h: Option<f64>,
    /// How stable the bias is in a run: the lowest point of the Allan deviation.
    pub bias_instability_ug: Option<f64>,
    /// The random walk of the bias.
    pub bias_walk_ug_per_sqrt_s: Option<f64>,
    /// The bias of a new sensor, as a standard deviation.
    pub offset_mg: Option<f64>,
    /// The scale error of a new sensor, as a standard deviation.
    pub scale_error_percent: Option<f64>,
    /// How far an axis leans towards another, as a standard deviation.
    pub cross_axis_percent: Option<f64>,
    /// The same as an angle.
    #[serde(skip_serializing)]
    pub misalignment_deg: Option<f64>,
}

/// The gyroscope of an IMU, with two keys for the noise and the misalignment as [`AccelSection`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct GyroSection {
    /// The highest output rate.
    pub max_rate_hz: Option<f64>,
    /// The widest filter that one can choose.
    pub bandwidth_hz: Option<f64>,
    /// The largest reading on either side of zero.
    pub range_deg_s: Option<f64>,
    /// The density of the white noise.
    pub noise_mdeg_s_per_sqrt_hz: Option<f64>,
    /// The same as a random walk of the angle.
    #[serde(skip_serializing)]
    pub angular_random_walk_deg_per_sqrt_h: Option<f64>,
    /// How stable the bias is in a run: the lowest point of the Allan deviation.
    pub bias_instability_deg_h: Option<f64>,
    /// The random walk of the bias.
    pub bias_walk_deg_h_per_sqrt_s: Option<f64>,
    /// The bias of a new sensor, as a standard deviation.
    pub offset_deg_s: Option<f64>,
    /// The scale error of a new sensor, as a standard deviation.
    pub scale_error_percent: Option<f64>,
    /// How far an axis leans towards another, as a standard deviation.
    pub cross_axis_percent: Option<f64>,
    /// The same as an angle.
    #[serde(skip_serializing)]
    pub misalignment_deg: Option<f64>,
    /// What 1 g adds to the rate, as a standard deviation.
    pub g_sensitivity_deg_s_per_g: Option<f64>,
}

/// A `[[gnss]]` section. The errors are new in every fix.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GnssSection {
    /// What a config calls it.
    pub name: String,
    /// Where the numbers are from.
    pub source: String,
    /// In which conditions they hold.
    pub conditions: Option<String>,
    /// What it costs.
    pub price: Option<PriceClass>,
    /// Where the price is from.
    pub price_source: Option<String>,
    /// The output rate with which the numbers hold.
    pub rate_hz: Option<f64>,
    /// The highest output rate.
    pub max_rate_hz: Option<f64>,
    /// The largest speed at which it works.
    pub max_speed_m_s: Option<f64>,
    /// The largest height at which it works.
    pub max_height_m: Option<f64>,
    /// The radius of the circle that has half of the positions in it (CEP).
    pub horizontal_cep_m: Option<f64>,
    /// The error that half of the heights are within (R50).
    pub vertical_median_m: Option<f64>,
    /// The error that half of the velocities are within, along each axis.
    pub velocity_median_m_s: Option<f64>,
}

/// A `[[baro]]` section.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BaroSection {
    /// What a config calls it.
    pub name: String,
    /// Where the numbers are from.
    pub source: String,
    /// In which conditions they hold.
    pub conditions: Option<String>,
    /// What it costs.
    pub price: Option<PriceClass>,
    /// Where the price is from.
    pub price_source: Option<String>,
    /// The output rate with which the numbers hold.
    pub rate_hz: Option<f64>,
    /// The highest output rate.
    pub max_rate_hz: Option<f64>,
    /// How fast the pressure may change before the filter hides it.
    pub bandwidth_hz: Option<f64>,
    /// The lowest and the highest pressure that it reads.
    pub range_hpa: Option<[f64; 2]>,
    /// The noise of a reading.
    pub noise_pa: Option<f64>,
    /// The absolute accuracy, as the standard deviation of the bias.
    pub accuracy_pa: Option<f64>,
}

/// A `[[mag]]` section.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MagSection {
    /// What a config calls it.
    pub name: String,
    /// Where the numbers are from.
    pub source: String,
    /// In which conditions they hold.
    pub conditions: Option<String>,
    /// What it costs.
    pub price: Option<PriceClass>,
    /// Where the price is from.
    pub price_source: Option<String>,
    /// The output rate with which the numbers hold.
    pub rate_hz: Option<f64>,
    /// The highest output rate.
    pub max_rate_hz: Option<f64>,
    /// How fast the field may change before the sensor misses it.
    pub bandwidth_hz: Option<f64>,
    /// The largest field that it reads along an axis.
    pub range_ut: Option<f64>,
    /// The noise of a reading.
    pub noise_nt: Option<f64>,
}

/// The keys of those numbers that aren't there.
fn keys_without<T>(numbers: &[(&'static str, Option<T>)]) -> Vec<&'static str> {
    let missing = numbers.iter().filter(|(_, number)| number.is_none());
    missing.map(|(key, _)| *key).collect()
}

/// The key of the first number that isn't finite or is less than zero.
fn first_bad(numbers: &[(&'static str, Option<f64>)]) -> Option<&'static str> {
    let is_bad = |number: f64| !(number.is_finite() && number >= 0.0);
    let bad = numbers.iter().find(|(_, number)| number.is_some_and(is_bad));
    bad.map(|(key, _)| *key)
}

/// A number that one of two keys can give. The error says that both do.
fn either(
    (key, number): (&'static str, Option<f64>),
    (other_key, other): (&'static str, Option<f64>),
) -> Result<Option<f64>, String> {
    if number.is_some() && other.is_some() {
        return Err(format!(
            "`{key}` and `{other_key}` are two ways to say the same: keep one"
        ));
    }
    Ok(number.or(other))
}

/// The time between two outputs at this rate.
fn interval(rate_hz: Option<f64>) -> Result<Micros, String> {
    let rate =
        rate_hz.ok_or("its file doesn't state `rate_hz`. A part needs it, also where the config sets `interval_s`")?;
    Micros::from_seconds(1.0 / rate)
        .filter(|interval| *interval > Micros(0))
        .ok_or_else(|| "`rate_hz` must be more than 0 and at most 1 000 000".to_owned())
}

/// The number that a simulation can't do without. A zero is as little use as none.
fn needed(key: &str, number: Option<f64>) -> Result<f64, String> {
    let number = number.ok_or_else(|| format!("its file doesn't state `{key}`, and nothing can stand in for it"))?;
    if number == 0.0 {
        return Err(format!(
            "its file states `{key}` as 0, and a part without it can't be simulated"
        ));
    }
    Ok(number)
}

impl AccelSection {
    const fn numbers(&self) -> [(&'static str, Option<f64>); 9] {
        [
            ("accel.max_rate_hz", self.max_rate_hz),
            ("accel.bandwidth_hz", self.bandwidth_hz),
            ("accel.range_g", self.range_g),
            ("accel.noise_ug_per_sqrt_hz", self.noise_ug_per_sqrt_hz),
            ("accel.bias_instability_ug", self.bias_instability_ug),
            ("accel.bias_walk_ug_per_sqrt_s", self.bias_walk_ug_per_sqrt_s),
            ("accel.offset_mg", self.offset_mg),
            ("accel.scale_error_percent", self.scale_error_percent),
            ("accel.cross_axis_percent", self.cross_axis_percent),
        ]
    }

    /// With the noise and the misalignment under the first of their keys.
    fn with_one_key_each(self) -> Result<Self, String> {
        let walk = self.velocity_random_walk_m_s_per_sqrt_h;
        Ok(Self {
            noise_ug_per_sqrt_hz: either(
                ("accel.noise_ug_per_sqrt_hz", self.noise_ug_per_sqrt_hz),
                (
                    "accel.velocity_random_walk_m_s_per_sqrt_h",
                    walk.map(|walk| walk / 60.0 / GRAVITY * 1e6),
                ),
            )?,
            cross_axis_percent: either(
                ("accel.cross_axis_percent", self.cross_axis_percent),
                ("accel.misalignment_deg", self.misalignment_deg.map(leaning_percent)),
            )?,
            velocity_random_walk_m_s_per_sqrt_h: None,
            misalignment_deg: None,
            ..self
        })
    }
}

impl GyroSection {
    const fn numbers(&self) -> [(&'static str, Option<f64>); 10] {
        [
            ("gyro.max_rate_hz", self.max_rate_hz),
            ("gyro.bandwidth_hz", self.bandwidth_hz),
            ("gyro.range_deg_s", self.range_deg_s),
            ("gyro.noise_mdeg_s_per_sqrt_hz", self.noise_mdeg_s_per_sqrt_hz),
            ("gyro.bias_instability_deg_h", self.bias_instability_deg_h),
            ("gyro.bias_walk_deg_h_per_sqrt_s", self.bias_walk_deg_h_per_sqrt_s),
            ("gyro.offset_deg_s", self.offset_deg_s),
            ("gyro.scale_error_percent", self.scale_error_percent),
            ("gyro.cross_axis_percent", self.cross_axis_percent),
            ("gyro.g_sensitivity_deg_s_per_g", self.g_sensitivity_deg_s_per_g),
        ]
    }

    /// With the noise and the misalignment under the first of their keys.
    fn with_one_key_each(self) -> Result<Self, String> {
        let walk = self.angular_random_walk_deg_per_sqrt_h;
        Ok(Self {
            noise_mdeg_s_per_sqrt_hz: either(
                ("gyro.noise_mdeg_s_per_sqrt_hz", self.noise_mdeg_s_per_sqrt_hz),
                (
                    "gyro.angular_random_walk_deg_per_sqrt_h",
                    walk.map(|walk| walk / 60.0 * 1e3),
                ),
            )?,
            cross_axis_percent: either(
                ("gyro.cross_axis_percent", self.cross_axis_percent),
                ("gyro.misalignment_deg", self.misalignment_deg.map(leaning_percent)),
            )?,
            angular_random_walk_deg_per_sqrt_h: None,
            misalignment_deg: None,
            ..self
        })
    }
}

/// How far an axis leans that is off by this angle.
const fn leaning_percent(degrees: f64) -> f64 {
    degrees.to_radians() * 100.0
}

/// An IMU for a simulation and for a filter: one that the library knows, or one of your own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ImuPart {
    /// One of the catalogue.
    Model(ImuModel),
    /// One from a file.
    Own {
        /// Its noise, its range and how its bias wanders in a run, as [`ImuModel::errors`].
        errors: ImuErrors,
        /// How good it is, if its file says so.
        grade: Option<ImuGrade>,
        /// What its file doesn't state.
        missing: ImuGaps,
    },
}

impl From<ImuModel> for ImuPart {
    fn from(model: ImuModel) -> Self {
        Self::Model(model)
    }
}

impl ImuPart {
    /// As [`ImuModel::errors`].
    pub fn errors(&self) -> ImuErrors {
        match self {
            Self::Model(model) => model.errors(),
            Self::Own { errors, .. } => *errors,
        }
    }

    /// As [`ImuModel::filter_noise`].
    pub fn filter_noise(&self) -> strapdown_physics::ImuFilterNoise {
        match self {
            Self::Model(model) => model.filter_noise(),
            Self::Own { errors, grade, .. } => errors.filter_noise().completed_by(grade.unwrap_or(ImuGrade::Consumer)),
        }
    }

    /// The keys that a simulation or a filter can use, and can do without.
    pub const OPTIONAL: [&'static str; 7] = [
        "grade",
        "accel.range_g",
        "accel.bias_instability_ug",
        "accel.bias_walk_ug_per_sqrt_s",
        "gyro.range_deg_s",
        "gyro.bias_instability_deg_h",
        "gyro.bias_walk_deg_h_per_sqrt_s",
    ];

    /// The keys of [`OPTIONAL`](Self::OPTIONAL) that the file of an own part doesn't state, as
    /// [`ImuSection::not_stated`] lists them. A number that the file states as zero is no gap. Those of the catalogue
    /// have none here: `strapdown parts` lists what their datasheets don't say.
    pub fn gaps(&self) -> Vec<&'static str> {
        match self {
            Self::Model(_) => Vec::new(),
            Self::Own { missing, .. } => missing.keys(),
        }
    }
}

/// The keys of [`ImuPart::OPTIONAL`] that the file of an IMU doesn't state.
///
/// It is made from the keys and asked by them, so nobody has to know an order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImuGaps(u8);

impl ImuGaps {
    /// The gaps of a file that doesn't state these keys, as [`ImuSection::not_stated`] lists them. Keys that aren't among
    /// [`ImuPart::OPTIONAL`] don't count.
    pub fn of(not_stated: &[&str]) -> Self {
        let bits = ImuPart::OPTIONAL.iter().zip(BITS);
        let missing = bits.filter(|(key, _)| not_stated.contains(key));
        Self(missing.fold(0, |gaps, (_, bit)| gaps | bit))
    }

    /// Whether the file doesn't state this `key`.
    pub fn lacks(self, key: &str) -> bool {
        self.keys().contains(&key)
    }

    /// The keys that are missing, in the order of [`ImuPart::OPTIONAL`].
    pub fn keys(self) -> Vec<&'static str> {
        let bits = ImuPart::OPTIONAL.into_iter().zip(BITS);
        let missing = bits.filter(|(_, bit)| self.0 & bit != 0);
        missing.map(|(key, _)| key).collect()
    }
}

/// The bit of each key of [`ImuPart::OPTIONAL`] in an [`ImuGaps`].
const BITS: [u8; 7] = [1, 2, 4, 8, 16, 32, 64];

impl ImuSection {
    /// The keys of the numbers that it doesn't state.
    pub fn not_stated(&self) -> Vec<&'static str> {
        let mut keys = keys_without(&self.accel.numbers());
        keys.extend(keys_without(&self.gyro.numbers()));
        keys.extend(keys_without(&[("grade", self.grade)]));
        keys.extend(keys_without(&[("conditions", self.conditions.as_ref())]));
        keys.extend(keys_without(&[("price", self.price)]));
        keys
    }

    /// The same with each number under one key only, if all can be used. The error says which can't.
    pub(super) fn checked(self) -> Result<Self, String> {
        let section = Self {
            accel: self.accel.with_one_key_each()?,
            gyro: self.gyro.with_one_key_each()?,
            ..self
        };
        let bad = first_bad(&section.accel.numbers()).or_else(|| first_bad(&section.gyro.numbers()));
        bad.map_or(Ok(section), |key| Err(must_be_usable(key)))
    }

    /// A typical IMU of `grade`, which nobody sells.
    pub(super) fn typical(grade: ImuGrade) -> Self {
        let errors = grade.errors();
        let gravity = |acceleration: Acceleration| acceleration.get::<acceleration::standard_gravity>();
        let degrees = |rate: AngularVelocity| rate.get::<angular_velocity::degree_per_second>();
        let percent = |ratio: Ratio| Some(ratio.get::<ratio::percent>());
        let leaning = |angle: Angle| Some(angle.get::<angle::radian>() * 100.0);
        Self {
            name: grade.name().to_owned(),
            source: "typical of its grade: see the table of `ImuGrade` in strapdown-physics".to_owned(),
            conditions: Some("after the calibration that is usual for it".to_owned()),
            price: None,
            price_source: None,
            grade: Some(grade.into()),
            accel: AccelSection {
                range_g: Some(gravity(errors.accel_limit)),
                noise_ug_per_sqrt_hz: Some(errors.accel_noise.si() / GRAVITY * 1e6),
                bias_instability_ug: Some(gravity(errors.accel_bias_instability) * 1e6),
                bias_walk_ug_per_sqrt_s: Some(errors.accel_bias_walk.si() / GRAVITY * 1e6),
                offset_mg: Some(gravity(errors.accel_turn_on) * 1e3),
                scale_error_percent: percent(errors.accel_scale),
                cross_axis_percent: leaning(errors.accel_misalignment),
                ..AccelSection::default()
            },
            gyro: GyroSection {
                range_deg_s: Some(degrees(errors.gyro_limit)),
                noise_mdeg_s_per_sqrt_hz: Some(errors.gyro_noise.si().to_degrees() * 1e3),
                bias_instability_deg_h: Some(degrees(errors.gyro_bias_instability) * 3600.0),
                bias_walk_deg_h_per_sqrt_s: Some(errors.gyro_bias_walk.si().to_degrees() * 3600.0),
                offset_deg_s: Some(degrees(errors.gyro_turn_on)),
                scale_error_percent: percent(errors.gyro_scale),
                cross_axis_percent: leaning(errors.gyro_misalignment),
                g_sensitivity_deg_s_per_g: Some(degrees(errors.gyro_per_g)),
                ..GyroSection::default()
            },
        }
    }

    /// The part for a simulation or a filter. It is as after a perfect calibration, as those of the catalogue are: the
    /// offsets, the scale errors and the misalignment aren't in it.
    ///
    /// # Errors
    ///
    /// Says which number is missing if that is the noise of one of the two sensors. Without a range, no motion is too much, and
    /// without a bias instability or a walk, the bias stays the same.
    pub fn part(&self) -> Result<ImuPart, String> {
        let (accel, gyro) = (&self.accel, &self.gyro);
        let accel_noise = needed("accel.noise_ug_per_sqrt_hz", accel.noise_ug_per_sqrt_hz)?;
        let gyro_noise = needed("gyro.noise_mdeg_s_per_sqrt_hz", gyro.noise_mdeg_s_per_sqrt_hz)?;
        let unlimited = ImuErrors::perfect();
        let errors = ImuErrors {
            accel_noise: AccelNoise::per_root_hertz::<acceleration::standard_gravity>(accel_noise * 1e-6),
            gyro_noise: GyroNoise::per_root_hertz::<angular_velocity::degree_per_second>(gyro_noise * 1e-3),
            accel_bias_instability: Acceleration::new::<units::micro_standard_gravity>(
                accel.bias_instability_ug.unwrap_or(0.0),
            ),
            gyro_bias_instability: AngularVelocity::new::<units::degree_per_hour>(
                gyro.bias_instability_deg_h.unwrap_or(0.0),
            ),
            accel_bias_walk: AccelBiasWalk::per_root_second::<units::micro_standard_gravity>(
                accel.bias_walk_ug_per_sqrt_s.unwrap_or(0.0),
            ),
            gyro_bias_walk: GyroBiasWalk::per_root_second::<units::degree_per_hour>(
                gyro.bias_walk_deg_h_per_sqrt_s.unwrap_or(0.0),
            ),
            accel_limit: accel.range_g.map_or(
                unlimited.accel_limit,
                Acceleration::new::<acceleration::standard_gravity>,
            ),
            gyro_limit: gyro.range_deg_s.map_or(
                unlimited.gyro_limit,
                AngularVelocity::new::<angular_velocity::degree_per_second>,
            ),
            ..unlimited
        };
        let not_stated = self.not_stated();
        Ok(ImuPart::Own {
            errors,
            grade: self.grade.map(ImuGrade::from),
            missing: ImuGaps::of(&not_stated),
        })
    }
}

fn must_be_usable(key: &str) -> String {
    format!("`{key}` must be finite and zero or more")
}

impl GnssSection {
    const fn numbers(&self) -> [(&'static str, Option<f64>); 7] {
        [
            ("rate_hz", self.rate_hz),
            ("max_rate_hz", self.max_rate_hz),
            ("max_speed_m_s", self.max_speed_m_s),
            ("max_height_m", self.max_height_m),
            ("horizontal_cep_m", self.horizontal_cep_m),
            ("vertical_median_m", self.vertical_median_m),
            ("velocity_median_m_s", self.velocity_median_m_s),
        ]
    }

    /// The keys of the numbers that it doesn't state.
    pub fn not_stated(&self) -> Vec<&'static str> {
        let mut keys = keys_without(&self.numbers());
        keys.extend(keys_without(&[("conditions", self.conditions.as_ref())]));
        keys.extend(keys_without(&[("price", self.price)]));
        keys
    }

    pub(super) fn checked(self) -> Result<Self, String> {
        first_bad(&self.numbers()).map_or(Ok(self), |key| Err(must_be_usable(key)))
    }

    /// The receiver for a simulation, with its antenna at the point that is navigated.
    ///
    /// # Errors
    ///
    /// Says which number is missing: it needs its rate and all three errors.
    pub fn part(&self) -> Result<GnssErrors, String> {
        let interval = interval(self.rate_hz)?;
        let sigma = |key, number, median| Ok::<f64, String>(needed(key, number)? / median);
        let horizontal = sigma("horizontal_cep_m", self.horizontal_cep_m, MEDIAN_OF_TWO)?;
        let vertical = sigma("vertical_median_m", self.vertical_median_m, MEDIAN_OF_ONE)?;
        let speed = sigma("velocity_median_m_s", self.velocity_median_m_s, MEDIAN_OF_ONE)?;
        Ok(GnssErrors {
            position_ned: [horizontal, horizontal, vertical].map(Length::new::<length::meter>),
            velocity_ned: [Velocity::new::<velocity::meter_per_second>(speed); 3],
            lasting: None,
            sky: None,
            gaps: None,
            interval,
            first_at: interval,
            lever_arm: Vec3::zeros(),
        })
    }
}

impl BaroSection {
    fn numbers(&self) -> [(&'static str, Option<f64>); 7] {
        let [lowest, highest] = self.range_hpa.map_or([None; 2], |range| range.map(Some));
        [
            ("rate_hz", self.rate_hz),
            ("max_rate_hz", self.max_rate_hz),
            ("bandwidth_hz", self.bandwidth_hz),
            ("range_hpa", lowest),
            ("range_hpa", highest),
            ("noise_pa", self.noise_pa),
            ("accuracy_pa", self.accuracy_pa),
        ]
    }

    /// The keys of the numbers that it doesn't state.
    pub fn not_stated(&self) -> Vec<&'static str> {
        let mut keys = keys_without(&self.numbers());
        keys.dedup();
        keys.extend(keys_without(&[("conditions", self.conditions.as_ref())]));
        keys.extend(keys_without(&[("price", self.price)]));
        keys
    }

    pub(super) fn checked(self) -> Result<Self, String> {
        if self.range_hpa.is_some_and(|[lowest, highest]| lowest >= highest) {
            return Err("`range_hpa` must be the lowest and then the highest pressure".to_owned());
        }
        first_bad(&self.numbers()).map_or(Ok(self), |key| Err(must_be_usable(key)))
    }

    /// The barometer for a simulation. Its bias hardly changes.
    ///
    /// # Errors
    ///
    /// Says which number is missing: it needs its rate and its noise. Without an accuracy, it has no bias, and without a range, no
    /// pressure is too high.
    pub fn part(&self) -> Result<BaroErrors, String> {
        let highest = self.range_hpa.map_or(f64::MAX, |[_, highest]| highest * 100.0);
        Ok(BaroErrors {
            noise: Pressure::new::<pressure::pascal>(needed("noise_pa", self.noise_pa)?),
            bias: Pressure::new::<pressure::pascal>(self.accuracy_pa.unwrap_or(0.0)),
            bias_time_constant: Time::new::<time::day>(YEAR_IN_DAYS),
            limit: Pressure::new::<pressure::pascal>(highest),
            interval: interval(self.rate_hz)?,
            first_at: Micros(0),
            delay: Micros(0),
        })
    }
}

impl MagSection {
    const fn numbers(&self) -> [(&'static str, Option<f64>); 5] {
        [
            ("rate_hz", self.rate_hz),
            ("max_rate_hz", self.max_rate_hz),
            ("bandwidth_hz", self.bandwidth_hz),
            ("range_ut", self.range_ut),
            ("noise_nt", self.noise_nt),
        ]
    }

    /// The keys of the numbers that it doesn't state.
    pub fn not_stated(&self) -> Vec<&'static str> {
        let mut keys = keys_without(&self.numbers());
        keys.extend(keys_without(&[("conditions", self.conditions.as_ref())]));
        keys.extend(keys_without(&[("price", self.price)]));
        keys
    }

    pub(super) fn checked(self) -> Result<Self, String> {
        first_bad(&self.numbers()).map_or(Ok(self), |key| Err(must_be_usable(key)))
    }

    /// The magnetometer for a simulation. It has no bias: that is of the vehicle, and not of the part.
    ///
    /// # Errors
    ///
    /// Says which number is missing: it needs its rate and its noise. Without a range, no field is too strong.
    pub fn part(&self) -> Result<MagErrors, String> {
        let limit = self.range_ut.map_or(f64::MAX, |range| range * 1e-6);
        Ok(MagErrors {
            noise: MagneticFluxDensity::new::<magnetic_flux_density::nanotesla>(needed("noise_nt", self.noise_nt)?),
            bias: MagneticFluxDensity::default(),
            bias_time_constant: Time::new::<time::day>(YEAR_IN_DAYS),
            limit: MagneticFluxDensity::new::<magnetic_flux_density::tesla>(limit),
            interval: interval(self.rate_hz)?,
            first_at: Micros(0),
            delay: Micros(0),
        })
    }
}
