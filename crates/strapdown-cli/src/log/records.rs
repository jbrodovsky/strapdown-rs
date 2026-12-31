//! The JSON objects of a log's messages.
//!
//! They are separate from the library's types, so that the file layout does not change when those
//! do.

use serde::{Deserialize, Serialize, Serializer, ser};
use serde_json::{Map, Value};
use strapdown::nalgebra::{Quaternion, SMatrix, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, velocity};
use strapdown::{
    AirspeedSample, BaroSample, Body, Covariance, CustomSample, Ecef, FixVelocity, Frame, GnssFix, HeadingFix, ImuId,
    ImuIncrement, MagSample, MeasurementKind, MeasurementReport, Micros, NavSolution, Ned, OdometrySample, Outcome,
    Position, PositionFix, Quantity, RangeSample, Reading, Rot, SensorEvent, SensorSample, SourceId, SpareImuSample,
    StartBiases, StartSigmas, StartState, UnitOf, Vec3, VelocityFix, WaterSpeedSample,
};
use strapdown_physics::VehicleId;

use super::LogItem;

/// How far the length of a quaternion may be from one.
const UNIT_TOLERANCE: f64 = 1e-6;

/// A number of a record. JSON has no NaN and no infinity, and `serde_json` would write `null` for
/// them, so writing one is an error.
#[derive(Clone, Copy, Deserialize)]
#[serde(transparent)]
pub(super) struct Number(pub(super) f64);

impl Serialize for Number {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.0.is_finite() {
            serializer.serialize_f64(self.0)
        } else {
            Err(ser::Error::custom("it holds a number that is not finite"))
        }
    }
}

/// The message of a record: which vehicle it is about, and the record's own fields.
#[derive(Serialize)]
pub(super) struct OfVehicle<'a, R> {
    vehicle: u32,
    #[serde(flatten)]
    record: &'a R,
}

impl<'a, R: Serialize> OfVehicle<'a, R> {
    pub(super) const fn new(vehicle: VehicleId, record: &'a R) -> Self {
        Self {
            vehicle: vehicle.0,
            record,
        }
    }
}

/// The one field that every message has. A message is read once for this and once for its record, because `serde`
/// would take the numbers of a flattened record through a detour, and lose the places of errors.
#[derive(Deserialize)]
pub(super) struct VehicleRecord {
    pub(super) vehicle: u32,
}

/// A message whose fields this crate doesn't know, as it is written.
#[derive(Serialize)]
pub(super) struct ExtraRecord<'a> {
    time_us: u64,
    #[serde(flatten, serialize_with = "extra_fields")]
    fields: &'a Map<String, Value>,
}

impl<'a> ExtraRecord<'a> {
    pub(super) const fn new(time: Micros, fields: &'a Map<String, Value>) -> Self {
        Self {
            time_us: time.0,
            fields,
        }
    }
}

/// Writes `fields`, unless one has the name of a field that every such message has already.
fn extra_fields<S: Serializer>(fields: &Map<String, Value>, serializer: S) -> Result<S::Ok, S::Error> {
    let taken = ["vehicle", "time_us"]
        .into_iter()
        .find(|name| fields.contains_key(*name));
    taken.map_or_else(
        || fields.serialize(serializer),
        |name| {
            Err(ser::Error::custom(format!(
                "a field of its own can't be called `{name}`"
            )))
        },
    )
}

/// A message whose fields this crate doesn't know, as it is read.
#[derive(Deserialize)]
pub(super) struct ReadExtraRecord {
    time_us: u64,
    #[serde(flatten)]
    fields: Map<String, Value>,
}

impl ReadExtraRecord {
    /// The item on the channel of this `name`.
    pub(super) fn into_item(mut self, name: &str) -> LogItem {
        // The reader has it already.
        self.fields.remove("vehicle");
        LogItem::Extra {
            name: name.to_owned(),
            time: Micros(self.time_us),
            fields: self.fields,
        }
    }
}

/// The rows of a covariance, in the square of the SI unit, which is the one in the field's name.
type Rows<const D: usize> = [[Number; D]; D];
/// The components of a vector.
pub(super) type Triple = [Number; 3];

fn rows<F: Frame, Q: Quantity, const D: usize>(covariance: &Covariance<F, Q, D>) -> Rows<D> {
    // nalgebra turns a matrix into its columns, and the columns of the transpose are the rows.
    let rows: [[f64; D]; D] = covariance.si().transpose().into();
    rows.map(|row| row.map(Number))
}

fn covariance<F: Frame, Q: Quantity, const D: usize>(rows: Rows<D>) -> Covariance<F, Q, D> {
    let columns_are_rows = SMatrix::<f64, D, D>::from(rows.map(|row| row.map(|number| number.0)));
    Covariance::from_si(columns_are_rows.transpose())
}

/// The components of `vector` in the unit `U`, which is the one in the field's name.
pub(super) fn components<U: UnitOf<Q>, F: Frame, Q: Quantity>(vector: Vec3<F, Q>) -> Triple {
    let components: [f64; 3] = vector.get::<U>().into();
    components.map(Number)
}

/// The vector with `components` in the unit `U`. The unit and the frame are those in the field's name. The body
/// axes have none there, since a log doesn't say how its IMU is mounted.
pub(super) fn vector<U: UnitOf<Q>, F: Frame, Q: Quantity>(components: Triple) -> Vec3<F, Q> {
    let components = Vector3::from(components.map(|component| component.0));
    Vec3::from_si(components.map(U::to_si))
}

/// The rotation from the body axes to the Earth-fixed axes, as `[w, x, y, z]`.
#[derive(Clone, Copy, Deserialize)]
#[serde(try_from = "[Number; 4]")]
pub(super) struct Attitude([Number; 4]);

const NOT_UNIT: &str = "the attitude is not a unit quaternion";

/// Whether a quaternion's length is within [`UNIT_TOLERANCE`] of one. True of one that holds a NaN,
/// which [`Number`] refuses.
fn is_unit(numbers: &[Number; 4]) -> bool {
    let length_squared: f64 = numbers.iter().map(|number| number.0 * number.0).sum();
    // The square of a length near one is off by twice as much as the length.
    let off = (length_squared - 1.0).abs();
    off.is_nan() || off <= 2.0 * UNIT_TOLERANCE
}

/// Writing refuses what reading would, so that a log can always be read back.
impl Serialize for Attitude {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if is_unit(&self.0) {
            self.0.serialize(serializer)
        } else {
            Err(ser::Error::custom(NOT_UNIT))
        }
    }
}

impl TryFrom<[Number; 4]> for Attitude {
    type Error = &'static str;

    fn try_from(numbers: [Number; 4]) -> Result<Self, Self::Error> {
        if is_unit(&numbers) {
            Ok(Self(numbers))
        } else {
            Err(NOT_UNIT)
        }
    }
}

impl From<Rot<Body, Ecef>> for Attitude {
    fn from(rotation: Rot<Body, Ecef>) -> Self {
        let quaternion = rotation.raw();
        Self([quaternion.w, quaternion.i, quaternion.j, quaternion.k].map(Number))
    }
}

impl From<Attitude> for Rot<Body, Ecef> {
    fn from(Attitude([w, i, j, k]): Attitude) -> Self {
        // Normalising again could change the last bits.
        Self::from_raw(UnitQuaternion::new_unchecked(Quaternion::new(w.0, i.0, j.0, k.0)))
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct StartRecord {
    time_us: u64,
    position_ecef_m: Triple,
    velocity_ecef_m_s: Triple,
    attitude_body_to_ecef_wxyz: Attitude,
    // Only the start of a flight has any: its alignment has measured some of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    biases: Option<BiasesRecord>,
    sigmas: SigmasRecord,
}

#[derive(Serialize, Deserialize)]
struct BiasesRecord {
    accel_m_s2: Triple,
    gyro_rad_s: Triple,
    baro_m: Number,
    mag_t: Triple,
}

impl From<StartBiases> for BiasesRecord {
    fn from(biases: StartBiases) -> Self {
        Self {
            accel_m_s2: components::<acceleration::meter_per_second_squared, _, _>(biases.accel),
            gyro_rad_s: components::<angular_velocity::radian_per_second, _, _>(biases.gyro),
            baro_m: Number(biases.baro.get::<length::meter>()),
            mag_t: components::<magnetic_flux_density::tesla, _, _>(biases.mag),
        }
    }
}

impl From<BiasesRecord> for StartBiases {
    fn from(record: BiasesRecord) -> Self {
        Self {
            accel: vector::<acceleration::meter_per_second_squared, _, _>(record.accel_m_s2),
            gyro: vector::<angular_velocity::radian_per_second, _, _>(record.gyro_rad_s),
            baro: Length::new::<length::meter>(record.baro_m.0),
            mag: vector::<magnetic_flux_density::tesla, _, _>(record.mag_t),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct SigmasRecord {
    position_m: Number,
    velocity_m_s: Number,
    tilt_rad: Number,
    heading_rad: Number,
    accel_bias_m_s2: Number,
    gyro_bias_rad_s: Number,
    // Many recordings have no barometer or no magnetometer, and importers don't state these.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    baro_bias_m: Option<Number>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mag_bias_t: Option<Number>,
}

/// A number that a log leaves out if it is zero.
fn unless_zero(number: f64) -> Option<Number> {
    (number != 0.0).then_some(Number(number))
}

/// The number that [`unless_zero`] made `number` from.
fn or_zero(number: Option<Number>) -> f64 {
    number.map_or(0.0, |number| number.0)
}

impl From<&StartState> for StartRecord {
    fn from(start: &StartState) -> Self {
        let sigmas = start.sigmas;
        Self {
            time_us: start.time.0,
            position_ecef_m: components::<length::meter, _, _>(start.position),
            velocity_ecef_m_s: components::<velocity::meter_per_second, _, _>(start.velocity),
            attitude_body_to_ecef_wxyz: start.attitude.into(),
            biases: (start.biases != StartBiases::default()).then(|| start.biases.into()),
            sigmas: SigmasRecord {
                position_m: Number(sigmas.position.get::<length::meter>()),
                velocity_m_s: Number(sigmas.velocity.get::<velocity::meter_per_second>()),
                tilt_rad: Number(sigmas.tilt.get::<angle::radian>()),
                heading_rad: Number(sigmas.heading.get::<angle::radian>()),
                accel_bias_m_s2: Number(sigmas.accel_bias.get::<acceleration::meter_per_second_squared>()),
                gyro_bias_rad_s: Number(sigmas.gyro_bias.get::<angular_velocity::radian_per_second>()),
                baro_bias_m: unless_zero(sigmas.baro_bias.get::<length::meter>()),
                mag_bias_t: unless_zero(sigmas.mag_bias.get::<magnetic_flux_density::tesla>()),
            },
        }
    }
}

impl From<StartRecord> for StartState {
    fn from(record: StartRecord) -> Self {
        let sigmas = record.sigmas;
        Self {
            time: Micros(record.time_us),
            position: vector::<length::meter, _, _>(record.position_ecef_m),
            velocity: vector::<velocity::meter_per_second, _, _>(record.velocity_ecef_m_s),
            attitude: record.attitude_body_to_ecef_wxyz.into(),
            biases: record.biases.map_or_else(StartBiases::default, StartBiases::from),
            sigmas: StartSigmas {
                position: Length::new::<length::meter>(sigmas.position_m.0),
                velocity: Velocity::new::<velocity::meter_per_second>(sigmas.velocity_m_s.0),
                tilt: Angle::new::<angle::radian>(sigmas.tilt_rad.0),
                heading: Angle::new::<angle::radian>(sigmas.heading_rad.0),
                accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(sigmas.accel_bias_m_s2.0),
                gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(sigmas.gyro_bias_rad_s.0),
                baro_bias: Length::new::<length::meter>(or_zero(sigmas.baro_bias_m)),
                mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::tesla>(or_zero(sigmas.mag_bias_t)),
            },
        }
    }
}

const fn event(measured_at_us: u64, available_at_us: u64, sample: SensorSample) -> SensorEvent {
    SensorEvent {
        measured_at: Micros(measured_at_us),
        available_at: Micros(available_at_us),
        sample,
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct ImuRecord {
    measured_at_us: u64,
    available_at_us: u64,
    interval_us: u64,
    angle_rad: Triple,
    velocity_m_s: Triple,
}

impl ImuRecord {
    pub(super) fn new(event: &SensorEvent, increment: &ImuIncrement) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            interval_us: increment.interval.0,
            angle_rad: components::<angle::radian, _, _>(increment.angle),
            velocity_m_s: components::<velocity::meter_per_second, _, _>(increment.velocity),
        }
    }

    fn increment(&self) -> ImuIncrement {
        ImuIncrement {
            angle: vector::<angle::radian, _, _>(self.angle_rad),
            velocity: vector::<velocity::meter_per_second, _, _>(self.velocity_m_s),
            interval: Micros(self.interval_us),
        }
    }
}

impl From<ImuRecord> for SensorEvent {
    fn from(record: ImuRecord) -> Self {
        event(
            record.measured_at_us,
            record.available_at_us,
            SensorSample::Imu(record.increment()),
        )
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct SpareImuRecord {
    imu: u8,
    #[serde(flatten)]
    sample: ImuRecord,
}

impl SpareImuRecord {
    pub(super) fn new(event: &SensorEvent, sample: &SpareImuSample) -> Self {
        Self {
            imu: sample.imu.0,
            sample: ImuRecord::new(event, &sample.increment),
        }
    }
}

impl From<SpareImuRecord> for SensorEvent {
    fn from(record: SpareImuRecord) -> Self {
        let sample = SpareImuSample {
            imu: ImuId(record.imu),
            increment: record.sample.increment(),
        };
        event(
            record.sample.measured_at_us,
            record.sample.available_at_us,
            SensorSample::SpareImu(sample),
        )
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct GapRecord {
    measured_at_us: u64,
    available_at_us: u64,
    until_us: u64,
}

impl GapRecord {
    pub(super) const fn new(event: &SensorEvent, until: Micros) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            until_us: until.0,
        }
    }
}

impl From<GapRecord> for SensorEvent {
    fn from(record: GapRecord) -> Self {
        let sample = SensorSample::ImuGap {
            until: Micros(record.until_us),
        };
        event(record.measured_at_us, record.available_at_us, sample)
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct GnssRecord {
    measured_at_us: u64,
    available_at_us: u64,
    position_ecef_m: Triple,
    position_covariance_ned_m2: Rows<3>,
    /// Only written if it is false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    has_height: Option<bool>,
    velocity: VelocityRecord,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum VelocityRecord {
    None,
    Ground {
        north_east_m_s: [Number; 2],
        covariance_ne_m2_s2: Rows<2>,
    },
    Full {
        velocity_ecef_m_s: Triple,
        covariance_ned_m2_s2: Rows<3>,
    },
}

impl From<&FixVelocity> for VelocityRecord {
    fn from(velocity: &FixVelocity) -> Self {
        match velocity {
            FixVelocity::None => Self::None,
            FixVelocity::Ground {
                north,
                east,
                covariance,
            } => Self::Ground {
                north_east_m_s: [north, east].map(|speed| Number(speed.get::<velocity::meter_per_second>())),
                covariance_ne_m2_s2: rows(covariance),
            },
            FixVelocity::Full { velocity, covariance } => Self::Full {
                velocity_ecef_m_s: components::<velocity::meter_per_second, _, _>(*velocity),
                covariance_ned_m2_s2: rows(covariance),
            },
        }
    }
}

impl From<VelocityRecord> for FixVelocity {
    fn from(record: VelocityRecord) -> Self {
        match record {
            VelocityRecord::None => Self::None,
            VelocityRecord::Ground {
                north_east_m_s: [north, east],
                covariance_ne_m2_s2,
            } => Self::Ground {
                north: Velocity::new::<velocity::meter_per_second>(north.0),
                east: Velocity::new::<velocity::meter_per_second>(east.0),
                covariance: covariance(covariance_ne_m2_s2),
            },
            VelocityRecord::Full {
                velocity_ecef_m_s,
                covariance_ned_m2_s2,
            } => Self::Full {
                velocity: vector::<velocity::meter_per_second, _, _>(velocity_ecef_m_s),
                covariance: covariance(covariance_ned_m2_s2),
            },
        }
    }
}

impl GnssRecord {
    pub(super) fn new(event: &SensorEvent, fix: &GnssFix) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            position_ecef_m: components::<length::meter, _, _>(fix.position),
            position_covariance_ned_m2: rows(&fix.position_covariance),
            has_height: (!fix.has_height).then_some(false),
            velocity: (&fix.velocity).into(),
        }
    }
}

impl From<GnssRecord> for SensorEvent {
    fn from(record: GnssRecord) -> Self {
        let fix = GnssFix {
            position: vector::<length::meter, _, _>(record.position_ecef_m),
            position_covariance: covariance(record.position_covariance_ned_m2),
            has_height: record.has_height.unwrap_or(true),
            velocity: record.velocity.into(),
        };
        event(record.measured_at_us, record.available_at_us, SensorSample::Gnss(fix))
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct BaroRecord {
    measured_at_us: u64,
    available_at_us: u64,
    pressure_pa: Number,
    sigma_pa: Number,
}

impl BaroRecord {
    pub(super) fn new(event: &SensorEvent, sample: &BaroSample) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            pressure_pa: Number(sample.pressure.get::<pressure::pascal>()),
            sigma_pa: Number(sample.sigma.get::<pressure::pascal>()),
        }
    }
}

impl From<BaroRecord> for SensorEvent {
    fn from(record: BaroRecord) -> Self {
        let sample = BaroSample {
            pressure: Pressure::new::<pressure::pascal>(record.pressure_pa.0),
            sigma: Pressure::new::<pressure::pascal>(record.sigma_pa.0),
        };
        event(
            record.measured_at_us,
            record.available_at_us,
            SensorSample::Baro(sample),
        )
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct MagRecord {
    measured_at_us: u64,
    available_at_us: u64,
    field_body_t: Triple,
    sigma_t: Number,
}

impl MagRecord {
    pub(super) fn new(event: &SensorEvent, sample: &MagSample) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            field_body_t: components::<magnetic_flux_density::tesla, _, _>(sample.field),
            sigma_t: Number(sample.sigma.get::<magnetic_flux_density::tesla>()),
        }
    }
}

impl From<MagRecord> for SensorEvent {
    fn from(record: MagRecord) -> Self {
        let sample = MagSample {
            field: vector::<magnetic_flux_density::tesla, _, _>(record.field_body_t),
            sigma: MagneticFluxDensity::new::<magnetic_flux_density::tesla>(record.sigma_t.0),
        };
        event(record.measured_at_us, record.available_at_us, SensorSample::Mag(sample))
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct AirspeedRecord {
    measured_at_us: u64,
    available_at_us: u64,
    dynamic_pressure_pa: Number,
    sigma_pa: Number,
}

impl AirspeedRecord {
    pub(super) fn new(event: &SensorEvent, sample: &AirspeedSample) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            dynamic_pressure_pa: Number(sample.dynamic_pressure.get::<pressure::pascal>()),
            sigma_pa: Number(sample.sigma.get::<pressure::pascal>()),
        }
    }
}

impl From<AirspeedRecord> for SensorEvent {
    fn from(record: AirspeedRecord) -> Self {
        let sample = AirspeedSample {
            dynamic_pressure: Pressure::new::<pressure::pascal>(record.dynamic_pressure_pa.0),
            sigma: Pressure::new::<pressure::pascal>(record.sigma_pa.0),
        };
        event(
            record.measured_at_us,
            record.available_at_us,
            SensorSample::Airspeed(sample),
        )
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct RangeRecord {
    measured_at_us: u64,
    available_at_us: u64,
    distance_m: Number,
    sigma_m: Number,
}

impl RangeRecord {
    pub(super) fn new(event: &SensorEvent, sample: &RangeSample) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            distance_m: Number(sample.distance.get::<length::meter>()),
            sigma_m: Number(sample.sigma.get::<length::meter>()),
        }
    }
}

impl From<RangeRecord> for SensorEvent {
    fn from(record: RangeRecord) -> Self {
        let sample = RangeSample {
            distance: Length::new::<length::meter>(record.distance_m.0),
            sigma: Length::new::<length::meter>(record.sigma_m.0),
        };
        event(
            record.measured_at_us,
            record.available_at_us,
            SensorSample::Range(sample),
        )
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct PositionRecord {
    measured_at_us: u64,
    available_at_us: u64,
    source: u8,
    position_ecef_m: Triple,
    covariance_ned_m2: Rows<3>,
    /// Only written if it is false. The third row and column of the covariance are zero then, because JSON has no infinity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    has_height: Option<bool>,
    lever_arm_body_m: Triple,
    /// Older logs don't have it.
    #[serde(default)]
    is_reference: bool,
}

/// The covariance of a position along the ground, with this variance along down.
fn without_height(covariance: &Covariance<Ned, Position>, down: f64) -> Covariance<Ned, Position> {
    let mut alone = SMatrix::<f64, 3, 3>::zeros();
    alone
        .fixed_view_mut::<2, 2>(0, 0)
        .copy_from(&covariance.si().fixed_view::<2, 2>(0, 0));
    alone.m33 = down;
    Covariance::from_si(alone)
}

impl PositionRecord {
    pub(super) fn new(event: &SensorEvent, fix: &PositionFix) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            source: fix.source.0,
            position_ecef_m: components::<length::meter, _, _>(fix.position),
            covariance_ned_m2: rows(&if fix.has_height() {
                fix.covariance
            } else {
                without_height(&fix.covariance, 0.0)
            }),
            has_height: (!fix.has_height()).then_some(false),
            lever_arm_body_m: components::<length::meter, _, _>(fix.lever_arm),
            is_reference: fix.is_reference,
        }
    }
}

impl From<PositionRecord> for SensorEvent {
    fn from(record: PositionRecord) -> Self {
        let known = covariance(record.covariance_ned_m2);
        let fix = PositionFix {
            source: SourceId(record.source),
            position: vector::<length::meter, _, _>(record.position_ecef_m),
            covariance: if record.has_height.unwrap_or(true) {
                known
            } else {
                without_height(&known, f64::INFINITY)
            },
            lever_arm: vector::<length::meter, _, _>(record.lever_arm_body_m),
            is_reference: record.is_reference,
        };
        event(
            record.measured_at_us,
            record.available_at_us,
            SensorSample::Position(fix),
        )
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct VelocityFixRecord {
    measured_at_us: u64,
    available_at_us: u64,
    source: u8,
    velocity_ned_m_s: Triple,
    covariance_ned_m2_s2: Rows<3>,
    lever_arm_body_m: Triple,
}

impl VelocityFixRecord {
    pub(super) fn new(event: &SensorEvent, fix: &VelocityFix) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            source: fix.source.0,
            velocity_ned_m_s: components::<velocity::meter_per_second, _, _>(fix.velocity),
            covariance_ned_m2_s2: rows(&fix.covariance),
            lever_arm_body_m: components::<length::meter, _, _>(fix.lever_arm),
        }
    }
}

impl From<VelocityFixRecord> for SensorEvent {
    fn from(record: VelocityFixRecord) -> Self {
        let fix = VelocityFix {
            source: SourceId(record.source),
            velocity: vector::<velocity::meter_per_second, _, _>(record.velocity_ned_m_s),
            covariance: covariance(record.covariance_ned_m2_s2),
            lever_arm: vector::<length::meter, _, _>(record.lever_arm_body_m),
        };
        event(
            record.measured_at_us,
            record.available_at_us,
            SensorSample::Velocity(fix),
        )
    }
}

/// A number that a sensor read, and its standard deviation, both in the unit of the field's name.
#[derive(Serialize, Deserialize)]
struct ReadingRecord {
    value: Number,
    sigma: Number,
}

impl ReadingRecord {
    fn speed(reading: Reading<Velocity>) -> Self {
        let number = |speed: Velocity| Number(speed.get::<velocity::meter_per_second>());
        Self {
            value: number(reading.value),
            sigma: number(reading.sigma),
        }
    }

    fn into_speed(self) -> Reading<Velocity> {
        let speed = |number: Number| Velocity::new::<velocity::meter_per_second>(number.0);
        Reading {
            value: speed(self.value),
            sigma: speed(self.sigma),
        }
    }
}

/// What the odometry didn't measure isn't written.
#[derive(Serialize, Deserialize)]
pub(super) struct OdometryRecord {
    measured_at_us: u64,
    available_at_us: u64,
    source: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    forward_m_s: Option<ReadingRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    right_m_s: Option<ReadingRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    turn_rate_rad_s: Option<ReadingRecord>,
}

impl OdometryRecord {
    pub(super) fn new(event: &SensorEvent, sample: &OdometrySample) -> Self {
        let number = |rate: AngularVelocity| Number(rate.get::<angular_velocity::radian_per_second>());
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            source: sample.source.0,
            forward_m_s: sample.forward.map(ReadingRecord::speed),
            right_m_s: sample.right.map(ReadingRecord::speed),
            turn_rate_rad_s: sample.turn_rate.map(|reading| ReadingRecord {
                value: number(reading.value),
                sigma: number(reading.sigma),
            }),
        }
    }
}

impl From<OdometryRecord> for SensorEvent {
    fn from(record: OdometryRecord) -> Self {
        let rate = |number: Number| AngularVelocity::new::<angular_velocity::radian_per_second>(number.0);
        let sample = OdometrySample {
            source: SourceId(record.source),
            forward: record.forward_m_s.map(ReadingRecord::into_speed),
            right: record.right_m_s.map(ReadingRecord::into_speed),
            turn_rate: record.turn_rate_rad_s.map(|reading| Reading {
                value: rate(reading.value),
                sigma: rate(reading.sigma),
            }),
        };
        event(
            record.measured_at_us,
            record.available_at_us,
            SensorSample::Odometry(sample),
        )
    }
}

/// A speed that wasn't measured isn't written.
#[derive(Serialize, Deserialize)]
pub(super) struct WaterSpeedRecord {
    measured_at_us: u64,
    available_at_us: u64,
    source: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    forward_m_s: Option<ReadingRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    right_m_s: Option<ReadingRecord>,
}

impl WaterSpeedRecord {
    pub(super) fn new(event: &SensorEvent, sample: &WaterSpeedSample) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            source: sample.source.0,
            forward_m_s: sample.forward.map(ReadingRecord::speed),
            right_m_s: sample.right.map(ReadingRecord::speed),
        }
    }
}

impl From<WaterSpeedRecord> for SensorEvent {
    fn from(record: WaterSpeedRecord) -> Self {
        let sample = WaterSpeedSample {
            source: SourceId(record.source),
            forward: record.forward_m_s.map(ReadingRecord::into_speed),
            right: record.right_m_s.map(ReadingRecord::into_speed),
        };
        event(
            record.measured_at_us,
            record.available_at_us,
            SensorSample::WaterSpeed(sample),
        )
    }
}

/// The numbers of a sensor that strapdown doesn't know.
#[derive(Serialize, Deserialize)]
pub(super) struct CustomRecord {
    measured_at_us: u64,
    available_at_us: u64,
    #[serde(flatten)]
    sample: CustomNumbers,
}

/// A [`CustomSample`].
#[derive(Clone, Serialize, Deserialize)]
#[serde(try_from = "CustomNumbersRecord", into = "CustomNumbersRecord")]
struct CustomNumbers(CustomSample);

#[derive(Serialize, Deserialize)]
struct CustomNumbersRecord {
    source: u8,
    values: Vec<Number>,
}

impl From<CustomNumbers> for CustomNumbersRecord {
    fn from(CustomNumbers(sample): CustomNumbers) -> Self {
        Self {
            source: sample.source().0,
            values: sample.values().iter().copied().map(Number).collect(),
        }
    }
}

impl TryFrom<CustomNumbersRecord> for CustomNumbers {
    type Error = String;

    fn try_from(record: CustomNumbersRecord) -> Result<Self, String> {
        let values: Vec<_> = record.values.iter().map(|value| value.0).collect();
        let sample = CustomSample::new(SourceId(record.source), &values);
        let refusal = || {
            let most = CustomSample::MOST_VALUES;
            format!(
                "a custom sample has {most} values at most, and this has {}",
                values.len()
            )
        };
        sample.map(Self).ok_or_else(refusal)
    }
}

impl CustomRecord {
    pub(super) const fn new(event: &SensorEvent, sample: &CustomSample) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            sample: CustomNumbers(*sample),
        }
    }
}

impl From<CustomRecord> for SensorEvent {
    fn from(record: CustomRecord) -> Self {
        event(
            record.measured_at_us,
            record.available_at_us,
            SensorSample::Custom(record.sample.0),
        )
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct HeadingRecord {
    measured_at_us: u64,
    available_at_us: u64,
    source: u8,
    heading_rad: Number,
    sigma_rad: Number,
}

impl HeadingRecord {
    pub(super) fn new(event: &SensorEvent, fix: &HeadingFix) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            source: fix.source.0,
            heading_rad: Number(fix.heading.get::<angle::radian>()),
            sigma_rad: Number(fix.sigma.get::<angle::radian>()),
        }
    }
}

impl From<HeadingRecord> for SensorEvent {
    fn from(record: HeadingRecord) -> Self {
        let fix = HeadingFix {
            source: SourceId(record.source),
            heading: Angle::new::<angle::radian>(record.heading_rad.0),
            sigma: Angle::new::<angle::radian>(record.sigma_rad.0),
        };
        event(
            record.measured_at_us,
            record.available_at_us,
            SensorSample::Heading(fix),
        )
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct SolutionRecord {
    time_us: u64,
    position_ecef_m: Triple,
    velocity_ecef_m_s: Triple,
    attitude_body_to_ecef_wxyz: Attitude,
    accel_bias_m_s2: Triple,
    gyro_bias_rad_s: Triple,
    position_covariance_ned_m2: Rows<3>,
    velocity_covariance_ned_m2_s2: Rows<3>,
    attitude_covariance_ned_rad2: Rows<3>,
}

impl From<&NavSolution> for SolutionRecord {
    fn from(solution: &NavSolution) -> Self {
        Self {
            time_us: solution.time.0,
            position_ecef_m: components::<length::meter, _, _>(solution.position),
            velocity_ecef_m_s: components::<velocity::meter_per_second, _, _>(solution.velocity),
            attitude_body_to_ecef_wxyz: solution.attitude.into(),
            accel_bias_m_s2: components::<acceleration::meter_per_second_squared, _, _>(solution.accel_bias),
            gyro_bias_rad_s: components::<angular_velocity::radian_per_second, _, _>(solution.gyro_bias),
            position_covariance_ned_m2: rows(&solution.position_covariance),
            velocity_covariance_ned_m2_s2: rows(&solution.velocity_covariance),
            attitude_covariance_ned_rad2: rows(&solution.attitude_covariance),
        }
    }
}

impl From<SolutionRecord> for NavSolution {
    fn from(record: SolutionRecord) -> Self {
        Self {
            time: Micros(record.time_us),
            position: vector::<length::meter, _, _>(record.position_ecef_m),
            velocity: vector::<velocity::meter_per_second, _, _>(record.velocity_ecef_m_s),
            attitude: record.attitude_body_to_ecef_wxyz.into(),
            accel_bias: vector::<acceleration::meter_per_second_squared, _, _>(record.accel_bias_m_s2),
            gyro_bias: vector::<angular_velocity::radian_per_second, _, _>(record.gyro_bias_rad_s),
            position_covariance: covariance(record.position_covariance_ned_m2),
            velocity_covariance: covariance(record.velocity_covariance_ned_m2_s2),
            attitude_covariance: covariance(record.attitude_covariance_ned_rad2),
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct ReportRecord {
    measured_at_us: u64,
    kind: KindRecord,
    nis: Option<Number>,
    degrees_of_freedom: u8,
    outcome: OutcomeRecord,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum KindRecord {
    GnssPosition,
    GnssVelocity,
    BaroHeight,
    MagHeading,
    Airspeed,
    Sideslip,
    /// With the number of the source.
    Position(u8),
    /// With the number of the source.
    Velocity(u8),
    /// With the number of the source.
    Odometry(u8),
    /// With the number of the source.
    WaterSpeed(u8),
    /// With the number of the source.
    Heading(u8),
    StandingStill,
    ImuAtRest,
    Gravity,
    Range,
    /// With the number of the source.
    Custom(u8),
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum OutcomeRecord {
    Accepted,
    Forced,
    Rejected,
    Unused,
}

impl ReportRecord {
    /// `report` as a record, or `None` if this version does not know its kind of measurement.
    pub(super) fn new(report: &MeasurementReport) -> Option<Self> {
        let kind = match report.kind {
            MeasurementKind::GnssPosition => KindRecord::GnssPosition,
            MeasurementKind::GnssVelocity => KindRecord::GnssVelocity,
            MeasurementKind::BaroHeight => KindRecord::BaroHeight,
            MeasurementKind::MagHeading => KindRecord::MagHeading,
            MeasurementKind::Airspeed => KindRecord::Airspeed,
            MeasurementKind::Sideslip => KindRecord::Sideslip,
            MeasurementKind::Position(source) => KindRecord::Position(source.0),
            MeasurementKind::Velocity(source) => KindRecord::Velocity(source.0),
            MeasurementKind::Odometry(source) => KindRecord::Odometry(source.0),
            MeasurementKind::WaterSpeed(source) => KindRecord::WaterSpeed(source.0),
            MeasurementKind::Heading(source) => KindRecord::Heading(source.0),
            MeasurementKind::StandingStill => KindRecord::StandingStill,
            MeasurementKind::ImuAtRest => KindRecord::ImuAtRest,
            MeasurementKind::Gravity => KindRecord::Gravity,
            MeasurementKind::Range => KindRecord::Range,
            MeasurementKind::Custom(source) => KindRecord::Custom(source.0),
            _ => return None,
        };
        Some(Self {
            measured_at_us: report.measured_at.0,
            kind,
            nis: report.nis.map(Number),
            degrees_of_freedom: report.degrees_of_freedom,
            outcome: match report.outcome {
                Outcome::Accepted => OutcomeRecord::Accepted,
                Outcome::Forced => OutcomeRecord::Forced,
                Outcome::Rejected => OutcomeRecord::Rejected,
                Outcome::Unused => OutcomeRecord::Unused,
            },
        })
    }
}

impl From<ReportRecord> for MeasurementReport {
    fn from(record: ReportRecord) -> Self {
        Self {
            measured_at: Micros(record.measured_at_us),
            kind: match record.kind {
                KindRecord::GnssPosition => MeasurementKind::GnssPosition,
                KindRecord::GnssVelocity => MeasurementKind::GnssVelocity,
                KindRecord::BaroHeight => MeasurementKind::BaroHeight,
                KindRecord::MagHeading => MeasurementKind::MagHeading,
                KindRecord::Airspeed => MeasurementKind::Airspeed,
                KindRecord::Sideslip => MeasurementKind::Sideslip,
                KindRecord::Position(source) => MeasurementKind::Position(SourceId(source)),
                KindRecord::Velocity(source) => MeasurementKind::Velocity(SourceId(source)),
                KindRecord::Odometry(source) => MeasurementKind::Odometry(SourceId(source)),
                KindRecord::WaterSpeed(source) => MeasurementKind::WaterSpeed(SourceId(source)),
                KindRecord::Heading(source) => MeasurementKind::Heading(SourceId(source)),
                KindRecord::StandingStill => MeasurementKind::StandingStill,
                KindRecord::ImuAtRest => MeasurementKind::ImuAtRest,
                KindRecord::Gravity => MeasurementKind::Gravity,
                KindRecord::Range => MeasurementKind::Range,
                KindRecord::Custom(source) => MeasurementKind::Custom(SourceId(source)),
            },
            nis: record.nis.map(|nis| nis.0),
            degrees_of_freedom: record.degrees_of_freedom,
            outcome: match record.outcome {
                OutcomeRecord::Accepted => Outcome::Accepted,
                OutcomeRecord::Forced => Outcome::Forced,
                OutcomeRecord::Rejected => Outcome::Rejected,
                OutcomeRecord::Unused => Outcome::Unused,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_position_from_an_older_log_is_no_reference() {
        let line = r#"{"measured_at_us":1,"available_at_us":2,"source":7,"position_ecef_m":[6.4e6,0.0,0.0],"covariance_ned_m2":[[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]],"lever_arm_body_m":[0.0,0.0,0.0]}"#;
        let record: PositionRecord = serde_json::from_str(line).unwrap();
        let SensorSample::Position(fix) = SensorEvent::from(record).sample else {
            panic!("another sample");
        };
        assert!(!fix.is_reference);
    }

    /// Whoever reads the list of `strapdown states` looks for these names in a log.
    #[test]
    fn a_report_calls_its_measurement_what_an_observer_does() {
        let source = SourceId(3);
        for kind in [
            MeasurementKind::GnssPosition,
            MeasurementKind::GnssVelocity,
            MeasurementKind::BaroHeight,
            MeasurementKind::MagHeading,
            MeasurementKind::Airspeed,
            MeasurementKind::Sideslip,
            MeasurementKind::Position(source),
            MeasurementKind::Velocity(source),
            MeasurementKind::Odometry(source),
            MeasurementKind::WaterSpeed(source),
            MeasurementKind::Heading(source),
            MeasurementKind::StandingStill,
            MeasurementKind::ImuAtRest,
            MeasurementKind::Gravity,
            MeasurementKind::Range,
            MeasurementKind::Custom(source),
        ] {
            let report = MeasurementReport {
                measured_at: Micros(0),
                kind,
                nis: None,
                degrees_of_freedom: 1,
                outcome: Outcome::Unused,
            };
            let written = serde_json::to_value(ReportRecord::new(&report).unwrap().kind).unwrap();
            // A kind with a source is written as an object with one key.
            let name = written.as_str().map_or_else(
                || written.as_object().unwrap().keys().next().unwrap().clone(),
                str::to_owned,
            );
            assert_eq!(name, strapdown::Observer::Measurement(kind).name());
        }
    }
}
