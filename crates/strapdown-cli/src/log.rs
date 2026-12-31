//! Logs: MCAP files that hold start states, sensor events, and the solutions and reports of a
//! replay or a flight.
//!
//! # File layout, format 2
//!
//! The file starts with a metadata record `strapdown` whose `format` is `2`. If an import moved the
//! fixes in time, a metadata record `import` follows, whose `fix_offset_us` is what it added to their
//! stamps, in microseconds. A [`LogReader`] passes over it. Each message is one
//! [`LogItem`] as a JSON object, on the channel of its kind:
//!
//! | Channel | Item |
//! |---|---|
//! | `/start` | [`LogItem::Start`] |
//! | `/imu`, `/imu_gap`, `/gnss`, `/baro`, `/mag`, `/airspeed`, `/range`, `/position`, `/velocity`, `/odometry`, `/water_speed`, `/heading` | [`LogItem::Event`], by its sample |
//! | `/solution/<name>` | [`LogItem::Solution`] |
//! | `/report/<name>` | [`LogItem::Report`] |
//! | `/truth` | [`LogItem::Truth`] |
//! | `/extra/<name>` | [`LogItem::Extra`] |
//!
//! Only a simulated flight has the last three. A replay passes over them, as it does over solutions and reports, so
//! that no estimator ever sees the truth.
//!
//! A channel is in the file only if it has a message. A reader refuses one that it doesn't know, by name, so a
//! new kind of sensor needs no new format.
//!
//! The first field of every message is `vehicle`, the [number](VehicleId) of the vehicle that it is about. In a log of a
//! single vehicle, that is 0. A replay takes a log of one vehicle only.
//!
//! If the vehicle is nowhere on the Earth, but on a [local plane](strapdown::TangentPlane::local), the first metadata
//! record also has a `frame`, which is `local`. All fields with `ecef` in their names are then along the axes of that
//! plane. [`LogWriter::start_local`] writes it, and [`LogReader::is_local`] tells.
//!
//! Another program can log things of its own beside these, each on a channel that begins with `/extra/`. Only `vehicle`
//! and `time_us` have a meaning here.
//!
//! The names of the JSON fields carry their units. Matrices are lists of rows, and quaternions are
//! `[w, x, y, z]`. Times are whole microseconds in the JSON, which is what a [`LogReader`] reads.
//! For other MCAP tools, each message also has a `log_time` and a `publish_time` in nanoseconds:
//! when a sensor event became available and when it was measured, or for the other items their
//! time, twice.
//!
//! # A log that was cut short
//!
//! Messages are written in chunks of 64 KiB, without compression, and a reader checks each chunk's
//! CRC before it gives any of its messages. So a reader gives the messages of every complete chunk
//! of a shortened file, and then an error. The same holds if the writing program was killed, so
//! that [`LogWriter::finish`] never ran. Beyond what was cut off, or never reached the file, the
//! messages of at most one chunk are lost: 65 KiB, which is under 3 s of 100 Hz IMU data.
//!
//! [`repair`] makes a whole log of what is left, which everything can read then. If the log is damaged in the middle too, more
//! can be missing from it, and nothing shows that.
//!
//! # A damaged log
//!
//! Nothing from a damaged chunk is given. Damage between chunks can make a reader pass over a whole
//! chunk, and only the CRC of all the data shows it, at the end of the data. **So the error can come
//! after items from both sides of a hole have been given out. Trust what a log gave only once it has
//! been read to its end without an error.**
//!
//! The same goes for a file that goes on after the end of its log, such as two logs joined into one.
//! That is an error too, after the items of the first.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, ErrorKind, Read, Seek, Write};
use std::path::{Path, PathBuf};

use mcap::records::{MessageHeader, Metadata, Record, op};
use mcap::sans_io::{LinearReadEvent, LinearReader, LinearReaderOptions};
use mcap::{McapError, WriteOptions, Writer};
use serde::Serialize;
use serde::de::DeserializeOwned;
use strapdown::uom::si::f64::Velocity;
use strapdown::{MeasurementReport, Micros, NavSolution, SensorEvent, SensorSample, SensorSource, StartState};
use strapdown_physics::{BodyState, VehicleId};

pub use repair::{RepairError, Repaired, repair};
pub use solution_interval::SolutionInterval;

use records::{
    AirspeedRecord, BaroRecord, CustomRecord, ExtraRecord, GapRecord, GnssRecord, HeadingRecord, ImuRecord, MagRecord,
    OdometryRecord, OfVehicle, PositionRecord, RangeRecord, ReadExtraRecord, ReportRecord, SolutionRecord,
    SpareImuRecord, StartRecord, VehicleRecord, VelocityFixRecord, WaterSpeedRecord,
};
use truth_record::TruthRecord;

mod records;
mod repair;
mod solution_interval;
mod truth_record;

/// The name of the metadata record that marks a log.
const METADATA_NAME: &str = "strapdown";
/// The key of the format number in that record.
const FORMAT_KEY: &str = "format";
/// The key of the frame in that record, if the log isn't on the Earth.
const FRAME_KEY: &str = "frame";
/// The frame of a local plane.
const LOCAL_FRAME: &str = "local";
/// The name of the metadata record that says how a recording was imported.
const IMPORT_NAME: &str = "import";
/// The key of the fix offset in that record.
const FIX_OFFSET_KEY: &str = "fix_offset_us";
/// The format that this version writes and reads.
const FORMAT: &str = "2";
const MESSAGE_ENCODING: &str = "json";
const START: &str = "/start";
const IMU: &str = "/imu";
const SPARE_IMU: &str = "/spare_imu";
const IMU_GAP: &str = "/imu_gap";
const GNSS: &str = "/gnss";
const BARO: &str = "/baro";
const MAG: &str = "/mag";
const AIRSPEED: &str = "/airspeed";
const RANGE: &str = "/range";
const POSITION: &str = "/position";
const VELOCITY: &str = "/velocity";
const ODOMETRY: &str = "/odometry";
const WATER_SPEED: &str = "/water_speed";
const HEADING: &str = "/heading";
const CUSTOM: &str = "/custom";
const SOLUTION: &str = "/solution/";
const REPORT: &str = "/report/";
const TRUTH: &str = "/truth";
const EXTRA: &str = "/extra/";

/// The size past which a chunk is closed, in bytes.
const CHUNK_BYTES: u64 = 64 * 1024;
/// How much of the file a reader asks for at a time, in bytes.
const READ_BYTES: usize = 64 * 1024;
/// The longest record a reader accepts, in bytes, so that a damaged length cannot make it allocate
/// without bound. The records of a log are far shorter.
const LONGEST_RECORD: usize = 1024 * 1024;

/// One thing that a log holds.
#[derive(Clone, Debug, PartialEq)]
pub enum LogItem {
    /// The state in which a run starts. The events that follow belong to it.
    ///
    /// **A deviation of zero for the bias of a barometer or a magnetometer stands for one that nobody stated**, as in
    /// every log from an importer. It isn't written, and a [`LogReader`] gives zero for one that isn't there. An
    /// estimator that uses the sensor [refuses such a start](crate::replay::AnyIns::new).
    Start(StartState),
    /// A sensor event.
    Event(SensorEvent),
    /// A navigation solution of the estimator called `name`.
    Solution {
        /// Which estimator it is from.
        name: String,
        /// The solution.
        solution: NavSolution,
    },
    /// What the estimator called `name` did with a measurement.
    Report {
        /// Which estimator it is from.
        name: String,
        /// The report.
        report: MeasurementReport,
    },
    /// What a simulated vehicle truly did.
    Truth(FlightTruth),
    /// Something that this crate knows nothing about, such as what an autopilot set the actuators to. A
    /// [`Segment`] passes over it, and so does a replay.
    Extra {
        /// Which kind of thing it is. Its channel is `/extra/<name>`.
        name: String,
        /// When it was.
        time: Micros,
        /// The other fields of its JSON object. None can be called `vehicle` or `time_us`.
        fields: serde_json::Map<String, serde_json::Value>,
    },
}

/// One thing that a log holds, and which vehicle it is about.
#[derive(Clone, Debug, PartialEq)]
pub struct LogRecord {
    /// The vehicle.
    pub vehicle: VehicleId,
    /// What the log holds of it.
    pub item: LogItem,
}

/// The true state of a simulated vehicle at one time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightTruth {
    /// The time.
    pub time: Micros,
    /// Where the vehicle is and how it moves.
    pub state: BodyState,
    /// How fast it moves through the air.
    pub airspeed: Velocity,
}

/// What to do about a log that can't be read, if something can be done.
fn what_helps(path: &Path, cause: &McapError) -> String {
    match cause {
        McapError::UnexpectedEof => format!(
            ". If it was cut short, this saves what is left: strapdown repair {} -o whole.mcap",
            path.display()
        ),
        _ => String::new(),
    }
}

/// Why a log could not be written or read. Every message starts with the path of the file.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LogError {
    /// The file could not be created, opened, read or written.
    #[error("{}: {cause}", path.display())]
    Io {
        /// The log.
        path: PathBuf,
        /// What the operating system said.
        cause: std::io::Error,
    },
    /// The MCAP library could not write the log, for another reason than the file.
    #[error("{}: cannot write the log: {cause}", path.display())]
    Write {
        /// The log.
        path: PathBuf,
        /// What the MCAP library said.
        cause: McapError,
    },
    /// The file is not MCAP, or it is damaged or cut short.
    #[error("{}: not MCAP, damaged or cut short: {cause}{}", path.display(), what_helps(path, cause))]
    Read {
        /// The log.
        path: PathBuf,
        /// What the MCAP library said.
        cause: McapError,
    },
    /// The file is MCAP, but has no `strapdown` metadata record before its messages.
    #[error("{}: not a strapdown log: it has no `strapdown` record with a format before its messages", path.display())]
    NotALog {
        /// The file.
        path: PathBuf,
    },
    /// The log is in another format than this version's.
    #[error("{}: the log is in format {found}, but this version reads format {FORMAT}", path.display())]
    Format {
        /// The log.
        path: PathBuf,
        /// The format number that the log states.
        found: String,
    },
    /// The positions of the log are in a frame that this version does not know.
    #[error("{}: the positions of the log are in the frame `{found}`, which this version does not know", path.display())]
    Frame {
        /// The log.
        path: PathBuf,
        /// The frame that the log states.
        found: String,
    },
    /// The log has a message on a channel that this version does not know.
    #[error("{}: unknown channel {channel}", path.display())]
    UnknownChannel {
        /// The log.
        path: PathBuf,
        /// The channel.
        channel: String,
    },
    /// A message is not the JSON object that its channel holds.
    #[error("{}: cannot read a message on {channel}: {cause}", path.display())]
    Message {
        /// The log.
        path: PathBuf,
        /// The message's channel.
        channel: String,
        /// What was wrong with it.
        cause: serde_json::Error,
    },
    /// An item could not be written: JSON has no NaN and no infinity, and an attitude must be a
    /// unit quaternion.
    #[error("{}: cannot write an item to {channel}: {cause}", path.display())]
    Encode {
        /// The log.
        path: PathBuf,
        /// The item's channel.
        channel: String,
        /// What was wrong with it.
        cause: serde_json::Error,
    },
    /// An item's time, in microseconds, is too late to be written in nanoseconds.
    #[error("{}: the time {} us of an item for {channel} does not fit in nanoseconds", path.display(), time.0)]
    Time {
        /// The log.
        path: PathBuf,
        /// The item's channel.
        channel: String,
        /// The time.
        time: Micros,
    },
    /// The record that ends the data, with the CRC of all of it, is missing or is not one.
    #[error("{}: damaged: the data does not end with its CRC", path.display())]
    DataEnd {
        /// The log.
        path: PathBuf,
    },
    /// The file goes on after the end of the log, for example with a second one.
    #[error("{}: there are more bytes after the end of the log, such as a second log: replay each by itself", path.display())]
    BytesAfterEnd {
        /// The log.
        path: PathBuf,
    },
    /// A kind of sensor sample that this version cannot write.
    #[error("{}: this version cannot log this kind of sensor sample", path.display())]
    UnknownSample {
        /// The log.
        path: PathBuf,
    },
    /// A report of a kind of measurement that this version cannot write.
    #[error("{}: this version cannot log a report of this kind of measurement", path.display())]
    UnknownMeasurement {
        /// The log.
        path: PathBuf,
    },
    /// The log is of several vehicles, and only one can be replayed.
    #[error("{}: the log is of several vehicles, such as {} and {}, and only a log of one can be replayed", path.display(), vehicles[0].0, vehicles[1].0)]
    SeveralVehicles {
        /// The log.
        path: PathBuf,
        /// The first two of its vehicles.
        vehicles: [VehicleId; 2],
    },
    /// A sensor event comes before any start state.
    #[error("{}: a message on {channel} comes before the first one on /start", path.display())]
    EventBeforeStart {
        /// The log.
        path: PathBuf,
        /// The event's channel.
        channel: &'static str,
    },
}

/// The channel of a sensor sample, or `None` for a kind that this version does not know.
const fn event_channel(sample: &SensorSample) -> Option<&'static str> {
    match sample {
        SensorSample::Imu(_) => Some(IMU),
        SensorSample::SpareImu(_) => Some(SPARE_IMU),
        SensorSample::ImuGap { .. } => Some(IMU_GAP),
        SensorSample::Gnss(_) => Some(GNSS),
        SensorSample::Baro(_) => Some(BARO),
        SensorSample::Mag(_) => Some(MAG),
        SensorSample::Airspeed(_) => Some(AIRSPEED),
        SensorSample::Range(_) => Some(RANGE),
        SensorSample::Position(_) => Some(POSITION),
        SensorSample::Velocity(_) => Some(VELOCITY),
        SensorSample::Odometry(_) => Some(ODOMETRY),
        SensorSample::WaterSpeed(_) => Some(WATER_SPEED),
        SensorSample::Heading(_) => Some(HEADING),
        SensorSample::Custom(_) => Some(CUSTOM),
        _ => None,
    }
}

/// One item, ready to be written.
struct Encoded {
    channel: String,
    log_time: u64,
    publish_time: u64,
    data: Vec<u8>,
}

/// Writes a log.
///
/// Call [`finish`](Self::finish) at the end. A writer that is only dropped also closes the file,
/// but cannot report an error.
///
/// The same items written in the same order give the same file, byte for byte.
///
/// Logs are not compressed: 100 Hz IMU data take about 100 MB per hour.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown::{Micros, SensorEvent, SensorSample};
/// use strapdown_cli::log::{LogError, LogItem, LogWriter};
/// use strapdown_physics::VehicleId;
///
/// let mut writer = LogWriter::create(Path::new("run.mcap"))?;
/// writer.write(VehicleId(0), &LogItem::Event(SensorEvent {
///     measured_at: Micros(0),
///     available_at: Micros(0),
///     sample: SensorSample::ImuGap { until: Micros(1_000_000) },
/// }))?;
/// writer.finish()?;
/// # Ok::<(), LogError>(())
/// ```
pub struct LogWriter {
    path: PathBuf,
    mcap: Writer<Box<dyn Output>>,
}

/// What a log is written to: a file, or in a test something that fails like one.
trait Output: Write + Seek + Send {}

impl<W: Write + Seek + Send> Output for W {}

impl std::fmt::Debug for LogWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogWriter")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl LogWriter {
    /// Starts a log at `path`, replacing any file there.
    ///
    /// # Errors
    ///
    /// Returns a [`LogError`] if the file cannot be created or written.
    pub fn create(path: &Path) -> Result<Self, LogError> {
        let file = File::create(path).map_err(|cause| LogError::Io {
            path: path.to_owned(),
            cause,
        })?;
        Self::start(path, file)
    }

    /// Starts a log in `file`, which is empty and is at `path`.
    ///
    /// # Errors
    ///
    /// Returns a [`LogError`] if the file cannot be written.
    pub fn start(path: &Path, file: File) -> Result<Self, LogError> {
        Self::start_in(path, Box::new(BufWriter::new(file)))
    }

    /// The same for a vehicle that is nowhere on the Earth, but on a [local plane](strapdown::TangentPlane::local). The
    /// log says so, because its numbers can't.
    ///
    /// # Errors
    ///
    /// Returns a [`LogError`] if the file cannot be written.
    pub fn start_local(path: &Path, file: File) -> Result<Self, LogError> {
        Self::start_with(path, Box::new(BufWriter::new(file)), Some(LOCAL_FRAME))
    }

    /// Starts a log in `output`, which errors call `path`.
    fn start_in(path: &Path, output: Box<dyn Output>) -> Result<Self, LogError> {
        Self::start_with(path, output, None)
    }

    /// Starts a log in `output` whose positions are in `frame`, or on the Earth if there is none.
    fn start_with(path: &Path, output: Box<dyn Output>, frame: Option<&str>) -> Result<Self, LogError> {
        let failed = |cause| not_written(path, cause);
        let mut mcap = WriteOptions::new()
            .compression(None)
            .chunk_size(Some(CHUNK_BYTES))
            .create(output)
            .map_err(failed)?;
        let mut metadata = BTreeMap::from([(FORMAT_KEY.to_owned(), FORMAT.to_owned())]);
        metadata.extend(frame.map(|frame| (FRAME_KEY.to_owned(), frame.to_owned())));
        mcap.write_metadata(&Metadata {
            name: METADATA_NAME.to_owned(),
            metadata,
        })
        .map_err(failed)?;
        Ok(Self {
            path: path.to_owned(),
            mcap,
        })
    }

    /// Notes that an import added `microseconds` to the stamp of each fix.
    pub(crate) fn note_fix_offset(&mut self, microseconds: i64) -> Result<(), LogError> {
        let record = Metadata {
            name: IMPORT_NAME.to_owned(),
            metadata: BTreeMap::from([(FIX_OFFSET_KEY.to_owned(), microseconds.to_string())]),
        };
        self.mcap
            .write_metadata(&record)
            .map_err(|cause| not_written(&self.path, cause))
    }

    /// Adds `item`, which is about `vehicle`, to the log.
    ///
    /// # Errors
    ///
    /// Returns a [`LogError`] if the item holds a number that is not finite, an attitude that is not
    /// a unit quaternion or a time too late for nanoseconds, in which case nothing of it is written,
    /// or if the file cannot be written.
    pub fn write(&mut self, vehicle: VehicleId, item: &LogItem) -> Result<(), LogError> {
        let encoded = self.encode(vehicle, item)?;
        let failed = |cause| not_written(&self.path, cause);
        let channel_id = self
            .mcap
            .add_channel(0, &encoded.channel, MESSAGE_ENCODING, &BTreeMap::new())
            .map_err(failed)?;
        let header = MessageHeader {
            channel_id,
            sequence: 0,
            log_time: encoded.log_time,
            publish_time: encoded.publish_time,
        };
        self.mcap.write_to_known_channel(&header, &encoded.data).map_err(failed)
    }

    /// Ends the log and closes the file.
    ///
    /// # Errors
    ///
    /// Returns a [`LogError`] if the file cannot be written.
    pub fn finish(mut self) -> Result<(), LogError> {
        self.mcap.finish().map_err(|cause| not_written(&self.path, cause))?;
        self.mcap
            .into_inner()
            .flush()
            .map_err(|cause| LogError::Io { path: self.path, cause })
    }

    fn encode(&self, vehicle: VehicleId, item: &LogItem) -> Result<Encoded, LogError> {
        match item {
            LogItem::Start(start) => {
                let record = StartRecord::from(start);
                self.encoded(vehicle, START.to_owned(), start.time, start.time, &record)
            }
            LogItem::Event(event) => self.encode_event(vehicle, event),
            LogItem::Solution { name, solution } => {
                let record = SolutionRecord::from(solution);
                let channel = format!("{SOLUTION}{name}");
                self.encoded(vehicle, channel, solution.time, solution.time, &record)
            }
            LogItem::Report { name, report } => {
                let record = ReportRecord::new(report).ok_or_else(|| LogError::UnknownMeasurement {
                    path: self.path.clone(),
                })?;
                let channel = format!("{REPORT}{name}");
                self.encoded(vehicle, channel, report.measured_at, report.measured_at, &record)
            }
            LogItem::Truth(truth) => self.encoded(
                vehicle,
                TRUTH.to_owned(),
                truth.time,
                truth.time,
                &TruthRecord::from(truth),
            ),
            LogItem::Extra { name, time, fields } => {
                let channel = format!("{EXTRA}{name}");
                self.encoded(vehicle, channel, *time, *time, &ExtraRecord::new(*time, fields))
            }
        }
    }

    fn encode_event(&self, vehicle: VehicleId, event: &SensorEvent) -> Result<Encoded, LogError> {
        let unknown = || LogError::UnknownSample {
            path: self.path.clone(),
        };
        let channel = event_channel(&event.sample).ok_or_else(unknown)?.to_owned();
        let (logged, published) = (event.available_at, event.measured_at);
        match &event.sample {
            SensorSample::Imu(increment) => {
                self.encoded(vehicle, channel, logged, published, &ImuRecord::new(event, increment))
            }
            SensorSample::SpareImu(sample) => {
                self.encoded(vehicle, channel, logged, published, &SpareImuRecord::new(event, sample))
            }
            SensorSample::ImuGap { until } => {
                self.encoded(vehicle, channel, logged, published, &GapRecord::new(event, *until))
            }
            SensorSample::Gnss(fix) => self.encoded(vehicle, channel, logged, published, &GnssRecord::new(event, fix)),
            SensorSample::Baro(sample) => {
                self.encoded(vehicle, channel, logged, published, &BaroRecord::new(event, sample))
            }
            SensorSample::Mag(sample) => {
                self.encoded(vehicle, channel, logged, published, &MagRecord::new(event, sample))
            }
            SensorSample::Airspeed(sample) => {
                self.encoded(vehicle, channel, logged, published, &AirspeedRecord::new(event, sample))
            }
            SensorSample::Range(sample) => {
                self.encoded(vehicle, channel, logged, published, &RangeRecord::new(event, sample))
            }
            SensorSample::Position(fix) => {
                self.encoded(vehicle, channel, logged, published, &PositionRecord::new(event, fix))
            }
            SensorSample::Velocity(fix) => {
                self.encoded(vehicle, channel, logged, published, &VelocityFixRecord::new(event, fix))
            }
            SensorSample::WaterSpeed(sample) => self.encoded(
                vehicle,
                channel,
                logged,
                published,
                &WaterSpeedRecord::new(event, sample),
            ),
            SensorSample::Odometry(sample) => {
                self.encoded(vehicle, channel, logged, published, &OdometryRecord::new(event, sample))
            }
            SensorSample::Heading(fix) => {
                self.encoded(vehicle, channel, logged, published, &HeadingRecord::new(event, fix))
            }
            SensorSample::Custom(sample) => {
                self.encoded(vehicle, channel, logged, published, &CustomRecord::new(event, sample))
            }
            _ => Err(unknown()),
        }
    }

    fn encoded(
        &self,
        vehicle: VehicleId,
        channel: String,
        logged: Micros,
        published: Micros,
        record: &impl Serialize,
    ) -> Result<Encoded, LogError> {
        let nanoseconds = |time: Micros| {
            time.0.checked_mul(1000).ok_or_else(|| LogError::Time {
                path: self.path.clone(),
                channel: channel.clone(),
                time,
            })
        };
        let (log_time, publish_time) = (nanoseconds(logged)?, nanoseconds(published)?);
        let data = serde_json::to_vec(&OfVehicle::new(vehicle, record)).map_err(|cause| LogError::Encode {
            path: self.path.clone(),
            channel: channel.clone(),
            cause,
        })?;
        Ok(Encoded {
            channel,
            log_time,
            publish_time,
            data,
        })
    }
}

/// The error for `cause`, which kept the MCAP library from writing the log at `path`.
fn not_written(path: &Path, cause: McapError) -> LogError {
    let path = path.to_owned();
    match cause {
        // The library's own messages for these two leave out what the operating system said. The second
        // is that of a chunk's header, which could not be written. Nothing is parsed here.
        McapError::Io(cause) => LogError::Io { path, cause },
        McapError::Parse(cause) => LogError::Io {
            path,
            cause: std::io::Error::other(cause),
        },
        cause => LogError::Write { path, cause },
    }
}

/// The length of the record that ends the data: the CRC of all the data.
const DATA_END_BYTES: usize = 4;

/// Reads a log from its start to its end, holding only a small part of it in memory.
///
/// As an iterator it gives every record in the order of the file. After an error it gives no more.
/// Some damage is only found at the end of the file, after items around a hole have been given: see
/// [a damaged log](self#a-damaged-log).
/// [`next_segment`](Self::next_segment) gives the same file one run at a time.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown::SensorSource;
/// use strapdown_cli::log::{LogError, LogReader};
///
/// let mut reader = LogReader::open(Path::new("run.mcap"))?;
/// while let Some((start, mut events)) = reader.next_segment()? {
///     println!("a run starts at {} us", start.time.0);
///     while let Some(event) = events.next()? {
///         println!("{event:?}");
///     }
/// }
/// # Ok::<(), LogError>(())
/// ```
pub struct LogReader {
    path: PathBuf,
    file: File,
    mcap: LinearReader,
    /// The body of the record read last.
    record: Vec<u8>,
    /// The topic of each channel, by its number.
    channels: BTreeMap<u16, String>,
    is_local: bool,
    /// What an import added to the stamp of each fix, in microseconds, if it says so.
    fix_offset: Option<i64>,
    /// A start state that ended a segment and has not been given out.
    pending_start: Option<(VehicleId, StartState)>,
    /// The vehicle of the runs that have been given out.
    vehicle: Option<VehicleId>,
    /// Whether a start state has been read.
    started: bool,
    /// Whether the end of the data has been read, and with it the CRC of the data checked.
    data_ended: bool,
    /// Whether an error has been returned.
    failed: bool,
}

impl std::fmt::Debug for LogReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogReader")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl LogReader {
    /// Opens the log at `path` and checks its format.
    ///
    /// # Errors
    ///
    /// Returns a [`LogError`] if the file cannot be read, is not MCAP, is not a strapdown log, or
    /// is a log in another format or in an unknown frame.
    pub fn open(path: &Path) -> Result<Self, LogError> {
        let file = File::open(path).map_err(|cause| LogError::Io {
            path: path.to_owned(),
            cause,
        })?;
        // A chunk is checked whole before anything in it is read: `mcap` would otherwise hand out
        // damaged records, and can panic on a damaged record length.
        let options = LinearReaderOptions::default()
            .with_prevalidate_chunk_crcs(true)
            // Without this, `mcap` passes over a chunk whose opcode is damaged, without an error.
            .with_validate_data_section_crc(true)
            // Of two logs joined into one file, it would read only the first.
            .with_check_finishes_after_end_magic(true)
            .with_record_length_limit(LONGEST_RECORD);
        let mut reader = Self {
            path: path.to_owned(),
            file,
            mcap: LinearReader::new_with_options(options),
            record: Vec::new(),
            channels: BTreeMap::new(),
            is_local: false,
            fix_offset: None,
            pending_start: None,
            vehicle: None,
            started: false,
            data_ended: false,
            failed: false,
        };
        reader.check_format()?;
        Ok(reader)
    }

    /// Whether the vehicle is nowhere on the Earth, but on a [local plane](strapdown::TangentPlane::local). Positions,
    /// velocities and attitudes are then along the axes of that plane.
    pub const fn is_local(&self) -> bool {
        self.is_local
    }

    /// The start state of the next run, with the sensor events that belong to it. `None` at the
    /// end of the log. Everything else is passed over, as are the events left in a [`Segment`] that was dropped before
    /// its end.
    ///
    /// # Errors
    ///
    /// Returns a [`LogError`] if the log cannot be read, has a sensor event before its first start
    /// state, or is of several vehicles.
    pub fn next_segment(&mut self) -> Result<Option<(StartState, Segment<'_>)>, LogError> {
        while let Some((vehicle, item)) = self.next_of_one_vehicle()? {
            match item {
                LogItem::Start(start) => {
                    let segment = Segment {
                        reader: self,
                        vehicle,
                        ended: false,
                    };
                    return Ok(Some((start, segment)));
                }
                LogItem::Event(event) if !self.started => {
                    self.failed = true;
                    return Err(LogError::EventBeforeStart {
                        path: self.path.clone(),
                        channel: event_channel(&event.sample).unwrap_or_default(),
                    });
                }
                _ => {}
            }
        }
        Ok(None)
    }

    /// The next item, with the vehicle of all of them. It is an error if there is a second vehicle.
    fn next_of_one_vehicle(&mut self) -> Result<Option<(VehicleId, LogItem)>, LogError> {
        let Some(LogRecord { vehicle, item }) = self.next().transpose()? else {
            return Ok(None);
        };
        let first = *self.vehicle.get_or_insert(vehicle);
        if vehicle != first {
            self.failed = true;
            return Err(LogError::SeveralVehicles {
                path: self.path.clone(),
                vehicles: [first, vehicle],
            });
        }
        Ok(Some((vehicle, item)))
    }

    /// Reads up to the metadata record that marks a log, and checks the format and the frame that it states.
    fn check_format(&mut self) -> Result<(), LogError> {
        while let Some(opcode) = self.next_record()? {
            match self.parse(opcode)? {
                Record::Metadata(metadata) if metadata.name == METADATA_NAME => {
                    match metadata.metadata.get(FORMAT_KEY) {
                        Some(format) if format == FORMAT => {}
                        Some(format) => {
                            return Err(LogError::Format {
                                path: self.path.clone(),
                                found: format.clone(),
                            });
                        }
                        None => break,
                    }
                    self.is_local = match metadata.metadata.get(FRAME_KEY) {
                        None => false,
                        Some(frame) if frame == LOCAL_FRAME => true,
                        Some(frame) => {
                            return Err(LogError::Frame {
                                path: self.path.clone(),
                                found: frame.clone(),
                            });
                        }
                    };
                    return Ok(());
                }
                Record::Message { .. } => break,
                _ => {}
            }
        }
        Err(LogError::NotALog {
            path: self.path.clone(),
        })
    }

    /// Puts the body of the next record in `self.record` and returns its opcode, or `None` after
    /// the end of a complete file.
    ///
    /// The end of the data must have been found. A chunk whose opcode is damaged into that of the
    /// data's end would otherwise pass for it, so its length is checked too.
    fn next_record(&mut self) -> Result<Option<u8>, LogError> {
        while let Some(event) = self.mcap.next_event() {
            let event = event.map_err(|cause| match cause {
                // The summary only looks damaged: without the end of the data, `mcap` takes its CRC
                // over the data too.
                McapError::BadSummaryCrc { .. } if !self.data_ended => LogError::DataEnd {
                    path: self.path.clone(),
                },
                McapError::BytesAfterEndMagic => LogError::BytesAfterEnd {
                    path: self.path.clone(),
                },
                cause => damaged(&self.path, cause),
            })?;
            match event {
                LinearReadEvent::ReadRequest(wanted) => self.fill(wanted)?,
                LinearReadEvent::Record { opcode, data } => {
                    self.record.clear();
                    self.record.extend_from_slice(data);
                    if opcode == op::DATA_END {
                        if self.record.len() != DATA_END_BYTES {
                            return Err(self.no_data_end());
                        }
                        self.data_ended = true;
                    }
                    return Ok(Some(opcode));
                }
            }
        }
        if self.data_ended {
            Ok(None)
        } else {
            Err(self.no_data_end())
        }
    }

    fn no_data_end(&self) -> LogError {
        LogError::DataEnd {
            path: self.path.clone(),
        }
    }

    /// Reads more of the file into the MCAP reader. Nothing read tells it that the file has ended.
    fn fill(&mut self, wanted: usize) -> Result<(), LogError> {
        let buffer = self.mcap.insert(wanted.max(READ_BYTES));
        let read = loop {
            match self.file.read(buffer) {
                // A signal arrived before anything was read.
                Err(cause) if cause.kind() == ErrorKind::Interrupted => {}
                read => break read,
            }
        }
        .map_err(|cause| LogError::Io {
            path: self.path.clone(),
            cause,
        })?;
        self.mcap.notify_read(read);
        Ok(())
    }

    fn parse(&self, opcode: u8) -> Result<Record<'_>, LogError> {
        mcap::parse_record(opcode, &self.record).map_err(|cause| damaged(&self.path, cause))
    }

    fn read_record(&mut self) -> Result<Option<LogRecord>, LogError> {
        while let Some(opcode) = self.next_record()? {
            // The summary after the data repeats the channels, and holds no messages.
            let is_known = matches!(opcode, op::CHANNEL | op::MESSAGE | op::METADATA);
            if self.data_ended || !is_known {
                continue;
            }
            match self.parse(opcode)? {
                Record::Metadata(metadata) if metadata.name == IMPORT_NAME => {
                    let offset = metadata.metadata.get(FIX_OFFSET_KEY);
                    self.fix_offset = offset.and_then(|offset| offset.parse().ok()).or(self.fix_offset);
                }
                Record::Channel(channel) => {
                    let (id, topic) = (channel.id, channel.topic);
                    self.channels.insert(id, topic);
                }
                Record::Message { header, data } => {
                    let topic = self.channels.get(&header.channel_id).ok_or_else(|| {
                        let unknown = McapError::UnknownChannel(header.sequence, header.channel_id);
                        damaged(&self.path, unknown)
                    })?;
                    return self.decode(topic, &data).map(Some);
                }
                _ => {}
            }
        }
        Ok(None)
    }

    fn decode(&self, channel: &str, data: &[u8]) -> Result<LogRecord, LogError> {
        let VehicleRecord { vehicle } = self.json(channel, data)?;
        let item = match channel {
            START => LogItem::Start(self.json::<StartRecord>(channel, data)?.into()),
            IMU => LogItem::Event(self.json::<ImuRecord>(channel, data)?.into()),
            SPARE_IMU => LogItem::Event(self.json::<SpareImuRecord>(channel, data)?.into()),
            IMU_GAP => LogItem::Event(self.json::<GapRecord>(channel, data)?.into()),
            GNSS => LogItem::Event(self.json::<GnssRecord>(channel, data)?.into()),
            BARO => LogItem::Event(self.json::<BaroRecord>(channel, data)?.into()),
            MAG => LogItem::Event(self.json::<MagRecord>(channel, data)?.into()),
            AIRSPEED => LogItem::Event(self.json::<AirspeedRecord>(channel, data)?.into()),
            RANGE => LogItem::Event(self.json::<RangeRecord>(channel, data)?.into()),
            POSITION => LogItem::Event(self.json::<PositionRecord>(channel, data)?.into()),
            VELOCITY => LogItem::Event(self.json::<VelocityFixRecord>(channel, data)?.into()),
            ODOMETRY => LogItem::Event(self.json::<OdometryRecord>(channel, data)?.into()),
            WATER_SPEED => LogItem::Event(self.json::<WaterSpeedRecord>(channel, data)?.into()),
            HEADING => LogItem::Event(self.json::<HeadingRecord>(channel, data)?.into()),
            CUSTOM => LogItem::Event(self.json::<CustomRecord>(channel, data)?.into()),
            TRUTH => LogItem::Truth(self.json::<TruthRecord>(channel, data)?.into()),
            _ => {
                if let Some(name) = channel.strip_prefix(SOLUTION) {
                    LogItem::Solution {
                        name: name.to_owned(),
                        solution: self.json::<SolutionRecord>(channel, data)?.into(),
                    }
                } else if let Some(name) = channel.strip_prefix(REPORT) {
                    LogItem::Report {
                        name: name.to_owned(),
                        report: self.json::<ReportRecord>(channel, data)?.into(),
                    }
                } else if let Some(name) = channel.strip_prefix(EXTRA) {
                    self.json::<ReadExtraRecord>(channel, data)?.into_item(name)
                } else {
                    return Err(LogError::UnknownChannel {
                        path: self.path.clone(),
                        channel: channel.to_owned(),
                    });
                }
            }
        };
        Ok(LogRecord {
            vehicle: VehicleId(vehicle),
            item,
        })
    }

    fn json<R: DeserializeOwned>(&self, channel: &str, data: &[u8]) -> Result<R, LogError> {
        serde_json::from_slice(data).map_err(|cause| LogError::Message {
            path: self.path.clone(),
            channel: channel.to_owned(),
            cause,
        })
    }
}

fn damaged(path: &Path, cause: McapError) -> LogError {
    LogError::Read {
        path: path.to_owned(),
        cause,
    }
}

impl Iterator for LogReader {
    type Item = Result<LogRecord, LogError>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some((vehicle, start)) = self.pending_start.take() {
            let item = LogItem::Start(start);
            return Some(Ok(LogRecord { vehicle, item }));
        }
        if self.failed {
            return None;
        }
        let record = self.read_record();
        self.failed = record.is_err();
        self.started |= matches!(&record, Ok(Some(record)) if matches!(record.item, LogItem::Start(_)));
        record.transpose()
    }
}

/// The sensor events of one run: those from its start state to the next one.
/// [`LogReader::next_segment`] makes it.
#[derive(Debug)]
pub struct Segment<'a> {
    reader: &'a mut LogReader,
    vehicle: VehicleId,
    ended: bool,
}

impl Segment<'_> {
    /// The vehicle whose run it is.
    pub const fn vehicle(&self) -> VehicleId {
        self.vehicle
    }
}

impl SensorSource for Segment<'_> {
    type Error = LogError;

    /// The next sensor event of the run. Everything else is passed over.
    fn next(&mut self) -> Result<Option<SensorEvent>, LogError> {
        while !self.ended {
            match self.reader.next_of_one_vehicle()? {
                Some((_, LogItem::Event(event))) => return Ok(Some(event)),
                Some((vehicle, LogItem::Start(start))) => {
                    self.reader.pending_start = Some((vehicle, start));
                    self.ended = true;
                }
                Some(_) => {}
                None => self.ended = true,
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Error, Result, Seek, SeekFrom, Write};
    use std::path::Path;

    use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
    use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
    use strapdown::{Geodetic, LatitudeLongitude, Micros, Rot, StartBiases, StartSigmas, StartState, Vec3};

    use strapdown_physics::VehicleId;

    use super::{CHUNK_BYTES, LogError, LogItem, LogWriter};

    /// What the operating system says when a disk is full.
    const DISK_FULL: &str = "No space left on device";

    /// A file in memory that works for some calls, and then fails as on a full disk.
    struct FailingFile {
        file: Cursor<Vec<u8>>,
        calls_left: usize,
    }

    impl FailingFile {
        fn call(&mut self) -> Result<&mut Cursor<Vec<u8>>> {
            self.calls_left = self.calls_left.checked_sub(1).ok_or_else(|| Error::other(DISK_FULL))?;
            Ok(&mut self.file)
        }
    }

    impl Write for FailingFile {
        fn write(&mut self, bytes: &[u8]) -> Result<usize> {
            self.call()?.write(bytes)
        }

        fn flush(&mut self) -> Result<()> {
            self.call()?.flush()
        }
    }

    impl Seek for FailingFile {
        fn seek(&mut self, to: SeekFrom) -> Result<u64> {
            self.call()?.seek(to)
        }
    }

    fn start_state() -> LogItem {
        let place = Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(45.0),
                longitude: Angle::new::<angle::degree>(10.0),
            },
            Length::new::<length::meter>(100.0),
        )
        .unwrap();
        LogItem::Start(StartState {
            time: Micros(0),
            position: place.to_ecef(),
            velocity: Vec3::zeros(),
            attitude: place.ned_to_ecef() * Rot::level_north(),
            biases: StartBiases::default(),
            sigmas: StartSigmas {
                position: Length::new::<length::meter>(2.0),
                velocity: Velocity::new::<velocity::meter_per_second>(0.2),
                tilt: Angle::new::<angle::radian>(0.02),
                heading: Angle::new::<angle::radian>(0.05),
                accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
                gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
                baro_bias: Length::default(),
                mag_bias: MagneticFluxDensity::default(),
            },
        })
    }

    /// Writes `items` to a file that fails after `calls` calls.
    fn write_with(items: &[LogItem], calls: usize) -> std::result::Result<(), LogError> {
        let file = FailingFile {
            file: Cursor::default(),
            calls_left: calls,
        };
        let mut writer = LogWriter::start_in(Path::new("full.mcap"), Box::new(file))?;
        items.iter().try_for_each(|item| writer.write(VehicleId(0), item))?;
        writer.finish()
    }

    /// The MCAP library reports a failed write in more than one way. So each call that it makes to write
    /// a log fails here in turn, whichever part of the log that call is for.
    #[test]
    fn every_failed_write_names_the_reason() {
        let items = vec![start_state(); 300];
        let whole = LogWriter::start_in(Path::new("whole.mcap"), Box::new(Cursor::new(Vec::new()))).unwrap();
        let sizes = items
            .iter()
            .map(|item| whole.encode(VehicleId(0), item).unwrap().data.len() as u64);
        assert!(
            sizes.sum::<u64>() > CHUNK_BYTES,
            "no chunk ends before the log is finished"
        );
        for calls in 0.. {
            let Err(error) = write_with(&items, calls) else {
                println!("a log takes {calls} calls");
                return;
            };
            assert_eq!(error.to_string(), format!("full.mcap: {DISK_FULL}"), "call {calls}");
        }
    }
}
