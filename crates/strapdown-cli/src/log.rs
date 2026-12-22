//! Logs: MCAP files that hold start states, sensor events, and the solutions and reports of a
//! replay.
//!
//! # File layout, format 1
//!
//! The file starts with a metadata record `strapdown` whose `format` is `1`. Each message is one
//! [`LogItem`] as a JSON object, on the channel of its kind:
//!
//! | Channel | Item |
//! |---|---|
//! | `/start` | [`LogItem::Start`] |
//! | `/imu`, `/imu_gap`, `/gnss` | [`LogItem::Event`], by its sample |
//! | `/solution/<name>` | [`LogItem::Solution`] |
//! | `/report/<name>` | [`LogItem::Report`] |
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
//! that [`LogWriter::finish`] never ran, and nothing from a damaged chunk is given. Beyond what was
//! cut off, or never reached the file, the messages of at most one chunk are lost: 65 KiB, which is
//! under 3 s of 100 Hz IMU data.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use mcap::records::{MessageHeader, Metadata, Record, op};
use mcap::sans_io::{LinearReadEvent, LinearReader, LinearReaderOptions};
use mcap::{McapError, WriteOptions, Writer};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize, Serializer, ser};
use strapdown::nalgebra::{Quaternion, SMatrix, UnitQuaternion};
use strapdown::{
    Body, Ecef, FixVelocity, Frame, GnssFix, ImuIncrement, MeasurementKind, MeasurementReport, Micros, NavSolution,
    Outcome, Rot, SensorEvent, SensorSample, SensorSource, StartSigmas, StartState, Vec3,
};

/// The name of the metadata record that marks a log.
const METADATA_NAME: &str = "strapdown";
/// The key of the format number in that record.
const FORMAT_KEY: &str = "format";
/// The format that this version writes and reads.
const FORMAT: &str = "1";
const MESSAGE_ENCODING: &str = "json";
const START: &str = "/start";
const IMU: &str = "/imu";
const IMU_GAP: &str = "/imu_gap";
const GNSS: &str = "/gnss";
const SOLUTION: &str = "/solution/";
const REPORT: &str = "/report/";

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
}

/// Why a log could not be written or read. Every message starts with the path of the file.
#[derive(Debug, thiserror::Error)]
pub enum LogError {
    /// The file could not be created, opened, read or written.
    #[error("{}: {cause}", path.display())]
    Io {
        /// The log.
        path: PathBuf,
        /// What the operating system said.
        cause: std::io::Error,
    },
    /// The MCAP library could not write the file.
    #[error("{}: cannot write the log: {cause}", path.display())]
    Write {
        /// The log.
        path: PathBuf,
        /// What the MCAP library said.
        cause: McapError,
    },
    /// The file is not MCAP, or it is damaged or cut short.
    #[error("{}: not MCAP, damaged or cut short: {cause}", path.display())]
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
    /// An item could not be written as JSON, which has no NaN and no infinity.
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
    /// A kind of sensor sample that this version cannot write.
    #[error("{}: this version cannot log this kind of sensor sample", path.display())]
    UnknownSample {
        /// The log.
        path: PathBuf,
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
        SensorSample::ImuGap { .. } => Some(IMU_GAP),
        SensorSample::Gnss(_) => Some(GNSS),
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
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown::{Micros, SensorEvent, SensorSample};
/// use strapdown_cli::log::{LogError, LogItem, LogWriter};
///
/// let mut writer = LogWriter::create(Path::new("run.mcap"))?;
/// writer.write(&LogItem::Event(SensorEvent {
///     measured_at: Micros(0),
///     available_at: Micros(0),
///     sample: SensorSample::ImuGap { until: Micros(1_000_000) },
/// }))?;
/// writer.finish()?;
/// # Ok::<(), LogError>(())
/// ```
pub struct LogWriter {
    path: PathBuf,
    mcap: Writer<BufWriter<File>>,
}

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
        let failed = |cause| LogError::Write {
            path: path.to_owned(),
            cause,
        };
        let mut mcap = WriteOptions::new()
            .compression(None)
            .chunk_size(Some(CHUNK_BYTES))
            .create(BufWriter::new(file))
            .map_err(failed)?;
        mcap.write_metadata(&Metadata {
            name: METADATA_NAME.to_owned(),
            metadata: BTreeMap::from([(FORMAT_KEY.to_owned(), FORMAT.to_owned())]),
        })
        .map_err(failed)?;
        Ok(Self {
            path: path.to_owned(),
            mcap,
        })
    }

    /// Adds `item` to the log.
    ///
    /// # Errors
    ///
    /// Returns a [`LogError`] if the item holds a number that is not finite or a time too late for
    /// nanoseconds, in which case nothing of it is written, or if the file cannot be written.
    pub fn write(&mut self, item: &LogItem) -> Result<(), LogError> {
        let encoded = self.encode(item)?;
        let failed = |cause| LogError::Write {
            path: self.path.clone(),
            cause,
        };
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
        self.mcap.finish().map_err(|cause| LogError::Write {
            path: self.path.clone(),
            cause,
        })?;
        self.mcap
            .into_inner()
            .flush()
            .map_err(|cause| LogError::Io { path: self.path, cause })
    }

    fn encode(&self, item: &LogItem) -> Result<Encoded, LogError> {
        match item {
            LogItem::Start(start) => {
                let record = StartRecord::from(start);
                self.encoded(START.to_owned(), start.time, start.time, &record)
            }
            LogItem::Event(event) => self.encode_event(event),
            LogItem::Solution { name, solution } => {
                let record = SolutionRecord::from(solution);
                let channel = format!("{SOLUTION}{name}");
                self.encoded(channel, solution.time, solution.time, &record)
            }
            LogItem::Report { name, report } => {
                let record = ReportRecord::from(report);
                let channel = format!("{REPORT}{name}");
                self.encoded(channel, report.measured_at, report.measured_at, &record)
            }
        }
    }

    fn encode_event(&self, event: &SensorEvent) -> Result<Encoded, LogError> {
        let unknown = || LogError::UnknownSample {
            path: self.path.clone(),
        };
        let channel = event_channel(&event.sample).ok_or_else(unknown)?.to_owned();
        let (logged, published) = (event.available_at, event.measured_at);
        match &event.sample {
            SensorSample::Imu(increment) => self.encoded(channel, logged, published, &ImuRecord::new(event, increment)),
            SensorSample::ImuGap { until } => self.encoded(channel, logged, published, &GapRecord::new(event, *until)),
            SensorSample::Gnss(fix) => self.encoded(channel, logged, published, &GnssRecord::new(event, fix)),
            _ => Err(unknown()),
        }
    }

    fn encoded(
        &self,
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
        let data = serde_json::to_vec(record).map_err(|cause| LogError::Encode {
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

/// Reads a log from its start to its end, holding only a small part of it in memory.
///
/// As an iterator it gives every item in the order of the file. After an error it gives no more.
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
    /// A start state that ended a segment and has not been given out.
    pending_start: Option<StartState>,
    /// Whether a start state has been read.
    started: bool,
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
    /// is a log in another format.
    pub fn open(path: &Path) -> Result<Self, LogError> {
        let file = File::open(path).map_err(|cause| LogError::Io {
            path: path.to_owned(),
            cause,
        })?;
        // A chunk is checked whole before anything in it is read: `mcap` would otherwise hand out
        // damaged records, and can panic on a damaged record length.
        let options = LinearReaderOptions::default()
            .with_prevalidate_chunk_crcs(true)
            .with_record_length_limit(LONGEST_RECORD);
        let mut reader = Self {
            path: path.to_owned(),
            file,
            mcap: LinearReader::new_with_options(options),
            record: Vec::new(),
            channels: BTreeMap::new(),
            pending_start: None,
            started: false,
            failed: false,
        };
        reader.check_format()?;
        Ok(reader)
    }

    /// The start state of the next run, with the sensor events that belong to it. `None` at the
    /// end of the log. Solutions and reports are passed over, as are the events left in a
    /// [`Segment`] that was dropped before its end.
    ///
    /// # Errors
    ///
    /// Returns a [`LogError`] if the log cannot be read, or has a sensor event before its first
    /// start state.
    pub fn next_segment(&mut self) -> Result<Option<(StartState, Segment<'_>)>, LogError> {
        while let Some(item) = self.next().transpose()? {
            match item {
                LogItem::Start(start) => {
                    let segment = Segment {
                        reader: self,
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

    /// Reads up to the metadata record that marks a log, and checks the format it states.
    fn check_format(&mut self) -> Result<(), LogError> {
        while let Some(opcode) = self.next_record()? {
            match self.parse(opcode)? {
                Record::Metadata(metadata) if metadata.name == METADATA_NAME => {
                    return match metadata.metadata.get(FORMAT_KEY) {
                        Some(format) if format == FORMAT => Ok(()),
                        Some(format) => Err(LogError::Format {
                            path: self.path.clone(),
                            found: format.clone(),
                        }),
                        None => break,
                    };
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
    fn next_record(&mut self) -> Result<Option<u8>, LogError> {
        while let Some(event) = self.mcap.next_event() {
            match event.map_err(|cause| damaged(&self.path, cause))? {
                LinearReadEvent::ReadRequest(wanted) => self.fill(wanted)?,
                LinearReadEvent::Record { opcode, data } => {
                    self.record.clear();
                    self.record.extend_from_slice(data);
                    return Ok(Some(opcode));
                }
            }
        }
        Ok(None)
    }

    /// Reads more of the file into the MCAP reader. Nothing read tells it that the file has ended.
    fn fill(&mut self, wanted: usize) -> Result<(), LogError> {
        let buffer = self.mcap.insert(wanted.max(READ_BYTES));
        let read = self.file.read(buffer).map_err(|cause| LogError::Io {
            path: self.path.clone(),
            cause,
        })?;
        self.mcap.notify_read(read);
        Ok(())
    }

    fn parse(&self, opcode: u8) -> Result<Record<'_>, LogError> {
        mcap::parse_record(opcode, &self.record).map_err(|cause| damaged(&self.path, cause))
    }

    fn read_item(&mut self) -> Result<Option<LogItem>, LogError> {
        while let Some(opcode) = self.next_record()? {
            // The summary at the end of the file repeats the channels.
            if opcode != op::CHANNEL && opcode != op::MESSAGE {
                continue;
            }
            match self.parse(opcode)? {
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

    fn decode(&self, channel: &str, data: &[u8]) -> Result<LogItem, LogError> {
        let item = match channel {
            START => LogItem::Start(self.json::<StartRecord>(channel, data)?.into()),
            IMU => LogItem::Event(self.json::<ImuRecord>(channel, data)?.into()),
            IMU_GAP => LogItem::Event(self.json::<GapRecord>(channel, data)?.into()),
            GNSS => LogItem::Event(self.json::<GnssRecord>(channel, data)?.into()),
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
                } else {
                    return Err(LogError::UnknownChannel {
                        path: self.path.clone(),
                        channel: channel.to_owned(),
                    });
                }
            }
        };
        Ok(item)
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
    type Item = Result<LogItem, LogError>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(start) = self.pending_start.take() {
            return Some(Ok(LogItem::Start(start)));
        }
        if self.failed {
            return None;
        }
        let item = self.read_item();
        self.failed = item.is_err();
        self.started |= matches!(item, Ok(Some(LogItem::Start(_))));
        item.transpose()
    }
}

/// The sensor events of one run: those from its start state to the next one.
/// [`LogReader::next_segment`] makes it.
#[derive(Debug)]
pub struct Segment<'a> {
    reader: &'a mut LogReader,
    ended: bool,
}

impl SensorSource for Segment<'_> {
    type Error = LogError;

    /// The next sensor event of the run. Solutions and reports are passed over.
    fn next(&mut self) -> Result<Option<SensorEvent>, LogError> {
        while !self.ended {
            match self.reader.next().transpose()? {
                Some(LogItem::Event(event)) => return Ok(Some(event)),
                Some(LogItem::Start(start)) => {
                    self.reader.pending_start = Some(start);
                    self.ended = true;
                }
                Some(_) => {}
                None => self.ended = true,
            }
        }
        Ok(None)
    }
}

// The JSON objects of the messages. They are separate from the library's types, so that the file
// layout does not change when those do.

/// How far the length of a quaternion may be from one.
const UNIT_TOLERANCE: f64 = 1e-6;

/// A number of a record. JSON has no NaN and no infinity, and `serde_json` would write `null` for
/// them, so writing one is an error.
#[derive(Clone, Copy, Deserialize)]
#[serde(transparent)]
struct Number(f64);

impl Serialize for Number {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.0.is_finite() {
            serializer.serialize_f64(self.0)
        } else {
            Err(ser::Error::custom("it holds a number that is not finite"))
        }
    }
}

/// The rows of a matrix. A vector is written as its components instead.
type Rows<const R: usize, const C: usize> = [[Number; C]; R];
type Triple = [Number; 3];

fn rows<const R: usize, const C: usize>(matrix: &SMatrix<f64, R, C>) -> Rows<R, C> {
    // nalgebra turns a matrix into its columns, and the columns of the transpose are the rows.
    let rows: [[f64; C]; R] = matrix.transpose().into();
    rows.map(|row| row.map(Number))
}

fn matrix<const R: usize, const C: usize>(rows: Rows<R, C>) -> SMatrix<f64, R, C> {
    SMatrix::<f64, C, R>::from(rows.map(|row| row.map(|number| number.0))).transpose()
}

fn components<F: Frame>(vector: Vec3<F>) -> Triple {
    let components: [f64; 3] = (*vector.raw()).into();
    components.map(Number)
}

const fn vector<F: Frame>(components: Triple) -> Vec3<F> {
    let [x, y, z] = components;
    Vec3::new(x.0, y.0, z.0)
}

/// The rotation from the body axes to the Earth-fixed axes, as `[w, x, y, z]`.
#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(try_from = "[Number; 4]")]
struct Attitude([Number; 4]);

impl TryFrom<[Number; 4]> for Attitude {
    type Error = &'static str;

    fn try_from(numbers: [Number; 4]) -> Result<Self, Self::Error> {
        let length_squared: f64 = numbers.iter().map(|number| number.0 * number.0).sum();
        if (length_squared - 1.0).abs() > 2.0 * UNIT_TOLERANCE {
            return Err("the attitude is not a unit quaternion");
        }
        Ok(Self(numbers))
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
struct StartRecord {
    time_us: u64,
    position_ecef_m: Triple,
    velocity_ecef_m_s: Triple,
    attitude_body_to_ecef_wxyz: Attitude,
    sigmas: SigmasRecord,
}

#[derive(Serialize, Deserialize)]
struct SigmasRecord {
    position_m: Number,
    velocity_m_s: Number,
    tilt_rad: Number,
    heading_rad: Number,
    accel_bias_m_s2: Number,
    gyro_bias_rad_s: Number,
}

impl From<&StartState> for StartRecord {
    fn from(start: &StartState) -> Self {
        let sigmas = start.sigmas;
        Self {
            time_us: start.time.0,
            position_ecef_m: components(start.position),
            velocity_ecef_m_s: components(start.velocity),
            attitude_body_to_ecef_wxyz: start.attitude.into(),
            sigmas: SigmasRecord {
                position_m: Number(sigmas.position),
                velocity_m_s: Number(sigmas.velocity),
                tilt_rad: Number(sigmas.tilt),
                heading_rad: Number(sigmas.heading),
                accel_bias_m_s2: Number(sigmas.accel_bias),
                gyro_bias_rad_s: Number(sigmas.gyro_bias),
            },
        }
    }
}

impl From<StartRecord> for StartState {
    fn from(record: StartRecord) -> Self {
        let sigmas = record.sigmas;
        Self {
            time: Micros(record.time_us),
            position: vector(record.position_ecef_m),
            velocity: vector(record.velocity_ecef_m_s),
            attitude: record.attitude_body_to_ecef_wxyz.into(),
            sigmas: StartSigmas {
                position: sigmas.position_m.0,
                velocity: sigmas.velocity_m_s.0,
                tilt: sigmas.tilt_rad.0,
                heading: sigmas.heading_rad.0,
                accel_bias: sigmas.accel_bias_m_s2.0,
                gyro_bias: sigmas.gyro_bias_rad_s.0,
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
struct ImuRecord {
    measured_at_us: u64,
    available_at_us: u64,
    interval_us: u64,
    angle_rad: Triple,
    velocity_m_s: Triple,
}

impl ImuRecord {
    fn new(event: &SensorEvent, increment: &ImuIncrement) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            interval_us: increment.interval.0,
            angle_rad: components(increment.angle),
            velocity_m_s: components(increment.velocity),
        }
    }
}

impl From<ImuRecord> for SensorEvent {
    fn from(record: ImuRecord) -> Self {
        let increment = ImuIncrement {
            angle: vector(record.angle_rad),
            velocity: vector(record.velocity_m_s),
            interval: Micros(record.interval_us),
        };
        event(
            record.measured_at_us,
            record.available_at_us,
            SensorSample::Imu(increment),
        )
    }
}

#[derive(Serialize, Deserialize)]
struct GapRecord {
    measured_at_us: u64,
    available_at_us: u64,
    until_us: u64,
}

impl GapRecord {
    const fn new(event: &SensorEvent, until: Micros) -> Self {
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
struct GnssRecord {
    measured_at_us: u64,
    available_at_us: u64,
    position_ecef_m: Triple,
    position_covariance_ned_m2: Rows<3, 3>,
    velocity: VelocityRecord,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum VelocityRecord {
    None,
    Ground {
        north_east_m_s: [Number; 2],
        covariance_ne_m2_s2: Rows<2, 2>,
    },
    Full {
        velocity_ecef_m_s: Triple,
        covariance_ned_m2_s2: Rows<3, 3>,
    },
}

impl From<&FixVelocity> for VelocityRecord {
    fn from(velocity: &FixVelocity) -> Self {
        match velocity {
            FixVelocity::None => Self::None,
            FixVelocity::Ground { north_east, covariance } => Self::Ground {
                north_east_m_s: [Number(north_east.x), Number(north_east.y)],
                covariance_ne_m2_s2: rows(covariance),
            },
            FixVelocity::Full { velocity, covariance } => Self::Full {
                velocity_ecef_m_s: components(*velocity),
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
                north_east: [north.0, east.0].into(),
                covariance: matrix(covariance_ne_m2_s2),
            },
            VelocityRecord::Full {
                velocity_ecef_m_s,
                covariance_ned_m2_s2,
            } => Self::Full {
                velocity: vector(velocity_ecef_m_s),
                covariance: matrix(covariance_ned_m2_s2),
            },
        }
    }
}

impl GnssRecord {
    fn new(event: &SensorEvent, fix: &GnssFix) -> Self {
        Self {
            measured_at_us: event.measured_at.0,
            available_at_us: event.available_at.0,
            position_ecef_m: components(fix.position),
            position_covariance_ned_m2: rows(&fix.position_covariance),
            velocity: (&fix.velocity).into(),
        }
    }
}

impl From<GnssRecord> for SensorEvent {
    fn from(record: GnssRecord) -> Self {
        let fix = GnssFix {
            position: vector(record.position_ecef_m),
            position_covariance: matrix(record.position_covariance_ned_m2),
            velocity: record.velocity.into(),
        };
        event(record.measured_at_us, record.available_at_us, SensorSample::Gnss(fix))
    }
}

#[derive(Serialize, Deserialize)]
struct SolutionRecord {
    time_us: u64,
    position_ecef_m: Triple,
    velocity_ecef_m_s: Triple,
    attitude_body_to_ecef_wxyz: Attitude,
    accel_bias_m_s2: Triple,
    gyro_bias_rad_s: Triple,
    position_covariance_ned_m2: Rows<3, 3>,
    velocity_covariance_ned_m2_s2: Rows<3, 3>,
    attitude_covariance_ned_rad2: Rows<3, 3>,
}

impl From<&NavSolution> for SolutionRecord {
    fn from(solution: &NavSolution) -> Self {
        Self {
            time_us: solution.time.0,
            position_ecef_m: components(solution.position),
            velocity_ecef_m_s: components(solution.velocity),
            attitude_body_to_ecef_wxyz: solution.attitude.into(),
            accel_bias_m_s2: components(solution.accel_bias),
            gyro_bias_rad_s: components(solution.gyro_bias),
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
            position: vector(record.position_ecef_m),
            velocity: vector(record.velocity_ecef_m_s),
            attitude: record.attitude_body_to_ecef_wxyz.into(),
            accel_bias: vector(record.accel_bias_m_s2),
            gyro_bias: vector(record.gyro_bias_rad_s),
            position_covariance: matrix(record.position_covariance_ned_m2),
            velocity_covariance: matrix(record.velocity_covariance_ned_m2_s2),
            attitude_covariance: matrix(record.attitude_covariance_ned_rad2),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct ReportRecord {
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
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum OutcomeRecord {
    Accepted,
    Forced,
    Rejected,
    Unused,
}

impl From<&MeasurementReport> for ReportRecord {
    fn from(report: &MeasurementReport) -> Self {
        Self {
            measured_at_us: report.measured_at.0,
            kind: match report.kind {
                MeasurementKind::GnssPosition => KindRecord::GnssPosition,
                MeasurementKind::GnssVelocity => KindRecord::GnssVelocity,
            },
            nis: report.nis.map(Number),
            degrees_of_freedom: report.degrees_of_freedom,
            outcome: match report.outcome {
                Outcome::Accepted => OutcomeRecord::Accepted,
                Outcome::Forced => OutcomeRecord::Forced,
                Outcome::Rejected => OutcomeRecord::Rejected,
                Outcome::Unused => OutcomeRecord::Unused,
            },
        }
    }
}

impl From<ReportRecord> for MeasurementReport {
    fn from(record: ReportRecord) -> Self {
        Self {
            measured_at: Micros(record.measured_at_us),
            kind: match record.kind {
                KindRecord::GnssPosition => MeasurementKind::GnssPosition,
                KindRecord::GnssVelocity => MeasurementKind::GnssVelocity,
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
