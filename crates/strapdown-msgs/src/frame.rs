//! Messages to bytes, and back.
//!
//! One message makes one frame:
//!
//! ```text
//! 00 | version, message, checksum | 00
//! ```
//!
//! - **A zero** begins and ends each frame, and there is none within it: [COBS] writes the part in between without
//!   zeros, for one more byte in 254. So whatever was lost or damaged, the next zero is a border between frames.
//! - **The version** is one byte: [`VERSION`].
//! - **The message** is a [`Message`], as `postcard` writes it.
//! - **The checksum** is a CRC-32C over the version and the message, with its lowest byte first.
//!
//! The zeros, the place of the version and the checksum stay the same in all versions, so that each version can say
//! which one another frame is of.
//!
//! [COBS]: https://en.wikipedia.org/wiki/Consistent_Overhead_Byte_Stuffing

use core::fmt;
use core::mem;

use crc::{CRC_32_ISCSI, Crc};
use postcard::ser_flavors::crc::CrcModifier;
use postcard::ser_flavors::{Cobs, Slice};

use crate::Message;

/// The version of the protocol. It counts up with every change of the [messages](crate::message).
pub const VERSION: u8 = 1;

/// How many bytes a frame can have, with its two zeros.
pub const LONGEST_FRAME: usize = 256;

/// CRC-32C. In frames as short as these, it finds up to five wrong bits wherever they are.
const CHECKSUM: Crc<u32> = Crc::<u32>::new(&CRC_32_ISCSI);

/// Writes `message` as a frame into `buffer`, and returns that part of it. Send all of it.
///
/// # Errors
///
/// Returns [`TooLong`] if the frame has more than [`LONGEST_FRAME`] bytes. No message of this version does, whatever
/// its numbers are.
pub fn write<'a>(message: &Message, buffer: &'a mut [u8; LONGEST_FRAME]) -> Result<&'a [u8], TooLong> {
    let (first_zero, rest) = buffer.split_first_mut().ok_or(TooLong)?;
    *first_zero = 0;
    // From the inside out: this puts the checksum behind what it is given, and passes all of it on to COBS, which adds
    // the last zero. The only error that postcard has for a message is that the buffer is full.
    let without_zeros = Cobs::try_new(Slice::new(rest)).map_err(|_| TooLong)?;
    let with_checksum = CrcModifier::new(without_zeros, CHECKSUM.digest());
    let written = postcard::serialize_with_flavor(&(VERSION, message), with_checksum).map_err(|_| TooLong)?;
    let length = written.len().saturating_add(1);
    buffer.get(..length).ok_or(TooLong)
}

/// Finds the messages in the bytes that come over the line. Each side has one.
///
/// # Examples
///
/// ```
/// use strapdown_msgs::{LONGEST_FRAME, Message, Reader, ToVehicle, write};
///
/// let message = Message::ToVehicle(ToVehicle::Heartbeat);
/// let mut buffer = [0; LONGEST_FRAME];
/// let frame = write(&message, &mut buffer)?;
///
/// let mut reader = Reader::new();
/// let received: Vec<_> = frame.iter().filter_map(|byte| reader.push(*byte)).collect();
/// assert_eq!(received, [Ok(message)]);
/// # Ok::<(), strapdown_msgs::TooLong>(())
/// ```
#[derive(Debug, Clone)]
pub struct Reader {
    /// What has come since the last zero.
    bytes: [u8; LONGEST_FRAME],
    /// How many bytes those are, also if they are more than there is room for.
    count: usize,
}

impl Reader {
    /// One that hasn't been given a byte yet. It can begin anywhere, also in the middle of a frame.
    pub const fn new() -> Self {
        Self {
            bytes: [0; LONGEST_FRAME],
            count: 0,
        }
    }

    /// Takes the next byte from the line. If a frame ends with it, this returns the message, or why there is none.
    ///
    /// After a [`FrameError`], just go on. The bytes in question are gone, and the next frame begins afresh.
    pub fn push(&mut self, byte: u8) -> Option<Result<Message, FrameError>> {
        if byte != 0 {
            if let Some(place) = self.bytes.get_mut(self.count) {
                *place = byte;
            }
            self.count = self.count.saturating_add(1);
            return None;
        }
        let count = mem::take(&mut self.count);
        // Between two frames there are two zeros, and nothing in between.
        (count > 0).then(|| {
            let bytes = self.bytes.get_mut(..count).ok_or(FrameError::Damaged)?;
            read(bytes)
        })
    }
}

impl Default for Reader {
    fn default() -> Self {
        Self::new()
    }
}

/// Reads what was between two zeros. The version is looked at before the message, because those of another version may
/// look the same and mean something else.
fn read(bytes: &mut [u8]) -> Result<Message, FrameError> {
    let length = cobs::decode_in_place(bytes).map_err(|_| FrameError::Damaged)?;
    let content = bytes.get(..length).ok_or(FrameError::Damaged)?;
    let (content, checksum) = content.split_last_chunk().ok_or(FrameError::Damaged)?;
    if CHECKSUM.checksum(content) != u32::from_le_bytes(*checksum) {
        return Err(FrameError::Damaged);
    }
    match content.split_first() {
        Some((&VERSION, message)) => match postcard::take_from_bytes(message) {
            Ok((message, [])) => Ok(message),
            _ => Err(FrameError::NoMessage),
        },
        Some((&theirs, _)) => Err(FrameError::OtherVersion { theirs, ours: VERSION }),
        None => Err(FrameError::NoMessage),
    }
}

/// Why what came over the line is no message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameError {
    /// The bytes aren't those that were sent, or this is only a part of a frame.
    Damaged,
    /// The other side has another version of the protocol. Nothing that it says can be understood, and it won't
    /// understand anything either. One of the two needs an update.
    OtherVersion {
        /// The version of the other side.
        theirs: u8,
        /// The version of this side.
        ours: u8,
    },
    /// The bytes are those that were sent, but no message of this version. The program on the other side is wrong: its
    /// messages have changed, and their version hasn't.
    NoMessage,
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Damaged => write!(f, "a part of a frame, or one that was damaged on the way"),
            Self::OtherVersion { theirs, ours } => write!(
                f,
                "the other side has version {theirs} of the protocol, and this side has version {ours}"
            ),
            Self::NoMessage => write!(f, "a frame of this version of the protocol that is no message of it"),
        }
    }
}

impl core::error::Error for FrameError {}

/// A message doesn't fit into a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TooLong;

impl fmt::Display for TooLong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the message has more than the {LONGEST_FRAME} bytes of a frame")
    }
}

impl core::error::Error for TooLong {}
