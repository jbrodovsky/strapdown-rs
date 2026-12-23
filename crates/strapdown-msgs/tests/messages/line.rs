//! A line in memory.

use crc::{CRC_32_ISCSI, Crc};
use strapdown_msgs::{FrameError, LONGEST_FRAME, Message, Reader, write};

/// The bytes of `message` on the line.
pub(crate) fn frame(message: &Message) -> Vec<u8> {
    write(message, &mut [0; LONGEST_FRAME]).unwrap().to_vec()
}

/// A frame with any content and the right checksum, made without the crate.
pub(crate) fn frame_with(content: &[u8]) -> Vec<u8> {
    let checksum = Crc::<u32>::new(&CRC_32_ISCSI).checksum(content);
    let checked = [content, &checksum.to_le_bytes()].concat();
    let mut without_zeros = vec![0; cobs::max_encoding_length(checked.len())];
    let length = cobs::encode(&checked, &mut without_zeros);
    [&[0], &without_zeros[..length], &[0]].concat()
}

/// What [`frame_with`] made a frame of.
pub(crate) fn content(frame: &[u8]) -> Vec<u8> {
    let [0, without_zeros @ .., 0] = frame else {
        panic!("{frame:?}");
    };
    let mut checked = vec![0; frame.len()];
    let length = cobs::decode(without_zeros, &mut checked).unwrap();
    let (content, _checksum) = checked[..length].split_last_chunk::<4>().unwrap();
    content.to_vec()
}

/// All that a new reader makes of `bytes`.
pub(crate) fn read(bytes: &[u8]) -> Vec<Result<Message, FrameError>> {
    let mut reader = Reader::new();
    bytes.iter().filter_map(|byte| reader.push(*byte)).collect()
}

/// The messages among that.
pub(crate) fn messages(bytes: &[u8]) -> Vec<Message> {
    read(bytes).into_iter().filter_map(Result::ok).collect()
}
