//! Messages there and back, and what is no message.

use crc::{CRC_32_ISCSI, Crc};
use strapdown_msgs::message::{MissionItem, NumberedItem, Request};
use strapdown_msgs::{FrameError, LONGEST_FRAME, Message, Reader, ToVehicle, VERSION};

use crate::line::{frame, frame_with, read};
use crate::samples;

/// The README shows this one.
const HOLD: Message = Message::ToVehicle(ToVehicle::Request(Request::Hold));

#[test]
fn every_message_comes_back_as_it_was() {
    let mut reader = Reader::new();
    for message in samples::all() {
        let frame = frame(&message);
        let received: Vec<_> = frame.iter().filter_map(|byte| reader.push(*byte)).collect();
        assert_eq!(received, [Ok(message)]);
        // A zero marks a border, so there is none within a frame.
        let (first, within, last) = (frame[0], &frame[1..frame.len() - 1], frame[frame.len() - 1]);
        assert_eq!((first, last), (0, 0));
        assert!(!within.contains(&0), "{frame:?}");
    }
}

/// A number that isn't one compares as different from itself, so this looks at the bits.
#[test]
fn a_number_keeps_all_its_bits() {
    for sent in [
        f64::NAN,
        f64::NEG_INFINITY,
        -0.0,
        f64::MIN_POSITIVE,
        f64::MAX,
        0.1 + 0.2,
    ] {
        let message = Message::ToVehicle(ToVehicle::MissionItem(NumberedItem {
            mission: 0,
            count: 1,
            number: 1,
            item: MissionItem::TakeOff { height_m: sent },
        }));
        let [
            Ok(Message::ToVehicle(ToVehicle::MissionItem(NumberedItem {
                item: MissionItem::TakeOff { height_m },
                ..
            }))),
        ] = read(&frame(&message))[..]
        else {
            panic!("{sent}")
        };
        assert_eq!(height_m.to_bits(), sent.to_bits());
    }
}

/// What the bytes mean must not change without a new version. If this fails because you changed a message, count up
/// [`VERSION`], and put the new number here.
#[test]
fn the_layout_is_that_of_this_version() {
    let all: Vec<u8> = samples::all().iter().flat_map(frame).collect();
    let checksum = Crc::<u32>::new(&CRC_32_ISCSI).checksum(&all);
    assert_eq!((VERSION, checksum), (1, 0xf5cc_b3f5), "{checksum:#010x}");
}

#[test]
fn a_frame_is_what_the_readme_says() {
    // Version 1, to the vehicle, a request, to hold.
    assert_eq!(frame(&HOLD), frame_with(&[1, 0, 1, 2]));
    let readme = include_str!("../../README.md");
    let bytes: Vec<String> = frame(&HOLD).iter().map(|byte| format!("{byte:02x}")).collect();
    assert!(readme.contains(&bytes.join(" ")), "{}", bytes.join(" "));
}

#[test]
fn another_version_is_refused_and_named() {
    let later = frame_with(&[7, 0, 1, 2]);
    let refused = FrameError::OtherVersion {
        theirs: 7,
        ours: VERSION,
    };
    assert_eq!(read(&later), [Err(refused)]);
    assert_eq!(
        refused.to_string(),
        "the other side has version 7 of the protocol, and this side has version 1"
    );
    // Even if it says something that this version would understand, or nothing at all.
    assert_eq!(read(&frame_with(&[7])), [Err(refused)]);
    assert_eq!(read(&frame_with(&[0, 0, 0])).len(), 1);
}

#[test]
fn a_frame_that_is_whole_but_no_message_is_refused() {
    let no_messages: [&[u8]; 7] = [
        &[],
        &[VERSION],
        &[VERSION, 0],
        // There is no third way to go, no fourth message to the vehicle and no seventh request.
        &[VERSION, 2, 0],
        &[VERSION, 0, 3],
        &[VERSION, 0, 1, 6],
        // More follows after the message.
        &[VERSION, 0, 1, 2, 0],
    ];
    for content in no_messages {
        assert_eq!(read(&frame_with(content)), [Err(FrameError::NoMessage)], "{content:?}");
    }
    assert_eq!(read(&frame_with(&[VERSION, 0, 1, 2])), [Ok(HOLD)]);
}

#[test]
fn bytes_without_a_border_are_forgotten() {
    for length in [1, LONGEST_FRAME - 1, LONGEST_FRAME, LONGEST_FRAME + 1, 100_000] {
        let rubbish = vec![0x55; length];
        let received = read(&[rubbish, frame(&HOLD)].concat());
        assert_eq!(received, [Err(FrameError::Damaged), Ok(HOLD)], "{length}");
    }
}
