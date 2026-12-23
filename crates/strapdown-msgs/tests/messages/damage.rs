//! Lost, damaged and invented bytes.

use rand_chacha::ChaCha12Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use strapdown_msgs::message::Request;
use strapdown_msgs::{FrameError, Message, ToVehicle, Upload, VERSION};

use crate::line::{frame, frame_with, messages, read};
use crate::samples;

/// What comes after the damage.
const NEXT: Message = Message::ToVehicle(ToVehicle::Request(Request::Return));

/// That an error was found, and that `NEXT` is the only message.
fn assert_noticed(received: &[Result<Message, FrameError>], what: impl Fn() -> String) {
    let (last, before) = received.split_last().unwrap();
    assert_eq!(*last, Ok(NEXT), "{}", what());
    assert!(!before.is_empty(), "{}", what());
    let only_errors = before.iter().all(|received| *received == Err(FrameError::Damaged));
    assert!(only_errors, "{}: {before:?}", what());
}

#[test]
fn each_flipped_bit_is_noticed_and_the_next_frame_gets_through() {
    let mut flipped = 0;
    for message in samples::all() {
        let bytes = [frame(&message), frame(&NEXT)].concat();
        for bit in 0..8 * frame(&message).len() {
            let mut damaged = bytes.clone();
            damaged[bit / 8] ^= 1 << (bit % 8);
            assert_noticed(&read(&damaged), || format!("bit {bit} of {message:?}"));
            flipped += 1;
        }
    }
    println!("{flipped} bits");
}

#[test]
fn a_lost_or_an_invented_byte_is_noticed() {
    for (_, message) in samples::USUAL {
        let bytes = [frame(&message), frame(&NEXT)].concat();
        // Without the first or the last one, there still is a zero, so nothing is lost.
        for index in 1..frame(&message).len() - 1 {
            let mut shorter = bytes.clone();
            shorter.remove(index);
            assert_noticed(&read(&shorter), || format!("byte {index} of {message:?}"));
            for invented in [0, 1, 0xff] {
                let mut longer = bytes.clone();
                longer.insert(index, invented);
                let received = read(&longer);
                // A zero beside the border is one more border.
                if invented == 0 && index == 1 {
                    assert_eq!(received, [Ok(message), Ok(NEXT)]);
                } else {
                    assert_noticed(&received, || format!("{invented} before byte {index} of {message:?}"));
                }
            }
        }
    }
}

/// The reader begins in the middle of a frame, or the sender stops there and begins again.
#[test]
fn a_part_of_a_frame_does_no_harm() {
    for message in samples::all() {
        let whole = frame(&message);
        for cut in 2..whole.len() - 1 {
            for part in [&whole[..cut], &whole[cut..]] {
                let received = read(&[part, &frame(&NEXT)].concat());
                assert_noticed(&received, || format!("{message:?} cut at {cut}"));
            }
        }
    }
}

#[test]
fn frames_may_come_twice_in_any_order_and_with_rubbish_in_between() {
    let mut random = ChaCha12Rng::seed_from_u64(1);
    let samples = samples::all();
    let mut sent = Vec::new();
    let mut bytes = Vec::new();
    for _ in 0..2_000 {
        let message = samples[usize::try_from(random.next_u32()).unwrap() % samples.len()];
        for _ in 0..=random.next_u32() % 2 {
            sent.push(message);
            bytes.extend(frame(&message));
        }
        let mut rubbish = vec![0; usize::try_from(random.next_u32() % 20).unwrap()];
        random.fill_bytes(&mut rubbish);
        bytes.extend(rubbish);
    }
    assert_eq!(messages(&bytes), sent);
}

/// About one in 65,000 random bytes ends a frame that COBS can read, and one in 4e9 of those has the right checksum.
#[test]
fn a_million_random_bytes_are_no_message() {
    let mut random = ChaCha12Rng::seed_from_u64(2);
    let mut bytes = vec![0; 1_000_000];
    random.fill_bytes(&mut bytes);
    let received = read(&bytes);
    assert!(received.len() > 3_000, "{}", received.len());
    assert!(received.iter().all(|received| *received == Err(FrameError::Damaged)));
}

/// These have the right checksum and the right version, so the message itself is read. This looks for a panic, also in
/// what a vehicle does with a mission.
#[test]
fn random_content_with_the_right_checksum_does_no_harm() {
    let mut random = ChaCha12Rng::seed_from_u64(3);
    let mut upload = Upload::new();
    let mut understood = 0;
    for _ in 0..200_000 {
        let mut content = vec![0; usize::try_from(1 + random.next_u32() % 40).unwrap()];
        random.fill_bytes(&mut content);
        content[0] = VERSION;
        // The higher bits are most often wrong for a small number, so there are fewer of them.
        let mask = [0xff, 0x0f, 0x03][usize::try_from(random.next_u32() % 3).unwrap()];
        content[1..].iter_mut().take(4).for_each(|byte| *byte &= mask);
        for message in messages(&frame_with(&content)) {
            understood += 1;
            assert_eq!(messages(&frame(&message)).len(), 1);
            if let Message::ToVehicle(ToVehicle::MissionItem(item)) = message {
                let _ = upload.add(&item);
            }
        }
    }
    println!("{understood} messages");
    assert!(understood > 1_000, "{understood}");
}
