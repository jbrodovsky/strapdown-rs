//! The table of sizes in the README.

use strapdown_msgs::{LONGEST_FRAME, Message};

use crate::line::frame;
use crate::samples::{LONGEST, USUAL};

/// How often each message of [`USUAL`] comes, in 1/s.
const RATES: [Option<u32>; 7] = [Some(1), None, None, None, None, Some(2), Some(5)];
/// How many bytes a serial line at 57,600 baud carries in a second: each has a start bit and a stop bit.
const BYTES_PER_SECOND: f64 = 5_760.0;

fn size(message: &Message) -> usize {
    frame(message).len()
}

#[test]
fn the_table_in_the_readme_is_right() {
    let readme = include_str!("../../README.md");
    let mut rows = Vec::new();
    for (((name, usual), (_, longest)), rate) in USUAL.iter().zip(&LONGEST).zip(RATES) {
        let (usual, longest) = (size(usual), size(longest));
        let (rate, share) = rate.map_or_else(
            || ("now and then".to_string(), String::new()),
            |rate| {
                let share = 100.0 * f64::from(rate) * f64::from(u32::try_from(usual).unwrap()) / BYTES_PER_SECOND;
                let often = if rate == 1 {
                    "once a second".to_string()
                } else {
                    format!("{rate} times a second")
                };
                (often, format!("{share:.1} %"))
            },
        );
        let row = format!("| {name} | {usual} | {longest} | {rate} | {share} |").replace("|  |", "| |");
        rows.push(row);
    }
    let table = rows.join("\n");
    assert!(readme.contains(&table), "{table}");
}

#[test]
fn every_message_fits_into_a_frame() {
    let longest = LONGEST.iter().map(|(_, message)| size(message)).max().unwrap();
    println!("{longest} bytes");
    assert!(longest <= LONGEST_FRAME);
}
