//! Flights in the simulator, as `strapdown fly` makes them.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

mod by_hand;
mod common;
mod examples;
mod limits;
mod output;
mod refusals;
mod replays;
mod settings;
