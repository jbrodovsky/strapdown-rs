//! Routes around fences and hills, as `strapdown_cli::plan` finds them.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

mod by_hand;
mod checker;
mod common;
mod errors;
mod flown;
mod missions;
mod random;
