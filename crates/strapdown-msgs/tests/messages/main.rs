//! What goes over the line, and what becomes of it when bytes are lost or damaged.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

mod conversions;
mod damage;
mod frames;
mod line;
mod samples;
mod sizes;
mod uploads;
