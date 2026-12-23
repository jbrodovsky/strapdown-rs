//! A commander with parts that only pretend: which manoeuvre comes when, and what is refused.
//!
//! Its alignment is the real one. The vehicle never moves, whatever it is told.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

mod arming;
mod bench;
mod failsafes;
mod flights;
mod listener;
mod requests;
mod rules;
mod stand_in;
