//! The standard autopilot, flying simulated vehicles on the state that it estimates.
//!
//! Each flight starts in the air, and the estimate is wrong by one standard deviation in everything. How well it goes
//! is measured on the true state, from the first moment on. Only `on_the_ground.rs` has a commander, and begins at
//! rest.
//!
//! How often each part runs, and what goes on when one fails, is tested in `src/autopilot.rs`.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

mod airship;
mod combinations;
mod failures;
mod fixed_wing;
mod flight;
mod multirotor;
mod on_the_ground;
mod own_estimators;
mod own_vehicle;
mod sensing;
