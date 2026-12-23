//! The standard autopilot, flying simulated vehicles on the state that it estimates.
//!
//! Each flight starts in the air, and the estimate is wrong by one standard deviation in everything. How well it goes
//! is measured on the true state, from the first moment on. The flights of `consistency` start with random errors, and
//! show whether the filter knows how wrong it is. Only `on_the_ground`, `multirotor_mission` and
//! `fixed_wing_mission` have a commander, and begin at rest. The last two fly whole missions, to the ground again.
//!
//! How often each part runs, and what goes on when one fails, is tested in `src/autopilot.rs`.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

mod airship;
mod combinations;
mod consistency;
mod failures;
mod fixed_wing;
mod fixed_wing_failsafes;
mod fixed_wing_mission;
mod flight;
mod gaps;
mod multirotor;
mod multirotor_mission;
mod on_the_ground;
mod own_estimators;
mod own_vehicle;
mod sensing;
mod sortie;
