//! What the programs of the user guide share: the simulated world that they start from, and how they draw.
//!
//! The programs are in `examples/`. Each one prints its numbers, and draws the figures of its page with `--figure`:
//!
//! ```bash
//! cargo run --release -p strapdown-examples --example gnss_outage -- --figure
//! ```
//!
//! This crate is never published.

pub mod beacon;
pub mod figure;
pub mod hover;
pub mod quad_plane;
pub mod setup;

use std::error::Error;

/// What a program of the guide returns.
pub type ExampleResult<T = ()> = Result<T, Box<dyn Error>>;

/// Whether the program was asked to draw its figures.
pub fn wants_figure() -> bool {
    std::env::args().any(|argument| argument == "--figure")
}
