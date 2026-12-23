//! Messages between the two computers of a vehicle: a microcontroller that flies it, and a Linux computer that plans.
//!
//! **Linux asks, and the vehicle decides.** Linux can send a mission and [requests](message::Request). It can't send an
//! actuator setting, and there is nothing that it could send, or stop sending, that makes the vehicle do more than its
//! own [`Commander`](strapdown_autopilot::Commander) allows.
//!
//! - [`message`] has every message. A change in `strapdown` or `strapdown-autopilot` doesn't change them.
//! - [`frame`] turns one into bytes with a version and a checksum, and finds it again in what comes over the line.
//! - [`upload`](mod@upload) brings a mission over, item by item.
//! - [`vehicle_end`] gives all that to a commander, and has the answers.
//!
//! In 2.0, both sides run in one desktop program, and every message still goes through its bytes.
//!
//! # Examples
//!
//! Linux asks the vehicle to hold, and the vehicle answers:
//!
//! ```
//! use strapdown::Micros;
//! use strapdown_autopilot::{Mission, Refusal, Request};
//! use strapdown_msgs::vehicle_end::Decides;
//! use strapdown_msgs::{LONGEST_FRAME, Message, ToVehicle, VehicleEnd, message, write};
//!
//! /// Stands on the ground. A real vehicle has a `Commander` in this place.
//! struct Parked;
//!
//! impl Decides for Parked {
//!     fn request(&mut self, _: Request) -> Result<(), Refusal> {
//!         Err(Refusal::Disarmed)
//!     }
//!
//!     fn load(&mut self, _: Mission) -> Result<(), Refusal> {
//!         Ok(())
//!     }
//! }
//!
//! let mut buffer = [0; LONGEST_FRAME];
//! let line = write(&Message::ToVehicle(ToVehicle::Request(message::Request::Hold)), &mut buffer)?;
//!
//! let mut vehicle = VehicleEnd::new();
//! for byte in line {
//!     if let Some(answer) = vehicle.receive(*byte, Micros(0), &mut Parked)? {
//!         // `write` sends it back.
//!         println!("{answer:?}");
//!     }
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
#![no_std]

#[cfg(test)]
extern crate std;

mod convert;
mod display;
pub mod frame;
pub mod message;
pub mod upload;
pub mod vehicle_end;

pub use frame::{FrameError, LONGEST_FRAME, Reader, TooLong, VERSION, write};
pub use message::{FromVehicle, Message, ToVehicle};
pub use strapdown_autopilot;
pub use upload::{Upload, mission_checksum, upload};
pub use vehicle_end::VehicleEnd;
