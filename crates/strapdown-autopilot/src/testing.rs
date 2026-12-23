//! Short names for the quantities that several unit tests need.

use strapdown::uom::si::f64::{Length, Time};
use strapdown::uom::si::{length, time};

pub(crate) fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

pub(crate) fn seconds(number: f64) -> Time {
    Time::new::<time::second>(number)
}
