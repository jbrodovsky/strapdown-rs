//! What a vehicle can fly, against what a config asks for.

use std::ops::RangeInclusive;

use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::uom::si::{length, velocity};

use super::error::{FlightError, Section};
use super::vehicle::SimulatedVehicle;

/// How far outside a limit a speed may be and still count as within it, in m/s. A speed that is meant to be the limit
/// can come out higher or lower by a rounding error.
const ROUNDING: f64 = 1e-9;

/// Refuses the `speed_m_s` of `section` if the vehicle can't fly at this `speed` and `height` along any course in a
/// wind of `wind_speed`.
pub(super) fn check_speed<V: SimulatedVehicle>(
    control: &V::Control,
    section: &Section,
    speed: Velocity,
    height: Length,
    wind_speed: Velocity,
) -> Result<(), FlightError> {
    let possible = V::speeds(control, height, wind_speed).map_err(|fault| section.refuse(fault))?;
    if is_within(&possible, speed) {
        return Ok(());
    }
    let what_flies = if possible.is_empty() {
        "at no speed".to_owned()
    } else {
        format!(
            "at {:.2} to {:.2} m/s, and not at {:.2} m/s",
            meters_per_second(*possible.start()),
            meters_per_second(*possible.end()),
            meters_per_second(speed)
        )
    };
    Err(section.refuse(format!(
        "speed_m_s: at a height of {:.0} m, with the wind of {:.1} m/s counted as against it, the vehicle can fly \
         {what_flies}",
        height.get::<length::meter>(),
        meters_per_second(wind_speed)
    )))
}

/// Refuses the `height_m` of `section` if the vehicle can't climb or descend at this `climb_rate`, which is below zero
/// on the way down, while it flies at this `speed` and `height`.
pub(super) fn check_climb<V: SimulatedVehicle>(
    control: &V::Control,
    section: &Section,
    climb_rate: Velocity,
    speed: Velocity,
    height: Length,
) -> Result<(), FlightError> {
    let possible = V::climb_rates(control, speed, height).map_err(|fault| section.refuse(fault))?;
    if is_within(&possible, climb_rate) {
        return Ok(());
    }
    let (direction, most) = if climb_rate > Velocity::default() {
        ("up", *possible.end())
    } else {
        ("down", *possible.start())
    };
    Err(section.refuse(format!(
        "height_m: the leg goes {direction} at {:.2} m/s, and flying at {:.2} m/s, the vehicle can do {:.2} m/s",
        meters_per_second(climb_rate.abs()),
        meters_per_second(speed),
        meters_per_second(most.abs())
    )))
}

fn is_within(possible: &RangeInclusive<Velocity>, speed: Velocity) -> bool {
    let room = Velocity::new::<velocity::meter_per_second>(ROUNDING);
    (*possible.start() - room..=*possible.end() + room).contains(&speed)
}

fn meters_per_second(speed: Velocity) -> f64 {
    speed.get::<velocity::meter_per_second>()
}
