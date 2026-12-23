//! The turn: from a course and how fast it turns to a bank.
//!
//! An aircraft turns by leaning its lift to the side. In a coordinated turn, in which the air comes from straight
//! ahead, the bank sets how fast the heading turns:
//!
//! ```text
//! heading rate = gravity * tan(bank) / airspeed
//! ```
//!
//! What has to turn is the course over the ground. In wind, the nose points beside it, and only the part of the lift
//! that is square to the course turns it:
//!
//! ```text
//! course rate = gravity * tan(bank) * cos(course - heading) / ground speed
//! ```
//!
//! Both are in chapter 5 of Beard and McLain, *Small Unmanned Aircraft*.

use orientate::vehicle::wrap_angle;

use super::{Airflow, CourseSpeedHeight, FixedWingResponse, GRAVITY};
use crate::FlightState;

/// The least that `cos(course - heading)` counts as. The nose is 60 degrees beside the course only if the wind has
/// almost the airspeed. Beyond that, a bank turns the course less and less, and then the other way.
const LEAST_ACROSS: f64 = 0.5;

/// The largest bank without a reading of the airspeed, in degrees. The wing then carries 1.15 times the weight, which
/// it can do from 1.07 times the stall speed on.
const MOST_BANK_WITHOUT_READING: f64 = 30.0;

/// The control of a fixed-wing's course.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct TurnControl {
    /// The dynamic pressure at the stall speed, in Pa.
    stall_pressure: f64,
    /// In s.
    course_time: f64,
}

impl TurnControl {
    pub(super) const fn new(stall_pressure: f64, response: &FixedWingResponse) -> Self {
        Self {
            stall_pressure,
            course_time: response.course_time.value,
        }
    }

    /// The bank with which the course turns as `command` says, in rad, positive to the right.
    ///
    /// The course turns at the rate of the command, and faster or slower by as much as it is off.
    pub(super) fn bank(&self, command: &CourseSpeedHeight, now: &FlightState, air: &Airflow) -> f64 {
        let [north, east, _] = (*now.velocity.si()).into();
        let (course, ground_speed) = (libm::atan2(east, north), libm::hypot(north, east));
        let course_rate = command.course_rate.value + wrap_angle(command.course.value - course) / self.course_time;
        let heading = now.attitude.roll_pitch_heading().heading.value;
        let across = libm::cos(course - heading).max(LEAST_ACROSS);
        let most = self.most_bank(air);
        libm::atan(ground_speed * course_rate / (GRAVITY * across)).clamp(-most, most)
    }

    /// The largest bank in which the wing can carry the aircraft, in rad. Below the stall speed, that is none.
    ///
    /// In a bank, the wing carries the weight `1 / cos(bank)` times. It can carry it as often as the dynamic pressure
    /// is higher than at the stall speed.
    pub(super) fn most_bank(&self, air: &Airflow) -> f64 {
        let most = libm::acos((self.stall_pressure / air.dynamic_pressure).min(1.0));
        if air.is_measured {
            most
        } else {
            most.min(MOST_BANK_WITHOUT_READING.to_radians())
        }
    }
}

/// How fast the heading turns in a coordinated turn with this `bank` in rad, in rad/s.
pub(super) fn heading_rate(bank: f64, air: &Airflow) -> f64 {
    GRAVITY * libm::tan(bank) / air.airspeed
}
