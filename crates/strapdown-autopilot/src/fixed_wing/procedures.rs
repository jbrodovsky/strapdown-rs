//! The numbers that decide how a fixed-wing flies its manoeuvres. [`aerosonde::procedures`](crate::aerosonde::procedures)
//! has those of an aircraft, with the reasons.

use strapdown::uom::si::f64::{Angle, Length, Time, Velocity};
use strapdown::uom::si::{angle, length};

use super::FixedWing;
use crate::ControlFault;

/// How a [`FixedWingPilot`](super::FixedWingPilot) takes off, circles and lands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedWingProcedures {
    /// The true airspeed of all manoeuvres but the end of a landing.
    pub airspeed: Velocity,
    /// Once the aircraft is this fast along its nose, it has been launched, and its motor starts.
    ///
    /// A bump on the launcher is short, so it can't bring the aircraft up to such a speed. Choose one that is faster
    /// than somebody runs with the aircraft in their hands, and at which the propeller can't hit the launcher any more.
    pub launch_speed: Velocity,
    /// Below this height above the ground, the aircraft keeps its wings level and climbs straight ahead. No circle is
    /// lower than this above the start.
    ///
    /// Three times this height above the start is also enough, even if a range finder says that the ground is closer. **So a
    /// hill that rises more than twice this height above the start has to be kept out of the way.**
    pub turning_height: Length,
    /// The radius of the aircraft's own circles: for a hold, for a climb on the spot, and before a landing.
    pub circle_radius: Length,
    /// How many times the least radius a loiter of a mission must have at least. A tighter one is refused before the
    /// flight.
    ///
    /// The least radius is that of [`max_course_rate`](crate::Vehicle::max_course_rate), in still air. On a circle that
    /// tight, wind from behind and gusts carry the aircraft off.
    pub room_to_circle: f64,
    /// The time of a loiter begins when the aircraft is this close to the circle, and flies
    /// [along it](Self::along_the_circle). The way there isn't counted.
    pub on_the_circle: Length,
    /// An aircraft whose course over the ground is this close to that of the circle flies along it.
    pub along_the_circle: Angle,
    /// How the aircraft lands.
    pub landing: LandingProcedure,
}

/// How a fixed-wing lands. The [`landing`](super::landing) module has a drawing of the way down.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LandingProcedure {
    /// If the wind is weaker, the aircraft lands in the direction in which its nose pointed when it was armed.
    pub least_wind: Velocity,

    /// The height of the circle above the place. The slope begins there.
    pub circle_height: Length,
    /// The aircraft leaves the circle when its course is at most this far from that of the slope. It needs that long to
    /// level its wings.
    pub roll_out: Angle,
    /// How far the aircraft may be beside the circle, and above or below it, when it leaves it.
    pub line_up_error: Length,

    /// How far it is over the ground from the start of the slope to where it meets the ground.
    pub slope_length: Length,
    /// The true airspeed on the slope.
    pub airspeed: Velocity,
    /// How much longer the flare makes the way. The slope meets the ground this far before the place.
    pub float: Length,

    /// How fast the aircraft should sink when it touches down.
    pub touchdown_sink_rate: Velocity,
    /// In the flare, the aircraft sinks at the touchdown sink rate and its height divided by this time.
    pub flare_time: Time,
    /// The flare begins at this height at the latest, even if the aircraft sinks slowly enough. The motor is off from
    /// then on.
    pub latest_flare: Length,

    /// How long the aircraft must have stopped sinking to be on the ground, and must have stood still to be at the end.
    pub settling_time: Time,
    /// A slower aircraft stands still.
    pub standstill_speed: Velocity,
    /// An aircraft that has touched the ground for this long stands still, whatever its navigation says. Without GNSS,
    /// that may show a speed that isn't there.
    pub longest_slide: Time,
}

impl LandingProcedure {
    /// How fast the aircraft sinks in a flare at this height above the ground.
    pub(super) fn sink_rate_at(&self, height: Length) -> Velocity {
        self.touchdown_sink_rate + height.max(Length::default()) / self.flare_time
    }
}

impl FixedWingProcedures {
    /// How far a landing takes the aircraft from its place, in any wind. The ground has to be level within this distance,
    /// and nothing may stand there.
    ///
    /// It is the far side of the circle that leads onto the slope.
    pub fn landing_area(&self) -> Length {
        let slope = self.landing.slope_length + self.landing.float;
        let to_the_center = libm::hypot(slope.value, self.circle_radius.value);
        Length::new::<length::meter>(to_the_center) + self.circle_radius
    }

    /// Refuses numbers with which `aircraft` can't fly at all. Whether it has the room for a manoeuvre depends on how
    /// high up that is, so this is checked before each flight.
    pub(super) fn check(&self, aircraft: &FixedWing) -> Result<(), ControlFault> {
        let landing = &self.landing;
        let more_than_zero = [
            (self.airspeed.value, "airspeed isn't more than zero"),
            (self.launch_speed.value, "launch_speed isn't more than zero"),
            (self.turning_height.value, "turning_height isn't more than zero"),
            (self.circle_radius.value, "circle_radius isn't more than zero"),
            (self.room_to_circle, "room_to_circle isn't more than zero"),
            (self.on_the_circle.value, "on_the_circle isn't more than zero"),
            (self.along_the_circle.value, "along_the_circle isn't more than zero"),
            (
                landing.circle_height.value,
                "landing.circle_height isn't more than zero",
            ),
            (landing.roll_out.value, "landing.roll_out isn't more than zero"),
            (
                landing.line_up_error.value,
                "landing.line_up_error isn't more than zero",
            ),
            (landing.slope_length.value, "landing.slope_length isn't more than zero"),
            (landing.airspeed.value, "landing.airspeed isn't more than zero"),
            (
                landing.touchdown_sink_rate.value,
                "landing.touchdown_sink_rate isn't more than zero",
            ),
            (landing.flare_time.value, "landing.flare_time isn't more than zero"),
            (landing.latest_flare.value, "landing.latest_flare isn't more than zero"),
            (
                landing.settling_time.value,
                "landing.settling_time isn't more than zero",
            ),
            (
                landing.standstill_speed.value,
                "landing.standstill_speed isn't more than zero",
            ),
            (
                landing.longest_slide.value,
                "landing.longest_slide isn't more than zero",
            ),
        ];
        let zero_or_more = [
            (landing.least_wind.value, "landing.least_wind isn't zero or more"),
            (landing.float.value, "landing.float isn't zero or more"),
        ];
        let least = aircraft.min_airspeed(Length::default())?;
        let rules = [
            (self.room_to_circle >= 1.0, "room_to_circle is less than 1"),
            (
                self.airspeed >= least,
                "airspeed is less than 1.2 times the stall speed",
            ),
            (
                landing.airspeed >= least,
                "landing.airspeed is less than 1.2 times the stall speed",
            ),
            (
                landing.roll_out <= Angle::new::<angle::degree>(90.0),
                "landing.roll_out is more than 90 degrees",
            ),
            (
                landing.circle_height > self.turning_height,
                "landing.circle_height is below turning_height",
            ),
        ];

        let numbers = more_than_zero
            .iter()
            .map(|&(number, name)| (number > 0.0 && number.is_finite(), name));
        let numbers_or_zero = zero_or_more
            .iter()
            .map(|&(number, name)| (number >= 0.0 && number.is_finite(), name));
        let mut all = numbers.chain(numbers_or_zero).chain(rules);
        let wrong = all.find(|(is_right, _)| !is_right);
        wrong.map_or(Ok(()), |(_, what)| Err(ControlFault::Setting(what)))
    }
}
