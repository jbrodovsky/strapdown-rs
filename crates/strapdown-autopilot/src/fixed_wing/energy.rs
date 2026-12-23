//! Energy control: from a height and an airspeed to a pitch and a thrust.
//!
//! The propeller's pull beyond the drag makes an aircraft climb, or fly faster, or some of both. As a power over the
//! weight, which is in m/s:
//!
//! ```text
//! (thrust - drag) * airspeed / weight  =  climb rate + airspeed * acceleration / gravity
//! ```
//!
//! So the thrust sets both together, and the pitch only sets how they share the power. Others call this a total energy
//! control system, or TECS. It is from A. A. Lambregts, *Vertical Flight Path and Speed Control Autopilot Design Using
//! Total Energy Principles*, AIAA paper 83-2239, 1983. All powers in this file are over the weight. The steps, in the
//! order of the file:
//!
//! 1. **Learn** what the numbers of the aircraft get wrong, from what came of the last call.
//! 2. **Ask** for the climb rate that makes up the height, and for the power that brings the airspeed to the wanted
//!    one.
//! 3. **Share** the power that the motor has: the airspeed comes first, and the climb gets what is left.
//! 4. **The climb is the pitch, and the sum of both is the thrust.** When a climb ends, the nose needs a moment to come
//!    down. Until then the aircraft climbs on, and gets the power for that. If the last call didn't get the climb that it
//!    asked for, as in rising air, the nose goes farther at once.
//!
//! # The propeller
//!
//! A propeller pulls less the faster it flies. The first edition of Beard and McLain's *Small Unmanned Aircraft* has
//! this form for it in chapter 4:
//!
//! ```text
//! pull = static thrust * throttle^2 - number * airspeed^2
//! ```
//!
//! Both parts fall with the density of the air. The second one grows with the dynamic pressure, as the drag does. So it
//! counts as drag here, and the thrust is the first part alone.

use regulate::pid::{Gains, Pid};
use regulate::{ControlError, Controller, OutputLimits};

use super::{Airflow, CourseSpeedHeight, FixedWingProperties, FixedWingResponse, GRAVITY, LEAST_AIRSPEED, Line};
use super::{LevelFlight, SEA_LEVEL_DENSITY, airspeed_at, pressure_at, sea_level_pressure};
use crate::FlightState;

/// The steepest path that is asked for, up or down, as the climb rate over the airspeed: 30 degrees. The motor's power
/// sets a lower limit in normal flight.
const STEEPEST: f64 = 0.5;

/// The part of the full thrust that a flight may count on. The rest is for gusts, and for holding the airspeed.
const THRUST_TO_COUNT_ON: f64 = 0.95;

/// The part of the drag that a descent may count on. With the throttle closed, the propeller of an Aerosonde brakes 8 N
/// less than the form above says, which is up to a fifth of the drag.
const DRAG_TO_COUNT_ON: f64 = 0.8;

/// The most drag that is learned, as a part of the static thrust: 16.5 N for an Aerosonde. Gliding with the throttle
/// closed takes half of it, since the propeller brakes 8 N less then than the form above says.
const MOST_LEARNED_DRAG: f64 = 0.25;

/// The most pitch that is learned, in degrees.
const MOST_LEARNED_PITCH: f64 = 5.0;

/// How much more climb a flare asks for, for each m/s that is missing. It has 2 s to get the sink rate right.
///
/// With 2, one landing in three was harder than 1.5 m/s in moderate gusts. With 6, the nose began to swing.
const FLARE_GAIN: f64 = 4.0;

/// For how long an error must last in a flare until its integral counts as much as the error itself, in s.
///
/// The aircraft gets slower all the time, so it needs ever more pitch. Without the integral, four times as many
/// landings were too hard.
const FLARE_INTEGRAL_TIME: f64 = 1.0;

/// The energy control of a fixed-wing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct EnergyControl {
    /// In N.
    weight: f64,
    /// In s.
    height_time: f64,
    /// In s.
    airspeed_time: f64,
    climb_gain: f64,
    /// The dynamic pressure at the least airspeed that is flown, in Pa.
    least_pressure: f64,
    /// The thrust with full throttle at sea level, in N.
    static_thrust: f64,
    /// The drag in level flight in N, with that of the propeller, for each dynamic pressure in Pa.
    drag: Line,
    /// The angle of attack in rad, for each load over dynamic pressure in 1/Pa.
    angle_of_attack: Line,
    /// In N, on top of `drag`. It only integrates.
    learned_drag: Pid<f64>,
    /// In rad, on top of the pitch that the other numbers give. It only integrates.
    learned_pitch: Pid<f64>,
    /// How much more climb a flare asks for, in m/s, on top of the wanted one.
    flare: Pid<f64>,
    asked: Option<Asked>,
}

/// What one call asked for, and how the air came at the aircraft then. The next call compares it with what came of it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Asked {
    /// For climbing and for getting faster together, in m/s.
    power: f64,
    /// In m/s.
    climb: f64,
    air: Airflow,
}

impl EnergyControl {
    pub(super) fn new(properties: &FixedWingProperties, response: &FixedWingResponse) -> Result<Self, ControlError> {
        let static_thrust = properties.static_thrust.value;
        // In level flight, the thrust is just as large as the drag.
        let drag = |flight: &LevelFlight| {
            [
                sea_level_pressure(flight.airspeed),
                static_thrust * flight.throttle * flight.throttle,
            ]
        };
        // In level flight, the nose is above the path by the angle of attack, and the wing carries the weight once.
        let angle_of_attack = |flight: &LevelFlight| [1.0 / sea_level_pressure(flight.airspeed), flight.pitch.value];
        let (cruise, fast) = (&properties.cruise, &properties.fast);
        let learn = Gains::parallel(0.0, 1.0 / response.learning_time.value, 0.0)?;
        let flare = Gains::parallel(FLARE_GAIN, FLARE_GAIN / FLARE_INTEGRAL_TIME, 0.0)?;
        Ok(Self {
            weight: properties.mass.value * GRAVITY,
            height_time: response.height_time.value,
            airspeed_time: response.airspeed_time.value,
            climb_gain: response.climb_gain,
            least_pressure: LEAST_AIRSPEED * LEAST_AIRSPEED * sea_level_pressure(properties.stall_speed),
            static_thrust,
            drag: Line::through(drag(cruise), drag(fast)),
            angle_of_attack: Line::through(angle_of_attack(cruise), angle_of_attack(fast)),
            learned_drag: Pid::new(learn, OutputLimits::symmetric(MOST_LEARNED_DRAG * static_thrust)?),
            learned_pitch: Pid::new(learn, OutputLimits::symmetric(MOST_LEARNED_PITCH.to_radians())?),
            flare: Pid::new(flare, OutputLimits::symmetric(STEEPEST * properties.stall_speed.value)?),
            asked: None,
        })
    }

    /// The pitch in rad and the throttle of level flight at sea level with this `dynamic_pressure` in Pa.
    pub(super) fn level_flight(&self, dynamic_pressure: f64) -> (f64, f64) {
        let throttle = libm::sqrt(self.drag.at(dynamic_pressure) / self.static_thrust);
        (self.angle_of_attack.at(1.0 / dynamic_pressure), throttle.min(1.0))
    }

    /// The least airspeed that is flown in air of this `density`, in m/s and kg/m^3.
    pub(super) fn least_airspeed(&self, density: f64) -> f64 {
        airspeed_at(self.least_pressure, density)
    }

    /// The highest airspeed at which the motor can still hold the height, in the same units.
    pub(super) fn highest_airspeed(&self, density: f64) -> f64 {
        let spare = THRUST_TO_COUNT_ON * self.full_thrust(density) - self.drag.at_zero;
        if spare <= 0.0 {
            return 0.0;
        }
        // The drag grows with the airspeed. Properties in which it doesn't have no highest airspeed.
        let dynamic_pressure = spare / self.drag.slope.max(0.0);
        airspeed_at(dynamic_pressure, density)
    }

    /// The dynamic pressure in the fastest flight that the control could get into in air of this `density`, in Pa: down
    /// the steepest path that it asks for, with full throttle. There, the drag is the thrust and the pull of the weight
    /// together.
    pub(super) fn pressure_in_the_fastest_dive(&self, density: f64) -> f64 {
        // Properties in which the drag doesn't grow with the airspeed have no fastest dive.
        if self.drag.slope <= 0.0 {
            return f64::INFINITY;
        }
        let pull = self.full_thrust(density) + STEEPEST * self.weight;
        (pull - self.drag.at_zero) / self.drag.slope
    }

    /// The fastest steady climb at this `airspeed`, in the same units. It is below zero if the motor can't hold the
    /// height.
    pub(super) fn highest_climb_rate(&self, airspeed: f64, density: f64) -> f64 {
        let spare = THRUST_TO_COUNT_ON * self.full_thrust(density) - self.drag_at(airspeed, density);
        airspeed * (spare / self.weight).min(STEEPEST)
    }

    /// The fastest steady descent at this `airspeed`, in the same units and more than zero.
    pub(super) fn highest_descent_rate(&self, airspeed: f64, density: f64) -> f64 {
        let brake = DRAG_TO_COUNT_ON * self.drag_at(airspeed, density);
        airspeed * (brake / self.weight).min(STEEPEST)
    }

    /// The drag in level flight at this `airspeed`, in N.
    fn drag_at(&self, airspeed: f64, density: f64) -> f64 {
        self.drag.at(pressure_at(airspeed, density))
    }

    /// The pitch in rad and the thrust in N with which the aircraft gets to the height and the airspeed of `command`,
    /// while it turns with this `bank` in rad and the motor gives up to `most_thrust` in N.
    pub(super) fn pitch_and_thrust(
        &mut self,
        command: &CourseSpeedHeight,
        now: &FlightState,
        air: &Airflow,
        bank: f64,
        most_thrust: f64,
        elapsed: f64,
    ) -> Result<(f64, f64), ControlError> {
        self.flare.reset();
        let present_climb = -now.velocity.si().z;
        let missing_climb = self.asked.map_or(0.0, |asked| asked.climb - present_climb);
        let (learned_drag, learned_pitch) = self.learn(present_climb, air, elapsed)?;
        let drag = self.drag.at(air.dynamic_pressure) + learned_drag;
        let thrust_per_power = self.weight / air.airspeed;
        let [least, most] = [0.0, most_thrust].map(|thrust| (thrust - drag) / thrust_per_power);

        let wanted_climb = command.climb_rate.value + (command.height - now.height).value / self.height_time;
        let for_airspeed = self.power_for_airspeed(command, air);
        let climb = self.share_for_climb(wanted_climb, for_airspeed, [least, most], air);
        // While the nose still comes down from a climb, the climb that is left takes its power too.
        let power = (climb.max(present_climb) + for_airspeed).max(least).min(most);
        self.asked = Some(Asked {
            power,
            climb,
            air: *air,
        });

        let thrust = drag + thrust_per_power * power;
        // The nose is above the path by the angle of attack. In a bank, only a part of that angle is upward.
        let load = 1.0 / libm::cos(bank);
        let nose_above_path = self.angle_of_attack.at(load / air.dynamic_pressure) * libm::cos(bank);
        // Without a reading, nobody would notice that the nose is too high for the motor.
        let gain = if air.is_measured { self.climb_gain } else { 0.0 };
        let climb_to_ask = climb + gain * missing_climb;
        Ok((path_angle(climb_to_ask, air) + nose_above_path + learned_pitch, thrust))
    }

    /// The pitch in rad with which the aircraft climbs at `climb` in m/s in straight flight, or sinks if that is below
    /// zero, whatever this does to its airspeed.
    ///
    /// This is for the last moments of a landing. It follows the climb rate much more closely than
    /// [`pitch_and_thrust`](Self::pitch_and_thrust), and there is no thrust to share.
    pub(super) fn flare_pitch(
        &mut self,
        climb: f64,
        now: &FlightState,
        air: &Airflow,
        elapsed: f64,
    ) -> Result<f64, ControlError> {
        // What comes of a flare says nothing about the numbers of the aircraft, so it teaches nothing.
        self.asked = None;
        let present_climb = -now.velocity.si().z;
        let (_, learned_pitch) = self.learn(present_climb, air, elapsed)?;
        let climb_to_ask = climb + self.flare.update(&climb, &present_climb, elapsed)?;
        let nose_above_path = self.angle_of_attack.at(1.0 / air.dynamic_pressure);
        Ok(path_angle(climb_to_ask, air) + nose_above_path + learned_pitch)
    }

    /// Step 1: the drag in N and the pitch in rad that have to be added to what the numbers of the aircraft say.
    ///
    /// If the last call got less power than it asked for, there is more drag than it thought. If it got less climb,
    /// the nose has to be higher. Limits don't disturb this, since what was asked for is always within them.
    fn learn(&mut self, climb: f64, air: &Airflow, elapsed: f64) -> Result<(f64, f64), ControlError> {
        let (mut missing_thrust, mut missing_climb) = (0.0, 0.0);
        if !air.is_measured {
            // Nobody knows how much power the airspeed takes. The sensor may have been wrong for long before anybody
            // noticed, so what it taught doesn't count any more.
            self.learned_drag.reset();
        }
        if let Some(asked) = self.asked {
            missing_climb = asked.climb - climb;
            if asked.air.is_measured && air.is_measured {
                let into_airspeed = power_between(asked.air.airspeed, air.airspeed, elapsed);
                let missing_power = asked.power - climb - into_airspeed;
                missing_thrust = missing_power * self.weight / air.airspeed;
            }
        }
        let missing_slope = missing_climb / air.airspeed;
        Ok((
            self.learned_drag.update(&missing_thrust, &0.0, elapsed)?,
            self.learned_pitch.update(&missing_slope, &0.0, elapsed)?,
        ))
    }

    /// Step 2: the power that brings the airspeed to that of `command`, or to the least one if that is higher.
    ///
    /// Without a reading there is no error to make up, so this is zero.
    fn power_for_airspeed(&self, command: &CourseSpeedHeight, air: &Airflow) -> f64 {
        if !air.is_measured {
            return 0.0;
        }
        let wanted = command.airspeed.value.max(self.least_airspeed(air.density));
        power_between(air.airspeed, wanted, self.airspeed_time)
    }

    /// Step 3: the climb rate closest to the `wanted` one that the motor can give next to the power `for_airspeed`. The
    /// motor's power goes from `least`, with the throttle closed, to `most`.
    ///
    /// If the motor has too little power even to hold the height, the airspeed stays below the wanted one: the aircraft
    /// sinks for the least airspeed only. In the same way, it doesn't climb to get slower. A glide with the motor off
    /// always sinks as fast as the wanted airspeed takes.
    ///
    /// This counts on a motor that works. If it is dead, `most` is far too high, so the aircraft doesn't sink in time
    /// and gets slower than the least airspeed.
    fn share_for_climb(&self, wanted: f64, for_airspeed: f64, [least, most]: [f64; 2], air: &Airflow) -> f64 {
        let for_least_airspeed = power_between(air.airspeed, self.least_airspeed(air.density), self.airspeed_time);
        let left_at_wanted_airspeed = most - for_airspeed;
        let left_at_least_airspeed = most - for_least_airspeed;
        let glides = most <= least;
        let highest = if glides {
            left_at_wanted_airspeed
        } else {
            left_at_wanted_airspeed.max(left_at_least_airspeed.min(0.0))
        };
        let lowest = (least - for_airspeed).min(0.0);
        wanted.max(lowest).min(highest)
    }

    /// Step 4: the throttle that comes closest to this `thrust`, in N.
    pub(super) fn throttle(&self, thrust: f64, air: &Airflow) -> Result<f64, ControlError> {
        if !thrust.is_finite() {
            return Err(ControlError::NonFinite);
        }
        let full = self.full_thrust(air.density);
        let given = thrust.max(0.0).min(full);
        Ok(libm::sqrt(given / full))
    }

    /// The thrust with full throttle in air of this `density`, in N.
    pub(super) fn full_thrust(&self, density: f64) -> f64 {
        self.static_thrust * density / SEA_LEVEL_DENSITY
    }
}

/// How far the path points up in rad, in a climb at this rate in m/s.
fn path_angle(climb: f64, air: &Airflow) -> f64 {
    libm::asin((climb / air.airspeed).clamp(-STEEPEST, STEEPEST))
}

/// The power over the weight that takes the airspeed `from` one `to` another, both in m/s, in `duration` seconds.
fn power_between(from: f64, to: f64, duration: f64) -> f64 {
    (to * to - from * from) / (2.0 * GRAVITY * duration)
}
