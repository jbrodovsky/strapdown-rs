//! Energy control: from a height and an airspeed to a pitch and a thrust.
//!
//! The propeller's pull beyond the drag makes an aircraft climb, or fly faster, or some of both. As a power over the
//! weight, which is in m/s:
//!
//! ```text
//! (thrust - drag) * airspeed / weight  =  climb rate + airspeed * acceleration / gravity
//! ```
//!
//! So the thrust sets both together, and the pitch only sets how they share the power. This is the total energy
//! control of A. A. Lambregts, *Vertical Flight Path and Speed Control Autopilot Design Using Total Energy
//! Principles*, AIAA paper 83-2239, 1983. All powers in this file are over the weight. The steps, in the order of the
//! file:
//!
//! 1. **Learn** what the numbers of the aircraft get wrong, from what came of the last call.
//! 2. **Ask** for the climb rate that makes up the height, and for the power that brings the airspeed to the wanted
//!    one.
//! 3. **Share** the power that the motor has: the airspeed comes first, and the climb gets what is left.
//! 4. **The sum of both is the thrust, and the climb is the pitch.**

use regulate::pid::{Gains, Pid};
use regulate::{ControlError, Controller, OutputLimits};

use super::{Airflow, CourseSpeedHeight, FixedWingProperties, FixedWingResponse, GRAVITY, LEAST_AIRSPEED, Line};
use super::{LevelFlight, sea_level_pressure};
use crate::FlightState;

/// The steepest path that is asked for, up or down, as the climb rate over the airspeed: 30 degrees. The motor's power
/// sets a lower limit in normal flight.
const STEEPEST: f64 = 0.5;

/// The most drag that is learned, as a part of the static thrust. For an Aerosonde, that is one and a half times its
/// drag in cruise. Gliding with the throttle closed takes half of it, since the propeller brakes less than
/// [`Propeller`] says.
const MOST_LEARNED_DRAG: f64 = 0.25;

/// The most pitch that is learned, in degrees.
const MOST_LEARNED_PITCH: f64 = 5.0;

/// A missing thrust below this part of the static thrust is too small to matter, and counts as none.
const TOO_SMALL: f64 = 0.01;

/// The energy control of a fixed-wing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct EnergyControl {
    /// In N.
    weight: f64,
    /// In s.
    height_time: f64,
    /// In s.
    airspeed_time: f64,
    /// The dynamic pressure at the least airspeed that is flown, in Pa.
    least_pressure: f64,
    propeller: Propeller,
    /// The drag in level flight in N, for each dynamic pressure in Pa.
    drag: Line,
    /// The angle of attack in rad, for each load over dynamic pressure in 1/Pa.
    angle_of_attack: Line,
    /// In N, on top of `drag`. It only integrates.
    learned_drag: Pid<f64>,
    /// In rad, on top of the pitch that the other numbers give. It only integrates.
    learned_pitch: Pid<f64>,
    asked: Option<Asked>,
}

/// What the last call asked for, and the airspeed that the aircraft had then.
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
        let propeller = Propeller {
            static_thrust: properties.static_thrust.value,
            pitch_speed: properties.pitch_speed.value,
        };
        // In level flight, the propeller pulls just as hard as the air brakes.
        let drag = |flight: &LevelFlight| {
            [
                sea_level_pressure(flight.airspeed),
                propeller.thrust(flight.throttle, flight.airspeed.value),
            ]
        };
        // In level flight, the nose is above the path by the angle of attack, and the wing carries the weight once.
        let angle_of_attack = |flight: &LevelFlight| [1.0 / sea_level_pressure(flight.airspeed), flight.pitch.value];
        let (cruise, fast) = (&properties.cruise, &properties.fast);
        let learn = Gains::parallel(0.0, 1.0 / response.learning_time.value, 0.0)?;
        Ok(Self {
            weight: properties.mass.value * GRAVITY,
            height_time: response.height_time.value,
            airspeed_time: response.airspeed_time.value,
            least_pressure: LEAST_AIRSPEED * LEAST_AIRSPEED * sea_level_pressure(properties.stall_speed),
            propeller,
            drag: Line::through(drag(cruise), drag(fast)),
            angle_of_attack: Line::through(angle_of_attack(cruise), angle_of_attack(fast)),
            learned_drag: Pid::new(
                learn,
                OutputLimits::symmetric(MOST_LEARNED_DRAG * propeller.static_thrust)?,
            ),
            learned_pitch: Pid::new(learn, OutputLimits::symmetric(MOST_LEARNED_PITCH.to_radians())?),
            asked: None,
        })
    }

    /// The pitch in rad and the thrust in N with which the aircraft gets to the height and the airspeed of `command`,
    /// while it turns with this `bank` in rad.
    pub(super) fn pitch_and_thrust(
        &mut self,
        command: &CourseSpeedHeight,
        now: &FlightState,
        air: &Airflow,
        bank: f64,
        elapsed: f64,
    ) -> Result<(f64, f64), ControlError> {
        let (learned_drag, learned_pitch) = self.learn(-now.velocity.si().z, air, elapsed)?;
        let drag = self.drag.at(air.dynamic_pressure) + learned_drag;
        let thrust_per_power = self.weight / air.airspeed;
        let [least, most] =
            [0.0, 1.0].map(|throttle| (self.propeller.thrust(throttle, air.airspeed) - drag) / thrust_per_power);

        let wanted_climb = command.climb_rate.value + (command.height - now.height).value / self.height_time;
        let for_airspeed = self.power_for_airspeed(command, air);
        let climb = self.share_for_climb(wanted_climb, for_airspeed, [least, most], air);
        let power = (climb + for_airspeed).max(least).min(most);
        self.asked = Some(Asked {
            power,
            climb,
            air: *air,
        });

        let thrust = drag + thrust_per_power * power;
        // The nose is above the path by the angle of attack. In a bank, only a part of that angle is upward.
        let load = 1.0 / libm::cos(bank);
        let nose_above_path = self.angle_of_attack.at(load / air.dynamic_pressure) * libm::cos(bank);
        let slope = (climb / air.airspeed).clamp(-STEEPEST, STEEPEST);
        Ok((libm::asin(slope) + nose_above_path + learned_pitch, thrust))
    }

    /// Step 1: the drag in N and the pitch in rad that have to be added to what the numbers of the aircraft say.
    ///
    /// If the last call got less power than it asked for, there is more drag than it thought. If it got less climb,
    /// the nose has to be higher. Limits don't disturb this, since what was asked for is always within them.
    fn learn(&mut self, climb: f64, air: &Airflow, elapsed: f64) -> Result<(f64, f64), ControlError> {
        let (mut missing_power, mut missing_climb) = (0.0, 0.0);
        if let Some(asked) = self.asked {
            missing_climb = asked.climb - climb;
            // Without a reading, nobody knows how much power the airspeed took.
            if asked.air.is_measured && air.is_measured {
                let into_airspeed = power_between(asked.air.airspeed, air.airspeed, elapsed);
                missing_power = asked.power - climb - into_airspeed;
            }
        }
        let missing_thrust = missing_power * self.weight / air.airspeed;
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
        let wanted = command.airspeed.value.max(self.least_airspeed(air));
        power_between(air.airspeed, wanted, self.airspeed_time)
    }

    /// Step 3: the climb rate closest to the `wanted` one that the motor can give next to the power `for_airspeed`. The
    /// motor's power goes from `least`, with the throttle closed, to `most`.
    ///
    /// If the motor has too little power even to hold the height, the airspeed stays below the wanted one: the aircraft
    /// sinks for the least airspeed only. In the same way, it doesn't climb to get slower.
    fn share_for_climb(&self, wanted: f64, for_airspeed: f64, [least, most]: [f64; 2], air: &Airflow) -> f64 {
        let for_least_airspeed = power_between(air.airspeed, self.least_airspeed(air), self.airspeed_time);
        let highest = (most - for_airspeed).max((most - for_least_airspeed).min(0.0));
        let lowest = (least - for_airspeed).min(0.0);
        wanted.max(lowest).min(highest)
    }

    /// The least airspeed that is flown, in m/s.
    fn least_airspeed(&self, air: &Airflow) -> f64 {
        air.airspeed_at(self.least_pressure)
    }

    /// Step 4: the throttle that gives this `thrust`, and how much of the thrust is missing, both in N.
    pub(super) fn throttle(&self, thrust: f64, air: &Airflow) -> Result<(f64, f64), ControlError> {
        if !thrust.is_finite() {
            return Err(ControlError::NonFinite);
        }
        let throttle = self.propeller.throttle(thrust, air.airspeed);
        let missing = thrust - self.propeller.thrust(throttle, air.airspeed);
        let matters = missing.abs() >= TOO_SMALL * self.propeller.static_thrust;
        Ok((throttle, if matters { missing } else { 0.0 }))
    }
}

/// The power over the weight that takes the airspeed `from` one `to` another, both in m/s, in `duration` seconds.
fn power_between(from: f64, to: f64, duration: f64) -> f64 {
    (to * to - from * from) / (2.0 * GRAVITY * duration)
}

/// The propeller of an electric motor: `thrust = static_thrust * (throttle^2 - (airspeed / pitch_speed)^2)`.
///
/// This is the form that the first edition of Beard and McLain's *Small Unmanned Aircraft* has in chapter 4. The
/// propeller pushes the air back as fast as the throttle says, and pulls if that is faster than the aircraft flies.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Propeller {
    /// In N.
    static_thrust: f64,
    /// In m/s.
    pitch_speed: f64,
}

impl Propeller {
    /// The thrust in N at a `throttle` from 0 to 1.
    fn thrust(&self, throttle: f64, airspeed: f64) -> f64 {
        let slip = airspeed / self.pitch_speed;
        self.static_thrust * (throttle * throttle - slip * slip)
    }

    /// The throttle that gives this `thrust`, or comes closest.
    fn throttle(&self, thrust: f64, airspeed: f64) -> f64 {
        let slip = airspeed / self.pitch_speed;
        libm::sqrt((thrust / self.static_thrust + slip * slip).max(0.0)).min(1.0)
    }
}
