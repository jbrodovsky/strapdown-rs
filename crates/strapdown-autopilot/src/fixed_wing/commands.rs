//! What a fixed-wing can be told during a mission, and the attitude and thrust with which it does that.

use strapdown::uom::si::f64::{Angle, AngularVelocity, Time, Velocity};
use strapdown::uom::si::time;

use super::{Airflow, CourseSpeedHeight, FixedWing};
use crate::{AttitudeThrust, ControlFault, FlightState, FromPath, PathSetpoint, Vehicle};

/// What a [`FixedWingPilot`](super::FixedWingPilot) can be told. All but the first are flown straight ahead, with level
/// wings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FixedWingCommand {
    /// Fly on this course, at this airspeed and height.
    Steer(CourseSpeedHeight),
    /// Climb as steeply as the motor can while the aircraft keeps this airspeed.
    ClimbOut {
        /// The true airspeed.
        airspeed: Velocity,
    },
    /// Switch the motor off, and sink as fast as it takes to keep this airspeed.
    Glide {
        /// The true airspeed.
        airspeed: Velocity,
    },
    /// Switch the motor off, and sink this fast, whatever that does to the airspeed.
    ///
    /// Each second takes some of it, so this is only for the last moments above the ground.
    Flare {
        /// How fast the aircraft should sink. Positive downwards.
        sink_rate: Velocity,
    },
}

impl FromPath for FixedWingCommand {
    fn from_path(setpoint: &PathSetpoint, now: &FlightState) -> Self {
        Self::Steer(CourseSpeedHeight::from_path(setpoint, now))
    }
}

/// Steeper than any motor can climb, as the climb rate over the airspeed. The energy control gives what the motor has.
const AS_STEEP_AS_IT_CAN: f64 = 1.0;

/// The wings are level.
const NO_BANK: f64 = 0.0;

impl FixedWing {
    /// The attitude and thrust for `command`, which is held for `elapsed`.
    pub(super) fn obey(
        &mut self,
        command: &FixedWingCommand,
        now: &FlightState,
        elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault> {
        match *command {
            FixedWingCommand::Steer(command) => self.attitude_and_thrust(&command, now, elapsed),
            FixedWingCommand::ClimbOut { airspeed } => {
                self.fly_straight(airspeed, airspeed * AS_STEEP_AS_IT_CAN, 1.0, now, elapsed)
            }
            FixedWingCommand::Glide { airspeed } => self.fly_straight(airspeed, Velocity::default(), 0.0, now, elapsed),
            FixedWingCommand::Flare { sink_rate } => self.flare(sink_rate, now, elapsed),
        }
    }

    /// Keeps this `airspeed`, and comes as close to `climb_rate` as it can with this part of the full thrust.
    fn fly_straight(
        &mut self,
        airspeed: Velocity,
        climb_rate: Velocity,
        part_of_thrust: f64,
        now: &FlightState,
        elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault> {
        // Without a bank, nothing looks at the course.
        let command = CourseSpeedHeight {
            course: Angle::default(),
            course_rate: AngularVelocity::default(),
            airspeed,
            height: now.height,
            climb_rate,
        };
        let elapsed = elapsed.get::<time::second>();
        let air = self.airflow(now)?;
        // On a copy, since a vehicle that fails must stay as it was.
        let mut energy = self.energy;
        let most_thrust = part_of_thrust * energy.full_thrust(air.density);
        let (pitch, thrust) = energy.pitch_and_thrust(&command, now, &air, NO_BANK, most_thrust, elapsed)?;
        self.energy = energy;
        Ok(self.with_this_attitude(NO_BANK, pitch, thrust, now, &air, elapsed))
    }

    fn flare(&mut self, sink_rate: Velocity, now: &FlightState, elapsed: Time) -> Result<AttitudeThrust, ControlFault> {
        let elapsed = elapsed.get::<time::second>();
        let air = self.airflow(now)?;
        let mut energy = self.energy;
        let pitch = energy.flare_pitch(-sink_rate.value, now, &air, elapsed)?;
        self.energy = energy;
        Ok(self.with_this_attitude(NO_BANK, pitch, 0.0, now, &air, elapsed))
    }

    /// The true airspeed in m/s, if the sensor has one that the aircraft believes.
    pub(super) fn measured_airspeed(&self, now: &FlightState) -> Option<f64> {
        let air = self.airflow(now).ok();
        air.filter(|air| air.is_measured)
            .map(|Airflow { airspeed, .. }| airspeed)
    }
}

#[cfg(test)]
mod tests {
    use super::FixedWingCommand;
    use crate::{FixedWing, FlightState, aerosonde};
    use strapdown::uom::si::f64::{Angle, Length, Pressure, Time, Velocity};
    use strapdown::uom::si::{angle, pressure, time, velocity};
    use strapdown::{Micros, Rot, Vec3};

    fn meters_per_second(number: f64) -> Velocity {
        Velocity::new::<velocity::meter_per_second>(number)
    }

    /// With its motor off, it can't hold any airspeed without sinking. So it sinks faster for a higher one, also if it
    /// is already faster than the least that it flies at.
    #[test]
    fn a_glide_points_the_nose_lower_for_a_higher_airspeed() {
        // 22 m/s at sea level.
        let now = FlightState {
            time: Micros(0),
            position: Vec3::zeros(),
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(22.0, 0.0, 0.0),
            attitude: Rot::level_north(),
            rate: Vec3::zeros(),
            height: Length::default(),
            dynamic_pressure: Some(Pressure::new::<pressure::pascal>(0.5 * 1.225 * 22.0 * 22.0)),
        };
        let pitch = |airspeed| {
            let mut aircraft = FixedWing::new(&aerosonde::properties(), &aerosonde::response()).unwrap();
            let glide = FixedWingCommand::Glide {
                airspeed: meters_per_second(airspeed),
            };
            let wanted = aircraft.obey(&glide, &now, Time::new::<time::second>(0.02)).unwrap();
            assert!(wanted.thrust.value < 1e-9, "{:?}", wanted.thrust);
            wanted.attitude.roll_pitch_heading().pitch
        };
        let lower = pitch(22.0) - pitch(26.0);
        assert!(lower > Angle::new::<angle::degree>(5.0), "{lower:?}");
    }
}
