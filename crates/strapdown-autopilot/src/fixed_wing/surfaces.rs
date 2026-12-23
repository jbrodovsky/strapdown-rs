//! The control surfaces: from a torque to the angles of the ailerons, the elevator and the rudder.
//!
//! The torque of a surface grows with its angle and with the dynamic pressure. The ailerons also yaw the aircraft a
//! little, and the rudder rolls it, so `regulate`'s [`weighted_least_squares`] finds the three angles together.
//!
//! **The elevator has a second job.** The wing and the tail push the nose down in steady flight, and the elevator has
//! to hold it up. That angle is added here, because it belongs to the aircraft and changes with the airspeed and the
//! bank, as the effect of the surfaces does. So the attitude controller only asks for what turns the aircraft, and one
//! without an integral works too. It doesn't have to be exact: the energy control learns the pitch that is left.

use regulate::allocation::{WlsConfig, weighted_least_squares};
use regulate::{ControlError, OutputLimits};
use strapdown::nalgebra::{Matrix3, Vector3};

use super::{Airflow, FixedWingProperties, LevelFlight, Line, sea_level_pressure};

/// How much it counts to give the torque that is asked for, in 1/(N m)^2, next to keeping the surfaces straight, in
/// 1/rad^2. Even at 60 % of the stall speed, the surfaces of an Aerosonde have more than 7 N m/rad. With this, the
/// torque is then exact to 1 part in 500 000.
const DEMAND_OVER_EFFORT: f64 = 1e4;

/// A missing torque below this part of the most that a surface can give is too small to matter, and counts as none.
const TOO_SMALL: f64 = 0.01;

/// The control surfaces of a fixed-wing.
///
/// The angles are in rad, in the order of the axes that the surfaces turn the aircraft about: ailerons, elevator,
/// rudder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Surfaces {
    /// The torque of 1 rad of each surface, for each Pa of dynamic pressure, in m^3. The columns are the surfaces, and
    /// the rows roll, pitch and yaw.
    effect: Matrix3<f64>,
    limits: OutputLimits<f64>,
    /// The elevator that holds the nose in steady flight in rad, for each load over dynamic pressure in 1/Pa.
    steady_elevator: Line,
}

impl Surfaces {
    pub(super) fn new(properties: &FixedWingProperties) -> Result<Self, ControlError> {
        let limit = properties.surface_limit.value;
        let torques = [
            *properties.aileron_torque.si(),
            *properties.elevator_torque.si(),
            *properties.rudder_torque.si(),
        ];
        let cruise_pressure = sea_level_pressure(properties.cruise.airspeed);
        let elevator = |flight: &LevelFlight| [1.0 / sea_level_pressure(flight.airspeed), flight.elevator.value];
        Ok(Self {
            effect: Matrix3::from_columns(&torques) / (limit * cruise_pressure),
            limits: OutputLimits::symmetric(limit)?,
            steady_elevator: Line::through(elevator(&properties.cruise), elevator(&properties.fast)),
        })
    }

    /// The elevator in rad that holds the nose in level flight with this `dynamic_pressure` in Pa.
    pub(super) fn level_elevator(&self, dynamic_pressure: f64) -> f64 {
        self.steady_elevator.at(1.0 / dynamic_pressure)
    }

    /// The angles that turn the aircraft with this `torque` in N m, and how much of the torque is missing. The wing
    /// carries the weight `load` times.
    pub(super) fn allocate(
        &self,
        torque: &Vector3<f64>,
        load: f64,
        air: &Airflow,
    ) -> Result<(Vector3<f64>, Vector3<f64>), ControlError> {
        let effect = self.effect * air.dynamic_pressure;
        let steady = Vector3::new(0.0, self.steady_elevator.at(load / air.dynamic_pressure), 0.0);
        let wanted = torque + effect * steady;
        let priorities = WlsConfig {
            virtual_weights: Vector3::repeat(1.0),
            actuator_weights: Vector3::repeat(1.0),
            preferred: Vector3::zeros(),
            priority: DEMAND_OVER_EFFORT,
        };
        let angles = weighted_least_squares(&priorities, &effect, &wanted, &[self.limits; 3])?;

        let most = effect.diagonal().abs() * self.limits.upper();
        let if_it_matters = |missing: f64, most: f64| if missing.abs() < TOO_SMALL * most { 0.0 } else { missing };
        let missing = (wanted - effect * angles).zip_map(&most, if_it_matters);
        Ok((angles, missing))
    }
}
