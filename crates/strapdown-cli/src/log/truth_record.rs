//! The JSON object of the message with the true state of a simulated vehicle.

use serde::{Deserialize, Serialize};
use strapdown::Micros;
use strapdown::uom::si::f64::Velocity;
use strapdown::uom::si::{angular_velocity, length, velocity};
use strapdown_physics::BodyState;

use super::FlightTruth;
use super::records::{Attitude, Number, Triple, components, vector};

#[derive(Serialize, Deserialize)]
pub(super) struct TruthRecord {
    time_us: u64,
    position_ecef_m: Triple,
    velocity_ecef_m_s: Triple,
    attitude_body_to_ecef_wxyz: Attitude,
    rate_rad_s: Triple,
    airspeed_m_s: Number,
}

impl From<&FlightTruth> for TruthRecord {
    fn from(truth: &FlightTruth) -> Self {
        let state = &truth.state;
        Self {
            time_us: truth.time.0,
            position_ecef_m: components::<length::meter, _, _>(state.position),
            velocity_ecef_m_s: components::<velocity::meter_per_second, _, _>(state.velocity),
            attitude_body_to_ecef_wxyz: state.attitude.into(),
            rate_rad_s: components::<angular_velocity::radian_per_second, _, _>(state.rate),
            airspeed_m_s: Number(truth.airspeed.get::<velocity::meter_per_second>()),
        }
    }
}

impl From<TruthRecord> for FlightTruth {
    fn from(record: TruthRecord) -> Self {
        Self {
            time: Micros(record.time_us),
            state: BodyState {
                position: vector::<length::meter, _, _>(record.position_ecef_m),
                velocity: vector::<velocity::meter_per_second, _, _>(record.velocity_ecef_m_s),
                attitude: record.attitude_body_to_ecef_wxyz.into(),
                rate: vector::<angular_velocity::radian_per_second, _, _>(record.rate_rad_s),
            },
            airspeed: Velocity::new::<velocity::meter_per_second>(record.airspeed_m_s.0),
        }
    }
}
