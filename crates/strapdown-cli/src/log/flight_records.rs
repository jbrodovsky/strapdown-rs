//! The JSON objects of the messages that only the log of a simulated flight has.

use serde::{Deserialize, Serialize};
use strapdown::Micros;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Velocity};
use strapdown::uom::si::{angle, angular_velocity, length, velocity};
use strapdown_autopilot::{FixedWingActuators, PathPoint, PathSetpoint};
use strapdown_physics::BodyState;

use super::records::{Attitude, Number, Triple, components, vector};
use super::{ActuatorSettings, FlightTruth, LogItem};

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

/// The two kinds have no field but the time in common, so a reader tells them apart by their fields.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
pub(super) enum ActuatorsRecord {
    Multirotor {
        time_us: u64,
        rotor_speeds_rad_s: [Number; 4],
    },
    FixedWing {
        time_us: u64,
        elevator_rad: Number,
        aileron_rad: Number,
        rudder_rad: Number,
        throttle: Number,
    },
}

impl ActuatorsRecord {
    pub(super) fn new(time: Micros, settings: &ActuatorSettings) -> Self {
        let time_us = time.0;
        let radians = |angle: Angle| Number(angle.get::<angle::radian>());
        match settings {
            ActuatorSettings::Multirotor(speeds) => Self::Multirotor {
                time_us,
                rotor_speeds_rad_s: speeds.map(|speed| Number(speed.get::<angular_velocity::radian_per_second>())),
            },
            ActuatorSettings::FixedWing(settings) => Self::FixedWing {
                time_us,
                elevator_rad: radians(settings.elevator),
                aileron_rad: radians(settings.aileron),
                rudder_rad: radians(settings.rudder),
                throttle: Number(settings.throttle),
            },
        }
    }
}

impl From<ActuatorsRecord> for LogItem {
    fn from(record: ActuatorsRecord) -> Self {
        let radians = |number: Number| Angle::new::<angle::radian>(number.0);
        let (time_us, settings) = match record {
            ActuatorsRecord::Multirotor {
                time_us,
                rotor_speeds_rad_s,
            } => {
                let speeds = rotor_speeds_rad_s
                    .map(|speed| AngularVelocity::new::<angular_velocity::radian_per_second>(speed.0));
                (time_us, ActuatorSettings::Multirotor(speeds))
            }
            ActuatorsRecord::FixedWing {
                time_us,
                elevator_rad,
                aileron_rad,
                rudder_rad,
                throttle,
            } => {
                let settings = FixedWingActuators {
                    elevator: radians(elevator_rad),
                    aileron: radians(aileron_rad),
                    rudder: radians(rudder_rad),
                    throttle: throttle.0,
                };
                (time_us, ActuatorSettings::FixedWing(settings))
            }
        };
        Self::Actuators {
            time: Micros(time_us),
            settings,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct PathRecord {
    time_us: u64,
    leg: usize,
    closest_north_m: Number,
    closest_east_m: Number,
    /// Above the ellipsoid.
    closest_height_m: Number,
    cross_track_m: Number,
    remaining_m: Option<Number>,
    leg_course_rad: Number,
    course_rad: Number,
    course_rate_rad_s: Number,
    speed_m_s: Number,
    climb_rate_m_s: Number,
}

impl PathRecord {
    pub(super) fn new(time: Micros, leg: usize, setpoint: &PathSetpoint) -> Self {
        let meters = |length: Length| Number(length.get::<length::meter>());
        let radians = |angle: Angle| Number(angle.get::<angle::radian>());
        let meters_per_second = |speed: Velocity| Number(speed.get::<velocity::meter_per_second>());
        Self {
            time_us: time.0,
            leg,
            closest_north_m: meters(setpoint.closest.north),
            closest_east_m: meters(setpoint.closest.east),
            closest_height_m: meters(setpoint.closest.height),
            cross_track_m: meters(setpoint.cross_track),
            remaining_m: setpoint.remaining.map(meters),
            leg_course_rad: radians(setpoint.leg_course),
            course_rad: radians(setpoint.course),
            course_rate_rad_s: Number(setpoint.course_rate.get::<angular_velocity::radian_per_second>()),
            speed_m_s: meters_per_second(setpoint.speed),
            climb_rate_m_s: meters_per_second(setpoint.climb_rate),
        }
    }
}

impl From<PathRecord> for LogItem {
    fn from(record: PathRecord) -> Self {
        let meters = |number: Number| Length::new::<length::meter>(number.0);
        let radians = |number: Number| Angle::new::<angle::radian>(number.0);
        let meters_per_second = |number: Number| Velocity::new::<velocity::meter_per_second>(number.0);
        Self::Path {
            time: Micros(record.time_us),
            leg: record.leg,
            setpoint: PathSetpoint {
                closest: PathPoint {
                    north: meters(record.closest_north_m),
                    east: meters(record.closest_east_m),
                    height: meters(record.closest_height_m),
                },
                cross_track: meters(record.cross_track_m),
                remaining: record.remaining_m.map(meters),
                leg_course: radians(record.leg_course_rad),
                course: radians(record.course_rad),
                course_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(record.course_rate_rad_s.0),
                speed: meters_per_second(record.speed_m_s),
                climb_rate: meters_per_second(record.climb_rate_m_s),
            },
        }
    }
}
