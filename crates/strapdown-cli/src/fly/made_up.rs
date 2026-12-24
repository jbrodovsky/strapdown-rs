//! A made-up moment of a flight, for the tests of what is said, logged and drawn of one.

use std::fs;
use std::path::PathBuf;

use strapdown::nalgebra::UnitQuaternion;
use strapdown::uom::si::f64::{Angle, Length, Velocity};
use strapdown::uom::si::{angle, length, velocity};
use strapdown::{
    Covariance, Geodetic, LatitudeLongitude, LinearAcceleration, Micros, NavSolution, Rot, TangentPlane, Vec3,
};
use strapdown_autopilot::FixedWingActuators;
use strapdown_physics::BodyState;

use super::flight_record::ActuatorSettings;
use super::recorder::Moment;
use crate::log::FlightTruth;

/// A new empty folder for the files of the test `name`.
pub(super) fn scratch(name: &str) -> PathBuf {
    let folder = std::env::temp_dir().join(format!("strapdown_{name}_{}", std::process::id()));
    fs::create_dir_all(&folder).unwrap();
    folder
}

/// The plane at the start of the made-up flight, 250 m above the ellipsoid.
pub(super) fn plane() -> TangentPlane {
    let place = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    TangentPlane::new(Geodetic::new(place, Length::new::<length::meter>(250.0)).unwrap())
}

/// The aircraft at the start on its first leg, `seconds` after it took off. The estimate is exact, and the estimator
/// takes its standard deviations for 1 in each SI unit.
pub(super) fn moment(seconds: u64) -> Moment {
    let time = Micros(seconds.saturating_mul(1_000_000));
    let state = BodyState {
        position: plane().to_ecef(&Vec3::zeros()),
        velocity: Vec3::zeros(),
        attitude: plane().axes() * Rot::from_raw(UnitQuaternion::default()),
        rate: Vec3::zeros(),
    };
    Moment {
        truth: FlightTruth {
            time,
            state,
            airspeed: Velocity::new::<velocity::meter_per_second>(25.0),
        },
        height: Length::new::<length::meter>(250.0),
        solution: NavSolution {
            time,
            position: state.position,
            velocity: state.velocity,
            attitude: state.attitude,
            accel_bias: Vec3::<_, LinearAcceleration>::zeros(),
            gyro_bias: Vec3::zeros(),
            position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0; 3]),
            velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([1.0; 3]),
            attitude_covariance: Covariance::from_standard_deviations::<angle::radian>([1.0; 3]),
        },
        actuators: ActuatorSettings::FixedWing(FixedWingActuators {
            elevator: Angle::default(),
            aileron: Angle::default(),
            rudder: Angle::default(),
            throttle: 0.5,
        }),
        leg: 1,
        setpoint: None,
        on_the_path: None,
    }
}
