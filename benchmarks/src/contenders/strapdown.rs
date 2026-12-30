//! strapdown itself, with its EKF: the closest match to the other two, which are error-state EKFs.
//!
//! Its settings are the defaults of `strapdown replay`, and its noise settings are the densities of
//! [`Tuning`] as they are.

use strapdown::uom::si::f64::{Length, MagneticFluxDensity};
use strapdown::{Estimator, MeasurementReport, Micros, NavError, NavSolution, SensorEvent, StartState};
use strapdown_cli::config::{Date, EstimatorConfig, EstimatorKind, LateMeasurements};
use strapdown_cli::replay::AnyIns;

use super::{Contender, Navigator, Tuning};
use crate::degradation::Degradation;

/// strapdown's EKF.
pub(super) const CONTENDER: Contender = Contender {
    name: "strapdown",
    // The defaults of `EstimatorConfig`, which a test compares these with.
    documented_defaults: Tuning {
        accel_noise: 0.05,
        gyro_noise: 1e-3,
        accel_bias_walk: 1e-3,
        gyro_bias_walk: 1e-5,
        gnss_scale: 1.0,
        degradation: Degradation::NONE,
        moves_nose_first: false,
    },
    start,
};

/// The same with a barometer, a magnetometer and an airspeed sensor. While the airspeed is above 8 m/s, it takes the vehicle
/// for a plane that doesn't slip sideways, with the deviation that PX4 has for that. EKF2 is told the same. And it has the
/// settings that strapdown's guide recommends for an aircraft.
///
/// A log without a barometer or a magnetometer states no deviation for its bias, and strapdown then doesn't expect one.
pub(super) const WITH_EVERY_SENSOR: Contender = Contender {
    name: "strapdown, all",
    start: |start, tuning| {
        let config = EstimatorConfig {
            baro: start.sigmas.baro_bias > Length::default(),
            mag: start.sigmas.mag_bias > MagneticFluxDensity::default(),
            airspeed: true,
            sideslip_deg: Some(EKF2_BETA_NOISE.to_degrees()),
            gnss_timing_error_s: 0.03,
            gnss_unmodeled_velocity_m_s: 0.3,
            unaided_acceleration_m_s2: Some(0.3),
            moves_nose_first: tuning.moves_nose_first,
            ..config(tuning)
        };
        Ok(Box::new(Strapdown(AnyIns::new(&config, start, Some(FIELD_DATE))?)))
    },
    documented_defaults: Tuning {
        gyro_bias_walk: GYRO_BIAS_WALK,
        ..CONTENDER.documented_defaults
    },
};

/// How fast the bias of a gyroscope walks that warms up in flight, in rad/s/√s. It is what PX4 takes, and ten times
/// strapdown's default. In one public log, the bias went from 3 to 26 mrad/s in 9 minutes.
const GYRO_BIAS_WALK: f64 = 1e-4;

/// PX4's default for the deviation of the sideslip, in radians.
const EKF2_BETA_NOISE: f64 = 0.3;

/// The day for which the Earth's magnetic field is taken, whenever the log is from, because a log doesn't say.
///
/// The field turns by less than 0.2 degrees a year in most places, and EKF2 has one table for all years too.
const FIELD_DATE: Date = Date {
    year: 2026,
    month: 1,
    day: 1,
};

fn start(start: &StartState, tuning: &Tuning) -> Result<Box<dyn Navigator>, NavError> {
    Ok(Box::new(Strapdown(AnyIns::new(&config(tuning), start, None)?)))
}

/// The settings that `tuning` stands for.
fn config(tuning: &Tuning) -> EstimatorConfig {
    EstimatorConfig {
        accel_noise_m_s2_per_sqrt_hz: Some(tuning.accel_noise),
        gyro_noise_rad_s_per_sqrt_hz: Some(tuning.gyro_noise),
        accel_bias_walk_m_s2_per_sqrt_s: Some(tuning.accel_bias_walk),
        gyro_bias_walk_rad_s_per_sqrt_s: Some(tuning.gyro_bias_walk),
        gnss_scale: tuning.gnss_scale,
        late_measurements: if tuning.degradation.gnss_delay > Micros(0) {
            LateMeasurements::Rollback
        } else {
            LateMeasurements::Unused
        },
        ..EstimatorConfig::new(EstimatorKind::Ekf)
    }
}

struct Strapdown(AnyIns);

impl Estimator for Strapdown {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.0.handle(event, report)
    }

    fn solution(&self) -> NavSolution {
        self.0.solution()
    }
}

impl Navigator for Strapdown {
    /// It never says that its solution is not valid: that is for its stated uncertainty to say.
    fn is_valid(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_documented_defaults_are_those_of_a_replay() {
        let (documented, replay) = (
            config(&CONTENDER.documented_defaults),
            EstimatorConfig::new(EstimatorKind::Ekf),
        );
        assert_eq!(documented.ins_config().unwrap(), replay.ins_config().unwrap());
        assert_eq!(documented.gnss_scale, replay.gnss_scale);
    }
}
