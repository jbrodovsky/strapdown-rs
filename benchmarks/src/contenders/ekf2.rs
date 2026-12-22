//! EKF2, the estimator of the PX4 autopilot, through the `ekf2` crate.
//!
//! Its settings are the defaults of PX4's parameters `EKF2_...`, as they were in the version of PX4 that
//! the crate contains. PX4 documents those and applies them when it boots. The crate starts from the
//! initial values in PX4's C++ instead, which are different for some, so [`apply_firmware_defaults`] sets
//! these. The only other changes are what the data call for:
//!
//! - The GNSS delay is 0 instead of 110 ms, because a log has the time at which each fix was taken.
//! - The accuracy that the receiver must claim for ten seconds before EKF2 begins to use it is 50 m
//!   instead of 3 m, and 5 m/s instead of 0.5 m/s. A phone that states 4 m would never pass. These are
//!   the limit that EKF2 itself has once it flies, and the largest value that PX4 documents.
//! - It is told that it flies, because it otherwise takes the vehicle to stand on the ground, and does not
//!   let its yaw estimator run.
//!
//! Of the start state it gets only the time. It levels itself by the accelerometer, and has no way to be
//! told its tilt. Its heading it finds by its yaw estimator (EKF-GSF), from the GNSS velocity once the
//! vehicle accelerates, which is what PX4's guide says to rely on without a magnetometer. It could be
//! given a heading instead, by `reset_heading_to_external_observation`. A recording knows its first
//! heading to 1 rad, where the filter wants 15 degrees of its own yaw estimator before it uses that. In
//! simulations with a fix every 2 to 5 s, a heading that was 60 degrees off left it lost more often than
//! none did.
//!
//! Two things follow from its design, not from this adapter:
//!
//! - It has to stand still, or nearly, while it levels itself. Started in the middle of a hard manoeuvre
//!   it can stay lost.
//! - It is made for more fixes than a phone gives: `GNSS_MAX_INTERVAL` in its `common.h`, the "maximum
//!   allowable time interval between GNSS measurements", is 0.5 s. With one a second it works, and drops
//!   and restarts its use of the height as it goes. With one in several seconds its yaw estimator can
//!   settle on a wrong heading, and then the filter keeps resetting itself to that.
//!
//! What it does by itself stays on: its gates, its resets, its yaw estimator and its use of gravity
//! while it has no position.

use std::collections::VecDeque;

use ::ekf2::types::{GnssSample, ImuSample};
use ::ekf2::{ControlStatus, Ekf, GnssControl, HeightReference, ImuControl};
use strapdown::nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};
use strapdown::{
    Body, Ecef, Estimator, Frame, Geodetic, GnssFix, ImuIncrement, MeasurementKind, MeasurementReport, Micros,
    NavError, NavSolution, Ned, Rot, SensorEvent, SensorSample, StartState, Vec3,
};

use super::{Contender, Navigator, Test, Tuning, fix_position, fix_velocity, report_of};

/// PX4's EKF2, in the version that `ekf2` 0.2.0 contains.
pub(super) const CONTENDER: Contender = Contender {
    name: "EKF2",
    // `EKF2_ACC_NOISE` 0.35 m/s^2, `EKF2_GYR_NOISE` 0.015 rad/s, `EKF2_ACC_B_NOISE` 0.003 m/s^3 and
    // `EKF2_GYR_B_NOISE` 0.001 rad/s^2, each times the root of `STEP`: see `per_step`.
    documented_defaults: Tuning {
        accel_noise: 0.035,
        gyro_noise: 1.5e-3,
        accel_bias_walk: 3e-4,
        gyro_bias_walk: 1e-4,
        gnss_scale: 1.0,
    },
    start,
};

/// The time between EKF2's predictions, `EKF2_PREDICT_US`.
const STEP: Micros = Micros(10_000);

/// The longest IMU sample that EKF2 takes as it is. It would cut the interval of a longer one to this, as
/// if the rest of the time had not passed.
const LONGEST_SAMPLE: Micros = Micros(20_000);

/// What its clock shows at the start. It takes a time of 0 for "never".
const CLOCK_AT_START: u64 = 1_000_000;

/// The gravity that it calculates with, in m/s^2.
const GRAVITY: f64 = 9.806_65;

struct Ekf2 {
    filter: Ekf<'static>,
    gnss_scale: f64,
    start: StartState,
    /// The time of the newest IMU sample.
    time: Micros,
    /// When the IMU data resume after the last gap that began.
    resumes_at: Micros,
    /// The fixes that it has not tested yet, the oldest first. It works on data from 0.1 s ago.
    waiting: VecDeque<Waiting>,
    /// The time, on its clock, of the last fix that it tested.
    tested_at: u64,
}

struct Waiting {
    measured_at: Micros,
    has_velocity: bool,
}

fn start(start: &StartState, tuning: &Tuning) -> Result<Box<dyn Navigator>, NavError> {
    let mut filter = Ekf::new().map_err(|_| NavError::Invalid {
        what: "the memory for EKF2",
    })?;
    apply_firmware_defaults(&mut filter);
    let mut params = filter.params_mut();
    params.set_accel_noise(per_step(tuning.accel_noise));
    params.set_gyro_noise(per_step(tuning.gyro_noise));
    params.set_accel_bias_noise(per_step(tuning.accel_bias_walk));
    params.set_gyro_bias_noise(per_step(tuning.gyro_bias_walk));
    params.set_gps_delay_ms(0.0);
    params.set_required_eph_m(50.0);
    params.set_required_sacc_m_s(5.0);
    filter.set_in_air_status(true);
    Ok(Box::new(Ekf2 {
        filter,
        gnss_scale: tuning.gnss_scale,
        start: *start,
        time: start.time,
        resumes_at: start.time,
        waiting: VecDeque::new(),
        tested_at: 0,
    }))
}

/// EKF2's setting for the noise that has this density.
///
/// PX4 documents its four noise settings as the standard deviation of the noise "for covariance
/// prediction", and `Ekf::predictCovariance` in `covariance.cpp` adds the square of the time step times
/// the setting at each step. A density adds the time step times its square, so the two are the same if the
/// setting is the density divided by the root of the time step.
fn per_step(density: f64) -> f32 {
    (density / STEP.as_seconds().sqrt()) as f32
}

/// Sets the parameters for which the crate's initial value is not PX4's default, of those that matter here.
/// Each has the parameter's name. The four noise settings are in [`CONTENDER`].
fn apply_firmware_defaults(filter: &mut Ekf) {
    let mut params = filter.params_mut();
    // EKF2_GPS_V_NOISE
    params.set_gps_vel_noise(0.3);
    // EKF2_GPS_CTRL, less the heading of a receiver with two antennas, which is off by default
    params.set_gps_control(GnssControl::HPOS | GnssControl::VPOS | GnssControl::VEL);
    // EKF2_HGT_REF
    params.set_hgt_ref(HeightReference::Gnss);
    // EKF2_IMU_CTRL
    params.set_imu_ctrl_raw((ImuControl::GYRO_BIAS | ImuControl::ACCEL_BIAS | ImuControl::GRAVITY_VECTOR).bits());
    // EKF2_GYR_B_LIM
    params.set_gyro_bias_limit_rad_s(0.15);
}

impl Estimator for Ekf2 {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.coast(event.measured_at.min(self.resumes_at), report);
        match &event.sample {
            SensorSample::Imu(increment) => {
                self.predict(event.measured_at, increment, report);
                Ok(())
            }
            SensorSample::Gnss(fix) => self.give(event.measured_at, fix),
            SensorSample::ImuGap { until } => {
                self.resumes_at = *until;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn solution(&self) -> NavSolution {
        let accel_bias = vector(self.filter.accel_bias());
        let gyro_bias = vector(self.filter.gyro_bias());
        let (position, velocity, attitude) = self.position_velocity_attitude();
        NavSolution {
            time: self.time,
            position,
            velocity,
            attitude,
            accel_bias,
            gyro_bias,
            position_covariance: diagonal(self.filter.pos_variance()),
            velocity_covariance: diagonal(self.filter.vel_variance()),
            attitude_covariance: diagonal(self.filter.rot_var_ned()),
        }
    }
}

impl Navigator for Ekf2 {
    /// Whether it has a global position that it does not take for lost.
    fn is_valid(&self) -> bool {
        self.filter.global_position_valid()
    }
}

impl Ekf2 {
    /// Gives the filter an IMU sample that ends at `time`, in parts if it is too long for it.
    fn predict(&mut self, time: Micros, increment: &ImuIncrement, report: &mut dyn FnMut(MeasurementReport)) {
        let parts = if increment.interval <= LONGEST_SAMPLE {
            1
        } else {
            increment.interval.0.div_ceil(STEP.0)
        };
        let share = 1.0 / parts as f64;
        let part = Motion {
            angle: increment.angle * share,
            velocity: increment.velocity * share,
            seconds: increment.interval.as_seconds() * share,
        };
        for left in (0..parts).rev() {
            let end = Micros(time.0 - left * increment.interval.0 / parts);
            self.step(end, &part, report);
        }
    }

    /// Goes on to `time` at the present velocity and attitude, if that is later.
    ///
    /// EKF2 knows of no gaps in the IMU data: it adds up the samples that it gets, and would stay where it
    /// was for as long as there are none. So it gets what the IMU would have measured in such motion, which
    /// is also what the other contenders take a gap to be.
    fn coast(&mut self, time: Micros, report: &mut dyn FnMut(MeasurementReport)) {
        while let Some(left) = time.since(self.time).filter(|left| left.0 > 0) {
            let interval = left.min(STEP);
            let seconds = interval.as_seconds();
            let up: Vec3<Body> = self.attitude().inverse() * Vec3::<Ned>::new(0.0, 0.0, -GRAVITY);
            let still = Motion {
                angle: vector(self.filter.gyro_bias()) * seconds,
                velocity: (up + vector(self.filter.accel_bias())) * seconds,
                seconds,
            };
            self.step(Micros(self.time.0 + interval.0), &still, report);
        }
    }

    fn step(&mut self, end: Micros, motion: &Motion, report: &mut dyn FnMut(MeasurementReport)) {
        self.choose_velocity_fusion();
        let seconds = motion.seconds as f32;
        self.filter.set_imu_data(&ImuSample::new(
            self.clock(end),
            components(motion.angle),
            components(motion.velocity),
            seconds,
            seconds,
        ));
        self.time = end;
        if self.filter.update() {
            self.report_tested(report);
        }
    }

    /// `time` on the filter's clock.
    const fn clock(&self, time: Micros) -> u64 {
        time.0.saturating_sub(self.start.time.0) + CLOCK_AT_START
    }

    /// Gives the filter a fix, which it tests when it gets to that time.
    fn give(&mut self, time: Micros, fix: &GnssFix) -> Result<(), NavError> {
        let position = fix_position(fix, self.gnss_scale)?;
        let velocity = fix_velocity(fix, self.gnss_scale)?;
        self.waiting.push_back(Waiting {
            measured_at: time,
            has_velocity: velocity.is_some(),
        });
        // A receiver states one accuracy for its velocity. EKF2 takes the vertical part to be 1.5 times
        // as uncertain, also if there is none and it is zero here.
        let (velocity, speed_sigma) = velocity.map_or(([f32::NAN; 3], 0.0), |velocity| {
            (components(velocity.velocity), velocity.horizontal_sigma)
        });
        self.filter.set_gps_data(&GnssSample::new(
            self.clock(time),
            position.place.latitude.to_degrees(),
            position.place.longitude.to_degrees(),
            position.place.height as f32,
            velocity,
            position.horizontal_sigma as f32,
            position.vertical_sigma as f32,
            speed_sigma as f32,
            DILUTION,
            FIX_TYPE,
            SATELLITES,
        ));
        Ok(())
    }

    /// Turns the use of velocities off while the next fix to be tested has none, and on otherwise.
    fn choose_velocity_fusion(&mut self) {
        let has_velocity = self.waiting.front().is_none_or(|fix| fix.has_velocity);
        let position = GnssControl::HPOS | GnssControl::VPOS;
        let control = if has_velocity {
            position | GnssControl::VEL
        } else {
            position
        };
        self.filter.params_mut().set_gps_control(control);
    }

    /// Reports the fix that the filter tested in its last update, if there is one, and any before it that
    /// it never got to.
    fn report_tested(&mut self, report: &mut dyn FnMut(MeasurementReport)) {
        let tested_at = self.filter.aid_src_gnss_pos().timestamp_sample;
        if tested_at == self.tested_at {
            return;
        }
        self.tested_at = tested_at;
        // It moves the time of a fix back by half a step.
        let reached = |fix: &Waiting| self.clock(fix.measured_at) <= tested_at + LONGEST_SAMPLE.0 / 2;
        let reached = self.waiting.iter().take_while(|fix| reached(fix)).count();
        let reached: Vec<Waiting> = self.waiting.drain(..reached).collect();
        if let Some((tested, lost)) = reached.split_last() {
            for fix in lost {
                report(report_of(
                    fix.measured_at,
                    MeasurementKind::GnssPosition,
                    &[Test::Unused],
                ));
            }
            self.report_tests(tested, report);
        }
    }

    /// Reports what became of `fix`, which the filter tested in its last update.
    fn report_tests(&self, fix: &Waiting, report: &mut dyn FnMut(MeasurementReport)) {
        let status = self.filter.control_status();
        let (position, height) = (self.filter.aid_src_gnss_pos(), self.filter.aid_src_gnss_hgt());
        let horizontal = Tested {
            innovation: &position.innovation,
            innovation_variance: &position.innovation_variance,
            measurement_variance: &position.observation_variance,
            fused: position.fused != 0,
            rejected: position.innovation_rejected != 0 && status.contains(ControlStatus::GNSS_POS),
        };
        let vertical = Tested {
            innovation: &[height.innovation],
            innovation_variance: &[height.innovation_variance],
            measurement_variance: &[height.observation_variance],
            // It does not look at the height of a fix that fails its checks.
            fused: height.fused != 0 && height.timestamp_sample == self.tested_at,
            rejected: height.innovation_rejected != 0
                && height.timestamp_sample == self.tested_at
                && status.contains(ControlStatus::GPS_HGT),
        };
        let tests = [horizontal.outcome(), vertical.outcome()];
        report(report_of(fix.measured_at, MeasurementKind::GnssPosition, &tests));

        if fix.has_velocity {
            let velocity = self.filter.aid_src_gnss_vel();
            let test = Tested {
                innovation: &velocity.innovation,
                innovation_variance: &velocity.innovation_variance,
                measurement_variance: &velocity.observation_variance,
                fused: velocity.fused != 0,
                rejected: velocity.innovation_rejected != 0 && status.contains(ControlStatus::GNSS_VEL),
            };
            report(report_of(
                fix.measured_at,
                MeasurementKind::GnssVelocity,
                &[test.outcome()],
            ));
        }
    }

    /// The newest that it has, or the start until its first fix has told it where it is.
    fn position_velocity_attitude(&self) -> (Vec3<Ecef>, Vec3<Ecef>, Rot<Body, Ecef>) {
        if !self.filter.global_origin_valid() {
            return (self.start.position, self.start.velocity, self.start.attitude);
        }
        let (latitude, longitude, height) = self.filter.lat_lon_alt();
        let place = Geodetic::from_degrees(latitude, longitude, f64::from(height));
        let to_ecef = place.ned_to_ecef();
        let velocity: Vec3<Ned> = vector(self.filter.velocity_ned());
        (place.to_ecef(), to_ecef * velocity, to_ecef * self.attitude())
    }

    fn attitude(&self) -> Rot<Body, Ned> {
        let [w, x, y, z] = self.filter.quaternion().map(f64::from);
        Rot::from_raw(UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z)))
    }
}

/// What an IMU measured in a time.
struct Motion {
    angle: Vec3<Body>,
    velocity: Vec3<Body>,
    seconds: f64,
}

/// What a receiver that works well reports besides the fix: its dilution of precision, that the fix is
/// three-dimensional, and the number of satellites. These are the values in the example of the crate. A
/// log has none of them, and EKF2 checks them before it begins to use the receiver.
const DILUTION: f32 = 1.0;
const FIX_TYPE: u8 = 3;
const SATELLITES: u8 = 16;

/// EKF2's account of a part of a fix, with a number for each axis.
struct Tested<'a> {
    innovation: &'a [f32],
    innovation_variance: &'a [f32],
    measurement_variance: &'a [f32],
    fused: bool,
    /// Whether it was used and found to be wrong. EKF2 also compares fixes that it does not use yet.
    rejected: bool,
}

impl Tested<'_> {
    /// What became of the part.
    ///
    /// EKF2 has no NIS, but the innovation of every axis with its variance, and tests each axis by itself.
    /// The NIS is the sum over the axes of the square of the one divided by the other, which leaves out the
    /// correlation between axes.
    fn outcome(&self) -> Test {
        // It says so if it set the state to the measurement: `resetAidSourceStatusZeroInnovation`.
        let adopted = self.innovation.iter().all(|innovation| *innovation == 0.0)
            && self.innovation_variance == self.measurement_variance;
        let axes = self.innovation.iter().zip(self.innovation_variance);
        let nis = axes
            .map(|(innovation, variance)| f64::from(*innovation).powi(2) / f64::from(*variance))
            .sum();
        let nis = (nis, self.innovation.len() as u8);
        match (self.fused, self.rejected) {
            (true, _) if adopted => Test::Adopted,
            (true, _) => Test::Accepted(nis),
            (false, true) => Test::Rejected(nis),
            (false, false) => Test::Unused,
        }
    }
}

fn components<F: Frame>(vector: Vec3<F>) -> [f32; 3] {
    vector.raw().cast::<f32>().into()
}

fn vector<F: Frame>(components: [f32; 3]) -> Vec3<F> {
    Vec3::from_raw(Vector3::from(components).cast())
}

fn diagonal(variances: [f32; 3]) -> Matrix3<f64> {
    Matrix3::from_diagonal(&Vector3::from(variances).cast())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_documented_defaults_are_those_of_px4() {
        let defaults = CONTENDER.documented_defaults;
        // EKF2_ACC_NOISE, EKF2_GYR_NOISE, EKF2_ACC_B_NOISE and EKF2_GYR_B_NOISE
        assert_eq!(per_step(defaults.accel_noise), 0.35);
        assert_eq!(per_step(defaults.gyro_noise), 0.015);
        assert_eq!(per_step(defaults.accel_bias_walk), 0.003);
        assert_eq!(per_step(defaults.gyro_bias_walk), 0.001);
    }

    #[test]
    fn the_nis_is_the_sum_over_the_axes() {
        let tested = Tested {
            innovation: &[3.0, -4.0],
            innovation_variance: &[9.0, 4.0],
            measurement_variance: &[1.0, 1.0],
            fused: true,
            rejected: false,
        };
        assert_eq!(tested.outcome(), Test::Accepted((5.0, 2)));
        let rejected = Tested {
            fused: false,
            rejected: true,
            ..tested
        };
        assert_eq!(rejected.outcome(), Test::Rejected((5.0, 2)));
    }

    #[test]
    fn a_fix_that_the_state_was_set_to_has_no_nis() {
        let tested = Tested {
            innovation: &[0.0],
            innovation_variance: &[4.0],
            measurement_variance: &[4.0],
            fused: true,
            rejected: false,
        };
        assert_eq!(tested.outcome(), Test::Adopted);
    }
}
