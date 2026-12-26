//! EKF2, the estimator of the PX4 autopilot, through the `ekf2` crate.
//!
//! Its settings are the defaults of PX4's parameters `EKF2_...`, as they were in the version of PX4 that
//! the crate contains. PX4 documents those and applies them when it boots. The crate starts from the
//! initial values in PX4's C++ instead, which are different for some, so [`apply_firmware_defaults`] sets
//! these. Two others that apply here are left as the crate has them: `EKF2_DELAY_MAX` is 110 ms instead of
//! 200 ms, and `EKF2_GPS_CHECK` is 1045 instead of 2047, which leaves out the checks of the dilution, the
//! accuracy of the height, drift, speed and spoofing. On the recording in this repository
//! (`crates/strapdown-cli/tests/fixtures/test_data.csv`), before its first and last ten minutes were cut
//! off, PX4's values would change no error by more than 1 %. The only other changes are what the data call for:
//!
//! - The GNSS delay is 0 instead of 110 ms, because a log has the time at which each fix was taken.
//! - The accuracy that the receiver must claim for ten seconds before EKF2 begins to use it is 50 m
//!   instead of 3 m, and 5 m/s instead of 0.5 m/s. A phone that states 4 m would never pass. These are
//!   the limit that EKF2 itself has once it flies, and the largest value that PX4 documents.
//! - It is told that it flies, because it otherwise takes the vehicle to stand on the ground, and does not
//!   let its yaw estimator run.
//!
//! It levels itself by the accelerometer, and has no way to be told its tilt. Its first heading can come
//! from two sources, and each does well where the other does badly, so there are two contenders. What
//! follows is from simulated drives with every fix for two minutes and then one every 5 s, or outages:
//!
//! - `EKF2` finds it by its yaw estimator (EKF-GSF), from the GNSS velocity once the vehicle accelerates.
//!   PX4's guide says to rely on that without a magnetometer. It never got lost where the vehicle turned
//!   sharply or weaved. On a road without a sharp turn it did in 53 of 64 runs: the estimator settled on a
//!   wrong heading and was sure of it, and the filter kept resetting itself to that.
//! - `EKF2+heading` is told the heading of the start and its uncertainty, as the other filters are. It never
//!   got lost with a heading less than 78 degrees off, on any of the roads. With one that was 100 to 117
//!   degrees off it did in half of the runs, also where the vehicle turned sharply.
//!
//! Three things follow from its design or its code, not from this adapter:
//!
//! - It has to stand still, or nearly, while it levels itself. Started in the middle of a hard manoeuvre
//!   it can stay lost.
//! - It is made for more fixes than a phone gives: `GNSS_MAX_INTERVAL` in its `common.h`, the "maximum
//!   allowable time interval between GNSS measurements", is 0.5 s. With one a second or fewer it restarts
//!   its use of the height at each fix, so it does not smooth that.
//! - Its position lags behind when the vehicle goes north or south. The crate's copy of PX4 calculates the
//!   radius of the Earth along a meridian with a wrong power (`LatLonAlt::computeRadiiOfCurvature`), 0.25 %
//!   too large at a latitude of 38 degrees, 0.34 % at 45 and 0.5 % at 60. At 25 m/s due north it trails by
//!   0.5 to 0.8 m, which adds up to 0.2 m to the median error with a fix every 5 s. Without fixes it goes on
//!   growing: see [`RIVALS`](crate::comparison::RIVALS) for what that does to the comparison. PX4 corrected
//!   this on 2026-10-14 (pull request 29171 of PX4-Autopilot). The crate, at 0.2.0, does not have that yet.
//!
//! `EKF2, all` also gets the barometer, the magnetometer and the airspeed sensor, with these settings:
//!
//! - For the barometer and the magnetometer, they are PX4's defaults. It finds its heading with the
//!   magnetometer, as it does on a vehicle, so it isn't told that of the start.
//! - For the airspeed they are what PX4 sets on every plane (`rc.fw_defaults`): it uses an airspeed above
//!   8 m/s, and takes the plane not to slip sideways. With the two it estimates the wind.
//! - A log doesn't say whether a vehicle flies on its wings, which PX4 tells EKF2. So that is taken to be so
//!   while the airspeed is above 8 m/s, and never without an airspeed sensor. That costs it nothing: as long as
//!   it has no airspeed, EKF2 corrects only its wind by the sideslip (`Ekf::fuseSideslip`).
//!
//! What it does by itself stays on: its gates, its resets, its yaw estimator and its use of gravity
//! while it has no position.

use std::collections::VecDeque;
use std::f64::consts::PI;

use ::ekf2::types::{AirspeedSample, BaroSample, GnssSample, ImuSample, MagSample};
use ::ekf2::{
    ControlStatus, Ekf, EkfConfig, EkfError, GnssControl, HeightReference, ImuControl, MagCheckControl, SolnStatus,
};
use strapdown::nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3, Vector4};
use strapdown::uom::si::f64::{Angle, Length, Pressure};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, mass_density, pressure, velocity,
};
use strapdown::{
    AngularRate, Body, Covariance, Ecef, Estimator, Geodetic, GnssFix, ImuIncrement, LatitudeLongitude,
    LinearAcceleration, LinearVelocity, MeasurementKind, MeasurementReport, Micros, NavError, NavSolution, Ned,
    Position, Quantity, Rot, SensorEvent, SensorSample, StartState, Vec3, pressure_height, standard_atmosphere,
};

use super::{Contender, Navigator, Test, Tuning, components, fix_position, fix_velocity, parts, report_of, vector};
use crate::degradation::Degradation;

/// PX4's EKF2, in the version that `ekf2` 0.2.0 contains, which finds its heading by itself.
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
        degradation: Degradation::NONE,
        moves_nose_first: false,
    },
    start: |start, tuning| Ok(Box::new(Ekf2::new(start, tuning)?)),
};

/// The same filter, told the heading of the start and how uncertain that is.
pub(super) const CONTENDER_TOLD_HEADING: Contender = Contender {
    name: "EKF2+heading",
    start: |start, tuning| {
        let mut ekf2 = Ekf2::new(start, tuning)?;
        let to_ned = Geodetic::from_ecef(&start.position)?.ned_to_ecef().inverse();
        ekf2.untold = Some(to_ned * start.attitude);
        Ok(Box::new(ekf2))
    },
    ..CONTENDER
};

/// The same filter as [`CONTENDER`], with every sensor that a log can have. It has been running when the log begins, as
/// in a vehicle, and knows as much of the start as strapdown is told: see [`Ekf2::lead_in`].
pub(super) const WITH_EVERY_SENSOR: Contender = Contender {
    name: "EKF2, all",
    start: |start, tuning| {
        let mut ekf2 = Ekf2::new(start, tuning)?;
        apply_sensor_defaults(&mut ekf2.filter);
        ekf2.uses_every_sensor = true;
        ekf2.lead_in()?;
        Ok(Box::new(ekf2))
    },
    ..CONTENDER
};

/// The airspeed from which on it is used, in m/s: `EKF2_ARSP_THR` of a plane.
const LEAST_AIRSPEED: f32 = 8.0;

/// The density of the air at sea level that an equivalent airspeed is for, in kg/m^3.
const SEA_LEVEL_DENSITY: f64 = 1.225;

/// The time between EKF2's predictions, `EKF2_PREDICT_US`.
pub(crate) const STEP: Micros = Micros(10_000);

/// The longest IMU sample that EKF2 takes as it is. It would cut the interval of a longer one to this, as
/// if the rest of the time had not passed.
const LONGEST_SAMPLE: Micros = Micros(20_000);

/// What its clock shows at the start. It takes a time of 0 for "never", and before the start there is [`LEAD_IN`].
const CLOCK_AT_START: u64 = 1_000_000 + LEAD_IN.0;

/// For how long before the start [`Ekf2::lead_in`] runs it.
const LEAD_IN: Micros = Micros(10_000_000);

/// The time between the fixes of the lead-in.
const LEAD_IN_FIXES: Micros = Micros(200_000);

/// For how long the receiver has to pass its checks before EKF2 uses it, in the lead-in and after it.
const HEALTHY_IN_LEAD_IN: Micros = Micros(1_000_000);
const HEALTHY: Micros = Micros(10_000_000);

/// How much further back than the latest fix its buffers reach, in ms.
const DELAY_MARGIN: f32 = 100.0;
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
    /// The attitude of the start, turned on with the gyroscope since then, until the filter has been told
    /// its heading. `None` if it finds that by itself.
    untold: Option<Rot<Body, Ned>>,
    /// Whether it uses more than the IMU and GNSS.
    uses_every_sensor: bool,
}

struct Waiting {
    measured_at: Micros,
    has_velocity: bool,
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

/// PX4's four noise parameters for `tuning`, each with its name and its unit.
pub(crate) fn px4_settings(tuning: &Tuning) -> [(&'static str, &'static str, f32); 4] {
    [
        ("EKF2_ACC_NOISE", "m/s²", per_step(tuning.accel_noise)),
        ("EKF2_GYR_NOISE", "rad/s", per_step(tuning.gyro_noise)),
        ("EKF2_ACC_B_NOISE", "m/s³", per_step(tuning.accel_bias_walk)),
        ("EKF2_GYR_B_NOISE", "rad/s²", per_step(tuning.gyro_bias_walk)),
    ]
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

/// The same as [`apply_firmware_defaults`] for the barometer, the magnetometer and the airspeed sensor of a plane.
fn apply_sensor_defaults(filter: &mut Ekf) {
    let mut params = filter.params_mut();
    // EKF2_BARO_NOISE
    params.set_baro_noise(3.5);
    // EKF2_MAG_CHECK
    params.set_mag_check_mask(MagCheckControl::STRENGTH);
    // EKF2_WIND_NSD
    params.set_wind_nsd(0.05);
    // EKF2_ARSP_THR and EKF2_FUSE_BETA, which do nothing without an airspeed sensor.
    params.set_airspeed_fusion_threshold_m_s(LEAST_AIRSPEED);
    params.set_sideslip_fusion_enabled(true);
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
            sample if self.uses_every_sensor => self.give_other(event.measured_at, sample),
            _ => Ok(()),
        }
    }

    fn solution(&self) -> NavSolution {
        let (accel_bias, gyro_bias) = self.biases();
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
    /// Whether it does not take its horizontal position for lost, which it does after about 5 s without a
    /// measurement of position or velocity. How large the uncertainty is plays no part.
    ///
    /// `global_position_valid` would ask the same of the height, which no score here is about.
    fn is_valid(&self) -> bool {
        self.filter.soln_status().contains(SolnStatus::POS_HORIZ_ABS)
    }
}

/// EKF2 with buffers for fixes that are as late as `delay`. They can't grow later.
fn with_room_for(delay: Micros) -> Result<Ekf<'static>, EkfError> {
    if delay == Micros(0) {
        return Ekf::new();
    }
    Ekf::with_config(EkfConfig {
        predict_interval_us: STEP.0 as i32,
        delay_max_ms: (delay.as_seconds() * 1e3) as f32 + DELAY_MARGIN,
    })
}

impl Ekf2 {
    fn new(start: &StartState, tuning: &Tuning) -> Result<Self, NavError> {
        let mut filter = with_room_for(tuning.degradation.gnss_delay).map_err(|_| NavError::Invalid {
            what: "the memory for EKF2",
        })?;
        apply_firmware_defaults(&mut filter);
        let mut params = filter.params_mut();
        let [accel_noise, gyro_noise, accel_bias_noise, gyro_bias_noise] =
            px4_settings(tuning).map(|(_, _, setting)| setting);
        params.set_accel_noise(accel_noise);
        params.set_gyro_noise(gyro_noise);
        params.set_accel_bias_noise(accel_bias_noise);
        params.set_gyro_bias_noise(gyro_bias_noise);
        params.set_gps_delay_ms(0.0);
        params.set_required_eph_m(50.0);
        params.set_required_sacc_m_s(5.0);
        filter.set_in_air_status(true);
        Ok(Self {
            filter,
            gnss_scale: tuning.gnss_scale,
            start: *start,
            time: start.time,
            resumes_at: start.time,
            waiting: VecDeque::new(),
            tested_at: 0,
            untold: None,
            uses_every_sensor: false,
        })
    }

    /// Runs the filter for the [`LEAD_IN`] before the start, up to the state that it is to start from.
    ///
    /// A log begins shortly before a take-off, or in the air. In a vehicle, EKF2 has levelled itself, checked the receiver
    /// and found its heading long before. Here it gets what the sensors would have measured if the vehicle had come to its
    /// start straight ahead, at the velocity and the attitude that it has there, and is told the heading. Then it forgets
    /// what it learned about the biases of the IMU, because this one has none.
    fn lead_in(&mut self) -> Result<(), NavError> {
        let start = self.start;
        let to_ned = Geodetic::from_ecef(&start.position)?.ned_to_ecef().inverse();
        let attitude = to_ned * start.attitude;
        self.untold = Some(attitude);
        self.filter
            .set_min_required_gps_health_time(HEALTHY_IN_LEAD_IN.0 as u32);
        let up = Vec3::north_east_down::<acceleration::meter_per_second_squared>(0.0, 0.0, -GRAVITY);
        let still = ImuIncrement {
            angle: Vec3::zeros(),
            velocity: (attitude.inverse() * up) * STEP.as_time(),
            interval: STEP,
        };
        for time in (0..LEAD_IN.0).step_by(STEP.0 as usize).map(|passed| LEAD_IN.0 - passed) {
            if time.is_multiple_of(LEAD_IN_FIXES.0) {
                self.give_before_start(Micros(time), to_ned)?;
            }
            let end = CLOCK_AT_START - time + STEP.0;
            self.give_imu(end, &still);
            if self.filter.update() {
                self.tell_heading();
            }
        }
        self.untold = None;
        self.filter.reset_gyro_bias();
        self.filter.reset_accel_bias();
        self.filter.set_min_required_gps_health_time(HEALTHY.0 as u32);
        Ok(())
    }

    /// Gives the filter the fix that there would have been this long `before` the start, as sure as the start is.
    fn give_before_start(&mut self, before: Micros, to_ned: Rot<Ecef, Ned>) -> Result<(), NavError> {
        let start = self.start;
        let place = Geodetic::from_ecef(&(start.position - start.velocity * before.as_time()))?;
        let velocity = components::<velocity::meter_per_second, _, _>(to_ned * start.velocity);
        self.filter.set_gps_data(&GnssSample::new(
            CLOCK_AT_START - before.0,
            place.latitude().get::<angle::degree>(),
            place.longitude().get::<angle::degree>(),
            place.height().get::<length::meter>() as f32,
            velocity,
            start.sigmas.position.get::<length::meter>() as f32,
            start.sigmas.position.get::<length::meter>() as f32,
            start.sigmas.velocity.get::<velocity::meter_per_second>() as f32,
            DILUTION,
            FIX_TYPE,
            SATELLITES,
        ));
        Ok(())
    }

    /// Gives the filter an IMU sample that ends at `end` on its clock.
    fn give_imu(&mut self, end: u64, motion: &ImuIncrement) {
        let seconds = motion.interval.as_seconds() as f32;
        self.filter.set_imu_data(&ImuSample::new(
            end,
            components::<angle::radian, _, _>(motion.angle),
            components::<velocity::meter_per_second, _, _>(motion.velocity),
            seconds,
            seconds,
        ));
    }

    /// Gives the filter an IMU sample that ends at `time`, in parts if it is too long for it.
    fn predict(&mut self, time: Micros, increment: &ImuIncrement, report: &mut dyn FnMut(MeasurementReport)) {
        let longest = if increment.interval <= LONGEST_SAMPLE {
            LONGEST_SAMPLE
        } else {
            STEP
        };
        for (end, part) in parts(time, increment, longest) {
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
            let duration = interval.as_time();
            let up = Vec3::north_east_down::<acceleration::meter_per_second_squared>(0.0, 0.0, -GRAVITY);
            let up = self.attitude().inverse() * up;
            let (accel_bias, gyro_bias) = self.biases();
            let still = ImuIncrement {
                angle: gyro_bias * duration,
                velocity: (up + accel_bias) * duration,
                interval,
            };
            self.step(Micros(self.time.0 + interval.0), &still, report);
        }
    }

    fn step(&mut self, end: Micros, motion: &ImuIncrement, report: &mut dyn FnMut(MeasurementReport)) {
        self.choose_velocity_fusion();
        self.give_imu(self.clock(end), motion);
        self.time = end;
        if let Some(attitude) = &mut self.untold {
            *attitude = *attitude * Rot::from_raw(UnitQuaternion::from_scaled_axis(*motion.angle.si()));
        }
        if self.filter.update() {
            self.tell_heading();
            self.report_tested(report);
        }
    }

    /// Tells the filter its heading, if it is to be told, once it has levelled itself and begun to use the
    /// receiver.
    ///
    /// While it levels itself it fuses its own heading again and again, as if that were a measurement good
    /// to 2 degrees (`controlZeroInnovationHeadingUpdate`). Told before that is over, it would soon take
    /// the heading of the start to be that good. Later it does so only while its uncertainty is above some
    /// 17 degrees, which is therefore the most that it keeps for longer than a second.
    ///
    /// The heading is that of the newest sample, and the filter sets it at its delayed time, about 0.1 s
    /// before. In a turn of 30 degrees a second that is 3 degrees, little beside the uncertainty of a start.
    fn tell_heading(&mut self) {
        let status = self.filter.control_status();
        if !status.contains(ControlStatus::TILT_ALIGN) || !self.filter.global_origin_valid() {
            return;
        }
        // If it took so long that it has found its heading by itself, that is the better one.
        if let Some(attitude) = self.untold.take()
            && !status.contains(ControlStatus::YAW_ALIGN)
        {
            let heading = attitude.roll_pitch_heading().heading.get::<angle::radian>();
            // The second number is called an accuracy, but it is used as a variance.
            let variance = self.start.sigmas.heading.get::<angle::radian>().powi(2);
            self.filter
                .reset_heading_to_external_observation(heading as f32, variance as f32);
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
            let components = components::<velocity::meter_per_second, _, _>(velocity.velocity);
            (components, velocity.horizontal_sigma)
        });
        self.filter.set_gps_data(&GnssSample::new(
            self.clock(time),
            position.place.latitude().get::<angle::degree>(),
            position.place.longitude().get::<angle::degree>(),
            position.place.height().get::<length::meter>() as f32,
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

    /// Gives the filter what a sensor besides the IMU and GNSS measured, if it knows that sensor.
    fn give_other(&mut self, time: Micros, sample: &SensorSample) -> Result<(), NavError> {
        let time = self.clock(time);
        match sample {
            SensorSample::Baro(baro) => {
                // A pressure that no height has is a fault of the sensor. PX4 doesn't give EKF2 such samples.
                if let Ok(height) = pressure_height(baro.pressure) {
                    let height = height.get::<length::meter>() as f32;
                    self.filter.set_baro_data(&BaroSample::new(time, height));
                }
            }
            SensorSample::Mag(mag) => {
                let field = components::<magnetic_flux_density::gauss, _, _>(mag.field);
                self.filter.set_mag_data(&MagSample::new(time, field));
            }
            SensorSample::Airspeed(airspeed) => self.give_airspeed(time, airspeed.dynamic_pressure)?,
            _ => {}
        }
        Ok(())
    }

    /// Gives the filter the airspeed that this pressure stands for, at `time` on its clock.
    fn give_airspeed(&mut self, time: u64, dynamic_pressure: Pressure) -> Result<(), NavError> {
        let height = Geodetic::from_ecef(&self.solution().position)?.height();
        let density = standard_atmosphere(height)?
            .density
            .get::<mass_density::kilogram_per_cubic_meter>();
        // Noise can make it negative at a low airspeed.
        let pressure = dynamic_pressure.get::<pressure::pascal>().max(0.0);
        let airspeed = (2.0 * pressure / density).sqrt() as f32;
        self.filter.set_is_fixed_wing(airspeed > LEAST_AIRSPEED);
        let true_over_equivalent = (SEA_LEVEL_DENSITY / density).sqrt() as f32;
        self.filter
            .set_airspeed_data(&AirspeedSample::new(time, airspeed, true_over_equivalent));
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

    /// The newest that it has, or the start until its first fix has told it where it is. Not a number
    /// throughout if what it gives is not finite.
    fn position_velocity_attitude(&self) -> (Vec3<Ecef, Position>, Vec3<Ecef, LinearVelocity>, Rot<Body, Ecef>) {
        if !self.filter.global_origin_valid() {
            return (self.start.position, self.start.velocity, self.start.attitude);
        }
        let (latitude, longitude, height) = self.filter.lat_lon_alt();
        let Some((place, to_ecef)) = place_and_axes(latitude, longitude, f64::from(height)) else {
            let nowhere = Vector3::repeat(f64::NAN);
            let attitude = UnitQuaternion::new_unchecked(Quaternion::from_vector(Vector4::repeat(f64::NAN)));
            return (Vec3::from_si(nowhere), Vec3::from_si(nowhere), Rot::from_raw(attitude));
        };
        let velocity = vector::<velocity::meter_per_second, Ned, _>(self.filter.velocity_ned());
        (place.to_ecef(), to_ecef * velocity, to_ecef * self.attitude())
    }

    /// Those of the accelerometer and the gyroscope.
    fn biases(&self) -> (Vec3<Body, LinearAcceleration>, Vec3<Body, AngularRate>) {
        (
            vector::<acceleration::meter_per_second_squared, Body, _>(self.filter.accel_bias()),
            vector::<angular_velocity::radian_per_second, Body, _>(self.filter.gyro_bias()),
        )
    }

    fn attitude(&self) -> Rot<Body, Ned> {
        let [w, x, y, z] = self.filter.quaternion().map(f64::from);
        Rot::from_raw(UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z)))
    }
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

/// The covariance with these variances, which are in SI units, and without any correlation.
fn diagonal<Q: Quantity>(variances: [f32; 3]) -> Covariance<Ned, Q> {
    Covariance::from_si(Matrix3::from_diagonal(&Vector3::from(variances).cast()))
}

/// The place that EKF2 gives, and the turn from its north, east and down to the Earth-fixed axes. `None`
/// if a number is not finite.
///
/// EKF2 counts its latitude on over a pole, up to 180 degrees either way. Such a latitude is the point as
/// far short of 180 degrees on the opposite meridian, where north and east are the other way round.
fn place_and_axes(
    latitude_degrees: f64,
    longitude_degrees: f64,
    height_meters: f64,
) -> Option<(Geodetic, Rot<Ned, Ecef>)> {
    let past_a_pole = latitude_degrees.abs() > 90.0;
    let (latitude, longitude) = if past_a_pole {
        (
            180_f64.copysign(latitude_degrees) - latitude_degrees,
            longitude_degrees + 180.0,
        )
    } else {
        (latitude_degrees, longitude_degrees)
    };
    let place = Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(latitude),
            longitude: Angle::new::<angle::degree>(longitude),
        },
        Length::new::<length::meter>(height_meters),
    )
    .ok()?;
    let mut axes = place.ned_to_ecef();
    if past_a_pole {
        axes = Rot::from_raw(axes.raw() * UnitQuaternion::from_axis_angle(&Vector3::z_axis(), PI));
    }
    Some((place, axes))
}

#[cfg(test)]
mod tests {
    use strapdown::uom::si::f64::{Acceleration, AngularVelocity, MagneticFluxDensity, Velocity};
    use strapdown::uom::si::{angular_velocity, magnetic_flux_density};
    use strapdown::{RollPitchHeading, StartBiases, StartSigmas};

    use super::*;

    #[test]
    fn the_documented_defaults_are_those_of_px4() {
        let settings = px4_settings(&CONTENDER.documented_defaults).map(|(name, _, setting)| (name, setting));
        let documented = [
            ("EKF2_ACC_NOISE", 0.35),
            ("EKF2_GYR_NOISE", 0.015),
            ("EKF2_ACC_B_NOISE", 0.003),
            ("EKF2_GYR_B_NOISE", 0.001),
        ];
        assert_eq!(settings, documented);
    }

    #[test]
    fn nothing_is_known_of_the_biases_at_the_start() {
        let place = LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(40.0),
            longitude: Angle::new::<angle::degree>(-75.0),
        };
        let place = Geodetic::new(place, Length::new::<length::meter>(100.0)).unwrap();
        let attitude = RollPitchHeading {
            roll: Angle::new::<angle::degree>(3.0),
            pitch: Angle::new::<angle::degree>(-5.0),
            heading: Angle::new::<angle::degree>(70.0),
        };
        let start = StartState {
            time: Micros(5_000_000),
            position: place.to_ecef(),
            velocity: Vec3::zeros(),
            attitude: place.ned_to_ecef() * Rot::<Body, Ned>::from_roll_pitch_heading(attitude),
            biases: StartBiases::default(),
            sigmas: StartSigmas {
                position: Length::new::<length::meter>(1.0),
                velocity: Velocity::new::<velocity::meter_per_second>(1.0),
                tilt: Angle::new::<angle::radian>(0.05),
                heading: Angle::new::<angle::radian>(0.3),
                accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.3),
                gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(0.01),
                baro_bias: Length::new::<length::meter>(100.0),
                mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(10.0),
            },
        };
        let mut ekf2 = Ekf2::new(&start, &WITH_EVERY_SENSOR.documented_defaults).unwrap();
        ekf2.lead_in().unwrap();
        assert_eq!([ekf2.filter.gyro_bias(), ekf2.filter.accel_bias()], [[0.0; 3]; 2]);
    }

    /// EKF2 counts on past 90 degrees when it crosses a pole.
    #[test]
    fn a_latitude_past_a_pole_is_the_same_point_with_the_same_axes() {
        let (place, axes) = place_and_axes(91.0, 10.0, 100.0).unwrap();
        assert!((place.latitude().get::<angle::degree>() - 89.0).abs() < 1e-12);
        assert!((place.longitude().get::<angle::degree>() - 190.0).abs() < 1e-12);
        // North, east and down at 91 degrees, as Groves eq. 2.150 has them for any latitude.
        let (sin_latitude, cos_latitude) = 91_f64.to_radians().sin_cos();
        let (sin_longitude, cos_longitude) = 10_f64.to_radians().sin_cos();
        let expected = [
            [
                -sin_latitude * cos_longitude,
                -sin_latitude * sin_longitude,
                cos_latitude,
            ],
            [-sin_longitude, cos_longitude, 0.0],
            [
                -cos_latitude * cos_longitude,
                -cos_latitude * sin_longitude,
                -sin_latitude,
            ],
        ];
        let turned = axes.raw().to_rotation_matrix();
        for (axis, components) in expected.iter().enumerate() {
            assert!((turned.matrix().column(axis) - Vector3::from_row_slice(components)).norm() < 1e-12);
        }
    }

    #[test]
    fn a_latitude_short_of_a_pole_is_left_alone() {
        let (place, axes) = place_and_axes(-45.0, 10.0, 100.0).unwrap();
        assert_eq!(place.latitude(), Angle::new::<angle::degree>(-45.0));
        assert_eq!(axes.raw(), place.ned_to_ecef().raw());
        assert!(place_and_axes(45.0, 10.0, f64::NAN).is_none());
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
