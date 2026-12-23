//! `fusion-nav`, a 15-state error-state Kalman filter in `f32`, with the settings that its authors ship.
//!
//! Two of its settings differ from the defaults, as its documentation says they should here:
//!
//! - [`Config::hold`] is off. It holds the vehicle where it is while there is no GNSS, and its guide says
//!   that "a car or a fixed-wing, which keeps moving without GNSS," should turn it off.
//! - [`Config::gravity`] is that of the start, from the function that the setting's documentation names.
//!
//! What it does by itself stays on: its gates, the adoption of a fix after a long lockout, the widening
//! for errors that persist from fix to fix, coasting over gaps, and its yaw estimator. That one changes a
//! heading that the GNSS velocity contradicts, but does nothing else for a filter that is given one.
//!
//! It takes a sample longer than [`Config::max_predict_dt`], 0.1 s, to be the end of a gap, and does not
//! use it. A log marks its gaps, and its long samples are measurements, so it gets those in parts.
//!
//! It navigates on a plane that touches the Earth at the start, without the Earth's rotation. Everything
//! that it gets and gives is along the axes of that plane.

use std::collections::VecDeque;

use fusion_nav::{
    Attitude, Body as NavBody, Config, Covariance, DeltaAngle, DeltaVelocity, ErrorState, Eskf, Fusion, Gate,
    GnssFusion, ImuNoise, ImuSample, Ned as NavNed, Position, PositionNoise, Propagation, Quaternion, STATES, Seconds,
    SigmaBounds, State, Timestamp, Velocity, VelocityNoise,
};
use strapdown::nalgebra::{Matrix3, Quaternion as RawQuaternion, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Angle, Length};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    Body, Ecef, Estimator, Frame, Geodetic, GnssFix, ImuIncrement, LatitudeLongitude, LinearVelocity, MeasurementKind,
    MeasurementReport, Micros, NavError, NavSolution, Ned, Quantity, Rot, SensorEvent, SensorSample, StartState,
    UnitOf, Vec3,
};

use super::{Contender, Navigator, Test, Tuning, fix_position, fix_velocity, parts, report_of};

/// fusion-nav, as its version 0.1.0 is published.
pub(super) const CONTENDER: Contender = Contender {
    name: "fusion-nav",
    // `ImuNoise::default`, which holds densities in the units of `Tuning`. A test compares them.
    documented_defaults: Tuning {
        accel_noise: 0.35,
        gyro_noise: 1.5e-2,
        accel_bias_walk: 2.2e-3,
        gyro_bias_walk: 1.1e-4,
        gnss_scale: 1.0,
    },
    start,
};

/// What its README and guide tell a caller to hold a receiver's accuracies to, in metres: these are the
/// README's own numbers. The height has no upper bound, because the guide leaves that out for an axis
/// that the receiver did not measure, and a log marks such a height with an accuracy of 1 km.
const HORIZONTAL_POSITION: SigmaBounds = SigmaBounds::new(0.5, 100.0);
const VERTICAL_POSITION: SigmaBounds = SigmaBounds::at_least(0.75);
/// The same for the velocity, in m/s, from the documentation of [`VelocityNoise::clamped`].
const HORIZONTAL_VELOCITY: SigmaBounds = SigmaBounds::at_least(0.3);
const VERTICAL_VELOCITY: SigmaBounds = SigmaBounds::at_least(0.45);

struct FusionNav {
    filter: Eskf,
    /// The axes that it navigates in: north, east and down at the start, wherever it is now.
    axes: Rot<Ned, Ecef>,
    gnss_scale: f64,
    /// The time of its state.
    time: Micros,
    /// When the IMU data resume after the last gap that began.
    resumes_at: Micros,
    /// Fixes that no IMU sample has reached yet, the oldest first.
    waiting: VecDeque<(Micros, GnssFix)>,
}

fn start(start: &StartState, tuning: &Tuning) -> Result<Box<dyn Navigator>, NavError> {
    let place = Geodetic::from_ecef(&start.position)?;
    let origin = fusion_nav::Geodetic::from_radians(
        place.latitude().get::<angle::radian>(),
        place.longitude().get::<angle::radian>(),
        place.height().get::<length::meter>(),
    );
    let mut filter = Eskf::new(config(tuning, origin.normal_gravity())).map_err(|_| NavError::Invalid {
        what: "the tuning, to fusion-nav",
    })?;
    let axes = place.ned_to_ecef();
    let attitude = axes.inverse() * start.attitude;
    let state = State {
        attitude: to_attitude(attitude),
        velocity: to_velocity(axes.inverse() * start.velocity),
        ..State::default()
    };
    // How well it takes itself to be aligned follows from the covariance, so there is nothing to do.
    let _ = filter
        .initialize_from(state, covariance(start, attitude), timestamp(start.time))
        .map_err(|_| NavError::Invalid {
            what: "the start state, to fusion-nav",
        })?;
    // Otherwise it would spend the first fix on placing the origin.
    if !filter.set_origin(origin) {
        return Err(NavError::Invalid {
            what: "the start position, to fusion-nav",
        });
    }
    Ok(Box::new(FusionNav {
        filter,
        axes,
        gnss_scale: tuning.gnss_scale,
        time: start.time,
        resumes_at: start.time,
        waiting: VecDeque::new(),
    }))
}

/// Its default settings but for the two that the module's documentation names.
///
/// [`ImuNoise`] documents its fields as the densities that a [`Tuning`] has, so they only change type.
fn config(tuning: &Tuning, gravity: f32) -> Config {
    Config {
        imu: ImuNoise {
            gyro_white: tuning.gyro_noise as f32,
            accel_white: tuning.accel_noise as f32,
            gyro_bias_walk: tuning.gyro_bias_walk as f32,
            accel_bias_walk: tuning.accel_bias_walk as f32,
        },
        gravity,
        hold: None,
        ..Config::default()
    }
}

/// The covariance of the start, in the order of [`ErrorState`].
///
/// Its attitude error is about the body axes and ours about north, east and down, so that block turns.
fn covariance(start: &StartState, attitude: Rot<Body, Ned>) -> Covariance {
    let sigmas = &start.sigmas;
    let to_ned = attitude.raw().to_rotation_matrix().into_inner();
    let about_ned = Vector3::new(sigmas.tilt.value, sigmas.tilt.value, sigmas.heading.value).map(|s| s * s);
    let about_body = to_ned.transpose() * Matrix3::from_diagonal(&about_ned) * to_ned;
    // In SI units, as the filter's own states are.
    let diagonal = [
        sigmas.position.value,
        sigmas.velocity.value,
        0.0,
        sigmas.accel_bias.value,
        sigmas.gyro_bias.value,
    ];
    let mut rows = [[0.0; STATES]; STATES];
    for (row, entries) in rows.iter_mut().enumerate() {
        entries[row] = (diagonal[row / 3] * diagonal[row / 3]) as f32;
    }
    let first = ErrorState::AttitudeX as usize;
    for row in 0..3 {
        for column in 0..3 {
            rows[first + row][first + column] = about_body[(row, column)] as f32;
        }
    }
    Covariance::from_rows(rows)
}

impl Estimator for FusionNav {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        match &event.sample {
            SensorSample::Imu(increment) => {
                for (time, part) in parts(event.measured_at, increment, self.longest_sample()) {
                    self.predict(time, &part)?;
                    self.fuse_waiting(report)?;
                }
                Ok(())
            }
            SensorSample::Gnss(fix) if self.is_last_chance(event.measured_at) => {
                self.fuse(event.measured_at, fix, report)
            }
            SensorSample::Gnss(fix) => {
                self.waiting.push_back((event.measured_at, *fix));
                Ok(())
            }
            // The filter itself sees a gap from the time of the sample that ends it.
            SensorSample::ImuGap { until } => {
                self.resumes_at = *until;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn solution(&self) -> NavSolution {
        let state = self.filter.state();
        let quaternion = state.attitude.body_to_ned();
        let quaternion = RawQuaternion::new(quaternion.w, quaternion.x, quaternion.y, quaternion.z);
        let attitude: Rot<Body, Ned> = Rot::from_raw(UnitQuaternion::new_normalize(quaternion.cast()));
        let variance = self.filter.attitude_variance();
        NavSolution {
            time: self.time,
            position: self.position(),
            velocity: self.axes * vector::<velocity::meter_per_second, _, _>(state.velocity.to_array()),
            attitude: self.axes * attitude,
            accel_bias: vector::<acceleration::meter_per_second_squared, _, _>(state.accel_bias.to_array()),
            gyro_bias: vector::<angular_velocity::radian_per_second, _, _>(state.gyro_bias.to_array()),
            position_covariance: self.block([
                ErrorState::PositionNorth,
                ErrorState::PositionEast,
                ErrorState::PositionDown,
            ]),
            velocity_covariance: self.block([
                ErrorState::VelocityNorth,
                ErrorState::VelocityEast,
                ErrorState::VelocityDown,
            ]),
            // Along the axes of its plane too: see `block`.
            attitude_covariance: strapdown::Covariance::from_si(Matrix3::from_diagonal(&Vector3::new(
                f64::from(variance.tilt_north),
                f64::from(variance.tilt_east),
                f64::from(variance.heading),
            ))),
        }
    }
}

impl Navigator for FusionNav {
    /// Whether it takes its horizontal position to be good to 5 m, its default bar.
    fn is_valid(&self) -> bool {
        self.filter.state().validity.horizontal_position
    }
}

impl FusionNav {
    /// The longest sample that it uses. It takes a longer one to be the end of a gap and coasts over it.
    fn longest_sample(&self) -> Micros {
        let seconds = self.filter.config().max_predict_dt.as_secs();
        Micros((f64::from(seconds) * 1e6) as u64)
    }

    fn predict(&mut self, time: Micros, increment: &ImuIncrement) -> Result<(), NavError> {
        let interval = Seconds::from_secs(increment.interval.as_seconds() as f32);
        let propagation = self.filter.predict(ImuSample {
            time: timestamp(time),
            delta_angle: DeltaAngle::<NavBody>::from_array(components::<angle::radian, _, _>(increment.angle)),
            angle_interval: interval,
            delta_velocity: DeltaVelocity::<NavBody>::from_array(components::<velocity::meter_per_second, _, _>(
                increment.velocity,
            )),
            velocity_interval: interval,
        });
        match propagation {
            // It coasts over a gap: at its velocity and attitude, and without using the sample.
            Propagation::Propagated | Propagation::Coasted { .. } => {
                self.time = time;
                Ok(())
            }
            Propagation::StateNotFinite => Err(NavError::NonFinite {
                what: "the state that fusion-nav predicted",
            }),
            _ => Err(NavError::Invalid {
                what: "an IMU sample, to fusion-nav",
            }),
        }
    }

    /// Whether a fix from `time` should not wait for the next IMU sample, because a gap comes first.
    ///
    /// The filter takes a fix from up to `max_predict_dt` after its state, and after a gap the fix may be
    /// older than the 0.3 s that it goes back.
    fn is_last_chance(&self, time: Micros) -> bool {
        let ahead = timestamp(time).since(timestamp(self.time));
        time < self.resumes_at && ahead <= self.filter.config().max_predict_dt
    }

    /// Gives the filter the fixes that the IMU data have reached, each at its own time.
    fn fuse_waiting(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        while let Some((time, fix)) = self.waiting.front().copied() {
            if time > self.time {
                break;
            }
            self.waiting.pop_front();
            self.fuse(time, &fix, report)?;
        }
        Ok(())
    }

    /// Fuses the position of a fix and then its velocity, in the order of its own examples.
    fn fuse(&mut self, time: Micros, fix: &GnssFix, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let position = fix_position(fix, self.gnss_scale)?;
        let place = position.place;
        let gates = self.filter.config().gates;
        let GnssFusion { horizontal, height } = self.filter.fuse_gnss_geodetic(
            timestamp(time),
            fusion_nav::Geodetic::from_radians(
                place.latitude().get::<angle::radian>(),
                place.longitude().get::<angle::radian>(),
                place.height().get::<length::meter>(),
            ),
            PositionNoise::clamped(
                position.horizontal_sigma as f32,
                position.vertical_sigma as f32,
                HORIZONTAL_POSITION,
                VERTICAL_POSITION,
            ),
            Position::zero(),
        );
        let tests = [
            test(horizontal, gates.gnss_position, 2),
            test(height, gates.gnss_height, 1),
        ];
        report(report_of(time, MeasurementKind::GnssPosition, &tests));

        let Some(velocity) = fix_velocity(fix, self.gnss_scale)? else {
            return Ok(());
        };
        // The receiver's north, east and down are those of where it is.
        let along_axes = self.axes.inverse() * (place.ned_to_ecef() * velocity.velocity);
        let fusion = self.filter.fuse_gnss_velocity(
            timestamp(time),
            to_velocity(along_axes),
            VelocityNoise::clamped(
                velocity.horizontal_sigma as f32,
                // The way that its documentation has for a velocity without a vertical part.
                velocity.vertical_sigma.unwrap_or(NOT_MEASURED) as f32,
                HORIZONTAL_VELOCITY,
                VERTICAL_VELOCITY,
            ),
            Position::zero(),
        );
        let degrees_of_freedom = if velocity.vertical_sigma.is_some() { 3 } else { 2 };
        let tests = [test(fusion, gates.gnss_velocity, degrees_of_freedom)];
        report(report_of(time, MeasurementKind::GnssVelocity, &tests));
        Ok(())
    }

    /// Where it is, or not a number if it can't say, or if what it says is not a place on the Earth.
    fn position(&self) -> Vec3<Ecef, strapdown::Position> {
        let place = self.filter.geodetic_position().and_then(|place| {
            Geodetic::new(
                LatitudeLongitude {
                    latitude: Angle::new::<angle::radian>(place.latitude_rad()),
                    longitude: Angle::new::<angle::radian>(place.longitude_rad()),
                },
                Length::new::<length::meter>(place.height()),
            )
            .ok()
        });
        place.map_or_else(|| Vec3::from_si(Vector3::repeat(f64::NAN)), |place| place.to_ecef())
    }

    /// The covariance of three of its states, in SI units. The caller's type says what they measure.
    ///
    /// They are along the axes of its plane, which are taken here for north, east and down where it is.
    fn block<Q: Quantity>(&self, states: [ErrorState; 3]) -> strapdown::Covariance<Ned, Q> {
        let covariance = self.filter.covariance();
        let element = |row: usize, column: usize| f64::from(covariance.get(states[row], states[column]));
        strapdown::Covariance::from_si(Matrix3::from_fn(element))
    }
}

/// The standard deviation of a vertical velocity that the receiver did not measure, in m/s.
const NOT_MEASURED: f64 = 100.0;

/// What became of a part of a fix with `degrees_of_freedom` numbers, which `gate` tested.
///
/// The filter's test ratio is the normalised innovation squared divided by the gate's threshold
/// (its equation 38), so multiplying it by that threshold gives the NIS back. Its own replay does the
/// same. A part that was adopted outright was not compared with anything.
fn test<const M: usize>(fusion: Fusion, gate: Gate<M>, degrees_of_freedom: u8) -> Test {
    let nis = |ratio: f32| (f64::from(ratio) * f64::from(gate.threshold()), degrees_of_freedom);
    match fusion {
        Fusion::Accepted { test_ratio } => Test::Accepted(nis(test_ratio)),
        Fusion::Rejected { test_ratio } => Test::Rejected(nis(test_ratio)),
        Fusion::Reset => Test::Adopted,
        _ => Test::Unused,
    }
}

const fn timestamp(time: Micros) -> Timestamp {
    Timestamp::from_micros(time.0)
}

/// The components of `vector` in the unit `U`, which must be the one that the filter documents.
fn components<U: UnitOf<Q>, F: Frame, Q: Quantity>(vector: Vec3<F, Q>) -> [f32; 3] {
    vector.get::<U>().cast::<f32>().into()
}

/// The vector with `components` in the unit `U`, which must be the one that the filter documents.
fn vector<U: UnitOf<Q>, F: Frame, Q: Quantity>(components: [f32; 3]) -> Vec3<F, Q> {
    Vec3::from_si(Vector3::from(components.map(f64::from)).map(U::to_si))
}

fn to_velocity(velocity: Vec3<Ned, LinearVelocity>) -> Velocity<NavNed> {
    Velocity::from_array(components::<velocity::meter_per_second, _, _>(velocity))
}

fn to_attitude(attitude: Rot<Body, Ned>) -> Attitude {
    let quaternion = attitude.raw().cast::<f32>();
    Attitude::from_body_to_ned(Quaternion {
        w: quaternion.w,
        x: quaternion.i,
        y: quaternion.j,
        z: quaternion.k,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_documented_defaults_are_those_of_its_configuration() {
        let gravity = Config::default().gravity;
        let expected = Config {
            hold: None,
            ..Config::default()
        };
        assert_eq!(config(&CONTENDER.documented_defaults, gravity), expected);
    }

    #[test]
    fn a_test_ratio_becomes_the_nis_again() {
        let gates = Config::default().gates;
        // The quantiles of chi-squared at 99.9 %, for two numbers and for one.
        let horizontal = test(Fusion::Accepted { test_ratio: 0.5 }, gates.gnss_position, 2);
        let Test::Accepted((nis, 2)) = horizontal else {
            panic!("{horizontal:?}")
        };
        assert!((nis - 0.5 * 13.816).abs() < 1e-3, "{nis}");
        let height = test(Fusion::Rejected { test_ratio: 2.0 }, gates.gnss_height, 1);
        let Test::Rejected((nis, 1)) = height else {
            panic!("{height:?}")
        };
        assert!((nis - 2.0 * 10.828).abs() < 1e-3, "{nis}");
    }
}
