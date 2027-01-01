use std::vec::Vec;

use core::f64::consts::PI;

use nalgebra::{Rotation2, Vector2, Vector3};
use uom::si::angle::{degree, radian};
use uom::si::angular_velocity::radian_per_second;
use uom::si::f64::{Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use uom::si::length::meter;
use uom::si::magnetic_flux_density::microtesla;
use uom::si::velocity::meter_per_second;

use super::{PlanarConfig, PlanarMagnetometer, PlanarNavigator, PlanarPose, PlanarStart};
use crate::planar::state::PlanarState;
use crate::{
    Covariance, Estimator, FixVelocity, GateConfig, GaussMarkov, Geodetic, GnssFix, HeadingFix, HealthLimits,
    ImuIncrement, LatitudeLongitude, MagSample, MeasurementKind, MeasurementReport, Micros, NavError, NavHealth,
    NavQuantity, Observer, OdometrySample, Outcome, PositionFix, Reading, SensorEvent, SensorSample, SourceId,
    TangentPlane, Vec3, VelocityFix,
};

const WHEELS: SourceId = SourceId(1);
const CEILING: SourceId = SourceId(2);
const STEP: u64 = 10_000;

fn plane() -> TangentPlane {
    let place = LatitudeLongitude {
        latitude: Angle::new::<degree>(45.0),
        longitude: Angle::new::<degree>(10.0),
    };
    TangentPlane::new(Geodetic::new(place, Length::new::<meter>(100.0)).unwrap())
}

/// Drives a circle at constant speed, from the origin to the north.
#[derive(Clone, Copy)]
struct Circle {
    speed: f64,
    turn_rate: f64,
}

const CIRCLE: Circle = Circle {
    speed: 0.5,
    turn_rate: 0.4,
};

impl Circle {
    fn at(self, time: Micros) -> PlanarState {
        let start = PlanarState {
            forward: self.speed,
            turn_rate: self.turn_rate,
            ..PlanarState::default()
        };
        start.after(time.as_seconds(), 1.0)
    }

    fn point(self, time: Micros, lever_arm: Vector2<f64>) -> Vector2<f64> {
        let state = self.at(time);
        state.position() + state.to_plane() * lever_arm
    }

    fn odometry(self) -> SensorSample {
        SensorSample::Odometry(OdometrySample {
            source: WHEELS,
            forward: Some(speed(self.speed)),
            right: Some(speed(0.0)),
            turn_rate: Some(Reading {
                value: AngularVelocity::new::<radian_per_second>(self.turn_rate),
                sigma: AngularVelocity::new::<radian_per_second>(0.02),
            }),
        })
    }

    /// What an IMU with these biases shows.
    fn imu(self, gyro_bias: f64, accel_bias: Vector2<f64>) -> SensorSample {
        let interval = Micros(STEP);
        let seconds = interval.as_seconds();
        SensorSample::Imu(ImuIncrement {
            angle: Vec3::from_si(Vector3::new(0.0, 0.0, self.turn_rate + gyro_bias) * seconds),
            velocity: Vec3::from_si(
                Vector3::new(accel_bias.x, self.speed * self.turn_rate + accel_bias.y, -9.81) * seconds,
            ),
            interval,
        })
    }

    fn position_fix(self, time: Micros, lever_arm: Vector2<f64>) -> SensorSample {
        position_fix(self.point(time, lever_arm), lever_arm)
    }

    fn heading_fix(self, time: Micros) -> SensorSample {
        heading_fix(self.at(time).heading)
    }
}

fn speed(value: f64) -> Reading<Velocity> {
    Reading {
        value: Velocity::new::<meter_per_second>(value),
        sigma: Velocity::new::<meter_per_second>(0.01),
    }
}

fn position_fix(place: Vector2<f64>, lever_arm: Vector2<f64>) -> SensorSample {
    SensorSample::Position(PositionFix {
        source: CEILING,
        position: plane().to_ecef(&Vec3::from_si(Vector3::new(place.x, place.y, -0.3))),
        covariance: Covariance::from_standard_deviations::<meter>([0.005; 3]),
        lever_arm: Vec3::from_si(Vector3::new(lever_arm.x, lever_arm.y, -0.3)),
        is_reference: false,
    })
}

fn heading_fix(heading: f64) -> SensorSample {
    SensorSample::Heading(HeadingFix {
        source: CEILING,
        heading: Angle::new::<radian>(heading),
        sigma: Angle::new::<degree>(0.5),
    })
}

fn event(at: Micros, sample: SensorSample) -> SensorEvent {
    late(at, at, sample)
}

fn late(measured_at: Micros, available_at: Micros, sample: SensorSample) -> SensorEvent {
    SensorEvent {
        measured_at,
        available_at,
        sample,
    }
}

fn start_at(north: f64, heading: f64) -> PlanarStart {
    PlanarStart {
        time: Micros(0),
        pose: PlanarPose {
            north: Length::new::<meter>(north),
            east: Length::default(),
            heading: Angle::new::<radian>(heading),
        },
        position_sigma: Length::new::<meter>(0.1),
        heading_sigma: Angle::new::<degree>(5.0),
    }
}

fn navigator() -> PlanarNavigator {
    PlanarNavigator::new(PlanarConfig::new(plane()), start_at(0.0, 0.0)).unwrap()
}

/// Takes in the event, which must work, and gives the reports.
fn handle(navigator: &mut PlanarNavigator, event: &SensorEvent) -> Vec<MeasurementReport> {
    let mut reports = Vec::new();
    navigator.handle(event, &mut |report| reports.push(report)).unwrap();
    reports
}

/// Every step of the first `seconds`.
fn steps(seconds: u64) -> impl Iterator<Item = Micros> {
    (STEP..=seconds.saturating_mul(1_000_000)).step_by(10_000).map(Micros)
}

/// How far the navigator is from the truth: metres, and radians.
fn miss(navigator: &PlanarNavigator, truth: &PlanarState) -> (f64, f64) {
    let pose = navigator.pose();
    let place = Vector2::new(pose.north.get::<meter>(), pose.east.get::<meter>());
    let turn = pose.heading.get::<radian>() - truth.heading;
    ((place - truth.position()).norm(), libm::remainder(turn, 2.0 * PI).abs())
}

fn assert_near(navigator: &PlanarNavigator, truth: &PlanarState, metres: f64, radians: f64) {
    let (place, turn) = miss(navigator, truth);
    assert!(place < metres && turn < radians, "{place} m, {turn} rad");
}

fn drive_with_wheels(seconds: u64) -> PlanarNavigator {
    let mut navigator = navigator();
    for now in steps(seconds) {
        handle(&mut navigator, &event(now, CIRCLE.odometry()));
    }
    navigator
}

#[test]
fn odometry_alone_follows_a_circle() {
    let navigator = drive_with_wheels(20);
    // The start, at a standstill, costs a little.
    assert_near(&navigator, &CIRCLE.at(Micros(20_000_000)), 0.03, 0.02);
}

/// An IMU needs fixes to hold the speed, and nothing else.
#[test]
fn an_imu_with_poses_finds_its_biases() {
    let mut navigator = navigator();
    let bias = Vector2::new(0.1, -0.15);
    for now in steps(60) {
        handle(&mut navigator, &event(now, CIRCLE.imu(0.01, bias)));
        if now.0.is_multiple_of(100_000) {
            handle(&mut navigator, &event(now, CIRCLE.position_fix(now, Vector2::zeros())));
            handle(&mut navigator, &event(now, CIRCLE.heading_fix(now)));
        }
    }
    let solution = navigator.solution();
    assert!(
        (solution.gyro_bias.si().z - 0.01).abs() < 1e-3,
        "{:?}",
        solution.gyro_bias
    );
    assert!(
        (solution.accel_bias.si().xy() - bias).norm() < 0.03,
        "{:?}",
        solution.accel_bias
    );
    assert_near(&navigator, &CIRCLE.at(Micros(60_000_000)), 0.005, 0.01);
}

/// Feeds poses, or only positions, at this interval for 10 s, and gives how `advance` ends 100 ms after each second.
fn drive_with_fixes(interval: u64, has_headings: bool) -> (PlanarNavigator, Vec<Result<(), NavError>>) {
    let mut navigator = navigator();
    let mut ends = Vec::new();
    for now in steps(10) {
        if now.0.is_multiple_of(interval) {
            handle(&mut navigator, &event(now, CIRCLE.position_fix(now, Vector2::zeros())));
            if has_headings {
                handle(&mut navigator, &event(now, CIRCLE.heading_fix(now)));
            }
        }
        if now.0 % 1_000_000 == 100_000 {
            ends.push(navigator.clone().advance(now));
        }
    }
    (navigator, ends)
}

/// Neither wheels nor an IMU, as with motion capture alone.
#[test]
fn frequent_poses_alone_are_enough() {
    let (mut navigator, ends) = drive_with_fixes(20_000, true);
    assert!(ends.iter().all(Result::is_ok), "{ends:?}");
    assert_near(&navigator, &CIRCLE.at(Micros(10_000_000)), 0.01, 0.01);

    navigator.advance(Micros(10_250_000)).unwrap();
    let since = Micros(10_000_000);
    assert_eq!(navigator.advance(Micros(10_250_001)), Err(NavError::NoMotion { since }));
}

#[test]
fn rare_poses_or_positions_alone_do_not_show_the_motion() {
    for (interval, has_headings) in [(260_000, true), (20_000, false)] {
        let (mut navigator, ends) = drive_with_fixes(interval, has_headings);
        // The first 100 ms go by the start.
        assert!(ends.iter().skip(1).all(Result::is_err), "{interval}: {ends:?}");
        let silent = navigator.advance(Micros(10_000_000));
        assert_eq!(silent, Err(NavError::NoMotion { since: Micros(0) }));
    }
}

/// Something else that is taken for the vehicle doesn't show how the vehicle moves.
#[test]
fn rejected_poses_do_not_count_as_motion() {
    let config = PlanarConfig {
        gate: Some(GateConfig {
            inflation: 1.0,
            forced_after: None,
            ..GateConfig::default()
        }),
        ..PlanarConfig::new(plane())
    };
    let mut navigator = PlanarNavigator::new(config, start_at(0.0, 0.0)).unwrap();
    let elsewhere = position_fix(Vector2::new(50.0, 0.0), Vector2::zeros());
    for now in steps(1).take(20) {
        let outcomes =
            [elsewhere, heading_fix(0.0)].map(|sample| handle(&mut navigator, &event(now, sample))[0].outcome);
        assert_eq!(outcomes, [Outcome::Rejected, Outcome::Accepted]);
    }
    let silent = navigator.advance(Micros(300_000));
    assert_eq!(silent, Err(NavError::NoMotion { since: Micros(0) }));
}

/// The fix is of a tag beside the vehicle's middle, and of 300 ms ago.
#[test]
fn a_late_pose_is_compared_with_where_the_vehicle_was() {
    let now = Micros(20_000_000);
    let taken = Micros(19_700_000);
    let lever_arm = Vector2::new(0.2, -0.1);
    for sample in [CIRCLE.position_fix(taken, lever_arm), CIRCLE.heading_fix(taken)] {
        let mut navigator = drive_with_wheels(20);
        for _ in 0..20 {
            let reports = handle(&mut navigator, &late(taken, now, sample));
            assert_eq!(reports.len(), 1);
            assert_eq!(reports[0].outcome, Outcome::Accepted);
        }
        assert_near(&navigator, &CIRCLE.at(now), 0.03, 0.02);
    }
}

/// The vehicle speeds up and turns ever faster, and an IMU shows it. For the last 300 ms, nothing else does,
/// and then something comes that shows the speed from before.
#[test]
fn late_speeds_are_compared_with_how_fast_the_vehicle_was() {
    let rates = |time: Micros| (0.5 * time.as_seconds(), 0.2 * time.as_seconds());
    let imu = |now: Micros| {
        // The mean over the step.
        let (forward, turn_rate) = rates(Micros(now.0 - STEP / 2));
        let still = Circle {
            speed: forward,
            turn_rate,
        };
        still.imu(0.0, Vector2::new(0.5, 0.0))
    };
    let (now, taken) = (Micros(3_000_000), Micros(2_700_000));
    let odometry = |time: Micros| {
        let (speed, turn_rate) = rates(time);
        Circle { speed, turn_rate }.odometry()
    };
    let (forward, turn_rate) = rates(taken);
    // The heading is the integral of the turn rate.
    let heading = 0.1 * taken.as_seconds() * taken.as_seconds();
    let lever_arm = Vector2::new(0.2, -0.1);
    let arm_velocity = Vector2::new(-lever_arm.y, lever_arm.x) * turn_rate;
    let velocity = Rotation2::new(heading) * (Vector2::new(forward, 0.0) + arm_velocity);
    let velocity = SensorSample::Velocity(VelocityFix {
        source: CEILING,
        velocity: Vec3::from_si(Vector3::new(velocity.x, velocity.y, 0.0)),
        covariance: Covariance::from_standard_deviations::<meter_per_second>([0.01; 3]),
        lever_arm: Vec3::from_si(Vector3::new(lever_arm.x, lever_arm.y, 0.0)),
    });
    for sample in [odometry(taken), velocity] {
        let mut navigator = navigator();
        for time in steps(3) {
            handle(&mut navigator, &event(time, imu(time)));
            if time < taken {
                handle(&mut navigator, &event(time, odometry(time)));
            }
        }
        for _ in 0..20 {
            let reports = handle(&mut navigator, &late(taken, now, sample));
            assert_eq!(reports[0].outcome, Outcome::Accepted);
        }
        let state = navigator.present();
        let (forward, turn_rate) = rates(now);
        assert!((state.forward - forward).abs() < 0.002, "{state:?}");
        assert!((state.turn_rate - turn_rate).abs() < 0.002, "{state:?}");
    }
}

/// Nothing shows the turn rate but an antenna 3 m ahead. How that has changed since a late fix is unknown, so a surprise
/// means less than from a fix that is on time.
#[test]
fn a_late_velocity_allows_for_a_turn_that_nothing_showed() {
    let now = Micros(20_000_000);
    let nis = |taken: Micros| {
        let mut navigator = navigator();
        for time in steps(20) {
            let wheels = OdometrySample {
                source: WHEELS,
                forward: Some(speed(0.0)),
                right: Some(speed(0.0)),
                turn_rate: None,
            };
            handle(&mut navigator, &event(time, SensorSample::Odometry(wheels)));
            handle(&mut navigator, &event(time, heading_fix(0.0)));
        }
        let fix = SensorSample::Velocity(VelocityFix {
            source: CEILING,
            velocity: Vec3::from_si(Vector3::new(0.0, 0.5, 0.0)),
            covariance: Covariance::from_standard_deviations::<meter_per_second>([0.01; 3]),
            lever_arm: Vec3::from_si(Vector3::new(3.0, 0.0, 0.0)),
        });
        handle(&mut navigator, &late(taken, now, fix))[0].nis.unwrap()
    };
    let (on_time, late) = (nis(now), nis(Micros(19_600_000)));
    assert!(late < 0.7 * on_time, "{late} after {on_time}");
}

#[test]
fn what_is_too_late_changes_nothing() {
    let now = Micros(20_000_000);
    let taken = Micros(19_400_000);
    let mut navigator = drive_with_wheels(20);
    let before = navigator.solution();
    for sample in [
        CIRCLE.position_fix(taken, Vector2::zeros()),
        CIRCLE.heading_fix(taken),
        CIRCLE.odometry(),
    ] {
        let reports = handle(&mut navigator, &late(taken, now, sample));
        assert_eq!(reports.len(), 1);
        assert_eq!((reports[0].outcome, reports[0].nis), (Outcome::Unused, None));
    }
    let reports = handle(&mut navigator, &late(taken, now, CIRCLE.imu(0.0, Vector2::zeros())));
    assert_eq!(reports.len(), 0);
    assert_eq!(navigator.solution(), before);
}

#[test]
fn an_event_from_the_future_is_refused() {
    let mut navigator = navigator();
    let before = navigator.solution();
    let result = navigator.handle(&late(Micros(2), Micros(1), CIRCLE.odometry()), &mut |_| {});
    let expected = NavError::TimeMismatch {
        expected: Micros(1),
        found: Micros(2),
    };
    assert_eq!(result, Err(expected));
    assert_eq!(navigator.solution(), before);
}

/// A heading is the same after a whole turn, and the filter counts the turns.
#[test]
fn headings_wrap() {
    let mut navigator = PlanarNavigator::new(PlanarConfig::new(plane()), start_at(0.0, PI - 0.01)).unwrap();
    for now in steps(1) {
        handle(&mut navigator, &event(now, heading_fix(-PI + 0.01)));
    }
    let heading = navigator.pose().heading.get::<radian>();
    assert!((heading + PI - 0.01).abs() < 0.002, "{heading}");
}

/// A wrong fix is rejected. A robot that was carried away and turned is believed to be there within a second and a half,
/// though nothing but its positions shows how it was turned.
#[test]
fn a_robot_that_was_carried_away_is_found_again() {
    for turned in [0.0, 1.5, 3.0] {
        let mut navigator = drive_with_wheels(20);
        let left = CIRCLE.at(Micros(20_000_000)).position();
        let carried = |time: Micros| {
            let expected = CIRCLE.at(time);
            let place = Rotation2::new(turned) * (expected.position() - left) + left + Vector2::new(4.0, -3.0);
            PlanarState {
                north: place.x,
                east: place.y,
                heading: expected.heading + turned,
                ..expected
            }
        };
        let mut outcomes = Vec::new();
        for now in (20_010_000..=21_500_000).step_by(10_000).map(Micros) {
            handle(&mut navigator, &event(now, CIRCLE.odometry()));
            if now.0.is_multiple_of(100_000) {
                let fix = position_fix(carried(now).position(), Vector2::zeros());
                outcomes.push(handle(&mut navigator, &event(now, fix))[0].outcome);
            }
        }
        assert_eq!(outcomes.first(), Some(&Outcome::Rejected));
        assert_eq!(outcomes.last(), Some(&Outcome::Accepted));
        assert_near(&navigator, &carried(Micros(21_500_000)), 0.005, 0.02);
        let velocity = navigator.solution().velocity.norm().get::<meter_per_second>();
        assert!((velocity - CIRCLE.speed).abs() < 0.01, "{velocity}");
    }
}

#[test]
fn advance_carries_the_solution_on() {
    let mut navigator = drive_with_wheels(20);
    let ahead = Micros(20_200_000);
    navigator.advance(ahead).unwrap();
    assert_eq!(navigator.solution().time, ahead);
    assert_near(&navigator, &CIRCLE.at(ahead), 0.03, 0.02);
    // It never goes back.
    navigator.advance(Micros(20_100_000)).unwrap();
    assert_eq!(navigator.solution().time, ahead);
    // A quarter of a second without wheels is the most.
    let silent = navigator.advance(Micros(20_250_001));
    let since = Micros(20_000_000);
    assert_eq!(silent, Err(NavError::NoMotion { since }));
}

#[test]
fn the_solution_is_the_pose_on_the_earth() {
    let navigator = drive_with_wheels(20);
    let solution = navigator.solution();
    let (pose, truth) = (navigator.pose(), CIRCLE.at(Micros(20_000_000)));
    let local = plane().to_local(&solution.position).si().xy();
    assert!((local - Vector2::new(pose.north.value, pose.east.value)).norm() < 1e-6);
    let to_plane = plane().axes().inverse();
    let angles = (to_plane * solution.attitude).roll_pitch_heading();
    assert!((angles.heading - pose.heading).value.abs() < 1e-9);
    assert!(angles.roll.value.abs() < 1e-9 && angles.pitch.value.abs() < 1e-9);
    let velocity = *(to_plane * solution.velocity).si();
    assert!((velocity.xy() - truth.velocity()).norm() < 0.02, "{velocity}");
    assert!(velocity.z.abs() < 1e-9);
    let rate = navigator.rate().unwrap();
    assert!((rate.si().z - CIRCLE.turn_rate).abs() < 0.01);
}

#[test]
fn gnss_corrects_position_and_velocity() {
    let mut navigator = navigator();
    let lever_arm = Vector2::new(0.3, 0.0);
    let config = PlanarConfig {
        gnss_lever_arm: Vec3::from_si(Vector3::new(lever_arm.x, lever_arm.y, -0.5)),
        ..PlanarConfig::new(plane())
    };
    navigator.config = config;
    for now in steps(30) {
        handle(&mut navigator, &event(now, CIRCLE.odometry()));
        if now.0.is_multiple_of(200_000) {
            let truth = CIRCLE.at(now);
            let place = CIRCLE.point(now, lever_arm);
            let sideways = Vector2::new(-lever_arm.y, lever_arm.x) * CIRCLE.turn_rate;
            let velocity = truth.velocity() + truth.to_plane() * sideways;
            let fix = GnssFix {
                position: plane().to_ecef(&Vec3::from_si(Vector3::new(place.x, place.y, 0.0))),
                position_covariance: Covariance::from_standard_deviations::<meter>([0.02; 3]),
                has_height: true,
                velocity: FixVelocity::Ground {
                    north: Velocity::new::<meter_per_second>(velocity.x),
                    east: Velocity::new::<meter_per_second>(velocity.y),
                    covariance: Covariance::from_standard_deviations::<meter_per_second>([0.05; 2]),
                },
            };
            let kinds: Vec<_> = handle(&mut navigator, &event(now, SensorSample::Gnss(fix)))
                .iter()
                .map(|report| (report.kind, report.outcome))
                .collect();
            let expected = [MeasurementKind::GnssPosition, MeasurementKind::GnssVelocity];
            assert_eq!(kinds, expected.map(|kind| (kind, Outcome::Accepted)));
        }
    }
    assert_near(&navigator, &CIRCLE.at(Micros(30_000_000)), 0.005, 0.01);
}

/// A robot that stands at the origin. The receiver is 2 m off in every fix, and says 2.1.
fn stand_with_gnss(gnss_error: Option<GaussMarkov<Length>>) -> PlanarNavigator {
    let start = PlanarStart {
        position_sigma: Length::new::<meter>(10.0),
        ..start_at(0.0, 0.0)
    };
    let config = PlanarConfig {
        gnss_error,
        ..PlanarConfig::new(plane())
    };
    let mut navigator = PlanarNavigator::new(config, start).unwrap();
    for now in steps(60).step_by(20) {
        let still = Circle {
            speed: 0.0,
            turn_rate: 0.0,
        };
        handle(&mut navigator, &event(now, still.odometry()));
        let fix = GnssFix {
            position: plane().to_ecef(&Vec3::from_si(Vector3::new(2.0, 0.0, 0.0))),
            position_covariance: Covariance::from_standard_deviations::<meter>([2.1; 3]),
            has_height: true,
            velocity: FixVelocity::None,
        };
        handle(&mut navigator, &event(now, SensorSample::Gnss(fix)));
    }
    navigator
}

fn position_sigma(navigator: &PlanarNavigator) -> f64 {
    navigator
        .solution()
        .position_covariance
        .si()
        .fixed_view::<1, 1>(0, 0)
        .trace()
        .sqrt()
}

/// By the time that the fix comes, the receiver is off by another error, of which the fix says nothing.
#[test]
fn a_late_fix_does_not_show_the_lasting_error_of_now() {
    let error = GaussMarkov {
        deviation: Length::new::<meter>(2.0),
        time_constant: uom::si::f64::Time::new::<uom::si::time::millisecond>(50.0),
    };
    let (taken, now) = (Micros(100_000), Micros(500_000));
    let after = |comes_at| {
        let config = PlanarConfig {
            gnss_error: Some(error),
            ..PlanarConfig::new(plane())
        };
        let mut navigator = PlanarNavigator::new(config, start_at(0.0, 0.0)).unwrap();
        for time in (1..=50).map(|step| Micros(step * 10_000)) {
            handle(
                &mut navigator,
                &event(
                    time,
                    Circle {
                        speed: 0.0,
                        turn_rate: 0.0,
                    }
                    .odometry(),
                ),
            );
            if time == comes_at {
                let fix = GnssFix {
                    position: plane().to_ecef(&Vec3::from_si(Vector3::new(2.0, 0.0, 0.0))),
                    position_covariance: Covariance::from_standard_deviations::<meter>([2.1; 3]),
                    has_height: true,
                    velocity: FixVelocity::None,
                };
                let told = handle(&mut navigator, &late(taken, comes_at, SensorSample::Gnss(fix)));
                assert_eq!(told[0].outcome, Outcome::Accepted);
            }
        }
        navigator.present().gnss_error()
    };
    let (on_time, late) = (after(taken), after(now));
    assert!(on_time.norm() < 0.01 && late.norm() < 0.01, "{on_time} and {late}");
}

/// Nothing but something else that shows the position can tell.
#[test]
fn a_lasting_error_of_gnss_is_not_averaged_away() {
    let sigma = position_sigma(&stand_with_gnss(None));
    assert!(sigma < 0.3, "{sigma}");

    let error = GaussMarkov {
        deviation: Length::new::<meter>(2.0),
        time_constant: uom::si::f64::Time::new::<uom::si::time::second>(300.0),
    };
    let mut navigator = stand_with_gnss(Some(error));
    let sigma = position_sigma(&navigator);
    assert!((1.5..2.5).contains(&sigma), "{sigma}");

    let now = Micros(60_000_000);
    for _ in 0..3 {
        handle(
            &mut navigator,
            &event(now, position_fix(Vector2::zeros(), Vector2::zeros())),
        );
    }
    let found = navigator.present().gnss_error();
    assert!((found - Vector2::new(2.0, 0.0)).norm() < 0.2, "{found}");
    assert!(position_sigma(&navigator) < 0.01);
}

/// Wheels that show the speed and a radar that shows the course over ground give the heading between them.
#[test]
fn a_velocity_over_the_ground_shows_the_heading() {
    let mut navigator = PlanarNavigator::new(PlanarConfig::new(plane()), start_at(0.0, 0.15)).unwrap();
    for now in steps(20) {
        handle(&mut navigator, &event(now, CIRCLE.odometry()));
        let velocity = CIRCLE.at(now).velocity();
        let fix = VelocityFix {
            source: CEILING,
            velocity: Vec3::from_si(Vector3::new(velocity.x, velocity.y, 0.0)),
            covariance: Covariance::from_standard_deviations::<meter_per_second>([0.02; 3]),
            lever_arm: Vec3::zeros(),
        };
        handle(&mut navigator, &event(now, SensorSample::Velocity(fix)));
    }
    let (_, turn) = miss(&navigator, &CIRCLE.at(Micros(20_000_000)));
    assert!(turn < 0.01, "{turn}");
}

#[test]
fn one_event_has_one_report() {
    let mut navigator = navigator();
    let reports = handle(&mut navigator, &event(Micros(STEP), CIRCLE.odometry()));
    let [report] = reports[..] else { panic!("{reports:?}") };
    assert_eq!(report.kind, MeasurementKind::Odometry(WHEELS));
    assert_eq!((report.degrees_of_freedom, report.outcome), (3, Outcome::Accepted));
    assert!(report.nis.is_some());
}

#[test]
fn settings_that_make_no_sense_are_refused() {
    let config = PlanarConfig::new(plane());
    let refused = |config: PlanarConfig, start: PlanarStart| PlanarNavigator::new(config, start).is_err();
    assert!(!refused(config, start_at(0.0, 0.0)));
    let endless = PlanarConfig {
        acceleration_time: uom::si::f64::Time::default(),
        ..config
    };
    assert!(refused(endless, start_at(0.0, 0.0)));
    let certain = PlanarStart {
        position_sigma: Length::default(),
        ..start_at(0.0, 0.0)
    };
    assert!(refused(config, certain));
    assert!(refused(config, start_at(f64::NAN, 0.0)));
    let refused_with = |change: fn(&mut PlanarMagnetometer)| {
        let mut config = with_a_magnetometer();
        config.magnetometer.as_mut().map(change).unwrap();
        refused(config, start_at(0.0, 0.0))
    };
    assert!(!refused_with(|_| {}));
    assert!(refused_with(|sensor| sensor.field = sensor.field * f64::NAN));
    assert!(refused_with(|sensor| sensor.bias *= 0.0));
    assert!(refused_with(|sensor| sensor.unmodeled *= -1.0));
}

// With a magnetometer.

/// 20 uT along the ground, a little east of north.
const FIELD: Vector3<f64> = Vector3::new(19.9e-6, 2.0e-6, 45e-6);
/// What the magnetometer reads above the truth.
const MAG_BIAS: Vector3<f64> = Vector3::new(1.5e-6, -1e-6, 0.0);

fn with_a_magnetometer() -> PlanarConfig {
    PlanarConfig {
        magnetometer: Some(PlanarMagnetometer::new(Vec3::from_si(FIELD))),
        ..PlanarConfig::new(plane())
    }
}

/// What a magnetometer with [`MAG_BIAS`] reads at this heading, if steel nearby adds `steel` along the body axes.
fn field_at(heading: f64, steel: Vector3<f64>) -> SensorSample {
    let along_ground = Rotation2::new(-heading) * FIELD.xy();
    let field = Vector3::new(along_ground.x, along_ground.y, FIELD.z) + MAG_BIAS + steel;
    SensorSample::Mag(MagSample {
        field: Vec3::from_si(field),
        sigma: MagneticFluxDensity::new::<microtesla>(0.5),
    })
}

/// Drives the circle with wheels and the magnetometer, from a start that is 30 degrees off.
fn drive_with_a_magnetometer(seconds: u64) -> PlanarNavigator {
    let start = PlanarStart {
        heading_sigma: Angle::new::<degree>(30.0),
        ..start_at(0.0, 0.5)
    };
    let mut navigator = PlanarNavigator::new(with_a_magnetometer(), start).unwrap();
    for now in steps(seconds) {
        handle(&mut navigator, &event(now, CIRCLE.odometry()));
        let reports = handle(
            &mut navigator,
            &event(now, field_at(CIRCLE.at(now).heading, Vector3::zeros())),
        );
        assert_eq!(reports[0].kind, MeasurementKind::MagHeading);
        assert_eq!(reports[0].outcome, Outcome::Accepted);
    }
    navigator
}

/// Its bias turns the heading by 4 degrees at first. Once the vehicle has gone round, the two can be told apart.
#[test]
fn a_magnetometer_shows_the_heading_and_its_own_bias() {
    let navigator = drive_with_a_magnetometer(60);
    let (_, turn) = miss(&navigator, &CIRCLE.at(Micros(60_000_000)));
    assert!(turn < 0.01, "{turn}");
    let state = navigator.present();
    let found = Vector2::new(state.forward_mag_bias, state.right_mag_bias);
    assert!((found - MAG_BIAS.xy()).norm() < 0.2e-6, "{found}");
}

#[test]
fn a_magnetometer_puts_a_start_right_that_is_60_degrees_off() {
    for off in [-60.0, 60.0] {
        let heading = Angle::new::<degree>(off);
        let start = PlanarStart {
            heading_sigma: Angle::new::<degree>(60.0),
            ..start_at(0.0, heading.get::<radian>())
        };
        let mut navigator = PlanarNavigator::new(with_a_magnetometer(), start).unwrap();
        for now in steps(60) {
            handle(&mut navigator, &event(now, CIRCLE.odometry()));
            handle(
                &mut navigator,
                &event(now, field_at(CIRCLE.at(now).heading, Vector3::zeros())),
            );
        }
        let (_, turn) = miss(&navigator, &CIRCLE.at(Micros(60_000_000)));
        assert!(turn < 0.02, "{off}: {turn}");
    }
}

/// The vehicle turns by 7 degrees while the sample is on its way.
#[test]
fn a_late_field_is_compared_with_the_heading_then() {
    let (now, taken) = (Micros(20_000_000), Micros(19_700_000));
    let mut navigator = drive_with_a_magnetometer(20);
    let (_, before) = miss(&navigator, &CIRCLE.at(now));
    for _ in 0..200 {
        let sample = field_at(CIRCLE.at(taken).heading, Vector3::zeros());
        handle(&mut navigator, &late(taken, now, sample));
    }
    let (_, after) = miss(&navigator, &CIRCLE.at(now));
    assert!(after < before + 0.005, "{before}, {after}");
}

/// However long it stays there, and the wheels go on showing how the vehicle turns.
#[test]
fn steel_nearby_is_rejected_and_never_believed() {
    let mut navigator = drive_with_a_magnetometer(20);
    for now in steps(40).skip(2_000) {
        handle(&mut navigator, &event(now, CIRCLE.odometry()));
        let sample = field_at(CIRCLE.at(now).heading, Vector3::new(0.0, 60e-6, 0.0));
        assert_eq!(
            handle(&mut navigator, &event(now, sample))[0].outcome,
            Outcome::Rejected
        );
    }
    let (_, turn) = miss(&navigator, &CIRCLE.at(Micros(40_000_000)));
    assert!(turn < 0.03, "{turn}");
}

#[test]
fn without_a_usable_field_a_magnetometer_changes_nothing() {
    let sample = field_at(0.0, Vector3::zeros());
    let now = Micros(10_000);
    let mut without = navigator();
    assert_eq!(handle(&mut without, &event(now, sample)), []);

    let mut at_the_pole = with_a_magnetometer();
    at_the_pole.magnetometer.as_mut().unwrap().field = Vec3::from_si(Vector3::new(1e-6, 0.0, 60e-6));
    let shows_heading = |config: &PlanarConfig| {
        let mag = Observer::Measurement(MeasurementKind::MagHeading);
        config.observations().any(|observation| observation.observer == mag)
    };
    assert!(shows_heading(&with_a_magnetometer()) && !shows_heading(&at_the_pole));
    let mut navigator = PlanarNavigator::new(at_the_pole, start_at(0.0, 0.0)).unwrap();
    let before = navigator.solution();
    assert_eq!(handle(&mut navigator, &event(now, sample))[0].outcome, Outcome::Unused);
    assert_eq!(navigator.solution(), before);
}

/// As a compass and GNSS show it.
#[test]
fn positions_and_a_magnetometer_that_come_often_show_the_motion() {
    let mut navigator = PlanarNavigator::new(with_a_magnetometer(), start_at(0.0, 0.0)).unwrap();
    for now in steps(10).step_by(5) {
        handle(&mut navigator, &event(now, CIRCLE.position_fix(now, Vector2::zeros())));
        handle(
            &mut navigator,
            &event(now, field_at(CIRCLE.at(now).heading, Vector3::zeros())),
        );
    }
    navigator.advance(Micros(10_100_000)).unwrap();
}

// On a plane that is nowhere on the Earth.

/// Every kind of event that shows something on a plane.
fn events_on(plane: &TangentPlane, now: Micros) -> Vec<SensorEvent> {
    let truth = CIRCLE.at(now);
    let mut samples = Vec::from([CIRCLE.odometry(), CIRCLE.imu(0.01, Vector2::new(0.1, -0.15))]);
    if now.0.is_multiple_of(200_000) {
        let place = Vector3::new(truth.north + 0.004, truth.east - 0.003, -0.3);
        samples.push(SensorSample::Position(PositionFix {
            source: CEILING,
            position: plane.to_ecef(&Vec3::from_si(place)),
            covariance: Covariance::from_standard_deviations::<meter>([0.005; 3]),
            lever_arm: Vec3::from_si(Vector3::new(0.0, 0.0, -0.3)),
            is_reference: false,
        }));
        samples.push(CIRCLE.heading_fix(now));
        samples.push(SensorSample::Velocity(VelocityFix {
            source: CEILING,
            velocity: Vec3::from_si(truth.velocity().push(0.0)),
            covariance: Covariance::from_standard_deviations::<meter_per_second>([0.05; 3]),
            lever_arm: Vec3::zeros(),
        }));
    }
    samples.into_iter().map(|sample| event(now, sample)).collect()
}

fn navigator_on(plane: TangentPlane) -> PlanarNavigator {
    PlanarNavigator::new(PlanarConfig::new(plane), start_at(0.0, 0.0)).unwrap()
}

/// A plane at the origin of its frame, and one that is somewhere else in it.
fn local_planes() -> [TangentPlane; 2] {
    let origin = Vec3::from_si(Vector3::new(12.0, -7.0, 1.5));
    [TangentPlane::local(), TangentPlane::local_at(origin).unwrap()]
}

#[test]
fn the_same_events_give_the_same_pose_on_a_local_plane() {
    for local in local_planes() {
        let (mut on_earth, mut nowhere) = (navigator_on(plane()), navigator_on(local));
        for now in steps(20) {
            for (event, same) in events_on(&plane(), now).iter().zip(&events_on(&local, now)) {
                let (reports, others) = (handle(&mut on_earth, event), handle(&mut nowhere, same));
                let outcomes = |reports: &[MeasurementReport]| -> Vec<_> {
                    reports.iter().map(|report| (report.kind, report.outcome)).collect()
                };
                assert_eq!(outcomes(&reports), outcomes(&others));
            }
        }
        let (pose, other) = (on_earth.pose(), nowhere.pose());
        // The coordinates of the Earth are rounded to a nanometre.
        assert!((pose.north - other.north).value.abs() < 1e-8, "{pose:?} {other:?}");
        assert!((pose.east - other.east).value.abs() < 1e-8, "{pose:?} {other:?}");
        assert!((pose.heading - other.heading).value.abs() < 1e-8, "{pose:?} {other:?}");
    }
}

#[test]
fn the_solution_on_a_local_plane_has_its_coordinates() {
    for local in local_planes() {
        let mut navigator = navigator_on(local);
        for now in steps(5) {
            for event in events_on(&local, now) {
                handle(&mut navigator, &event);
            }
        }
        let (solution, pose) = (navigator.solution(), navigator.pose());
        let origin = local.to_ecef(&Vec3::zeros());
        let expected = origin.si() + Vector3::new(pose.north.value, pose.east.value, 0.0);
        assert_eq!(*solution.position.si(), expected);
        let angles = (local.axes().inverse() * solution.attitude).roll_pitch_heading();
        assert!((angles.heading - pose.heading).value.abs() < 1e-12, "{angles:?}");
        assert!(angles.roll.value.abs() < 1e-12 && angles.pitch.value.abs() < 1e-12);
        let course = CIRCLE.at(Micros(5_000_000)).velocity().push(0.0);
        assert!(
            (solution.velocity.si() - course).norm() < 0.02,
            "{:?}",
            solution.velocity
        );
    }
}

#[test]
fn a_local_plane_refuses_gnss_and_changes_nothing() {
    // One has coordinates that could be of the plane, and the other a place on the Earth.
    let places = [Vec3::zeros(), plane().to_ecef(&Vec3::zeros())];
    for (local, position) in local_planes()
        .into_iter()
        .flat_map(|plane| places.map(|place| (plane, place)))
    {
        let mut navigator = navigator_on(local);
        handle(&mut navigator, &event(Micros(STEP), CIRCLE.odometry()));
        let before = navigator.solution();
        let fix = GnssFix {
            position,
            position_covariance: Covariance::from_standard_deviations::<meter>([0.02; 3]),
            has_height: true,
            velocity: FixVelocity::None,
        };
        let mut reports = Vec::new();
        let result = navigator.handle(&event(Micros(2 * STEP), SensorSample::Gnss(fix)), &mut |report| {
            reports.push(report);
        });
        let what = "gnss fix: the plane is nowhere on the Earth";
        assert_eq!(result, Err(NavError::Invalid { what }));
        let [report] = reports[..] else { panic!("{reports:?}") };
        assert_eq!(
            (report.kind, report.outcome),
            (MeasurementKind::GnssPosition, Outcome::Unused)
        );
        assert_eq!(navigator.solution(), before);
    }
}

#[test]
fn a_position_without_a_place_is_only_for_a_local_plane() {
    let fix = position_fix(Vector2::zeros(), Vector2::zeros());
    let SensorSample::Position(fix) = fix else {
        panic!("{fix:?}")
    };
    let near_zero = PositionFix {
        position: Vec3::zeros(),
        ..fix
    };
    let nan = PositionFix {
        position: Vec3::from_si(Vector3::repeat(f64::NAN)),
        ..fix
    };
    let result =
        |plane, fix| navigator_on(plane).handle(&event(Micros(STEP), SensorSample::Position(fix)), &mut |_| {});
    assert_eq!(result(TangentPlane::local(), near_zero), Ok(()));
    let without_height = PositionFix {
        covariance: Covariance::from_standard_deviations::<meter>([0.1, 0.1, f64::INFINITY]),
        ..near_zero
    };
    assert_eq!(result(TangentPlane::local(), without_height), Ok(()));
    assert_eq!(result(plane(), without_height), Err(NavError::NearEarthCentre));
    let on_the_earth = PositionFix {
        position: fix.position,
        ..without_height
    };
    assert_eq!(result(plane(), on_the_earth), Ok(()));
    assert_eq!(result(plane(), near_zero), Err(NavError::NearEarthCentre));
    assert!(matches!(
        result(TangentPlane::local(), nan),
        Err(NavError::NonFinite { .. })
    ));
}

const QUANTITIES: [NavQuantity; 5] = [
    NavQuantity::Position,
    NavQuantity::Height,
    NavQuantity::Velocity,
    NavQuantity::Tilt,
    NavQuantity::Heading,
];

/// The quantities that a [`NavHealth`] doubts after 90 s at rest with these samples, 50 times a second.
fn doubted_with(plane: TangentPlane, samples: &[SensorSample]) -> Vec<NavQuantity> {
    let mut navigator = navigator_on(plane);
    let mut health = NavHealth::new(HealthLimits::default(), &navigator.solution()).unwrap();
    for at in steps(90).filter(|at| at.0.is_multiple_of(20_000)) {
        for sample in samples {
            navigator
                .handle(&event(at, *sample), &mut |report| health.add_report(&report))
                .unwrap();
        }
        health.add_solution(&navigator.solution());
    }
    let now = navigator.solution().time;
    let is_doubted = |quantity: &NavQuantity| health.check(*quantity, now).is_err();
    QUANTITIES.into_iter().filter(is_doubted).collect()
}

/// The ground holds the height and the tilt, so a robot whose position is seen has nothing to doubt.
#[test]
fn the_health_trusts_the_height_of_the_ground() {
    for plane in [plane(), TangentPlane::local()] {
        let SensorSample::Position(fix) = position_fix(Vector2::zeros(), Vector2::zeros()) else {
            panic!("a position");
        };
        let fix = PositionFix {
            position: plane.to_ecef(&Vec3::zeros()),
            lever_arm: Vec3::zeros(),
            ..fix
        };
        let flat = PositionFix {
            covariance: Covariance::from_standard_deviations::<meter>([0.005, 0.005, f64::INFINITY]),
            ..fix
        };
        for fix in [fix, flat] {
            let samples = [SensorSample::Position(fix), heading_fix(0.0)];
            assert_eq!(doubted_with(plane, &samples), [], "{fix:?}");
        }
    }
}
