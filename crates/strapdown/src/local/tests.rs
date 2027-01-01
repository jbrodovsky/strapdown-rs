//! How the navigator handles its events. Flights with a simulated vehicle are among the tests of `strapdown-physics`.

use std::vec::Vec;

use core::num::NonZeroU32;

use estimate::manifold::Manifold;
use nalgebra::{Matrix3, Vector3};
use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Velocity};
use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, velocity};

use super::{LocalConfig, LocalNavigator};
use crate::{
    AccelBiasWalk, AccelNoise, AirspeedSample, BaroBiasWalk, BaroSample, Covariance, Estimator, FixVelocity,
    GateConfig, GnssFix, GyroBiasWalk, GyroNoise, HeadingFix, HealthLimits, ImuIncrement, InsNoise, MagBiasWalk,
    MagSample, MeasurementKind, MeasurementReport, Micros, NavError, NavHealth, NavQuantity, OdometrySample, Outcome,
    PositionFix, RangeSample, Reading, RollPitchHeading, Rot, SensorEvent, SensorSample, SourceId, StartBiases,
    StartSigmas, StartState, TangentPlane, Vec3, VelocityFix, WindWalk, standard_atmosphere,
};

const GRAVITY: f64 = 9.806_65;
/// The time from one IMU sample to the next.
const STEP: u64 = 4_000;

/// The end of so many IMU samples.
const fn after(steps: u64) -> u64 {
    steps.saturating_mul(STEP)
}

const SOURCE: SourceId = SourceId(1);

pub(super) fn noise() -> InsNoise {
    InsNoise {
        accel: AccelNoise::from_si(0.02),
        gyro: GyroNoise::from_si(3e-4),
        accel_bias: AccelBiasWalk::from_si(1e-3),
        gyro_bias: GyroBiasWalk::from_si(1e-5),
        baro_bias: BaroBiasWalk::from_si(0.02),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::from_si(0.0),
        blocks: crate::BlockNoise::DEFAULT,
    }
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

/// Level, 2 m above the origin, with its nose this many degrees to the right of north.
fn start_with(heading: f64) -> StartState {
    let attitude = RollPitchHeading {
        heading: degrees(heading),
        ..RollPitchHeading::default()
    };
    StartState {
        time: Micros(0),
        position: Vec3::from_si(Vector3::new(0.0, 0.0, -2.0)),
        velocity: Vec3::zeros(),
        attitude: TangentPlane::local().axes() * Rot::from_roll_pitch_heading(attitude),
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: meters(0.1),
            velocity: Velocity::new::<velocity::meter_per_second>(0.1),
            tilt: degrees(1.0),
            heading: degrees(5.0),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.05),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: meters(0.0),
            mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(0.0),
        },
    }
}

fn navigator() -> LocalNavigator {
    LocalNavigator::new(LocalConfig::new(noise()), start_with(0.0)).unwrap()
}

fn event(at: u64, sample: SensorSample) -> SensorEvent {
    SensorEvent {
        measured_at: Micros(at),
        available_at: Micros(at),
        sample,
    }
}

/// What the IMU shows until `at` while the vehicle moves with this acceleration, level and without turning.
fn imu_with(at: u64, acceleration: Vector3<f64>) -> SensorEvent {
    let interval = Micros(STEP);
    let force = acceleration - Vector3::new(0.0, 0.0, GRAVITY);
    let sample = ImuIncrement {
        angle: Vec3::zeros(),
        velocity: Vec3::from_si(force * interval.as_seconds()),
        interval,
    };
    event(at, SensorSample::Imu(sample))
}

fn imu(at: u64) -> SensorEvent {
    imu_with(at, Vector3::zeros())
}

/// A fix that is this far off along north, east and down from the start.
fn position(off: [f64; 3], is_reference: bool) -> SensorSample {
    SensorSample::Position(PositionFix {
        source: SOURCE,
        position: Vec3::from_si(Vector3::from(off) + Vector3::new(0.0, 0.0, -2.0)),
        covariance: Covariance::from_standard_deviations::<length::meter>([0.01; 3]),
        lever_arm: Vec3::zeros(),
        is_reference,
    })
}

fn heading(number: f64) -> SensorSample {
    SensorSample::Heading(HeadingFix {
        source: SOURCE,
        heading: degrees(number),
        sigma: degrees(1.0),
    })
}

/// The pressure at this height above the sea.
fn baro(height: f64) -> SensorSample {
    SensorSample::Baro(BaroSample {
        pressure: standard_atmosphere(meters(height)).unwrap().pressure,
        sigma: Pressure::new::<pressure::pascal>(1.0),
    })
}

fn range(distance: f64) -> SensorSample {
    SensorSample::Range(RangeSample {
        distance: meters(distance),
        sigma: meters(0.02),
    })
}

/// The time, the kind and the outcome of a measurement.
type Told = (u64, MeasurementKind, Outcome);

fn try_handle(navigator: &mut LocalNavigator, event: &SensorEvent) -> (Result<(), NavError>, Vec<Told>) {
    let mut reports = Vec::new();
    let result = navigator.handle(event, &mut |report: MeasurementReport| {
        assert_eq!(report.nis.is_none(), report.outcome == Outcome::Unused);
        reports.push((report.measured_at.0, report.kind, report.outcome));
    });
    (result, reports)
}

fn handle(navigator: &mut LocalNavigator, event: &SensorEvent) -> Vec<Told> {
    let (result, reports) = try_handle(navigator, event);
    result.unwrap();
    reports
}

/// Stands still until `end`, from the time of the solution on.
fn stand_until(navigator: &mut LocalNavigator, end: u64) {
    let start = navigator.solution().time.0;
    for begin in (start..end).step_by(4_000) {
        assert_eq!(handle(navigator, &imu(begin.saturating_add(STEP))), []);
    }
}

/// North, east and height.
fn place(navigator: &LocalNavigator) -> [f64; 3] {
    let position = *navigator.solution().position.si();
    [position.x, position.y, -position.z]
}

fn heading_of(navigator: &LocalNavigator) -> f64 {
    let attitude = navigator.solution().attitude;
    attitude.raw().euler_angles().2.to_degrees()
}

/// Everything that a next step depends on.
fn assert_unchanged(before: &LocalNavigator, after: &LocalNavigator) {
    assert_eq!(std::format!("{before:?}"), std::format!("{after:?}"));
}

#[test]
fn it_stands_still_in_a_room_near_and_far_from_the_origin() {
    // On the Earth, a position so close to zero has no latitude.
    for north in [0.0, 6_400_000.0] {
        let start = StartState {
            position: Vec3::from_si(Vector3::new(north, 0.0, -2.0)),
            ..start_with(130.0)
        };
        let mut navigator = LocalNavigator::new(LocalConfig::new(noise()), start).unwrap();
        stand_until(&mut navigator, 10_000_000);
        let solution = navigator.solution();
        assert_eq!(solution.time, Micros(10_000_000));
        assert!((solution.position - start.position).si().norm() < 1e-8);
        assert!(solution.velocity.si().norm() < 1e-9);
        assert!(solution.attitude.raw().angle_to(start.attitude.raw()) < 1e-12);
        assert!(solution.position_covariance.si().trace() > 3.0 * 0.01);
    }
}

#[test]
fn it_moves_as_the_imu_says_between_the_steps_of_the_filter_too() {
    let mut navigator = navigator();
    for step in 1..=1_001 {
        let at = after(step);
        handle(&mut navigator, &imu_with(at, Vector3::new(1.0, 0.0, -0.5)));
        let seconds = Micros(at).as_seconds();
        let expected = [0.5 * seconds * seconds, 0.0, 2.0 + 0.25 * seconds * seconds];
        for (found, expected) in place(&navigator).into_iter().zip(expected) {
            assert!((found - expected).abs() < 1e-9, "{found} at {seconds}");
        }
    }
}

#[test]
fn imu_data_have_to_follow_on() {
    let mut navigator = navigator();
    stand_until(&mut navigator, 2 * STEP);
    for (at, found) in [(4 * STEP, 4 * STEP), (2 * STEP, 2 * STEP)] {
        let before = navigator.clone();
        let (result, reports) = try_handle(&mut navigator, &imu(at));
        let expected = Micros(3 * STEP);
        assert_eq!(
            result,
            Err(NavError::TimeMismatch {
                expected,
                found: Micros(found)
            })
        );
        assert_eq!(reports, []);
        assert_unchanged(&before, &navigator);
    }
    let empty = ImuIncrement {
        angle: Vec3::zeros(),
        velocity: Vec3::zeros(),
        interval: Micros(0),
    };
    let broken = ImuIncrement {
        velocity: Vec3::from_si(Vector3::new(0.0, f64::NAN, 0.0)),
        interval: Micros(STEP),
        ..empty
    };
    for sample in [empty, broken] {
        let before = navigator.clone();
        assert!(
            try_handle(&mut navigator, &event(3 * STEP, SensorSample::Imu(sample)))
                .0
                .is_err()
        );
        assert_unchanged(&before, &navigator);
    }
    handle(&mut navigator, &imu(3 * STEP));
}

fn gap(start: u64, until: u64) -> SensorEvent {
    event(start, SensorSample::ImuGap { until: Micros(until) })
}

#[test]
fn a_gap_is_bridged_with_the_motion_around_it() {
    let mut navigator = navigator();
    let faster = Vector3::new(1.0, 0.0, 0.0);
    for step in 1..=25 {
        handle(&mut navigator, &imu_with(after(step), faster));
    }
    handle(&mut navigator, &gap(100_000, 300_000));
    // It isn't known yet how it goes on.
    assert_eq!(navigator.solution().time, Micros(100_000));
    let unsure = navigator.solution().velocity_covariance.si().trace();
    handle(&mut navigator, &imu_with(300_000 + STEP, faster));
    let solution = navigator.solution();
    assert_eq!(solution.time, Micros(300_000 + STEP));
    assert!((solution.velocity.si().x - 0.304).abs() < 1e-9);
    assert!((solution.position.si().x - 0.5 * 0.304 * 0.304).abs() < 1e-9);
    assert!(solution.velocity_covariance.si().trace() > unsure + 1e-3);
}

#[test]
fn a_gap_has_to_follow_on_and_can_be_made_longer() {
    let mut navigator = navigator();
    stand_until(&mut navigator, 100_000);
    let before = navigator.clone();
    let wrong = |result| (result, Vec::new());
    assert_eq!(
        try_handle(&mut navigator, &gap(100_000, 100_000)),
        wrong(Err(NavError::Invalid { what: "imu gap" }))
    );
    let mismatch = |expected, found| {
        Err(NavError::TimeMismatch {
            expected: Micros(expected),
            found: Micros(found),
        })
    };
    assert_eq!(
        try_handle(&mut navigator, &gap(110_000, 200_000)),
        wrong(mismatch(100_000, 110_000))
    );
    assert_unchanged(&before, &navigator);
    handle(&mut navigator, &gap(100_000, 200_000));
    handle(&mut navigator, &gap(200_000, 300_000));
    assert_eq!(
        try_handle(&mut navigator, &imu(200_000 + STEP)),
        wrong(mismatch(300_000 + STEP, 200_000 + STEP))
    );
    handle(&mut navigator, &imu(300_000 + STEP));
    assert_eq!(navigator.solution().time, Micros(300_000 + STEP));
}

#[test]
fn a_position_corrects_the_state_and_makes_it_surer() {
    for is_reference in [false, true] {
        let mut navigator = navigator();
        stand_until(&mut navigator, 100_000);
        let unsure = navigator.solution().position_covariance.si().trace();
        let reports = handle(
            &mut navigator,
            &event(100_000, position([0.1, -0.2, 0.05], is_reference)),
        );
        assert_eq!(
            reports,
            [(100_000, MeasurementKind::Position(SOURCE), Outcome::Accepted)]
        );
        for (found, expected) in place(&navigator).into_iter().zip([0.1, -0.2, 1.95]) {
            assert!((found - expected).abs() < 0.005, "{found}, {expected}");
        }
        assert!(navigator.solution().position_covariance.si().trace() < unsure / 50.0);
    }
}

#[test]
fn a_measurement_waits_for_the_imu_data_that_cover_it() {
    let mut navigator = navigator();
    stand_until(&mut navigator, 100_000);
    let before = navigator.solution();
    assert_eq!(handle(&mut navigator, &event(102_000, position([0.1; 3], true))), []);
    assert_eq!(handle(&mut navigator, &event(106_000, heading(1.0))), []);
    assert_eq!(navigator.solution(), before);
    assert_eq!(
        handle(&mut navigator, &imu(104_000)),
        [(102_000, MeasurementKind::Position(SOURCE), Outcome::Accepted)]
    );
    assert_eq!(navigator.solution().time, Micros(104_000));
    assert_eq!(
        handle(&mut navigator, &imu(108_000)),
        [(106_000, MeasurementKind::Heading(SOURCE), Outcome::Accepted)]
    );
}

#[test]
fn a_measurement_inside_a_gap_is_fused_there() {
    let mut navigator = navigator();
    stand_until(&mut navigator, 100_000);
    handle(&mut navigator, &gap(100_000, 5_100_000));
    assert_eq!(handle(&mut navigator, &event(4_050_000, position([0.1; 3], true))), []);
    assert_eq!(
        handle(&mut navigator, &imu(5_100_000 + STEP)),
        [(4_050_000, MeasurementKind::Position(SOURCE), Outcome::Accepted)]
    );
}

#[test]
fn stamps_far_ahead_do_not_keep_good_measurements_out() {
    let mut navigator = navigator();
    for index in 0..16 {
        assert_eq!(
            handle(
                &mut navigator,
                &event(1_000_000_000_u64.saturating_add(index), heading(0.0))
            ),
            []
        );
    }
    let kind = MeasurementKind::Heading(SOURCE);
    // The latest goes. Of a new one that is the latest itself, nothing else has to.
    assert_eq!(
        handle(&mut navigator, &event(STEP, heading(0.0))),
        [(1_000_000_015, kind, Outcome::Unused)]
    );
    assert_eq!(
        handle(&mut navigator, &event(2_000_000_000, heading(0.0))),
        [(2_000_000_000, kind, Outcome::Unused)]
    );
    assert_eq!(handle(&mut navigator, &imu(STEP)), [(STEP, kind, Outcome::Accepted)]);
}

/// Speeds up to the north at 2 m/s^2 for a second, and then goes on for `late` steps while a fix of the position at the
/// end of the second is on its way.
fn after_a_late_fix(late: u64, lever_arm: Vector3<f64>) -> (LocalNavigator, Vec<Told>) {
    let mut navigator = navigator();
    let faster = Vector3::new(2.0, 0.0, 0.0);
    for step in 1..=late.saturating_add(250) {
        handle(&mut navigator, &imu_with(after(step), faster));
    }
    let fix = PositionFix {
        source: SOURCE,
        position: Vec3::from_si(Vector3::new(1.0, 0.0, -2.0) + lever_arm),
        covariance: Covariance::from_standard_deviations::<length::meter>([1e-3; 3]),
        lever_arm: Vec3::from_si(lever_arm),
        is_reference: false,
    };
    let reports = handle(&mut navigator, &event(1_000_000, SensorSample::Position(fix)));
    (navigator, reports)
}

#[test]
fn a_late_fix_is_compared_with_where_the_vehicle_was() {
    for late in [0, 1, 20, 125] {
        for lever_arm in [Vector3::zeros(), Vector3::new(0.2, 0.0, 0.1)] {
            let (navigator, reports) = after_a_late_fix(late, lever_arm);
            let kind = MeasurementKind::Position(SOURCE);
            assert_eq!(reports, [(1_000_000, kind, Outcome::Accepted)]);
            let seconds = Micros(after(late.saturating_add(250))).as_seconds();
            // It was where it was thought to be, so nothing changes.
            let [north, east, height] = place(&navigator);
            assert!((north - seconds * seconds).abs() < 1e-6, "{late} steps late: {north}");
            assert!(east.abs() < 1e-6 && (height - 2.0).abs() < 1e-6);
        }
    }
}

#[test]
fn what_is_too_old_is_unused() {
    let kind = MeasurementKind::Position(SOURCE);
    let (_, reports) = after_a_late_fix(126, Vector3::zeros());
    assert_eq!(reports, [(1_000_000, kind, Outcome::Unused)]);
    // From before the start.
    let start = StartState {
        time: Micros(1_000_000),
        ..start_with(0.0)
    };
    let mut navigator = LocalNavigator::new(LocalConfig::new(noise()), start).unwrap();
    let before = navigator.clone();
    assert_eq!(
        handle(&mut navigator, &event(999_000, position([0.0; 3], true))),
        [(999_000, kind, Outcome::Unused)]
    );
    assert_unchanged(&before, &navigator);
}

/// A fix that is late has to bring the filter to about the same belief as one that is on time. The rest is the noise of
/// the IMU in between.
#[test]
fn a_late_fix_teaches_as_much_as_one_on_time() {
    let run = |late: u64| {
        let mut navigator = navigator();
        for step in 1..=750_u64 {
            handle(&mut navigator, &imu_with(after(step), Vector3::new(0.5, 0.2, 0.0)));
            if step > late && step % 5 == 0 {
                let seconds = Micros(after(step.saturating_sub(late))).as_seconds();
                let half = seconds * seconds / 2.0;
                // Everything is 5 cm farther east than it is thought to be.
                let sample = position([0.5 * half, 0.05 + 0.2 * half, 0.0], true);
                handle(&mut navigator, &event(after(step.saturating_sub(late)), sample));
            }
        }
        navigator
    };
    let [on_time, delayed] = [0, 25].map(run);
    let off = (on_time.solution().position - delayed.solution().position).si().norm();
    assert!(off < 2e-3, "{off}");
    for state in 0..15 {
        let [on_time, delayed] = [&on_time, &delayed].map(|navigator| navigator.covariance()[(state, state)].sqrt());
        assert!(
            (0.95..1.5).contains(&(delayed / on_time)),
            "{state}: {on_time} {delayed}"
        );
    }
}

#[test]
fn a_velocity_is_that_of_its_lever_arm() {
    // The vehicle turns to the right at 1 rad/s, and the point 1 m ahead of it moves to the right.
    let mut navigator = navigator();
    let turning = |at| {
        let interval = Micros(STEP);
        let sample = ImuIncrement {
            angle: Vec3::from_si(Vector3::z() * interval.as_seconds()),
            velocity: Vec3::from_si(Vector3::z() * -GRAVITY * interval.as_seconds()),
            interval,
        };
        event(at, SensorSample::Imu(sample))
    };
    for step in 1..=50 {
        handle(&mut navigator, &turning(after(step)));
    }
    // 0.1 s ago, it pointed at 0.1 rad.
    let (sin, cos) = 0.1_f64.sin_cos();
    let fix = VelocityFix {
        source: SOURCE,
        velocity: Vec3::from_si(Vector3::new(-sin, cos, 0.0)),
        covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([1e-3; 3]),
        lever_arm: Vec3::from_si(Vector3::x()),
    };
    let reports = handle(&mut navigator, &event(100_000, SensorSample::Velocity(fix)));
    assert_eq!(
        reports,
        [(100_000, MeasurementKind::Velocity(SOURCE), Outcome::Accepted)]
    );
    let velocity = navigator.solution().velocity;
    assert!(velocity.si().norm() < 1e-6, "{velocity:?}");
}

/// Speeds forward and to the right, in m/s, known to 1 cm/s.
fn odometry(forward: f64, right: f64) -> SensorSample {
    let reading = |speed| {
        Some(Reading {
            value: Velocity::new::<velocity::meter_per_second>(speed),
            sigma: Velocity::new::<velocity::centimeter_per_second>(1.0),
        })
    };
    SensorSample::Odometry(OdometrySample {
        source: SOURCE,
        forward: reading(forward),
        right: reading(right),
        turn_rate: None,
    })
}

#[test]
fn odometry_shows_the_speeds_along_the_axes_of_the_vehicle() {
    // It points east, so forward is east, and right is south.
    let mut navigator = LocalNavigator::new(LocalConfig::new(noise()), start_with(90.0)).unwrap();
    stand_until(&mut navigator, after(25));
    let told = handle(&mut navigator, &event(after(25), odometry(0.2, -0.1)));
    let accepted = (after(25), MeasurementKind::Odometry(SOURCE), Outcome::Accepted);
    assert_eq!(told, [accepted, accepted]);
    let velocity = *navigator.state().velocity.si();
    assert!((velocity - Vector3::new(0.1, 0.2, 0.0)).norm() < 0.01, "{velocity}");
}

#[test]
fn a_speed_that_cannot_be_is_rejected_and_the_other_one_fused() {
    let mut navigator = navigator();
    stand_until(&mut navigator, after(25));
    let told = handle(&mut navigator, &event(after(25), odometry(30.0, 0.0)));
    let outcomes: Vec<_> = told.iter().map(|(_, _, outcome)| *outcome).collect();
    assert_eq!(outcomes, [Outcome::Rejected, Outcome::Accepted]);
}

/// The drift of a minute without anything that shows the position.
#[test]
fn with_odometry_it_knows_its_place_for_longer() {
    let uncertain = |has_odometry| {
        let mut navigator = navigator();
        for step in 1..=15_000 {
            handle(&mut navigator, &imu(after(step)));
            if has_odometry && step % 10 == 0 {
                handle(&mut navigator, &event(after(step), odometry(0.0, 0.0)));
            }
        }
        navigator.covariance()[(0, 0)].sqrt()
    };
    let (with, without) = (uncertain(true), uncertain(false));
    assert!(with < 0.2 && without > 10.0, "{with} m, {without} m");
}

#[test]
fn a_heading_is_fused_the_short_way_round() {
    let mut navigator = LocalNavigator::new(LocalConfig::new(noise()), start_with(179.0)).unwrap();
    for step in 1..=100 {
        handle(&mut navigator, &imu(after(step)));
        // This is 181 degrees, and a turn more.
        let sample = if step % 2 == 0 { heading(-179.0) } else { heading(541.0) };
        let reports = handle(&mut navigator, &event(after(step), sample));
        assert_eq!(
            reports,
            [(after(step), MeasurementKind::Heading(SOURCE), Outcome::Accepted)]
        );
    }
    let found = heading_of(&navigator).rem_euclid(360.0);
    assert!((found - 181.0).abs() < 0.1, "{found}");
}

#[test]
fn a_heading_that_stays_wrong_forces_its_way_in() {
    let mut navigator = navigator();
    let mut outcomes = Vec::new();
    for step in 1..=200 {
        handle(&mut navigator, &imu(after(step)));
        let is_carried_round = step > 50;
        let sample = heading(if is_carried_round { 120.0 } else { 0.0 });
        let [(_, _, outcome)] = handle(&mut navigator, &event(after(step), sample))[..] else {
            panic!("one report for each fix");
        };
        outcomes.push(outcome);
    }
    assert_eq!(outcomes[49], Outcome::Accepted);
    assert_eq!(outcomes[50], Outcome::Rejected);
    assert_eq!(outcomes[199], Outcome::Accepted);
    assert!(
        (heading_of(&navigator) - 120.0).abs() < 1.0,
        "{}",
        heading_of(&navigator)
    );
}

/// Carries the vehicle 5 m away while the IMU doesn't feel it, and gives the outcomes of the fixes afterwards.
fn carried_away(is_reference: bool) -> (LocalNavigator, Vec<Outcome>) {
    let mut navigator = navigator();
    let mut outcomes = Vec::new();
    for step in 1..=1_000 {
        handle(&mut navigator, &imu(after(step)));
        let north = if step > 50 { 5.0 } else { 0.0 };
        let reports = handle(
            &mut navigator,
            &event(after(step), position([north, 0.0, 0.0], is_reference)),
        );
        if step > 50 {
            outcomes.extend(reports.iter().map(|(_, _, outcome)| *outcome));
        }
    }
    (navigator, outcomes)
}

#[test]
fn only_a_reference_forces_its_way_in() {
    let (navigator, outcomes) = carried_away(true);
    assert_eq!(outcomes[0], Outcome::Rejected);
    assert!(outcomes[..5].iter().any(|outcome| *outcome != Outcome::Rejected));
    assert!((place(&navigator)[0] - 5.0).abs() < 0.03, "{:?}", place(&navigator));

    // Any other has to wait until the navigator has become unsure by itself.
    let (_, outcomes) = carried_away(false);
    assert!(outcomes[..200].iter().all(|outcome| *outcome == Outcome::Rejected));
    assert!(!outcomes.contains(&Outcome::Forced));
}

#[test]
fn without_a_gate_every_measurement_is_fused() {
    let config = LocalConfig {
        gate: None,
        ..LocalConfig::new(noise())
    };
    let mut navigator = LocalNavigator::new(config, start_with(0.0)).unwrap();
    stand_until(&mut navigator, STEP);
    let reports = handle(&mut navigator, &event(STEP, position([50.0, 0.0, 0.0], false)));
    assert_eq!(reports, [(STEP, MeasurementKind::Position(SOURCE), Outcome::Accepted)]);
    assert!(place(&navigator)[0] > 40.0);
}

#[test]
fn the_first_pressure_says_how_far_the_barometer_is_off() {
    let mut navigator = navigator();
    // The filter goes every third step, and this is one of those.
    stand_until(&mut navigator, 96_000);
    let before = navigator.solution();
    let covariance = navigator.covariance();
    // The room is 543 m above the sea, or it is a day with low pressure.
    let reports = handle(&mut navigator, &event(96_000, baro(545.0)));
    assert_eq!(reports, [(96_000, MeasurementKind::BaroHeight, Outcome::Accepted)]);
    let after = navigator.solution();
    assert_eq!((after.position, after.velocity), (before.position, before.velocity));
    assert!((navigator.state().baro_bias().unwrap().value - 543.0).abs() < 1e-3);
    // The bias is as unsure as the height and the noise together, and it goes with the height.
    let found = navigator.covariance();
    let height_variance = covariance[(2, 2)];
    let sigma = 1.0 / (1.162 * GRAVITY);
    assert!((found[(15, 15)] / (height_variance + sigma * sigma) - 1.0).abs() < 1e-3);
    assert!((found[(15, 2)] / height_variance - 1.0).abs() < 1e-9);
    assert!((found.fixed_view::<15, 15>(0, 0) - covariance.fixed_view::<15, 15>(0, 0)).amax() < 1e-15);
}

#[test]
fn later_pressures_show_how_the_height_changes() {
    let mut navigator = navigator();
    for step in 1..=2_500_u64 {
        handle(&mut navigator, &imu(after(step)));
        if step % 10 == 0 {
            // It climbs by 10 cm in 10 s, which an IMU with a bias doesn't notice.
            let climbed = 0.1 * f64::from(u32::try_from(step).unwrap()) / 2_500.0;
            handle(&mut navigator, &event(after(step), baro(545.0 + climbed)));
        }
    }
    let [north, _, height] = place(&navigator);
    assert!((height - 2.1).abs() < 0.03, "{height}");
    assert!(north.abs() < 1e-3);
    // A slam of the door.
    let reports = handle(&mut navigator, &event(10_000_000, baro(560.0)));
    assert_eq!(reports, [(10_000_000, MeasurementKind::BaroHeight, Outcome::Rejected)]);
}

#[test]
fn a_first_pressure_that_is_late_counts_from_the_height_of_its_time() {
    // It climbs at 1 m/s^2.
    let mut navigator = navigator();
    for step in 1..=250 {
        handle(&mut navigator, &imu_with(after(step), Vector3::new(0.0, 0.0, -1.0)));
    }
    // At 0.8 s, it was at 2.32 m.
    handle(&mut navigator, &event(800_000, baro(100.0)));
    let bias = navigator.state().baro_bias().unwrap().value;
    assert!((bias - 97.68).abs() < 1e-3, "{bias}");
}

#[test]
fn a_pressure_without_a_height_is_unused() {
    let mut navigator = navigator();
    let vacuum = SensorSample::Baro(BaroSample {
        pressure: Pressure::new::<pressure::pascal>(1.0),
        sigma: Pressure::new::<pressure::pascal>(1.0),
    });
    let reports = handle(&mut navigator, &event(0, vacuum));
    assert_eq!(reports, [(0, MeasurementKind::BaroHeight, Outcome::Unused)]);
}

#[test]
fn a_range_shows_the_height_above_the_floor() {
    for (floor, distance, expected) in [
        (Some(0.0), 2.1, Some(2.1)),
        (Some(-0.5), 2.5, Some(2.0)),
        (None, 2.1, None),
    ] {
        let config = LocalConfig {
            floor: floor.map(meters),
            ..LocalConfig::new(noise())
        };
        let mut navigator = LocalNavigator::new(config, start_with(0.0)).unwrap();
        for step in 1..=50 {
            handle(&mut navigator, &imu(after(step)));
            let outcome = if floor.is_some() {
                Outcome::Accepted
            } else {
                Outcome::Unused
            };
            let reports = handle(&mut navigator, &event(after(step), range(distance)));
            assert_eq!(reports, [(after(step), MeasurementKind::Range, outcome)]);
        }
        let height = place(&navigator)[2];
        assert!((height - expected.unwrap_or(2.0)).abs() < 0.01, "{height}");
    }
}

#[test]
fn a_table_below_the_range_finder_is_rejected() {
    let mut navigator = navigator();
    for step in 1..=300 {
        handle(&mut navigator, &imu(after(step)));
        let above_table = step > 100;
        let reports = handle(
            &mut navigator,
            &event(after(step), range(if above_table { 1.25 } else { 2.0 })),
        );
        let outcome = if above_table {
            Outcome::Rejected
        } else {
            Outcome::Accepted
        };
        assert_eq!(reports, [(after(step), MeasurementKind::Range, outcome)]);
    }
    assert!((place(&navigator)[2] - 2.0).abs() < 0.02);
}

#[test]
fn a_vehicle_on_its_side_has_no_range_and_one_on_its_tail_no_heading() {
    let on = |roll, pitch| {
        let attitude = RollPitchHeading {
            roll: degrees(roll),
            pitch: degrees(pitch),
            heading: degrees(0.0),
        };
        let start = StartState {
            attitude: TangentPlane::local().axes() * Rot::from_roll_pitch_heading(attitude),
            ..start_with(0.0)
        };
        let mut navigator = LocalNavigator::new(LocalConfig::new(noise()), start).unwrap();
        [range(5.0), heading(0.0)].map(|sample| handle(&mut navigator, &event(0, sample))[0].2)
    };
    let [of_range, of_heading] = on(80.0, 0.0);
    assert_eq!([of_range, of_heading], [Outcome::Unused, Outcome::Accepted]);
    assert_eq!(on(0.0, 85.0), [Outcome::Unused; 2]);
}

/// A lidar that scans level doesn't know the height.
#[test]
fn a_position_without_a_height_leaves_the_height_alone() {
    let flat = |north: f64| {
        SensorSample::Position(PositionFix {
            source: SOURCE,
            position: Vec3::from_si(Vector3::new(north, 0.0, 0.0)),
            covariance: Covariance::from_standard_deviations::<length::meter>([0.02, 0.02, f64::INFINITY]),
            lever_arm: Vec3::zeros(),
            is_reference: true,
        })
    };
    let mut navigator = navigator();
    // A minute at 50 Hz, 100 m above the plane of the map as far as the filter knows.
    for step in 1..=15_000 {
        handle(&mut navigator, &imu(after(step)));
        if step % 5 == 0 {
            let reports = handle(&mut navigator, &event(after(step), flat(0.1)));
            assert_eq!(reports[0].2, Outcome::Accepted);
            handle(&mut navigator, &event(after(step), range(2.0)));
        }
    }
    let [north, _, height] = place(&navigator);
    assert!(
        (north - 0.1).abs() < 0.01 && (height - 2.0).abs() < 1e-3,
        "{north} {height}"
    );

    // The vehicle is carried away, and the fixes force their way in: the range finder holds the height even then.
    for step in 15_001..=16_000 {
        handle(&mut navigator, &imu(after(step)));
        handle(&mut navigator, &event(after(step), flat(4.0)));
        handle(&mut navigator, &event(after(step), range(2.0)));
    }
    let [north, _, height] = place(&navigator);
    assert!(
        (north - 4.0).abs() < 0.03 && (height - 2.0).abs() < 0.02,
        "{north} {height}"
    );
}

fn gnss() -> GnssFix {
    GnssFix {
        position: Vec3::from_si(Vector3::new(6_378_137.0, 0.0, 0.0)),
        position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0; 3]),
        has_height: true,
        velocity: FixVelocity::None,
    }
}

#[test]
fn a_gnss_fix_is_refused_and_what_cannot_help_is_unused() {
    let mut navigator = navigator();
    stand_until(&mut navigator, 3 * STEP);
    let before = navigator.clone();
    let (result, reports) = try_handle(&mut navigator, &event(STEP, SensorSample::Gnss(gnss())));
    let what = "gnss fix: the navigator is nowhere on the Earth";
    assert_eq!(result, Err(NavError::Invalid { what }));
    assert_eq!(reports, [(STEP, MeasurementKind::GnssPosition, Outcome::Unused)]);

    let mag = SensorSample::Mag(MagSample {
        field: Vec3::from_si(Vector3::new(2e-5, 0.0, 4e-5)),
        sigma: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(0.5),
    });
    let airspeed = SensorSample::Airspeed(AirspeedSample {
        dynamic_pressure: Pressure::new::<pressure::pascal>(100.0),
        sigma: Pressure::new::<pressure::pascal>(2.0),
    });
    // The gyroscope measures the turn rate already, so nobody looks at how sure this one is.
    let turn_known_to = |sigma| {
        SensorSample::Odometry(OdometrySample {
            source: SOURCE,
            forward: None,
            right: None,
            turn_rate: Some(Reading {
                value: AngularVelocity::default(),
                sigma: AngularVelocity::new::<angular_velocity::radian_per_second>(sigma),
            }),
        })
    };
    for (sample, kind) in [
        (mag, MeasurementKind::MagHeading),
        (airspeed, MeasurementKind::Airspeed),
        (turn_known_to(0.1), MeasurementKind::Odometry(SOURCE)),
        (turn_known_to(0.0), MeasurementKind::Odometry(SOURCE)),
    ] {
        assert_eq!(
            handle(&mut navigator, &event(STEP, sample)),
            [(STEP, kind, Outcome::Unused)]
        );
    }
    assert_unchanged(&before, &navigator);
}

#[test]
fn a_measurement_with_a_bad_number_is_refused_and_changes_nothing() {
    let mut navigator = navigator();
    stand_until(&mut navigator, 3 * STEP);
    let nan = f64::NAN;
    let not_a_covariance = PositionFix {
        source: SOURCE,
        position: Vec3::zeros(),
        covariance: Covariance::from_si(Matrix3::zeros()),
        lever_arm: Vec3::zeros(),
        is_reference: false,
    };
    let velocity = VelocityFix {
        source: SOURCE,
        velocity: Vec3::from_si(Vector3::new(nan, 0.0, 0.0)),
        covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
        lever_arm: Vec3::zeros(),
    };
    let baro = BaroSample {
        pressure: Pressure::new::<pressure::pascal>(1e5),
        sigma: Pressure::new::<pressure::pascal>(0.0),
    };
    let before = navigator.clone();
    for sample in [
        position([nan, 0.0, 0.0], true),
        SensorSample::Position(not_a_covariance),
        SensorSample::Velocity(velocity),
        SensorSample::Baro(baro),
        heading(nan),
        range(nan),
    ] {
        // One stamp has come, and the other is ahead.
        for at in [STEP, 10 * STEP] {
            let (result, reports) = try_handle(&mut navigator, &event(at, sample));
            assert!(result.is_err(), "{sample:?}");
            assert_eq!(reports, []);
        }
    }
    assert_unchanged(&before, &navigator);
}

#[test]
fn settings_and_starts_that_cannot_be_are_refused_by_name() {
    let refused = |config, start| LocalNavigator::new(config, start).map(|_| ()).unwrap_err();
    let config = LocalConfig::new(noise());
    let start = start_with(0.0);
    let invalid = |what| NavError::Invalid { what };
    let not_finite = |what| NavError::NonFinite { what };
    let bad_noise = LocalConfig {
        noise: InsNoise {
            gyro: GyroNoise::from_si(-1.0),
            ..noise()
        },
        ..config
    };
    assert_eq!(refused(bad_noise, start), invalid("gyroscope noise"));
    let filter_interval = Micros(0);
    assert_eq!(
        refused(
            LocalConfig {
                filter_interval,
                ..config
            },
            start
        ),
        invalid("filter interval")
    );
    let floor = Some(meters(f64::INFINITY));
    assert_eq!(refused(LocalConfig { floor, ..config }, start), not_finite("floor"));
    let gate = Some(GateConfig {
        probability: 1.5,
        forced_after: NonZeroU32::new(5),
        inflation: 4.0,
    });
    assert_eq!(
        refused(LocalConfig { gate, ..config }, start),
        invalid("gate probability")
    );
    let nowhere = Vec3::from_si(Vector3::new(0.0, f64::NAN, 0.0));
    let position = StartState {
        position: nowhere,
        ..start
    };
    assert_eq!(refused(config, position), not_finite("start position"));
    let sigmas = StartSigmas {
        tilt: degrees(-1.0),
        ..start.sigmas
    };
    assert_eq!(
        refused(config, StartState { sigmas, ..start }),
        invalid("start tilt sigma")
    );
}

/// Everything that a flight with a turn, a gap and all kinds of sensors gives, with what is late by so much from the
/// `first` one on.
fn with_all_sensors(late: u64) -> (LocalNavigator, Vec<Told>) {
    let mut navigator = navigator();
    let mut told = Vec::new();
    let mut on_its_way: Vec<SensorEvent> = Vec::new();
    for step in 1..=500_u64 {
        let end = after(step);
        // No data from 1.2 s to 1.28 s.
        if (301..=320).contains(&step) {
            continue;
        }
        if step == 321 {
            told.extend(handle(&mut navigator, &gap(after(300), after(320))));
        }
        let interval = Micros(STEP);
        let seconds = interval.as_seconds();
        let sample = ImuIncrement {
            angle: Vec3::from_si(Vector3::new(0.0, 0.0, 0.7) * seconds),
            velocity: Vec3::from_si(Vector3::new(0.3, -0.2, -GRAVITY) * seconds),
            interval,
        };
        told.extend(handle(&mut navigator, &event(end, SensorSample::Imu(sample))));
        // These are never late.
        if step % 3 == 0 {
            told.extend(handle(&mut navigator, &event(end, range(2.0))));
            told.extend(handle(&mut navigator, &event(end, baro(545.0))));
        }
        if step % 5 == 0 {
            on_its_way.push(event(end, odometry(0.0, 0.0)));
            on_its_way.push(event(end, heading(0.7 * Micros(end).as_seconds().to_degrees())));
            // In between two samples, and one of them is wrong.
            let off = if step == 200 { 3.0 } else { 0.0 };
            on_its_way.push(event(end.saturating_sub(1_000), position([off; 3], false)));
        }
        while let Some(first) = on_its_way.first().copied()
            && first.measured_at.0.saturating_add(late) <= end.min(after(480))
        {
            on_its_way.remove(0);
            told.extend(handle(&mut navigator, &first));
        }
    }
    for event in on_its_way {
        told.extend(handle(&mut navigator, &event));
    }
    told.sort_by_key(|(at, kind, _)| (*at, std::format!("{kind:?}")));
    (navigator, told)
}

#[test]
fn it_makes_the_same_of_measurements_however_late_they_are() {
    let (on_time, told_on_time) = with_all_sensors(0);
    for late in [2_000, 30_000, 60_000, 170_000, 400_000] {
        let (navigator, told) = with_all_sensors(late);
        assert_eq!(told.len(), told_on_time.len());
        assert!(told.iter().all(|(_, _, outcome)| *outcome != Outcome::Unused));
        // How the steps are cut makes a little difference.
        let state = navigator.state().boxminus(&on_time.state()).amax();
        assert!(state < 1e-4, "{late}: {state:e}");
        for index in 0..16 {
            let [found, expected] = [&navigator, &on_time].map(|navigator| navigator.covariance()[(index, index)]);
            assert!(
                (found / expected - 1.0).abs() < 0.01,
                "{late}, {index}: {found:e} {expected:e}"
            );
        }
    }
}

#[test]
fn with_more_measurements_than_fit_it_remembers_less() {
    let mut navigator = navigator();
    for step in 1..=250 {
        handle(&mut navigator, &imu(after(step)));
        for _ in 0..5 {
            handle(&mut navigator, &event(after(step), range(2.0)));
        }
    }
    // 1250 per second.
    let mut at = |back: u64| handle(&mut navigator, &event(after(250 - back), position([0.0; 3], true)))[0].2;
    assert_eq!(at(120), Outcome::Unused);
    assert_eq!(at(30), Outcome::Accepted);
}

/// A sample with an absurd number is one that the filter can't follow, and it can't leave it out either.
#[test]
fn an_absurd_sample_ends_it_and_is_an_error_each_time() {
    let mut navigator = navigator();
    stand_until(&mut navigator, 100_000);
    let absurd = ImuIncrement {
        angle: Vec3::zeros(),
        velocity: Vec3::from_si(Vector3::new(1e300, 0.0, 0.0)),
        interval: Micros(STEP),
    };
    let mut results = Vec::new();
    for step in 26..=60 {
        let sample = if step == 26 {
            event(after(26), SensorSample::Imu(absurd))
        } else {
            imu(after(step))
        };
        results.push(try_handle(&mut navigator, &sample).0);
    }
    for at in [50_000, 98_000, 101_000, 240_000] {
        let (result, reports) = try_handle(&mut navigator, &event(at, heading(0.0)));
        assert!(matches!(result, Err(NavError::Filter(_))), "{at}: {result:?}");
        assert_eq!(reports, [(at, MeasurementKind::Heading(SOURCE), Outcome::Unused)]);
    }
    assert!(results[5..].iter().all(Result::is_err), "{results:?}");
}

#[test]
fn a_position_says_whether_it_has_a_height() {
    let with_deviations = |deviations| {
        let SensorSample::Position(fix) = position([0.0; 3], false) else {
            panic!("a position");
        };
        SensorSample::Position(PositionFix {
            covariance: Covariance::from_standard_deviations::<length::meter>(deviations),
            ..fix
        })
    };
    let mut navigator = navigator();
    let mut numbers = Vec::new();
    for deviations in [[0.1; 3], [0.1, 0.1, f64::INFINITY]] {
        let sample = with_deviations(deviations);
        for at in [0, STEP] {
            navigator
                .handle(&event(at, sample), &mut |report| {
                    numbers.push(report.degrees_of_freedom);
                })
                .unwrap();
        }
    }
    navigator
        .handle(&imu(STEP), &mut |report| numbers.push(report.degrees_of_freedom))
        .unwrap();
    assert_eq!(numbers, [3, 2, 3, 2]);
    let nowhere = with_deviations([f64::INFINITY, 0.1, f64::INFINITY]);
    assert!(try_handle(&mut navigator, &event(0, nowhere)).0.is_err());
}

/// The documentation says so.
#[test]
fn it_has_about_103_kb() {
    assert!((101_000..105_000).contains(&size_of::<LocalNavigator>()));
}

/// What an IMU with a sample every `interval` microseconds shows while the vehicle speeds up like this to the north.
fn fast_imu(at: u64, interval: u64, north: f64) -> SensorEvent {
    let interval = Micros(interval);
    let sample = ImuIncrement {
        angle: Vec3::zeros(),
        velocity: Vec3::from_si(Vector3::new(north, 0.0, -GRAVITY) * interval.as_seconds()),
        interval,
    };
    event(at, SensorSample::Imu(sample))
}

/// Late fixes that come more often than the filter has to step must not keep it from remembering.
#[test]
fn late_fixes_can_come_faster_than_the_filter_steps() {
    // The time between IMU samples, and between fixes, and how late these are, in microseconds.
    for (interval, between, late) in [
        (2_500, 5_000, 60_000),
        (1_000, 5_000, 60_000),
        (1_000, 5_000, 400_000),
        (1_000, 8_000, 200_000),
    ] {
        let mut navigator = navigator();
        let mut told = Vec::new();
        for at in (interval..=3_000_000).step_by(usize::try_from(interval).unwrap()) {
            handle(&mut navigator, &fast_imu(at, interval, 0.0));
            // Two sources, of which the second one is later.
            for (sample, late) in [(position([0.0; 3], false), late), (heading(0.0), late + 30_000)] {
                if let Some(measured_at) = at.checked_sub(late)
                    && measured_at.is_multiple_of(between)
                {
                    told.extend(handle(&mut navigator, &event(measured_at, sample)));
                }
            }
        }
        let unused = told.iter().filter(|(_, _, outcome)| *outcome == Outcome::Unused);
        assert_eq!(unused.count(), 0, "{interval} {between} {late}, of {}", told.len());
    }
}

/// More measurements than fit, while the vehicle speeds up: the navigator forgets where it could go back to, but not how
/// it has moved.
#[test]
fn a_burst_of_measurements_leaves_no_hole_in_the_motion() {
    let mut navigator = navigator();
    let speed_up = |navigator: &mut LocalNavigator, at: u64| handle(navigator, &fast_imu(at * 1_000, 1_000, 50.0));
    let check = |navigator: &LocalNavigator, expected: f64| {
        let speed = navigator.solution().velocity.si().x;
        assert!((speed - expected).abs() < 1e-3, "{speed}, not {expected}");
    };
    for at in 1..=9 {
        speed_up(&mut navigator, at);
    }
    for number in 0..300 {
        // Within 8 ms, in turn.
        let told = handle(&mut navigator, &event(1_000 + number * 80 / 3, heading(0.0)));
        assert_eq!(told[0].2, Outcome::Accepted);
        check(&navigator, 0.45);
    }
    for measured_at in (500..9_000).step_by(100) {
        handle(&mut navigator, &event(measured_at, heading(0.0)));
        check(&navigator, 0.45);
    }
    // Then it remembers again.
    for at in 10..=100 {
        speed_up(&mut navigator, at);
    }
    let told = handle(&mut navigator, &event(30_000, heading(0.0)));
    assert_eq!(told[0].2, Outcome::Accepted);
    check(&navigator, 5.0);
}

/// The quantities that a [`NavHealth`] doubts after 90 s of these samples, five times a second.
fn doubted_with(samples: &[SensorSample]) -> Vec<NavQuantity> {
    let mut navigator = navigator();
    let mut health = NavHealth::new(HealthLimits::default(), &navigator.solution()).unwrap();
    for step in 1..=22_500 {
        handle(&mut navigator, &imu(after(step)));
        if step % 50 == 0 {
            for sample in samples {
                let event = event(after(step), *sample);
                navigator
                    .handle(&event, &mut |report| health.add_report(&report))
                    .unwrap();
            }
        }
        health.add_solution(&navigator.solution());
    }
    let now = navigator.solution().time;
    let quantities = [
        NavQuantity::Position,
        NavQuantity::Height,
        NavQuantity::Velocity,
        NavQuantity::Tilt,
        NavQuantity::Heading,
    ];
    let is_doubted = |quantity: &NavQuantity| health.check(*quantity, now).is_err();
    quantities.into_iter().filter(is_doubted).collect()
}

#[test]
fn the_health_doubts_a_height_that_nothing_measures() {
    let SensorSample::Position(fix) = position([0.0; 3], true) else {
        panic!("a position");
    };
    let flat = SensorSample::Position(PositionFix {
        covariance: Covariance::from_standard_deviations::<length::meter>([0.02, 0.02, f64::INFINITY]),
        ..fix
    });
    assert_eq!(doubted_with(&[SensorSample::Position(fix), heading(0.0)]), []);
    // The velocity is that in all directions, and nothing shows how fast the vehicle climbs.
    let unknown = [NavQuantity::Height, NavQuantity::Velocity];
    assert_eq!(doubted_with(&[flat, heading(0.0)]), unknown);
    for of_height in [range(2.0), baro(100.0)] {
        assert_eq!(doubted_with(&[flat, heading(0.0), of_height]), []);
    }
}

/// How far north the vehicle is at a time in microseconds, in m, and how fast it goes, in m/s. It is pushed to and fro
/// with up to 4 m/s^2, and it vibrates with up to 30 m/s^2.
fn shaken(at: u64) -> (f64, f64) {
    let seconds = Micros(at).as_seconds();
    let swing = |per_second: f64, most: f64| {
        let rate = core::f64::consts::TAU * per_second;
        let (sin, cos) = (rate * seconds).sin_cos();
        (most / (rate * rate) * (1.0 - cos), most / rate * sin)
    };
    let (push, vibration) = (swing(0.8, 4.0), swing(45.0, 30.0));
    (push.0 + vibration.0, push.1 + vibration.1)
}

/// The IMU sample of the shaken vehicle that ends then.
fn shaken_imu(at: u64, interval: u64) -> SensorEvent {
    let gained = shaken(at).1 - shaken(at.saturating_sub(interval)).1;
    fast_imu(at, interval, gained / Micros(interval).as_seconds())
}

/// By how much the speed was off at worst, in m/s, in flights with exact fixes that say to have this deviation, and
/// which flight that was: the interval of the IMU, that of the fixes, and how late they were, in microseconds. No fix
/// may be rejected.
fn worst_speed(deviation: f64, lates: &[u64]) -> (f64, [u64; 3]) {
    let SensorSample::Position(fix) = position([0.0; 3], false) else {
        panic!("a position");
    };
    let mut worst = (0.0_f64, [0; 3]);
    for interval in [1_000, 2_500, 4_000] {
        for between in [5_000_u64, 10_000, 33_000] {
            for late in lates {
                let mut navigator = navigator();
                let mut next = between;
                for at in (interval..=3_000_000).step_by(usize::try_from(interval).unwrap()) {
                    handle(&mut navigator, &shaken_imu(at, interval));
                    while next.saturating_add(*late) <= at {
                        let fix = PositionFix {
                            position: Vec3::from_si(Vector3::new(shaken(next).0, 0.0, -2.0)),
                            covariance: Covariance::from_standard_deviations::<length::meter>([deviation; 3]),
                            ..fix
                        };
                        let told = handle(&mut navigator, &event(next, SensorSample::Position(fix)));
                        assert_eq!(told[0].2, Outcome::Accepted, "{interval} {between} {late}, at {at}");
                        next = next.saturating_add(between);
                    }
                    let off = (navigator.solution().velocity.si().x - shaken(at).1).abs();
                    if off > worst.0 {
                        worst = (off, [interval, between, *late]);
                    }
                }
            }
        }
    }
    worst
}

const LATE: [u64; 6] = [2_000, 5_000, 7_000, 9_500, 12_000, 15_000];

/// A fix that nobody could learn anything from must not change where the IMU says the vehicle goes, however late it is.
#[test]
fn late_fixes_without_worth_leave_the_speed_to_the_imu() {
    let (off, flight) = worst_speed(1e5, &LATE);
    assert!(off < 1e-6, "{off}, {flight:?}");
}

#[test]
fn late_fixes_are_as_good_as_those_on_time_while_it_shakes() {
    for lates in [&[0][..], &LATE] {
        let (off, flight) = worst_speed(2e-3, lates);
        assert!(off < 0.02, "{off}, {flight:?}");
    }
}

/// Goes through a flight that is shaken and turns, with a gap and with sensors that come on time, late and in between
/// the samples of the IMU, and shows `check` the navigator after each event.
fn shaken_flight(interval: u64, mut check: impl FnMut(&LocalNavigator)) {
    // How often each sensor measures, how late it is, and what it shows. The last range is while the vehicle is on its
    // side, so it shows nothing then.
    let sensors = [
        (33_000_u64, 7_000, position([0.0; 3], true)),
        (20_300, 61_000, position([0.02, 0.0, 0.0], false)),
        (5_100, 0, heading(0.0)),
        (12_700, 3_300, range(2.0)),
        (50_000, 0, baro(100.0)),
        (100_000, 400_000, position([3.0; 3], false)),
    ];
    let mut next = sensors.map(|(between, _, _)| between);
    let mut navigator = navigator();
    for at in (interval..=2_000_000).step_by(usize::try_from(interval).unwrap()) {
        if (1_000_000..1_040_000).contains(&at) {
            continue;
        }
        if at == 1_040_000 {
            let begin = 1_000_000_u64.saturating_sub(interval);
            handle(&mut navigator, &gap(begin, at.saturating_sub(interval)));
        }
        let SensorSample::Imu(mut sample) = shaken_imu(at, interval).sample else {
            panic!("an IMU sample");
        };
        // It rolls onto its side and back.
        let roll = match at {
            1_300_000..1_500_000 => 7.0,
            1_600_000..1_800_000 => -7.0,
            _ => 0.0,
        };
        sample.angle = Vec3::from_si(Vector3::new(roll, 0.3, 0.1) * sample.interval.as_seconds());
        handle(&mut navigator, &event(at, SensorSample::Imu(sample)));
        check(&navigator);
        for ((between, late, sample), next) in sensors.iter().zip(&mut next) {
            while next.saturating_add(*late) <= at {
                handle(&mut navigator, &event(*next, *sample));
                check(&navigator);
                *next = next.saturating_add(*between);
            }
        }
    }
}

/// What makes sure that going back loses nothing and counts nothing twice: from wherever it starts, a repetition gets to
/// the very same filter, to the last bit.
#[test]
fn a_repetition_without_a_new_measurement_changes_nothing() {
    for interval in [1_000, 2_500, 4_000, 20_000] {
        let mut events = 0_usize;
        let mut repeated = 0;
        shaken_flight(interval, |navigator| {
            events += 1;
            if !events.is_multiple_of(7) {
                return;
            }
            let expected = std::format!("{:?}", navigator.filter);
            // Each repetition brings the later snapshots up to date, so each needs a history of its own.
            for first in 0..navigator.history.snapshots() {
                let mut history = navigator.history.clone();
                let found = history.repeat(first, usize::MAX, navigator.filter_time, navigator.config.floor);
                let found = std::format!("{:?}", found.unwrap().0);
                assert!(found == expected, "{interval}, event {events}, from snapshot {first}");
                repeated += 1;
            }
        });
        assert!(repeated > 100, "{repeated}");
    }
}

/// Measurements between the steps cut them, and there has to be room for all the pieces.
#[test]
fn it_remembers_half_a_second_with_many_measurements_on_time() {
    let mut navigator = navigator();
    for at in (1_000..=2_000_000).step_by(1_000) {
        handle(&mut navigator, &fast_imu(at, 1_000, 0.0));
        // 435 per second, each at a time of its own.
        for number in at.saturating_sub(1_000).div_ceil(2_300)..at.div_ceil(2_300) {
            handle(&mut navigator, &event(number.saturating_mul(2_300), heading(0.0)));
        }
    }
    let told = handle(&mut navigator, &event(1_500_000, position([0.0; 3], true)));
    assert_eq!(told[0].2, Outcome::Accepted);
}
