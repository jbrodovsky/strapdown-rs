//! How an [`Ins`](super::Ins) levels itself on gravity while it has no fixes.

use std::vec::Vec;

use estimate::covariance::Dense;
use estimate::gaussian::Ekf;
use uom::si::acceleration::meter_per_second_squared;
use uom::si::angle::radian;
use uom::si::angular_velocity::radian_per_second;
use uom::si::f64::{Acceleration, Velocity};
use uom::si::velocity::meter_per_second;

use super::InsConfig;
use super::level::{GravityModel, Leveling, MeanForce};
use super::tests::{EkfIns, STEP, config, event, gap, gnss, handle_all, imu, ins_with, rest, start};
use crate::process::assert_jacobian_matches;
use crate::{
    Body, Covariance, Estimator, FixVelocity, GateConfig, ImuIncrement, MeasurementKind, MeasurementReport, Micros,
    Motion, Outcome, SensorEvent, SensorSample, Vec3,
};

const SECOND: u64 = 1_000_000;

fn acceleration(number: f64) -> Acceleration {
    Acceleration::new::<meter_per_second_squared>(number)
}

/// The config of an INS that levels itself.
fn levelling() -> InsConfig {
    InsConfig {
        unaided_acceleration: Some(acceleration(0.3)),
        ..config()
    }
}

/// IMU samples from `from` to `until`: those of a vehicle at rest with `more` in each.
fn samples(from: u64, until: u64, more: &ImuIncrement) -> Vec<SensorEvent> {
    let sample = ImuIncrement {
        angle: rest(STEP).angle + more.angle,
        velocity: rest(STEP).velocity + more.velocity,
        interval: STEP,
    };
    let ends = (from..=until).step_by(10_000).skip(1);
    ends.map(|end| event(end, SensorSample::Imu(sample))).collect()
}

/// What a gyroscope reads too much over a step if it is off by `rate` in rad/s about the axis to the right.
fn pitching(rate: f64) -> ImuIncrement {
    ImuIncrement {
        angle: Vec3::forward_right_down::<radian>(0.0, rate * STEP.as_seconds(), 0.0),
        velocity: Vec3::zeros(),
        interval: STEP,
    }
}

/// What an accelerometer reads over a step of a vehicle that speeds up by `rate` in m/s^2.
fn speeding_up(rate: f64) -> ImuIncrement {
    ImuIncrement {
        angle: Vec3::zeros(),
        velocity: Vec3::forward_right_down::<meter_per_second>(rate * STEP.as_seconds(), 0.0, 0.0),
        interval: STEP,
    }
}

/// When the INS levelled itself.
fn times(reports: &[MeasurementReport]) -> Vec<u64> {
    let of_kind = reports.iter().filter(|report| report.kind == MeasurementKind::Gravity);
    of_kind
        .inspect(|report| assert_eq!((report.outcome, report.degrees_of_freedom), (Outcome::Accepted, 3)))
        .map(|report| report.measured_at.0)
        .collect()
}

/// How far the state is tilted off that at the start, in degrees, and how fast it is, in m/s.
fn tilt_and_speed(ins: &EkfIns) -> [f64; 2] {
    let solution = ins.solution();
    let tilt = (start().attitude.inverse() * solution.attitude)
        .raw()
        .angle()
        .to_degrees();
    [tilt, solution.velocity.norm().get::<meter_per_second>()]
}

#[test]
fn it_keeps_the_tilt_from_drifting_off() {
    // The bias of the gyroscope is 3 mrad/s off, and the filter isn't told that it might be.
    let events = samples(0, 60 * SECOND, &pitching(3e-3));
    let sure = |config: InsConfig| {
        let mut ins = ins_with(config);
        let reports = handle_all(&mut ins, &events);
        (tilt_and_speed(&ins), times(&reports).len())
    };
    let ([tilt, speed], count) = sure(config());
    assert!(
        tilt > 10.0 && speed > 50.0 && count == 0,
        "{tilt} degrees, {speed} m/s, {count} times"
    );
    let ([levelled, slower], count) = sure(levelling());
    assert!(
        levelled < 0.2 * tilt && slower < 0.2 * speed,
        "{levelled} degrees, {slower} m/s"
    );
    assert_eq!(count, 59);
}

#[test]
fn it_begins_a_second_after_the_last_fix() {
    let mut ins = ins_with(levelling());
    assert_eq!(
        times(&handle_all(&mut ins, &samples(0, 3 * SECOND, &pitching(0.0)))),
        [2, 3].map(|time| time * SECOND)
    );
    // Fixes that are half a second apart leave it no room.
    for half_second in 6..12 {
        let from = half_second * SECOND / 2;
        assert_eq!(times(&handle_all(&mut ins, &[gnss(from)])), []);
        assert_eq!(
            times(&handle_all(&mut ins, &samples(from, from + SECOND / 2, &pitching(0.0)))),
            []
        );
    }
    // The last of them was at 5.5 s.
    let reports = handle_all(&mut ins, &samples(6 * SECOND, 8 * SECOND, &pitching(0.0)));
    assert_eq!(times(&reports), [7 * SECOND + SECOND / 2]);
}

/// A fix that the filter rejects shows it nothing, however often one comes.
#[test]
fn fixes_that_are_rejected_do_not_keep_it_from_levelling() {
    let gate = GateConfig {
        inflation: 1.0,
        forced_after: None,
        ..GateConfig::default()
    };
    let mut ins = ins_with(InsConfig {
        gate: Some(gate),
        ..levelling()
    });
    let mut reports = Vec::new();
    for half_second in 0..12 {
        let from = half_second * SECOND / 2;
        reports.extend(handle_all(&mut ins, &samples(from, from + SECOND / 2, &pitching(0.0))));
        reports.extend(handle_all(&mut ins, &[far_off(from + SECOND / 2)]));
    }
    let on_fixes = reports.iter().filter(|report| report.kind != MeasurementKind::Gravity);
    assert_eq!(on_fixes.clone().count(), 24);
    assert!(on_fixes.into_iter().all(|report| report.outcome == Outcome::Rejected));
    assert_eq!(times(&reports), [2, 3, 4, 5, 6].map(|time| time * SECOND));
}

/// A fix that is 100 km up and climbs with 1 km/s.
fn far_off(at: u64) -> SensorEvent {
    let mut event = gnss(at);
    if let SensorSample::Gnss(fix) = &mut event.sample {
        fix.position = fix.position * 1.02;
        fix.velocity = FixVelocity::Full {
            velocity: Vec3::from_si(*fix.position.si() * 1e-4),
            covariance: Covariance::from_standard_deviations::<meter_per_second>([0.1; 3]),
        };
    }
    event
}

#[test]
fn a_gap_in_the_imu_data_begins_a_new_second() {
    let mut ins = ins_with(levelling());
    let mut events = samples(0, 2 * SECOND + SECOND / 2, &pitching(0.0));
    events.push(gap(5 * SECOND / 2, 3 * SECOND));
    events.extend(samples(3 * SECOND, 5 * SECOND, &pitching(0.0)));
    assert_eq!(
        times(&handle_all(&mut ins, &events)),
        [2, 4, 5].map(|time| time * SECOND)
    );
}

/// Speeding up at half of gravity makes the force 12% larger.
#[test]
fn a_second_in_which_the_vehicle_accelerates_hard_is_left_out() {
    let mut ins = ins_with(levelling());
    assert_eq!(
        times(&handle_all(&mut ins, &samples(0, 5 * SECOND, &speeding_up(4.9)))),
        []
    );
}

/// While the vehicle turns, the force is that along its axes at the end of the second.
#[test]
fn the_mean_force_is_along_the_axes_at_the_end() {
    let mut leveling = Leveling::new(acceleration(0.3), false, Micros(0));
    let state = start().mean::<f64, 0, 15>();
    // A quarter of a turn to the right in the second, with a force that stays north, as it would without gravity.
    let steps = 100_u32;
    let angle = std::f64::consts::FRAC_PI_2 / f64::from(steps);
    let mean = (0..2 * steps).find_map(|step| {
        let turned = angle * f64::from(step);
        let motion = Motion {
            rotation: Vec3::forward_right_down::<radian>(0.0, 0.0, angle),
            velocity: Vec3::<Body, _>::forward_right_down::<meter_per_second>(turned.cos(), -turned.sin(), 0.0)
                * 0.0981,
            duration: STEP.as_time(),
        };
        leveling.look(&motion, Micros(10_000 * u64::from(step + 1)), &state)
    });
    let force = *mean.unwrap().force.si();
    let turned = angle * f64::from(2 * steps);
    assert!((force.x - 9.81 * turned.cos()).abs() < 0.2, "{force}");
    assert!((force.y + 9.81 * turned.sin()).abs() < 0.2, "{force}");
}

/// A plane at 20 m/s that turns to the right by 0.1 rad/s speeds up by 2 m/s^2 to the right.
#[test]
fn what_turns_the_velocity_with_the_vehicle_is_left_out_and_makes_it_less_sure() {
    let mut leveling = Leveling::new(acceleration(0.3), false, Micros(0));
    let mut state = start().mean::<f64, 0, 15>();
    state.velocity = state.attitude * Vec3::<Body, _>::forward_right_down::<meter_per_second>(20.0, 0.0, 0.0);
    let motion = Motion {
        rotation: Vec3::forward_right_down::<radian>(0.0, 0.0, 0.1 * STEP.as_seconds()),
        velocity: Vec3::<Body, _>::forward_right_down::<meter_per_second>(0.0, 2.0, -9.81) * STEP.as_seconds(),
        duration: STEP.as_time(),
    };
    let mean = (1..=200).find_map(|step| leveling.look(&motion, Micros(10_000 * step), &state));
    let mean = mean.unwrap();
    let force = *mean.force.si();
    assert!(force.x.abs() < 0.11 && force.y.abs() < 0.01, "{force}");
    assert!((mean.sigma.value - 2.0_f64.hypot(0.3)).abs() < 1e-9);
}

/// A gyroscope that is off by as much as the filter knows doesn't pass for a turn.
#[test]
fn the_known_bias_of_the_gyroscopes_is_no_turn() {
    let mut leveling = Leveling::new(acceleration(0.3), false, Micros(0));
    let bias = Vec3::<Body, _>::forward_right_down::<radian_per_second>(0.02, 0.0, 0.02);
    let mut state = start().mean::<f64, 0, 15>();
    state.velocity = state.attitude * Vec3::<Body, _>::forward_right_down::<meter_per_second>(20.0, 0.0, 0.0);
    let state = state.with_biases(Vec3::zeros(), bias);
    let motion = Motion {
        rotation: bias * STEP.as_time(),
        velocity: Vec3::<Body, _>::forward_right_down::<meter_per_second>(0.0, 0.0, -9.81) * STEP.as_seconds(),
        duration: STEP.as_time(),
    };
    let mean = (1..=200).find_map(|step| leveling.look(&motion, Micros(10_000 * step), &state));
    let mean = mean.unwrap();
    let force = *mean.force.si();
    assert!(force.x.abs() < 1e-9 && force.y.abs() < 1e-9, "{force}");
    assert!((mean.sigma.value - 0.3).abs() < 1e-9);
}

#[test]
fn the_jacobian_matches_differences() {
    for turn_rate in [
        Vec3::zeros(),
        Vec3::forward_right_down::<radian_per_second>(0.1, -0.2, 0.3),
    ] {
        let mean = MeanForce {
            force: Vec3::zeros(),
            turn_rate,
            sigma: acceleration(0.3),
        };
        assert_jacobian_matches::<_, 3>("gravity", &GravityModel::<f64>::new(&mean));
    }
}

/// A vehicle that moves nose first at 10 m/s and turns by 0.1 rad/s has 1 m/s^2 to the right in its force, which tells how fast it
/// is.
#[test]
fn a_turn_tells_how_fast_a_vehicle_is_that_moves_nose_first() {
    // The filter begins with a vehicle that stands, but knows that this may be 10 m/s off.
    let mut start = start();
    start.sigmas.velocity = Velocity::new::<meter_per_second>(10.0);
    let filter = Ekf::new(
        start.mean::<f64, 0, 15>(),
        Dense::new(start.covariance().unwrap()).unwrap(),
    )
    .unwrap();
    let error_after = |moves_nose_first: bool| {
        let config = InsConfig {
            moves_nose_first,
            ..levelling()
        };
        let mut ins = EkfIns::new(filter.clone(), Micros(0), config).unwrap();
        let turn = ImuIncrement {
            angle: Vec3::forward_right_down::<radian>(0.0, 0.0, 0.1 * STEP.as_seconds()),
            velocity: Vec3::forward_right_down::<meter_per_second>(0.0, STEP.as_seconds(), 0.0),
            interval: STEP,
        };
        let reports = handle_all(&mut ins, &samples(0, 20 * SECOND, &turn));
        assert!(times(&reports).len() > 10);
        let solution = ins.solution();
        let velocity = solution.attitude.inverse() * solution.velocity;
        (velocity - Vec3::forward_right_down::<meter_per_second>(10.0, 0.0, 0.0))
            .norm()
            .get::<meter_per_second>()
    };
    let [other, nose_first] = [false, true].map(error_after);
    assert!(other > 10.0 && nose_first < 1.0, "{other} m/s, {nose_first} m/s");
}

/// Learns from a vehicle that `speeds_up` by so much in each second while fixes show its velocity, and returns how far off it then
/// takes the force to be.
fn learned(moves_nose_first: bool, speeds_up: impl Fn(u64) -> f64) -> f64 {
    let mut leveling = Leveling::new(acceleration(0.3), moves_nose_first, Micros(0));
    let state = start().mean::<f64, 0, 15>();
    let mut look = |step: u64, rate: f64, is_aided: bool| {
        let motion = Motion {
            rotation: Vec3::zeros(),
            velocity: Vec3::<Body, _>::forward_right_down::<meter_per_second>(rate, 0.0, -9.81) * STEP.as_seconds(),
            duration: STEP.as_time(),
        };
        let now = Micros(step.saturating_mul(10_000));
        let mean = leveling.look(&motion, now, &state);
        if is_aided {
            leveling.note_aid(now);
        }
        mean.map(|mean| mean.sigma.value)
    };
    for step in 0..60_000 {
        assert_eq!(look(step, speeds_up(step / 100), true), None);
    }
    (60_000..60_300).find_map(|step| look(step, 0.0, false)).unwrap()
}

#[test]
fn it_learns_how_a_vehicle_accelerates_that_moves_nose_first() {
    // 1 m/s^2 for ten seconds, and then as much the other way.
    let gathers_speed = |second: u64| if (second / 10).is_multiple_of(2) { 1.0 } else { -1.0 };
    let sigma = learned(true, gathers_speed);
    assert!((sigma - 5.0_f64.sqrt()).abs() < 0.3, "{sigma}");
    assert!((learned(false, gathers_speed) - 0.3).abs() < 1e-9);
    // What changes from one second to the next doesn't pass for a tilt.
    let shakes = |second: u64| if second.is_multiple_of(2) { 1.0 } else { -1.0 };
    let sigma = learned(true, shakes);
    assert!(sigma < 0.35, "{sigma}");
}

#[test]
fn it_only_levels_itself_if_the_config_asks() {
    assert_eq!(config().unaided_acceleration, None);
    let resting: Vec<_> = (1..=500).map(|step| imu(10_000 * step)).collect();
    assert_eq!(handle_all(&mut ins_with(config()), &resting), []);
}
