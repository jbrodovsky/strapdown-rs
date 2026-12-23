//! Flights with a real JSBSim.
//!
//! Those that need it are ignored unless asked for, since it is a program that has to be installed:
//!
//! ```bash
//! pip install jsbsim
//! cargo test --release -p strapdown-jsbsim -- --include-ignored
//! ```
//!
//! `JSBSIM_PROGRAM` names the program if it isn't `jsbsim` in the `PATH`.

// Clippy lets tests panic, but takes the helpers in this file for library code without this.
#![cfg(test)]

#[path = "../examples/fly/pilot.rs"]
mod pilot;

use std::path::Path;
use std::thread::sleep;
use std::time::Duration;

use pilot::{CRUISE_SPEED, DURATION, START_HEIGHT, Situation, plan, start, steer};
use strapdown::{
    Geodetic, ImuIncrement, Micros, Motion, NavState15, Plant, SensorSample, SensorSource, Vec3, mechanize,
};
use strapdown_jsbsim::{Aircraft, Config, ConfigBuilder, Controls, JsbSim, JsbSimError};

/// The default time between IMU samples.
const IMU_INTERVAL: Micros = Micros(10_000);

fn builder() -> ConfigBuilder {
    let program = std::env::var_os("JSBSIM_PROGRAM").unwrap_or_else(|| "jsbsim".into());
    Config::builder(start()).program(program)
}

fn aircraft() -> JsbSim {
    JsbSim::new(&builder().build().unwrap()).unwrap()
}

/// The time `duration` after `time`.
fn after(time: Micros, duration: Micros) -> Micros {
    Micros(time.0.checked_add(duration.0).unwrap())
}

/// Takes all the IMU samples that are waiting. `sampled` is the time of the last one before them.
fn samples(aircraft: &mut JsbSim, sampled: &mut Micros) -> Vec<ImuIncrement> {
    let mut samples = Vec::new();
    while let Some(event) = aircraft.next().unwrap() {
        let SensorSample::Imu(sample) = event.sample else {
            panic!("not an IMU sample: {event:?}");
        };
        *sampled = after(*sampled, IMU_INTERVAL);
        assert_eq!(event.measured_at, *sampled);
        assert_eq!(event.available_at, event.measured_at);
        assert_eq!(sample.interval, IMU_INTERVAL);
        samples.push(sample);
    }
    samples
}

/// How a flight ended: the true state, and that of an INS that saw only the IMU's samples.
struct Flown {
    truth: NavState15<f64>,
    navigation: NavState15<f64>,
    largest_roll: f64,
}

/// Flies the pilot's plan.
fn fly() -> Flown {
    let mut aircraft = aircraft();
    let mut navigation = *aircraft.truth();
    let (mut rate, mut previous, mut sampled, mut largest_roll) = (Vec3::zeros(), None, Micros(0), 0.0_f64);
    while aircraft.time() < DURATION {
        let now = aircraft.time();
        let situation = Situation::new(aircraft.truth()).unwrap();
        largest_roll = largest_roll.max(situation.roll);
        aircraft.command(now, &steer(&situation, rate, plan(now))).unwrap();
        aircraft.advance(after(now, IMU_INTERVAL)).unwrap();
        for sample in samples(&mut aircraft, &mut sampled) {
            rate = sample.angle / sample.interval.as_seconds();
            navigation = mechanize(&navigation, &Motion::corrected(previous.as_ref(), &sample));
            previous = Some(sample);
        }
    }
    assert_eq!(sampled, DURATION);
    Flown {
        truth: *aircraft.truth(),
        navigation,
        largest_roll,
    }
}

#[test]
#[ignore = "needs JSBSim"]
fn the_trainer_turns_and_climbs_in_lockstep() {
    let flown = fly();
    let end = Situation::new(&flown.truth).unwrap();
    let place = Geodetic::from_ecef(&flown.truth.position).unwrap();
    println!("{end:?}");
    assert!(flown.largest_roll > 0.4, "it banked {} rad at most", flown.largest_roll);
    assert!((end.heading.to_degrees() - 90.0).abs() < 2.0);
    assert!((end.height - (START_HEIGHT + 20.0)).abs() < 2.0);
    assert!((end.speed - CRUISE_SPEED).abs() < 1.0);
    // Forty to fifty seconds to the east at 18 m/s, and ten to the north before that.
    let moved = place.ned_to_ecef().inverse() * (flown.truth.position - start().position.to_ecef());
    assert!((700.0..900.0).contains(&moved.raw().y) && (150.0..300.0).contains(&moved.raw().x));

    // The increments must be those of the motion: an INS without any aiding stays with it.
    let position = (flown.navigation.position - flown.truth.position).norm();
    let velocity = (flown.navigation.velocity - flown.truth.velocity).norm();
    let attitude = flown.navigation.attitude.raw().angle_to(flown.truth.attitude.raw());
    println!("navigation is off by {position:e} m, {velocity:e} m/s, {attitude:e} rad");
    assert!(position < 0.1 && velocity < 1e-3 && attitude < 1e-5);
}

#[test]
#[ignore = "needs JSBSim"]
fn a_flight_repeats_bit_for_bit() {
    let (first, second) = std::thread::scope(|scope| {
        let first = scope.spawn(fly);
        let second = scope.spawn(fly);
        (first.join().unwrap(), second.join().unwrap())
    });
    assert_eq!(first.truth, second.truth);
    assert_eq!(first.navigation, second.navigation);
}

/// Half a second with a control pushed at 0.1 s, advanced in steps of `stride`.
fn nudge(stride: Micros, pause: Duration) -> NavState15<f64> {
    let mut aircraft = aircraft();
    while aircraft.time() < Micros(500_000) {
        if aircraft.time() == Micros(100_000) {
            let controls = Controls {
                aileron: 0.3,
                throttle: 0.6,
                ..Controls::default()
            };
            aircraft.command(aircraft.time(), &controls).unwrap();
        }
        sleep(pause);
        aircraft.advance(after(aircraft.time(), stride)).unwrap();
    }
    *aircraft.truth()
}

#[test]
#[ignore = "needs JSBSim"]
fn neither_the_wall_clock_nor_the_stride_changes_a_flight() {
    let fine = nudge(Micros(2_500), Duration::ZERO);
    let coarse = nudge(Micros(100_000), Duration::from_millis(100));
    assert_eq!(fine, coarse);
}

#[test]
#[ignore = "needs JSBSim"]
fn each_control_pushes_the_way_that_it_says() {
    // The change of the angular rate within 0.1 s, against that with all controls at zero.
    let rate_after = |controls: Controls| {
        let mut aircraft = aircraft();
        aircraft.command(Micros(0), &controls).unwrap();
        aircraft.advance(Micros(100_000)).unwrap();
        let last = samples(&mut aircraft, &mut Micros(0)).pop().unwrap();
        (
            *(last.angle / last.interval.as_seconds()).raw(),
            aircraft.truth().velocity.norm(),
        )
    };
    let zero = Controls::default();
    let (still, slow) = rate_after(zero);
    assert!(rate_after(Controls { aileron: 0.2, ..zero }).0.x > still.x + 0.05);
    assert!(rate_after(Controls { elevator: 0.2, ..zero }).0.y < still.y - 0.05);
    assert!(rate_after(Controls { rudder: 0.2, ..zero }).0.z < still.z - 0.01);
    assert!(rate_after(Controls { throttle: 1.0, ..zero }).1 > slow + 0.1);
}

#[test]
#[ignore = "needs JSBSim"]
fn the_flight_starts_where_it_was_told_to() {
    let aircraft = aircraft();
    let begin = start();
    // One physics step of 2.5 ms has been made.
    let moved = aircraft.truth().position - begin.position.to_ecef();
    assert!((moved.norm() - CRUISE_SPEED * 0.0025).abs() < 1e-3, "{moved:?}");
    let to_ned = begin.position.ned_to_ecef().inverse();
    assert!((to_ned * aircraft.truth().velocity - begin.velocity).norm() < 0.05);
    let turned = (to_ned * aircraft.truth().attitude)
        .raw()
        .angle_to(begin.attitude.raw());
    assert!(turned < 1e-3, "{turned}");
}

#[test]
#[ignore = "needs JSBSim"]
fn commands_and_times_that_do_not_fit_are_refused_and_change_nothing() {
    let mut aircraft = aircraft();
    aircraft.advance(Micros(10_000)).unwrap();
    let zero = Controls::default();
    for time in [Micros(0), Micros(20_000)] {
        assert!(matches!(aircraft.command(time, &zero), Err(JsbSimError::Time { .. })));
    }
    for time in [Micros(7_500), Micros(11_000)] {
        assert!(matches!(aircraft.advance(time), Err(JsbSimError::Time { .. })));
    }
    let too_much = Controls { throttle: 2.0, ..zero };
    assert!(matches!(
        aircraft.command(Micros(10_000), &too_much),
        Err(JsbSimError::Invalid { .. })
    ));
    assert_eq!(aircraft.time(), Micros(10_000));
    aircraft.advance(Micros(10_000)).unwrap();
    aircraft.advance(Micros(20_000)).unwrap();
    assert_eq!(samples(&mut aircraft, &mut Micros(0)).len(), 2);
}

#[test]
#[ignore = "needs JSBSim"]
fn an_aircraft_can_come_from_a_folder() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
    let installed = |name: &str| Aircraft::Installed {
        root: root.clone(),
        name: name.to_owned(),
    };
    let config = builder().aircraft(installed("strapdown-trainer")).build().unwrap();
    let mut own = JsbSim::new(&config).unwrap();
    own.advance(Micros(100_000)).unwrap();
    let mut shipped = aircraft();
    shipped.advance(Micros(100_000)).unwrap();
    assert_eq!(own.truth(), shipped.truth());

    let config = builder().aircraft(installed("no-such-aircraft")).build().unwrap();
    let error = JsbSim::new(&config).unwrap_err();
    assert!(matches!(error, JsbSimError::Ended { .. }), "{error}");
    assert!(error.to_string().contains("no-such-aircraft"), "{error}");
}

#[test]
fn a_missing_program_is_named() {
    let config = Config::builder(start()).program("no-such-jsbsim").build().unwrap();
    let error = JsbSim::new(&config).unwrap_err();
    assert!(matches!(error, JsbSimError::NotRun { .. }), "{error}");
    assert!(error.to_string().contains("no-such-jsbsim"), "{error}");
}

#[cfg(unix)]
#[test]
fn a_program_that_is_not_jsbsim_does_not_hang() {
    // `true` ends at once.
    let config = Config::builder(start()).program("true").build().unwrap();
    assert!(matches!(JsbSim::new(&config), Err(JsbSimError::Ended { .. })));
}
