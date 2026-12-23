//! Flights from config files. Together with the two examples, they fly every value of every key.
//!
//! Four of them have another path law each, and state all that the law can be told. The numbers are the defaults, or
//! close to them.

use std::fs;

use strapdown::uom::si::f64::Length;
use strapdown::uom::si::length;
use strapdown_cli::config::FlightConfig;
use strapdown_cli::fly;

use crate::common::folder;

/// A line of 200 m, and then a circle and a half to the left.
const MULTIROTOR: &str = r#"
[vehicle]
kind = "multirotor"

[[leg]]
kind = "line"
north_m = 200
east_m = 0
height_m = 270
speed_m_s = 5

[[leg]]
kind = "orbit"
north_m = 200
east_m = -20
height_m = 270
radius_m = 20
direction = "left"
turns = 1.5
speed_m_s = 5
"#;

/// The same for the aircraft, five times as fast.
const FIXED_WING: &str = r#"
[vehicle]
kind = "fixed-wing"

[[leg]]
kind = "line"
north_m = 1000
east_m = 0
height_m = 350
speed_m_s = 25

[[leg]]
kind = "orbit"
north_m = 1000
east_m = -120
height_m = 350
radius_m = 120
direction = "left"
turns = 1.5
speed_m_s = 25
"#;

/// The noise is that of the simulated IMU.
const ESTIMATOR: &str = r"
name = 'the estimator'
accel_noise_m_s2_per_sqrt_hz = 8.6e-3
gyro_noise_rad_s_per_sqrt_hz = 1.2e-3
accel_bias_walk_m_s2_per_sqrt_s = 1e-4
gyro_bias_walk_rad_s_per_sqrt_s = 1e-6
gnss_scale = 1.1
gnss_lever_arm_m = [0.1, 0, -0.2]
baro = true
baro_bias_walk_m_per_sqrt_h = 12
mag = true
mag_bias_walk_ut_per_sqrt_h = 0.1
unmodeled_magnetic_field_ut = 0.5
";

/// Flies these `sections` along the legs of the `vehicle`. It must stay within `limit` metres RMS of each.
fn check(name: &str, vehicle: &str, limit: f64, sections: &str) {
    let folder = folder(&format!("settings_{name}"));
    let path = folder.join("flight.toml");
    let (output, parts) = (folder.join("out"), sections.replace("ESTIMATOR", ESTIMATOR));
    let file = format!(
        r#"
{parts}
{vehicle}
[source]
kind = "simulator"
seed = 1
date = 2026-06-21

[source.start]
latitude_deg = 45
longitude_deg = 10
height_m = 250
course_deg = 0

[output]
folder = '{}'
solution_interval_s = 0.1
"#,
        output.display()
    );
    fs::write(&path, file).unwrap();
    let summary = fly::run(&FlightConfig::read(&path).unwrap()).unwrap();
    println!("{name}: {summary}");
    assert_eq!(summary.legs.len(), 2);
    for leg in &summary.legs {
        assert!(
            leg.distance.rms < Length::new::<length::meter>(limit),
            "{name}: {summary}"
        );
    }
    assert!(summary.failures.is_empty(), "{name}: {summary}");
}

#[test]
fn a_multirotor_with_a_vector_field() {
    let sections = r#"
[source.wind]
kind = "none"

[source.sensors]
imu_vibration = 2
gnss = true
gnss_interval_s = 0.5
gnss_position_m = [1, 1, 2]
gnss_velocity_m_s = [0.05, 0.05, 0.1]
gnss_lever_arm_m = [0.1, 0, -0.2]
baro = true
mag = true
airspeed = true

[estimator]
kind = "ukf"
ESTIMATOR

[guidance]
kind = "vector-field"
approach_angle_deg = 60
gain_per_m = 0.16

[controller]
kind = "geometric"
"#;
    check("vector_field", MULTIROTOR, 2.0, sections);
}

#[test]
fn a_multirotor_with_pure_pursuit() {
    let sections = r#"
[source.wind]
kind = "gusts"
to_north_m_s = 3
to_east_m_s = -4
speed_at_20_feet_m_s = 15.4
height_above_ground_m = 50
airspeed_m_s = 5

[source.sensors]
gnss_lever_arm_m = [0.1, 0, -0.2]

[estimator]
kind = "ekf"
ESTIMATOR
gate = false

[guidance]
kind = "pure-pursuit"
lookahead_m = 15

[controller]
kind = "pid"
"#;
    check("pure_pursuit", MULTIROTOR, 2.0, sections);
}

#[test]
fn a_fixed_wing_with_a_line_of_sight() {
    let sections = r#"
[source.wind]
kind = "gusts"
to_north_m_s = 3.75
to_east_m_s = -5
speed_at_20_feet_m_s = 15.4
height_above_ground_m = 50
airspeed_m_s = 25

[source.sensors]
gnss_lever_arm_m = [0.1, 0, -0.2]
airspeed = true

[estimator]
kind = "ukf"
ESTIMATOR
gate = true
gate_probability = 0.999
gate_inflation = 1.5
gate_forced_after = 5

[guidance]
kind = "line-of-sight"
lookahead_m = 75

[controller]
kind = "pid"
"#;
    check("line_of_sight", FIXED_WING, 3.0, sections);
}

#[test]
fn a_fixed_wing_with_an_integral_line_of_sight() {
    let sections = r#"
[source.wind]
kind = "steady"
to_north_m_s = 3.75
to_east_m_s = -5

[source.sensors]
gnss_lever_arm_m = [0.1, 0, -0.2]

[estimator]
kind = "ekf"
ESTIMATOR

[guidance]
kind = "integral-line-of-sight"
lookahead_m = 75
integral_gain_m_s = 12.5

[controller]
kind = "geometric"
"#;
    check("integral_line_of_sight", FIXED_WING, 3.0, sections);
}

/// At 12 m/s, the x500 may turn its course at 0.65 rad/s. The orbit needs 1 rad/s, and it is flown slowly enough for
/// that.
#[test]
fn a_tight_orbit_before_a_fast_line() {
    let legs = r#"
[vehicle]
kind = "multirotor"

[[leg]]
kind = "orbit"
north_m = 0
east_m = 2
height_m = 250
radius_m = 2
direction = "right"
turns = 2
speed_m_s = 2

[[leg]]
kind = "line"
north_m = 300
east_m = 0
height_m = 250
speed_m_s = 12
"#;
    let parts = r#"
[estimator]
kind = "ekf"
ESTIMATOR
[guidance]
kind = "line-of-sight"

[controller]
kind = "geometric"
"#;
    check("tight_orbit", legs, 2.0, parts);
}
