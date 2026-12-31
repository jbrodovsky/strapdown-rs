//! Filters whose blocks of states a config chooses.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    BlockSigmas, CalibrationSigmas, Estimator, Geodetic, Ins, LatitudeLongitude, MeasurementKind, MeasurementReport,
    Micros, NavState, Observer, Outcome, SensorEvent, SensorSource, SourceId, StartBiases, StartSigmas, StartState,
    StateBlock, Vec3, blocks,
};
use strapdown_cli::config::{EstimatorConfig, EstimatorKind, LateMeasurements};
use strapdown_cli::replay::AnyIns;
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Weave};

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// The start of a weave of 60 s, and what an IMU and a GNSS receiver measure in it.
fn drive() -> (StartState, Vec<SensorEvent>) {
    let place = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    let motion = PrescribedMotion::new(Geodetic::new(place, meters(100.0)).unwrap(), Weave::default());
    let receiver = GnssErrors {
        sky: None,
        position_ned: [1.5, 1.5, 3.0].map(meters),
        velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(200_000),
        first_at: Micros(204_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    };
    let (step, end) = (Micros(10_000), Micros(60_000_000));
    let mut sensors =
        SimulatedSensors::new(motion, ImuErrors::bmi088(), step, Some(receiver), end, Seed::single(7)).unwrap();
    let truth = sensors.truth();
    let start = StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: meters(2.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.2),
            tilt: Angle::new::<angle::radian>(0.02),
            heading: Angle::new::<angle::radian>(0.05),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: Length::default(),
            mag_bias: strapdown::uom::si::f64::MagneticFluxDensity::default(),
        },
    };
    let mut events = Vec::new();
    while let Some(event) = sensors.next().unwrap() {
        events.push(event);
    }
    (start, events)
}

fn ekf(text: &str) -> EstimatorConfig {
    toml::from_str(&format!("kind = \"ekf\"\n{text}")).unwrap()
}

fn fly(ins: &mut dyn Estimator, events: &[SensorEvent]) -> Vec<MeasurementReport> {
    let mut reports = Vec::new();
    for event in events {
        ins.handle(event, &mut |report| reports.push(report)).unwrap();
    }
    reports
}

/// Asserts that two filters believe the same, up to the last digits.
fn assert_alike(one: &dyn Estimator, other: &dyn Estimator) {
    let (believed, expected) = (one.solution(), other.solution());
    let off = (believed.position - expected.position).si().norm();
    assert!(off < 1e-6, "{off} m apart");
    let off = (believed.velocity - expected.velocity).si().norm();
    assert!(off < 1e-8, "{off} m/s apart");
    let (believed, expected) = (one.joint_covariance(), other.joint_covariance());
    for (believed, expected) in believed.diagonal().iter().zip(expected.diagonal().iter()) {
        assert!((believed / expected - 1.0).abs() < 1e-6, "{believed} is not {expected}");
    }
}

/// The filter with room for all blocks is that of the library with the list of them.
fn assert_as_with_the_list<const E: usize, const N: usize, const B: u32>(text: &str, sigmas: &BlockSigmas) {
    let (mut start, events) = drive();
    start.biases.accel = Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.02, 0.01, 0.03);
    start.biases.gyro = Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.001, 0.0, 0.0);
    let config = ekf(text);
    let mut chosen = AnyIns::new(&config, &start, None).unwrap();
    let covariance = Dense::new(start.covariance_with_blocks::<f64, N, B>(sigmas).unwrap()).unwrap();
    let filter: Ekf<NavState<f64, E, N, B>> = Ekf::new(start.mean_with_blocks(), covariance).unwrap();
    let settings = EstimatorConfig::new(EstimatorKind::Ekf).ins_config().unwrap();
    let mut listed = Ins::new(filter.with_covariance_reset(true), start.time, settings).unwrap();
    let reports = fly(&mut chosen, &events);
    let expected = fly(&mut listed, &events);
    assert_eq!(reports.len(), expected.len());
    assert_alike(&chosen, &listed);
    let states = |layout: strapdown::StateLayout| layout.states().collect::<Vec<_>>();
    assert_eq!(states(chosen.layout()), states(NavState::<f64, E, N, B>::layout()));
}

#[test]
fn a_filter_without_the_bias_of_the_accelerometer() {
    const LIST: u32 = blocks::GYRO_BIAS;
    assert_as_with_the_list::<{ blocks::extra_states(LIST) }, { blocks::error_states(LIST) }, LIST>(
        "[blocks.accel_bias]\nrole = \"left_out\"\n",
        &BlockSigmas::default(),
    );
}

#[test]
fn a_filter_with_a_lever_arm_and_a_lasting_error() {
    const LIST: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::GNSS_LEVER_ARM | blocks::GNSS_ERROR;
    let sigmas = BlockSigmas {
        gnss_lever_arm: meters(0.3),
        ..BlockSigmas::default()
    };
    assert_as_with_the_list::<{ blocks::extra_states(LIST) }, { blocks::error_states(LIST) }, LIST>(
        "[blocks]\ngnss_lever_arm = { start_m = 0.3 }\ngnss_error = {}\n",
        &sigmas,
    );
}

#[test]
fn a_filter_with_a_part_of_the_calibration() {
    const LIST: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::GYRO_SCALE;
    assert_as_with_the_list::<{ blocks::extra_states(LIST) }, { blocks::error_states(LIST) }, LIST>(
        "[blocks.gyro_scale]\n",
        &BlockSigmas::from(CalibrationSigmas::default()),
    );
}

/// A block that is considered makes the others as uncertain as it is, and is never corrected.
#[test]
fn a_considered_bias_stays_what_it_was() {
    let (start, events) = drive();
    let after = |text: &str| {
        let mut ins = AnyIns::new(&ekf(text), &start, None).unwrap();
        fly(&mut ins, &events);
        ins
    };
    let considered = after("[blocks.gyro_bias]\nrole = \"considered\"\n");
    let estimated = after("[blocks.gyro_bias]\n");
    assert_eq!(considered.solution().gyro_bias, start.biases.gyro);
    assert_ne!(estimated.solution().gyro_bias, start.biases.gyro);
    let heading = |ins: &AnyIns| ins.joint_covariance()[(8, 8)];
    assert!(heading(&considered) > heading(&estimated));
}

/// Without a list, nothing has changed. With one that asks for what the sensors ask for anyway, it is the same filter.
#[test]
fn a_list_of_what_is_there_anyway_changes_nothing() {
    let (start, events) = drive();
    let mut plain = AnyIns::new(&EstimatorConfig::new(EstimatorKind::Ekf), &start, None).unwrap();
    let mut listed = AnyIns::new(&ekf("[blocks.gyro_bias]\nrole = \"estimated\"\n"), &start, None).unwrap();
    fly(&mut plain, &events);
    fly(&mut listed, &events);
    assert_alike(&plain, &listed);
}

/// The room that the filter has for the wind and the current is no use of a sensor for them.
#[test]
fn a_sensor_without_its_block_is_not_used() {
    let (start, _) = drive();
    let ins = AnyIns::new(&ekf("[blocks.gnss_lever_arm]\n"), &start, None).unwrap();
    assert!(ins.layout().has(StateBlock::GnssLeverArm));
    assert!(!ins.layout().has(StateBlock::Wind));
    let speed = strapdown::Reading {
        value: Velocity::new::<velocity::meter_per_second>(3.0),
        sigma: Velocity::new::<velocity::meter_per_second>(0.1),
    };
    let samples = [(
        strapdown::SensorSample::WaterSpeed(strapdown::WaterSpeedSample {
            source: SourceId(0),
            forward: Some(speed),
            right: None,
        }),
        MeasurementKind::WaterSpeed(SourceId(0)),
    )];
    for (sample, kind) in samples {
        let event = SensorEvent {
            measured_at: start.time,
            available_at: start.time,
            sample,
        };
        let reports = fly(&mut ins.clone(), &[event]);
        assert_eq!(reports.len(), 1);
        assert_eq!((reports[0].kind, reports[0].outcome), (kind, Outcome::Unused));
        let mut with_block = AnyIns::new(&ekf("[blocks.water_current]\n"), &start, None).unwrap();
        assert_ne!(fly(&mut with_block, &[event])[0].outcome, Outcome::Unused);
    }
    let seen = |ins: &AnyIns| {
        ins.observations()
            .any(|seen| matches!(seen.observer, Observer::Measurement(MeasurementKind::WaterSpeed(_))))
    };
    assert!(!seen(&ins));
}

#[test]
fn what_does_not_go_together_is_refused_with_the_reason() {
    let (start, _) = drive();
    for (text, reason) in [
        (
            "baro = true\n[blocks.baro_bias]\nrole = \"left_out\"",
            "blocks.baro_bias: it can't be left out",
        ),
        (
            "mag = true\n[blocks.mag_bias]\nrole = \"left_out\"",
            "blocks.mag_bias: it can't be left out",
        ),
        (
            "airspeed = true\n[blocks.wind]\nrole = \"left_out\"",
            "blocks.wind: it can't be left out",
        ),
        (
            "gnss_lasting_error_ned_m = [1.0, 1.0, 1.0]\n[blocks.gnss_error]",
            "gnss_lasting_error_ned_m: it has no use",
        ),
        (
            "[blocks.gnss_error]\ndeviation_m = 0.0",
            "blocks.gnss_error.deviation_m: it must be",
        ),
        (
            "[blocks.gnss_delay]\nstart_s = inf",
            "blocks.gnss_delay.start_s: it must be",
        ),
    ] {
        let error = AnyIns::new(&ekf(text), &start, None).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
    let mut unscented = ekf("[blocks.wind]");
    unscented.kind = EstimatorKind::Ukf;
    let error = AnyIns::new(&unscented, &start, None).unwrap_err().to_string();
    assert!(error.contains("only `kind = \"ekf\"`"), "{error}");
}

/// With every block and 64 stored steps it is large, and has to fit on the stack of a thread all the same.
#[test]
fn every_block_goes_with_every_way_to_be_late() {
    let (start, events) = drive();
    let all = "[blocks]\naccel_scale = {}\naccel_misalignment = {}\ngyro_scale = {}\ngyro_misalignment = {}\n\
               gnss_lever_arm = {}\ngnss_error = {}\nodometer_scale = {}\nwater_current = {}\ngnss_delay = {}\nwind = {}\n\
               baro_bias = {}\nmag_bias = {}\n";
    for late in [
        LateMeasurements::Unused,
        LateMeasurements::Rollback,
        LateMeasurements::DelayedHorizon,
    ] {
        let mut config = ekf(all);
        config.late_measurements = late;
        let mut ins = AnyIns::new(&config, &start, None).unwrap();
        assert_eq!(ins.layout().states().count(), 49);
        fly(&mut ins, events.get(..200).unwrap());
    }
}
