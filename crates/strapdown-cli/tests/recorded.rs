//! What a log shows of the states of an estimator, and where its errors come from: as the scenario that the log is of.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::{fs, str};

use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Length, Pressure, Time, Velocity};
use strapdown::uom::si::{acceleration, angular_velocity, length, pressure, time, velocity};
use strapdown_cli::config::{EstimatorConfig, EstimatorKind};
use strapdown_cli::scenario::Scenario;
use strapdown_cli::simulation::{
    ObservabilityReport, SimulationError, error_budget, error_budget_of_log, observability, observability_of_log,
    repeat,
};
use strapdown_physics::{BaroErrors, GnssErrors, ImuErrors, SensorErrors};

/// A car that drives on, turns and drives on, with an outage of its receiver at the end.
const DRIVE: &str = r#"
    runs = { count = 1, duration_s = 40.0 }
    vehicle = { kind = "legs", speed_m_s = 20.0, legs = [{ for_s = 15.0 }, { for_s = 10.0, turn_deg = 90.0 }, { for_s = 15.0 }] }
    fault = [{ kind = "outage", sensor = "gnss", from_s = 30.0 }]
    estimator = [{ kind = "ekf", imu = "bmi088", baro = true }]

    [sensors]
    imu = "bmi088"
    gnss = { position_ned_m = [1.0, 1.0, 2.0], velocity_ned_m_s = [0.1, 0.1, 0.2] }
    baro = {}
"#;

/// The log of a run of `scenario`, in a folder that belongs to the test called `test`.
fn log_of(scenario: &Scenario, test: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("recorded").join(test);
    fs::create_dir_all(&folder).unwrap();
    let log = folder.join("run.mcap");
    repeat(scenario, 1, Some(&log)).unwrap();
    log
}

fn left_of(report: &ObservabilityReport) -> impl Iterator<Item = (String, f64)> {
    let states = report.states.iter();
    states.map(|state| (state.name(), state.left_at_the_end()))
}

/// The log has the noise of its sensors, so the numbers differ a little.
#[test]
fn a_log_shows_what_its_scenario_does() {
    let scenario = Scenario::from_toml(DRIVE).unwrap();
    let log = log_of(&scenario, "observed");
    let expected = &observability(&scenario).unwrap()[0];
    let found = &observability_of_log(&log, None, &scenario.estimator).unwrap()[0];
    assert_eq!(found.states.len(), expected.states.len());
    for ((name, expected), (other_name, found)) in left_of(expected).zip(left_of(found)) {
        assert_eq!(name, other_name);
        assert!((found - expected).abs() < 0.05, "{name}: {expected} and {found}");
    }
    let doing = found.parts_of_the_way.iter().map(|part| part.doing.as_str());
    assert_eq!(doing.collect::<Vec<_>>(), ["straight on", "turning", "straight on"]);
    let heading = found
        .states
        .iter()
        .find(|state| state.name() == "attitude down")
        .unwrap();
    assert_eq!(heading.shown_by.as_ref().unwrap().doing, "turning");
}

/// The errors that the sensors of the drive have.
fn errors_of_the_drive() -> SensorErrors {
    let speed = Velocity::new::<velocity::meter_per_second>;
    SensorErrors {
        gnss: Some(GnssErrors {
            position_ned: [1.0, 1.0, 2.0].map(Length::new::<length::meter>),
            velocity_ned: [0.1, 0.1, 0.2].map(speed),
            ..GnssErrors::zed_f9p_rtk()
        }),
        baro: Some(BaroErrors {
            // That is 4 m near the sea.
            bias: Pressure::new::<pressure::pascal>(48.05),
            ..BaroErrors::bmp388()
        }),
        ..SensorErrors::new(ImuErrors {
            accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_turn_on: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            ..ImuErrors::bmi088()
        })
    }
}

#[test]
fn a_log_has_the_budget_of_its_scenario() {
    let scenario = Scenario::from_toml(DRIVE).unwrap();
    let log = log_of(&scenario, "budgeted");
    let every = Time::new::<time::second>(10.0);
    let found = &error_budget_of_log(&log, None, &scenario.estimator, &errors_of_the_drive(), every).unwrap()[0];
    let times: Vec<_> = found.moments.iter().map(|moment| moment.time_s).collect();
    assert_eq!(times, [10.0, 20.0, 30.0, 40.0]);
    assert_eq!(found.left_out, [""; 0]);
    let expected = &error_budget(&scenario).unwrap()[0];
    let (expected, found) = (expected.moments.last().unwrap(), found.moments.last().unwrap());
    assert_eq!(expected.time_s, 40.0);
    let ratio = found.deviations.horizontal / expected.deviations.horizontal;
    assert!((ratio - 1.0).abs() < 0.02, "{found:?} and {expected:?}");
    for share in &expected.sources {
        let same = found.sources.iter().find(|other| other.source == share.source).unwrap();
        let difference = same.parts.horizontal - share.parts.horizontal;
        assert!(difference.abs() < 0.02, "{same:?} and {share:?}");
    }
}

/// What a filter assumes of a receiver doesn't change the receiver. The fixes of the drive state their errors as they are.
#[test]
fn a_receiver_that_only_states_its_noise_has_the_budget_of_one_whose_noise_is_known() {
    let blocks = "baro = true, blocks = { gnss_error = { deviation_m = 0.9, time_constant_s = 60.0 } }";
    let scenario = Scenario::from_toml(&DRIVE.replace("baro = true", blocks)).unwrap();
    let log = log_of(&scenario, "stated");
    let known = errors_of_the_drive();
    let only_stated = SensorErrors { gnss: None, ..known };
    let noise_at_the_end = |errors: &SensorErrors| {
        let every = Time::new::<time::second>(10.0);
        let budget = error_budget_of_log(&log, None, &scenario.estimator, errors, every).unwrap();
        let end = budget[0].moments.last().unwrap();
        let share = end.sources.iter().find(|share| share.source == "GNSS position noise");
        share.unwrap().parts.horizontal * end.deviations.horizontal.powi(2)
    };
    let (known, stated) = (noise_at_the_end(&known), noise_at_the_end(&only_stated));
    assert!((stated / known - 1.0).abs() < 1e-3, "{stated} and {known} m²");
}

#[test]
fn what_no_analysis_can_do_is_refused() {
    let scenario = Scenario::from_toml(DRIVE).unwrap();
    let log = log_of(&scenario, "refused");
    assert!(matches!(
        observability_of_log(&log, None, &[]),
        Err(SimulationError::NoEstimator)
    ));
    let ukf = [EstimatorConfig::new(EstimatorKind::Ukf)];
    let refused = observability_of_log(&log, None, &ukf).unwrap_err().to_string();
    assert!(
        refused.contains("only an `ekf` can say what its measurements show"),
        "{refused}"
    );
    let two_receivers = SensorErrors {
        more_gnss: [errors_of_the_drive().gnss, None],
        ..errors_of_the_drive()
    };
    let every = Time::new::<time::second>(1.0);
    let refused = error_budget_of_log(&log, None, &scenario.estimator, &two_receivers, every).unwrap_err();
    assert!(refused.to_string().contains("one receiver"), "{refused}");
    for seconds in [0.0, 0.000_000_1] {
        let interval = Time::new::<time::second>(seconds);
        let refused =
            error_budget_of_log(&log, None, &scenario.estimator, &errors_of_the_drive(), interval).unwrap_err();
        assert!(refused.to_string().contains("more than zero"), "{refused}");
    }
}

/// `strapdown observe` takes a log by the config that replays it.
#[test]
fn the_command_observes_a_log() {
    let scenario = Scenario::from_toml(DRIVE).unwrap();
    let log = log_of(&scenario, "command");
    let config = log.with_file_name("replay.toml");
    let text = "[source]\nkind = \"recording\"\npath = \"run.mcap\"\n\n[[estimator]]\nkind = \"ekf\"\nimu = \"bmi088\"\n\n[output]\nfolder = \"out\"\n";
    fs::write(&config, text).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_strapdown"))
        .current_dir(log.parent().unwrap())
        .args(["observe", "replay.toml"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", str::from_utf8(&output.stderr).unwrap());
    let table = str::from_utf8(&output.stdout).unwrap();
    assert!(table.contains("turning, 16 to 24 s"), "{table}");
}
