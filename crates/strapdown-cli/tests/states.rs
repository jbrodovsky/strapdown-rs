//! What a config's filters estimate, as `strapdown states` lists it: against the filters, the reports of a replay and the examples.

use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use strapdown::{Observer, Outcome, StateLayout, blocks};
use strapdown_cli::config::{EstimatorConfig, EstimatorKind, ReplayConfig};
use strapdown_cli::log::{LogItem, LogReader};
use strapdown_cli::replay::{ReplayError, run};
use strapdown_cli::scenario::Scenario;
use strapdown_cli::simulation::repeat;
use strapdown_cli::states::{FilterReport, read};

/// A new folder for the files of the test `name`.
fn folder(name: &str) -> io::Result<PathBuf> {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("states").join(name);
    fs::remove_dir_all(&folder).ok();
    fs::create_dir_all(&folder)?;
    Ok(folder)
}

fn strapdown(arguments: &[&str]) -> io::Result<Output> {
    Command::new(env!("CARGO_BIN_EXE_strapdown")).args(arguments).output()
}

fn example(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples").join(name)
}

fn names(report: &FilterReport) -> BTreeSet<&'static str> {
    report.measurements.iter().map(|one| one.name).collect()
}

#[test]
fn the_keys_of_an_estimator_decide_its_states_and_measurements() {
    let plain = ["gnss_position", "gnss_velocity", "odometry", "position", "velocity"];
    for kind in [EstimatorKind::Ekf, EstimatorKind::Ukf] {
        for (baro, mag, airspeed, count, more) in [
            (false, false, false, 15, vec![]),
            (true, false, false, 19, vec!["baro_height"]),
            (false, true, false, 19, vec!["mag_heading"]),
            (true, true, false, 19, vec!["baro_height", "mag_heading"]),
            (false, false, true, 21, vec!["airspeed"]),
            (true, true, true, 21, vec!["airspeed", "baro_height", "mag_heading"]),
        ] {
            for imu_calibration in [false, true] {
                let config = EstimatorConfig {
                    baro,
                    mag,
                    airspeed,
                    imu_calibration,
                    ..EstimatorConfig::new(kind)
                };
                let report = FilterReport::of(&config).unwrap();
                let calibration = if imu_calibration { 18 } else { 0 };
                assert_eq!(report.states.len(), count + calibration, "{config:?}");
                let expected: BTreeSet<_> = plain.into_iter().chain(more.iter().copied()).collect();
                assert_eq!(names(&report), expected, "{config:?}");
            }
        }
    }
}

/// Simulates 20 s, replays them, and compares what the filter fused with what the list says that it can.
#[test]
fn a_config_chooses_the_blocks() {
    let text = "kind = \"ekf\"\nbaro = true\n[blocks]\naccel_bias = { role = \"considered\" }\n\
                mag_bias = { role = \"left_out\" }\ngnss_lever_arm = {}\n";
    let report = FilterReport::of(&toml::from_str(text).unwrap()).unwrap();
    let considered: Vec<_> = report.states.iter().filter(|state| state.considered).collect();
    assert_eq!(considered.len(), 3);
    assert!(considered.iter().all(|state| state.block == "accelerometer bias"));
    let blocks: BTreeSet<_> = report.states.iter().skip(9).map(|state| state.block).collect();
    let expected = [
        "accelerometer bias",
        "barometer bias",
        "GNSS lever arm",
        "gyroscope bias",
    ];
    assert_eq!(blocks, BTreeSet::from(expected));
    assert!(names(&report).contains("baro_height"));
    let shown = report.to_string();
    assert!(shown.contains("The filter only considers 9-11: "), "{shown}");
}

#[test]
fn a_replay_fuses_what_the_list_says() {
    let folder = folder("replay").unwrap();
    let log = folder.join("weave.mcap");
    let scenario = Scenario::from_toml(
        "runs = { count = 1, duration_s = 20.0 }\n\
         vehicle = { kind = \"weave\" }\n\
         place = { date = 2026-06-21 }\n\
         sensors = { imu = \"bmi088\", gnss = {}, baro = {}, mag = {} }\n\
         estimator = [{ kind = \"ekf\", baro = true, mag = true }]\n",
    )
    .unwrap();
    repeat(&scenario, 1, Some(&log)).unwrap();
    let config = folder.join("replay.toml");
    let text = format!(
        "source = {{ kind = \"recording\", path = '{}', date = 2026-06-21 }}\n\
         estimator = [{{ kind = \"ekf\", baro = true, mag = true }}]\n\
         output = {{ folder = '{}' }}\n",
        log.display(),
        folder.join("out").display()
    );
    fs::write(&config, text).unwrap();
    run(&ReplayConfig::read(&config).unwrap()).unwrap();

    let mut fused = BTreeSet::new();
    for record in LogReader::open(&folder.join("out/replay.mcap")).unwrap() {
        if let LogItem::Report { report, .. } = record.unwrap().item
            && report.outcome != Outcome::Unused
        {
            fused.insert(Observer::Measurement(report.kind).name());
        }
    }
    let expected = ["baro_height", "gnss_position", "gnss_velocity", "mag_heading"];
    assert_eq!(fused, BTreeSet::from(expected));
    assert!(names(&read(&config, None).unwrap()[0]).is_superset(&fused));
}

#[test]
fn it_reads_the_configs_of_replays_and_simulations() {
    for (file, estimators) in [
        ("replay.toml", 2),
        ("replay-outages.toml", 2),
        ("simulate.toml", 2),
        ("simulate-calibration.toml", 2),
        ("simulate-blocks.toml", 3),
        ("simulate-receivers.toml", 3),
    ] {
        let reports = read(&example(file), None).unwrap();
        assert_eq!(reports.len(), estimators, "{file}");
        assert!(reports.iter().all(|report| report.states.len() >= 15), "{file}");
    }
}

#[test]
fn the_command_prints_tables_and_writes_the_same_as_json() {
    let folder = folder("command").unwrap();
    let json = folder.join("states.json");
    let config = example("simulate-calibration.toml");
    let output = strapdown(&["states", config.to_str().unwrap(), "--json", json.to_str().unwrap()]).unwrap();
    assert!(output.status.success(), "{output:?}");
    let reports = read(&config, None).unwrap();
    let tables: Vec<_> = reports.iter().map(ToString::to_string).collect();
    assert_eq!(String::from_utf8(output.stdout).unwrap(), tables.join("\n"));

    let written: serde_json::Value = serde_json::from_str(&fs::read_to_string(&json).unwrap()).unwrap();
    assert_eq!(written, serde_json::to_value(&reports).unwrap());
    let first = &written[0];
    assert_eq!(first["states"][12]["block"], "gyroscope bias");
    assert_eq!(first["states"][12]["needed_by"], "gyroscope");
    assert_eq!(first["states"][0]["needed_by"], serde_json::Value::Null);
    assert_eq!(first["measurements"][0]["shows"], serde_json::json!([0, 1, 2]));
    assert_eq!(first["measurements"][0]["given_by"], "GNSS receiver");
}

/// A scenario has a vehicle, so its report says which measurements that vehicle gives. A replay's recording isn't read.
#[test]
fn a_scenario_says_which_measurements_its_vehicle_gives() {
    let given = |file: &str| {
        let reports = read(&example(file), None).unwrap();
        let measurements = reports[0].measurements.iter();
        measurements.map(|one| (one.name, one.in_scenario)).collect::<Vec<_>>()
    };
    let in_scenario = given("simulate.toml");
    assert!(in_scenario.contains(&("gnss_position", Some(true))), "{in_scenario:?}");
    assert!(in_scenario.contains(&("position", Some(false))), "{in_scenario:?}");
    assert!(given("replay.toml").iter().all(|(_, given)| given.is_none()));
    let printed = read(&example("simulate.toml"), None).unwrap()[0].to_string();
    assert!(printed.contains("in the scenario"), "{printed}");
    assert!(
        !read(&example("replay.toml"), None).unwrap()[0]
            .to_string()
            .contains("in the scenario")
    );
}

/// An assumption needs no sensor, so nothing is said of it. A sensor that the vehicle lacks is named under the table.
#[test]
fn a_scenario_names_the_sensors_that_an_estimator_counts_on_in_vain() {
    let text = fs::read_to_string(example("simulate.toml")).unwrap();
    let with_more = text.replacen(
        "kind = \"ekf\"",
        "kind = \"ekf\"\nbaro = true\nmag = true\nstandstill = true",
        1,
    );
    let folder = folder("counts-on").unwrap();
    let config = folder.join("scenario.toml");
    fs::write(&config, with_more).unwrap();
    let reports = read(&config, None).unwrap();
    let answer = |name: &str| {
        reports[0]
            .measurements
            .iter()
            .find(|one| one.name == name)
            .unwrap()
            .in_scenario
    };
    assert_eq!(answer("baro_height"), Some(false));
    assert_eq!(answer("standing_still"), None);
    let printed = reports[0].to_string();
    let line = "The vehicle of the scenario has no barometer or magnetometer, so nothing gives this estimator baro_height or \
                mag_heading.";
    assert!(printed.contains(line), "{printed}");
    // Another source than a GNSS receiver is not counted on.
    assert!(!reports[1].to_string().contains("The vehicle of the scenario"));
    let json = serde_json::to_value(&reports[0]).unwrap();
    assert_eq!(json["measurements"][2]["given_by"], "barometer");
}

#[test]
fn the_command_describes_the_navigators_that_no_config_has() {
    for (navigator, count, measurement) in [("local", 16, "range"), ("planar", 15, "mag_heading")] {
        let output = strapdown(&["states", "--navigator", navigator]).unwrap();
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.starts_with(&format!("{navigator}: {count} states\n")), "{text}");
        assert!(text.contains(&format!("\n{measurement} ")), "{text}");
    }
    assert!(!strapdown(&["states"]).unwrap().status.success());
}

#[test]
fn a_setting_that_cannot_be_used_is_an_error_with_the_name_of_the_estimator() {
    let config = folder("setting").unwrap().join("replay.toml");
    let text = |estimator: &str| {
        format!(
            "source = {{ kind = \"recording\", path = \"none.mcap\" }}\noutput = {{ folder = \"out\" }}\n{estimator}"
        )
    };
    let write = |estimator: &str| fs::write(&config, text(estimator));
    write("estimator = [{ name = \"mine\", kind = \"ekf\", gnss_scale = -1.0 }]").unwrap();
    let error = read(&config, None).unwrap_err();
    assert!(
        matches!(&error, ReplayError::Setting { name, .. } if name == "mine"),
        "{error}"
    );
    write("").unwrap();
    assert!(matches!(read(&config, None), Err(ReplayError::NoEstimator { .. })));
}

/// A filter that only the library builds: the settings of the config, and the states of a list.
#[test]
fn a_list_of_blocks_is_described_with_the_settings_of_a_config() {
    let config = EstimatorConfig {
        baro: true,
        mag: true,
        ..EstimatorConfig::new(EstimatorKind::Ekf)
    };
    let nine = FilterReport::with_layout(&config, &StateLayout::of_blocks(blocks::NONE).unwrap()).unwrap();
    assert_eq!(nine.states.len(), 9);
    assert!(!names(&nine).contains("baro_height") && !names(&nine).contains("mag_heading"));
    let list = blocks::GYRO_BIAS | blocks::MAG_BIAS;
    let compass = FilterReport::with_layout(&config, &StateLayout::of_blocks(list).unwrap()).unwrap();
    assert_eq!(compass.states.len(), 15);
    assert!(names(&compass).contains("mag_heading") && !names(&compass).contains("baro_height"));
    let all = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::BARO_BIAS | blocks::MAG_BIAS;
    let listed = FilterReport::with_layout(&config, &StateLayout::of_blocks(all).unwrap()).unwrap();
    let own = FilterReport::of(&config).unwrap();
    assert_eq!((&listed.states, &listed.measurements), (&own.states, &own.measurements));
    // The report says that it is of a list, and the config's own doesn't.
    assert_eq!(own.blocks, None);
    assert_eq!(compass.blocks, Some(vec!["gyroscope bias", "magnetometer bias"]));
    assert_eq!(nine.blocks, Some(vec![]));
    assert!(
        compass
            .to_string()
            .starts_with("ekf with gyroscope bias, magnetometer bias: 15 states")
    );
    assert!(nine.to_string().starts_with("ekf with no block: 9 states"));
    assert!(own.to_string().starts_with("ekf: 19 states"));
    assert!(!serde_json::to_string(&own).unwrap().contains("blocks"));
    assert!(serde_json::to_string(&nine).unwrap().contains("\"blocks\":[]"));
}

#[test]
fn the_command_takes_a_list_of_blocks() {
    let config = example("replay.toml");
    let config = config.to_str().unwrap();
    let output = strapdown(&["states", config, "--blocks", "gyro_bias,wind"]).unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let printed = String::from_utf8(output.stdout).unwrap();
    assert!(printed.contains("wind") && printed.contains("gyroscope bias"));
    assert!(!printed.contains("accelerometer bias"), "{printed}");
    let none = strapdown(&["states", config, "--blocks", "none"]).unwrap();
    assert!(!String::from_utf8(none.stdout).unwrap().contains("bias"));
    let unknown = strapdown(&["states", config, "--blocks", "clock"]).unwrap();
    assert!(!unknown.status.success());
    let both = strapdown(&["states", "--navigator", "local", "--blocks", "wind"]).unwrap();
    assert!(!both.status.success());
}

#[test]
fn the_command_takes_a_part_of_the_calibration_and_refuses_it_beside_the_whole() {
    let config = example("replay.toml");
    let config = config.to_str().unwrap();
    let part = strapdown(&["states", config, "--blocks", "gyro_bias,gyro_scale"]).unwrap();
    assert!(part.status.success(), "{}", String::from_utf8_lossy(&part.stderr));
    let printed = String::from_utf8_lossy(&part.stdout);
    assert!(printed.contains("gyroscope calibration, down by down"), "{printed}");
    assert!(!printed.contains("forward by right"), "{printed}");
    let arm = strapdown(&["states", config, "--blocks", "gnss_lever_arm"]).unwrap();
    assert!(
        String::from_utf8_lossy(&arm.stdout).contains("12 states"),
        "{}",
        String::from_utf8_lossy(&arm.stderr)
    );
    let twice = strapdown(&["states", config, "--blocks", "imu_calibration,gyro_scale"]).unwrap();
    assert!(!twice.status.success());
    let error = String::from_utf8_lossy(&twice.stderr);
    assert!(error.contains("don't go together"), "{error}");
    let lasting = strapdown(&["states", config, "--blocks", "gnss_lever_arm,gnss_error"]).unwrap();
    assert!(String::from_utf8_lossy(&lasting.stdout).contains("15 states"));
    let wheels = strapdown(&["states", config, "--blocks", "gyro_bias,odometer_scale"]).unwrap();
    assert!(String::from_utf8_lossy(&wheels.stdout).contains("odometer scale, error"));
    let late = strapdown(&["states", config, "--blocks", "gnss_delay"]).unwrap();
    assert!(String::from_utf8_lossy(&late.stdout).contains("GNSS delay"));
    let boat = strapdown(&["states", config, "--blocks", "water_current"]).unwrap();
    assert!(String::from_utf8_lossy(&boat.stdout).contains("water_speed"));
}
