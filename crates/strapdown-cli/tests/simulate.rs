//! Many runs of a scenario, from the outside.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use strapdown::uom::si::f64::{AngularVelocity, Length};
use strapdown::uom::si::{angular_velocity, length};
use strapdown::{Estimator, MeasurementKind, Micros, NavError, SensorEvent, SensorSample};
use strapdown_cli::config::{EstimatorConfig, EstimatorKind, LateMeasurements, Output, ReplayConfig, Scheme, Source};
use strapdown_cli::log::{LogItem, LogReader};
use strapdown_cli::replay;
use strapdown_cli::scenario::Scenario;
use strapdown_cli::simulation::{
    Batch, BatchReport, Failure, Finding, SimulationError, Subject, repeat, repeat_with, simulate, simulate_with,
};

/// A vehicle that weaves, and an estimator that is told what is simulated.
const WEAVE: &str = r#"
    runs = { count = 6, duration_s = 20.0 }
    vehicle = { kind = "weave" }
    sensors = { imu = "bmi088", imu_noise_scale = 5.0, gnss = {} }

    [[estimator]]
    kind = "ekf"
    imu = "bmi088"
    imu_noise_scale = 5.0
    accel_bias_walk_m_s2_per_sqrt_s = 0.0
    gyro_bias_walk_rad_s_per_sqrt_s = 0.0
    # The simulated errors are new in every fix.
    gnss_lasting_error_ned_m = [0.0, 0.0, 0.0]
"#;

/// [`WEAVE`] with `more` sections after it.
fn weave(more: &str) -> Scenario {
    Scenario::from_toml(&format!("{WEAVE}\n{more}")).unwrap()
}

fn threads(count: usize) -> NonZeroUsize {
    NonZeroUsize::new(count).unwrap()
}

/// An empty folder of this test.
fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("simulate").join(name);
    fs::remove_dir_all(&folder).ok();
    fs::create_dir_all(&folder).unwrap();
    folder
}

/// The items of the only run in `log`.
fn items(log: &Path) -> Vec<LogItem> {
    LogReader::open(log)
        .unwrap()
        .map(|record| record.unwrap().item)
        .collect()
}

/// The largest horizontal error of the first estimator in each run.
fn largest(batch: &Batch) -> Vec<Length> {
    let of_run = |results: &[Result<_, _>]| -> Length {
        let result: &strapdown_cli::simulation::RunResult = results[0].as_ref().unwrap();
        result.errors.horizontal.largest
    };
    batch.runs.iter().map(|run| of_run(&run.results)).collect()
}

/// Every bit is the same, since `Batch` compares its numbers and none is a NaN.
#[test]
fn the_number_of_threads_changes_nothing() {
    let scenario = weave("");
    let one = simulate(&scenario, threads(1)).unwrap();
    assert_eq!(simulate(&scenario, threads(8)).unwrap(), one);
    assert_eq!(
        one.runs.iter().map(|run| run.seed).collect::<Vec<_>>(),
        [1, 2, 3, 4, 5, 6]
    );
    let errors = largest(&one);
    assert!(errors.windows(2).all(|pair| pair[0] != pair[1]), "{errors:?}");
}

#[test]
fn any_run_can_be_made_again_from_its_seed() {
    let scenario = weave("[[fault]]\nkind = \"outage\"\nsensor = \"gnss\"\nfrom_s = 12.0");
    let batch = simulate(&scenario, threads(2)).unwrap();
    let log = folder("again").join("run.mcap");
    let again = repeat(&scenario, 4, Some(&log)).unwrap();
    assert_eq!(again.runs.as_slice(), &batch.runs[3..4]);
    assert_eq!(repeat(&scenario, 4, None).unwrap(), again);
}

/// The log has what the estimator was given: a replay of it ends in the same solution, bit for bit.
#[test]
fn the_log_of_a_run_can_be_replayed() {
    let folder = folder("replayed");
    let scenario = weave("");
    let log = folder.join("run.mcap");
    repeat(&scenario, 2, Some(&log)).unwrap();
    let config = ReplayConfig {
        source: Source::Recording {
            path: log.clone(),
            date: None,
            align: false,
        },
        withhold: None,
        corrupt: None,
        estimator: scenario.estimator,
        parts: None,
        output: Output::new(folder.join("replay")),
    };
    replay::run(&config).unwrap();
    let last = |log: &Path| {
        let solution = |item| match item {
            LogItem::Solution { solution, .. } => Some(solution),
            _ => None,
        };
        items(log).into_iter().filter_map(solution).next_back().unwrap()
    };
    assert_eq!(last(&folder.join("replay/replay.mcap")), last(&log));
    let truths = items(&log)
        .iter()
        .filter(|item| matches!(item, LogItem::Truth(_)))
        .count();
    assert_eq!(truths, 201);
}

/// The filter is told exactly what is simulated, so its errors are those that it states.
#[test]
fn a_filter_that_knows_its_sensors_is_as_wrong_as_it_says() {
    let mut scenario = weave("");
    scenario.runs.count = 100;
    let consistency = simulate(&scenario, threads(4)).unwrap().consistency(0).unwrap();
    assert!(consistency.is_consistent(), "{consistency}");
    assert_eq!(consistency.moments.len(), 10);
    // The biases count too, and so does every fix.
    let last = consistency.moments.last().unwrap().nees;
    assert!(last.accel_bias.is_some() && last.gyro_bias.is_some(), "{last:?}");
    let sensors: Vec<_> = consistency.sensors.iter().map(|sensor| sensor.name).collect();
    assert_eq!(sensors, ["gnss_position", "gnss_velocity"]);
    assert!(consistency.to_string().contains("It is as wrong as it says"));
}

/// The findings say of what the filter is too sure, or not sure enough.
#[test]
fn a_filter_knows_how_wrong_it_is_on_a_path_of_legs() {
    let legs = r#"{ kind = "legs", speed_m_s = 25.0, banks = true, legs = [
        { for_s = 5.0 }, { for_s = 5.0, turn_deg = 120.0 }, { for_s = 5.0, turn_deg = -60.0, faster_m_s = -25.0 },
    ] }"#;
    let text = WEAVE
        .replace(r#"{ kind = "weave" }"#, legs)
        .replace("count = 6", "count = 60");
    let scenario = Scenario::from_toml(&text).unwrap();
    let batch = simulate(&scenario, threads(4)).unwrap();
    let consistency = batch.consistency(0).unwrap();
    assert!(consistency.is_consistent(), "{consistency}");

    let backwards = text.replace("-25.0", "-26.0");
    let refused = simulate(&Scenario::from_toml(&backwards).unwrap(), threads(1)).unwrap_err();
    assert!(refused.to_string().contains("standing still"), "{refused}");
}

#[test]
fn the_findings_say_which_way_a_filter_is_wrong_and_about_what() {
    let mut scenario = weave("");
    scenario.runs.count = 40;
    scenario.runs.duration_s = 60.0;
    let mut careful = scenario.estimator[0].clone();
    careful.name = Some("careful".to_owned());
    careful.gnss_scale = 3.0;
    scenario.estimator[0].imu_noise_scale = Some(0.5);
    scenario.estimator.push(careful);
    let batch = simulate(&scenario, threads(4)).unwrap();
    let [believes, careful] = [0, 1].map(|index| batch.consistency(index).unwrap());
    let about = |findings: &[Finding], subject| findings.iter().find(|one| one.subject == subject).copied();
    let attitude = about(&believes.of_states(), Subject::Attitude).unwrap();
    assert!(attitude.is_too_sure() && attitude.ratio > 1.4, "{batch}");
    assert!(attitude.since <= attitude.worst_at && attitude.since.is_some());
    assert!(attitude.to_string().starts_with("It is too sure of the attitude from "));
    // Its fixes are three times as good as it thinks.
    let position = about(&careful.of_measurements(), Subject::Measurement("gnss_position")).unwrap();
    assert!(
        !position.is_too_sure() && (0.3..0.5).contains(&position.ratio),
        "{batch}"
    );
    assert!(
        position
            .to_string()
            .starts_with("It is not sure enough of what it expects of gnss_position")
    );
}

/// There is a fix each second, and the first is after 1 s. That at 5 s counts.
#[test]
fn measurements_before_the_errors_count_do_not_count() {
    let mut scenario = weave("");
    scenario.runs.count = 2;
    let mut counts = |from| {
        scenario.runs.scored_from_s = from;
        let consistency = simulate(&scenario, threads(2)).unwrap().consistency(0).unwrap();
        consistency.sensors[0].count
    };
    assert_eq!(counts(0.0) - counts(5.0), 2 * 4);
}

#[test]
fn the_errors_over_time_are_spread_over_the_runs() {
    let mut batch = simulate(&weave(""), threads(4)).unwrap();
    let last = |batch: &Batch| *batch.errors_over_time(0).last().unwrap();
    let mut sizes: Vec<_> = batch
        .runs
        .iter()
        .map(|run| run.results[0].as_ref().unwrap().sizes.last().unwrap().position)
        .map(|size| size.get::<length::meter>())
        .collect();
    sizes.sort_by(f64::total_cmp);
    assert_eq!(last(&batch).time, batch.duration);
    assert_eq!(last(&batch).position.median, sizes[2]);
    assert_eq!(last(&batch).position.nearly_all, sizes[5]);
    // A run that failed is worse than any other, and a program reads no number for it.
    batch.runs[0].results[0] = Err(Failure {
        time: Micros(7),
        cause: NavError::NearEarthCentre,
    });
    assert_eq!(last(&batch).position.nearly_all, f64::INFINITY);
    let report = serde_json::to_value(BatchReport::from(&batch)).unwrap();
    let estimator = &report["estimators"][0];
    assert_eq!(estimator["failures"][0]["seed"], 1);
    assert!(estimator["errors_over_time"][9]["position_m"]["p99"].is_null());
}

#[test]
fn the_command_writes_its_tables_as_json() {
    let folder = folder("json");
    let (scenario, json) = (folder.join("scenario.toml"), folder.join("batch.json"));
    fs::write(&scenario, WEAVE).unwrap();
    let status = std::process::Command::new(env!("CARGO_BIN_EXE_strapdown"))
        .arg("simulate")
        .arg(&scenario)
        .arg("--json")
        .arg(&json)
        .status()
        .unwrap();
    assert!(status.success());
    let written: serde_json::Value = serde_json::from_str(&fs::read_to_string(&json).unwrap()).unwrap();
    let batch = simulate(&weave(""), threads(4)).unwrap();
    assert_eq!(written["runs"], 6);
    let consistency = batch.consistency(0).unwrap();
    let report = &written["estimators"][0]["consistency"];
    assert_eq!(report["is_consistent"], consistency.is_consistent());
    let close = |value: &serde_json::Value, expected: f64| (value.as_f64().unwrap() - expected).abs() < 1e-12;
    assert!(close(
        &report["nees"][9]["attitude"],
        consistency.moments[9].nees.attitude
    ));
    assert!(close(&report["nis"][0]["nis"], consistency.sensors[0].nis));
}

/// This one thinks that its IMU is ten times better than it is.
#[test]
fn a_filter_that_trusts_its_sensors_too_much_is_found_out() {
    let mut scenario = weave("");
    scenario.runs.count = 40;
    scenario.runs.duration_s = 60.0;
    scenario.estimator[0].imu_noise_scale = Some(0.5);
    let batch = simulate(&scenario, threads(4)).unwrap();
    let consistency = batch.consistency(0).unwrap();
    let last = consistency.moments.last().unwrap().nees;
    assert!(!consistency.is_consistent() && last.attitude > 2.0, "{consistency}");
    assert!(batch.to_string().contains("It is not as wrong as it says"), "{batch}");
}

/// The fixes and samples of the run with this scenario that are measured after 10 s and up to 15 s.
fn events_in_the_middle(name: &str, more: &str) -> Vec<SensorEvent> {
    let log = folder(name).join("run.mcap");
    repeat(&weave(more), 1, Some(&log)).unwrap();
    let event = |item| match item {
        LogItem::Event(event) => Some(event),
        _ => None,
    };
    items(&log)
        .into_iter()
        .filter_map(event)
        .filter(|event| event.measured_at.0 > 10_000_000 && event.measured_at.0 <= 15_000_000)
        .collect()
}

#[test]
fn each_fault_changes_its_sensor_while_it_lasts_and_nothing_else() {
    let is_fix = |event: &&SensorEvent| matches!(event.sample, SensorSample::Gnss(_));
    let good = events_in_the_middle("good", "");
    assert_eq!(good.iter().filter(is_fix).count(), 5);

    let outage = "[[fault]]\nkind = \"outage\"\nsensor = \"gnss\"\nfrom_s = 10.0\nuntil_s = 15.0";
    let silent = events_in_the_middle("outage", outage);
    let others: Vec<_> = good.iter().filter(|event| !is_fix(event)).copied().collect();
    assert_eq!(silent, others);

    let offset = "[[fault]]\nkind = \"gnss_offset\"\noffset_ned_m = [30.0, 0.0, -40.0]\nfrom_s = 10.0\nuntil_s = 14.0";
    for (event, moved) in good.iter().zip(events_in_the_middle("offset", offset)) {
        let (SensorSample::Gnss(fix), SensorSample::Gnss(moved)) = (event.sample, moved.sample) else {
            assert_eq!(*event, moved);
            continue;
        };
        let distance = (moved.position - fix.position).norm().get::<length::meter>();
        let expected = if event.measured_at.0 <= 14_000_000 { 50.0 } else { 0.0 };
        assert!((distance - expected).abs() < 1e-6, "{distance}");
    }

    let bias = "[[fault]]\nkind = \"imu_bias\"\ngyro_rad_s = [0.0, 0.0, 0.1]\nfrom_s = 10.0";
    for (event, biased) in good.iter().zip(events_in_the_middle("bias", bias)) {
        let (SensorSample::Imu(increment), SensorSample::Imu(biased)) = (event.sample, biased.sample) else {
            assert_eq!(*event, biased);
            continue;
        };
        assert_eq!(biased.velocity, increment.velocity);
        let turned = (biased.angle - increment.angle).si().z;
        assert!((turned - 0.001).abs() < 1e-12, "{turned}");
    }
}

/// The x500 has motors that nothing built in turns. This program sends it up, and stops before the wind has tipped it over.
#[test]
fn a_program_commands_an_x500() {
    let mut scenario = weave("");
    let x500 = "runs = { count = 3, duration_s = 1.0 }\nvehicle = { kind = \"x500\" }\n\
                weather = { wind_ned_m_s = [2.0, 0.0, 0.0] }\n\
                sensors = { imu = \"bmi088\", imu_interval_s = 0.004, gnss = {} }";
    scenario.estimator[0].name = Some("on board".to_owned());
    let estimator = scenario.estimator;
    let scenario = Scenario {
        estimator,
        ..Scenario::from_toml(x500).unwrap()
    };
    assert!(matches!(
        simulate(&scenario, threads(1)),
        Err(SimulationError::NeedsCommands)
    ));
    let fast = AngularVelocity::new::<angular_velocity::radian_per_second>(1000.0);
    let climb = |_: &SensorEvent, _: &dyn Estimator| Some([fast; 4]);
    let batch = simulate_with(&scenario, threads(2), |seed| Ok((scenario.x500(seed)?, climb))).unwrap();
    assert!(batch.runs.iter().all(|run| run.results[0].is_ok()), "{batch}");

    let log = folder("x500").join("run.mcap");
    let again = repeat_with(&scenario, 2, Some(&log), |seed| Ok((scenario.x500(seed)?, climb))).unwrap();
    assert_eq!(again.runs[0], batch.runs[1]);
    let truths: Vec<_> = items(&log)
        .into_iter()
        .filter_map(|item| match item {
            LogItem::Truth(truth) => Some(truth),
            _ => None,
        })
        .collect();
    // It stands in a wind of 2 m/s.
    assert!((truths[0].airspeed.value - 2.0).abs() < 1e-9);
    let climbed = truths.last().unwrap().state.position.norm() - truths[0].state.position.norm();
    assert!(climbed > Length::new::<length::meter>(2.0), "{climbed:?}");
}

/// The first estimator is the one that a commander knows.
#[test]
fn a_commander_gets_the_first_estimator() {
    let scenario = Scenario {
        vehicle: strapdown_cli::scenario::Vehicle::X500 { heading_deg: 90.0 },
        ..weave("")
    };
    let commanded = |event: &SensorEvent, estimator: &dyn Estimator| {
        let is_imu = matches!(event.sample, SensorSample::Imu(_));
        assert!(!is_imu || estimator.solution().time == event.measured_at);
        None
    };
    repeat_with(&scenario, 1, None, |seed| Ok((scenario.x500(seed)?, commanded))).unwrap();
}

/// A vehicle that leaves the atmosphere ends its run. The others go on, and the table says which one it was.
#[test]
fn a_run_that_fails_is_counted_and_named() {
    let mut scenario = weave("");
    scenario.vehicle = strapdown_cli::scenario::Vehicle::X500 { heading_deg: 0.0 };
    let batch = simulate_with(&scenario, threads(2), |seed| {
        let is_bad = seed.run == 3;
        let commander = move |_: &SensorEvent, _: &dyn Estimator| {
            let speed = if is_bad { f64::NAN } else { 0.0 };
            Some([AngularVelocity::new::<angular_velocity::radian_per_second>(speed); 4])
        };
        Ok((scenario.x500(seed)?, commander))
    })
    .unwrap();
    let failed: Vec<_> = batch
        .runs
        .iter()
        .filter(|run| run.results[0].is_err())
        .map(|run| run.seed)
        .collect();
    assert_eq!(failed, [3]);
    let text = batch.to_string();
    assert!(
        text.contains("ekf: 1 of 6 runs failed, the first with seed 3 at "),
        "{text}"
    );
    let largest = text.lines().find(|line| line.starts_with("horizontal, RMS")).unwrap();
    assert!(largest.trim_end().ends_with("failed           3"), "{largest}");
}

/// What the error for `change`d weaves says.
fn refusal(change: impl FnOnce(&mut Scenario)) -> String {
    let mut scenario = weave("");
    change(&mut scenario);
    simulate(&scenario, threads(1)).unwrap_err().to_string()
}

#[test]
fn numbers_that_cannot_be_used_are_named() {
    let starts_with = |text: String, start: &str| assert!(text.starts_with(start), "{text}");
    starts_with(refusal(|scenario| scenario.runs.count = 0), "runs.count: ");
    starts_with(
        refusal(|scenario| scenario.runs.duration_s = f64::NAN),
        "runs.duration_s: ",
    );
    starts_with(
        refusal(|scenario| scenario.runs.scored_every_s = 0.0),
        "runs.scored_every_s: ",
    );
    starts_with(
        refusal(|scenario| scenario.runs.scored_from_s = 20.0),
        "runs.scored_from_s: ",
    );
    starts_with(refusal(|scenario| scenario.runs.moments = 0), "runs.moments: ");
    // Shorter than an interval of the IMU, and then as long as five.
    starts_with(
        refusal(|scenario| scenario.runs.duration_s = 0.005),
        "runs.duration_s: ",
    );
    starts_with(
        refusal(|scenario| scenario.runs.duration_s = 0.05),
        "runs.moments: a run must have",
    );
    let error = refusal(|scenario| scenario.sensors.imu_interval_s = 2.0);
    assert!(error.contains("`imu_interval_s`"), "{error}");
    starts_with(
        refusal(|scenario| scenario.runs.first_seed = u64::MAX),
        "runs.first_seed: ",
    );
    starts_with(refusal(|scenario| scenario.estimator.clear()), "there is no estimator");
    starts_with(
        refusal(|scenario| scenario.estimator.push(scenario.estimator[0].clone())),
        "two estimators are called `ekf`",
    );
    starts_with(
        refusal(|scenario| scenario.sensors.imu_interval_s = 0.0),
        "the run with seed 1 can't start: ",
    );
    starts_with(
        refusal(|scenario| scenario.start.tilt_deg = -1.0),
        "the run with seed 1 can't start: ",
    );
    let calm = strapdown_cli::scenario::Weather {
        wind_ned_m_s: [0.0; 3],
        gusts: None,
    };
    starts_with(refusal(|scenario| scenario.weather = Some(calm)), "weather: ");
}

#[test]
fn faults_that_cannot_happen_are_refused() {
    for (fault, what) in [
        ("kind = \"outage\"\nsensor = \"baro\"\nfrom_s = 1.0", "its sensor isn't"),
        ("kind = \"outage\"\nsensor = \"gnss\"\nfrom_s = -1.0", "it must begin"),
        (
            "kind = \"outage\"\nsensor = \"gnss\"\nfrom_s = 2.0\nuntil_s = 2.0",
            "it must begin",
        ),
        (
            "kind = \"gnss_offset\"\noffset_ned_m = [nan, 0.0, 0.0]\nfrom_s = 2.0",
            "its numbers",
        ),
    ] {
        let error = simulate(&weave(&format!("[[fault]]\n{fault}")), threads(1)).unwrap_err();
        let text = error.to_string();
        assert!(text.starts_with(&format!("fault 1: {what}")), "{text}");
    }
}

/// The barometer and the magnetometer are simulated too, with biases as large as the filter is told. With far less noise
/// than here, `strapdown::mag` says that the filter is too sure of itself, unless it allows for a field that it doesn't model.
#[test]
fn a_filter_with_every_sensor_is_as_wrong_as_it_says() {
    let mut scenario = weave("[place]\ndate = 2026-06-21");
    scenario.runs.count = 60;
    scenario.sensors.baro = Some(strapdown_cli::scenario::BaroSensor::default());
    scenario.sensors.mag = Some(strapdown_cli::scenario::MagSensor {
        noise_ut: Some(5.0),
        ..strapdown_cli::scenario::MagSensor::default()
    });
    scenario.estimator[0] = EstimatorConfig {
        baro: true,
        baro_bias_walk_m_per_sqrt_h: Some(0.0),
        mag: true,
        unmodeled_magnetic_field_ut: Some(0.0),
        ..scenario.estimator[0].clone()
    };
    let consistency = simulate(&scenario, threads(4)).unwrap().consistency(0).unwrap();
    assert!(consistency.is_consistent(), "{consistency}");
}

/// A receiver whose errors are mostly of the kind that lasts.
fn lasting_gnss() -> strapdown_cli::scenario::GnssSensor {
    strapdown_cli::scenario::GnssSensor {
        position_ned_m: Some([0.5, 0.5, 0.75]),
        lasting: Some(strapdown_cli::scenario::GnssLasting::default()),
        ..strapdown_cli::scenario::GnssSensor::default()
    }
}

/// The bias of a barometer and a lasting error of the GNSS height look alike to a filter, so the bias takes on part of the
/// error if it may wander. In v1 that made the height worse than without a barometer, by 31 %.
#[test]
fn a_barometer_helps_against_a_lasting_error_most_if_its_bias_may_not_wander() {
    let mut scenario = weave("");
    scenario.runs.count = 16;
    scenario.runs.duration_s = 600.0;
    scenario.runs.scored_from_s = 120.0;
    scenario.sensors.gnss = Some(lasting_gnss());
    scenario.sensors.baro = Some(strapdown_cli::scenario::BaroSensor {
        interval_s: Some(0.1),
        ..strapdown_cli::scenario::BaroSensor::default()
    });
    let with_baro = |name: &str, walk| EstimatorConfig {
        name: Some(name.to_owned()),
        baro: true,
        baro_bias_walk_m_per_sqrt_h: walk,
        ..scenario.estimator[0].clone()
    };
    let with_baros = [with_baro("wandering", None), with_baro("fixed", Some(0.0))];
    scenario.estimator.extend(with_baros);
    let batch = simulate(&scenario, threads(4)).unwrap();
    let height = |estimator: usize| -> f64 {
        let error = |run: &strapdown_cli::simulation::Run| {
            let result = run.results[estimator].as_ref().unwrap();
            result.errors.height.rms.get::<length::meter>()
        };
        batch.runs.iter().map(error).sum::<f64>() / batch.runs.len() as f64
    };
    let [without, wandering, fixed] = [0, 1, 2].map(height);
    assert!(wandering < without, "{wandering} against {without}");
    assert!(fixed < 0.8 * wandering, "{fixed} against {wandering}");
}

/// A filter takes the errors of the fixes for independent, and averages them away. Those that last stay.
#[test]
fn a_filter_is_too_sure_of_itself_when_the_errors_of_the_fixes_last() {
    let mut scenario = weave("");
    scenario.sensors.gnss = Some(lasting_gnss());
    scenario.runs.count = 40;
    let consistency = simulate(&scenario, threads(4)).unwrap().consistency(0).unwrap();
    assert!(!consistency.is_consistent(), "{consistency}");
}

/// Told how large they are, it states how wrong it is. Where it says it is stays the same.
#[test]
fn a_filter_that_is_told_of_the_lasting_errors_says_how_wrong_it_is() {
    let mut scenario = weave("");
    scenario.sensors.gnss = Some(lasting_gnss());
    scenario.runs.count = 40;
    scenario.runs.duration_s = 400.0;
    scenario.runs.scored_from_s = 120.0;
    let told = EstimatorConfig {
        name: Some("told".to_owned()),
        gnss_lasting_error_ned_m: Some([3.5, 3.5, 5.25]),
        ..scenario.estimator[0].clone()
    };
    scenario.estimator.push(told);
    let batch = simulate(&scenario, threads(4)).unwrap();
    assert!(!batch.consistency(0).unwrap().is_consistent());
    let told = batch.consistency(1).unwrap();
    assert!(told.is_consistent(), "{told}");
    // It expects the fixes to be further off than they are from one to the next.
    assert!(!told.of_measurements()[0].is_too_sure(), "{told}");
    for run in &batch.runs {
        let [without, with] = [0, 1].map(|estimator| run.results[estimator].as_ref().unwrap().errors);
        assert_eq!(with, without);
    }
}

/// Under a sky with satellites, no number has to be found: the receiver states how far off it is.
#[test]
fn a_filter_that_takes_the_lasting_errors_from_the_receiver_says_how_wrong_it_is() {
    let sky = weave("").sensors.gnss;
    let mut scenario = weave("");
    scenario.sensors.gnss = Some(strapdown_cli::scenario::GnssSensor {
        sky: Some(strapdown_cli::scenario::SkySensor::default()),
        ..sky.unwrap()
    });
    scenario.runs.count = 60;
    scenario.runs.duration_s = 60.0;
    let stated = EstimatorConfig {
        name: Some("stated".to_owned()),
        gnss_lasting_error_ned_m: None,
        ..scenario.estimator[0].clone()
    };
    scenario.estimator.push(stated);
    let batch = simulate(&scenario, threads(4)).unwrap();
    let [without, with] = [0, 1].map(|index| batch.consistency(index).unwrap().moments.last().unwrap().nees.position);
    assert!(without > 10.0 && (0.6..1.6).contains(&with), "{without} {with}");
}

#[test]
fn gaps_silence_the_receiver_again_and_again() {
    let mut scenario = weave("");
    scenario.sensors.gnss = Some(strapdown_cli::scenario::GnssSensor {
        gaps: Some(strapdown_cli::scenario::Gaps {
            first_at_s: 4.5,
            lasts_s: 3.0,
            every_s: 8.0,
        }),
        ..strapdown_cli::scenario::GnssSensor::default()
    });
    let log = folder("gaps").join("run.mcap");
    repeat(&scenario, 1, Some(&log)).unwrap();
    let fix_at = |item: LogItem| match item {
        LogItem::Event(event) if matches!(event.sample, SensorSample::Gnss(_)) => Some(event.measured_at.0 / 1_000_000),
        _ => None,
    };
    let seconds: Vec<u64> = items(&log).into_iter().filter_map(fix_at).collect();
    assert_eq!(seconds, [1, 2, 3, 4, 8, 9, 10, 11, 12, 16, 17, 18, 19, 20]);
}

#[test]
fn lasting_errors_and_gaps_that_cannot_be_used_are_named() {
    let with_gnss = |gnss: &str| Scenario::from_toml(&WEAVE.replace("gnss = {}", &format!("gnss = {{ {gnss} }}")));
    let refused = |gnss: &str| {
        let scenario = with_gnss(gnss).unwrap();
        simulate(&scenario, threads(1)).unwrap_err().to_string()
    };
    for (gnss, expected) in [
        ("lasting = { position_time_constant_s = 0.0 }", "gnss time constants"),
        (
            "gaps = { first_at_s = 0, lasts_s = 0, every_s = 10 }",
            "how long each lasts",
        ),
        (
            "gaps = { first_at_s = 0, lasts_s = 10, every_s = 10 }",
            "before the next begins",
        ),
        (
            "gaps = { first_at_s = -1, lasts_s = 5, every_s = 10 }",
            "sensors.gnss.gaps",
        ),
        ("sky = { mask_deg = -1.0 }", "gnss sky"),
        ("sky = { mask_deg = 180.0 }", "from 0 to 90 degrees"),
    ] {
        let error = refused(gnss);
        assert!(error.contains(expected), "{error}");
    }
    let error = with_gnss("gaps = { lasts_s = 5 }").unwrap_err().to_string();
    assert!(error.contains("first_at_s"), "{error}");
}

/// The grade's own numbers, on both sides: the filter is told what is simulated.
#[test]
fn a_better_grade_drifts_less_and_a_filter_knows_by_how_much() {
    let median = |grade: &str| {
        let text = format!(
            r#"
            runs = {{ count = 60, duration_s = 90.0, scored_from_s = 60.0 }}
            vehicle = {{ kind = "still" }}
            sensors = {{ imu = "{grade}", gnss = {{}} }}
            estimator = [{{ kind = "ekf", imu = "{grade}" }}]
            [[fault]]
            kind = "outage"
            sensor = "gnss"
            from_s = 45.0
            "#
        );
        let batch = simulate(&Scenario::from_toml(&text).unwrap(), threads(4)).unwrap();
        let mut errors = largest(&batch);
        errors.sort_by(|one, other| one.partial_cmp(other).unwrap());
        errors[30].get::<length::meter>()
    };
    let [consumer, tactical, strategic] = ["consumer", "tactical", "strategic"].map(median);
    assert!(consumer > 2.0 * tactical, "{consumer} {tactical}");
    assert!(tactical > strategic, "{tactical} {strategic}");
}

#[test]
fn a_street_makes_the_fixes_worse() {
    let median = |sky: &str| {
        let text = WEAVE.replace("gnss = {}", &format!("gnss = {{ sky = {{ {sky} }} }}"));
        let batch = simulate(&Scenario::from_toml(&text).unwrap(), threads(4)).unwrap();
        let mut errors = largest(&batch);
        errors.sort_by(|one, other| one.partial_cmp(other).unwrap());
        errors[3].get::<length::meter>()
    };
    let street = "street = { direction_deg = 0.0, width_m = 20.0, height_m = 20.0 }";
    let (open, street) = (median(""), median(street));
    assert!(street > 2.0 * open, "{street} {open}");
}

#[test]
fn a_magnetometer_needs_a_day() {
    let error = refusal(|scenario| scenario.sensors.mag = Some(strapdown_cli::scenario::MagSensor::default()));
    assert!(error.contains("state the `date`"), "{error}");
    let error = refusal(|scenario| scenario.estimator[0].mag = true);
    assert!(error.contains("`date` in `[place]`"), "{error}");
}

/// 7 moments don't divide the 2000 intervals of the IMU evenly.
#[test]
fn every_moment_is_the_end_of_an_interval_of_the_imu() {
    let mut scenario = weave("");
    scenario.runs.moments = 7;
    scenario.runs.count = 1;
    let batch = simulate(&scenario, threads(1)).unwrap();
    assert!(batch.moments.iter().all(|moment| moment.0 % 10_000 == 0));
    assert_eq!(batch.moments.last(), Some(&batch.duration));
    assert_eq!(batch.runs[0].results[0].as_ref().unwrap().nees.len(), 7);
    // One that a run lacks is left out.
    let mut shorter = batch;
    shorter.runs[0].results[0].as_mut().unwrap().nees.pop();
    assert_eq!(shorter.consistency(0).unwrap().moments.len(), 6);
    shorter.runs.clear();
    assert_eq!(shorter.to_string(), "no runs\n");
}

/// The run ends between two solutions of the log, and the estimator holds back its last reports.
#[test]
fn the_log_has_the_end_of_the_run() {
    let mut scenario = weave("");
    scenario.runs.duration_s = 20.05;
    scenario.estimator[0].late_measurements = LateMeasurements::Rollback;
    let log = folder("end").join("run.mcap");
    repeat(&scenario, 1, Some(&log)).unwrap();
    let items = items(&log);
    let end = Micros(20_050_000);
    let last = |of: fn(&LogItem) -> Option<Micros>| items.iter().filter_map(of).next_back();
    let solution = last(|item| match item {
        LogItem::Solution { solution, .. } => Some(solution.time),
        _ => None,
    });
    let truth = last(|item| match item {
        LogItem::Truth(truth) => Some(truth.time),
        _ => None,
    });
    assert_eq!([solution, truth], [Some(end); 2]);
    let fixes = items
        .iter()
        .filter(|item| matches!(item, LogItem::Event(event) if matches!(event.sample, SensorSample::Gnss(_))));
    let reports = items
        .iter()
        .filter(|item| matches!(item, LogItem::Report { report, .. } if report.kind == MeasurementKind::GnssPosition));
    assert_eq!(reports.count(), fixes.count());
}

/// The file that the guide shows.
#[test]
fn the_example_shows_which_of_its_filters_knows_its_imu() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/simulate.toml");
    let mut scenario = Scenario::read(&path).unwrap();
    scenario.runs.count = 40;
    let batch = simulate(&scenario, threads(4)).unwrap();
    let is_consistent = [0, 1].map(|index| batch.consistency(index).unwrap().is_consistent());
    assert_eq!(is_consistent, [true, false], "{batch}");
}

/// Both files that the guide shows, with a filter on the full state for each of their estimators: no run fails, and
/// each estimator is found as right or wrong about itself as with the filter of the file.
#[test]
fn the_examples_run_with_a_filter_on_the_full_state() {
    for name in ["simulate", "simulate-calibration"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../examples/{name}.toml"));
        let mut scenario = Scenario::read(&path).unwrap();
        scenario.runs.count = 40;
        let verdicts = |scenario: &Scenario| {
            let batch = simulate(scenario, threads(4)).unwrap();
            for run in &batch.runs {
                assert!(run.results.iter().all(Result::is_ok), "{name}: {batch}");
            }
            [0, 1].map(|index| batch.consistency(index).unwrap().is_consistent())
        };
        let as_written = verdicts(&scenario);
        for estimator in &mut scenario.estimator {
            estimator.kind = EstimatorKind::FullStateEkf;
        }
        assert_eq!(verdicts(&scenario), as_written, "{name}");
    }
}

/// The other file that the guide shows.
#[test]
fn a_filter_that_learns_the_calibration_of_its_imu_knows_its_attitude_and_drifts_less() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/simulate-calibration.toml");
    let mut scenario = Scenario::read(&path).unwrap();
    scenario.runs.count = 40;
    // Told of more noise, a filter without the states knows its attitude too, but drifts more.
    let mut careful = scenario.estimator[0].clone();
    careful.name = Some("careful".into());
    careful.imu_noise_scale = Some(10.0);
    scenario.estimator.push(careful);
    let batch = simulate(&scenario, threads(4)).unwrap();
    let [without, with, careful] = [0, 1, 2].map(|index| {
        let nees = batch.consistency(index).unwrap().moments[5].nees.attitude;
        let of_run =
            |run: &strapdown_cli::simulation::Run| run.results[index].as_ref().unwrap().errors.horizontal.largest;
        let mut errors: Vec<_> = batch
            .runs
            .iter()
            .map(|run| of_run(run).get::<length::meter>())
            .collect();
        errors.sort_by(f64::total_cmp);
        (nees, errors[20])
    });
    assert!(without.0 > 10.0 && with.0 < 2.0, "{without:?} {with:?}");
    assert!(with.1 < 0.7 * without.1, "{without:?} {with:?}");
    assert!(careful.0 < 2.0 && with.1 < 0.7 * careful.1, "{with:?} {careful:?}");
}

/// A vehicle that can't be made ends the simulation, with its seed.
#[test]
fn a_vehicle_that_cannot_be_made_is_an_error() {
    let scenario = weave("");
    let error = simulate_with(&scenario, threads(2), |seed| {
        Ok((scenario.x500(seed)?, |_: &SensorEvent, _: &dyn Estimator| {
            None::<[AngularVelocity; 4]>
        }))
    })
    .unwrap_err();
    let SimulationError::Start { seed: 1, cause } = error else {
        panic!("{error}");
    };
    assert!(matches!(cause, NavError::Invalid { .. }));
}

/// Three receivers, and an estimator of each scheme with the settings of the one in [`WEAVE`].
fn three_receivers(more: &str) -> Scenario {
    let mut scenario = weave(more);
    scenario.sensors.gnss.as_mut().unwrap().receivers = Some(3);
    let single = scenario.estimator[0].clone();
    for scheme in [Scheme::Federated, Scheme::Cascaded] {
        scenario.estimator.push(EstimatorConfig {
            scheme,
            ..single.clone()
        });
    }
    scenario
}

/// The mean over the runs of an estimator's largest error over the ground, in metres.
fn mean_of_largest(batch: &Batch, estimator: usize) -> f64 {
    let of_run = |run: &strapdown_cli::simulation::Run| {
        let result = run.results[estimator].as_ref().unwrap();
        result.errors.horizontal.largest.get::<length::meter>()
    };
    batch.runs.iter().map(of_run).sum::<f64>() / batch.runs.len() as f64
}

const DRIFT: &str = "[[fault]]\nkind = \"gnss_drift\"\nreceiver = 2\ndrift_ned_m_s = [0.3, 0.4, 0.0]\nfrom_s = 10.0";

#[test]
fn only_the_federated_scheme_leaves_out_a_receiver_that_drifts() {
    let mut scenario = three_receivers(DRIFT);
    scenario.runs.duration_s = 60.0;
    scenario.runs.scored_from_s = 10.0;
    let batch = simulate(&scenario, threads(4)).unwrap();
    assert_eq!(batch.estimators, ["ekf", "federated", "cascaded"]);
    let [single, federated, cascaded] = [0, 1, 2].map(|estimator| mean_of_largest(&batch, estimator));
    assert!(federated < 0.6 * single, "{federated} {single}");
    assert!(cascaded > federated, "{cascaded} {federated}");
}

#[test]
fn without_a_fault_each_scheme_is_as_wrong_as_it_says() {
    let mut scenario = three_receivers("");
    scenario.runs.count = 40;
    let batch = simulate(&scenario, threads(4)).unwrap();
    for estimator in 0..3 {
        let consistency = batch.consistency(estimator).unwrap();
        assert!(
            consistency.of_states().iter().all(|finding| !finding.is_too_sure()),
            "{consistency}"
        );
    }
    // The biases of a federated INS are an average that states no uncertainty.
    let nees = |estimator: usize| batch.runs[0].results[estimator].as_ref().unwrap().nees[0];
    assert_eq!((nees(1).accel_bias, nees(1).gyro_bias), (None, None));
    assert!(nees(2).accel_bias.is_some());
}

#[test]
fn a_drift_moves_the_positions_of_its_receiver_alone() {
    let events = |name: &str, more: &str| -> Vec<SensorEvent> {
        let log = folder(name).join("run.mcap");
        repeat(&three_receivers(more), 1, Some(&log)).unwrap();
        let event = |item| match item {
            LogItem::Event(event) => Some(event),
            _ => None,
        };
        items(&log).into_iter().filter_map(event).collect()
    };
    let good = events("three", "");
    let mut moved_fixes = 0;
    for (event, drifted) in good.iter().zip(events("drift", DRIFT)) {
        let (SensorSample::Position(fix), SensorSample::Position(moved)) = (event.sample, drifted.sample) else {
            assert_eq!(*event, drifted);
            continue;
        };
        let distance = (moved.position - fix.position).norm().get::<length::meter>();
        let since = event.measured_at.since(Micros(10_000_000)).unwrap_or_default();
        let expected = if fix.source.0 == 2 {
            0.5 * since.as_seconds()
        } else {
            0.0
        };
        assert!((distance - expected).abs() < 1e-6, "{distance} {expected}");
        moved_fixes += usize::from(distance > 0.0);
    }
    assert_eq!(moved_fixes, 10);
    let outage = "[[fault]]\nkind = \"outage\"\nsensor = \"gnss\"\nfrom_s = 0.0";
    let is_imu = |event: &SensorEvent| matches!(event.sample, SensorSample::Imu(_));
    assert!(events("all-silent", outage).iter().all(is_imu));
}

#[test]
fn schemes_that_cannot_work_are_refused() {
    let refusal = |change: fn(&mut Scenario)| {
        let mut scenario = three_receivers("");
        change(&mut scenario);
        simulate(&scenario, threads(1)).unwrap_err().to_string()
    };
    for (error, what) in [
        (
            refusal(|scenario| scenario.sensors.gnss.as_mut().unwrap().receivers = None),
            "receivers = 3",
        ),
        (
            refusal(|scenario| scenario.estimator[1].standstill = true),
            "standstill: ",
        ),
        (
            refusal(|scenario| scenario.estimator[2].kind = EstimatorKind::Ukf),
            "scheme: ",
        ),
        (
            refusal(|scenario| scenario.estimator[2].imu_calibration = true),
            "imu_calibration: ",
        ),
        (
            refusal(|scenario| scenario.estimator[2].late_measurements = LateMeasurements::Rollback),
            "late_measurements: ",
        ),
    ] {
        assert!(error.contains(what), "{error}");
    }
    for count in [0, 4] {
        let mut scenario = weave("");
        scenario.sensors.gnss.as_mut().unwrap().receivers = Some(count);
        let error = simulate(&scenario, threads(1)).unwrap_err().to_string();
        assert!(error.contains("sensors.gnss.receivers: "), "{error}");
    }
    let error = simulate(&weave(DRIFT), threads(1)).unwrap_err().to_string();
    assert!(error.starts_with("fault 1: its sensor isn't"), "{error}");
}

/// The estimators of a log's replay have the same schemes.
#[test]
fn a_log_with_three_receivers_can_be_replayed_with_each_scheme() {
    let folder = folder("schemes");
    let scenario = three_receivers("");
    let log = folder.join("run.mcap");
    repeat(&scenario, 1, Some(&log)).unwrap();
    let config = ReplayConfig {
        source: Source::Recording {
            path: log,
            date: None,
            align: false,
        },
        withhold: None,
        corrupt: None,
        parts: None,
        estimator: scenario.estimator,
        output: Output::new(folder.join("results")),
    };
    let summaries = replay::run(&config).unwrap();
    assert_eq!(summaries.len(), 3);
}
