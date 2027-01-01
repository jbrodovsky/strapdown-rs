//! The error budget of a scenario, against many runs of it.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::num::NonZeroUsize;
use std::path::Path;
use std::process::Command;
use std::{fs, thread};

use strapdown_cli::scenario::Scenario;
use strapdown_cli::simulation::{BudgetAt, Parts, SimulationError, SourceShare, error_budget, simulate, sweep_budget};

const RUNS: f64 = 200.0;

/// A weave whose fixes end after 20 s, with an estimator that is told what is simulated.
const WEAVE: &str = r#"
    runs = { count = 200, duration_s = 40.0, moments = 4 }
    vehicle = { kind = "weave" }

    [sensors]
    imu = "bmi088"
    accel_bias_walk_m_s2_per_sqrt_s = 1e-4
    gyro_bias_walk_rad_s_per_sqrt_s = 1e-5
    gnss = { delay_s = 0.15 }
    baro = {}

    [[fault]]
    kind = "outage"
    sensor = "gnss"
    from_s = 20.0

    [[estimator]]
    kind = "ekf"
    imu = "bmi088"
    accel_bias_walk_m_s2_per_sqrt_s = 1e-4
    gyro_bias_walk_rad_s_per_sqrt_s = 1e-5
    gnss_lasting_error_ned_m = [0.0, 0.0, 0.0]
    late_measurements = "rollback"
"#;

/// One more sensor for the estimator of [`WEAVE`], whose errors are only what is simulated.
const BARO: &str = "baro = true\nbaro_bias_walk_m_per_sqrt_h = 0.0";

fn weave(more: &str) -> Scenario {
    Scenario::from_toml(&format!("{WEAVE}\n{more}")).unwrap()
}

/// The root of the mean of the squares.
fn root_mean_square(numbers: impl Iterator<Item = f64>) -> f64 {
    (numbers.map(|number| number * number).sum::<f64>() / RUNS).sqrt()
}

/// How large the errors of position, velocity and attitude are, in SI units but degrees.
fn sizes(parts: &Parts) -> [f64; 3] {
    [
        parts.horizontal.hypot(parts.height),
        parts.velocity,
        parts.tilt.hypot(parts.heading),
    ]
}

/// The budget of `scenario` says what its runs find, to `limit` of it. Returns how large the first estimator states its errors at the end, and how large
/// they really are.
fn assert_agrees(scenario: &Scenario, what: &str, limit: f64) -> [[f64; 3]; 2] {
    let threads = thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
    let reports = error_budget(scenario).unwrap();
    let batch = simulate(scenario, threads).unwrap();
    for (index, moment) in reports[0].moments.iter().enumerate() {
        let errors: Vec<_> = batch
            .runs
            .iter()
            .map(|run| run.results[0].as_ref().unwrap().sizes[index])
            .collect();
        let found = [
            root_mean_square(errors.iter().map(|size| size.position.value)),
            root_mean_square(errors.iter().map(|size| size.velocity.value)),
            root_mean_square(errors.iter().map(|size| size.attitude.value.to_degrees())),
        ];
        for (found, predicted) in found.iter().zip(sizes(&moment.deviations)) {
            let time = moment.time_s;
            let ratio = found / predicted;
            assert!(
                (ratio - 1.0).abs() < limit,
                "{what}, {time} s: {found}, not {predicted}"
            );
        }
    }
    let end = reports[0].moments.last().unwrap();
    [sizes(&end.stated), sizes(&end.deviations)]
}

/// By chance, the root mean square of an error along one axis is off by 1 part in 20 over so many runs.
const CHANCE: f64 = 0.17;

#[test]
fn the_budget_says_what_many_runs_find() {
    for more in ["", BARO, "imu_calibration = true"] {
        let [stated, real] = assert_agrees(&weave(more), more, CHANCE);
        for (stated, real) in stated.iter().zip(real) {
            // With states for a calibration that the IMU doesn't need, it is a little less sure than it could be.
            assert!((stated / real - 1.0).abs() < 0.03, "{more}: {stated}, not {real}");
        }
    }
}

#[test]
fn the_budget_of_a_filter_that_is_told_too_little_noise_is_its_real_error() {
    let noisy = WEAVE.replace("[sensors]", "[sensors]\n    imu_noise_scale = 5.0");
    let scenario = Scenario::from_toml(&noisy).unwrap();
    let [stated, real] = assert_agrees(&scenario, "noise", CHANCE);
    assert!(
        real[0] > 1.3 * stated[0] && real[1] > 1.5 * stated[1],
        "{stated:?} {real:?}"
    );
}

#[test]
fn the_budget_of_a_filter_that_lacks_a_state_is_its_real_error() {
    let lasting = WEAVE.replace("delay_s = 0.15", "delay_s = 0.15, lasting = {}");
    let scenario = Scenario::from_toml(&lasting).unwrap();
    assert_agrees(&scenario, "lasting", CHANCE);
    // Before the outage, which makes larger errors than the receiver.
    let with_fixes = &error_budget(&scenario).unwrap()[0].moments[1];
    let [stated, real] = [&with_fixes.stated, &with_fixes.deviations].map(|parts| sizes(parts)[0]);
    assert!(real > 3.0 * stated, "{stated} {real}");
}

/// The filter leaves out that its tilt turns what the magnetometer reads. The budget doesn't.
/// This one only considers the bias of its gyroscope, and doesn't know that its accelerometer has one.
#[test]
fn the_budget_of_chosen_blocks_is_their_real_error() {
    let blocks = r#"blocks = { gyro_bias = { role = "considered" }, accel_bias = { role = "left_out" } }"#;
    let [stated, real] = assert_agrees(&weave(blocks), "chosen blocks", 0.15);
    assert!(real[0] > 1.1 * stated[0], "{real:?} and {stated:?}");
}

#[test]
fn the_budget_knows_what_a_tilt_does_to_a_magnetometer() {
    let dated = WEAVE.replace(
        "[sensors]",
        "[place]\n    date = 2026-06-01\n\n    [sensors]\n    mag = {}",
    ) + "mag = true\nunmodeled_magnetic_field_ut = 1.0";
    let [stated, real] = assert_agrees(&Scenario::from_toml(&dated).unwrap(), "magnetometer", CHANCE);
    assert!(real[2] > 1.1 * stated[2], "{stated:?} {real:?}");
}

#[test]
fn a_sweep_finds_the_noise_that_is_right() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("budget-sweep");
    fs::create_dir_all(&folder).unwrap();
    let file = folder.join("scenario.toml");
    let noisy = WEAVE.replace("[sensors]", "[sensors]\n    imu_noise_scale = 5.0");
    fs::write(&file, noisy).unwrap();
    let sweep = |key, numbers: &[f64]| sweep_budget(&file, key, numbers, NonZeroUsize::MIN);
    let found = sweep("estimator.imu_noise_scale", &[1.0, 5.0, 25.0]).unwrap();
    let ends = found
        .points
        .iter()
        .map(|point| point.estimators[0].moments.last().unwrap());
    let ends: Vec<_> = ends
        .map(|end| (sizes(&end.deviations)[0], sizes(&end.stated)[0]))
        .collect();
    let [(low, _), (right, stated), (high, _)] = ends[..] else {
        panic!("{ends:?}");
    };
    assert!(right < low && right < high, "{ends:?}");
    assert!((stated / right - 1.0).abs() < 0.02, "{ends:?}");
    assert!(found.to_string().contains("estimator.imu_noise_scale"), "{found}");

    let problem = |key| sweep(key, &[1.0]).unwrap_err().to_string();
    assert!(problem("estimator.nonsense").contains("unknown field `nonsense`"));
    assert!(problem("weather.wind").contains("no section for `weather.wind`"));
}

#[test]
fn a_sweep_says_when_each_run_ends() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("sweep_of_durations");
    fs::create_dir_all(&folder).unwrap();
    let path = folder.join("scenario.toml");
    fs::write(&path, WEAVE).unwrap();
    let printed = |key: &str, numbers: &[f64]| {
        sweep_budget(&path, key, numbers, NonZeroUsize::MIN)
            .unwrap()
            .to_string()
    };
    let durations = printed("runs.duration_s", &[5.0, 10.0]);
    assert!(durations.contains("at the end of each run"), "{durations}");
    let ends: Vec<_> = durations
        .lines()
        .skip(3)
        .filter_map(|line| line.split_whitespace().nth(1))
        .collect();
    assert_eq!(ends, ["5", "10"], "{durations}");
    let noises = printed("estimator.imu_noise_scale", &[1.0, 2.0]);
    assert!(noises.contains("at 40 s") && !noises.contains("end s"), "{noises}");
}

#[test]
fn a_source_that_grows_takes_a_larger_share() {
    let share_of = |scenario: &Scenario, wanted: &str| {
        let end = error_budget(scenario).unwrap()[0].moments.last().unwrap().clone();
        let found = end.sources.iter().find(|share| share.source == wanted);
        found.map_or(0.0, |share: &SourceShare| share.parts.horizontal)
    };
    let gyroscope = "gyroscope noise";
    let noisy = WEAVE.replace("[sensors]", "[sensors]\n    imu_noise_scale = 5.0");
    let (quiet, noisy) = (weave(""), Scenario::from_toml(&noisy).unwrap());
    assert!(share_of(&noisy, gyroscope) > share_of(&quiet, gyroscope) + 0.1);
    assert_eq!(share_of(&quiet, "barometer noise"), 0.0);
}

/// At rest nothing tells one heading from another, so the search for it goes on to the end.
#[test]
fn headings_that_may_be_right_are_a_source() {
    let still = |heading_deg: f64| {
        let toml = WEAVE.replace("kind = \"weave\"", "kind = \"still\"");
        let scenario = Scenario::from_toml(&format!("{toml}\n[start]\nheading_deg = {heading_deg}")).unwrap();
        error_budget(&scenario).unwrap()[0].moments.last().unwrap().clone()
    };
    let others = |budget: &BudgetAt| {
        let found = budget
            .sources
            .iter()
            .find(|share| share.source == "other headings that may be right");
        found.map_or(0.0, |share| share.parts.heading)
    };
    let (open, known) = (still(180.0), still(2.0));
    assert!(others(&open) > 0.9, "{open:?}");
    // Eight headings around the circle, each as likely as the others, are 104 degrees off on average.
    assert!((90.0..120.0).contains(&open.deviations.heading), "{open:?}");
    let total: f64 = open.sources.iter().map(|share| share.parts.heading).sum();
    assert!((total - 1.0).abs() < 1e-9, "{total}");
    assert_eq!(others(&known), 0.0);
}

#[test]
fn what_has_no_budget_is_refused() {
    let offset = "[[fault]]\nkind = \"gnss_offset\"\nfrom_s = 1.0\noffset_ned_m = [1.0, 0.0, 0.0]";
    let refused = error_budget(&weave(offset));
    assert!(
        matches!(refused, Err(SimulationError::Fault { number: 2, .. })),
        "{refused:?}"
    );
    let ukf = "[[estimator]]\nname = \"other\"\nkind = \"ukf\"\nimu = \"bmi088\"";
    let refused = error_budget(&weave(ukf)).unwrap_err().to_string();
    assert!(
        refused.contains("other") && refused.contains("only an `ekf`"),
        "{refused}"
    );
    let mut receivers = weave("");
    receivers.sensors.gnss.as_mut().unwrap().receivers = Some(3);
    let refused = error_budget(&receivers).unwrap_err().to_string();
    assert!(refused.contains("one receiver"), "{refused}");
    receivers.estimator[0].scheme = strapdown_cli::config::Scheme::Federated;
    assert!(error_budget(&receivers).is_err());
    let drone = WEAVE.replace("kind = \"weave\"", "kind = \"x500\"");
    let refused = error_budget(&Scenario::from_toml(&drone).unwrap());
    assert!(matches!(refused, Err(SimulationError::NeedsCommands)), "{refused:?}");
}

#[test]
fn the_command_prints_tables_and_writes_json() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("budget");
    fs::create_dir_all(&folder).unwrap();
    let (scenario, json) = (folder.join("scenario.toml"), folder.join("budget.json"));
    fs::write(&scenario, WEAVE).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_strapdown"))
        .arg("budget")
        .args([scenario.as_path(), Path::new("--json"), json.as_path()])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let printed = String::from_utf8(output.stdout).unwrap();
    assert!(
        printed.starts_with("ekf: one standard deviation of each error"),
        "{printed}"
    );
    assert!(
        printed.contains("Where the variance at 40 s comes from, in percent"),
        "{printed}"
    );
    let written: serde_json::Value = serde_json::from_slice(&fs::read(json).unwrap()).unwrap();
    let end = &written[0]["moments"][3];
    assert_eq!(end["time_s"], 40.0);
    assert!(end["deviations"]["horizontal"].as_f64().unwrap() > 1.0);
    let sources = end["sources"].as_array().unwrap();
    let total: f64 = sources.iter().map(|share| share["height"].as_f64().unwrap()).sum();
    assert!((total - 1.0).abs() < 1e-9, "{total}");
}
