//! What a scenario shows of the states of its estimators, from the outside.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::path::Path;
use std::process::Command;
use std::{fs, str};

use strapdown_cli::scenario::Scenario;
use strapdown_cli::simulation::{Mixture, ObservabilityReport, ObservedState, observability};

const EXAMPLE: &str = include_str!("../../../examples/observe.toml");

/// What the example shows with these legs in place of its own.
fn report(legs: &str) -> ObservabilityReport {
    let (before, after) = EXAMPLE.split_once("legs = [\n").unwrap();
    let (_, after) = after.split_once("\n]\n").unwrap();
    let text = format!("{before}legs = [{legs}]\n{after}");
    let mut reports = observability(&Scenario::from_toml(&text).unwrap()).unwrap();
    assert_eq!(reports.len(), 1);
    reports.remove(0)
}

fn state<'a>(report: &'a ObservabilityReport, name: &str) -> &'a ObservedState {
    report.states.iter().find(|state| state.name() == name).unwrap()
}

/// What the vehicle does while the state is shown the most.
fn shown_by<'a>(report: &'a ObservabilityReport, name: &str) -> Option<&'a str> {
    let part = state(report, name).shown_by.as_ref();
    part.map(|part| part.doing.as_str())
}

const HEADING: &str = "attitude down";
const VERTICAL_SCALE: &str = "accelerometer calibration down by down";
const STRAIGHT_ON: &str = "{ for_s = 100.0 }";

#[test]
fn a_level_flight_does_not_show_the_heading_and_the_vertical_scale_and_turns_do() {
    let level = report(STRAIGHT_ON);
    let turning = observability(&Scenario::from_toml(EXAMPLE).unwrap()).unwrap().remove(0);
    for name in [HEADING, VERTICAL_SCALE] {
        let (hidden, shown) = (state(&level, name), state(&turning, name));
        assert!(hidden.left_at_the_end() > 0.9 && !hidden.is_shown(), "{hidden:?}");
        assert!(shown.is_shown(), "{shown:?}");
        assert_eq!(shown_by(&turning, name), Some("turning"));
        assert!(
            level.not_shown.iter().any(|mixture| mixture.states[0].0 == name),
            "{level}"
        );
    }
    // It pulls like the bias, so the sum of the two is shown and neither alone.
    let bias = "accelerometer bias down";
    let with_the_bias = |name: &str| name == VERTICAL_SCALE || name == bias;
    let is_pair = |states: &[(String, f64)]| states.len() == 2 && states.iter().all(|(name, _)| with_the_bias(name));
    assert!(
        level.not_shown.iter().any(|mixture| is_pair(&mixture.states)),
        "{level}"
    );
    // The first fixes show the position, whatever the vehicle does.
    assert_eq!(shown_by(&turning, "position north"), Some("straight on"));
}

/// One change of the speed leaves open whether the heading was wrong from the start or drifted since. The next one tells.
#[test]
fn a_second_change_of_the_speed_shows_the_heading() {
    let legs = "{ for_s = 20.0 }, { for_s = 10.0, faster_m_s = 20.0 }, { for_s = 30.0 }";
    let once = report(legs);
    let twice = report(&format!("{legs}, {{ for_s = 10.0, faster_m_s = -20.0 }}"));
    assert_eq!(shown_by(&once, HEADING), None);
    assert_eq!(shown_by(&twice, HEADING), Some("braking"));
    let mixed_up = |mixture: &&Mixture| {
        let has = |name: &str| mixture.states.iter().any(|(state, _)| state == name);
        has(HEADING) && has("gyroscope bias down")
    };
    assert!(once.not_shown.iter().any(|mixture| mixed_up(&mixture)), "{once}");
    let doing: Vec<_> = twice.parts_of_the_way.iter().map(|part| part.doing.as_str()).collect();
    assert_eq!(
        doing,
        ["straight on", "speeding up", "straight on", "braking", "straight on"]
    );
}

/// An interval of 6 ms has no end at a whole second. The first fix comes 2 ms after one, and that is when it shows.
#[test]
fn each_look_is_when_the_imu_measures() {
    let first_two = |fix_every_s: f64| {
        let toml = format!(
            "runs = {{ count = 1, duration_s = 6.0 }}\n\
             vehicle = {{ kind = \"weave\" }}\n\
             sensors = {{ imu = \"bmi088\", imu_interval_s = 0.006, gnss = {{ interval_s = {fix_every_s} }} }}\n\
             estimator = [{{ kind = \"ekf\", imu = \"bmi088\" }}]"
        );
        let report = observability(&Scenario::from_toml(&toml).unwrap()).unwrap().remove(0);
        assert_eq!(report.times_s, [1.002, 2.004, 3.0, 4.002, 5.004, 6.0]);
        assert_eq!(report.parts_of_the_way.last().unwrap().to_s, 6.0);
        let left = &state(&report, "position north").left;
        (left[0], left[1])
    };
    let (at_the_look, _) = first_two(1.002);
    assert!(at_the_look < 0.9, "{at_the_look}");
    let (before, after) = first_two(1.008);
    assert!(before > 0.99 && after < 0.9, "{before}, then {after}");
}

#[test]
fn a_stop_is_a_part_of_the_way() {
    let braking = report("{ for_s = 20.0 }, { for_s = 10.0, faster_m_s = -25.0 }");
    let doing: Vec<_> = braking
        .parts_of_the_way
        .iter()
        .map(|part| part.doing.as_str())
        .collect();
    assert_eq!(doing.last(), Some(&"standing"), "{doing:?}");
}

#[test]
fn a_magnetometer_shows_the_heading_without_a_turn_but_for_its_own_bias() {
    let (before, after) = EXAMPLE.split_once("legs = [\n").unwrap();
    let (_, after) = after.split_once("\n]\n").unwrap();
    let after = after.replace("[sensors]", "[place]\ndate = 2026-06-01\n\n[sensors]\nmag = {}");
    let text = format!("{before}legs = [{STRAIGHT_ON}]\n{after}\nmag = true\n");
    let report = observability(&Scenario::from_toml(&text).unwrap()).unwrap().remove(0);
    assert!(state(&report, HEADING).left_at_the_end() < 0.6, "{report}");
    assert!(state(&report, "gyroscope bias down").is_shown(), "{report}");
    let of_the_bias = |mixture: &&Mixture| {
        let names: Vec<_> = mixture.states.iter().map(|(name, _)| name.as_str()).collect();
        names == ["magnetometer bias right", HEADING]
    };
    assert!(report.not_shown.iter().any(|mixture| of_the_bias(&mixture)), "{report}");
}

#[test]
fn nothing_gets_less_certain_with_more_measurements() {
    let report = observability(&Scenario::from_toml(EXAMPLE).unwrap()).unwrap().remove(0);
    assert_eq!(report.states.len(), 33);
    for state in &report.states {
        assert_eq!(state.left.len(), report.times_s.len());
        assert!(state.left[0] <= 1.0 + 1e-9);
        assert!(
            state.left.windows(2).all(|pair| pair[1] <= pair[0] * (1.0 + 1e-6)),
            "{state:?}"
        );
    }
}

#[test]
fn without_fixes_nothing_new_is_shown() {
    let outage = "[[fault]]\nkind = \"outage\"\nsensor = \"gnss\"\nfrom_s = 24.5\n";
    let text = format!("{EXAMPLE}\n{outage}");
    let report = observability(&Scenario::from_toml(&text).unwrap()).unwrap().remove(0);
    assert!(!state(&report, HEADING).is_shown());
}

#[test]
fn what_cannot_be_analysed_is_refused() {
    let problem = |text: &str| {
        let scenario = Scenario::from_toml(text).unwrap();
        observability(&scenario).unwrap_err().to_string()
    };
    assert!(problem(&EXAMPLE.replace("\"ekf\"", "\"ukf\"")).contains("only an `ekf`"));
    let bias = "[[fault]]\nkind = \"imu_bias\"\naccel_m_s2 = [0.1, 0.0, 0.0]\nfrom_s = 1.0\n";
    assert!(problem(&format!("{EXAMPLE}\n{bias}")).contains("only an outage"));
}

#[test]
fn the_command_prints_a_table_and_writes_json() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("observe");
    fs::create_dir_all(&folder).unwrap();
    let (file, json) = (folder.join("scenario.toml"), folder.join("report.json"));
    fs::write(&file, EXAMPLE).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_strapdown"))
        .arg("observe")
        .args([&file, Path::new("--json"), &json])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let printed = str::from_utf8(&output.stdout).unwrap();
    assert!(printed.contains("turning, 25 to 65 s"), "{printed}");
    assert!(printed.contains("- nothing at all of: "), "{printed}");
    let written: serde_json::Value = serde_json::from_str(&fs::read_to_string(&json).unwrap()).unwrap();
    assert_eq!(written[0]["states"][8]["block"], "attitude");
    assert_eq!(written[0]["states"][8]["left"].as_array().unwrap().len(), 100);
}

/// A car that turns half way round, with two estimators: the second one has these `blocks`.
fn with_blocks(blocks: &str) -> [ObservabilityReport; 2] {
    let text = format!(
        r#"
        runs = {{ count = 1, duration_s = 40.0 }}
        vehicle = {{ kind = "legs", speed_m_s = 20.0, legs = [{{ for_s = 15.0 }}, {{ for_s = 25.0, turn_deg = 180.0 }}] }}
        sensors = {{ imu = "bmi088", baro = {{}}, gnss = {{ position_ned_m = [0.1, 0.1, 0.2], velocity_ned_m_s = [0.05, 0.05, 0.1] }} }}
        estimator = [
            {{ kind = "ekf", imu = "bmi088" }},
            {{ kind = "ekf", name = "chosen", imu = "bmi088", blocks = {{ {blocks} }} }},
        ]"#
    );
    let reports = observability(&Scenario::from_toml(&text).unwrap()).unwrap();
    reports.try_into().unwrap()
}

/// The filter has room for more, and that may not change anything.
#[test]
fn a_choice_of_the_usual_blocks_shows_the_same() {
    let [usual, chosen] = with_blocks(r#"accel_bias = { role = "estimated" }"#);
    assert_eq!(chosen.states.len(), 15);
    assert_eq!(chosen.not_shown.len(), usual.not_shown.len());
    for (usual, chosen) in usual.states.iter().zip(&chosen.states) {
        assert_eq!(usual.name(), chosen.name());
        for (usual, chosen) in usual.left.iter().zip(&chosen.left) {
            assert!((chosen / usual - 1.0).abs() < 1e-6, "{chosen} is not {usual}");
        }
    }
}

#[test]
fn a_block_that_is_left_out_is_not_in_the_report_and_an_added_one_is() {
    let blocks = r#"accel_bias = { role = "left_out" }, gnss_lever_arm = { start_m = 0.5 }"#;
    let [_, chosen] = with_blocks(blocks);
    assert_eq!(chosen.states.len(), 15);
    assert!(chosen.states.iter().all(|state| state.block != "accelerometer bias"));
    assert_eq!(shown_by(&chosen, "GNSS lever arm forward"), Some("turning"));
    assert_eq!(state(&chosen, "GNSS lever arm forward").at_the_start, 0.5);
    // Nothing tells how far below the receiver is in a turn that is level.
    let hidden: Vec<_> = chosen.not_shown.iter().map(|mixture| &mixture.states).collect();
    assert_eq!(hidden.len(), 1, "{chosen}");
    assert_eq!(hidden[0][0].0, "GNSS lever arm down");
}

/// What the measurements show doesn't depend on whether the filter learns it.
#[test]
fn a_block_that_is_only_considered_is_in_the_report() {
    let of = |role: &str| {
        let [_, chosen] = with_blocks(&format!("gyro_bias = {{ role = \"{role}\" }}"));
        state(&chosen, "gyroscope bias down").left_at_the_end()
    };
    let (considered, estimated) = (of("considered"), of("estimated"));
    assert!(
        estimated < 0.5 && (considered / estimated - 1.0).abs() < 1e-3,
        "{considered} {estimated}"
    );
}
