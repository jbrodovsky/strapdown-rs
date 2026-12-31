//! How the default EKF and UKF do on the shipped recording, held against recorded numbers.
//!
//! The test fails if a number is more than 10% worse than in `fixtures/replay_baseline.json`, and
//! also if it is more than 25% better: an improvement that nobody records is one that the next change
//! can undo unnoticed. A normalised innovation squared may not pass from one side of 1 to the other
//! either. After a change that is meant to move the numbers, record them with
//!
//! ```text
//! UPDATE_REPLAY_BASELINE=1 cargo test --release -p strapdown-cli --test replay_baseline
//! ```
//!
//! and say in the commit why each one moved.
//!
//! The package on crates.io has neither the recording nor this file. There, `import_table.rs` imports and replays a
//! simulated drive.
//!
//! # What the numbers show, and what they don't
//!
//! - **The horizontal errors are not errors from the truth.** They are distances from fixes that the
//!   estimator wasn't given, and these are the same receiver's as the ones that it was given. The
//!   receiver states 3.8 m along north and along east for its own errors, so even a perfect navigator
//!   would not score zero. An error that both kinds of fix share doesn't show at all.
//! - **`keep_every_5_s`** has at most 4 s between a scored fix and one that was used. It shows whether
//!   frames, times and signs are right, more than how good the inertial navigation is.
//! - **`outage_120_s_60_s`** has up to 60 s of inertial navigation alone, so it depends on attitude and
//!   biases. The RMS is more than three times the median, so it is mostly about the worst ones, and
//!   the median about the usual one. The 95th percentile and the
//!   maximum are left out, because they hang on even fewer.
//! - **`every_fix`** has the normalised innovation squared (NIS) per degree of freedom, which is 1 if
//!   the stated uncertainty fits the innovations. It isn't expected to be 1 here: a receiver's errors
//!   last from one fix to the next, and the filter takes them for independent.
//! - The first and the last ten minutes of the drive are cut off, because they show where it began and ended. So
//!   the vehicle already moves at the start.
//! - The recording is a table of 1 s averages, so none of this is what the 100 Hz recording would
//!   give. It is also one of four recordings that a prototype was run on with two settings of the
//!   noise. One of the two became the default after all four had been seen, so this recording says
//!   nothing about how well the defaults suit another.
//!
//! The numbers do not depend on the platform: moving every input by its last bit changes them by less
//! than one part in a hundred million.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use strapdown::uom::si::f64::Time;
use strapdown::uom::si::{length, time};
use strapdown::{Micros, SensorSample};
use strapdown_cli::config::{
    BlocksConfig, EstimatorConfig, EstimatorKind, LateMeasurements, Output, ReplayConfig, Scheme, Source,
};
use strapdown_cli::import::{self, ImportSummary, Stamps, TableOptions};
use strapdown_cli::log::{LogItem, LogReader};
use strapdown_cli::replay::run;
use strapdown_cli::score::{Withhold, score_withheld};

const UPDATE_COMMAND: &str = "UPDATE_REPLAY_BASELINE=1 cargo test --release -p strapdown-cli --test replay_baseline";
/// How much worse than the baseline a number may be, as a fraction.
const WORSE: f64 = 0.10;
/// How much better.
const BETTER: f64 = 0.25;
/// How far the NIS per degree of freedom may always move, so that a baseline close to 1 leaves some
/// room.
const NIS_FLOOR: f64 = 0.01;
/// The RMS error with one fix in five, in metres, above which something is wrong with the navigation.
/// A baseline above it is never recorded.
const SANE: f64 = 12.0;

/// How a number is compared with its baseline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    /// It must be the same.
    Same,
    /// The smaller the better.
    Small,
    /// The closer to 1 the better, on the same side of it: a filter that was too sure of itself and is
    /// now too cautious has changed, even if it is no further off.
    NearOne,
}

/// The names of the numbers, with the rule and the value of each.
type Numbers = BTreeMap<String, (Rule, f64)>;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

/// The shipped recording as a log in `folder`, and what the import counted. It has 1 row a second, each stamped at its
/// start, with its real fix 0.805 s into it.
fn import_recording(folder: &Path) -> (PathBuf, ImportSummary) {
    let table = fixture("test_data.csv");
    let log = folder.join("test_data.mcap");
    let options = TableOptions {
        stamps: Stamps::Start,
        fix_offset: Time::new::<time::second>(0.805),
    };
    let summary = import::to_file(&table, &log, |out| import::table(&table, options, out)).unwrap();
    (log, summary)
}

/// Replays the recording in every way that the baseline has.
fn measure() -> Numbers {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("replay_baseline");
    fs::create_dir_all(&folder).unwrap();
    let (log, _) = import_recording(&folder);
    let estimators = [EstimatorKind::Ekf, EstimatorKind::Ukf].map(EstimatorConfig::new);
    let config = ReplayConfig {
        source: Source::Recording {
            path: log.clone(),
            date: None,
            align: false,
        },
        withhold: None,
        corrupt: None,
        estimator: estimators.to_vec(),
        parts: None,
        output: Output::new(folder.join("output")),
    };
    let mut numbers = Numbers::new();
    for summary in run(&config).unwrap() {
        assert_eq!(summary.warning(), None, "nothing is wrong with this recording");
        let mut add = |number: &str, rule, value| {
            numbers.insert(format!("{}/every_fix/{number}", summary.name), (rule, value));
        };
        let fused = summary.counts.accepted.saturating_add(summary.counts.forced);
        add("measurements", Rule::Same, fused as f64);
        add(
            "position_nis",
            Rule::NearOne,
            summary.position_nis_per_degree_of_freedom,
        );
        add(
            "velocity_nis",
            Rule::NearOne,
            summary.velocity_nis_per_degree_of_freedom,
        );
    }
    let seconds = |seconds: u64| Micros(seconds.saturating_mul(1_000_000));
    let outage = Withhold::Outage {
        on: seconds(120),
        off: seconds(60),
    };
    for estimator in &estimators {
        for (schedule, withhold) in [
            ("keep_every_5_s", Withhold::KeepEvery(seconds(5))),
            ("outage_120_s_60_s", outage),
        ] {
            let errors = score_withheld(estimator, &log, withhold).unwrap().errors;
            let mut add = |number: &str, rule, value| {
                numbers.insert(format!("{}/{schedule}/{number}", estimator.name()), (rule, value));
            };
            add("scored_fixes", Rule::Same, errors.count as f64);
            add("rms_m", Rule::Small, errors.rms.get::<length::meter>());
            add("median_m", Rule::Small, errors.median.get::<length::meter>());
        }
    }
    numbers
}

/// What is wrong with `measured` against `baseline`, if anything.
fn judge(rule: Rule, baseline: f64, measured: f64) -> Option<&'static str> {
    if !(baseline.is_finite() && measured.is_finite()) {
        return Some("not a finite number");
    }
    let (ideal, floor) = match rule {
        Rule::Same => return ((measured - baseline).abs() > 0.5).then_some("not the same"),
        Rule::Small => (0.0, 0.0),
        Rule::NearOne => (1.0, NIS_FLOOR),
    };
    let [before, now] = [baseline, measured].map(|value: f64| (value - ideal).abs());
    let crossed = (baseline - ideal) * (measured - ideal) < 0.0;
    if crossed && now > floor {
        Some("on the other side of 1")
    } else if now <= before * (1.0 + WORSE) + floor && now >= before * (1.0 - BETTER) - floor {
        None
    } else if now < before {
        Some("more than 25% better")
    } else {
        Some("more than 10% worse")
    }
}

/// Every difference between `measured` and `baseline` that is too large.
fn differences(measured: &Numbers, baseline: &BTreeMap<String, f64>) -> Vec<String> {
    let mut differences: Vec<_> = measured
        .iter()
        .filter_map(|(name, &(rule, value))| {
            let Some(&recorded) = baseline.get(name) else {
                return Some(format!("{name}: {value:.4}, not in the baseline"));
            };
            let verdict = judge(rule, recorded, value)?;
            Some(format!("{name}: {value:.4}, was {recorded}: {verdict}"))
        })
        .collect();
    let gone = baseline.keys().filter(|name| !measured.contains_key(*name));
    differences.extend(gone.map(|name| format!("{name}: in the baseline, but not measured")));
    differences
}

/// Writes `measured` to `path`, with four decimals. If a number isn't finite, it writes nothing and
/// returns the names of those that aren't.
fn record<'a>(measured: &'a Numbers, path: &Path) -> Result<(), Vec<&'a str>> {
    let not_finite: Vec<_> = measured
        .iter()
        .filter(|(_, (_, value))| !value.is_finite())
        .map(|(name, _)| name.as_str())
        .collect();
    if !not_finite.is_empty() {
        return Err(not_finite);
    }
    let rounded: BTreeMap<_, _> = measured
        .iter()
        .map(|(name, (_, value))| (name, (value * 1e4).round() / 1e4))
        .collect();
    fs::write(path, serde_json::to_string_pretty(&rounded).unwrap() + "\n").unwrap();
    Ok(())
}

#[test]
fn every_row_of_the_recording_is_imported() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("shipped_recording");
    fs::create_dir_all(&folder).unwrap();
    // 4,166 rows, 1 s apart, each complete and with a fix. The first row's fix starts the run, at the first stamp after
    // it, which is where the second row begins. So every row but the first is an IMU sample, and every fix but the first
    // is an event.
    let expected = ImportSummary {
        imu_samples: 4165,
        fixes: 4165,
        segments: 1,
        ..ImportSummary::default()
    };
    let (log, summary) = import_recording(&folder);
    assert_eq!(summary, expected);
    let (mut starts, mut last_stamp, mut last_fix) = (Vec::new(), 0, 0);
    for record in LogReader::open(&log).unwrap() {
        match record.unwrap().item {
            LogItem::Start(start) => starts.push(start.time),
            LogItem::Event(event) => match event.sample {
                SensorSample::Imu(increment) => {
                    assert_eq!(increment.interval, Micros(1_000_000));
                    last_stamp = event.measured_at.0;
                }
                SensorSample::Gnss(_) => last_fix = event.measured_at.0,
                _ => {}
            },
            _ => {}
        }
    }
    assert_eq!(starts, [Micros(1_000_000)]);
    assert_eq!((last_stamp, last_fix), (4_166_000_000, 4_165_805_000));
}

#[test]
fn the_replay_matches_its_baseline() {
    let measured = measure();
    println!("{measured:#?}");
    for name in ["ekf/keep_every_5_s/rms_m", "ukf/keep_every_5_s/rms_m"] {
        assert!(measured[name].1 < SANE, "{name}: {:.1} m", measured[name].1);
    }
    let path = fixture("replay_baseline.json");
    if env::var_os("UPDATE_REPLAY_BASELINE").is_some() {
        record(&measured, &path).expect("only finite numbers are recorded");
        return;
    }
    let baseline = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    let differences = differences(&measured, &baseline);
    assert!(
        differences.is_empty(),
        "the replay differs from {}:\n  {}\nIf that is meant, record the new numbers with\n  {UPDATE_COMMAND}",
        path.display(),
        differences.join("\n  ")
    );
}

#[test]
fn a_number_may_be_a_tenth_worse_and_a_quarter_better() {
    for (rule, baseline, measured, passes) in [
        (Rule::Small, 10.0, 10.9, true),
        (Rule::Small, 10.0, 11.1, false),
        (Rule::Small, 10.0, 7.6, true),
        (Rule::Small, 10.0, 7.4, false),
        (Rule::Small, 10.0, f64::NAN, false),
        // On either side of 1, the distance from it counts.
        (Rule::NearOne, 2.0, 2.1, true),
        (Rule::NearOne, 2.0, 2.12, false),
        (Rule::NearOne, 2.0, 1.7, false),
        (Rule::NearOne, 0.5, 0.46, true),
        (Rule::NearOne, 0.5, 0.43, false),
        (Rule::NearOne, 1.0, 0.995, true),
        (Rule::NearOne, 1.0, 1.02, false),
        // But it may not pass from one side to the other, unless it stays within a hundredth.
        (Rule::NearOne, 0.5, 1.45, false),
        (Rule::NearOne, 1.293, 0.721, false),
        (Rule::NearOne, 1.02, 0.985, false),
        (Rule::NearOne, 1.005, 0.995, true),
        (Rule::Same, 4292.0, 4292.0, true),
        (Rule::Same, 4292.0, 4291.0, false),
        (Rule::Same, 4292.0, f64::NAN, false),
        (Rule::Same, f64::NAN, 4292.0, false),
        (Rule::Small, f64::INFINITY, 10.0, false),
        (Rule::NearOne, f64::NAN, 1.0, false),
    ] {
        let verdict = judge(rule, baseline, measured);
        assert_eq!(verdict.is_none(), passes, "{rule:?} {baseline} {measured}: {verdict:?}");
    }
}

#[test]
fn a_number_that_is_not_finite_is_not_recorded() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("not_finite.json");
    fs::write(&path, "older").unwrap();
    for bad in [f64::NAN, f64::INFINITY] {
        let measured = Numbers::from([
            ("good".to_owned(), (Rule::Small, 1.0)),
            ("bad".to_owned(), (Rule::NearOne, bad)),
        ]);
        assert_eq!(record(&measured, &path), Err(vec!["bad"]));
        assert_eq!(fs::read_to_string(&path).unwrap(), "older");
    }
}

#[test]
fn numbers_that_are_missing_on_either_side_are_differences() {
    let measured = Numbers::from([("new".to_owned(), (Rule::Small, 1.0))]);
    let baseline = BTreeMap::from([("old".to_owned(), 1.0)]);
    let differences = differences(&measured, &baseline);
    assert_eq!(differences.len(), 2, "{differences:?}");
    assert!(differences[0].starts_with("new") && differences[1].starts_with("old"));
}

#[test]
fn the_example_with_outages_changes_the_fixes() {
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/replay-outages.toml");
    let config = ReplayConfig::read(&example).unwrap();
    assert!(config.withhold.is_some() && config.corrupt.is_some());
}

/// It is here and not in `replay.rs`, because the package doesn't have the example.
#[test]
fn the_example_has_the_documented_defaults() {
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/replay.toml");
    let config = ReplayConfig::read(&example).unwrap();
    let path = PathBuf::from("target/test_data.mcap");
    assert_eq!(
        config.source,
        Source::Recording {
            path,
            date: None,
            align: false
        }
    );
    assert_eq!(config.output, Output::new(PathBuf::from("target/replay")));
    assert_eq!(
        config.estimator,
        [EstimatorKind::Ekf, EstimatorKind::Ukf].map(EstimatorConfig::new)
    );
    let expected = EstimatorConfig {
        name: None,
        kind: EstimatorKind::Ekf,
        scheme: Scheme::Single,
        blocks: BlocksConfig::NONE,
        own_states: None,
        imu: None,
        imu_noise_scale: None,
        accel_noise_m_s2_per_sqrt_hz: None,
        gyro_noise_rad_s_per_sqrt_hz: None,
        accel_bias_walk_m_s2_per_sqrt_s: None,
        gyro_bias_walk_rad_s_per_sqrt_s: None,
        gnss_scale: 1.0,
        gnss_lasting_error_ned_m: None,
        gnss_timing_error_s: 0.0,
        gnss_unmodeled_velocity_m_s: 0.0,
        unaided_acceleration_m_s2: None,
        moves_nose_first: false,
        gnss_lever_arm_m: [0.0; 3],
        gate: true,
        gate_probability: None,
        gate_inflation: None,
        gate_forced_after: None,
        baro: false,
        baro_bias_walk_m_per_sqrt_h: None,
        mag: false,
        mag_bias_walk_ut_per_sqrt_h: None,
        unmodeled_magnetic_field_ut: None,
        airspeed: false,
        imu_calibration: false,
        least_airspeed_m_s: None,
        wind_walk_m_s_per_sqrt_s: None,
        sideslip_deg: None,
        standstill: false,
        standstill_accel_noise_m_s2_per_sqrt_hz: None,
        standstill_gyro_noise_rad_s_per_sqrt_hz: None,
        late_measurements: LateMeasurements::Unused,
        heading_search: true,
    };
    assert_eq!(EstimatorConfig::new(EstimatorKind::Ekf), expected);
}
