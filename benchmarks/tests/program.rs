//! What the program refuses.

use std::os::unix::fs::symlink;
use std::path::Path;
use std::process::{Command, Output};

fn run(arguments: &[&str]) -> Output {
    let program = env!("CARGO_BIN_EXE_strapdown-benchmarks");
    let mut command = Command::new(program);
    command.args(arguments).current_dir(env!("CARGO_TARGET_TMPDIR"));
    command.output().unwrap()
}

/// The error output of a run that must fail.
fn refusal(arguments: &[&str]) -> String {
    let output = run(arguments);
    assert!(!output.status.success(), "{output:?}");
    String::from_utf8(output.stderr).unwrap()
}

/// A folder with a file for every recording. None of them is a log, so opening one is an error of its own.
fn folder(name: &str) -> String {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("program").join(name);
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    let entries = include_str!("../recordings.toml").lines();
    for name in entries.filter_map(|line| line.strip_prefix("name = \"")?.strip_suffix('"')) {
        std::fs::write(folder.join(format!("{name}.mcap")), "no log").unwrap();
    }
    folder.to_str().unwrap().to_owned()
}

#[test]
fn a_recording_to_score_is_not_opened_without_the_option_for_it() {
    let folder = folder("alone");
    let to_score = format!("{folder}/2023-08-04_21-47-58.mcap");
    let refused = refusal(&[&to_score]);
    assert!(refused.contains("--score") && !refused.contains("MCAP"), "{refused}");
    // With the option it is opened, which fails because it is no log.
    let opened = run(&[&to_score, "--score"]);
    assert!(String::from_utf8(opened.stdout).unwrap().contains("failed"));
    // The one before it on the command line is not run either.
    let own = format!("{folder}/own.mcap");
    assert!(run(&[&own, &to_score]).stdout.is_empty());
}

/// `named` is what a log of a recording to score could be called, below a folder of its own.
#[test]
fn a_recording_to_score_is_not_opened_under_a_changed_name_either() {
    let folder = folder("renamed");
    for named in [
        "2023-08-04_21-47-58.mcap.bak",
        "2023-08-04_21-47-58-b.mcap",
        "2023-08-04_21-47-58/log.mcap",
    ] {
        let log = Path::new(&folder).join("copies").join(named);
        std::fs::create_dir_all(log.parent().unwrap()).unwrap();
        std::fs::write(&log, "no log").unwrap();
        let refused = refusal(&[log.to_str().unwrap()]);
        assert!(refused.contains("--score"), "{named}: {refused}");
    }
}

#[test]
fn a_recording_to_score_is_not_opened_through_a_chain_of_links_either() {
    let folder = folder("chain");
    let path = |name: &str| Path::new(&folder).join(name);
    std::fs::rename(path("2023-08-04_21-47-58.mcap"), path("blob1")).unwrap();
    symlink("blob1", path("2023-08-04_21-47-58.mcap")).unwrap();
    symlink("2023-08-04_21-47-58.mcap", path("chain.mcap")).unwrap();
    let chain = path("chain.mcap");
    let refused = refusal(&[chain.to_str().unwrap()]);
    assert!(
        refused.contains("2023-08-04_21-47-58") && refused.contains("--score"),
        "{refused}"
    );
}

#[test]
fn a_recording_to_tune_on_must_not_lead_to_one_to_score() {
    let folder = folder("led");
    let to_tune_on = Path::new(&folder).join("2023-08-09_16-37-41.mcap");
    std::fs::remove_file(&to_tune_on).unwrap();
    symlink(Path::new(&folder).join("2023-08-04_21-47-58.mcap"), &to_tune_on).unwrap();
    let refused = refusal(&["--recordings", &folder]);
    assert!(
        refused.contains("2023-08-04_21-47-58") && refused.contains("--score"),
        "{refused}"
    );
}

#[test]
fn only_the_recordings_to_tune_on_are_read_without_the_option_to_score() {
    let folder = folder("all");
    let refused = refusal(&["--recordings", &folder]);
    // The first of those to tune on, not the first of all.
    assert!(refused.contains("2023-08-09_16-37-41"), "{refused}");
    assert!(!refused.contains("2023-08-04_21-47-58"), "{refused}");
}

/// Tuning takes minutes, so what is missing for the comparison after it is better known before.
#[test]
fn a_missing_recording_to_score_is_found_before_the_tuning() {
    let folder = folder("incomplete");
    std::fs::remove_file(Path::new(&folder).join("2025-11-16_16-08-14.mcap")).unwrap();
    let page = format!("{folder}/page.md");
    let refused = refusal(&["--recordings", &folder, "--score", "--page", &page]);
    assert!(refused.contains("2025-11-16_16-08-14.mcap is missing"), "{refused}");
    assert!(!refused.contains("2023-08-09_16-37-41"), "{refused}");
}

#[test]
fn a_page_without_markers_is_refused_before_anything_is_run() {
    let folder = folder("page");
    let page = format!("{folder}/page.md");
    std::fs::write(&page, "# Mine\n").unwrap();
    let refused = refusal(&["--recordings", &folder, "--page", &page]);
    assert!(refused.contains("tables: begin"), "{refused}");
    assert_eq!(std::fs::read_to_string(&page).unwrap(), "# Mine\n");
}

#[test]
fn the_import_command_of_every_usable_recording_is_printed() {
    let output = run(&["--recordings", "logs", "--import-commands", "raw"]);
    assert!(output.status.success(), "{output:?}");
    let printed = String::from_utf8(output.stdout).unwrap();
    assert_eq!(printed.lines().filter(|line| line.starts_with("cargo run")).count(), 27);
    let command = "cargo run --release -p strapdown-cli -- import --from sensor-logger --fix-offset-s -0.75 \
                   raw/2024-06-20_16-55-50 -o logs/2024-06-20_16-55-50.mcap";
    assert!(printed.lines().any(|line| line == command), "{printed}");
    assert!(
        printed.contains("# 2025-06-13_14-55-15 is left out: it is empty"),
        "{printed}"
    );
}
