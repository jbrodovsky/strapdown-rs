//! `strapdown setup`, run as a program.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use strapdown_cli::config::ReplayConfig;
use strapdown_cli::setup::REPLAY_TEMPLATE;

/// A path at which there is nothing. Each test needs its own name.
fn new_path(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    if path.exists() {
        fs::remove_file(&path).unwrap();
    }
    path
}

fn set_up(output: Option<&Path>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_strapdown"));
    command.arg("setup");
    if let Some(path) = output {
        command.arg("--output").arg(path);
    }
    command.output().unwrap()
}

#[test]
fn it_prints_the_template() {
    let printed = set_up(None);
    assert!(printed.status.success());
    assert_eq!(String::from_utf8(printed.stdout).unwrap(), REPLAY_TEMPLATE);
}

#[test]
fn it_writes_a_file_and_never_replaces_one() {
    let path = new_path("setup.toml");
    let written = set_up(Some(&path));
    assert!(written.status.success(), "{written:?}");
    ReplayConfig::read(&path).unwrap();

    fs::write(&path, "mine").unwrap();
    let refused = set_up(Some(&path));
    assert!(!refused.status.success());
    let message = String::from_utf8(refused.stderr).unwrap();
    assert!(message.contains("is there already"), "{message}");
    assert_eq!(fs::read_to_string(&path).unwrap(), "mine");
}

#[test]
fn a_file_that_cannot_be_written_is_an_error() {
    let refused = set_up(Some(&new_path("no_such_folder").join("setup.toml")));
    assert!(!refused.status.success());
    let message = String::from_utf8(refused.stderr).unwrap();
    assert!(
        message.starts_with("error: ") && message.contains("no_such_folder"),
        "{message}"
    );
}
