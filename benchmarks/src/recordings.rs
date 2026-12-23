//! Which recordings the filters are tuned on and which they are scored on, and the only way to their
//! logs.
//!
//! `recordings.toml` says which is which. It is part of the program, so a run cannot be given another
//! split. A recording that is to be scored is opened only in the run that scores them: whoever works on a
//! filter or on this program then can't look at one by accident. It is known by its name, so a copy under an
//! unrelated name is opened like any other log.

use std::path::{Path, PathBuf, absolute};

use serde::Deserialize;

/// What a recording is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Use {
    /// The noise settings of every filter are chosen on it.
    Tune,
    /// The filters are compared on it.
    Score,
    /// Nothing: it cannot be used.
    #[serde(rename = "leave out")]
    LeaveOut,
}

/// A recording, by an entry of `recordings.toml`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recording {
    /// When it began, which is also the name of its folder and of its log.
    pub name: String,
    /// What it is for.
    #[serde(rename = "use")]
    pub purpose: Use,
    /// Why it is left out, if it is.
    pub reason: Option<String>,
    /// Whether a prototype of this version of strapdown was scored on it before the split. Only a recording to
    /// score can have this mark: the results are also given without those that have it.
    #[serde(default)]
    pub prototype_was_scored: bool,
    /// What its import adds to the time of every fix, in seconds.
    #[serde(default)]
    pub fix_offset_s: f64,
}

impl Recording {
    /// The command that makes its log in the folder `logs` from its folder in `raw`. It is to be run in
    /// the root of the repository.
    pub fn import_command(&self, raw: &Path, logs: &Path) -> String {
        let offset = if self.fix_offset_s == 0.0 {
            String::new()
        } else {
            format!("--fix-offset-s {} ", self.fix_offset_s)
        };
        format!(
            "cargo run --release -p strapdown-cli -- import --from sensor-logger {offset}{} -o {}",
            raw.join(&self.name).display(),
            self.log_in(logs).display()
        )
    }

    /// Where its log is in the folder `logs`.
    fn log_in(&self, logs: &Path) -> PathBuf {
        logs.join(format!("{}.mcap", self.name))
    }

    /// Checks that it may be opened, which a recording to score may only while `scoring`.
    fn check_may_open(&self, scoring: bool) -> Result<(), String> {
        let Self { name, reason, .. } = self;
        match self.purpose {
            Use::Tune => Ok(()),
            Use::Score if scoring => Ok(()),
            Use::Score => Err(format!(
                "{name} is one of the recordings to score. They are opened only with --score, for the run that \
                 compares the filters on them"
            )),
            Use::LeaveOut => Err(format!(
                "{name} is left out: {}",
                reason.as_deref().unwrap_or("no reason given")
            )),
        }
    }
}

/// Every recording, and what each is for.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Split {
    /// In the order of the file, which is that of time.
    #[serde(rename = "recording")]
    pub recordings: Vec<Recording>,
}

impl Split {
    /// The split of `recordings.toml`.
    ///
    /// # Errors
    ///
    /// Returns what is wrong with that file.
    pub fn new() -> Result<Self, String> {
        Self::parse(include_str!("../recordings.toml"))
    }

    fn parse(text: &str) -> Result<Self, String> {
        let split: Self = toml::from_str(text).map_err(|error| format!("recordings.toml: {error}"))?;
        for (number, recording) in split.recordings.iter().enumerate() {
            let name = &recording.name;
            if split.recordings[..number].iter().any(|earlier| earlier.name == *name) {
                return Err(format!("recordings.toml: {name} is there twice"));
            }
            if recording.purpose == Use::LeaveOut && recording.reason.is_none() {
                return Err(format!("recordings.toml: {name} is left out without a reason"));
            }
            if recording.prototype_was_scored && recording.purpose != Use::Score {
                return Err(format!(
                    "recordings.toml: {name} has the mark of the prototype, which is for recordings to score"
                ));
            }
        }
        Ok(split)
    }

    /// Checks that `log` may be opened: that it is no recording of this split, or one to tune on, or one to
    /// score while `scoring`.
    ///
    /// A recording is known by its name, anywhere in the path or in one that a link on the way leads to. A copy
    /// or a hard link under a name that has nothing to do with it can't be recognised.
    ///
    /// # Errors
    ///
    /// Returns why it may not.
    pub fn check_may_open(&self, log: &Path, scoring: bool) -> Result<(), String> {
        let mut recordings = self.recordings_in(log)?.into_iter();
        recordings.try_for_each(|recording| recording.check_may_open(scoring))
    }

    /// The recordings whose names are in the path `log` or in one that a link on the way leads to.
    fn recordings_in(&self, log: &Path) -> Result<Vec<&Recording>, String> {
        let paths = paths_on_the_way(log)?;
        let is_named = |recording: &&Recording| paths.iter().any(|path| path.contains(&recording.name));
        Ok(self.recordings.iter().filter(is_named).collect())
    }
}

/// How many links the way to a log may have, which is also the most that Linux follows.
const MOST_LINKS: usize = 40;

/// The path `log`, and what becomes of it as each link on the way is replaced by what that leads to. The last
/// one has no links left.
fn paths_on_the_way(log: &Path) -> Result<Vec<String>, String> {
    let mut path = absolute(log).map_err(|error| format!("{}: {error}", log.display()))?;
    let mut paths = vec![path.to_string_lossy().into_owned()];
    while let Some(next) = without_first_link(&path) {
        if paths.len() > MOST_LINKS {
            return Err(format!("{} leads through more than {MOST_LINKS} links", log.display()));
        }
        paths.push(next.to_string_lossy().into_owned());
        path = next;
    }
    Ok(paths)
}

/// `path` with the first link in it replaced by what that leads to, or `None` if it has none.
fn without_first_link(path: &Path) -> Option<PathBuf> {
    let from_the_root: Vec<&Path> = path.ancestors().collect();
    from_the_root.into_iter().rev().find_map(|link| {
        let leads_to = link.read_link().ok()?;
        let rest = path.strip_prefix(link).ok()?;
        let next = link.parent()?.join(leads_to).join(rest);
        // Joining an empty rest leaves a slash at the end, and a link with that is no longer seen as one.
        Some(next.components().collect())
    })
}

/// The logs of the recordings of a [`Split`], in one folder.
#[derive(Clone, Debug)]
pub struct Logs {
    split: Split,
    folder: PathBuf,
    scoring: bool,
}

impl Logs {
    /// The logs in `folder`. Those of the recordings to score can be had only if `scoring`.
    pub const fn new(split: Split, folder: PathBuf, scoring: bool) -> Self {
        Self { split, folder, scoring }
    }

    /// The recordings that are for `purpose`, each with the path of its log.
    ///
    /// # Errors
    ///
    /// Returns why one of the logs may not be opened, that it is missing and how to make it, or that it is a
    /// link to another recording.
    pub fn of(&self, purpose: Use) -> Result<Vec<(&Recording, PathBuf)>, String> {
        let mut logs = Vec::new();
        for recording in self
            .split
            .recordings
            .iter()
            .filter(|recording| recording.purpose == purpose)
        {
            recording.check_may_open(self.scoring)?;
            let log = recording.log_in(&self.folder);
            if !log.is_file() {
                let command = recording.import_command(Path::new("<the recordings>"), &self.folder);
                return Err(format!("{} is missing. This makes it: {command}", log.display()));
            }
            self.split.check_may_open(&log, self.scoring)?;
            let recordings = self.split.recordings_in(&log)?;
            if let Some(other) = recordings.into_iter().find(|other| *other != recording) {
                return Err(format!("{} leads to another recording: {}", log.display(), other.name));
            }
            logs.push((recording, log));
        }
        Ok(logs)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::symlink;

    use super::*;

    fn names(split: &Split, purpose: Use) -> Vec<&str> {
        let recordings = split.recordings.iter().filter(|recording| recording.purpose == purpose);
        recordings.map(|recording| recording.name.as_str()).collect()
    }

    /// The split was fixed before the filters were compared. A change here is a change of the rules.
    #[test]
    fn five_recordings_are_tuned_on_and_the_other_22_are_scored() {
        let split = Split::new().unwrap();
        let tuned_on = [
            "2023-08-09_16-37-41",
            "2025-03-01_16-46-39",
            "2025-06-18_15-09-25",
            "2025-07-05_20-59-22",
            "2025-09-27_18-10-16",
        ];
        assert_eq!(names(&split, Use::Tune), tuned_on);
        assert_eq!(names(&split, Use::Score).len(), 22);
        assert_eq!(
            names(&split, Use::LeaveOut),
            ["2025-06-08_20-39-13", "2025-06-13_14-55-15"]
        );
    }

    #[test]
    fn the_fixes_of_2023_and_2024_are_moved_and_no_others() {
        let split = Split::new().unwrap();
        let moved = split
            .recordings
            .iter()
            .filter(|recording| recording.fix_offset_s != 0.0);
        let moved: Vec<(&str, f64)> = moved
            .map(|recording| (recording.name.as_str(), recording.fix_offset_s))
            .collect();
        let expected = [
            ("2023-08-04_21-47-58", -0.65),
            ("2023-08-06_14-48-05", -0.60),
            ("2023-08-09_12-47-42", -0.65),
            ("2023-08-09_16-37-41", -0.60),
            ("2024-06-20_16-55-50", -0.75),
        ];
        assert_eq!(moved, expected);
    }

    /// The errors of a prototype were seen on these before the split.
    #[test]
    fn three_of_the_recordings_to_score_have_the_mark_of_the_prototype() {
        let split = Split::new().unwrap();
        let marked: Vec<&Recording> = split
            .recordings
            .iter()
            .filter(|recording| recording.prototype_was_scored)
            .collect();
        let names: Vec<&str> = marked.iter().map(|recording| recording.name.as_str()).collect();
        assert_eq!(
            names,
            ["2023-08-04_21-47-58", "2025-07-04_17-24-46", "2025-11-16_16-08-14"]
        );
        assert!(marked.iter().all(|recording| recording.purpose == Use::Score));
    }

    #[test]
    fn a_split_with_a_mistake_in_it_is_refused() {
        let entry = |name: &str, rest: &str| format!("[[recording]]\nname = \"{name}\"\n{rest}\n");
        let twice = entry("a", "use = \"tune\"") + &entry("a", "use = \"score\"");
        assert!(Split::parse(&twice).unwrap_err().contains("a is there twice"));
        let unexplained = Split::parse(&entry("a", "use = \"leave out\"")).unwrap_err();
        assert!(unexplained.contains("a is left out without a reason"), "{unexplained}");
        assert!(Split::parse(&entry("a", "use = \"tune\"\noffset = 1.0")).is_err());
        let marked = Split::parse(&entry("a", "use = \"tune\"\nprototype_was_scored = true")).unwrap_err();
        assert!(marked.contains("a has the mark of the prototype"), "{marked}");
    }

    #[test]
    fn a_recording_to_score_is_opened_only_when_scoring() {
        let split = Split::new().unwrap();
        let may_open = |log: &str, scoring| split.check_may_open(Path::new(log), scoring);
        let refused = may_open("logs/2023-08-04_21-47-58.mcap", false).unwrap_err();
        assert!(
            refused.contains("2023-08-04_21-47-58") && refused.contains("--score"),
            "{refused}"
        );
        may_open("logs/2023-08-04_21-47-58.mcap", true).unwrap();
        may_open("logs/2023-08-09_16-37-41.mcap", false).unwrap();
        for scoring in [false, true] {
            let refused = may_open("2025-06-08_20-39-13.mcap", scoring).unwrap_err();
            assert!(refused.contains("2.5 minutes"), "{refused}");
        }
        // The recording that is shipped with the repository, or one of the reader's own.
        may_open("test_data.mcap", false).unwrap();
    }

    #[test]
    fn a_recording_to_score_is_known_by_its_name_anywhere_in_a_path() {
        let split = Split::new().unwrap();
        for log in [
            "logs/2023-08-04_21-47-58.mcap.bak",
            "logs/2023-08-04_21-47-58-b.mcap",
            "logs/copy of 2023-08-04_21-47-58.mcap",
            "logs/2023-08-04_21-47-58/log.mcap",
        ] {
            let refused = split.check_may_open(Path::new(log), false).unwrap_err();
            assert!(refused.contains("--score"), "{log}: {refused}");
            split.check_may_open(Path::new(log), true).unwrap();
        }
    }

    #[test]
    fn a_recording_to_score_is_known_by_where_a_link_leads() {
        let folder = folder("link", &["2023-08-04_21-47-58"]);
        let link = folder.join("own.mcap");
        symlink(folder.join("2023-08-04_21-47-58.mcap"), &link).unwrap();
        let split = Split::new().unwrap();
        assert!(split.check_may_open(&link, false).unwrap_err().contains("--score"));
        split.check_may_open(&link, true).unwrap();
        fs::remove_dir_all(folder).unwrap();
    }

    /// Neither the first name nor the last says what it is, only one on the way. Links can be relative, and a link
    /// can be a folder on the way.
    #[test]
    fn a_recording_to_score_is_known_by_any_link_on_the_way() {
        let folder = folder("chain", &[]);
        let path = |name: &str| folder.join(name);
        fs::write(path("blob1"), "").unwrap();
        fs::create_dir(path("blobs")).unwrap();
        fs::write(path("blobs/log.mcap"), "").unwrap();
        for (from, to) in [
            ("2023-08-04_21-47-58.mcap", "blob1"),
            ("chain.mcap", "2023-08-04_21-47-58.mcap"),
            ("longer.mcap", "chain.mcap"),
            ("2023-08-04_21-47-58", "blobs"),
            ("folder-2", "2023-08-04_21-47-58"),
            ("harmless.mcap", "blob1"),
        ] {
            symlink(to, path(from)).unwrap();
        }
        symlink(path("chain.mcap"), path("absolute.mcap")).unwrap();
        let split = Split::new().unwrap();
        for log in ["chain.mcap", "longer.mcap", "absolute.mcap", "folder-2/log.mcap"] {
            fs::read(path(log)).unwrap();
            let refused = split.check_may_open(&path(log), false).unwrap_err();
            assert!(refused.contains("--score"), "{log}: {refused}");
            split.check_may_open(&path(log), true).unwrap();
        }
        split.check_may_open(&path("harmless.mcap"), false).unwrap();
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn links_that_never_end_are_refused() {
        let folder = folder("circle", &[]);
        let (one, other) = (folder.join("one.mcap"), folder.join("other.mcap"));
        symlink(&one, &other).unwrap();
        symlink(&other, &one).unwrap();
        let refused = Split::new().unwrap().check_may_open(&one, true).unwrap_err();
        assert!(
            refused.contains("one.mcap") && refused.contains("40 links"),
            "{refused}"
        );
        fs::remove_dir_all(folder).unwrap();
    }

    /// The name of a log in the folder promises a recording, and a link can break that promise.
    #[test]
    fn a_log_that_leads_to_another_recording_is_refused() {
        let split = Split::new().unwrap();
        let everything: Vec<&str> = split
            .recordings
            .iter()
            .map(|recording| recording.name.as_str())
            .collect();
        for (name, purpose, leads_to) in [
            ("2025-03-01_16-46-39", Use::Tune, "2023-08-04_21-47-58"),
            ("2025-03-01_16-46-39", Use::Tune, "2025-06-18_15-09-25"),
            ("2023-08-04_21-47-58", Use::Score, "2025-03-01_16-46-39"),
        ] {
            let folder = folder("leads", &everything);
            let log = folder.join(format!("{name}.mcap"));
            fs::remove_file(&log).unwrap();
            symlink(folder.join(format!("{leads_to}.mcap")), &log).unwrap();
            for scoring in [false, true] {
                let refused = Logs::new(split.clone(), folder.clone(), scoring)
                    .of(purpose)
                    .unwrap_err();
                assert!(refused.contains(leads_to) || !scoring, "{refused}");
            }
            fs::remove_dir_all(folder).unwrap();
        }
    }

    /// A folder with an empty file for each of `names`.
    fn folder(name: &str, names: &[&str]) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("strapdown-benchmarks-{}-{name}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        for name in names {
            fs::write(folder.join(format!("{name}.mcap")), "").unwrap();
        }
        folder
    }

    #[test]
    fn the_logs_to_score_can_be_had_only_when_scoring() {
        let split = Split::new().unwrap();
        let everything: Vec<&str> = split
            .recordings
            .iter()
            .map(|recording| recording.name.as_str())
            .collect();
        let folder = folder("all", &everything);
        let logs = |scoring| Logs::new(split.clone(), folder.clone(), scoring);
        for scoring in [false, true] {
            assert_eq!(logs(scoring).of(Use::Tune).unwrap().len(), 5);
        }
        assert!(logs(false).of(Use::Score).unwrap_err().contains("--score"));
        let logs = logs(true);
        let to_score = logs.of(Use::Score).unwrap();
        assert_eq!(to_score.len(), 22);
        assert!(
            to_score
                .iter()
                .all(|(recording, log)| log.ends_with(format!("{}.mcap", recording.name)))
        );
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_log_that_is_missing_is_named_with_the_command_that_makes_it() {
        let folder = folder("one", &["2025-03-01_16-46-39"]);
        let missing = Logs::new(Split::new().unwrap(), folder.clone(), false)
            .of(Use::Tune)
            .unwrap_err();
        assert!(missing.contains("2023-08-09_16-37-41.mcap"), "{missing}");
        assert!(missing.contains("import --from sensor-logger"), "{missing}");
        assert!(missing.contains("--fix-offset-s -0.6 "), "{missing}");
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn an_import_command_has_the_offset_if_there_is_one() {
        let split = Split::new().unwrap();
        let command = |name: &str| {
            let recording = split
                .recordings
                .iter()
                .find(|recording| recording.name == name)
                .unwrap();
            recording.import_command(Path::new("raw"), Path::new("logs"))
        };
        assert_eq!(
            command("2024-06-20_16-55-50"),
            "cargo run --release -p strapdown-cli -- import --from sensor-logger --fix-offset-s -0.75 \
             raw/2024-06-20_16-55-50 -o logs/2024-06-20_16-55-50.mcap"
        );
        assert_eq!(
            command("2025-03-01_15-04-26"),
            "cargo run --release -p strapdown-cli -- import --from sensor-logger \
             raw/2025-03-01_15-04-26 -o logs/2025-03-01_15-04-26.mcap"
        );
    }
}
