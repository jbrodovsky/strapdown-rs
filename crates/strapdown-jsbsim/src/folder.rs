//! The temporary folder with the files that JSBSim reads and writes.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::config::{Aircraft, Config, Start};
use crate::error::JsbSimError;
use crate::state::PROPERTIES;

/// The aircraft that comes with this crate, and its name.
const TRAINER: &str = include_str!("../models/aircraft/strapdown-trainer/strapdown-trainer.xml");
const TRAINER_NAME: &str = "strapdown-trainer";

/// Keeps the folders of one process apart. It changes nothing that a simulation computes.
static FOLDERS: AtomicU64 = AtomicU64::new(0);

/// The ports that JSBSim talks on.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ports {
    /// Where JSBSim listens for commands.
    pub(crate) commands: u16,
    /// Where JSBSim sends its state.
    pub(crate) states: u16,
}

/// A temporary folder, removed when this is dropped.
#[derive(Debug)]
pub(crate) struct Folder {
    path: PathBuf,
}

impl Folder {
    /// An empty folder of its own.
    pub(crate) fn new() -> Result<Self, JsbSimError> {
        let number = FOLDERS.fetch_add(1, Ordering::Relaxed);
        let name = format!("strapdown-jsbsim-{}-{number}", std::process::id());
        let path = std::env::temp_dir().join(name);
        fs::create_dir(&path).map_err(JsbSimError::io("create a temporary folder"))?;
        Ok(Self { path })
    }

    /// Where the folder is.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// The script that JSBSim runs.
    pub(crate) fn script(&self) -> PathBuf {
        self.path.join("script.xml")
    }

    /// What JSBSim prints.
    pub(crate) fn output(&self) -> PathBuf {
        self.path.join("output.txt")
    }

    /// Writes the script and the start, and the aircraft if it is the one of this crate. Returns JSBSim's
    /// root folder.
    pub(crate) fn fill(&self, config: &Config, ports: Ports) -> Result<PathBuf, JsbSimError> {
        let (root, name) = match config.aircraft() {
            Aircraft::Trainer => {
                self.write_trainer()?;
                (self.path.clone(), TRAINER_NAME)
            }
            Aircraft::Installed { root, name } => (root.clone(), name.as_str()),
        };
        let start = self.path.join("start.xml");
        write(&start, &start_file(config.start()))?;
        let step = config.physics_step().as_seconds();
        write(&self.script(), &script_file(name, &start, step, ports))?;
        Ok(root)
    }

    /// Writes this crate's aircraft where JSBSim looks for it.
    fn write_trainer(&self) -> Result<(), JsbSimError> {
        let folder = self.path.join("aircraft").join(TRAINER_NAME);
        fs::create_dir_all(&folder).map_err(JsbSimError::io("create a temporary folder"))?;
        write(&folder.join(format!("{TRAINER_NAME}.xml")), TRAINER)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        // Nothing can be done about a temporary folder that stays behind.
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Writes a file.
fn write(path: &Path, text: &str) -> Result<(), JsbSimError> {
    fs::write(path, text).map_err(JsbSimError::io("write a temporary file"))
}

/// JSBSim's file for where and how the aircraft starts.
fn start_file(start: &Start) -> String {
    let position = *start.position.to_ecef().raw();
    let (roll, pitch, yaw) = start.attitude.raw().euler_angles();
    let velocity = start.velocity.raw();
    format!(
        r#"<?xml version="1.0"?>
<initialize name="start" version="2.0">
  <position frame="ECEF" unit="M"><x>{}</x><y>{}</y><z>{}</z></position>
  <orientation frame="LOCAL" unit="RAD"><roll>{roll}</roll><pitch>{pitch}</pitch><yaw>{yaw}</yaw></orientation>
  <velocity frame="LOCAL" unit="M/SEC"><x>{}</x><y>{}</y><z>{}</z></velocity>
  <attitude_rate frame="ECEF" unit="RAD/SEC"><roll>0</roll><pitch>0</pitch><yaw>0</yaw></attitude_rate>
</initialize>
"#,
        position.x, position.y, position.z, velocity.x, velocity.y, velocity.z
    )
}

/// JSBSim's script: the aircraft, its start and the two sockets.
///
/// With `BLOCKING_INPUT`, JSBSim waits for a message before every step once there is a connection. The
/// rate is that of the steps, and 17 digits give back every `f64` exactly.
fn script_file(aircraft: &str, start: &Path, step: f64, ports: Ports) -> String {
    let properties = PROPERTIES.join("</property>\n    <property>");
    format!(
        r#"<?xml version="1.0"?>
<runscript name="strapdown">
  <use aircraft="{}" initialize="{}"/>
  <input type="SOCKET" port="{}" action="BLOCKING_INPUT"/>
  <output type="SOCKET" name="127.0.0.1" protocol="UDP" port="{}" rate="{}" precision="17">
    <property>{properties}</property>
  </output>
  <run start="0" end="1e9" dt="{step}"/>
</runscript>
"#,
        escape(aircraft),
        escape(&start.to_string_lossy()),
        ports.commands,
        ports.states,
        1.0 / step,
    )
}

/// `text` as the value of an XML attribute.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{Folder, Ports, escape, script_file};
    use crate::config::Config;
    use crate::config::tests::start;

    const PORTS: Ports = Ports {
        commands: 1234,
        states: 5678,
    };

    #[test]
    fn names_cannot_break_the_script() {
        assert_eq!(escape(r#"a"b<c&d"#), "a&quot;b&lt;c&amp;d");
        let script = script_file(r#"x"/><y z=""#, Path::new("/tmp/start.xml"), 0.0025, PORTS);
        assert!(script.contains(r#"aircraft="x&quot;/>&lt;y z=&quot;""#), "{script}");
    }

    #[test]
    fn a_folder_is_filled_and_then_removed() {
        let folder = Folder::new().unwrap();
        let other = Folder::new().unwrap();
        assert_ne!(folder.path(), other.path());
        let config = Config::builder(start()).build().unwrap();
        let root = folder.fill(&config, PORTS).unwrap();
        let path = folder.path().to_owned();
        assert_eq!(root, path);
        assert!(path.join("aircraft/strapdown-trainer/strapdown-trainer.xml").is_file());
        assert!(folder.script().is_file());
        drop(folder);
        assert!(!path.exists());
    }
}
