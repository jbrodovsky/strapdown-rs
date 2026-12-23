//! The JSBSim process and the two sockets to it.
//!
//! JSBSim listens for commands on a TCP port and sends its state in UDP packets. Told to wait for its
//! input, it reads one message before each step and sends one state after it. So one message out and one
//! state back is one step, however fast either side runs.

use std::fs::{self, File};
use std::io::{ErrorKind, Read as _, Write as _};
use std::net::{Ipv4Addr, TcpListener, TcpStream, UdpSocket};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use crate::config::Config;
use crate::error::JsbSimError;
use crate::folder::{Folder, Ports};
use crate::state::Report;

/// How long to wait for a state before looking whether JSBSim still runs.
const LOOK_AGAIN: Duration = Duration::from_millis(50);
/// How many lines of JSBSim's output an error shows.
const LINES_SHOWN: usize = 15;
/// What JSBSim says after each line it accepts, and before the first.
const EXPECTED_REPLIES: [&str; 4] = ["", "set successful", "Resuming", "Connected to JSBSim server"];
/// What JSBSim prints when it is ready for another line.
const PROMPT: &str = "JSBSim> ";

/// A JSBSim process that is stopped when this is dropped.
#[derive(Debug)]
struct Process(Child);

impl Drop for Process {
    fn drop(&mut self) {
        // Both fail only if the process has ended already.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A running JSBSim that waits for the message of its next step.
#[derive(Debug)]
pub(crate) struct Link {
    // Dropped in this order: the process ends before its folder goes.
    process: Process,
    commands: TcpStream,
    states: UdpSocket,
    folder: Folder,
    timeout: Duration,
}

impl Link {
    /// Starts JSBSim and takes hold of its clock. Returns the first state as well.
    pub(crate) fn start(config: &Config) -> Result<(Self, Report), JsbSimError> {
        let states = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).map_err(JsbSimError::io("open a UDP socket"))?;
        states
            .set_read_timeout(Some(LOOK_AGAIN))
            .map_err(JsbSimError::io("set up a UDP socket"))?;
        let address = states.local_addr().map_err(JsbSimError::io("set up a UDP socket"))?;
        let ports = Ports {
            commands: free_port()?,
            states: address.port(),
        };
        let folder = Folder::new()?;
        let root = folder.fill(config, ports)?;
        let mut process = launch(config, &root, &folder)?;
        let timeout = config.answer_timeout();
        // JSBSim makes one step by itself and then pauses. Before that it would take a connection for the
        // command to make the step.
        loop {
            if receive(&states, &mut process, &folder, timeout)?.seconds > 0.0 {
                break;
            }
        }
        let mut link = Self {
            commands: connect(ports.commands)?,
            process,
            states,
            folder,
            timeout,
        };
        let first = link.step("resume\n")?;
        Ok((link, first))
    }

    /// Sends `message`, which JSBSim reads before it makes one step, and waits for the state after it.
    pub(crate) fn step(&mut self, message: &str) -> Result<Report, JsbSimError> {
        // A connection that broke says less than how JSBSim ended, which `receive` finds.
        let sent = self.commands.write_all(message.as_bytes());
        let report = receive(&self.states, &mut self.process, &self.folder, self.timeout)?;
        sent.map_err(JsbSimError::io("send a command to JSBSim"))?;
        self.check_replies()?;
        Ok(report)
    }

    /// Reads what JSBSim has said about the lines sent to it, without waiting for more.
    fn check_replies(&mut self) -> Result<(), JsbSimError> {
        let mut replies = Vec::new();
        match self.commands.read_to_end(&mut replies) {
            Err(cause) if cause.kind() != ErrorKind::WouldBlock => {
                return Err(JsbSimError::io("read a reply of JSBSim")(cause));
            }
            _ => {}
        }
        let replies = String::from_utf8_lossy(&replies).replace(PROMPT, "");
        let refused = replies.lines().find(|line| !EXPECTED_REPLIES.contains(line));
        refused.map_or(Ok(()), |line| Err(JsbSimError::Refused { reply: line.to_owned() }))
    }
}

/// A TCP port that nothing uses. JSBSim has to be told a number, so another program can still take the
/// port before JSBSim does. JSBSim then never answers.
fn free_port() -> Result<u16, JsbSimError> {
    TcpListener::bind((Ipv4Addr::UNSPECIFIED, 0))
        .and_then(|listener| listener.local_addr())
        .map(|address| address.port())
        .map_err(JsbSimError::io("find a free TCP port"))
}

/// Runs the program of `config` on the files in `folder`.
fn launch(config: &Config, root: &Path, folder: &Folder) -> Result<Process, JsbSimError> {
    let output = File::create(folder.output()).map_err(JsbSimError::io("write a temporary file"))?;
    let errors = output.try_clone().map_err(JsbSimError::io("write a temporary file"))?;
    let option = |name: &str, path: &Path| {
        let mut option = std::ffi::OsString::from(name);
        option.push(path);
        option
    };
    Command::new(config.program())
        .arg(option("--root=", root))
        .arg(option("--script=", &folder.script()))
        .arg(option("--outputpath=", folder.path()))
        .arg(format!("--simulation-rate={}", config.physics_step().as_seconds()))
        .args(["--suspend", "--nohighlight"])
        .stdin(Stdio::null())
        .stdout(output)
        .stderr(errors)
        .spawn()
        .map(Process)
        .map_err(|cause| JsbSimError::NotRun {
            program: config.program().display().to_string(),
            cause,
        })
}

/// Connects to JSBSim's commands. Every message goes out at once and reading never waits.
fn connect(port: u16) -> Result<TcpStream, JsbSimError> {
    let stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).map_err(JsbSimError::io("connect to JSBSim"))?;
    stream
        .set_nodelay(true)
        .and_then(|()| stream.set_nonblocking(true))
        .map_err(JsbSimError::io("set up the connection to JSBSim"))?;
    Ok(stream)
}

/// The next state that JSBSim sends. Gives up after `timeout`, or as soon as JSBSim has ended.
fn receive(
    states: &UdpSocket,
    process: &mut Process,
    folder: &Folder,
    timeout: Duration,
) -> Result<Report, JsbSimError> {
    let mut buffer = [0; 2048];
    let started = Instant::now();
    loop {
        match states.recv(&mut buffer) {
            Ok(length) => {
                let line = String::from_utf8_lossy(buffer.get(..length).unwrap_or_default());
                if let Some(report) = Report::parse(&line)? {
                    return Ok(report);
                }
            }
            Err(cause) if matches!(cause.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                check_running(process, folder)?;
                if started.elapsed() >= timeout {
                    return Err(JsbSimError::NoAnswer {
                        waited: timeout,
                        output: last_output(folder),
                    });
                }
            }
            Err(cause) if cause.kind() == ErrorKind::Interrupted => {}
            Err(cause) => return Err(JsbSimError::io("receive JSBSim's state")(cause)),
        }
    }
}

/// Checks that JSBSim has not ended.
fn check_running(process: &mut Process, folder: &Folder) -> Result<(), JsbSimError> {
    let ended = process.0.try_wait().map_err(JsbSimError::io("look after JSBSim"))?;
    ended.map_or(Ok(()), |status| {
        Err(JsbSimError::Ended {
            status,
            output: last_output(folder),
        })
    })
}

/// The last lines that JSBSim printed.
fn last_output(folder: &Folder) -> String {
    let output = fs::read(folder.output()).unwrap_or_default();
    let output = String::from_utf8_lossy(&output);
    let lines: Vec<&str> = output.lines().filter(|line| !line.trim().is_empty()).collect();
    let skipped = lines.len().saturating_sub(LINES_SHOWN);
    lines.get(skipped..).unwrap_or_default().join("\n")
}
