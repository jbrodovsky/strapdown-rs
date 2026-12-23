//! JSBSim as a strapdown plant.

use std::collections::VecDeque;

use strapdown::{ImuIncrement, Micros, NavState15, Plant, SensorEvent, SensorSample, SensorSource, Vec3};

use crate::config::Config;
use crate::controls::Controls;
use crate::error::JsbSimError;
use crate::link::Link;
use crate::state::{Report, increment};

/// A message that sets nothing, for a step on which no control changes.
const NOTHING: &str = "\n";

/// An aircraft that JSBSim flies, in lockstep: its clock moves only in
/// [`advance`](Plant::advance), and the same commands give the same flight.
///
/// The sensor is a perfect IMU at the centre of gravity. [`truth`](Self::truth) is the state behind it.
///
/// Time starts at zero when JSBSim has made its first step, so the first [`truth`](Self::truth) is one
/// physics step after the configured [`Start`](crate::Start).
///
/// JSBSim applies a command after it has moved the aircraft through a step. So a command changes the
/// motion from the second physics step after it on.
///
/// JSBSim runs in a process of its own, which ends when this is dropped.
///
/// # Examples
///
/// ```no_run
/// use strapdown::{Geodetic, Micros, Plant, Rot, SensorSource, Vec3};
/// use strapdown_jsbsim::{Config, Controls, JsbSim, Start};
///
/// let config = Config::builder(Start {
///     position: Geodetic::from_degrees(45.0, 10.0, 300.0),
///     attitude: Rot::identity(),
///     velocity: Vec3::new(18.0, 0.0, 0.0),
/// })
/// .build()?;
/// let mut aircraft = JsbSim::new(&config)?;
/// aircraft.command(Micros(0), &Controls { throttle: 0.5, ..Controls::default() })?;
/// aircraft.advance(Micros(1_000_000))?;
/// while let Some(event) = aircraft.next()? {
///     println!("{event:?}");
/// }
/// # Ok::<(), strapdown_jsbsim::JsbSimError>(())
/// ```
#[derive(Debug)]
pub struct JsbSim {
    link: Link,
    physics_step: Micros,
    imu_interval: Micros,
    time: Micros,
    truth: NavState15<f64>,
    /// JSBSim's clock at time zero, in seconds.
    clock_start: f64,
    /// The controls that JSBSim has not been sent yet.
    unsent: Option<Controls>,
    /// What the IMU has gathered since its last sample.
    gathered: ImuIncrement,
    events: VecDeque<SensorEvent>,
}

impl JsbSim {
    /// Starts JSBSim with every control at zero.
    ///
    /// # Errors
    ///
    /// Returns [`JsbSimError::NotRun`] if the program can't be run, [`JsbSimError::Ended`] if JSBSim
    /// refuses the aircraft, [`JsbSimError::NoAnswer`] if it takes too long, and other variants if a
    /// file or socket can't be used or JSBSim sends something unexpected.
    pub fn new(config: &Config) -> Result<Self, JsbSimError> {
        let (link, first) = Link::start(config)?;
        Ok(Self {
            link,
            physics_step: config.physics_step(),
            imu_interval: config.imu_interval(),
            time: Micros(0),
            truth: first.state,
            clock_start: first.seconds,
            unsent: Some(Controls::default()),
            gathered: nothing_gathered(),
            events: VecDeque::new(),
        })
    }

    /// The time that the simulation has reached.
    pub const fn time(&self) -> Micros {
        self.time
    }

    /// The true state at [`time`](Self::time), of the centre of gravity. The biases are zero.
    pub const fn truth(&self) -> &NavState15<f64> {
        &self.truth
    }

    /// The number of physics steps to `until`.
    fn steps_until(&self, until: Micros) -> Result<u64, JsbSimError> {
        let mismatch = JsbSimError::Time {
            now: self.time,
            found: until,
        };
        let Some(span) = until.since(self.time) else {
            return Err(mismatch);
        };
        if span.0.checked_rem(self.physics_step.0) != Some(0) {
            return Err(mismatch);
        }
        Ok(span.0.checked_div(self.physics_step.0).unwrap_or_default())
    }

    /// Makes one physics step.
    fn step(&mut self) -> Result<(), JsbSimError> {
        let time = later(self.time, self.physics_step)?;
        let message = self
            .unsent
            .take()
            .map_or_else(|| NOTHING.to_owned(), |controls| controls.message());
        let report = self.link.step(&message)?;
        self.check_clock(time, &report)?;
        self.gather(&increment(&self.truth, &report.state, self.physics_step))?;
        self.time = time;
        self.truth = report.state;
        self.sample_imu();
        Ok(())
    }

    /// Checks that JSBSim made the one step to `time`, and no more or less.
    fn check_clock(&self, time: Micros, report: &Report) -> Result<(), JsbSimError> {
        let expected = self.clock_start + time.as_seconds();
        if (report.seconds - expected).abs() < self.physics_step.as_seconds() / 2.0 {
            Ok(())
        } else {
            Err(JsbSimError::OutOfStep {
                expected,
                found: report.seconds,
            })
        }
    }

    /// Adds the increment of one step to what the IMU has gathered.
    fn gather(&mut self, part: &ImuIncrement) -> Result<(), JsbSimError> {
        self.gathered = ImuIncrement {
            angle: self.gathered.angle + part.angle,
            velocity: self.gathered.velocity + part.velocity,
            interval: later(self.gathered.interval, part.interval)?,
        };
        Ok(())
    }

    /// Reports an IMU sample if its interval is over.
    fn sample_imu(&mut self) {
        if self.gathered.interval >= self.imu_interval {
            self.events.push_back(SensorEvent {
                measured_at: self.time,
                available_at: self.time,
                sample: SensorSample::Imu(self.gathered),
            });
            self.gathered = nothing_gathered();
        }
    }
}

impl SensorSource for JsbSim {
    type Error = JsbSimError;

    /// The oldest event that has not been taken yet, or `None` once all events up to
    /// [`time`](JsbSim::time) have been. There are more after the next [`advance`](Plant::advance).
    fn next(&mut self) -> Result<Option<SensorEvent>, JsbSimError> {
        Ok(self.events.pop_front())
    }
}

impl Plant for JsbSim {
    type Actuators = Controls;

    /// Sets the controls. They hold until the next command.
    ///
    /// # Errors
    ///
    /// Returns [`JsbSimError::Time`] if `at` is not [`time`](JsbSim::time), and
    /// [`JsbSimError::NonFinite`] or [`JsbSimError::Invalid`] if a control can't be used. The controls
    /// then stay as they were.
    fn command(&mut self, at: Micros, actuators: &Controls) -> Result<(), JsbSimError> {
        if at != self.time {
            return Err(JsbSimError::Time {
                now: self.time,
                found: at,
            });
        }
        actuators.check()?;
        self.unsent = Some(*actuators);
        Ok(())
    }

    /// Lets JSBSim run up to `until` and waits for it.
    ///
    /// # Errors
    ///
    /// Returns [`JsbSimError::Time`] if `until` has passed or is not a whole number of physics steps
    /// away. Nothing has happened then. Any other error ends the run: JSBSim ended, did not answer,
    /// refused a control that the aircraft lacks or fell out of step.
    fn advance(&mut self, until: Micros) -> Result<(), JsbSimError> {
        for _ in 0..self.steps_until(until)? {
            self.step()?;
        }
        Ok(())
    }
}

/// What an IMU has gathered at the start of its interval.
fn nothing_gathered() -> ImuIncrement {
    ImuIncrement {
        angle: Vec3::zeros(),
        velocity: Vec3::zeros(),
        interval: Micros(0),
    }
}

/// The time `duration` after `time`.
fn later(time: Micros, duration: Micros) -> Result<Micros, JsbSimError> {
    time.0
        .checked_add(duration.0)
        .map(Micros)
        .ok_or(JsbSimError::Invalid { what: "time" })
}
