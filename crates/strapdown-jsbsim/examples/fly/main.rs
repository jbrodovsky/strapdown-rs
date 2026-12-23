//! Flies the trainer for a minute in lockstep with JSBSim: north, a turn to the east and a climb of 20 m.
//!
//! ```bash
//! pip install jsbsim
//! cargo run --release -p strapdown-jsbsim --example fly
//! ```
//!
//! Give the path of the JSBSim program as the argument if `jsbsim` isn't in the `PATH`. Twice a second it
//! prints a line with the true state, and how far an inertial navigation system that has only the IMU's
//! samples is off by then.

mod pilot;

use std::error::Error;
use std::io::{self, Write as _};

use pilot::{DURATION, Situation, plan, start, steer};
use strapdown::{Micros, Motion, Plant, SensorSample, SensorSource, Vec3, mechanize};
use strapdown_jsbsim::{Config, JsbSim};

/// The time from one line to the next.
const LINE_INTERVAL: u64 = 500_000;

fn main() -> Result<(), Box<dyn Error>> {
    let mut builder = Config::builder(start());
    if let Some(program) = std::env::args_os().nth(1) {
        builder = builder.program(program);
    }
    let config = builder.build()?;
    let mut aircraft = JsbSim::new(&config)?;
    let mut navigation = *aircraft.truth();
    let (mut rate, mut previous) = (Vec3::zeros(), None);

    let mut output = io::stdout().lock();
    writeln!(
        output,
        "time_s,height_m,speed_mps,roll_deg,pitch_deg,heading_deg,navigation_error_m"
    )?;
    while aircraft.time() < DURATION {
        let now = aircraft.time();
        let situation = Situation::new(aircraft.truth())?;
        if now.0.is_multiple_of(LINE_INTERVAL) {
            let error = (navigation.position - aircraft.truth().position).norm();
            writeln!(
                output,
                "{:.1},{:.2},{:.2},{:.1},{:.1},{:.1},{error:.4}",
                now.as_seconds(),
                situation.height,
                situation.speed,
                situation.roll.to_degrees(),
                situation.pitch.to_degrees(),
                situation.heading.to_degrees(),
            )?;
        }
        aircraft.command(now, &steer(&situation, rate, plan(now)))?;
        aircraft.advance(Micros(now.0.saturating_add(config.imu_interval().0)))?;
        while let Some(event) = aircraft.next()? {
            if let SensorSample::Imu(sample) = event.sample {
                rate = sample.angle / sample.interval.as_seconds();
                navigation = mechanize(&navigation, &Motion::corrected(previous.as_ref(), &sample));
                previous = Some(sample);
            }
        }
    }
    Ok(())
}
