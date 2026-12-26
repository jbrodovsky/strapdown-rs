//! Three IMUs of which one fails in flight: what one INS makes of that, and what three of them do.

use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::Vector3;
use strapdown::{
    Estimator, ImuId, ImuIncrement, Ins, Micros, NavError, NavState15, RedundancyConfig, RedundantIns, SensorEvent,
    SensorSample, SensorSource, SpareImuSample, StartState, Vec3,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{IMU_INTERVAL, gnss_errors, ground_error, imu_errors, ins_config, place, start_near};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Weave};

type Filter = Ekf<NavState15<f64>>;

const DURATION: Micros = Micros(120_000_000);
const FAILS_AT: Micros = Micros(60_000_000);
const SEED: u64 = 1;
/// The figure cuts larger errors off, in metres.
const TOP: f64 = 20.0;

/// What becomes of the first IMU at [`FAILS_AT`].
#[derive(Clone, Copy, Debug)]
enum Failure {
    None,
    /// It sends nothing any more.
    Stops,
    /// It sends its last sample again and again.
    Sticks,
    /// Its gyroscope is off by this much from one sample to the next, in rad/s.
    Jumps(f64),
    /// Its gyroscope goes off by this much more every second, in rad/s.
    Drifts(f64),
}

const FAILURES: [(&str, Failure); 5] = [
    ("nothing fails", Failure::None),
    ("stops", Failure::Stops),
    ("sticks", Failure::Sticks),
    ("jumps by 6 deg/s", Failure::Jumps(0.1)),
    ("drifts by 0.1 deg/s each second", Failure::Drifts(0.002)),
];

impl Failure {
    /// What the IMU sends instead of `sample` at the time `now`. `last` is its last good sample.
    fn change(self, sample: ImuIncrement, last: ImuIncrement, now: Micros) -> Option<ImuIncrement> {
        let Some(since) = now.since(FAILS_AT) else {
            return Some(sample);
        };
        let off = match self {
            Self::None => 0.0,
            Self::Stops => return None,
            Self::Sticks => return Some(last),
            Self::Jumps(rate) => rate,
            Self::Drifts(change) => change * since.as_seconds(),
        };
        let turn = Vector3::x() * (off * sample.interval.as_seconds());
        Some(ImuIncrement {
            angle: sample.angle + Vec3::from_si(turn),
            ..sample
        })
    }
}

/// A flight: its start, and its events, each with the true state then.
struct Flight {
    start: StartState,
    events: Vec<(SensorEvent, NavState15<f64>)>,
}

/// The sensors of a weave, with an IMU of this `seed`. Only one of them has the GNSS receiver.
fn sensors(seed: u64, has_gnss: bool) -> Result<SimulatedSensors<Weave>, NavError> {
    let motion = PrescribedMotion::new(place()?, Weave::default());
    let gnss = has_gnss.then(gnss_errors);
    SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, Seed::single(seed))
}

/// Simulates a flight with three IMUs, of which the first has this failure.
fn fly(failure: Failure) -> ExampleResult<Flight> {
    let mut first = sensors(SEED, true)?;
    let mut spares = [(1, sensors(SEED + 1, false)?), (2, sensors(SEED + 2, false)?)];
    let start = start_near(&first.truth(), Micros(0))?;
    let (mut events, mut last) = (Vec::new(), None);
    while let Some(mut event) = first.next()? {
        let truth = first.truth();
        let SensorSample::Imu(sample) = event.sample else {
            events.push((event, truth));
            continue;
        };
        if event.measured_at < FAILS_AT {
            last = Some(sample);
        }
        if let Some(changed) = failure.change(sample, last.unwrap_or(sample), event.measured_at) {
            event.sample = SensorSample::Imu(changed);
            events.push((event, truth));
        }
        for (number, spare) in &mut spares {
            if let Some(SensorSample::Imu(increment)) = spare.next()?.map(|event| event.sample) {
                let imu = ImuId(*number);
                event.sample = SensorSample::SpareImu(SpareImuSample { imu, increment });
                events.push((event, truth));
            }
        }
    }
    Ok(Flight { start, events })
}

/// The errors over the ground after the failure, at each IMU sample: seconds and metres.
type Errors = Vec<(f64, f64)>;

/// Gives `flight` to `ins`, and calls `look` after each event.
fn navigate<E: Estimator>(flight: &Flight, ins: &mut E, mut look: impl FnMut(&E, Micros)) -> ExampleResult<Errors> {
    let mut errors = Vec::new();
    for (event, truth) in &flight.events {
        // An INS whose only IMU has stopped can't use a fix, and says so.
        let _ = ins.handle(event, &mut |_| {});
        look(ins, event.measured_at);
        if matches!(event.sample, SensorSample::SpareImu(_)) && event.measured_at >= FAILS_AT {
            errors.push((event.measured_at.as_seconds(), ground_error(&ins.solution(), truth)?));
        }
    }
    Ok(errors)
}

fn worst(errors: &Errors) -> f64 {
    errors.iter().map(|(_, error)| *error).fold(0.0, f64::max)
}

/// `error` in metres or kilometres.
fn length(error: f64) -> String {
    if error < 1000.0 {
        format!("{error:.1} m")
    } else {
        format!("{:.1} km", error / 1000.0)
    }
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    writeln!(
        out,
        "{:<34}{:>10}{:>12}{:>10}{:>14}",
        "the first IMU", "one INS", "three INS", "switches", "after"
    )?;
    let mut drift = None;
    for (name, failure) in FAILURES {
        let flight = fly(failure)?;
        let start = &flight.start;
        let filter: Filter = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
        let mut ins = Ins::new(filter, start.time, ins_config())?;

        // --8<-- [start:redundant]
        let spares = std::array::from_fn::<_, 2, _>(|_| ins.clone());
        let mut redundant = RedundantIns::new(ins.clone(), spares, RedundancyConfig::default())?;
        // --8<-- [end:redundant]

        let mut switched_at = None;
        let of_three = navigate(&flight, &mut redundant, |ins, now| {
            if ins.switches() > 0 {
                switched_at.get_or_insert(now);
            }
        })?;
        let of_one = navigate(&flight, &mut ins, |_, _| {})?;
        let after = switched_at
            .and_then(|time| time.since(FAILS_AT))
            .map_or_else(|| "-".to_owned(), |time| format!("{:.2} s", time.as_seconds()));
        writeln!(
            out,
            "{name:<34}{:>10}{:>12}{:>10}{after:>14}",
            length(worst(&of_one)),
            length(worst(&of_three)),
            redundant.switches()
        )?;
        if matches!(failure, Failure::Drifts(_)) {
            drift = Some((of_one, of_three));
        }
    }
    if let Some((of_one, of_three)) = drift.filter(|_| wants_figure()) {
        let shown = of_one.into_iter().map(|(time, error)| (time, error.min(TOP)));
        let figure = Figure::new("time (s)", "error over the ground (m)")
            // Room for the legend above the data.
            .line("", Color::Grey, [(FAILS_AT.as_seconds(), 1.3 * TOP)])
            .line(
                "one INS, whose gyroscope drifts from 60 s on (cut off at 20 m)",
                Color::Red,
                shown,
            )
            .line("three INS and the choice between them", Color::Blue, of_three);
        writeln!(out, "wrote {}", figure.save("several_imus")?.display())?;
    }
    Ok(())
}
