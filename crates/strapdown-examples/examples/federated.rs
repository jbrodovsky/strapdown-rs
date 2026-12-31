//! Three GNSS receivers of which one goes wrong in flight: what one INS with all of them makes of that, and what an INS for
//! each does.

use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::uom::si::length;
use strapdown::{
    Estimator, FederatedIns, FederationConfig, FixVelocity, Geodetic, GnssFix, HeardBy, Ins, InsConfig, Micros,
    NavError, NavState15, PositionFix, Sensor, SensorEvent, SensorSample, SensorSource, SourceId, StartSigmas,
    StartState, Vec3, VelocityFix,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{IMU_INTERVAL, gnss_errors, ground_error, imu_errors, ins_config, place, start_near};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Weave};

type Nav = Ins<Ekf<NavState15<f64>>, f64, 0, 15>;

const DURATION: Micros = Micros(300_000_000);
const FAILS_AT: Micros = Micros(60_000_000);
const SEED: u64 = 1;

/// What becomes of the third receiver at [`FAILS_AT`]. It doesn't know of it.
#[derive(Clone, Copy, Debug)]
enum Failure {
    None,
    /// It sends nothing any more.
    Stops,
    /// Its position is off to the east by this much from one fix to the next, in metres.
    Jumps(f64),
    /// Its position goes off to the east by this much more every second, in metres.
    Drifts(f64),
}

const FAILURES: [(&str, Failure); 5] = [
    ("nothing fails", Failure::None),
    ("stops", Failure::Stops),
    ("jumps by 50 m", Failure::Jumps(50.0)),
    ("drifts by 0.1 m/s", Failure::Drifts(0.1)),
    ("drifts by 0.5 m/s", Failure::Drifts(0.5)),
];

impl Failure {
    /// How far off to the east a fix is at the time `now`, in metres, or `None` if there is no fix.
    fn error(self, now: Micros) -> Option<f64> {
        let Some(since) = now.since(FAILS_AT) else {
            return Some(0.0);
        };
        match self {
            Self::None => Some(0.0),
            Self::Stops => None,
            Self::Jumps(error) => Some(error),
            Self::Drifts(speed) => Some(speed * since.as_seconds()),
        }
    }
}

/// A flight: its start, and its events, each with the true state then.
struct Flight {
    start: StartState,
    events: Vec<(SensorEvent, NavState15<f64>)>,
}

/// The sensors of a weave. The receivers of two with other seeds have other errors.
fn sensors(seed: u64) -> Result<SimulatedSensors<Weave>, NavError> {
    let motion = PrescribedMotion::new(place()?, Weave::default());
    let gnss = Some(gnss_errors());
    SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, Seed::single(seed))
}

/// What a receiver that isn't the first one sends: its position, off to the east by `error` metres, and its velocity.
fn from_receiver(source: u8, fix: &GnssFix, error: f64) -> ExampleResult<Vec<SensorSample>> {
    let source = SourceId(source);
    let axes = Geodetic::from_ecef(&fix.position)?.ned_to_ecef();
    let off = Vec3::north_east_down::<length::meter>(0.0, error, 0.0);
    let mut samples = vec![SensorSample::Position(PositionFix {
        source,
        position: fix.position + axes * off,
        covariance: fix.position_covariance,
        lever_arm: Vec3::zeros(),
        is_reference: true,
    })];
    if let FixVelocity::Full { velocity, covariance } = fix.velocity {
        samples.push(SensorSample::Velocity(VelocityFix {
            source,
            velocity: axes.inverse() * velocity,
            covariance,
            lever_arm: Vec3::zeros(),
        }));
    }
    Ok(samples)
}

/// Simulates a flight with three receivers, of which the third has this failure.
fn fly(failure: Failure) -> ExampleResult<Flight> {
    let mut first = sensors(SEED)?;
    let mut others = [(1, sensors(SEED + 1)?, Failure::None), (2, sensors(SEED + 2)?, failure)];
    let start = start_near(&first.truth(), Micros(0))?;
    let mut events = Vec::new();
    while let Some(event) = first.next()? {
        let truth = first.truth();
        events.push((event, truth));
        for (source, other, failure) in &mut others {
            // All of them sample at the same times. The vehicle has only one IMU.
            let Some(SensorSample::Gnss(fix)) = other.next()?.map(|event| event.sample) else {
                continue;
            };
            let Some(error) = failure.error(event.measured_at) else {
                continue;
            };
            for sample in from_receiver(*source, &fix, error)? {
                events.push((SensorEvent { sample, ..event }, truth));
            }
        }
    }
    Ok(Flight { start, events })
}

/// The errors over the ground after the failure, at each second: seconds and metres.
type Errors = Vec<(f64, f64)>;

/// Gives `flight` to `ins`, and calls `look` after each event.
fn navigate<E: Estimator>(flight: &Flight, ins: &mut E, mut look: impl FnMut(&E, Micros)) -> ExampleResult<Errors> {
    let mut errors = Vec::new();
    for (event, truth) in &flight.events {
        ins.handle(event, &mut |_| {})?;
        look(ins, event.measured_at);
        let is_second = event.measured_at.0.is_multiple_of(1_000_000);
        if is_second && matches!(event.sample, SensorSample::Imu(_)) && event.measured_at >= FAILS_AT {
            errors.push((event.measured_at.as_seconds(), ground_error(&ins.solution(), truth)?));
        }
    }
    Ok(errors)
}

fn worst(errors: &Errors) -> String {
    let worst = errors.iter().map(|(_, error)| *error).fold(0.0, f64::max);
    format!("{worst:.1} m")
}

fn ins(start: &StartState, sigmas: StartSigmas, config: InsConfig) -> ExampleResult<Nav> {
    let start = StartState { sigmas, ..*start };
    let filter = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
    Ok(Ins::new(filter, start.time, config)?)
}

// --8<-- [start:heard_by]
/// Each receiver has an INS for itself.
fn heard_by(sensor: Sensor) -> HeardBy {
    match sensor {
        Sensor::Gnss => HeardBy::Local(0),
        Sensor::Position(source) | Sensor::Velocity(source) => HeardBy::Local(usize::from(source.0)),
        _ => HeardBy::Nobody,
    }
}
// --8<-- [end:heard_by]

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    writeln!(
        out,
        "{:<22}{:>10}{:>12}{:>18}",
        "the third receiver", "one INS", "three INS", "left out after"
    )?;
    let mut drift = None;
    for (name, failure) in FAILURES {
        let flight = fly(failure)?;
        let start = &flight.start;
        let mut alone = ins(start, start.sigmas, ins_config())?;

        // --8<-- [start:federated]
        // What the three have in common, a start and an IMU, must not count three times.
        let local = ins(start, start.sigmas.shared_among(3), ins_config().shared_among(3)?)?;
        let locals = std::array::from_fn::<_, 3, _>(|_| local.clone());
        let mut federated = FederatedIns::new(locals, heard_by, FederationConfig::default())?;
        // --8<-- [end:federated]

        let mut left_out_at = None;
        let of_three = navigate(&flight, &mut federated, |ins, now| {
            if !ins.takes_part(2) {
                left_out_at.get_or_insert(now);
            }
        })?;
        let of_one = navigate(&flight, &mut alone, |_, _| {})?;
        let after = left_out_at
            .and_then(|time| time.since(FAILS_AT))
            .map_or_else(|| "-".to_owned(), |time| format!("{:.0} s", time.as_seconds()));
        writeln!(
            out,
            "{name:<22}{:>10}{:>12}{after:>18}",
            worst(&of_one),
            worst(&of_three)
        )?;
        if matches!(failure, Failure::Drifts(speed) if speed < 0.2) {
            drift = Some((of_one, of_three));
        }
    }
    if let Some((of_one, of_three)) = drift.filter(|_| wants_figure()) {
        let figure = Figure::new("time (s)", "error over the ground (m)")
            .line("one INS with all three receivers", Color::Red, of_one)
            .line("an INS for each, and their joint solution", Color::Blue, of_three);
        writeln!(out, "wrote {}", figure.save("federated")?.display())?;
    }
    Ok(())
}
