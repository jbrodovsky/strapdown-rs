//! Vehicles whose navigation starts on the way. Nobody tells them how they lie, where they point or how fast they go.

use std::error::Error;
use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Frequency, Time};
use strapdown::uom::si::{acceleration, angle, angular_velocity, frequency, time};
use strapdown::{
    BiasSigmas, Estimator, Ins, Micros, MovingAlignment, MovingAlignmentConfig, NavError, NavState15, SensorEvent,
    SensorSample, SensorSource, StartState,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{
    IMU_INTERVAL, gnss_errors, ground_error, heading_error, imu_errors, ins_config, meters_per_second, place,
    start_sigmas,
};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Weave};

const VEHICLES: u64 = 40;
const END: Micros = Micros(120_000_000);
/// How long the alignments go on for the figure.
const SHOWN: Micros = Micros(40_000_000);
/// The filters have settled after so many seconds.
const SETTLED: f64 = 30.0;

type Navigation = Ins<Ekf<NavState15<f64>>, f64, 0, 15>;

fn alignment() -> Result<MovingAlignment, NavError> {
    let sigmas = start_sigmas();
    // --8<-- [start:alignment]
    // How large the biases of the sensors can be. That is all it is told.
    let biases = BiasSigmas {
        accel: sigmas.accel_bias,
        gyro: sigmas.gyro_bias,
        baro: sigmas.baro_bias,
        mag: sigmas.mag_bias,
    };
    let alignment: MovingAlignment = MovingAlignment::new(ins_config(), MovingAlignmentConfig::new(biases))?;
    // --8<-- [end:alignment]
    Ok(alignment)
}

fn navigation(start: &StartState) -> Result<Navigation, NavError> {
    let filter = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?.with_covariance_reset(true);
    Ins::new(filter, start.time, ins_config())
}

/// Slaloms at 10 m/s, with a push to the side of 1 m/s^2 at most.
fn slalom() -> Result<Weave, NavError> {
    Weave::new(
        meters_per_second(10.0),
        Acceleration::new::<acceleration::meter_per_second_squared>(1.0),
        Time::new::<time::second>(12.0),
        AngularVelocity::new::<angular_velocity::radian_per_second>(0.3),
        Frequency::new::<frequency::hertz>(0.5),
    )
}

/// How one vehicle went.
#[derive(Default)]
struct Run {
    /// The time of each start in seconds, how far off its heading is, and how far it says that it may be, both in degrees.
    starts: Vec<[f64; 3]>,
    /// How far off the heading of the filter was at the end, in degrees.
    heading: f64,
    /// The largest error of its position once it had settled, in metres.
    position: f64,
}

/// The start at each full second, if there is one.
fn ask(alignment: &MovingAlignment, event: &SensorEvent) -> Option<StartState> {
    let is_due = matches!(event.sample, SensorSample::Imu(_)) && event.measured_at.0.is_multiple_of(1_000_000);
    // --8<-- [start:start]
    // Once a second is enough.
    let start = if is_due {
        alignment.start(event.available_at).ok()
    } else {
        None
    };
    // --8<-- [end:start]
    start
}

fn run(number: u64) -> Result<Run, Box<dyn Error>> {
    let motion = PrescribedMotion::new(place()?, slalom()?);
    let gnss = Some(gnss_errors());
    let mut sensors = SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, END, Seed::single(number))?;
    let mut alignment = alignment()?;
    let mut navigator: Option<Navigation> = None;
    let mut run = Run::default();
    while let Some(event) = sensors.next()? {
        if let Some(navigator) = &mut navigator {
            navigator.handle(&event, &mut |_| {})?;
            let (solution, truth) = (navigator.solution(), sensors.truth());
            run.heading = heading_error(&solution, &truth);
            if event.measured_at.as_seconds() > SETTLED {
                run.position = run.position.max(ground_error(&solution, &truth)?);
            }
        }
        if event.measured_at > SHOWN {
            continue;
        }
        alignment.handle(&event)?;
        if let Some(start) = ask(&alignment, &event) {
            let first = navigation(&start)?;
            let off = heading_error(&first.solution(), &sensors.truth());
            run.starts.push([
                event.measured_at.as_seconds(),
                off,
                start.sigmas.heading.get::<angle::degree>(),
            ]);
            navigator.get_or_insert(first);
        }
    }
    Ok(run)
}

/// The root mean square of these numbers.
fn rms(numbers: impl Iterator<Item = f64>) -> f64 {
    let squares: Vec<f64> = numbers.map(|number| number * number).collect();
    (squares.iter().sum::<f64>() / squares.len() as f64).sqrt()
}

/// At each second at which all vehicles have a start, the root mean square of the `part` of them.
fn over_time(runs: &[Run], part: fn(&[f64; 3]) -> f64) -> Vec<(f64, f64)> {
    let starts = || runs.iter().flat_map(|run| &run.starts);
    (1..=SHOWN.0 / 1_000_000)
        .map(|second| second as f64)
        .filter(|second| starts().filter(|[at, ..]| (at - second).abs() < 0.5).count() == runs.len())
        .map(|second| {
            (
                second,
                rms(starts().filter(|[at, ..]| (at - second).abs() < 0.5).map(part)),
            )
        })
        .collect()
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    let runs = (0..VEHICLES).map(run).collect::<Result<Vec<_>, _>>()?;
    let first = |run: &Run| run.starts.first().map_or(f64::NAN, |start| start[0]);
    let latest = runs.iter().map(first).fold(0.0, f64::max);
    let (off, stated) = (over_time(&runs, |start| start[1]), over_time(&runs, |start| start[2]));
    writeln!(
        out,
        "{VEHICLES} vehicles on the way, all with a start after {latest:.0} s"
    )?;
    writeln!(out, "heading (RMS, in degrees):   off  stated")?;
    for ((time, off), (_, stated)) in off.iter().zip(&stated) {
        if [8.0, 15.0, 40.0].contains(time) {
            writeln!(out, "  start after {time:>2.0} s         {off:>5.2}  {stated:>6.2}")?;
        }
    }
    let heading = rms(runs.iter().map(|run| run.heading));
    let position = runs.iter().map(|run| run.position).fold(0.0, f64::max);
    writeln!(out, "  filter after 2 minutes   {heading:>5.2}")?;
    writeln!(
        out,
        "largest error of the position from {SETTLED:.0} s on: {position:.1} m"
    )?;
    if wants_figure() {
        let figure = Figure::new("time on the way (s)", "heading of the start (degrees, RMS)")
            .line("how far it is off", Color::Blue, off)
            .dashed("what it states", Color::Orange, stated);
        writeln!(out, "wrote {}", figure.save("start_moving")?.display())?;
    }
    Ok(())
}
