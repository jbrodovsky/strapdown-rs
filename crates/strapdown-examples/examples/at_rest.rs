//! Two minutes at rest with a heading that isn't known: a filter grows sure of a wrong one, an alignment doesn't.

use std::error::Error;
use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::uom::si::angle;
use strapdown::{
    Alignment, AlignmentConfig, BiasSigmas, Body, Estimator, HeadingOrigin, Ins, Micros, NavError, NavState15, Ned,
    RollPitchHeading, Rot, SensorSample, SensorSource, StatedHeading,
};
use strapdown_examples::figure::{Color, Corner, Figure};
use strapdown_examples::setup::{
    IMU_INTERVAL, degrees, gnss_errors, heading_error, imu_errors, ins_config, place, start_near, start_sigmas,
};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Stationary};

const DURATION: Micros = Micros(120_000_000);
const VEHICLES: u32 = 40;
/// The heading that the start states, and its standard deviation. The true heading is zero.
const HEADING_OFF: f64 = 50.0;

/// What two minutes at rest end with, in degrees.
struct Rest {
    /// The time, by how much the heading of the filter is off, and what the filter states.
    filter: Vec<[f64; 3]>,
    /// By how much the tilt of the alignment is off along the roll axis, and what the alignment states.
    tilt: [f64; 2],
    /// What the alignment states for the heading.
    heading: f64,
}

/// An alignment for a vehicle without a magnetometer and a barometer.
fn alignment() -> Result<Alignment, NavError> {
    // --8<-- [start:alignment]
    let sigmas = start_sigmas();
    let biases = BiasSigmas {
        accel: sigmas.accel_bias,
        gyro: sigmas.gyro_bias,
        baro: sigmas.baro_bias,
        mag: sigmas.mag_bias,
    };
    // No magnetometer and no barometer on board, so somebody has to state the heading.
    let config = AlignmentConfig {
        heading_from: HeadingOrigin::Stated(StatedHeading {
            heading: degrees(HEADING_OFF),
            sigma: degrees(HEADING_OFF),
        }),
        needs_barometer: false,
        ..AlignmentConfig::new(&ins_config().noise, biases)
    };
    let alignment = Alignment::new(ins_config(), config)?;
    // --8<-- [end:alignment]
    Ok(alignment)
}

fn rest(seed: u64) -> Result<Rest, Box<dyn Error>> {
    let still = Stationary {
        attitude: RollPitchHeading::default(),
    };
    let motion = PrescribedMotion::new(place()?, still);
    let mut sensors = SimulatedSensors::new(
        motion,
        imu_errors(),
        IMU_INTERVAL,
        Some(gnss_errors()),
        DURATION,
        Seed::single(seed),
    )?;
    let axes = place()?.ned_to_ecef();
    let guess = RollPitchHeading {
        heading: degrees(HEADING_OFF),
        ..RollPitchHeading::default()
    };

    // A filter that runs from the start.
    let mut start = start_near(&sensors.truth(), Micros(0))?;
    start.attitude = axes * Rot::<Body, Ned>::from_roll_pitch_heading(guess);
    start.sigmas.heading = degrees(HEADING_OFF);
    let filter: Ekf<NavState15<f64>> = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
    let mut ins = Ins::new(filter, start.time, ins_config())?;
    let mut alignment = alignment()?;

    let mut heading = Vec::new();
    while let Some(event) = sensors.next()? {
        // --8<-- [start:feed]
        alignment.handle(&event)?;
        // --8<-- [end:feed]
        ins.handle(&event, &mut |_report| {})?;
        let is_fix = matches!(event.sample, SensorSample::Gnss(_));
        if is_fix {
            let solution = ins.solution();
            let [_, _, sigma] = solution.attitude_covariance.standard_deviations::<angle::degree>();
            let off = heading_error(&solution, &sensors.truth());
            heading.push([event.measured_at.as_seconds(), off, sigma]);
        }
    }
    // --8<-- [start:start]
    let start = alignment.start(DURATION)?;
    // --8<-- [end:start]
    let angles = (axes.inverse() * start.attitude).roll_pitch_heading();
    // At this heading, the tilt about the nose is as good as any other.
    let tilt = [angles.roll, start.sigmas.tilt].map(|tilt| tilt.get::<angle::degree>());
    Ok(Rest {
        filter: heading,
        tilt,
        heading: start.sigmas.heading.get::<angle::degree>(),
    })
}

/// The root of the mean square.
fn rms(numbers: impl Iterator<Item = f64>) -> f64 {
    let squares: f64 = numbers.map(|number| number * number).sum();
    (squares / f64::from(VEHICLES)).sqrt()
}

fn main() -> ExampleResult {
    let rests = (1..=u64::from(VEHICLES)).map(rest).collect::<Result<Vec<_>, _>>()?;
    let moments = rests.first().map_or(0, |rest| rest.filter.len());
    let over_all = |part: fn(&[f64; 3]) -> f64| -> Vec<(f64, f64)> {
        let moment = |index: usize| {
            let numbers = rests.iter().filter_map(move |rest| rest.filter.get(index));
            let time = numbers.clone().map(|[time, ..]| *time).next().unwrap_or(0.0);
            (time, rms(numbers.map(part)))
        };
        (0..moments).map(moment).collect()
    };
    let off = over_all(|[_, off, _]| *off);
    let stated = over_all(|[.., stated]| *stated);

    let mut out = stdout().lock();
    let last = |line: &[(f64, f64)]| line.last().map_or(0.0, |(_, number)| *number);
    writeln!(out, "{VEHICLES} vehicles after 2 minutes at rest (RMS, in degrees):")?;
    writeln!(out, "{:<22}{:>8}{:>8}", "", "off", "stated")?;
    writeln!(
        out,
        "{:<22}{:>8.1}{:>8.1}",
        "filter, heading",
        last(&off),
        last(&stated)
    )?;
    let heading = rms(rests.iter().map(|rest| rest.heading));
    writeln!(out, "{:<22}{HEADING_OFF:>8.1}{heading:>8.1}", "alignment, heading")?;
    let [tilt, sigma] = [0, 1].map(|part| rms(rests.iter().filter_map(|rest| rest.tilt.get(part).copied())));
    writeln!(out, "{:<22}{tilt:>8.2}{sigma:>8.2}", "alignment, tilt")?;

    if wants_figure() {
        let figure = Figure::new("time at rest (s)", "heading of the filter (degrees, RMS)")
            .legend(Corner::LowerLeft)
            .line("how far it is off", Color::Blue, off)
            .dashed("what it states", Color::Orange, stated);
        writeln!(out, "wrote {}", figure.save("at_rest")?.display())?;
    }
    Ok(())
}
