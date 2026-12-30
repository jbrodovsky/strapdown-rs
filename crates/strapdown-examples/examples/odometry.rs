//! Two minutes without GNSS on a vehicle with wheels: how far an INS drifts by itself, with the speed of the wheels, and
//! with the knowledge that they don't slide sideways, too. The numbers are the RMS of many drives.

use std::io::{Write, stdout};

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::uom::si::f64::Velocity;
use strapdown::uom::si::velocity::meter_per_second;
use strapdown::{
    Estimator, Ins, Micros, NavError, NavState15, OdometrySample, Reading, SensorEvent, SensorSample, SensorSource,
    SourceId,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{
    IMU_INTERVAL, gnss_errors, ground_error, imu_errors, ins_config, place, start_near, stated_ground_error,
};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Weave};

const DURATION: Micros = Micros(180_000_000);
const OUTAGE_FROM: Micros = Micros(60_000_000);
const DRIVES: u32 = 20;
/// The noise of each speed of the wheels, in m/s.
const NOISE: f64 = 0.1;

/// What the INS gets besides the IMU and the fixes.
#[derive(Clone, Copy, PartialEq)]
enum Wheels {
    Unused,
    Speed,
    SpeedAndNoSlip,
}

// --8<-- [start:sample]
/// What the wheels of a vehicle say that moves ahead with `speed`: how fast it moves ahead and, if they can't slide, that
/// it doesn't move sideways.
fn wheels(at: Micros, speed: Velocity, no_slip: bool) -> SensorEvent {
    let sample = OdometrySample {
        source: SourceId(1),
        forward: Some(Reading {
            value: speed,
            sigma: Velocity::new::<meter_per_second>(NOISE),
        }),
        right: no_slip.then(|| Reading {
            value: Velocity::new::<meter_per_second>(0.0),
            sigma: Velocity::new::<meter_per_second>(NOISE),
        }),
        turn_rate: None,
    };
    SensorEvent {
        measured_at: at,
        available_at: at,
        sample: SensorSample::Odometry(sample),
    }
}
// --8<-- [end:sample]

/// How far off the position over the ground is and how far the filter says that it may be, in metres, with the time in
/// seconds: five times a second.
fn drive(used: Wheels, seed: u64) -> Result<Vec<[f64; 3]>, NavError> {
    let motion = PrescribedMotion::new(place()?, Weave::default());
    let gnss = Some(gnss_errors());
    let mut sensors = SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, Seed::single(seed))?;
    let start = start_near(&sensors.truth(), Micros(0))?;
    let filter: Ekf<NavState15<f64>> = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
    let mut ins = Ins::new(filter, start.time, ins_config())?;
    let mut noise = ChaCha12Rng::seed_from_u64(seed);
    // The sensors use the first streams of the seed.
    noise.set_stream(100);
    let mut errors = Vec::new();
    while let Some(event) = sensors.next().unwrap_or(None) {
        let is_fix = matches!(event.sample, SensorSample::Gnss(_));
        if is_fix && event.measured_at >= OUTAGE_FROM {
            continue;
        }
        ins.handle(&event, &mut |_report| {})?;
        if is_fix || !event.measured_at.0.is_multiple_of(200_000) {
            continue;
        }
        let truth = sensors.truth();
        if used != Wheels::Unused {
            let off: f64 = StandardNormal.sample(&mut noise);
            let speed = (truth.attitude.inverse() * truth.velocity).si().x + NOISE * off;
            let speed = Velocity::new::<meter_per_second>(speed);
            let sample = wheels(event.measured_at, speed, used == Wheels::SpeedAndNoSlip);
            ins.handle(&sample, &mut |_report| {})?;
        }
        let solution = ins.solution();
        let error = ground_error(&solution, &truth)?;
        errors.push([event.measured_at.as_seconds(), error, stated_ground_error(&solution)]);
    }
    Ok(errors)
}

/// The RMS over all drives of what [`drive`] gives, at each time.
fn mean_square_root(used: Wheels) -> Result<Vec<[f64; 3]>, NavError> {
    let mut sums = drive(used, 1)?;
    for [_, error, stated] in &mut sums {
        (*error, *stated) = (error.powi(2), stated.powi(2));
    }
    for seed in 2..=u64::from(DRIVES) {
        for (sum, one) in sums.iter_mut().zip(drive(used, seed)?) {
            sum[1] += one[1].powi(2);
            sum[2] += one[2].powi(2);
        }
    }
    let mean = |sum: f64| (sum / f64::from(DRIVES)).sqrt();
    Ok(sums
        .iter()
        .map(|[time, error, stated]| [*time, mean(*error), mean(*stated)])
        .collect())
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    let runs = [
        ("IMU alone", Wheels::Unused),
        ("and the speed of the wheels", Wheels::Speed),
        ("and no sliding sideways", Wheels::SpeedAndNoSlip),
    ];
    let mut lines = Vec::new();
    writeln!(
        out,
        "{:<27}{:>18}{:>18}{:>18}",
        "off (stated), m", "after 30 s", "60 s", "120 s"
    )?;
    for (name, used) in runs {
        let errors = mean_square_root(used)?;
        write!(out, "{name:<27}")?;
        for time in [90.0, 120.0, 180.0] {
            let at = errors.iter().find(|[at, ..]| *at >= time - 0.01);
            let [_, error, stated] = at.ok_or("the run is too short")?;
            write!(out, "{:>18}", format!("{error:.1} ({stated:.1})"))?;
        }
        writeln!(out)?;
        lines.push(errors);
    }

    if wants_figure() {
        let line = |errors: &Vec<[f64; 3]>| {
            errors
                .iter()
                .map(|[time, error, _]| (*time, *error))
                .collect::<Vec<_>>()
        };
        let [alone, speed, no_slip] = lines.as_slice() else {
            return Err("there are three runs".into());
        };
        let figure = Figure::new("time (s)", "error over the ground (m)")
            .line("IMU alone", Color::Blue, line(alone))
            .line("speed", Color::Orange, line(speed))
            .line("speed, no sliding", Color::Green, line(no_slip));
        writeln!(out, "wrote {}", figure.save("odometry")?.display())?;
    }
    Ok(())
}
