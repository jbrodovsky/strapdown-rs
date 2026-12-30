//! Two INS, the second of which goes by the solution of the first: how sure it is if it takes that for a fix, and if
//! it takes it for a solution.

use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::{
    CascadedIns, CustomMeasurement, Estimator, Geodetic, Ins, KnownSolution, Micros, NavError, NavState15, NoCustom,
    PositionFix, Sensor, SensorEvent, SensorSample, SensorSource, SourceId, Stage, StartState, Vec3, VelocityFix,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{
    IMU_INTERVAL, gnss_errors, ground_error, imu_errors, ins_config, place, start_near, stated_ground_error,
};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Weave};

type Nav<X = NoCustom> = Ins<Ekf<NavState15<f64>>, f64, 0, 15, X>;

const DURATION: Micros = Micros(120_000_000);
const INTERVAL: Micros = Micros(1_000_000);
const FLIGHTS: u64 = 20;
const FIRST: SourceId = SourceId(9);

/// The squares of the real error over the ground and of the stated one, in m².
#[derive(Clone, Copy, Debug, Default)]
struct Squares {
    real: f64,
    stated: f64,
}

impl Squares {
    fn add(&mut self, ins: &impl Estimator, truth: &NavState15<f64>) -> Result<(), NavError> {
        let solution = ins.solution();
        self.real += ground_error(&solution, truth)?.powi(2);
        self.stated += stated_ground_error(&solution).powi(2);
        Ok(())
    }
}

/// Of the first INS, the second that takes its solution for a fix, and the one in a cascade.
type Second = [Squares; 3];

fn sensors(seed: u64) -> Result<SimulatedSensors<Weave>, NavError> {
    let motion = PrescribedMotion::new(place()?, Weave::default());
    let gnss = Some(gnss_errors());
    SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, Seed::single(seed))
}

fn ins<X: CustomMeasurement<Ekf<NavState15<f64>>, f64>>(start: &StartState) -> ExampleResult<Nav<X>> {
    let filter = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
    Ok(Ins::with_custom(filter, start.time, ins_config())?)
}

/// The solution of `first`, sent as if a sensor had measured it.
fn as_fixes(first: &Nav) -> ExampleResult<[SensorSample; 2]> {
    let solution = first.solution();
    let axes = Geodetic::from_ecef(&solution.position)?.ned_to_ecef();
    Ok([
        SensorSample::Position(PositionFix {
            source: FIRST,
            position: solution.position,
            covariance: solution.position_covariance,
            lever_arm: Vec3::zeros(),
            is_reference: true,
        }),
        SensorSample::Velocity(VelocityFix {
            source: FIRST,
            velocity: axes.inverse() * solution.velocity,
            covariance: solution.velocity_covariance,
            lever_arm: Vec3::zeros(),
        }),
    ])
}

/// Flies once, and adds the squares of each second to `sums`.
fn fly(seed: u64, sums: &mut [Second]) -> ExampleResult {
    let mut sensors = sensors(seed)?;
    let start = start_near(&sensors.truth(), Micros(0))?;
    let mut of_fixes: Nav = ins(&start)?;

    // --8<-- [start:cascade]
    let first: Nav = ins(&start)?;
    let second: Nav<KnownSolution> = ins(&start)?;
    let stage_of = |sensor| match sensor {
        Sensor::Gnss => Stage::First,
        _ => Stage::Second,
    };
    let mut cascade = CascadedIns::new(first, second, stage_of, FIRST, INTERVAL)?;
    // --8<-- [end:cascade]

    let mut sums = sums.iter_mut();
    while let Some(event) = sensors.next()? {
        cascade.handle(&event, &mut |_| {})?;
        if !matches!(event.sample, SensorSample::Imu(_)) {
            continue;
        }
        of_fixes.handle(&event, &mut |_| {})?;
        if !event.measured_at.0.is_multiple_of(INTERVAL.0) {
            continue;
        }
        for sample in as_fixes(cascade.first())? {
            of_fixes.handle(&SensorEvent { sample, ..event }, &mut |_| {})?;
        }
        let Some([first, second, in_cascade]) = sums.next() else {
            continue;
        };
        let truth = sensors.truth();
        first.add(cascade.first(), &truth)?;
        second.add(&of_fixes, &truth)?;
        in_cascade.add(&cascade, &truth)?;
    }
    Ok(())
}

fn main() -> ExampleResult {
    let seconds = usize::try_from(DURATION.0 / INTERVAL.0)?;
    let mut sums = vec![Second::default(); seconds];
    for seed in 1..=FLIGHTS {
        fly(seed, &mut sums)?;
    }

    let mut out = stdout().lock();
    writeln!(
        out,
        "{:<38}{:>10}{:>10}",
        "error over the ground, rms", "real", "stated"
    )?;
    let names = [
        "first INS, with GNSS",
        "second, takes its solution for a fix",
        "second, in a cascade",
    ];
    let root_mean =
        |sum: f64, count: usize| Ok::<_, std::num::TryFromIntError>((sum / f64::from(u32::try_from(count)?)).sqrt());
    let flights = usize::try_from(FLIGHTS)?;
    let looks = flights.saturating_mul(seconds);
    for (navigator, name) in names.iter().enumerate() {
        let all = sums.iter().filter_map(|second| second.get(navigator));
        let real = root_mean(all.clone().map(|squares| squares.real).sum(), looks)?;
        let stated = root_mean(all.map(|squares| squares.stated).sum(), looks)?;
        writeln!(out, "{name:<38}{real:>8.2} m{stated:>8.2} m")?;
    }

    if wants_figure() {
        let line = |navigator: usize, of: fn(&Squares) -> f64| -> ExampleResult<Vec<(f64, f64)>> {
            let of_navigator = sums.iter().filter_map(|second| second.get(navigator));
            // Without the first seconds, in which the errors of the start fade.
            (1_u32..)
                .zip(of_navigator)
                .skip(19)
                .map(|(second, squares)| Ok((f64::from(second), root_mean(of(squares), flights)?)))
                .collect()
        };
        let figure = Figure::new("time (s)", "error over the ground (m)")
            .line("as a fix: real", Color::Red, line(1, |squares| squares.real)?)
            .dashed("as a fix: stated", Color::Red, line(1, |squares| squares.stated)?)
            .line("in a cascade: real", Color::Blue, line(2, |squares| squares.real)?)
            .dashed("in a cascade: stated", Color::Blue, line(2, |squares| squares.stated)?);
        writeln!(out, "wrote {}", figure.save("cascade")?.display())?;
    }
    Ok(())
}
