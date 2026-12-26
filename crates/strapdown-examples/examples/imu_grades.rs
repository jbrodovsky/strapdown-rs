//! The five grades of IMU: the Allan deviations of their gyroscopes, and how fast an INS without any other sensor drifts.

use std::io::{Write, stdout};

use strapdown::uom::si::time;
use strapdown::{Micros, Motion, RollPitchHeading, SensorSample, SensorSource, Vec3, mechanize, units};
use strapdown_cli::allan::allan_variance;
use strapdown_examples::figure::{Color, Corner, Figure};
use strapdown_examples::setup::place;
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{ImuErrors, ImuGrade, PrescribedMotion, Seed, SimulatedSensors, Stationary};

const INTERVAL: Micros = Micros(100_000);
const HOUR: Micros = Micros(3_600_000_000);
const HALF_A_DAY: Micros = Micros(43_200_000_000);
const RUNS: u64 = 40;
/// An INS that is farther off than this is lost, in metres.
const LOST: f64 = 1e6;
/// The drifts are looked at after each of these, in seconds.
const TIMES: [u64; 7] = [10, 30, 60, 300, 600, 1800, 3600];

const fn color(grade: ImuGrade) -> Color {
    match grade {
        ImuGrade::Consumer => Color::Red,
        ImuGrade::Industrial => Color::Orange,
        ImuGrade::Tactical => Color::Green,
        ImuGrade::Navigation => Color::Blue,
        ImuGrade::Strategic => Color::Purple,
    }
}

/// An IMU of this grade that lies still.
fn sensors(grade: ImuGrade, duration: Micros, seed: u64) -> Result<SimulatedSensors<Stationary>, strapdown::NavError> {
    let attitude = RollPitchHeading::default();
    let motion = PrescribedMotion::new(place()?, Stationary { attitude });
    SimulatedSensors::new(motion, grade.errors(), INTERVAL, None, duration, Seed::single(seed))
}

/// The averaging times and the Allan deviations of the gyroscope's first axis, as powers of ten of seconds and of degrees per hour.
fn measured(grade: ImuGrade) -> Result<Vec<(f64, f64)>, Box<dyn std::error::Error>> {
    let mut sensors = sensors(grade, HALF_A_DAY, 1)?;
    let mut sum = 0.0;
    let mut sums = vec![sum];
    while let Some(event) = sensors.next()? {
        if let SensorSample::Imu(increment) = event.sample {
            sum += increment.angle.get::<strapdown::uom::si::angle::degree>().x * 3600.0 / INTERVAL.as_seconds();
            sums.push(sum);
        }
    }
    let points = allan_variance(&sums, INTERVAL.as_time());
    Ok(points
        .iter()
        // Longer ones are the average of too few to say much.
        .filter(|point| point.time.get::<time::second>() < 3600.0)
        .map(|point| (point.time.get::<time::second>().log10(), 0.5 * point.variance.log10()))
        .collect())
}

/// What the numbers of the grade say that the Allan deviation is after this time, in degrees per hour.
fn expected(errors: &ImuErrors, seconds: f64) -> f64 {
    let in_degrees_per_hour = |rate: f64| rate.to_degrees() * 3600.0;
    let noise = in_degrees_per_hour(errors.gyro_noise.si()) / seconds.sqrt();
    let walk = in_degrees_per_hour(errors.gyro_bias_walk.si()) * (seconds / 3.0).sqrt();
    let instability = errors.gyro_bias_instability.get::<units::degree_per_hour>();
    (noise * noise + walk * walk + instability * instability).sqrt()
}

/// How far an INS that started without an error is from where it stands, after each of [`TIMES`].
///
/// Its height is held, as a barometer would do it. Without any help, the height of every INS runs away within the hour.
fn drift(grade: ImuGrade, seed: u64) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let mut sensors = sensors(grade, HOUR, seed)?;
    let truth = sensors.truth().with_biases(Vec3::zeros(), Vec3::zeros());
    let (mut state, mut previous) = (truth, None);
    let up = -(place()?.ned_to_ecef().raw() * strapdown::nalgebra::Vector3::z());
    let mut errors = Vec::new();
    while let Some(event) = sensors.next()? {
        let SensorSample::Imu(sample) = event.sample else {
            continue;
        };
        state = mechanize(&state, &Motion::corrected(previous.as_ref(), &sample));
        previous = Some(sample);
        let rise = (state.position.si() - truth.position.si()).dot(&up);
        let climb = state.velocity.si().dot(&up);
        state.position = state.position - Vec3::from_si(up * rise);
        state.velocity = state.velocity - Vec3::from_si(up * climb);
        if TIMES
            .iter()
            .any(|seconds| event.measured_at == Micros(seconds.saturating_mul(1_000_000)))
        {
            errors.push((state.position - truth.position).si().norm());
        }
    }
    Ok(errors)
}

/// The root mean square of the drifts of all runs, after each of [`TIMES`].
fn drifts(grade: ImuGrade) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let mut squares = vec![0.0; TIMES.len()];
    for seed in 1..=RUNS {
        for (square, error) in squares.iter_mut().zip(drift(grade, seed)?) {
            *square += error * error;
        }
    }
    Ok(squares.iter().map(|square| (square / RUNS as f64).sqrt()).collect())
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    write!(out, "{:<12}", "off after")?;
    for seconds in TIMES {
        write!(out, "{:>11}", format!("{seconds} s"))?;
    }
    writeln!(out)?;
    let mut allan = Figure::new(
        "time that is averaged over (s, power of ten)",
        "gyroscope, Allan deviation (°/h, power of ten)",
    )
    .legend(Corner::LowerLeft);
    let mut coasting =
        Figure::new("time (s, power of ten)", "horizontal error (m, power of ten)").legend(Corner::UpperLeft);
    for grade in ImuGrade::ALL {
        let drifts = drifts(grade)?;
        write!(out, "{:<12}", grade.name())?;
        for error in &drifts {
            if *error > LOST {
                write!(out, "{:>11}", "lost")?;
                continue;
            }
            let (number, unit) = if *error < 1e4 {
                (*error, "m")
            } else {
                (error / 1e3, "km")
            };
            write!(out, "{:>11}", format!("{number:.2} {unit}"))?;
        }
        writeln!(out)?;
        if wants_figure() {
            let errors = grade.errors();
            let measured = measured(grade)?;
            let line = measured
                .iter()
                .map(|(time, _)| (*time, expected(&errors, 10.0_f64.powf(*time)).log10()));
            allan = allan
                .line(grade.name(), color(grade), line)
                .dots("", color(grade), measured.clone());
            let points = TIMES.iter().zip(&drifts).filter(|(_, error)| **error <= LOST);
            coasting = coasting.line(
                grade.name(),
                color(grade),
                points.map(|(seconds, error)| ((*seconds as f64).log10(), error.log10())),
            );
        }
    }
    if wants_figure() {
        writeln!(out, "wrote {}", allan.save("imu_grades_allan")?.display())?;
        writeln!(out, "wrote {}", coasting.save("imu_grades_drift")?.display())?;
    }
    Ok(())
}
