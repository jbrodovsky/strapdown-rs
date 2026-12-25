//! The noise of a simulated IMU that lies still, from ten minutes and from a day.

use std::io::{Write, stdout};
use std::path::Path;

use strapdown::uom::si::time;
use strapdown::{GyroBiasWalk, Micros, RollPitchHeading, SensorSample, SensorSource};
use strapdown_cli::allan::allan_variance;
use strapdown_cli::noise::{ImuNoise, Stretch};
use strapdown_examples::figure::{Color, Corner, Figure};
use strapdown_examples::setup::{imu_errors, place};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Stationary};

const INTERVAL: Micros = Micros(100_000);
const TEN_MINUTES: Micros = Micros(600_000_000);
const A_DAY: Micros = Micros(86_400_000_000);

/// That of the other examples, with a gyroscope whose bias walks more.
fn imu() -> ImuErrors {
    ImuErrors {
        gyro_bias_walk: GyroBiasWalk::from_si(2e-5),
        ..imu_errors()
    }
}

/// What the IMU measures in this time on a table. With it, the sums of the gyroscope's first axis.
fn lie_still(duration: Micros) -> Result<(Stretch, Vec<f64>), Box<dyn std::error::Error>> {
    let attitude = RollPitchHeading::default();
    let motion = PrescribedMotion::new(place()?, Stationary { attitude });
    let mut sensors = SimulatedSensors::new(motion, imu(), INTERVAL, None, duration, Seed::single(1))?;
    let mut stretch = Stretch::default();
    let mut sum = 0.0;
    let mut sums = vec![sum];
    while let Some(event) = sensors.next()? {
        if let SensorSample::Imu(increment) = event.sample {
            stretch.push(&increment);
            sum += increment.angle.si().x / INTERVAL.as_seconds();
            sums.push(sum);
        }
    }
    Ok((stretch, sums))
}

/// The Allan deviation in the figure. Both axes have the powers of ten.
fn figure(sums: &[f64]) -> Figure {
    let points = allan_variance(sums, INTERVAL.as_time());
    let (white, walk) = (imu().gyro_noise.si(), imu().gyro_bias_walk.si());
    let curve = |variance: &dyn Fn(f64) -> f64| -> Vec<(f64, f64)> {
        let times = points.iter().map(|point| point.time.get::<time::second>());
        times
            .map(|time| (time.log10(), 0.5 * variance(time).log10()))
            .filter(|(_, deviation)| *deviation > -5.0)
            .collect()
    };
    let measured = points
        .iter()
        .map(|point| (point.time.get::<time::second>().log10(), 0.5 * point.variance.log10()));
    Figure::new(
        "time that is averaged over (s, power of ten)",
        "Allan deviation (rad/s, power of ten)",
    )
    .legend(Corner::UpperRight)
    .dashed(
        "white noise that was put in",
        Color::Blue,
        curve(&|time| white * white / time),
    )
    .dashed(
        "bias walk that was put in",
        Color::Orange,
        curve(&|time| walk * walk * time / 3.0),
    )
    .dots("a day of the simulated gyroscope", Color::Green, measured)
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    let recording = Path::new("simulated");
    let (ten_minutes, _) = lie_still(TEN_MINUTES)?;
    writeln!(out, "{}", ImuNoise::of(&ten_minutes, recording)?)?;
    let (day, sums) = lie_still(A_DAY)?;
    write!(out, "{}", ImuNoise::of(&day, recording)?)?;
    if wants_figure() {
        writeln!(out, "wrote {}", figure(&sums).save("sensor_noise")?.display())?;
    }
    Ok(())
}
