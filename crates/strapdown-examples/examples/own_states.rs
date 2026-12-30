//! A boat whose sonar measures the distances to three beacons, but takes the wrong speed of sound: two minutes without GNSS,
//! with and without a state for it.

use std::io::{Write, stdout};

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::FilterError;
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::filter::{Filter, InflateObserved, Update};
use strapdown::estimate::gaussian::{Ekf, GaussianReport};
use strapdown::estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use strapdown::nalgebra::{Const, Matrix1, SMatrix, Vector1};
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::length;
use strapdown::{
    BlockSigmas, CustomMeasurement, CustomUpdate, Ecef, Estimator, Fused, Ins, InsFilter, MeasurementKind, Micros,
    NavError, NavState, Outcome, OutsideBlock, OutsideStates, Position, SensorSample, SensorSource, SourceId,
    StartState, Vec3, WithOutside, blocks,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{
    IMU_INTERVAL, gnss_errors, ground_error, imu_errors, ins_config, place, start_near, stated_ground_error,
};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Weave};

const DURATION: Micros = Micros(180_000_000);
const OUTAGE_FROM: Micros = Micros(60_000_000);
const RUNS: u32 = 20;
/// How far north, east and down of the start each beacon is, in metres.
const BEACONS: [[f64; 3]; 3] = [[1500.0, 1500.0, 80.0], [3000.0, -1500.0, 90.0], [4500.0, 1000.0, 100.0]];
/// The noise of a distance, in metres.
const NOISE: f64 = 2.0;
/// The standard deviation of the scale error of the distances.
const SCALE: f64 = 0.02;
const SONAR: SourceId = SourceId(1);

// --8<-- [start:block]
/// By how much the distances of a sonar are too long, as a part of them. It is there because the sonar takes the wrong
/// speed of sound, and it changes a little with the water.
#[derive(Clone, Copy, Debug)]
struct SonarScale;

impl OutsideBlock<1> for SonarScale {
    const STATES: &'static OutsideStates = &OutsideStates {
        name: "sonar scale",
        // It is a ratio, so it has no unit.
        states: &[("error", "")],
    };

    /// 2 % at the start.
    fn start_covariance(&self) -> Matrix1<f64> {
        Matrix1::new(SCALE * SCALE)
    }

    /// A random walk of 0.01 % in a second.
    fn process_noise(&self, interval: Time) -> Matrix1<f64> {
        Matrix1::new(1e-4 * 1e-4 * interval.value)
    }
}
// --8<-- [end:block]

// --8<-- [start:filter]
const LIST: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::outside(1);
type WithScale = NavState<f64, 1, 16, LIST>;

fn with_scale(start: &StartState) -> Result<WithOutside<Ekf<WithScale>, SonarScale, 1>, NavError> {
    let covariance = start.covariance_with_outside::<f64, _, 1, 16, LIST>(&BlockSigmas::default(), &SonarScale)?;
    let filter = Ekf::new(start.mean_with_blocks(), Dense::new(covariance)?)?;
    Ok(WithOutside::new(filter, SonarScale))
}
// --8<-- [end:filter]

const PLAIN: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS;

fn without_scale(start: &StartState) -> Result<Ekf<NavState<f64, 0, 15, PLAIN>>, NavError> {
    let covariance = start.covariance_with_blocks::<f64, 15, PLAIN>(&BlockSigmas::default())?;
    Ok(Ekf::new(start.mean_with_blocks(), Dense::new(covariance)?)?)
}

// --8<-- [start:model]
/// The distance to a beacon that the sonar measured, in metres.
#[derive(Clone, Copy, Debug)]
struct SonarRange {
    beacon: Vec3<Ecef, Position>,
    distance: f64,
    /// The standard deviation of that.
    sigma: f64,
}

impl<const E: usize, const N: usize, const B: u32> MeasurementModel<NavState<f64, E, N, B>> for SonarRange {
    type Z = Vector1<f64>;
}

impl<const E: usize, const N: usize, const B: u32> GaussianMeasurement<NavState<f64, E, N, B>> for SonarRange {
    fn observe(&self, state: &NavState<f64, E, N, B>) -> Vector1<f64> {
        // Without the state, the filter takes the sonar for right.
        let scale = state.outside::<1>().map_or(0.0, |scale| scale.x);
        Vector1::new((state.position - self.beacon).si().norm() * (1.0 + scale))
    }

    fn measurement_noise(&self, _: &NavState<f64, E, N, B>) -> Matrix1<f64> {
        Matrix1::new(self.sigma * self.sigma)
    }
}

impl<const E: usize, const N: usize, const B: u32> LinearizeMeasurement<NavState<f64, E, N, B>> for SonarRange {
    fn observation_jacobian(&self, state: &NavState<f64, E, N, B>) -> Result<SMatrix<f64, 1, N>, FilterError> {
        let away = (state.position - self.beacon).si().into_owned();
        let scale = state.outside::<1>();
        let mut jacobian = SMatrix::<f64, 1, N>::zeros();
        let of_position = away.normalize() * (1.0 + scale.map_or(0.0, |scale| scale.x));
        jacobian
            .fixed_view_mut::<1, 3>(0, 0)
            .copy_from(&of_position.transpose());
        // States from outside are the last ones.
        if let (Some(_), Some(last)) = (scale, jacobian.iter_mut().last()) {
            *last = away.norm();
        }
        Ok(jacobian)
    }
}
// --8<-- [end:model]

impl<F> CustomMeasurement<F, f64> for SonarRange
where
    Self: MeasurementModel<F::State, Z = Vector1<f64>>,
    F: Filter + Update<Self, Report = GaussianReport<f64, Const<1>>> + InflateObserved<Self> + Clone,
{
    fn kind(&self) -> MeasurementKind {
        MeasurementKind::Custom(SONAR)
    }

    fn degrees_of_freedom(&self) -> u8 {
        1
    }

    fn check(&self) -> Result<(), NavError> {
        if self.distance.is_finite() {
            return Ok(());
        }
        Err(NavError::Invalid { what: "sonar range" })
    }

    fn fuse(&self, update: CustomUpdate<'_, F, f64>) -> Result<Fused, NavError> {
        update.with(self, &Vector1::new(self.distance))
    }
}

/// How a run was doing.
struct Moment {
    /// In seconds.
    time: f64,
    /// How far the position was off over the ground, in metres.
    error: f64,
    /// The standard deviation that the filter stated for it.
    stated: f64,
}

/// What a run gave.
struct Run {
    /// Once a second.
    moments: Vec<Moment>,
    /// How many of the distances the gate let in, as a part of them.
    accepted: f64,
    /// The mean NIS of the distances, which is 1 if the filter is as sure as it should be.
    nis: f64,
    /// How far off the scale error of the filter is at the end.
    scale: f64,
}

/// Runs the INS for three minutes, with a distance to one of the beacons every second. The filter is told
/// the noise of the distances and, as noise too, `scale_noise` of each distance.
fn run<F, const E: usize, const N: usize, const B: u32>(
    filter: impl Fn(&StartState) -> Result<F, NavError>,
    scale_noise: f64,
    seed: u64,
) -> Result<Run, NavError>
where
    F: InsFilter<f64, E, N, B> + Filter<State = NavState<f64, E, N, B>>,
    SonarRange: CustomMeasurement<F, f64>,
{
    let place = place()?;
    let motion = PrescribedMotion::new(place, Weave::default());
    let gnss = Some(gnss_errors());
    let mut sensors = SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, Seed::single(seed))?;
    let beacons = BEACONS.map(|[north, east, down]| {
        place.to_ecef() + place.ned_to_ecef() * Vec3::north_east_down::<length::meter>(north, east, down)
    });
    let mut beacons = beacons.into_iter().cycle();
    let mut random = ChaCha12Rng::seed_from_u64(seed);
    // The sensors use the first streams of the seed.
    random.set_stream(100);
    let mut normal = || -> f64 { StandardNormal.sample(&mut random) };
    let scale = SCALE * normal();

    let start = start_near(&sensors.truth(), Micros(0))?;
    let mut ins = Ins::with_custom(filter(&start)?, start.time, ins_config())?;
    let (mut moments, mut reports) = (Vec::new(), Vec::new());
    while let Some(event) = sensors.next().unwrap_or(None) {
        let (time, is_fix) = (event.measured_at, matches!(event.sample, SensorSample::Gnss(_)));
        if is_fix && time >= OUTAGE_FROM {
            continue;
        }
        ins.handle(&event, &mut |_report| {})?;
        if is_fix || !time.0.is_multiple_of(1_000_000) {
            continue;
        }
        let truth = sensors.truth();
        if let Some(beacon) = beacons.next() {
            let distance = (truth.position - beacon).norm().get::<length::meter>();
            let distance = distance * (1.0 + scale) + NOISE * normal();
            let range = SonarRange {
                beacon,
                distance,
                sigma: NOISE.hypot(scale_noise * distance),
            };
            ins.handle_custom(time, range, &mut |report| reports.push(report))?;
        }
        let solution = ins.solution();
        moments.push(Moment {
            time: time.as_seconds(),
            error: ground_error(&solution, &truth)?,
            stated: stated_ground_error(&solution),
        });
    }
    let count = reports.len() as f64;
    let accepted = reports
        .iter()
        .filter(|report| report.outcome == Outcome::Accepted)
        .count();
    Ok(Run {
        moments,
        accepted: accepted as f64 / count,
        nis: reports.iter().filter_map(|report| report.nis).sum::<f64>() / count,
        scale: ins.state().outside::<1>().map_or(scale, |learned| scale - learned.x),
    })
}

fn root_mean_square(numbers: impl Iterator<Item = f64>) -> f64 {
    (numbers.map(|number| number * number).sum::<f64>() / f64::from(RUNS)).sqrt()
}

fn write_row(out: &mut impl Write, name: &str, runs: &[Run]) -> ExampleResult {
    let at_the_end =
        |of: fn(&Moment) -> f64| root_mean_square(runs.iter().filter_map(|run| run.moments.last().map(of)));
    let mean = |of: fn(&Run) -> f64| runs.iter().map(of).sum::<f64>() / f64::from(RUNS);
    writeln!(
        out,
        "{name:<22}{:>8.1}{:>12.1}{:>14.0} %{:>10.1}{:>18.2} %",
        at_the_end(|moment| moment.error),
        at_the_end(|moment| moment.stated),
        100.0 * mean(|run| run.accepted),
        mean(|run| run.nis),
        100.0 * root_mean_square(runs.iter().map(|run| run.scale)),
    )?;
    Ok(())
}

fn main() -> ExampleResult {
    let runs = || 1..=u64::from(RUNS);
    let without: Vec<_> = runs()
        .map(|seed| run(without_scale, 0.0, seed))
        .collect::<Result<_, _>>()?;
    let doubted: Vec<_> = runs()
        .map(|seed| run(without_scale, SCALE, seed))
        .collect::<Result<_, _>>()?;
    let with: Vec<_> = runs()
        .map(|seed| run(with_scale, 0.0, seed))
        .collect::<Result<_, _>>()?;

    let mut out = stdout().lock();
    // --8<-- [start:layout]
    let layout = WithScale::layout().with_outside(SonarScale::STATES);
    if let Some(last) = layout.and_then(|layout| layout.states().last()) {
        writeln!(out, "state {}: {}, {}", last.index, last.block.name(), last.component)?;
    }
    // --8<-- [end:layout]
    writeln!(
        out,
        "{:<22}{:>8}{:>12}{:>16}{:>10}{:>20}",
        "after 2 minutes", "off (m)", "stated (m)", "ranges fused", "mean NIS", "scale off by"
    )?;
    write_row(&mut out, "15 states", &without)?;
    write_row(&mut out, "15, and 2 % as noise", &doubted)?;
    write_row(&mut out, "and the sonar scale", &with)?;

    if wants_figure() {
        let first = |runs: &[Run]| -> Vec<_> {
            let moments = runs.iter().take(1).flat_map(|run| &run.moments);
            moments.map(|moment| (moment.time, moment.error)).collect()
        };
        let figure = Figure::new("time (s)", "error over the ground (m)")
            .line("the scale error as noise", Color::Orange, first(&doubted))
            .line("a state for it", Color::Blue, first(&with));
        writeln!(out, "wrote {}", figure.save("own_states")?.display())?;
    }
    Ok(())
}
