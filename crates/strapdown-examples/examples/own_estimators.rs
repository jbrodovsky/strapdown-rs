//! Two estimators of one's own beside an [`Ins`]: one that wraps it, and one with a process model of its own inside it.

use std::io::{Write, stdout};

use strapdown::estimate::FilterError;
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::filter::{Filter, InflateObserved, Predict, Update, UpdateReport};
use strapdown::estimate::gaussian::Ekf;
use strapdown::estimate::model::MeasurementModel;
use strapdown::uom::si::f64::Length;
use strapdown::uom::si::{angular_velocity, length};
use strapdown::{
    Ecef, Estimator, GyroNoise, Ins, InsNoise, MeasurementReport, Micros, Motion, NavError, NavSolution, NavState15,
    Position, SensorEvent, SensorSource, Vec3,
};
use strapdown_examples::ExampleResult;
use strapdown_examples::setup::{IMU_INTERVAL, gnss_errors, imu_errors, ins_config, place, start_near};
use strapdown_physics::{PrescribedMotion, Seed, SimulatedSensors, Weave};

type State = NavState15<f64>;

// --8<-- [start:smooth]
/// Lets in what a fix changes about the position over a second, where the estimator that it wraps jumps.
struct Smooth<E> {
    wrapped: E,
    /// What is still to come: the position that this gives, minus that of the wrapped one.
    offset: Vec3<Ecef, Position>,
}

impl<E: Estimator> Estimator for Smooth<E> {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let before = self.wrapped.solution();
        let handled = self.wrapped.handle(event, report);
        let after = self.wrapped.solution();
        let elapsed = after.time.since(before.time).unwrap_or_default();
        let jump = after.position - (before.position + before.velocity * elapsed.as_time());
        self.offset = self.offset * (1.0 - elapsed.as_seconds()) - jump;
        handled
    }

    fn finish(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.wrapped.finish(report)
    }

    fn lasting_position_error(&self) -> [Length; 3] {
        self.wrapped.lasting_position_error()
    }

    fn solution(&self) -> NavSolution {
        let solution = self.wrapped.solution();
        NavSolution {
            position: solution.position + self.offset,
            ..solution
        }
    }
}
// --8<-- [end:smooth]

// --8<-- [start:filter]
/// An EKF for a gyroscope whose scale isn't exact: the faster the vehicle turns, the more noise the process has.
#[derive(Clone)]
struct NoisyInTurns(Ekf<State>);

impl Predict<InsNoise> for NoisyInTurns {
    /// Any other model that `estimate` can take would do here too, with the states of the INS.
    fn predict(&mut self, noise: &InsNoise, motion: &Motion) -> Result<(), FilterError> {
        let rate = (motion.rotation / motion.duration).norm();
        let more = 0.001 * rate.get::<angular_velocity::radian_per_second>();
        let gyro = GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(noise.gyro.si() + more);
        self.0.predict(&InsNoise { gyro, ..*noise }, motion)
    }
}
// --8<-- [end:filter]

// All else is passed on.

impl Filter for NoisyInTurns {
    type State = State;
    type Belief = <Ekf<State> as Filter>::Belief;

    fn belief(&self) -> &Self::Belief {
        self.0.belief()
    }
}

impl<H: MeasurementModel<State>> Update<H> for NoisyInTurns
where
    Ekf<State>: Update<H>,
{
    type Report = <Ekf<State> as Update<H>>::Report;

    fn update(&mut self, model: &H, measured: &H::Z) -> Result<Self::Report, FilterError> {
        self.0.update(model, measured)
    }
}

impl<H: MeasurementModel<State>> InflateObserved<H> for NoisyInTurns
where
    Ekf<State>: InflateObserved<H>,
{
    fn inflate_observed(
        &mut self,
        model: &H,
        factor: <Self::Report as UpdateReport>::Scalar,
    ) -> Result<(), FilterError> {
        self.0.inflate_observed(model, factor)
    }
}

/// How an estimator did over a minute.
struct Score {
    /// The largest jump of the position, in metres.
    jump: f64,
    /// How far it was off at the end, in metres.
    error: f64,
    /// The standard deviation that it states for its heading at the end, in degrees.
    heading: f64,
}

/// Runs the estimator that `make` makes on a vehicle that weaves northwards for a minute.
fn score<E: Estimator>(
    make: impl FnOnce(Ekf<State>) -> Result<E, NavError>,
) -> Result<Score, Box<dyn std::error::Error>> {
    let motion = PrescribedMotion::new(place()?, Weave::default());
    let (duration, seed) = (Micros(60_000_000), Seed::single(1));
    let mut sensors = SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, Some(gnss_errors()), duration, seed)?;
    let start = start_near(&sensors.truth(), Micros(0))?;
    let mut estimator = make(Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?)?;

    let mut largest: f64 = 0.0;
    while let Some(event) = sensors.next()? {
        let before = estimator.solution();
        estimator.handle(&event, &mut |_report| {})?;
        let after = estimator.solution();
        let elapsed = after.time.since(before.time).unwrap_or_default().as_time();
        let jump = (after.position - (before.position + before.velocity * elapsed)).norm();
        largest = largest.max(jump.get::<length::meter>());
    }
    let solution = estimator.solution();
    let [_, _, heading] = solution
        .attitude_covariance
        .standard_deviations::<strapdown::uom::si::angle::degree>();
    Ok(Score {
        jump: largest,
        error: (solution.position - sensors.truth().position)
            .norm()
            .get::<length::meter>(),
        heading,
    })
}

fn main() -> ExampleResult {
    // --8<-- [start:use]
    let plain = score(|filter| Ins::new(filter, Micros(0), ins_config()))?;
    let smooth = score(|filter| {
        let wrapped = Ins::new(filter, Micros(0), ins_config())?;
        let offset = Vec3::zeros();
        Ok(Smooth { wrapped, offset })
    })?;
    let noisy = score(|filter| Ins::new(NoisyInTurns(filter), Micros(0), ins_config()))?;
    // --8<-- [end:use]

    let mut out = stdout().lock();
    for (name, Score { jump, error, heading }) in [("Ins", plain), ("Smooth", smooth), ("NoisyInTurns", noisy)] {
        writeln!(
            out,
            "{name:12} jumps by up to {jump:.2} m, is {error:.2} m off at the end, and sure of its heading to {heading:.2} degrees",
        )?;
    }
    Ok(())
}
