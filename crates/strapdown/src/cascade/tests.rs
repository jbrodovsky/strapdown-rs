use std::vec::Vec;

use estimate::covariance::Dense;
use nalgebra::Vector3;
use uom::si::f64::{Acceleration, Angle, AngularVelocity, MagneticFluxDensity, Velocity};
use uom::si::{acceleration, angle, angular_velocity, length, velocity};

use super::*;
use crate::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, BlockNoise, GyroBiasWalk, GyroNoise, ImuIncrement, InsConfig, InsNoise,
    LastingGnssError, LatitudeLongitude, MagBiasWalk, NavState15, Outcome, PositionFix, StartBiases, StartSigmas,
    StartState, WindWalk,
};

const FIRST: SourceId = SourceId(7);
const STEP: Micros = Micros(10_000);

type Double = Ekf<NavState15<f64>>;
type Single = Ekf<NavState15<f32>>;
type Second<F, T> = Ins<F, T, 0, 15, KnownSolution>;

/// At rest, with these times the usual uncertainty, but with that of its biases as it is.
fn start(times: f64) -> StartState {
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    let place = Geodetic::new(below, Length::default()).unwrap();
    StartState {
        time: Micros(0),
        position: place.to_ecef(),
        velocity: Vec3::zeros(),
        attitude: place.ned_to_ecef() * Rot::level_north(),
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(times),
            velocity: Velocity::new::<velocity::meter_per_second>(0.1 * times),
            tilt: Angle::new::<angle::radian>(0.01 * times),
            heading: Angle::new::<angle::radian>(0.03 * times),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.02),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: Length::default(),
            mag_bias: MagneticFluxDensity::default(),
        },
    }
}

fn config() -> InsConfig {
    let noise = InsNoise {
        accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(1e-3),
        gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-4),
        accel_bias: AccelBiasWalk::from_si(1e-4),
        gyro_bias: GyroBiasWalk::from_si(1e-6),
        baro_bias: BaroBiasWalk::from_si(0.0),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::LIGHT_TURBULENCE,
        blocks: BlockNoise::DEFAULT,
    };
    InsConfig {
        lasting_gnss_error: LastingGnssError::NONE,
        ..InsConfig::new(noise)
    }
}

fn double(start: &StartState) -> Second<Double, f64> {
    let filter = Ekf::new(start.mean(), Dense::new(start.covariance().unwrap()).unwrap()).unwrap();
    Ins::with_custom(filter, start.time, config()).unwrap()
}

fn single(start: &StartState) -> Second<Single, f32> {
    let filter = Ekf::new(start.mean(), Dense::new(start.covariance().unwrap()).unwrap()).unwrap();
    Ins::with_custom(filter, start.time, config()).unwrap()
}

/// What `navigator` makes of a solution.
fn take(navigator: &mut impl SecondStage, solution: &KnownSolution) -> MeasurementReport {
    let mut reports = Vec::new();
    navigator
        .take_solution(Micros(0), solution, &mut |report| reports.push(report))
        .unwrap();
    assert_eq!(reports.len(), 1);
    reports[0]
}

/// The same place, `metres` further along the first Earth-fixed axis.
fn moved(solution: &KnownSolution, metres: f64) -> KnownSolution {
    KnownSolution {
        position: solution.position + Vec3::from_si(Vector3::new(metres, 0.0, 0.0)),
        ..*solution
    }
}

/// The ratios of the variances of `navigator` to those that were given.
fn ratios(navigator: &impl Estimator, given: &impl Estimator) -> Vec<f64> {
    let variances = navigator.joint_covariance().diagonal();
    variances
        .component_div(&given.joint_covariance().diagonal())
        .iter()
        .copied()
        .collect()
}

#[test]
fn a_known_solution_is_what_the_navigator_knows() {
    let navigator = double(&start(1.0));
    let known = KnownSolution::of(&navigator, FIRST).unwrap();
    assert_eq!((known.source, known.position), (FIRST, navigator.state().position));
    assert_eq!(known.attitude, navigator.state().attitude);
    let own = navigator.covariance().fixed_view::<9, 9>(0, 0).into_owned();
    assert!((own - known.covariance).amax() < 1e-12, "{own}");
}

/// Gives the same solution again and again, and returns the ratios of the variances after it.
fn after_a_hundred(mut second: impl SecondStage) -> Vec<f64> {
    let first = double(&start(1.0));
    let known = KnownSolution::of(&first, FIRST).unwrap();
    for _ in 0..100 {
        take(&mut second, &known);
    }
    ratios(&second, &first)
}

#[test]
fn a_solution_given_a_hundred_times_counts_once() {
    for ratios in [
        after_a_hundred(double(&start(10.0))),
        after_a_hundred(single(&start(10.0))),
    ] {
        // Never surer than the other is, and nearly as sure.
        assert!(ratios.iter().all(|ratio| (0.999..2.0).contains(ratio)), "{ratios:?}");
    }
}

#[test]
fn it_moves_the_filter_to_the_solution() {
    let mut second = double(&start(10.0));
    let known = moved(&KnownSolution::of(&double(&start(1.0)), FIRST).unwrap(), 5.0);
    let report = take(&mut second, &known);
    assert_eq!(report.outcome, Outcome::Accepted);
    assert_eq!(
        (report.kind, report.degrees_of_freedom),
        (MeasurementKind::Position(FIRST), 9)
    );
    let left = (known.position - second.state().position).si().norm();
    assert!(left < 0.5, "{left}");
}

#[test]
fn a_solution_that_is_no_better_changes_nothing() {
    for times in [1.0, 10.0] {
        let mut second = double(&start(1.0));
        let before = (second.state(), second.covariance());
        let known = moved(&KnownSolution::of(&double(&start(times)), FIRST).unwrap(), 1.0);
        assert_eq!(take(&mut second, &known).outcome, Outcome::Unused);
        assert_eq!((second.state(), second.covariance()), before);
    }
}

#[test]
fn a_solution_that_is_far_off_is_rejected_and_costs_no_information() {
    let mut second = double(&start(10.0));
    let before = (second.state(), second.covariance());
    let known = moved(&KnownSolution::of(&double(&start(1.0)), FIRST).unwrap(), 10_000.0);
    assert_eq!(take(&mut second, &known).outcome, Outcome::Rejected);
    assert_eq!((second.state(), second.covariance()), before);
}

#[test]
fn a_solution_that_makes_no_sense_is_refused() {
    let known = KnownSolution::of(&double(&start(1.0)), FIRST).unwrap();
    let not_finite = moved(&known, f64::NAN);
    let no_covariance = KnownSolution {
        covariance: -known.covariance,
        ..known
    };
    // The lower triangle is that of an identity, and nothing above it goes with that.
    let mut asymmetric = KnownSolution {
        covariance: SMatrix::identity(),
        ..known
    };
    asymmetric.covariance[(0, 8)] = 0.5;
    let impossible = NavError::Invalid {
        what: "covariance of a known solution",
    };
    for (known, what) in [
        (not_finite, NavError::NonFinite { what: "known solution" }),
        (no_covariance, impossible),
        (asymmetric, impossible),
    ] {
        let mut second = double(&start(10.0));
        let refused = second.take_solution(Micros(0), &known, &mut |_| panic!("no report"));
        assert_eq!(refused, Err(what));
    }
}

fn event(measured_at: Micros, sample: SensorSample) -> SensorEvent {
    SensorEvent {
        measured_at,
        available_at: measured_at,
        sample,
    }
}

/// An IMU sample in free fall, which is no motion that the tests look at.
fn imu(step: u64) -> SensorEvent {
    let increment = ImuIncrement {
        angle: Vec3::zeros(),
        velocity: Vec3::zeros(),
        interval: STEP,
    };
    event(Micros(step.saturating_mul(STEP.0)), SensorSample::Imu(increment))
}

type Pair = CascadedIns<Second<Double, f64>, Second<Double, f64>, fn(Sensor) -> Stage>;

/// A source for each of the stages.
fn stage_of(sensor: Sensor) -> Stage {
    match sensor {
        Sensor::Position(SourceId(1)) => Stage::First,
        Sensor::Position(SourceId(2)) => Stage::Second,
        Sensor::Position(SourceId(3)) => Stage::Both,
        _ => Stage::Neither,
    }
}

fn pair(interval: Micros) -> Result<Pair, NavError> {
    let (first, second) = (double(&start(1.0)), double(&start(10.0)));
    CascadedIns::new(first, second, stage_of as fn(Sensor) -> Stage, FIRST, interval)
}

#[test]
fn the_second_gets_the_solution_of_the_first_at_the_interval() {
    let mut pair = pair(Micros(50_000)).unwrap();
    let mut times = Vec::new();
    for step in 1..=20 {
        pair.handle(&imu(step), &mut |report| {
            assert_eq!(report.kind, MeasurementKind::Position(FIRST));
            times.push(report.measured_at.0);
        })
        .unwrap();
    }
    assert_eq!(times, [50_000, 100_000, 150_000, 200_000]);
    assert_eq!(pair.solution(), pair.second().solution());
    assert_eq!(pair.joint_covariance(), pair.second().joint_covariance());
    assert_eq!(pair.first().solution().time, Micros(200_000));
}

#[test]
fn a_sample_goes_to_whom_it_is_for() {
    for (source, reports) in [(1, 1), (2, 1), (3, 2), (4, 0)] {
        let mut pair = pair(Micros(1_000_000)).unwrap();
        let before = [pair.first().covariance(), pair.second().covariance()];
        let fix = PositionFix {
            source: SourceId(source),
            position: start(1.0).position,
            covariance: crate::Covariance::from_si(nalgebra::Matrix3::identity()),
            lever_arm: Vec3::zeros(),
            is_reference: true,
        };
        let mut heard = 0;
        pair.handle(&event(Micros(0), SensorSample::Position(fix)), &mut |_| heard += 1)
            .unwrap();
        assert_eq!(heard, reports);
        let after = [pair.first().covariance(), pair.second().covariance()];
        let changed = [before[0] != after[0], before[1] != after[1]];
        assert_eq!(changed, [source == 1 || source == 3, source == 2 || source == 3]);
    }
}

#[test]
fn a_cascade_without_an_interval_is_refused() {
    let what = "interval of a cascade";
    assert_eq!(pair(Micros(0)).err(), Some(NavError::Invalid { what }));
}
