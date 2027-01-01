use std::vec::Vec;

use nalgebra::{Matrix3, Matrix6};
use uom::si::f64::{Angle, Length, Pressure, Velocity};
use uom::si::pressure::pascal;
use uom::si::{angle, length, velocity};

use super::*;
use crate::{BaroSample, Geodetic, ImuIncrement, LatitudeLongitude, MeasurementKind, Outcome, PositionFix, Rot, Vec3};

const STEP: Micros = Micros(10_000);

/// A local estimator that is off by what the test says.
#[derive(Clone, Debug)]
struct Scripted {
    solution: NavSolution,
    joint: SMatrix<f64, 9, 9>,
    heard: Vec<SensorSample>,
    fails: bool,
}

impl Estimator for Scripted {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        if self.fails {
            return Err(NavError::Invalid { what: "script" });
        }
        if let SensorSample::Imu(_) = event.sample {
            self.solution.time = event.measured_at;
            return Ok(());
        }
        self.heard.push(event.sample);
        report(MeasurementReport {
            measured_at: event.measured_at,
            kind: MeasurementKind::BaroHeight,
            nis: Some(1.0),
            degrees_of_freedom: 1,
            outcome: Outcome::Accepted,
        });
        Ok(())
    }

    fn solution(&self) -> NavSolution {
        self.solution
    }

    fn joint_covariance(&self) -> SMatrix<f64, 9, 9> {
        self.joint
    }
}

fn place() -> Geodetic {
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    Geodetic::new(below, Length::default()).unwrap()
}

/// One that is `east` metres off, with this standard deviation of each of its states.
fn local(east: f64, deviation: f64) -> Scripted {
    let variance = deviation * deviation;
    let off = Vec3::north_east_down::<length::meter>(0.0, east, 0.0);
    Scripted {
        solution: NavSolution {
            time: Micros(0),
            position: place().to_ecef() + place().ned_to_ecef() * off,
            velocity: Vec3::zeros(),
            attitude: place().ned_to_ecef() * Rot::level_north(),
            accel_bias: Vec3::zeros(),
            gyro_bias: Vec3::zeros(),
            position_covariance: Covariance::from_si(Matrix3::identity() * variance),
            velocity_covariance: Covariance::from_si(Matrix3::identity() * variance),
            attitude_covariance: Covariance::from_si(Matrix3::identity() * variance),
        },
        joint: SMatrix::identity() * variance,
        heard: Vec::new(),
        fails: false,
    }
}

/// The GNSS receiver is for the first estimator, a source for the one with its number, and the barometer for all.
fn heard_by(sensor: Sensor) -> HeardBy {
    match sensor {
        Sensor::Gnss => HeardBy::Local(0),
        Sensor::Position(source) => HeardBy::Local(usize::from(source.0)),
        Sensor::Baro => HeardBy::All,
        _ => HeardBy::Nobody,
    }
}

type Trio = FederatedIns<Scripted, fn(Sensor) -> HeardBy, 3>;

fn trio(locals: [Scripted; 3]) -> Trio {
    FederatedIns::new(locals, heard_by as fn(Sensor) -> HeardBy, FederationConfig::default()).unwrap()
}

fn at(measured_at: Micros, sample: SensorSample) -> SensorEvent {
    SensorEvent {
        measured_at,
        available_at: measured_at,
        sample,
    }
}

fn rest(end: Micros) -> SensorEvent {
    let increment = ImuIncrement {
        angle: Vec3::zeros(),
        velocity: Vec3::zeros(),
        interval: STEP,
    };
    at(end, SensorSample::Imu(increment))
}

fn position_from(source: u8) -> SensorSample {
    SensorSample::Position(PositionFix {
        source: SourceId(source),
        position: place().to_ecef(),
        covariance: Covariance::from_si(Matrix3::identity()),
        lever_arm: Vec3::zeros(),
        is_reference: true,
    })
}

/// Runs through these seconds.
fn run<const LOCALS: usize>(
    ins: &mut FederatedIns<Scripted, fn(Sensor) -> HeardBy, LOCALS>,
    seconds: core::ops::Range<u64>,
) {
    let micros = |second: u64| second.saturating_mul(1_000_000);
    for start in (micros(seconds.start)..micros(seconds.end)).step_by(10_000) {
        ins.handle(&rest(Micros(start.saturating_add(STEP.0))), &mut |_| {})
            .unwrap();
    }
}

/// How far east of the place a solution is, in metres.
fn east(solution: &NavSolution) -> f64 {
    let off = place().ned_to_ecef().inverse() * (solution.position - place().to_ecef());
    off.get::<length::meter>().y
}

#[test]
fn the_shared_solution_weighs_each_estimator_by_its_information() {
    let ins = trio([local(0.0, 1.0), local(1.0, 1.0), local(4.0, 2.0)]);
    let solution = ins.solution();
    // The informations are 1, 1 and 1/4.
    assert!((east(&solution) - 2.0 / 2.25).abs() < 1e-6, "{}", east(&solution));
    let [_, deviation, _] = solution.position_covariance.standard_deviations::<length::meter>();
    assert!((deviation - 1.0 / 2.25_f64.sqrt()).abs() < 1e-9);
}

#[test]
fn what_shows_the_position_also_corrects_a_velocity_that_goes_with_it() {
    let sure = local(1.0, 1.0);
    let mut unsure = local(0.0, 1.0);
    // Its error of the velocity is half of that of the position, with little of its own.
    let mut joint = Matrix6::identity() * 100.0;
    joint
        .fixed_view_mut::<3, 3>(3, 3)
        .copy_from(&(Matrix3::identity() * 25.01));
    joint
        .fixed_view_mut::<3, 3>(0, 3)
        .copy_from(&(Matrix3::identity() * 50.0));
    joint
        .fixed_view_mut::<3, 3>(3, 0)
        .copy_from(&(Matrix3::identity() * 50.0));
    unsure.joint.fixed_view_mut::<6, 6>(0, 0).copy_from(&joint);
    let mut only_position = sure;
    only_position.joint.fixed_view_mut::<3, 3>(3, 3).fill_diagonal(1e6);
    let locals = [unsure, only_position];
    let ins = FederatedIns::new(locals, |_| HeardBy::Nobody, FederationConfig::default()).unwrap();
    let along_ned = place().ned_to_ecef().inverse() * ins.solution().velocity;
    let velocity = along_ned.get::<velocity::meter_per_second>().y;
    assert!((velocity - 0.5).abs() < 0.01, "{velocity}");
}

#[test]
fn a_turn_between_two_estimators_is_shared_as_well() {
    let mut turned = local(0.0, 0.1);
    let turn = Rot::<Ned, Ned>::from_raw(UnitQuaternion::from_scaled_axis(Vector3::new(0.0, 0.0, 0.02)));
    turned.solution.attitude = place().ned_to_ecef() * turn * Rot::level_north();
    turned.solution.gyro_bias = Vec3::from_si(Vector3::new(2e-3, 0.0, 0.0));
    let config = FederationConfig::default();
    let ins = FederatedIns::new([local(0.0, 0.1), turned], |_| HeardBy::Nobody, config).unwrap();
    let solution = ins.solution();
    let heading = (place().ned_to_ecef().inverse() * solution.attitude)
        .roll_pitch_heading()
        .heading;
    assert!((heading.value - 0.01).abs() < 1e-9, "{heading:?}");
    assert!((solution.gyro_bias.si().x - 1e-3).abs() < 1e-12);
}

#[test]
fn each_sensor_reaches_the_estimator_that_it_is_for() {
    let mut ins = trio([local(0.0, 1.0), local(0.0, 1.0), local(0.0, 1.0)]);
    let mut reports = 0;
    ins.handle(&at(Micros(0), position_from(2)), &mut |_| reports += 1)
        .unwrap();
    assert_eq!(reports, 1);
    let heard = |index| ins.estimator(index).unwrap().heard.clone();
    assert_eq!(heard(0), []);
    assert_eq!(heard(1), []);
    assert_eq!(heard(2), [position_from(2)]);
}

#[test]
fn a_sample_for_an_estimator_that_is_not_there_is_an_error() {
    let mut ins = trio([local(0.0, 1.0), local(0.0, 1.0), local(0.0, 1.0)]);
    let outcome = ins.handle(&at(Micros(0), position_from(3)), &mut |_| {});
    assert!(matches!(outcome, Err(NavError::Invalid { .. })));
}

#[test]
fn a_sensor_for_all_counts_a_third_in_each_of_three() {
    let mut ins = trio([local(0.0, 1.0), local(0.0, 1.0), local(0.0, 1.0)]);
    let sample = BaroSample {
        pressure: Pressure::new::<pascal>(101_325.0),
        sigma: Pressure::new::<pascal>(10.0),
    };
    ins.handle(&at(Micros(0), SensorSample::Baro(sample)), &mut |_| {})
        .unwrap();
    for index in 0..3 {
        let [SensorSample::Baro(heard)] = ins.estimator(index).unwrap().heard[..] else {
            panic!("estimator {index} has heard something else");
        };
        assert_eq!(heard.pressure, sample.pressure);
        assert!((heard.sigma.value.powi(2) - 300.0).abs() < 1e-9);
    }
}

#[test]
fn one_that_disagrees_is_left_out_and_believed_again_after_a_while() {
    let mut ins = trio([local(0.0, 1.0), local(30.0, 1.0), local(0.0, 1.0)]);
    assert!(ins.takes_part(1));
    run(&mut ins, 0..1);
    assert_eq!([0, 1, 2].map(|index| ins.takes_part(index)), [true, false, true]);
    assert!(east(&ins.solution()).abs() < 1e-6);
    assert!(!ins.is_split());
    let since_the_first_comparison = [None, Some(Micros(1_000_000)), None];
    assert_eq!(
        [0, 1, 2].map(|index| ins.left_out_since(index)),
        since_the_first_comparison
    );
    // It comes back to the others, and has to stay there.
    ins.locals[1].estimator.solution.position = place().to_ecef();
    run(&mut ins, 1..10);
    assert!(!ins.takes_part(1));
    assert_eq!(
        [0, 1, 2].map(|index| ins.left_out_since(index)),
        since_the_first_comparison
    );
    run(&mut ins, 10..12);
    assert!(ins.takes_part(1));
    assert_eq!(ins.left_out_since(1), None);
}

#[test]
fn two_that_contradict_each_other_state_how_far_apart_they_are() {
    let locals = [local(0.0, 1.0), local(20.0, 1.0)];
    let mut ins = FederatedIns::new(locals, heard_by as fn(Sensor) -> HeardBy, FederationConfig::default()).unwrap();
    run(&mut ins, 0..1);
    assert!(ins.is_split());
    assert!(ins.takes_part(0) && ins.takes_part(1));
    let solution = ins.solution();
    let [_, deviation, _] = solution.position_covariance.standard_deviations::<length::meter>();
    assert!((east(&solution) - 10.0).abs() < 1e-6);
    assert!((deviation - 100.5_f64.sqrt()).abs() < 1e-6, "{deviation}");
}

#[test]
fn one_whose_filter_fails_is_left_out_and_the_others_go_on() {
    let mut ins = trio([local(0.0, 1.0), local(5.0, 1.0), local(0.0, 1.0)]);
    ins.locals[1].estimator.fails = true;
    ins.handle(&rest(STEP), &mut |_| {}).unwrap();
    assert!(!ins.takes_part(1));
    assert_eq!(
        [0, 1, 2].map(|local| ins.left_out_since(local)),
        [None, Some(STEP), None]
    );
    assert!(east(&ins.solution()).abs() < 1e-6);
    assert_eq!(ins.solution().time, STEP);
    for local in &mut ins.locals {
        local.estimator.fails = true;
    }
    assert!(ins.handle(&rest(Micros(20_000)), &mut |_| {}).is_err());
}

/// The one that was wrong and the one whose filter fails have finite solutions, and neither is to be believed.
#[test]
fn there_is_no_solution_once_the_last_one_that_takes_part_fails() {
    let mut ins = trio([local(0.0, 1.0), local(30.0, 1.0), local(0.0, 1.0)]);
    run(&mut ins, 0..1);
    ins.locals[2].estimator.fails = true;
    run(&mut ins, 1..2);
    assert_eq!([0, 1, 2].map(|index| ins.takes_part(index)), [true, false, false]);
    assert!(east(&ins.solution()).abs() < 1e-6);
    // The last one fails, and the one that is 30 m off goes on.
    ins.locals[0].estimator.fails = true;
    run(&mut ins, 2..3);
    assert_eq!([0, 1, 2].map(|index| ins.takes_part(index)), [false; 3]);
    assert!(ins.solution().position.si().iter().all(|number| number.is_nan()));
    assert!(ins.joint_covariance().iter().all(|number| number.is_nan()));
    // The one that is wrong doesn't come back alone, nor do two that disagree.
    run(&mut ins, 3..20);
    assert!(!ins.takes_part(1));
    ins.locals[0].estimator.fails = false;
    run(&mut ins, 20..40);
    assert!(ins.is_nobody_left());
    // The other two agree with each other.
    ins.locals[2].estimator.fails = false;
    run(&mut ins, 40..48);
    assert!(ins.is_nobody_left());
    run(&mut ins, 48..52);
    assert_eq!([0, 1, 2].map(|index| ins.takes_part(index)), [true, false, true]);
    assert!(east(&ins.solution()).abs() < 1e-6);
}

#[test]
fn one_without_a_finite_solution_takes_no_part() {
    let mut lost = local(0.0, 1.0);
    lost.solution.position = Vec3::from_si(Vector3::repeat(f64::NAN));
    let ins = trio([lost, local(1.0, 1.0), local(1.0, 1.0)]);
    assert!((east(&ins.solution()) - 1.0).abs() < 1e-6);
}

#[test]
fn estimates_that_are_as_good_as_they_say_are_left_out_as_rarely_as_configured() {
    use rand_chacha::ChaCha8Rng;
    use rand_chacha::rand_core::{Rng, SeedableRng};
    let mut random = ChaCha8Rng::seed_from_u64(7);
    let mut uniform = move || (f64::from(random.next_u32()) + 0.5) / 4_294_967_296.0;
    let mut normal = move || libm::sqrt(-2.0 * libm::log(uniform())) * libm::cos(core::f64::consts::TAU * uniform());
    let config = FederationConfig {
        false_alarm_rate: 0.05,
        ..FederationConfig::default()
    };
    let mut alarms = 0;
    for _ in 0..2_000 {
        let locals = [(); 3].map(|()| {
            let mut one = local(0.0, 1e-3);
            let mut draw = || Vector3::new(normal(), normal(), normal()) * 1e-3;
            let to_ecef = place().ned_to_ecef();
            one.solution.position = one.solution.position + to_ecef * Vec3::from_si(draw());
            one.solution.velocity = to_ecef * Vec3::from_si(draw());
            let turn = Rot::<Ned, Ned>::from_raw(UnitQuaternion::from_scaled_axis(draw()));
            one.solution.attitude = to_ecef * turn * Rot::level_north();
            one
        });
        let mut ins = FederatedIns::new(locals, |_| HeardBy::Nobody, config).unwrap();
        ins.handle(&rest(config.check_interval), &mut |_| {}).unwrap();
        let left_out = (0..3).any(|index| !ins.takes_part(index));
        alarms += u32::from(left_out || ins.is_split());
    }
    // 100 are expected, with a deviation of 10.
    assert!((60..140).contains(&alarms), "{alarms}");
}

#[test]
fn settings_that_make_no_sense_are_refused() {
    let new = |config| FederatedIns::new([local(0.0, 1.0), local(0.0, 1.0)], |_| HeardBy::Nobody, config).map(|_| ());
    let good = FederationConfig::default();
    assert_eq!(new(good), Ok(()));
    assert!(
        new(FederationConfig {
            false_alarm_rate: 0.0,
            ..good
        })
        .is_err()
    );
    assert!(
        new(FederationConfig {
            check_interval: Micros(0),
            ..good
        })
        .is_err()
    );
    let none: [Scripted; 0] = [];
    assert!(FederatedIns::new(none, |_| HeardBy::Nobody, good).is_err());
}

#[test]
fn what_all_know_is_told_to_each_as_less() {
    let sigmas = crate::StartSigmas {
        position: Length::new::<length::meter>(1.0),
        velocity: Velocity::new::<velocity::meter_per_second>(0.1),
        tilt: Angle::new::<angle::degree>(0.5),
        heading: Angle::new::<angle::degree>(1.0),
        accel_bias: uom::si::f64::Acceleration::default(),
        gyro_bias: uom::si::f64::AngularVelocity::default(),
        baro_bias: Length::default(),
        mag_bias: uom::si::f64::MagneticFluxDensity::default(),
    };
    let shared = sigmas.shared_among(4);
    assert_eq!(shared.position, sigmas.position * 2.0);
    assert_eq!(shared.heading, sigmas.heading * 2.0);
}
