//! An INS that takes in the solution of another one: as a [`KnownSolution`], and naively as a fix.

#![cfg(test)]

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{SVector, Vector3};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, CascadedIns, Estimator, Geodetic, GyroBiasWalk, Ins, InsConfig, InsNoise,
    KnownSolution, LastingGnssError, LatitudeLongitude, MagBiasWalk, Micros, NavState15, PositionFix, SensorEvent,
    SensorSample, SensorSource, SourceId, Stage, StartBiases, StartSigmas, StartState, Vec3, VelocityFix, WindWalk,
};
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Weave};

type Nav = Ins<Ekf<NavState15<f64>>, f64, 0, 15>;
type Second = Ins<Ekf<NavState15<f64>>, f64, 0, 15, KnownSolution>;

const DURATION: Micros = Micros(120_000_000);
const RUNS: u64 = 8;
/// How often the second navigator gets the solution of the first.
const INTERVAL: Micros = Micros(1_000_000);
/// The first navigator, as a source of the second.
const FIRST: SourceId = SourceId(9);

fn sigmas() -> StartSigmas {
    StartSigmas {
        position: Length::new::<length::meter>(1.0),
        velocity: Velocity::new::<velocity::meter_per_second>(0.1),
        tilt: Angle::new::<angle::degree>(0.5),
        heading: Angle::new::<angle::degree>(1.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        baro_bias: Length::default(),
        mag_bias: MagneticFluxDensity::default(),
    }
}

fn imu_errors() -> ImuErrors {
    ImuErrors {
        accel_turn_on: sigmas().accel_bias,
        gyro_turn_on: sigmas().gyro_bias,
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        ..ImuErrors::bmi088().with_vibration(5.0)
    }
}

/// The sensors of a weave. Two with other seeds have other noise.
fn sensors(seed: u64) -> SimulatedSensors<Weave> {
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    let place = Geodetic::new(below, Length::new::<length::meter>(100.0)).unwrap();
    let motion = PrescribedMotion::new(place, Weave::default());
    let gnss = GnssErrors {
        sky: None,
        position_ned: [1.0; 3].map(Length::new::<length::meter>),
        velocity_ned: [0.1; 3].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(200_000),
        first_at: Micros(200_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    };
    SimulatedSensors::new(
        motion,
        imu_errors(),
        Micros(10_000),
        Some(gnss),
        DURATION,
        Seed::single(seed),
    )
    .unwrap()
}

fn config() -> InsConfig {
    let imu = imu_errors();
    InsConfig {
        lasting_gnss_error: LastingGnssError::NONE,
        ..InsConfig::new(InsNoise {
            accel: imu.accel_noise,
            gyro: imu.gyro_noise,
            accel_bias: imu.accel_bias_walk,
            gyro_bias: imu.gyro_bias_walk,
            baro_bias: BaroBiasWalk::from_si(0.0),
            mag_bias: MagBiasWalk::from_si(0.0),
            wind: WindWalk::LIGHT_TURBULENCE,
            blocks: strapdown::BlockNoise::DEFAULT,
        })
    }
}
fn ins(truth: &NavState15<f64>) -> Nav {
    let start = StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: sigmas(),
    };
    let filter = Ekf::new(start.mean(), Dense::new(start.covariance().unwrap()).unwrap()).unwrap();
    Ins::new(filter, start.time, config()).unwrap()
}

/// What an estimator showed on a flight.
#[derive(Clone, Copy, Debug, Default)]
struct Score {
    /// The mean normalised squared error of the position, velocity and attitude, for each second.
    nees: f64,
    /// The mean square of the position error.
    square: f64,
    /// The mean variance of the position that it stated.
    stated: f64,
}

impl Score {
    fn note(&mut self, estimator: &impl Estimator, truth: &NavState15<f64>) {
        let solution = estimator.solution();
        let to_ned = Geodetic::from_ecef(&truth.position).unwrap().ned_to_ecef().inverse();
        let position = to_ned * (solution.position - truth.position);
        let velocity = to_ned * (solution.velocity - truth.velocity);
        let turn = solution.attitude.raw() * truth.attitude.raw().inverse();
        let turn: Vector3<f64> = to_ned.raw() * turn.scaled_axis();
        let mut error = SVector::<f64, 9>::zeros();
        error.fixed_rows_mut::<3>(0).copy_from(position.si());
        error.fixed_rows_mut::<3>(3).copy_from(velocity.si());
        error.fixed_rows_mut::<3>(6).copy_from(&turn);
        let information = estimator.joint_covariance().cholesky().unwrap();
        let seconds = DURATION.as_seconds();
        self.nees += error.dot(&information.solve(&error)) / seconds;
        self.square += position.si().norm_squared() / seconds;
        self.stated += solution.position_covariance.si().trace() / seconds;
    }
}

/// The INS without anything but an IMU, that can take in a solution.
fn second(truth: &NavState15<f64>) -> Second {
    let nav = ins(truth);
    let filter = Ekf::new(nav.state(), Dense::new(nav.covariance()).unwrap()).unwrap();
    Ins::with_custom(filter, Micros(0), config()).unwrap()
}

/// The solution of `navigator` as another navigator might send it: a position and a velocity from outside.
fn as_fixes(navigator: &Nav) -> [SensorSample; 2] {
    let solution = navigator.solution();
    let place = Geodetic::from_ecef(&solution.position).unwrap();
    let position = PositionFix {
        source: FIRST,
        position: solution.position,
        covariance: solution.position_covariance,
        lever_arm: Vec3::zeros(),
        is_reference: true,
    };
    let velocity = VelocityFix {
        source: FIRST,
        velocity: place.ned_to_ecef().inverse() * solution.velocity,
        covariance: solution.velocity_covariance,
        lever_arm: Vec3::zeros(),
    };
    [SensorSample::Position(position), SensorSample::Velocity(velocity)]
}

#[derive(Clone, Copy, Debug, Default)]
struct Flight {
    first: Score,
    naive: Score,
    cascade: Score,
}

/// Flies with a GNSS receiver for the navigators of this stage.
fn fly(seed: u64, gnss: Stage) -> Flight {
    let mut sensors = sensors(seed);
    let truth = sensors.truth();
    let (mut first, mut naive) = (ins(&truth), ins(&truth));
    let mut cascade = CascadedIns::new(ins(&truth), second(&truth), |_| gnss, FIRST, INTERVAL).unwrap();
    let mut flight = Flight::default();
    while let Some(event) = sensors.next().unwrap() {
        let is_imu = matches!(event.sample, SensorSample::Imu(_));
        first.handle(&event, &mut |_| {}).unwrap();
        cascade.handle(&event, &mut |_| {}).unwrap();
        if is_imu || gnss == Stage::Both {
            naive.handle(&event, &mut |_| {}).unwrap();
        }
        if !is_imu || !event.measured_at.0.is_multiple_of(INTERVAL.0) {
            continue;
        }
        for sample in as_fixes(&first) {
            naive.handle(&SensorEvent { sample, ..event }, &mut |_| {}).unwrap();
        }
        let truth = sensors.truth();
        flight.first.note(&first, &truth);
        flight.naive.note(&naive, &truth);
        flight.cascade.note(&cascade, &truth);
    }
    flight
}

/// The means over a number of flights: of the first navigator, the naive cascade, and the other one.
fn mean(gnss: Stage) -> Flight {
    let flights: Vec<Flight> = (1..=RUNS).map(|seed| fly(seed, gnss)).collect();
    let over = |of: fn(&Flight) -> Score| {
        let mean = |number: fn(&Score) -> f64| {
            flights.iter().map(|flight| number(&of(flight))).sum::<f64>() / flights.len() as f64
        };
        Score {
            nees: mean(|score| score.nees),
            square: mean(|score| score.square),
            stated: mean(|score| score.stated),
        }
    };
    Flight {
        first: over(|flight| flight.first),
        naive: over(|flight| flight.naive),
        cascade: over(|flight| flight.cascade),
    }
}

#[test]
fn a_solution_given_again_and_again_makes_the_second_navigator_no_surer_than_it_is() {
    let flights = mean(Stage::First);
    // Of nine states.
    assert!(flights.cascade.nees < 9.0, "{flights:?}");
    assert!(flights.naive.nees > 20.0, "{flights:?}");
    // It can't know more than the first does, and says so.
    assert!(flights.cascade.stated > flights.first.stated, "{flights:?}");
    assert!(flights.cascade.stated < 2.0 * flights.first.stated, "{flights:?}");
    assert!(flights.cascade.square < 1.1 * flights.first.square, "{flights:?}");
}

#[test]
fn a_receiver_that_both_navigators_have_counts_once() {
    let flights = mean(Stage::Both);
    assert!(flights.cascade.nees < 10.0, "{flights:?}");
    assert!(flights.naive.nees > 20.0, "{flights:?}");
    assert!(flights.cascade.stated > 0.95 * flights.first.stated, "{flights:?}");
}
