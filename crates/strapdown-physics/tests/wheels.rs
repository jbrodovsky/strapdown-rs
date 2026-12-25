//! Wheels that slip and are measured badly, encoders that count ticks, and whether the navigator knows how far that
//! leads it off.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::f64::consts::PI;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, time, velocity};
use strapdown::{
    DifferentialDrive, EncoderConfig, Estimator, Geodetic, LatitudeLongitude, Micros, NavError, OdometrySample,
    PlanarConfig, PlanarNavigator, PlanarPose, PlanarStart, Plant, SensorEvent, SensorSample, SensorSource, SourceId,
    TangentPlane, WheelRates, WheelTicks,
};
use strapdown_physics::{
    DifferentialRover, ImuErrors, RoverConfig, RoverEncoders, Seed, SensorErrors, SensorSuite, SimulatedPlant,
    WheelSlip,
};

const TICK: usize = 20_000;

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn speed(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

fn turning(number: f64) -> AngularVelocity {
    AngularVelocity::new::<angular_velocity::radian_per_second>(number)
}

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn plane() -> TangentPlane {
    let place = LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    };
    TangentPlane::new(Geodetic::new(place, meters(100.0)).unwrap())
}

/// What the robot takes for its wheels.
fn stated() -> DifferentialDrive {
    DifferentialDrive::new(meters(0.033), meters(0.16)).unwrap()
}

/// Encoders of 4096 ticks that are read 50 times a second.
fn encoders() -> RoverEncoders {
    RoverEncoders {
        config: EncoderConfig {
            source: SourceId(1),
            drive: stated(),
            ticks_per_turn: 4096,
            slip: Length::new::<length::millimeter>(5.0),
            turn: degrees(3.0),
            sideways: speed(0.01),
        },
        interval: Micros(20_000),
        first_at: Micros(0),
    }
}

/// A robot with these true wheels and with encoders, if it has any.
fn rover(drive: DifferentialDrive, encoders: Option<RoverEncoders>, has_imu: bool, seed: u64) -> DifferentialRover {
    let config = RoverConfig::new(plane(), drive);
    let config = RoverConfig {
        imu_interval: config.imu_interval.filter(|_| has_imu),
        encoders,
        ..config
    };
    let errors = SensorErrors::new(ImuErrors {
        accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.2),
        gyro_turn_on: AngularVelocity::new::<angular_velocity::degree_per_second>(0.7),
        ..ImuErrors::bmi088()
    });
    let sensors = SensorSuite::new(errors, Seed::single(seed)).unwrap();
    DifferentialRover::new(config, sensors, Micros(0), PlanarPose::default()).unwrap()
}

fn slip() -> WheelSlip {
    WheelSlip {
        deviation: 0.01,
        time_constant: Time::new::<time::second>(0.3),
    }
}

fn ticks(seconds: u64) -> impl Iterator<Item = Micros> {
    (0..=seconds.saturating_mul(1_000_000))
        .step_by(TICK)
        .skip(1)
        .map(Micros)
}

fn events(rover: &mut DifferentialRover) -> Vec<SensorEvent> {
    std::iter::from_fn(|| rover.next().unwrap()).collect()
}

/// Drives with `rates` for `seconds`. Gives the odometry, with the time of each sample.
fn drive(rover: &mut DifferentialRover, rates: WheelRates, seconds: u64) -> Vec<(Micros, OdometrySample)> {
    rover.command(&rates).unwrap();
    let from = rover.time();
    let mut samples = Vec::new();
    for now in ticks(seconds) {
        rover.advance(Micros(from.0.saturating_add(now.0))).unwrap();
        for event in events(rover) {
            assert_eq!(event.available_at, rover.time());
            if let SensorSample::Odometry(sample) = event.sample {
                samples.push((event.measured_at, sample));
            }
        }
    }
    samples
}

/// How far the odometry says that the robot went, and by how much it turned.
fn way(samples: &[(Micros, OdometrySample)]) -> (f64, f64) {
    let sum = |value: fn(&OdometrySample) -> f64| samples.iter().map(|(_, sample)| value(sample) * 0.02).sum();
    (
        sum(|sample| sample.forward.unwrap().value.value),
        sum(|sample| sample.turn_rate.unwrap().value.value),
    )
}

#[test]
fn encoders_count_what_the_wheels_turn() {
    let mut rover = rover(stated(), Some(encoders()), false, 1);
    assert_eq!(rover.wheel_ticks(), Some(WheelTicks::default()));
    let rates = WheelRates {
        left: turning(2.0 * PI),
        right: turning(-PI),
    };
    let samples = drive(&mut rover, rates, 5);
    // The wheels lag by 0.1 s, so they have turned for 4.9 s.
    let ticks = rover.wheel_ticks().unwrap();
    assert!((f64::from(ticks.left) - 4.9 * 4096.0).abs() < 1.5, "{ticks:?}");
    assert!((f64::from(ticks.right) + 4.9 * 2048.0).abs() < 1.5, "{ticks:?}");
    // The first reading only says where the counters are.
    assert_eq!(samples.len(), 250);
    assert_eq!(samples[0].0, Micros(20_000));
    // No tick is lost, however often the counters are read.
    let (gone, turned) = way(&samples);
    let tick = 2.0 * PI * 0.033 / 4096.0;
    assert!((gone - f64::from(ticks.left + ticks.right) / 2.0 * tick).abs() < 1e-9);
    assert!((turned - f64::from(ticks.left - ticks.right) * tick / 0.16).abs() < 1e-9);
}

#[test]
fn coarse_encoders_are_as_noisy_as_they_say() {
    let coarse = |mut encoders: RoverEncoders| {
        encoders.config.ticks_per_turn = 360;
        encoders.config.slip = Length::default();
        encoders.config.turn = Angle::default();
        encoders
    };
    let mut rover = rover(stated(), Some(coarse(encoders())), false, 1);
    // Not in step with the readings, and another rate for each wheel.
    let samples = drive(&mut rover, stated().wheel_rates(speed(0.237), turning(0.71)), 100);
    let samples = &samples[100..];
    let count = samples.len() as f64;
    let mean =
        |square: &dyn Fn(&OdometrySample) -> f64| samples.iter().map(|(_, sample)| square(sample)).sum::<f64>() / count;
    let forward = mean(&|sample| {
        let reading = sample.forward.unwrap();
        ((reading.value - speed(0.237)) / reading.sigma).value.powi(2)
    });
    let turn = mean(&|sample| {
        let reading = sample.turn_rate.unwrap();
        ((reading.value - turning(0.71)) / reading.sigma).value.powi(2)
    });
    assert!(
        (forward - 1.0).abs() < 0.1 && (turn - 1.0).abs() < 0.1,
        "{forward}, {turn}"
    );
}

#[test]
fn wheels_that_were_measured_badly_drift_as_real_ones_do() {
    // The wheels are 2% smaller than the robot thinks, so it goes less far than it thinks.
    let small = DifferentialDrive::new(meters(0.033 / 1.02), meters(0.16)).unwrap();
    let mut rover_ahead = rover(small, Some(encoders()), false, 1);
    let (gone, _) = way(&drive(
        &mut rover_ahead,
        stated().wheel_rates(speed(0.2), turning(0.0)),
        20,
    ));
    assert!((gone / rover_ahead.pose().north.value - 1.02).abs() < 1e-3);
    // They are 5% further apart, so it turns less than it thinks, and goes as far.
    let wide = DifferentialDrive::new(meters(0.033), meters(0.16 * 1.05)).unwrap();
    let mut rover = rover(wide, Some(encoders()), false, 1);
    let (_, turned) = way(&drive(&mut rover, stated().wheel_rates(speed(0.2), turning(1.0)), 20));
    assert!((turned / rover.pose().heading.value - 1.05).abs() < 1e-3);
}

#[test]
fn a_wheel_that_spins_says_that_the_robot_moves() {
    let mut rover = rover(stated(), Some(encoders()), false, 1);
    let ahead = stated().wheel_rates(speed(0.2), turning(0.0));
    drive(&mut rover, ahead, 2);
    let before = rover.pose();
    rover.set_slip(1.0, 1.0).unwrap();
    let (gone, _) = way(&drive(&mut rover, ahead, 5));
    // It comes to a stop with the time constant of the wheels.
    let north = (rover.pose().north - before.north).value;
    assert!(
        (gone - 1.0).abs() < 1e-3 && (north - 0.02).abs() < 1e-3,
        "{gone}, {north}"
    );
    assert!(rover.true_state().velocity.norm() < speed(1e-6));
    // One wheel that spins turns the robot, and its encoders don't see it.
    rover.set_slip(1.0, 0.0).unwrap();
    let (_, turned) = way(&drive(&mut rover, ahead, 1));
    assert!(turned.abs() < 1e-3 && rover.pose().heading < degrees(-50.0));
}

#[test]
fn slip_below_zero_goes_farther_and_above_one_the_other_way() {
    let ahead = stated().wheel_rates(speed(0.2), turning(0.0));
    for (slip, expected) in [(-1.0, 2.0), (2.0, -1.0)] {
        let mut rover = rover(stated(), None, false, 1);
        rover.set_slip(slip, slip).unwrap();
        drive(&mut rover, ahead, 2);
        let before = rover.pose();
        drive(&mut rover, ahead, 5);
        let north = (rover.pose().north - before.north).value;
        assert!((north - expected).abs() < 1e-3, "{slip}: {north}");
    }
}

#[test]
fn slip_has_its_size_and_repeats_with_its_seed() {
    let run = |seed: u64| {
        let mut rover = rover(stated(), None, false, 1)
            .with_slip(slip(), Seed::single(seed))
            .unwrap();
        let rates = stated().wheel_rates(speed(0.3), turning(0.0));
        let mut squares = Vec::new();
        for now in ticks(400).skip(50) {
            rover.command(&rates).unwrap();
            rover.advance(now).unwrap();
            // The mean of two wheels.
            let share = (rover.true_state().velocity.norm() / speed(0.3)).value - 1.0;
            squares.push(share * share * 2.0);
        }
        (
            rover.pose(),
            (squares.iter().sum::<f64>() / squares.len() as f64).sqrt(),
        )
    };
    let (pose, deviation) = run(5);
    assert!((deviation - 0.01).abs() < 0.001, "{deviation}");
    assert_eq!(pose, run(5).0);
    assert_ne!(pose, run(6).0);
}

#[test]
fn unusable_wheels_are_refused() {
    let error = |change: fn(&mut RoverConfig, &mut RoverEncoders)| {
        let (mut config, mut encoders) = (RoverConfig::new(plane(), stated()), encoders());
        change(&mut config, &mut encoders);
        config.encoders = Some(encoders);
        let sensors = SensorSuite::new(SensorErrors::new(ImuErrors::perfect()), Seed::single(1)).unwrap();
        DifferentialRover::new(config, sensors, Micros(0), PlanarPose::default()).err()
    };
    assert_eq!(error(|_, _| {}), None);
    assert!(is_invalid(error(|_, encoders| encoders.interval = Micros(0))));
    assert!(is_invalid(error(|_, encoders| encoders.config.ticks_per_turn = 0)));
    assert!(is_not_finite(error(|_, encoders| encoders.config.slip *= f64::NAN)));
    assert!(is_invalid(error(|config, _| config.wheel_lag *= 0.0)));
    assert!(is_not_finite(error(|config, _| config.wheel_lag *= f64::NAN)));
    assert!(is_not_finite(error(|config, _| config.fastest_wheel *= f64::INFINITY)));
}

#[test]
fn unusable_slip_is_refused() {
    let error = |change: fn(&mut WheelSlip)| {
        let mut slip = slip();
        change(&mut slip);
        rover(stated(), None, false, 1).with_slip(slip, Seed::single(1)).err()
    };
    assert_eq!(error(|_| {}), None);
    assert!(is_invalid(error(|slip| slip.deviation = -0.1)));
    assert!(is_not_finite(error(|slip| slip.deviation = f64::NAN)));
    assert!(is_invalid(error(|slip| slip.time_constant *= 0.0)));
    assert!(is_invalid(error(|slip| slip.time_constant *= -1.0)));
    assert!(is_not_finite(error(|slip| slip.time_constant *= f64::INFINITY)));
    let mut robot = rover(stated(), None, false, 1);
    assert!(is_not_finite(robot.set_slip(f64::NAN, 0.0).err()));
}

const fn is_invalid(error: Option<NavError>) -> bool {
    matches!(error, Some(NavError::Invalid { .. }))
}

const fn is_not_finite(error: Option<NavError>) -> bool {
    matches!(error, Some(NavError::NonFinite { .. }))
}

// The navigator.

const RUNS: u64 = 60;

/// How a robot is driven: the speed and the turn rate at a time in seconds, which differ from run to run.
type Course = fn(f64) -> (f64, f64);

/// A new speed and turn rate every two seconds, which look random.
fn mixed(seconds: f64) -> (f64, f64) {
    let part = (seconds / 2.0).floor();
    (0.2_f64.mul_add((part * 2.4).sin(), 0.25), 1.2 * (part * 1.7).sin())
}

/// The same turns, on the spot.
fn on_the_spot(seconds: f64) -> (f64, f64) {
    (0.0, mixed(seconds).1)
}

/// Drives `RUNS` robots for a minute whose wheels slip and differ from what the robot thinks: by 0.5% in their size and by 1%
/// in their distance. Gives the mean squared error at the end over its variance, of the position on each axis and of the heading, and the
/// root of the mean squared errors, in metres and radians.
fn score(course: Course, has_imu: bool) -> [f64; 4] {
    let mut sums = [0.0; 4];
    for seed in 0..RUNS {
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        // Not the numbers of any sensor.
        rng.set_stream(200);
        let mut off = |deviation: f64| {
            let normal: f64 = StandardNormal.sample(&mut rng);
            normal.mul_add(deviation, 1.0)
        };
        let wheels = DifferentialDrive::new(meters(0.033 * off(0.005)), meters(0.16 * off(0.01))).unwrap();
        let mut rover = rover(wheels, Some(encoders()), has_imu, seed)
            .with_slip(slip(), Seed::single(seed))
            .unwrap();
        let start = PlanarStart {
            time: Micros(0),
            pose: PlanarPose::default(),
            position_sigma: meters(0.01),
            heading_sigma: degrees(1.0),
        };
        let mut navigator = PlanarNavigator::new(PlanarConfig::new(plane()), start).unwrap();
        for now in ticks(60) {
            let (forward, turn) = course(now.as_seconds() + 2.0 * seed as f64);
            rover
                .command(&stated().wheel_rates(speed(forward), turning(turn)))
                .unwrap();
            rover.advance(now).unwrap();
            for event in events(&mut rover) {
                navigator.handle(&event, &mut |_| {}).unwrap();
            }
            navigator.advance(now).unwrap();
        }
        let (truth, solution) = (rover.true_state(), navigator.solution());
        let error = plane().axes().inverse() * (solution.position - truth.position);
        let error = error.si().xy();
        let covariance = solution.position_covariance.si().fixed_view::<2, 2>(0, 0).into_owned();
        let turn = (truth.attitude.inverse() * solution.attitude).raw().scaled_axis().z;
        let numbers = [
            (error.transpose() * covariance.try_inverse().unwrap() * error).x / 2.0,
            turn * turn / solution.attitude_covariance.si()[(2, 2)],
            error.norm_squared(),
            turn * turn,
        ];
        for (sum, number) in sums.iter_mut().zip(numbers) {
            *sum += number / RUNS as f64;
        }
    }
    let [position, heading, squared, turned] = sums;
    [position, heading, squared.sqrt(), turned.sqrt()]
}

/// The filter may be up to this much surer than it should: the mean of 60 squares varies by 0.18.
const SUREST: f64 = 1.5;

#[test]
fn encoders_alone_know_how_far_they_are_off() {
    let score = score(mixed, false);
    assert!(score[0] < SUREST && score[1] < SUREST, "{score:?}");
}

#[test]
fn encoders_with_an_imu_know_how_far_they_are_off() {
    let score = score(mixed, true);
    assert!(score[0] < SUREST && score[1] < SUREST, "{score:?}");
}

#[test]
fn a_robot_that_turns_on_the_spot_knows_how_far_it_is_off() {
    let score = score(on_the_spot, false);
    assert!(score[0] < SUREST && score[1] < SUREST, "{score:?}");
}
