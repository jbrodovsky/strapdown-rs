//! A robot with two driven wheels, the sensors for such vehicles, and how [`PlanarNavigator`] does with them.
//!
//! The filter runs with one sensor that shows the motion or with several, and with and without something that shows the
//! position. Over many runs, its error has to fit the uncertainty that it states. It isn't told how the robot
//! drives, so this can't be exact: it may be less sure than it could be, but not surer than it should.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::{Rotation2, Vector2, Vector3};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Time, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, time, velocity};
use strapdown::{
    AccelBiasWalk, DifferentialDrive, Estimator, GaussMarkov, Geodetic, GyroBiasWalk, LatitudeLongitude, MagneticField,
    MeasurementReport, Micros, Motion, NavError, NavState15, Ned, Outcome, PlanarConfig, PlanarMagnetometer,
    PlanarNavigator, PlanarPose, PlanarStart, Plant, SensorEvent, SensorSample, SensorSource, SourceId, TangentPlane,
    Vec3, WheelRates, mechanize,
};
use strapdown_physics::{
    DifferentialRover, GnssErrors, GnssLastingErrors, ImuErrors, MagErrors, OdometryErrors, PoseErrors, RoverConfig,
    Seed, SensorErrors, SensorSuite, SimulatedPlant,
};

const WHEELS: SourceId = SourceId(1);
const CAMERA: SourceId = SourceId(2);
const CEILING: SourceId = SourceId(3);
const TICK: usize = 10_000;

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

fn drive() -> DifferentialDrive {
    DifferentialDrive::new(meters(0.033), meters(0.16)).unwrap()
}

/// The Earth's field at about 45 degrees north.
fn field() -> Vec3<Ned, MagneticField> {
    Vec3::north_east_down::<magnetic_flux_density::microtesla>(20.0, 2.0, 45.0)
}

fn rover(errors: &SensorErrors, has_imu: bool, seed: u64) -> DifferentialRover {
    let config = RoverConfig {
        magnetic_field: Some(field()),
        ..RoverConfig::new(plane(), drive())
    };
    let config = RoverConfig {
        imu_interval: config.imu_interval.filter(|_| has_imu),
        ..config
    };
    let sensors = SensorSuite::new(*errors, Seed::single(seed)).unwrap();
    DifferentialRover::new(config, sensors, Micros(0), PlanarPose::default()).unwrap()
}

/// Every tick of the first `seconds`.
fn ticks(seconds: u64) -> impl Iterator<Item = Micros> {
    (0..=seconds.saturating_mul(1_000_000))
        .step_by(TICK)
        .skip(1)
        .map(Micros)
}

fn wheels() -> OdometryErrors {
    OdometryErrors {
        source: WHEELS,
        forward: Some(speed(0.01)),
        right: Some(speed(0.01)),
        turn_rate: Some(turning(0.05)),
        speed_scale: 0.005,
        turn_scale: 0.005,
        interval: Micros(20_000),
        first_at: Micros(0),
        delay: Micros(0),
    }
}

/// Visual odometry: slower, late, and it sees the turns well.
fn visual_odometry() -> OdometryErrors {
    OdometryErrors {
        source: CAMERA,
        forward: Some(speed(0.02)),
        right: Some(speed(0.02)),
        turn_rate: Some(turning(0.02)),
        interval: Micros(50_000),
        delay: Micros(40_000),
        ..wheels()
    }
}

fn imu() -> ImuErrors {
    ImuErrors {
        accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.2),
        gyro_turn_on: AngularVelocity::new::<angular_velocity::degree_per_second>(0.7),
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::degree_per_second>(1e-3),
        ..ImuErrors::bmi088()
    }
}

/// Motion capture at 50 Hz, whose poses come 30 ms late.
fn ceiling() -> PoseErrors {
    PoseErrors {
        source: CEILING,
        position: meters(0.002),
        heading: Some(degrees(0.5)),
        lever_arm: Vec3::forward_right_down::<length::meter>(0.05, 0.02, -0.2),
        interval: Micros(20_000),
        first_at: Micros(7_000),
        delay: Micros(30_000),
    }
}

/// A camera that sees a tag of known place now and then, and needs 200 ms to find it.
fn tags() -> PoseErrors {
    PoseErrors {
        position: meters(0.03),
        heading: Some(degrees(2.0)),
        interval: Micros(1_000_000),
        delay: Micros(200_000),
        ..ceiling()
    }
}

const NO_SENSOR: [Option<OdometryErrors>; 2] = [None; 2];

fn sensors(odometry: [Option<OdometryErrors>; 2], pose: Option<PoseErrors>) -> SensorErrors {
    SensorErrors {
        odometry,
        pose,
        ..SensorErrors::new(imu())
    }
}

fn events(rover: &mut DifferentialRover) -> Vec<SensorEvent> {
    std::iter::from_fn(|| rover.next().unwrap()).collect()
}

/// The commands of a run: a new speed and turn rate every two seconds, which look random.
fn command(time: Micros) -> WheelRates {
    let part = (time.0 / 2_000_000) as f64;
    let forward = 0.25 + 0.2 * (part * 2.4).sin();
    drive().wheel_rates(speed(forward), turning(1.2 * (part * 1.7).sin()))
}

// The simulator.

#[test]
fn the_robot_rolls_along_a_circle() {
    let mut rover = rover(&sensors(NO_SENSOR, None), false, 1);
    let (forward, turn_rate) = (0.3, 0.5);
    rover
        .command(&drive().wheel_rates(speed(forward), turning(turn_rate)))
        .unwrap();
    rover.advance(Micros(5_000_000)).unwrap();
    let from = rover.pose();
    rover.advance(Micros(7_000_000)).unwrap();
    let to = rover.pose();
    // Its centre is a radius to the right of the robot.
    let centre = |pose: PlanarPose| {
        let right = Rotation2::new(pose.heading.value) * Vector2::new(0.0, forward / turn_rate);
        Vector2::new(pose.north.value, pose.east.value) + right
    };
    assert!((centre(from) - centre(to)).norm() < 1e-9);
    assert!((to.heading - from.heading).value - 1.0 < 1e-9);
    let rates = rover.wheel_rates();
    let (true_forward, true_turn) = drive().motion(rates);
    assert!((true_forward.value - forward).abs() < 1e-9 && (true_turn.value - turn_rate).abs() < 1e-9);
}

#[test]
fn the_wheels_lag_and_have_a_limit() {
    let mut rover = rover(&sensors(NO_SENSOR, None), false, 1);
    rover
        .command(&WheelRates {
            left: turning(1_000.0),
            right: turning(-10.0),
        })
        .unwrap();
    rover.advance(Micros(100_000)).unwrap();
    let share = 1.0 - (-1.0_f64).exp();
    let rates = rover.wheel_rates();
    assert!((rates.left.value - 20.0 * share).abs() < 1e-9, "{rates:?}");
    assert!((rates.right.value + 10.0 * share).abs() < 1e-9, "{rates:?}");
}

/// The whole inertial navigation over the increments of its IMU has to come out where the robot is.
#[test]
fn a_perfect_imu_leads_to_where_the_robot_is() {
    let mut rover = rover(&SensorErrors::new(ImuErrors::perfect()), true, 1);
    let start = rover.true_state();
    let mut state = NavState15::<f64>::new(start.position, start.velocity, start.attitude);
    for now in ticks(20) {
        rover.command(&command(now)).unwrap();
        rover.advance(now).unwrap();
        for event in events(&mut rover) {
            let SensorSample::Imu(sample) = event.sample else {
                panic!("not an IMU sample")
            };
            state = mechanize(&state, &Motion::corrected(None, &sample));
        }
    }
    let truth = rover.true_state();
    assert!((state.position - truth.position).norm() < meters(2e-3));
    assert!((state.velocity - truth.velocity).norm() < speed(1e-3));
}

/// A magnetometer without errors, and the [`field`].
fn compass() -> (SensorErrors, Vec3<Ned, MagneticField>) {
    let microteslas = MagneticFluxDensity::new::<magnetic_flux_density::microtesla>;
    let mag = MagErrors {
        noise: microteslas(0.0),
        bias: microteslas(0.0),
        bias_time_constant: Time::new::<time::second>(1.0),
        limit: microteslas(200.0),
        interval: Micros(TICK as u64),
        first_at: Micros(0),
        delay: Micros(0),
    };
    let errors = SensorErrors {
        mag: Some(mag),
        ..SensorErrors::new(ImuErrors::perfect())
    };
    (errors, field())
}

#[test]
fn a_magnetometer_reads_the_field_along_the_axes_of_the_robot() {
    let (errors, field) = compass();
    // What is ahead of the robot and to its right, in uT.
    for (heading, ahead, right) in [
        (0.0, 20.0, 2.0),
        (90.0, 2.0, -20.0),
        (180.0, -20.0, -2.0),
        (270.0, -2.0, 20.0),
    ] {
        let config = RoverConfig {
            imu_interval: None,
            magnetic_field: Some(field),
            ..RoverConfig::new(plane(), drive())
        };
        let pose = PlanarPose {
            heading: degrees(heading),
            ..PlanarPose::default()
        };
        let suite = SensorSuite::new(errors, Seed::single(1)).unwrap();
        let mut rover = DifferentialRover::new(config, suite, Micros(0), pose).unwrap();
        let Some(SensorSample::Mag(sample)) = rover.next().unwrap().map(|event| event.sample) else {
            panic!("no sample of the magnetometer")
        };
        let expected = Vector3::new(ahead, right, 45.0) * 1e-6;
        assert!((sample.field.si() - expected).norm() < 1e-15, "{heading}: {sample:?}");
    }
}

#[test]
fn a_magnetometer_without_a_usable_field_is_refused() {
    let (errors, field) = compass();
    let refusal = |magnetic_field| {
        let config = RoverConfig {
            magnetic_field,
            ..RoverConfig::new(plane(), drive())
        };
        let suite = SensorSuite::new(errors, Seed::single(1)).unwrap();
        DifferentialRover::new(config, suite, Micros(0), PlanarPose::default()).err()
    };
    assert_eq!(refusal(Some(field)), None);
    let what = "rover magnetic field: a magnetometer needs one";
    assert_eq!(refusal(None), Some(NavError::Invalid { what }));
    assert!(matches!(
        refusal(Some(field * f64::NAN)),
        Some(NavError::NonFinite {
            what: "rover magnetic field"
        })
    ));
}

#[test]
fn an_unusable_robot_or_command_is_an_error() {
    let refused = |change: fn(&mut RoverConfig)| {
        let mut config = RoverConfig::new(plane(), drive());
        change(&mut config);
        let suite = SensorSuite::new(SensorErrors::new(imu()), Seed::single(1)).unwrap();
        DifferentialRover::new(config, suite, Micros(0), PlanarPose::default()).is_err()
    };
    assert!(!refused(|_| {}));
    assert!(refused(|config| config.step = Micros(0)));
    assert!(refused(|config| config.imu_interval = Some(Micros(0))));
    assert!(refused(|config| config.imu_interval = Some(Micros(1_500))));
    assert!(refused(|config| config.wheel_lag *= 0.0));
    assert!(refused(|config| config.fastest_wheel *= f64::NAN));

    let mut rover = rover(&sensors(NO_SENSOR, None), false, 1);
    rover
        .command(&WheelRates {
            left: turning(f64::NAN),
            right: turning(0.0),
        })
        .unwrap();
    let result = rover.advance(Micros(10_000));
    assert_eq!(result, Err(NavError::NonFinite { what: "wheel rates" }));
    assert_eq!(rover.time(), Micros(0));
    rover.command(&WheelRates::default()).unwrap();
    rover.advance(Micros(10_000)).unwrap();
    assert!(rover.advance(Micros(10_500)).is_err());
    assert!(rover.advance(Micros(9_000)).is_err());
}

// The sensors.

#[test]
fn odometry_and_poses_have_their_stated_noise() {
    let exact = OdometryErrors {
        speed_scale: 0.0,
        turn_scale: 0.0,
        ..wheels()
    };
    let mut rover = rover(&sensors([Some(exact), None], Some(ceiling())), false, 3);
    let mut errors: [Vec<f64>; 5] = Default::default();
    // It stands still, so that late poses are of where it is.
    for now in ticks(100) {
        rover.advance(now).unwrap();
        for event in events(&mut rover) {
            match event.sample {
                SensorSample::Odometry(sample) => {
                    assert_eq!((sample.source, event.available_at), (WHEELS, event.measured_at));
                    errors[0].push((sample.forward.unwrap().value / speed(0.01)).value);
                    errors[1].push((sample.right.unwrap().value / speed(0.01)).value);
                    errors[2].push((sample.turn_rate.unwrap().value / turning(0.05)).value);
                }
                SensorSample::Position(fix) => {
                    assert_eq!(event.available_at.since(event.measured_at), Some(Micros(30_000)));
                    let seen = plane().to_local(&fix.position).si() - fix.lever_arm.si();
                    errors[3].extend(seen.iter().map(|error| error / 0.002));
                }
                SensorSample::Heading(fix) => errors[4].push((fix.heading / degrees(0.5)).value),
                _ => panic!("no such sensor"),
            }
        }
    }
    for numbers in &errors {
        let count = numbers.len() as f64;
        assert!(count > 4_900.0);
        let mean = numbers.iter().sum::<f64>() / count;
        let variance = numbers.iter().map(|number| number * number).sum::<f64>() / count;
        assert!(mean.abs() < 0.05 && (variance - 1.0).abs() < 0.07, "{mean}, {variance}");
    }
}

#[test]
fn a_scale_error_lasts_for_the_run() {
    let ratio = |seed: u64| {
        let nearly_exact = OdometryErrors {
            forward: Some(speed(1e-9)),
            speed_scale: 0.1,
            ..wheels()
        };
        let mut rover = rover(&sensors([Some(nearly_exact), None], None), false, seed);
        let mut ratios = Vec::new();
        for now in ticks(4) {
            rover.command(&command(now)).unwrap();
            rover.advance(now).unwrap();
            let truth = drive().motion(rover.wheel_rates()).0;
            for event in events(&mut rover).iter().filter(|event| event.measured_at == now) {
                if let SensorSample::Odometry(sample) = event.sample {
                    ratios.push((sample.forward.unwrap().value / truth).value);
                }
            }
        }
        let first = ratios[10];
        assert!(ratios[10..].iter().all(|ratio| (ratio - first).abs() < 1e-6));
        first
    };
    let ratios: Vec<_> = (0..200).map(ratio).collect();
    let variance = ratios.iter().map(|ratio| (ratio - 1.0).powi(2)).sum::<f64>() / 200.0;
    assert!((variance.sqrt() - 0.1).abs() < 0.015, "{variance}");
}

#[test]
fn what_odometry_does_not_measure_is_missing_and_changes_nothing_else() {
    let run = |errors: OdometryErrors| {
        let mut rover = rover(
            &sensors([Some(errors), Some(visual_odometry())], Some(ceiling())),
            true,
            4,
        );
        rover.command(&command(Micros(0))).unwrap();
        rover.advance(Micros(100_000)).unwrap();
        events(&mut rover)
    };
    let (whole, part) = (
        run(wheels()),
        run(OdometryErrors {
            right: None,
            ..wheels()
        }),
    );
    assert_eq!(whole.len(), part.len());
    for (whole, part) in whole.iter().zip(&part) {
        let mut expected = *whole;
        if let SensorSample::Odometry(sample) = &mut expected.sample
            && sample.source == WHEELS
        {
            sample.right = None;
        }
        assert_eq!(&expected, part);
    }
}

#[test]
fn unusable_odometry_and_poses_are_refused() {
    let refused = |errors: SensorErrors| SensorSuite::new(errors, Seed::single(1)).is_err();
    let odometry = |errors| refused(sensors([None, Some(errors)], None));
    let pose = |errors| refused(sensors(NO_SENSOR, Some(errors)));
    assert!(!odometry(wheels()) && !pose(ceiling()));
    assert!(odometry(OdometryErrors {
        interval: Micros(0),
        ..wheels()
    }));
    assert!(odometry(OdometryErrors {
        speed_scale: -0.1,
        ..wheels()
    }));
    assert!(odometry(OdometryErrors {
        right: Some(speed(f64::NAN)),
        ..wheels()
    }));
    assert!(pose(PoseErrors {
        interval: Micros(0),
        ..ceiling()
    }));
    assert!(pose(PoseErrors {
        position: meters(-1.0),
        ..ceiling()
    }));
    assert!(pose(PoseErrors {
        heading: Some(degrees(f64::INFINITY)),
        ..ceiling()
    }));
}

// The filter.

/// How a filter did, over many runs.
#[derive(Debug, Default)]
struct Score {
    /// The mean squared error of the position, over its variance, for each axis. 1 is right.
    position: f64,
    /// The same for the heading.
    heading: f64,
    /// The same for the velocity.
    velocity: f64,
    /// The root of the mean squared position error at the end, in metres.
    metres: f64,
    /// The same for the heading, in degrees.
    degrees: f64,
    /// The mean of the NIS of the fixes for each degree of freedom.
    nis: f64,
    /// The share of the fixes that were rejected.
    rejected: f64,
}

const RUNS: u64 = 60;

fn start() -> PlanarStart {
    PlanarStart {
        time: Micros(0),
        pose: PlanarPose::default(),
        position_sigma: meters(0.01),
        heading_sigma: degrees(1.0),
    }
}

/// Drives `RUNS` robots for a minute and compares each navigator with the truth at the end. It uses a magnetometer if there is
/// one.
fn score(errors: &SensorErrors, has_imu: bool) -> Score {
    score_with(errors, has_imu, None)
}

/// The same for a navigator that is told of this lasting error of its GNSS receiver.
fn score_with(errors: &SensorErrors, has_imu: bool, gnss_error: Option<GaussMarkov<Length>>) -> Score {
    let mut score = Score::default();
    let (mut fixes, mut rejected) = (0.0, 0.0);
    let runs = RUNS as f64;
    let config = PlanarConfig {
        magnetometer: errors.mag.map(|_| PlanarMagnetometer::new(field())),
        gnss_error,
        ..PlanarConfig::new(plane())
    };
    for seed in 0..RUNS {
        let mut rover = rover(errors, has_imu, seed);
        let mut navigator = PlanarNavigator::new(config, start()).unwrap();
        for now in ticks(60) {
            rover
                .command(&command(Micros(now.0.saturating_add(seed.saturating_mul(1_000_003)))))
                .unwrap();
            rover.advance(now).unwrap();
            for event in events(&mut rover) {
                let mut report = |report: MeasurementReport| {
                    let nis = report.nis.unwrap_or_else(|| panic!("unused: {report:?}"));
                    if !matches!(event.sample, SensorSample::Odometry(_)) {
                        fixes += 1.0;
                        score.nis += nis / f64::from(report.degrees_of_freedom);
                        rejected += f64::from(u8::from(report.outcome != Outcome::Accepted));
                    }
                };
                navigator.handle(&event, &mut report).unwrap();
            }
            navigator.advance(now).unwrap();
        }
        let (truth, solution) = (rover.true_state(), navigator.solution());
        let to_plane = plane().axes().inverse();
        let position: Vector3<f64> = *(to_plane * (solution.position - truth.position)).si();
        let velocity: Vector3<f64> = *(to_plane * (solution.velocity - truth.velocity)).si();
        let turn = (truth.attitude.inverse() * solution.attitude).raw().scaled_axis().z;
        let squares = |error: Vector3<f64>, covariance: &strapdown::nalgebra::Matrix3<f64>| {
            let part = covariance.fixed_view::<2, 2>(0, 0).try_inverse().unwrap();
            (error.xy().transpose() * part * error.xy()).x / 2.0
        };
        score.position += squares(position, solution.position_covariance.si()) / runs;
        score.velocity += squares(velocity, solution.velocity_covariance.si()) / runs;
        score.heading += turn * turn / solution.attitude_covariance.si()[(2, 2)] / runs;
        score.metres += position.xy().norm_squared() / runs;
        score.degrees += turn.to_degrees().powi(2) / runs;
    }
    score.metres = score.metres.sqrt();
    score.degrees = score.degrees.sqrt();
    score.nis /= f64::max(fixes, 1.0);
    score.rejected = rejected / f64::max(fixes, 1.0);
    score
}

/// The filter may be up to this much surer than it should: the mean of 120 squares varies by 0.13.
const SUREST: f64 = 1.4;

/// Checks a set of sensors. `metres` is how far off the position may be after a minute, over the runs.
fn check(errors: &SensorErrors, has_imu: bool, metres: f64) {
    let score = score(errors, has_imu);
    assert!(score.position < SUREST && score.heading < SUREST, "{score:?}");
    // The robot changes its speed more abruptly than the covariance allows for.
    assert!(score.velocity < 2.5, "{score:?}");
    assert!(score.metres < metres, "{score:?}");
    if errors.pose.is_some() {
        assert!((0.6..1.1).contains(&score.nis), "{score:?}");
        assert!(score.rejected < 0.002, "{score:?}");
    }
}

// They have driven 15 m.

#[test]
fn wheels_alone_drift_slowly() {
    check(&sensors([Some(wheels()), None], None), false, 0.4);
}

#[test]
fn wheels_with_an_imu_drift_less() {
    check(&sensors([Some(wheels()), None], None), true, 0.3);
}

#[test]
fn visual_odometry_alone_drifts_slowly() {
    check(&sensors([Some(visual_odometry()), None], None), false, 0.4);
}

#[test]
fn wheels_visual_odometry_and_an_imu_work_together() {
    check(&sensors([Some(wheels()), Some(visual_odometry())], None), true, 0.3);
}

#[test]
fn wheels_with_motion_capture_are_right_to_millimetres() {
    check(&sensors([Some(wheels()), None], Some(ceiling())), false, 0.003);
}

#[test]
fn an_imu_with_motion_capture_is_right_to_millimetres() {
    check(&sensors(NO_SENSOR, Some(ceiling())), true, 0.003);
}

#[test]
fn wheels_with_a_tag_each_second_are_right_to_centimetres() {
    check(&sensors([Some(wheels()), None], Some(tags())), false, 0.03);
}

#[test]
fn wheels_and_an_imu_with_a_tag_each_second_are_right_to_centimetres() {
    check(&sensors([Some(wheels()), None], Some(tags())), true, 0.03);
}

#[test]
fn an_imu_with_a_tag_each_second_is_right_to_centimetres() {
    check(&sensors(NO_SENSOR, Some(tags())), true, 0.08);
}

/// The IMU shows how the robot has moved since the picture, so it doesn't matter that the odometry of the camera comes
/// late.
#[test]
fn late_visual_odometry_beside_an_imu_is_as_good_as_on_time() {
    let on_time = OdometryErrors {
        delay: Micros(0),
        ..visual_odometry()
    };
    let [late, on_time] = [visual_odometry(), on_time].map(|camera| score(&sensors([Some(camera), None], None), true));
    assert!(late.metres < 1.2 * on_time.metres, "{late:?}, {on_time:?}");
    assert!(late.position < SUREST && late.heading < SUREST, "{late:?}");
}

/// Wheels alone lose the heading. A magnetometer holds it, although nobody knows its bias exactly.
#[test]
fn a_magnetometer_holds_the_heading() {
    let microteslas = MagneticFluxDensity::new::<magnetic_flux_density::microtesla>;
    let mag = MagErrors {
        noise: microteslas(0.5),
        bias: microteslas(1.0),
        bias_time_constant: Time::new::<time::second>(1_000.0),
        interval: Micros(20_000),
        ..compass().0.mag.unwrap()
    };
    let wheels = sensors([Some(wheels()), None], None);
    let with_compass = SensorErrors {
        mag: Some(mag),
        ..wheels
    };
    let [without, with] = [wheels, with_compass].map(|errors| score(&errors, false));
    println!("{without:?}\n{with:?}");
    assert!(with.degrees < 0.5 * without.degrees, "{without:?}, {with:?}");
    assert!(with.position < SUREST && with.heading < SUREST, "{with:?}");
    assert!(with.rejected < 0.002, "{with:?}");
}

/// Every fix of a minute is off by about the same. The navigator has to know that, or else it is far too sure.
#[test]
fn a_receiver_with_a_lasting_error_is_as_wrong_as_the_navigator_says() {
    let time_constant = Time::new::<time::second>(300.0);
    let lasting = GnssLastingErrors {
        position_ned: [meters(1.5); 3],
        position_time_constant: time_constant,
        velocity_ned: [speed(0.0); 3],
        velocity_time_constant: time_constant,
    };
    let receiver = GnssErrors {
        position_ned: [meters(0.5); 3],
        lasting: Some(lasting),
        interval: Micros(200_000),
        ..GnssErrors::zed_f9p_rtk()
    };
    let errors = SensorErrors {
        gnss: Some(receiver),
        ..sensors([Some(wheels()), None], None)
    };
    let told = GaussMarkov {
        deviation: meters(1.5),
        time_constant,
    };
    let [without, with] = [None, Some(told)].map(|error| score_with(&errors, false, error));
    println!("{without:?}\n{with:?}");
    assert!(without.position > 10.0, "{without:?}");
    assert!(with.position < SUREST && with.heading < SUREST, "{with:?}");
}
