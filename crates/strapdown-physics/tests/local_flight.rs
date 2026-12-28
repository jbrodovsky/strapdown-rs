//! A simulated x500 that flies in a room on what a [`LocalNavigator`] makes of its sensors.
//!
//! It flies round in a circle, goes up and down and turns, from a starting error drawn from the uncertainty that the filter is
//! given, and the filter is told the noise of the sensors exactly. So over many flights, the normalised innovations squared (NIS)
//! and the normalised estimation error squared (NEES) have to follow chi-squared distributions.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::consistency::chi_squared_bounds;
use strapdown::estimate::manifold::Manifold;
use strapdown::nalgebra::{Matrix3, Rotation3, SVector, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Force, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::{acceleration, angle, angular_velocity, force, length, mass, pressure, time, velocity};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, Covariance, Estimator, GyroBiasWalk, InsNoise, LocalConfig, LocalNavigator,
    MagBiasWalk, MeasurementKind, MeasurementReport, Micros, NavSolution, NavState16, Outcome, Plant, Rot, SensorEvent,
    SensorSample, SensorSource, SourceId, StartBiases, StartSigmas, StartState, Vec3, WindWalk,
};
use strapdown_physics::{
    BaroErrors, BodyState, Earth, Environment, FlightDynamics, Ground, ImuErrors, Multirotor, PoseErrors, RangeErrors,
    Seed, SensorErrors, SensorSuite, Simulator, SimulatorConfig, Wind,
};

/// From one IMU sample to the next. The autopilot steps with each.
const SAMPLE: Micros = Micros(4_000);
const DURATION: Micros = Micros(40_000_000);
const RUNS: u64 = 60;
const GRAVITY: f64 = 9.806_65;
const TRACKER: SourceId = SourceId(1);

type World = Simulator<Multirotor, 4>;
type State = NavState16<f64>;

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

/// What sees the vehicle, and what else shows its height.
#[derive(Clone, Copy, Debug)]
struct Setup {
    /// The deviation of the positions, in m.
    position: f64,
    /// The deviation of the headings.
    heading: Angle,
    interval: Micros,
    delay: Micros,
    /// Whether it is a lidar that finds no height, beside a range finder and a barometer.
    is_flat: bool,
    /// From this time on, nothing sees the vehicle for 5 s.
    lost_at: Option<Micros>,
}

/// Cameras on the walls, and markers above the centre of mass.
const MOTION_CAPTURE: Setup = Setup {
    position: 0.002,
    heading: Angle {
        dimension: core::marker::PhantomData,
        units: core::marker::PhantomData,
        value: 0.01,
    },
    interval: Micros(10_000),
    delay: Micros(0),
    is_flat: false,
    lost_at: None,
};

/// A level lidar and a map, beside a range finder and a barometer. Matching the two takes a while.
const LIDAR: Setup = Setup {
    position: 0.03,
    interval: Micros(100_000),
    delay: Micros(40_000),
    is_flat: true,
    ..MOTION_CAPTURE
};

/// The time without fixes.
const LOST: Micros = Micros(5_000_000);

impl Setup {
    fn sensors(&self) -> SensorErrors {
        let pose = PoseErrors {
            source: TRACKER,
            position: meters(self.position),
            heading: Some(self.heading),
            lever_arm: Vec3::forward_right_down::<length::meter>(0.05, 0.0, -0.1),
            interval: self.interval,
            first_at: self.interval,
            delay: self.delay,
        };
        let baro = BaroErrors {
            noise: Pressure::new::<pressure::pascal>(2.0),
            bias: Pressure::new::<pressure::pascal>(100.0),
            bias_time_constant: Time::new::<time::hour>(100.0),
            limit: Pressure::new::<pressure::pascal>(125_000.0),
            interval: Micros(40_000),
            first_at: Micros(1_000),
            delay: Micros(0),
        };
        let range = RangeErrors {
            noise: meters(0.01),
            bias: meters(0.0),
            bias_time_constant: Time::new::<time::hour>(1.0),
            limit: meters(8.0),
            interval: Micros(20_000),
            first_at: Micros(2_000),
            delay: Micros(0),
        };
        SensorErrors {
            pose: Some(pose),
            baro: self.is_flat.then_some(baro),
            range: self.is_flat.then_some(range),
            ..SensorErrors::new(imu_errors())
        }
    }

    /// Whether an event measured at `time` gets to the navigator.
    fn is_seen(&self, time: Micros) -> bool {
        let since = self.lost_at.and_then(|lost| time.since(lost));
        since.is_none_or(|since| since == Micros(0) || since > LOST)
    }

    /// The event as the navigator gets it, or `None` if nothing sees the vehicle.
    fn seen(&self, mut event: SensorEvent) -> Option<SensorEvent> {
        match &mut event.sample {
            SensorSample::Position(fix) => {
                fix.is_reference = true;
                if self.is_flat {
                    let position = fix.position.si();
                    fix.position = Vec3::from_si(Vector3::new(position.x, position.y, 0.0));
                    let along_floor = meters(self.position);
                    let deviations = [along_floor, along_floor, Length::new::<length::kilometer>(1_000.0)];
                    fix.covariance =
                        Covariance::from_standard_deviations::<length::meter>(deviations.map(|sigma| sigma.value));
                }
            }
            SensorSample::Heading(_) => {}
            _ => return Some(event),
        }
        self.is_seen(event.measured_at).then_some(event)
    }
}

/// The uncertainty of the starting state, from which its errors are drawn.
fn start_sigmas() -> StartSigmas {
    StartSigmas {
        position: meters(0.05),
        velocity: Velocity::new::<velocity::meter_per_second>(0.05),
        tilt: degrees(0.5),
        heading: degrees(3.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.05),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(2e-3),
        baro_bias: Length::default(),
        mag_bias: MagneticFluxDensity::default(),
    }
}

/// A cheap IMU on a vehicle that shakes it.
fn imu_errors() -> ImuErrors {
    ImuErrors {
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(2e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(5e-6),
        accel_turn_on: start_sigmas().accel_bias,
        gyro_turn_on: start_sigmas().gyro_bias,
        ..ImuErrors::bmi088().with_vibration(5.0)
    }
}

/// What was simulated. The bias of the barometer moves by 0.24 Pa per root second, and 1 Pa is 8.3 cm.
fn config() -> LocalConfig {
    let imu = imu_errors();
    LocalConfig::new(InsNoise {
        accel: imu.accel_noise,
        gyro: imu.gyro_noise,
        accel_bias: imu.accel_bias_walk,
        gyro_bias: imu.gyro_bias_walk,
        baro_bias: BaroBiasWalk::from_si(0.02),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::from_si(0.0),
    })
}

/// Where the vehicle should be, how fast it should move there, and how it should accelerate.
fn wanted(time: Micros) -> [Vector3<f64>; 3] {
    let seconds = time.as_seconds();
    let (turn, rise) = (0.8, 0.6);
    let (sin, cos) = (turn * seconds).sin_cos();
    let (up, along) = (rise * seconds).sin_cos();
    [
        Vector3::new(cos, sin, -1.5 - 0.5 * up),
        Vector3::new(-sin * turn, cos * turn, -0.5 * rise * along),
        Vector3::new(-cos * turn * turn, -sin * turn * turn, 0.5 * rise * rise * up),
    ]
}

/// The x500 on its way through the room, with its nose to the north.
fn world(setup: &Setup, seed: u64) -> World {
    let environment = Environment {
        earth: Earth::local(),
        wind: Wind::Calm,
        magnetic_field: Vec3::zeros(),
    };
    let vehicle = Multirotor::x500().unwrap();
    let [position, velocity, _] = wanted(Micros(0));
    let start = BodyState {
        position: Vec3::from_si(position),
        velocity: Vec3::from_si(velocity),
        attitude: Rot::from_raw(UnitQuaternion::identity()),
        rate: Vec3::zeros(),
    };
    let share = vehicle.mass.mass().get::<mass::kilogram>() * GRAVITY / 4.0;
    let hover = vehicle.rotors.max_speed * (share / vehicle.rotors.max_thrust.get::<force::newton>()).sqrt();
    let turning = SVector::repeat(hover.get::<angular_velocity::radian_per_second>());
    let dynamics = FlightDynamics::new(vehicle, environment, start, turning, Micros(0))
        .with_ground(Ground::grass(meters(0.0)))
        .unwrap();
    let sensors = SensorSuite::new(setup.sensors(), Seed::single(seed)).unwrap();
    Simulator::new(dynamics, sensors, [hover; 4], SimulatorConfig::default()).unwrap()
}

/// The true state, with the biases of the IMU of the moment.
fn truth(world: &World) -> State {
    let state = world.state();
    let (accel_bias, gyro_bias) = world.sensors().imu_biases();
    State::new(state.position, state.velocity, state.attitude).with_biases(accel_bias, gyro_bias)
}

/// A navigator that starts beside the true state, by errors with the deviations of [`start_sigmas`].
fn navigator(world: &World, seed: u64) -> LocalNavigator {
    let truth = world.state();
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    // None of the sensors draws from this stream.
    rng.set_stream(1_000);
    let mut draw = || Vector3::from_fn(|_, _| StandardNormal.sample(&mut rng));
    let sigmas = start_sigmas();
    let turn = draw().component_mul(&Vector3::new(
        sigmas.tilt.value,
        sigmas.tilt.value,
        sigmas.heading.value,
    ));
    let start = StartState {
        time: world.time(),
        position: truth.position + Vec3::from_si(draw() * sigmas.position.value),
        velocity: truth.velocity + Vec3::from_si(draw() * sigmas.velocity.value),
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(turn) * truth.attitude.raw()),
        biases: StartBiases::default(),
        sigmas,
    };
    LocalNavigator::new(config(), start).unwrap()
}

/// The speeds of the rotors that bring the vehicle to where it is [`wanted`], as far as `solution` knows.
fn rotor_speeds(vehicle: &Multirotor, solution: &NavSolution, turn_rate: Vector3<f64>) -> [AngularVelocity; 4] {
    let [position, velocity, acceleration] = wanted(solution.time);
    let acceleration = acceleration
        + (position - solution.position.si()).cap_magnitude(1.0) * 4.0
        + (velocity - solution.velocity.si()) * 3.0;
    let force = (acceleration - Vector3::z() * GRAVITY) * vehicle.mass.mass().get::<mass::kilogram>();

    let attitude = solution.attitude.raw();
    let down = -force.normalize();
    let right = down.cross(&Vector3::x()).normalize();
    let axes = Rotation3::from_matrix_unchecked(Matrix3::from_columns(&[right.cross(&down), right, down]));
    let error = (attitude.inverse() * UnitQuaternion::from_rotation_matrix(&axes)).scaled_axis();
    let torque = vehicle.mass.inertia_kg_m2() * (error * 100.0 - turn_rate * 16.0);
    let thrust = -force.dot(&(attitude * Vector3::z()));

    let rotors = &vehicle.rotors;
    let (arm, drag) = (rotors.offset.value, rotors.torque_per_thrust.value);
    // Front right, back left, front left, back right: 1 if it is in front, to the right, and turns the vehicle right.
    [[1.0, 1.0, 1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]].map(|[front, right, turns]| {
        let tilt = (front * torque.y - right * torque.x) / arm;
        let share = Force::new::<force::newton>((thrust + tilt + turns * torque.z / drag) / 4.0);
        rotors.max_speed * (share / rotors.max_thrust).value.clamp(0.0, 1.0).sqrt()
    })
}

/// How wrong the solution is at one moment, and how wrong it says that it is.
#[derive(Clone, Copy, Debug)]
struct Error {
    /// North, east and down in m.
    position: Vector3<f64>,
    /// In rad.
    heading: f64,
    /// Of position, velocity, attitude and the biases of the IMU, so of 15 numbers.
    nees: f64,
}

fn error(navigator: &LocalNavigator, world: &World) -> Error {
    let error = truth(world)
        .boxminus(&navigator.state())
        .fixed_rows::<15>(0)
        .into_owned();
    let covariance = navigator.covariance().fixed_view::<15, 15>(0, 0).into_owned();
    Error {
        position: error.fixed_rows::<3>(0).into_owned(),
        heading: error[8],
        nees: error.dot(&(covariance.cholesky().unwrap().inverse() * error)),
    }
}

/// What a flight gives.
struct Flight {
    /// At every IMU sample from 5 s after the start on.
    errors: Vec<(Micros, Error)>,
    reports: Vec<MeasurementReport>,
    /// How far it was from where it was wanted, in m, at most.
    off_course: f64,
}

/// One flight on what the navigator says.
fn fly(setup: &Setup, seed: u64) -> Flight {
    let mut world = world(setup, seed);
    let vehicle = Multirotor::x500().unwrap();
    let mut navigator = navigator(&world, seed);
    let mut flight = Flight {
        errors: Vec::new(),
        reports: Vec::new(),
        off_course: 0.0,
    };
    while world.time() < DURATION {
        while let Some(event) = world.next().unwrap() {
            let Some(event) = setup.seen(event) else { continue };
            navigator
                .handle(&event, &mut |report| flight.reports.push(report))
                .unwrap();
            if let SensorSample::Imu(sample) = event.sample {
                let solution = navigator.solution();
                let turn_rate = sample.angle.si() / sample.interval.as_seconds() - solution.gyro_bias.si();
                world.command(&rotor_speeds(&vehicle, &solution, turn_rate)).unwrap();
            }
        }
        assert_eq!(navigator.solution().time, world.time());
        if world.time() >= Micros(5_000_000) {
            flight.errors.push((world.time(), error(&navigator, &world)));
            let off = (world.state().position.si() - wanted(world.time())[0]).norm();
            flight.off_course = flight.off_course.max(off);
        }
        world.advance(Micros(world.time().0.saturating_add(SAMPLE.0))).unwrap();
    }
    flight
}

/// The flights with every seed, on several threads.
fn fly_all(setup: &Setup) -> Vec<Flight> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    thread::scope(|scope| {
        // Every worker is started before the first is waited for.
        let mut workers = Vec::new();
        for first in 0..threads {
            workers.push(scope.spawn(move || {
                let seeds = (1..=RUNS).skip(first).step_by(threads);
                seeds.map(|seed| fly(setup, seed)).collect::<Vec<_>>()
            }));
        }
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    })
}

fn mean(values: impl IntoIterator<Item = f64>) -> f64 {
    let (count, sum) = values
        .into_iter()
        .fold((0.0, 0.0), |(count, sum), value| (count + 1.0, sum + value));
    sum / count
}

/// The mean NIS of the measurements of this kind, without the first one, and the share of them that was rejected.
fn nis(flights: &[Flight], kind: MeasurementKind) -> (f64, f64) {
    let reports = || {
        flights.iter().flat_map(|flight| {
            let of_kind = flight.reports.iter().filter(|report| report.kind == kind);
            of_kind.skip(1)
        })
    };
    let rejected = reports().map(|report| f64::from(u8::from(report.outcome != Outcome::Accepted)));
    (mean(reports().map(|report| report.nis.unwrap())), mean(rejected))
}

/// The mean over the flights of what `number` makes of the error at `time`.
fn mean_at(flights: &[Flight], time: Micros, number: impl Fn(&Error) -> f64) -> f64 {
    mean(flights.iter().map(|flight| {
        let (_, error) = flight.errors.iter().find(|(at, _)| *at == time).unwrap();
        number(error)
    }))
}

/// The errors (RMS) over all flights and times: along the floor, of the height, both in m, and of the heading in degrees.
fn accuracy(flights: &[Flight]) -> [f64; 3] {
    let errors = || {
        flights
            .iter()
            .flat_map(|flight| flight.errors.iter().map(|(_, error)| error))
    };
    [
        mean(errors().map(|error| error.position.xy().norm_squared())).sqrt(),
        mean(errors().map(|error| error.position.z * error.position.z)).sqrt(),
        mean(errors().map(|error| error.heading * error.heading))
            .sqrt()
            .to_degrees(),
    ]
}

/// Checks that the innovations are as large as the filter expects, and that 1 of 1000 is rejected.
fn assert_nis(flights: &[Flight], kind: MeasurementKind, numbers: f64) {
    let (nis, rejected) = nis(flights, kind);
    assert!(
        (nis / numbers - 1.0).abs() < 0.03,
        "{kind:?}: a mean NIS of {nis} for {numbers}"
    );
    assert!(rejected < 0.002, "{kind:?}: {rejected} were rejected");
}

/// Checks that the errors at `time` are as large as the filter says.
fn assert_nees(flights: &[Flight], time: Micros) {
    let (low, high) = chi_squared_bounds(u32::try_from(flights.len()).unwrap(), 15, 0.999).unwrap();
    let nees = mean_at(flights, time, |error| error.nees);
    assert!((low..high).contains(&nees), "a mean NEES of {nees} at {time:?}");
}

/// Checks flights without a dropout: the deviations are along the floor and of the height in m, and of the heading in degrees.
fn assert_accurate(flights: &[Flight], limits: [f64; 3]) {
    let found = accuracy(flights);
    println!("errors (RMS): {found:?}");
    assert!(
        found.iter().zip(limits).all(|(found, limit)| *found < limit),
        "{found:?}, not {limits:?}"
    );
    for seconds in [10.0, 24.0, 38.0] {
        assert_nees(flights, Micros::from_seconds(seconds).unwrap());
    }
    assert_nis(flights, MeasurementKind::Heading(TRACKER), 1.0);
    let off_course = flights.iter().map(|flight| flight.off_course).fold(0.0, f64::max);
    assert!(off_course < 0.25, "{off_course} m off its course");
}

#[test]
fn with_motion_capture_it_knows_its_place_to_millimetres() {
    let flights = fly_all(&MOTION_CAPTURE);
    assert_accurate(&flights, [0.0015, 0.001, 0.1]);
    assert_nis(&flights, MeasurementKind::Position(TRACKER), 3.0);
}

#[test]
fn fixes_that_are_60_ms_late_are_nearly_as_good() {
    let flights = fly_all(&Setup {
        delay: Micros(60_000),
        ..MOTION_CAPTURE
    });
    assert_accurate(&flights, [0.002, 0.0012, 0.1]);
    assert_nis(&flights, MeasurementKind::Position(TRACKER), 3.0);
}

#[test]
fn a_level_lidar_a_range_finder_and_a_barometer_are_enough() {
    let flights = fly_all(&LIDAR);
    assert_accurate(&flights, [0.03, 0.004, 0.2]);
    // Its third number says nothing.
    assert_nis(&flights, MeasurementKind::Position(TRACKER), 2.0);
    assert_nis(&flights, MeasurementKind::Range, 1.0);
    assert_nis(&flights, MeasurementKind::BaroHeight, 1.0);
}

#[test]
fn it_flies_on_for_5_s_without_fixes_and_says_how_far_it_may_be_off() {
    let lost_at = Micros(20_000_000);
    let end = Micros(lost_at.0.saturating_add(LOST.0));
    let setup = |setup| Setup {
        lost_at: Some(lost_at),
        ..setup
    };
    for (setup, most_drift, most_height) in [(setup(MOTION_CAPTURE), 0.45, 0.1), (setup(LIDAR), 0.7, 0.004)] {
        let flights = fly_all(&setup);
        let drift = mean_at(&flights, end, |error| error.position.xy().norm_squared()).sqrt();
        let height = mean_at(&flights, end, |error| error.position.z * error.position.z).sqrt();
        println!("drift (RMS): {drift} m along the floor and {height} m of the height");
        assert!(drift < most_drift && height < most_height, "{drift} m and {height} m");
        assert_nees(&flights, end);
        // The next fixes fit, and bring it back.
        for kind in [MeasurementKind::Position(TRACKER), MeasurementKind::Heading(TRACKER)] {
            let (_, rejected) = nis(&flights, kind);
            assert!(rejected < 0.002, "{kind:?}: {rejected} were rejected");
        }
        let later = Micros(end.0.saturating_add(2_000_000));
        let left = mean_at(&flights, later, |error| error.position.norm_squared()).sqrt();
        assert!(left < 0.04, "{left} m");
        assert_nees(&flights, later);
    }
}
