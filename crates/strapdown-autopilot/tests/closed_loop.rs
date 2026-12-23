//! The standard autopilot, flying a simulated x500 on the state that it estimates.
//!
//! The vehicle starts in the air and at rest, in a steady wind of 5 m/s, and the estimate is wrong by one standard
//! deviation in everything. How well it flies is measured on its true state, from the first moment on.
//!
//! How often each part runs, and what goes on when one fails, is tested in `src/autopilot.rs`.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::cell::Cell;
use std::f64::consts::FRAC_PI_3;
use std::rc::Rc;

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::nalgebra::{Matrix3, SMatrix, SVector, UnitQuaternion, Vector2, Vector3};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, time, torque, velocity,
};
use strapdown::{
    AccelBiasWalk, BaroSample, Body, Estimator, Geodetic, GyroBiasWalk, Ins, InsConfig, InsFilter, InsNoise,
    LatitudeLongitude, MagneticField, MeasurementReport, Micros, NavError, NavSolution, NavState, Ned, Plant,
    RollPitchHeading, Rot, SensorEvent, SensorSample, SensorSource, StartSigmas, StartState, TangentPlane,
    TorqueVector, Vec3, earth_rate,
};
use strapdown_autopilot::orientate::vehicle::path::{IntegralLineOfSight, LineOfSight, PurePursuit, VectorField};
use strapdown_autopilot::regulate::geometric::{AttitudeController, AttitudeGains, AttitudeReference, AttitudeState};
use strapdown_autopilot::regulate::pid::{Gains, Pid};
use strapdown_autopilot::regulate::{ControlError, Controller, OutputLimits};
use strapdown_autopilot::{
    Allocated, AttitudeLaw, AttitudeThrust, Autopilot, AutopilotConfig, ControlFault, CourseLaw, Failure, FlightState,
    FromPath, Leg, Multirotor, MultirotorProperties, MultirotorResponse, Output, PathFollower, PathPoint, PidAttitude,
    Status, TorqueThrust, TrajectoryPoint, Turn, Vehicle, torque_limits,
};
use strapdown_physics as physics;
use strapdown_physics::{
    BaroErrors, BodyState, Earth, Environment, FlightDynamics, GnssErrors, ImuErrors, MagErrors, SensorErrors,
    SensorSuite, Simulator, SimulatorConfig, Wind,
};

/// The filter's extra states: the bias of the barometer, and that of the magnetometer along each axis.
const EXTRA_STATES: usize = 4;
const STATES: usize = 15 + EXTRA_STATES;

type State = NavState<f64, EXTRA_STATES, STATES>;
type StateCovariance = SMatrix<f64, STATES, STATES>;
type InsWith<F> = Ins<F, f64, EXTRA_STATES, STATES>;

/// The time from one IMU sample to the next.
const SAMPLE: Micros = Micros(4_000);
const SAMPLES_PER_SECOND: usize = 250;

/// The speed on every leg, in m/s.
const SPEED: f64 = 5.0;

/// The design's limit for the RMS distance from the leg, in metres.
///
/// The estimate alone is off by about 0.6 m in the plane, with a GNSS receiver that is off by 1.5 m in each direction.
const CROSS_TRACK_LIMIT: f64 = 2.0;

/// The limit for the RMS error of the height, in metres.
///
/// The height starts with a standard deviation of 2 m, and each second there is a fix with one of 3 m. The barometer
/// holds what they average to, so after `t` seconds the variance is `1 / (1/4 + t/9)`. Its mean over a minute is
/// 0.71 m squared, and the limit is almost three times that.
const HEIGHT_LIMIT: f64 = 2.0;

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn meters_per_second(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

fn seconds(number: f64) -> Time {
    Time::new::<time::second>(number)
}

fn pascals(number: f64) -> Pressure {
    Pressure::new::<pressure::pascal>(number)
}

fn microtesla(number: f64) -> MagneticFluxDensity {
    MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(number)
}

/// Where the plane touches the Earth, at a height of 200 m.
fn origin() -> Geodetic {
    let origin = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    Geodetic::new(origin, meters(200.0)).unwrap()
}

fn plane() -> TangentPlane {
    TangentPlane::new(origin())
}

fn magnetic_field() -> Vec3<Ned, MagneticField> {
    Vec3::north_east_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0)
}

// The simulated world.

type World = Simulator<physics::Multirotor, 4>;

/// How uncertain the start is, and the turn-on biases of the IMU.
fn start_sigmas() -> StartSigmas {
    StartSigmas {
        position: meters(2.0),
        velocity: meters_per_second(0.2),
        tilt: Angle::new::<angle::degree>(1.0),
        heading: Angle::new::<angle::degree>(2.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
    }
}

/// The magnetometer's bias along each axis, which stays the same throughout a flight.
fn mag_bias() -> MagneticFluxDensity {
    microtesla(1.0)
}

/// What the filter is told of the magnetometer's noise: more than there is. It doesn't know that an error of its tilt
/// turns the heading too, and would be too sure of its heading in turns. `crates/strapdown-physics/tests/aiding.rs` shows
/// that it is consistent with this.
fn told_mag_noise() -> MagneticFluxDensity {
    microtesla(2.5)
}

/// A BMI088 on a vehicle that vibrates, and usual sensors beside it. Nothing comes late.
fn sensor_errors() -> SensorErrors {
    let imu = ImuErrors {
        accel_turn_on: start_sigmas().accel_bias,
        gyro_turn_on: start_sigmas().gyro_bias,
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        ..ImuErrors::bmi088().with_vibration(5.0)
    };
    let gnss = GnssErrors {
        position_ned: [1.5, 1.5, 3.0].map(meters),
        velocity_ned: [0.1, 0.1, 0.2].map(meters_per_second),
        interval: Micros(1_000_000),
        first_at: Micros(1_002_000),
        lever_arm: Vec3::forward_right_down::<length::meter>(0.0, 0.0, -0.1),
    };
    let baro = BaroErrors {
        noise: pascals(2.0),
        bias: pascals(500.0),
        bias_time_constant: Time::new::<time::hour>(24.0),
        limit: pascals(125_000.0),
        interval: Micros(40_000),
        first_at: Micros(1_000),
        delay: Micros(0),
    };
    let mag = MagErrors {
        noise: microtesla(0.5),
        bias: mag_bias(),
        bias_time_constant: Time::new::<time::hour>(1_000.0),
        limit: microtesla(4_900.0),
        interval: Micros(100_000),
        first_at: Micros(3_000),
        delay: Micros(0),
    };
    SensorErrors {
        gnss: Some(gnss),
        baro: Some(baro),
        mag: Some(mag),
        ..SensorErrors::new(imu)
    }
}

/// The speed of the rotors at which an x500 hovers.
fn hover_speed() -> AngularVelocity {
    AngularVelocity::new::<angular_velocity::radian_per_second>(757.0)
}

/// An x500 at rest, 250 m above the ellipsoid and over the origin of the plane, with its nose to the north.
fn world(seed: u64) -> World {
    let attitude = plane().axes() * Rot::from_roll_pitch_heading(RollPitchHeading::default());
    let at_rest = BodyState {
        position: plane().to_ecef(&Vec3::north_east_down::<length::meter>(0.0, 0.0, -50.0)),
        velocity: Vec3::zeros(),
        attitude,
        rate: attitude.inverse() * earth_rate(),
    };
    let environment = Environment {
        earth: Earth::wgs84(),
        wind: Wind::Steady(Vec3::north_east_down::<velocity::meter_per_second>(3.0, -4.0, 0.0)),
        magnetic_field: magnetic_field(),
    };
    let rotor_speeds = SVector::repeat(hover_speed().get::<angular_velocity::radian_per_second>());
    let x500 = physics::Multirotor::x500().unwrap();
    let dynamics = FlightDynamics::new(x500, environment, at_rest, rotor_speeds, Micros(0));
    let sensors = SensorSuite::new(sensor_errors(), seed).unwrap();
    Simulator::new(dynamics, sensors, [hover_speed(); 4], SimulatorConfig::default()).unwrap()
}

// The parts of the autopilot.

fn ekf(mean: State, covariance: &StateCovariance) -> Ekf<State> {
    Ekf::new(mean, Dense::new(*covariance).unwrap()).unwrap()
}

fn ukf(mean: State, covariance: &StateCovariance) -> Ukf<State> {
    Ukf::new(mean, Dense::new(*covariance).unwrap()).unwrap()
}

/// An estimator that starts one standard deviation away from the true state, in each direction.
fn ins<F: InsFilter<f64, EXTRA_STATES, STATES>>(filter: fn(State, &StateCovariance) -> F, world: &World) -> InsWith<F> {
    let truth = world.state();
    let axes = plane().axes();
    let turn = Vector3::new(1.0, -1.0, 2.0).map(f64::to_radians);
    let start = StartState {
        time: world.time(),
        position: truth.position + axes * Vec3::north_east_down::<length::meter>(2.0, -2.0, 2.0),
        velocity: truth.velocity + axes * Vec3::north_east_down::<velocity::meter_per_second>(-0.2, 0.2, 0.2),
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(axes.raw() * turn) * truth.attitude.raw()),
        sigmas: start_sigmas(),
    };
    // The 500 Pa of the barometer are 42 m, and change with a time constant of a day.
    let baro_bias = 42.0;
    let baro_walk = baro_bias * (2.0_f64 / 86_400.0).sqrt();
    let covariance = start.covariance(extra_states(baro_bias, mag_bias().value)).unwrap();

    let SensorErrors { imu, gnss, .. } = sensor_errors();
    let noise = InsNoise {
        accel: imu.accel_noise,
        gyro: imu.gyro_noise,
        accel_bias: imu.accel_bias_walk,
        gyro_bias: imu.gyro_bias_walk,
        extra: extra_states(baro_walk, 0.0),
    };
    let config = InsConfig {
        gnss_lever_arm: gnss.unwrap().lever_arm,
        magnetic_field: Some(magnetic_field()),
        ..InsConfig::new(noise)
    };
    Ins::new(filter(start.mean(), &covariance), world.time(), config).unwrap()
}

fn extra_states(baro: f64, mag: f64) -> [f64; EXTRA_STATES] {
    [baro, mag, mag, mag]
}

/// The control of the x500, with the numbers of its airframe.
fn x500() -> Multirotor {
    let physics::Multirotor { mass, rotors } = physics::Multirotor::x500().unwrap();
    let properties = MultirotorProperties {
        mass: mass.mass(),
        rotor_offset: rotors.offset,
        max_rotor_speed: rotors.max_speed,
        max_rotor_thrust: rotors.max_thrust,
        torque_per_thrust: rotors.torque_per_thrust,
    };
    let response = MultirotorResponse {
        position_time: seconds(0.6),
        velocity_time: seconds(0.2),
        wind_time: seconds(2.0),
        approach_speed: meters_per_second(3.0),
    };
    Multirotor::new(&properties, &response).unwrap()
}

/// The torque that the motors have to spare in a hover, as `tests/attitude.rs` calculates it, in N m.
fn spare_torque() -> [OutputLimits<f64>; 3] {
    torque_limits(Vec3::forward_right_down::<torque::newton_meter>(2.5, 2.5, 0.23)).unwrap()
}

/// The gains are those of `tests/multirotor.rs`, which says why they fit.
fn geometric() -> AttitudeController<f64> {
    let gains = AttitudeGains {
        attitude: 3.0,
        rate: 0.5,
    };
    let inertia = Matrix3::from_diagonal(&Vector3::new(0.0217, 0.0217, 0.0400));
    AttitudeController::new(gains, inertia, spare_torque()).unwrap()
}

/// The same gains, and an integral.
fn pid() -> PidAttitude {
    let gains = Gains::parallel(0.5, 0.5, 0.0).unwrap();
    PidAttitude::new(seconds(0.5 / 3.0), spare_torque().map(|limit| Pid::new(gains, limit))).unwrap()
}

/// How far ahead the vehicle aims, in metres: the way of 1.25 s.
const LOOKAHEAD: f64 = 1.25 * SPEED;

fn line_of_sight() -> LineOfSight<f64> {
    LineOfSight::new(LOOKAHEAD).unwrap()
}

// A flight.

/// The world, and an autopilot that flies in it.
struct Flight<E, L, A, V: Vehicle> {
    world: World,
    autopilot: Autopilot<E, L, A, V>,
}

/// What is true at one moment of a flight, and what the autopilot makes of it.
struct Moment {
    time: Micros,
    /// North, east and down on the plane, in metres.
    position: Vector3<f64>,
    /// Above the ellipsoid, in metres.
    height: f64,
    output: Output<[AngularVelocity; 4]>,
}

impl<E, L, A, V> Flight<E, L, A, V>
where
    E: Estimator,
    L: CourseLaw,
    A: AttitudeLaw,
    V: Vehicle<Actuators = [AngularVelocity; 4], Command: FromPath>,
{
    /// An autopilot of these parts, in `world`.
    fn new(world: World, estimator: E, path_law: L, attitude_law: A, vehicle: V) -> Self {
        let max_course_rate = AngularVelocity::new::<angular_velocity::radian_per_second>(1.0);
        let follower = PathFollower::new(path_law, max_course_rate).unwrap();
        let config = AutopilotConfig {
            plane: plane(),
            start_actuators: [hover_speed(); 4],
            samples_per_command: 5,
        };
        let autopilot = Autopilot::new(estimator, follower, attitude_law, vehicle, config).unwrap();
        Self { world, autopilot }
    }

    fn follow(&mut self, leg: Leg) {
        self.autopilot.follow(leg, meters_per_second(SPEED)).unwrap();
    }

    /// Flies until the next IMU sample. `change` may change the events of the sensors before the autopilot gets them.
    fn step_with(&mut self, change: impl FnOnce(&mut Vec<SensorEvent>)) -> Moment {
        let mut events = Vec::new();
        while let Some(mut event) = self.world.next().unwrap() {
            if let SensorSample::Mag(sample) = &mut event.sample {
                sample.sigma = told_mag_noise();
            }
            events.push(event);
        }
        change(&mut events);
        let time = self.world.time();
        let output = self.autopilot.step(time, &events, &mut |_| {});

        let position = self.world.state().position;
        let moment = Moment {
            time,
            position: plane().to_local(&position).get::<length::meter>(),
            height: Geodetic::from_ecef(&position).unwrap().height().get::<length::meter>(),
            output,
        };
        self.world.command(&output.actuators).unwrap();
        self.world.advance(Micros(time.0.saturating_add(SAMPLE.0))).unwrap();
        moment
    }

    fn step(&mut self) -> Moment {
        self.step_with(|_| {})
    }

    /// All moments of the next `duration` seconds.
    fn fly(&mut self, duration: usize) -> Vec<Moment> {
        let samples = duration.saturating_mul(SAMPLES_PER_SECOND);
        (0..samples).map(|_| self.step()).collect()
    }

    /// All moments until the end of the leg, which must come within 100 s.
    fn fly_to_the_end(&mut self) -> Vec<Moment> {
        let mut moments = Vec::new();
        loop {
            let moment = self.step();
            let remaining = moment.output.status.setpoint.and_then(|setpoint| setpoint.remaining);
            moments.push(moment);
            if remaining.is_some_and(|way| way <= meters(0.0)) {
                return moments;
            }
            assert!(moments.len() < 100 * SAMPLES_PER_SECOND, "the leg doesn't end");
        }
    }
}

/// The flight of a minute and more along one leg, which must stay within the limits, and in which no part may fail.
fn check_leg<E, L, A>(name: &str, estimator: fn(&World) -> E, path_law: L, attitude_law: A, leg: Leg)
where
    E: Estimator,
    L: CourseLaw,
    A: AttitudeLaw,
{
    let world = world(1);
    let estimator = estimator(&world);
    let mut flight = Flight::new(world, estimator, path_law, attitude_law, x500());
    flight.follow(leg);
    let moments = flight.fly(80);
    assert_all_healthy(&moments);
    check_limits(name, &moments, |_| leg);
    // It has got ahead at 5 m/s for 80 s, less the second in which it sets off.
    if let Leg::Line { from, .. } = leg {
        let way = moments.last().unwrap().position.xy() - ground(&from);
        assert!((way.norm() - 400.0).abs() < 10.0, "{name}: {way}");
    }
}

/// Checks that the vehicle has stayed at its leg, `leg` being the one of each moment.
fn check_limits(name: &str, moments: &[Moment], leg: impl Fn(&Moment) -> Leg) {
    let cross_track = rms(moments.iter().map(|moment| cross_track(&leg(moment), &moment.position)));
    let height = rms(moments
        .iter()
        .map(|moment| moment.height - height_of(&leg(moment), &moment.position)));
    println!("{name}: {cross_track:.2} m from the leg, {height:.2} m in height");
    assert!(cross_track < CROSS_TRACK_LIMIT, "{name}: {cross_track}");
    assert!(height < HEIGHT_LIMIT, "{name}: {height}");
}

fn assert_all_healthy(moments: &[Moment]) {
    for moment in moments {
        assert_healthy(&moment.output.status);
    }
}

fn assert_healthy(status: &Status) {
    let healthy = Status {
        setpoint: status.setpoint,
        ..Status::default()
    };
    assert_eq!(*status, healthy);
}

fn rms(numbers: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = numbers.len() as f64;
    (numbers.map(|number| number * number).sum::<f64>() / count).sqrt()
}

fn point(north: f64, east: f64, height: f64) -> PathPoint {
    PathPoint {
        north: meters(north),
        east: meters(east),
        height: meters(height),
    }
}

/// North and east, in metres.
fn ground(point: &PathPoint) -> Vector2<f64> {
    Vector2::new(point.north.get::<length::meter>(), point.east.get::<length::meter>())
}

/// How far `position` is from `leg` over the ground, in metres.
fn cross_track(leg: &Leg, position: &Vector3<f64>) -> f64 {
    match leg {
        Leg::Line { from, to } => {
            let along = (ground(to) - ground(from)).normalize();
            along.perp(&(position.xy() - ground(from)))
        }
        Leg::Orbit { center, radius, .. } => (position.xy() - ground(center)).norm() - radius.get::<length::meter>(),
    }
}

/// The height that `leg` has beside `position`, in metres.
fn height_of(leg: &Leg, position: &Vector3<f64>) -> f64 {
    match leg {
        Leg::Line { from, to } => {
            let way = ground(to) - ground(from);
            let part = (position.xy() - ground(from)).dot(&way) / way.norm_squared();
            let climb = (to.height - from.height).get::<length::meter>();
            from.height.get::<length::meter>() + part.clamp(0.0, 1.0) * climb
        }
        Leg::Orbit { center, .. } => center.height.get::<length::meter>(),
    }
}

/// 500 m to the north-east, on which the vehicle climbs by 50 m.
fn climb() -> Leg {
    Leg::Line {
        from: point(0.0, 0.0, 250.0),
        to: point(400.0, 300.0, 300.0),
    }
}

/// An orbit on which the vehicle starts, flown at a quarter of a turn in 6 s.
fn orbit(turn: Turn) -> Leg {
    Leg::Orbit {
        center: point(20.0, 0.0, 250.0),
        radius: meters(20.0),
        turn,
    }
}

#[test]
fn it_follows_a_climbing_line_with_an_ekf_and_with_a_ukf() {
    check_leg("EKF", |world| ins(ekf, world), line_of_sight(), geometric(), climb());
    check_leg("UKF", |world| ins(ukf, world), line_of_sight(), geometric(), climb());
}

#[test]
fn it_flies_round_an_orbit_either_way() {
    let vector_field = VectorField::new(FRAC_PI_3, 1.0 / LOOKAHEAD).unwrap();
    check_leg(
        "VectorField, PID",
        |world| ins(ekf, world),
        vector_field,
        pid(),
        orbit(Turn::Right),
    );
    let integral = IntegralLineOfSight::new(LOOKAHEAD, 0.15 * SPEED).unwrap();
    check_leg(
        "IntegralLineOfSight",
        |world| ins(ekf, world),
        integral,
        geometric(),
        orbit(Turn::Left),
    );
}

/// Its course is the one that the vehicle has, so this shows that the velocity goes along the leg and not along the
/// course. Otherwise the vehicle swings across the leg, and gets only 373 m ahead instead of 400 m.
#[test]
fn it_follows_a_line_with_pure_pursuit() {
    let pure_pursuit = PurePursuit::new(3.0 * SPEED).unwrap();
    check_leg(
        "PurePursuit",
        |world| ins(ekf, world),
        pure_pursuit,
        geometric(),
        climb(),
    );
}

/// 100 m to the north, and then to the east.
///
/// At the corner the velocity along the first leg is 5 m/s too much. The vehicle brakes with up to 1 g at its largest
/// tilt of 45 degrees, so it needs at least 1.3 m for it.
#[test]
fn it_goes_round_a_corner_between_two_legs() {
    let corner = point(100.0, 0.0, 250.0);
    let to_the_north = Leg::Line {
        from: point(0.0, 0.0, 250.0),
        to: corner,
    };
    let to_the_east = Leg::Line {
        from: corner,
        to: point(100.0, 200.0, 250.0),
    };

    let world = world(1);
    let estimator = ins(ekf, &world);
    let mut flight = Flight::new(world, estimator, line_of_sight(), geometric(), x500());
    flight.follow(to_the_north);
    let mut moments = flight.fly_to_the_end();
    let turned_at = moments.last().unwrap().time;
    // 100 m at 5 m/s, and the second in which it sets off.
    assert!((turned_at.as_seconds() - 20.5).abs() < 1.5, "{turned_at:?}");

    flight.follow(to_the_east);
    moments.extend(flight.fly(40));
    assert_all_healthy(&moments);
    check_limits("corner", &moments, |moment| {
        if moment.time <= turned_at {
            to_the_north
        } else {
            to_the_east
        }
    });
    let end = moments.last().unwrap().position;
    assert!((end.y - 200.0).abs() < 10.0, "{end}");
}

/// A point that stands still, 250 m above the ellipsoid, with the nose to the east. Up to 100 m from the origin, the
/// plane is less than 1 mm above that height.
fn hover_at(north: f64, east: f64) -> TrajectoryPoint {
    TrajectoryPoint {
        position: Vec3::north_east_down::<length::meter>(north, east, -50.0),
        velocity: Vec3::zeros(),
        acceleration: Vec3::zeros(),
        heading: Angle::new::<angle::degree>(90.0),
    }
}

/// Checks that the vehicle has stayed at the point of [`hover_at`].
fn check_hover(name: &str, moments: &[Moment], north: f64, east: f64) {
    let place = Vector2::new(north, east);
    let distance = rms(moments.iter().map(|moment| (moment.position.xy() - place).norm()));
    let height = rms(moments.iter().map(|moment| moment.height - 250.0));
    println!("{name}: {distance:.2} m from its place, {height:.2} m in height");
    assert!(distance < CROSS_TRACK_LIMIT, "{name}: {distance}");
    assert!(height < HEIGHT_LIMIT, "{name}: {height}");
}

#[test]
fn it_holds_its_height_and_its_place() {
    let world = world(1);
    let estimator = ins(ekf, &world);
    let mut flight = Flight::new(world, estimator, line_of_sight(), geometric(), x500());
    flight.autopilot.command(hover_at(0.0, 0.0));
    let moments = flight.fly(60);
    assert_all_healthy(&moments);
    check_hover("hover", &moments, 0.0, 0.0);
}

/// 100 m to the north, 20 s in the same place, and back to the south-west.
#[test]
fn it_hovers_between_two_legs() {
    let corner = point(100.0, 0.0, 250.0);
    let there = Leg::Line {
        from: point(0.0, 0.0, 250.0),
        to: corner,
    };
    let back = Leg::Line {
        from: corner,
        to: point(0.0, -100.0, 250.0),
    };
    let world = world(1);
    let estimator = ins(ekf, &world);
    let path_law = IntegralLineOfSight::new(LOOKAHEAD, 0.15 * SPEED).unwrap();
    let mut flight = Flight::new(world, estimator, path_law, geometric(), x500());

    flight.follow(there);
    let moments = flight.fly_to_the_end();
    assert_all_healthy(&moments);
    check_limits("there", &moments, |_| there);

    flight.autopilot.command(hover_at(100.0, 0.0));
    let moments = flight.fly(20);
    assert_all_healthy(&moments);
    check_hover("hover between the legs", &moments, 100.0, 0.0);

    flight.follow(back);
    let moments = flight.fly_to_the_end();
    assert_all_healthy(&moments);
    check_limits("back", &moments, |_| back);
}

#[test]
fn two_flights_with_the_same_seed_give_the_same_bytes() {
    let bytes = |seed| -> Vec<u64> {
        let world = world(seed);
        let estimator = ins(ekf, &world);
        let mut flight = Flight::new(world, estimator, line_of_sight(), geometric(), x500());
        flight.follow(climb());
        let moments = flight.fly(20);
        let numbers = moments.iter().flat_map(|moment| {
            let speeds = moment.output.actuators.map(|speed| speed.value);
            speeds.into_iter().chain(moment.position.data.0[0])
        });
        numbers.map(f64::to_bits).collect()
    };
    assert_eq!(bytes(1), bytes(1));
    assert_ne!(bytes(1), bytes(2));
}

/// A part that fails for as long as its switch is on, and works like the one inside it otherwise.
struct Unreliable<P> {
    part: P,
    fails: Rc<Cell<bool>>,
    /// The events that came while it failed, if it is an estimator.
    missed: Vec<SensorEvent>,
}

impl<P> Unreliable<P> {
    fn new(part: P, fails: &Rc<Cell<bool>>) -> Self {
        Self {
            part,
            fails: Rc::clone(fails),
            missed: Vec::new(),
        }
    }

    fn check<E>(&self, error: E) -> Result<(), E> {
        if self.fails.get() { Err(error) } else { Ok(()) }
    }
}

const PART_ERROR: ControlError = ControlError::NotConverged;

/// While it fails it falls behind: it takes the events, but its solution gets old. Afterwards it catches up.
impl<E: Estimator> Estimator for Unreliable<E> {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.missed.push(*event);
        if self.fails.get() {
            return Ok(());
        }
        self.missed
            .drain(..)
            .try_for_each(|event| self.part.handle(&event, report))
    }

    fn solution(&self) -> NavSolution {
        self.part.solution()
    }
}

impl<A: AttitudeLaw> Controller for Unreliable<A> {
    type Scalar = f64;
    type Setpoint = AttitudeReference<f64>;
    type Measurement = AttitudeState<f64>;
    type Output = Vector3<f64>;

    fn update(
        &mut self,
        wanted: &AttitudeReference<f64>,
        now: &AttitudeState<f64>,
        elapsed: f64,
    ) -> Result<Vector3<f64>, ControlError> {
        self.check(PART_ERROR)?;
        self.part.update(wanted, now, elapsed)
    }

    fn reset(&mut self) {
        self.part.reset();
    }
}

impl<A: AttitudeLaw> AttitudeLaw for Unreliable<A> {
    fn hold(&mut self, missing: &Vec3<Body, TorqueVector>) {
        self.part.hold(missing);
    }
}

impl<V: Vehicle> Vehicle for Unreliable<V> {
    type Command = V::Command;
    type Actuators = V::Actuators;

    fn attitude_and_thrust(
        &mut self,
        command: &V::Command,
        now: &FlightState,
        elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault> {
        self.check(PART_ERROR)?;
        self.part.attitude_and_thrust(command, now, elapsed)
    }

    fn allocate(&mut self, demand: &TorqueThrust, now: &FlightState) -> Result<Allocated<V::Actuators>, ControlFault> {
        self.check(PART_ERROR)?;
        self.part.allocate(demand, now)
    }
}

/// When a part starts to fail: just after the first command that knows of the fix of this second. The fix has moved the
/// estimate, so the vehicle has begun to turn to another attitude.
const FAILS_FROM: Micros = Micros(15_024_000);
const FAILS_UNTIL: Micros = Micros(15_074_000);
/// The first command after it. Only then does the status know that the vehicle works again.
const HEALTHY_FROM: Micros = Micros(15_080_000);
const COMPARED_UNTIL: Micros = Micros(20_024_000);

/// The status at the last step at which the part fails, and the positions from the first one until 5 s later.
fn fly_with_a_failure<E, A, V>(
    world: World,
    estimator: E,
    attitude_law: A,
    vehicle: V,
    fails: &Cell<bool>,
) -> (Status, Vec<Vector3<f64>>)
where
    E: Estimator,
    A: AttitudeLaw,
    V: Vehicle<Actuators = [AngularVelocity; 4], Command: FromPath>,
{
    let mut flight = Flight::new(world, estimator, line_of_sight(), attitude_law, vehicle);
    flight.follow(climb());
    let mut last_failure = Status::default();
    let mut positions = Vec::new();
    while flight.world.time() < COMPARED_UNTIL {
        let failing = (FAILS_FROM..FAILS_UNTIL).contains(&flight.world.time());
        fails.set(failing);
        let moment = flight.step();
        if failing {
            last_failure = moment.output.status;
        } else if !(FAILS_UNTIL..HEALTHY_FROM).contains(&moment.time) {
            assert_healthy(&moment.output.status);
        }
        if moment.time >= FAILS_FROM {
            positions.push(moment.position);
        }
    }
    (last_failure, positions)
}

/// Checks that the two flights are never farther apart than `limit`, in metres, but not the same.
fn check_distance(name: &str, positions: &[Vector3<f64>], undisturbed: &[Vector3<f64>], limit: f64) {
    let distances = positions
        .iter()
        .zip(undisturbed)
        .map(|(position, expected)| (position - expected).norm());
    let largest = distances.fold(0.0, f64::max);
    println!("{name}: {largest:.4} m away");
    assert!(largest > 0.0 && largest < limit, "{name}: {largest}");
}

/// How far a failure of 50 ms may take the vehicle from the flight without it, in metres. The test below calculates it.
const FAILURE_LIMIT: f64 = 0.03;

/// Any of these failures leaves the rotors at their speeds for 13 samples, 52 ms. A flight of the same seed without a
/// failure shows what that changes.
///
/// A fix moves the estimate by about 0.14 m, for which the vehicle wants 0.14 / (0.6 * 0.2) = 1.2 m/s^2, or 7 degrees
/// of tilt. The torque for that is 3 N m/rad * 0.12 = 0.37 N m, and it turns the vehicle at 17 rad/s^2. If it stays for
/// 52 ms, that makes 0.88 rad/s and 0.023 rad too much. The attitude control, critically damped at 11.8 rad/s, takes
/// them back. Until then their integral is 0.88 / 11.8^2 + 2 * 0.023 / 11.8 = 0.010 rad s, and gravity makes 0.10 m/s
/// of it. The position control, at 2.9 rad/s and with a damping of 0.87, lets that become 0.015 m. The limit is twice
/// that, since a fix may move the estimate by two standard deviations.
#[test]
fn a_part_that_fails_for_50_ms_does_not_disturb_the_flight() {
    let fails = Rc::new(Cell::new(false));
    let new_world = || world(1);
    let new_ins = |world: &World| ins(ekf, world);

    let world = new_world();
    let estimator = new_ins(&world);
    let (_, undisturbed) = fly_with_a_failure(world, estimator, geometric(), x500(), &Cell::new(false));
    let check = |name: &str, positions: &[Vector3<f64>]| check_distance(name, positions, &undisturbed, FAILURE_LIMIT);
    let failure = |since, fault| Some(Failure { since, fault });

    let world = new_world();
    let estimator = Unreliable::new(new_ins(&world), &fails);
    let (status, positions) = fly_with_a_failure(world, estimator, geometric(), x500(), &fails);
    check("estimator", &positions);
    let too_old = NavError::TimeMismatch {
        expected: Micros(15_072_000),
        found: Micros(15_020_000),
    };
    assert_eq!(status.estimator, failure(FAILS_FROM, too_old.into()));

    let world = new_world();
    let estimator = new_ins(&world);
    let attitude_law = Unreliable::new(geometric(), &fails);
    let (status, positions) = fly_with_a_failure(world, estimator, attitude_law, x500(), &fails);
    check("attitude law", &positions);
    assert_eq!(status.attitude, failure(FAILS_FROM, PART_ERROR.into()));

    let world = new_world();
    let estimator = new_ins(&world);
    let vehicle = Unreliable::new(x500(), &fails);
    let (status, positions) = fly_with_a_failure(world, estimator, geometric(), vehicle, &fails);
    check("vehicle", &positions);
    // The first command after 15.024 s is due at 15.040 s.
    assert_eq!(status.command, failure(Micros(15_040_000), PART_ERROR.into()));
    assert_eq!(status.allocation, failure(FAILS_FROM, PART_ERROR.into()));
}

/// An event that the estimator refuses changes nothing in it, and the IMU sample after it still counts. So the
/// actuators must do the same as without the event.
#[test]
fn an_event_that_the_estimator_refuses_does_not_stop_control() {
    let new_flight = || {
        let world = world(1);
        let estimator = ins(ekf, &world);
        let mut flight = Flight::new(world, estimator, line_of_sight(), geometric(), x500());
        flight.follow(climb());
        flight
    };
    let (mut flight, mut undisturbed) = (new_flight(), new_flight());
    flight.fly(10);
    undisturbed.fly(10);
    let since = flight.world.time();
    for _ in 0..250 {
        let now = flight.world.time();
        let sample = SensorSample::Baro(BaroSample {
            pressure: pascals(100_000.0),
            sigma: pascals(0.0),
        });
        let refused = SensorEvent {
            measured_at: now,
            available_at: now,
            sample,
        };
        let moment = flight.step_with(|events| events.insert(0, refused));
        let fault = ControlFault::Navigation(NavError::Invalid {
            what: "barometer sigma",
        });
        assert_eq!(moment.output.status.estimator, Some(Failure { since, fault }));
        assert_eq!(moment.output.actuators, undisturbed.step().output.actuators);
    }
    assert_healthy(&flight.step().output.status);
}

/// Where the vehicle is during the climb, until [`COMPARED_UNTIL`]. From [`FAILS_FROM`] to `until`, `change` changes
/// the events of each step. No part may fail outside of that time.
fn fly_with_changed_events(until: Micros, change: fn(&mut Vec<SensorEvent>)) -> Vec<Vector3<f64>> {
    let world = world(1);
    let estimator = ins(ekf, &world);
    let mut flight = Flight::new(world, estimator, line_of_sight(), geometric(), x500());
    flight.follow(climb());
    let mut positions = Vec::new();
    while flight.world.time() < COMPARED_UNTIL {
        let moment = if (FAILS_FROM..until).contains(&flight.world.time()) {
            flight.step_with(change)
        } else {
            let moment = flight.step();
            assert_healthy(&moment.output.status);
            moment
        };
        positions.push(moment.position);
    }
    positions
}

fn lose_imu_sample(events: &mut Vec<SensorEvent>) {
    events.retain(|event| !matches!(event.sample, SensorSample::Imu(_)));
}

fn spoil_imu_sample(events: &mut Vec<SensorEvent>) {
    for event in events {
        if let SensorSample::Imu(increment) = &mut event.sample {
            increment.angle = increment.angle * f64::NAN;
        }
    }
}

fn stamp_imu_sample_with_the_future(events: &mut Vec<SensorEvent>) {
    for event in events {
        if matches!(event.sample, SensorSample::Imu(_)) {
            event.measured_at = Micros(60_000_000);
        }
    }
}

/// The rotors keep their speeds until the next sample, and the estimate goes on at its last velocity and attitude. The
/// limit has two parts:
///
/// - The motion that is lost. After a usual fix the vehicle wants 1.2 m/s^2, and its torque turns it at 17 rad/s^2, as
///   calculated above. In 4 ms that makes 0.005 m/s and 17 * 0.004^2 / 2 = 0.00014 rad. The next fix is up to 1 s away,
///   and until then they become 0.005 + 9.8 * 0.00014 / 2 = 0.006 m. A fix of two standard deviations makes it twice
///   that.
/// - The next fix. [`Coast`](strapdown::Coast) has noise for gaps of a second, 5 m/s^2 per root hertz. After 4 ms of
///   it, the filter is unsure of its velocity by 0.3 m/s, and takes that of the fix, which is off by 0.1 m/s in each
///   direction. Until the fix after that, this makes 0.1 m, and 3 standard deviations are 0.3 m.
#[test]
fn one_bad_or_missing_imu_sample_moves_the_vehicle_by_a_third_of_a_metre_at_most() {
    const LIMIT: f64 = 2.0 * 0.006 + 0.3;
    let undisturbed = fly_with_changed_events(FAILS_FROM, lose_imu_sample);
    let next_sample = Micros(15_028_000);
    for (name, change) in [
        ("missing", lose_imu_sample as fn(&mut Vec<SensorEvent>)),
        ("NaN", spoil_imu_sample),
        ("from the future", stamp_imu_sample_with_the_future),
    ] {
        check_distance(name, &fly_with_changed_events(next_sample, change), &undisturbed, LIMIT);
    }
}

/// As with one sample, but for 40 ms:
///
/// - The motion that is lost makes 0.05 m/s and 17 * 0.04^2 / 2 = 0.014 rad. Until the next fix they become
///   0.05 + 9.8 * 0.014 / 2 = 0.12 m, and twice that after a fix of two standard deviations.
/// - The filter is unsure of its velocity by 1 m/s, and takes that of the next fix. This makes 0.3 m again.
#[test]
fn ten_missing_imu_samples_in_a_row_move_the_vehicle_by_half_a_metre_at_most() {
    const LIMIT: f64 = 2.0 * 0.12 + 0.3;
    let undisturbed = fly_with_changed_events(FAILS_FROM, lose_imu_sample);
    let ten_samples_later = Micros(15_064_000);
    let positions = fly_with_changed_events(ten_samples_later, lose_imu_sample);
    check_distance("ten missing", &positions, &undisturbed, LIMIT);
}
