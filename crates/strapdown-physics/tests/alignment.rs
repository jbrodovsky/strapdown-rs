//! What a vehicle finds out about itself, checked against the truth of simulated ones: whether it stands, the state it
//! starts from, and what it can trust once it flies.
//!
//! The sensors and their errors are those of the flights in `aiding.rs`.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::f64::consts::{PI, TAU};
use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::consistency::{chi_squared_bounds, projected_nees};
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::nalgebra::{SMatrix, SVector, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, time, velocity,
};
use strapdown::{
    AccelBiasWalk, Alignment, AlignmentConfig, BaroBiasWalk, BiasSigmas, Doubt, Estimator, Geodetic, GyroBiasWalk,
    HealthLimits, ImuIncrement, Ins, InsConfig, InsFilter, InsNoise, LatitudeLongitude, MagBiasWalk, MagneticField,
    MeasurementKind, Micros, Missing, Movement, NavHealth, NavQuantity, NavState19, Ned, RollPitchHeading, Rot,
    SensorEvent, SensorSample, Standstill, StartBiases, StartSigmas, StartState, StatedHeading, Vec3, pressure_height,
    standard_atmosphere,
};
use strapdown_physics::{
    Aerosonde, AirRelative, Airframe, BaroErrors, BodyState, Earth, Environment, FixedWingActuators, FlightDynamics,
    GnssErrors, Ground, ImuErrors, Launcher, LocalMotion, MagErrors, Multirotor, PrescribedMotion,
    RollPitchHeadingRate, SensorErrors, SensorSuite, Trajectory, Truth, Weave, Wind,
};

/// The time between two looks at the sensors. The IMU measures at every second one, and the others between them.
const TICK: Micros = Micros(5_000);
const IMU_INTERVAL: Micros = Micros(10_000);
/// The step of a simulated vehicle.
const STEP: Micros = Micros(1_000);
const SECOND: Micros = Micros(1_000_000);

fn seconds(number: u32) -> Micros {
    Micros::from_seconds(f64::from(number)).unwrap()
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn microteslas(number: f64) -> MagneticFluxDensity {
    MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(number)
}

fn somewhere() -> LatitudeLongitude {
    LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    }
}

fn origin() -> Geodetic {
    Geodetic::new(somewhere(), meters(100.0)).unwrap()
}

/// The Earth's field at [`origin`], about: 21 uT along the ground, and a dip of 64 degrees.
fn earth_field() -> Vec3<Ned, MagneticField> {
    Vec3::north_east_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0)
}

// The sensors.

/// The deviations of the biases that the sensors have, which the filter and the alignment are told.
fn biases() -> BiasSigmas {
    BiasSigmas {
        accel: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        baro: height_bias(-baro_errors().bias),
        mag: microteslas(1.0),
    }
}

/// A barometer that is off by the weather: by 5 hPa, which are 42 m, with a day in which it changes.
fn baro_errors() -> BaroErrors {
    BaroErrors {
        noise: Pressure::new::<pressure::pascal>(2.0),
        bias: Pressure::new::<pressure::pascal>(500.0),
        bias_time_constant: Time::new::<time::hour>(24.0),
        limit: Pressure::new::<pressure::pascal>(125_000.0),
        interval: Micros(40_000),
        first_at: TICK,
        delay: Micros(0),
    }
}

fn sensor_errors() -> SensorErrors {
    SensorErrors {
        gnss: Some(GnssErrors {
            position_ned: [1.5, 1.5, 3.0].map(meters),
            velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
            interval: SECOND,
            first_at: Micros(1_005_000),
            lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.1, -0.2),
        }),
        baro: Some(baro_errors()),
        mag: Some(MagErrors {
            noise: microteslas(0.5),
            bias: biases().mag,
            bias_time_constant: Time::new::<time::hour>(1_000.0),
            limit: microteslas(4_900.0),
            interval: Micros(100_000),
            first_at: Micros(15_000),
            delay: Micros(0),
        }),
        ..SensorErrors::new(ImuErrors {
            accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
            gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
            accel_turn_on: biases().accel,
            gyro_turn_on: biases().gyro,
            ..ImuErrors::bmi088().with_vibration(5.0)
        })
    }
}

/// How far the height that a barometer gives at [`origin`] is off if its pressure is off by `bias`. A pressure that is
/// too high gives a height that is too low.
fn height_bias(bias: Pressure) -> Length {
    height_bias_at(&origin(), bias)
}

fn height_bias_at(place: &Geodetic, bias: Pressure) -> Length {
    let truth = standard_atmosphere(place.height()).unwrap().pressure;
    pressure_height(truth + bias).unwrap() - place.height()
}

/// The noise that was simulated.
fn noise() -> InsNoise {
    let imu = sensor_errors().imu;
    // What the documentation of `ReadingErrors` says about a bias that a filter takes for a random walk.
    let per_root_second = (2.0 / baro_errors().bias_time_constant.get::<time::second>()).sqrt();
    InsNoise {
        accel: imu.accel_noise,
        gyro: imu.gyro_noise,
        accel_bias: imu.accel_bias_walk,
        gyro_bias: imu.gyro_bias_walk,
        baro_bias: BaroBiasWalk::per_root_second::<length::meter>(biases().baro.value * per_root_second),
        // Nothing changes the bias of the magnetometer here.
        mag_bias: MagBiasWalk::from_si(0.0),
    }
}

/// The settings of the filter: what was simulated, and the defaults for the rest.
fn ins_config() -> InsConfig {
    InsConfig {
        gnss_lever_arm: sensor_errors().gnss.unwrap().lever_arm,
        magnetic_field: Some(earth_field()),
        ..InsConfig::new(noise())
    }
}

// The vehicles.

/// Something whose motion is known.
trait World {
    /// Goes on until `time`, and returns the state there.
    fn go_on(&mut self, time: Micros) -> BodyState;

    /// What an IMU without errors measures from `from` until `to`, which is where the world is.
    fn increment(&mut self, from: Micros, to: Micros) -> ImuIncrement;
}

impl<M: Trajectory> World for PrescribedMotion<M> {
    fn go_on(&mut self, time: Micros) -> BodyState {
        let state = self.truth(time);
        BodyState {
            position: state.position,
            velocity: state.velocity,
            attitude: state.attitude,
            rate: self.angular_rate(time),
        }
    }

    fn increment(&mut self, from: Micros, to: Micros) -> ImuIncrement {
        Self::increment(self, from, to)
    }
}

/// A simulated vehicle, and what its motors and surfaces do at each time.
struct Simulated<F: Airframe<4>> {
    dynamics: FlightDynamics<F, 4>,
    actuators: fn(Micros) -> F::Actuators,
    /// When it is launched, if it waits on a launcher.
    launch: Option<Micros>,
}

impl<F: Airframe<4>> World for Simulated<F> {
    fn go_on(&mut self, time: Micros) -> BodyState {
        while self.dynamics.time() < time {
            if self.launch == Some(self.dynamics.time()) {
                self.dynamics.launch().unwrap();
            }
            let actuators = (self.actuators)(self.dynamics.time());
            self.dynamics.step(&actuators, STEP).unwrap();
        }
        *self.dynamics.state()
    }

    fn increment(&mut self, _: Micros, _: Micros) -> ImuIncrement {
        self.dynamics.take_increment().unwrap()
    }
}

/// A day without wind.
fn calm() -> Environment {
    Environment {
        earth: Earth::wgs84(),
        wind: Wind::Calm,
        magnetic_field: earth_field(),
    }
}

fn rotors_at(speed: f64) -> [AngularVelocity; 4] {
    [AngularVelocity::new::<angular_velocity::radian_per_second>(speed); 4]
}

/// An x500 on its feet, whose rotors turn as fast as `rotors` says, in rad/s.
fn x500_on_grass(rotors: fn(Micros) -> [AngularVelocity; 4]) -> Simulated<Multirotor> {
    let (airframe, grass) = (Multirotor::x500().unwrap(), Ground::grass(origin().height()));
    let still = SVector::zeros();
    Simulated {
        dynamics: FlightDynamics::on_ground(airframe, calm(), grass, somewhere(), degrees(40.0), still, Micros(0))
            .unwrap(),
        actuators: rotors,
        launch: None,
    }
}

/// An Aerosonde on its belly and a wing tip, with a bank of 8.5 degrees.
fn aerosonde_on_grass() -> Simulated<Aerosonde> {
    let (airframe, grass) = (Aerosonde::new().unwrap(), Ground::grass(origin().height()));
    let still = SVector::zeros();
    Simulated {
        dynamics: FlightDynamics::on_ground(airframe, calm(), grass, somewhere(), degrees(-110.0), still, Micros(0))
            .unwrap(),
        actuators: |_| FixedWingActuators::default(),
        launch: None,
    }
}

/// An Aerosonde on a rail that points up by 15 degrees.
fn aerosonde_on_launcher(launch: Option<Micros>) -> Simulated<Aerosonde> {
    let launcher = Launcher {
        place: origin(),
        elevation: degrees(15.0),
        course: degrees(200.0),
        length: meters(3.0),
        speed: Velocity::new::<velocity::meter_per_second>(20.0),
    };
    let still = SVector::zeros();
    Simulated {
        dynamics: FlightDynamics::on_launcher(Aerosonde::new().unwrap(), calm(), launcher, still, Micros(0)).unwrap(),
        actuators: |_| FixedWingActuators::default(),
        launch,
    }
}

/// A vehicle that someone moves by hand.
#[derive(Clone, Copy)]
struct Moved {
    /// From when on.
    from: Micros,
    /// For how long.
    duration: Micros,
    /// How far, in m, along north, east and down.
    by: Vector3<f64>,
    /// By which angle about the vertical.
    turn: Angle,
}

impl Trajectory for Moved {
    fn at(&self, time: Time) -> LocalMotion {
        let duration = self.duration.as_seconds();
        let since = (time.get::<time::second>() - self.from.as_seconds()).clamp(0.0, duration);
        // The speed grows and falls as a swing of a cosine, so that the acceleration doesn't jump.
        let (sin, cos) = (TAU * since / duration).sin_cos();
        let moves = 0.0 < since && since < duration;
        let turn = if moves { self.turn } else { degrees(0.0) };
        LocalMotion {
            position: Vec3::from_si(self.by * (since / duration - sin / TAU)),
            velocity: Vec3::from_si(self.by * ((1.0 - cos) / duration)),
            acceleration: Vec3::from_si(self.by * (TAU * sin / duration / duration)),
            attitude: RollPitchHeading {
                roll: degrees(2.0),
                pitch: degrees(-3.0),
                heading: degrees(70.0) + self.turn * (since / duration),
            },
            attitude_rate: RollPitchHeadingRate {
                heading: (turn / self.duration.as_time()).into(),
                ..RollPitchHeadingRate::default()
            },
        }
    }
}

/// The ways in which a vehicle rests in these tests.
fn poses() -> [fn() -> Box<dyn World>; 3] {
    [
        || Box::new(x500_on_grass(|_| rotors_at(0.0))),
        || Box::new(aerosonde_on_grass()),
        || Box::new(aerosonde_on_launcher(None)),
    ]
}

/// A vehicle with its sensors.
struct Rig {
    world: Box<dyn World>,
    sensors: SensorSuite,
    /// What steel or a current nearby adds to the Earth's field.
    nearby: Vec3<Ned, MagneticField>,
    time: Micros,
}

impl Rig {
    fn new(world: Box<dyn World>, seed: u64) -> Self {
        Self::with_sensors(world, &sensor_errors(), seed)
    }

    fn with_sensors(world: Box<dyn World>, errors: &SensorErrors, seed: u64) -> Self {
        Self {
            world,
            sensors: SensorSuite::new(*errors, seed).unwrap(),
            nearby: Vec3::zeros(),
            time: Micros(0),
        }
    }

    /// Gives `handle` everything that the sensors measure from now until `end`.
    fn run(&mut self, end: Micros, mut handle: impl FnMut(&SensorEvent)) {
        while self.time < end {
            self.time = Micros(self.time.0.saturating_add(TICK.0));
            let state = self.world.go_on(self.time);
            let from = self.time.since(IMU_INTERVAL);
            let from = from.filter(|_| self.time.0.is_multiple_of(IMU_INTERVAL.0));
            let increment = from.map(|from| self.world.increment(from, self.time));
            self.sensors.sample(self.time, &self.seen(state), increment).unwrap();
            for event in &mut self.sensors {
                handle(&event);
            }
        }
    }

    /// What a filter without errors would have as its state now.
    fn truth(&mut self) -> NavState19<f64> {
        let state = self.world.go_on(self.time);
        let place = Geodetic::from_ecef(&state.position).unwrap();
        let (accel_bias, gyro_bias) = self.sensors.imu_biases();
        NavState19::new(state.position, state.velocity, state.attitude)
            .with_biases(accel_bias, gyro_bias)
            .with_baro_bias(height_bias_at(&place, self.sensors.baro_bias().unwrap()))
            .with_mag_bias(self.sensors.mag_bias().unwrap())
    }

    /// What the sensors see of a vehicle in `state`.
    fn seen(&self, state: BodyState) -> Truth {
        let place = Geodetic::from_ecef(&state.position).unwrap();
        Truth {
            state,
            air: AirRelative {
                velocity: state.attitude.inverse() * state.velocity,
                air: standard_atmosphere(place.height()).unwrap(),
            },
            magnetic_field: earth_field() + self.nearby,
            height_above_ground: place.height(),
        }
    }
}

/// A vehicle that rests, and then flies along `flight`, whose speed it reaches within 5 s.
struct AfterRest<M> {
    rest: Micros,
    flight: M,
}

impl<M: Trajectory> Trajectory for AfterRest<M> {
    fn at(&self, time: Time) -> LocalMotion {
        // All in SI units. The time of the flight goes by slowly at first: `pace` seconds in a second.
        let duration = 5.0;
        let since = (time.get::<time::second>() - self.rest.as_seconds()).max(0.0);
        let (sin, cos) = (PI * since.min(duration) / duration).sin_cos();
        let later = (since - duration).max(0.0);
        let flown = since.min(duration) / 2.0 - duration / TAU * sin + later;
        let pace = (1.0 - cos) / 2.0;
        let change_of_pace = if later > 0.0 { 0.0 } else { PI / duration / 2.0 * sin };
        let motion = self.flight.at(Time::new::<time::second>(flown));
        let rate = motion.attitude_rate;
        LocalMotion {
            position: motion.position,
            velocity: motion.velocity * pace,
            acceleration: motion.acceleration * (pace * pace) + Vec3::from_si(motion.velocity.si() * change_of_pace),
            attitude: motion.attitude,
            attitude_rate: RollPitchHeadingRate {
                roll: rate.roll * pace,
                pitch: rate.pitch * pace,
                heading: rate.heading * pace,
            },
        }
    }
}

/// The result of `run` for each seed below `runs`, on as many threads as the machine has.
fn every_seed<R: Send>(runs: u32, run: impl Fn(u64) -> R + Sync) -> Vec<R> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let run = &run;
    thread::scope(|scope| {
        // Every worker is started before the first is waited for.
        let mut workers = Vec::new();
        for first in 0..threads {
            let seeds = (0..u64::from(runs)).skip(first).step_by(threads);
            workers.push(scope.spawn(move || seeds.map(run).collect::<Vec<_>>()));
        }
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    })
}

const RUNS: u32 = 100;

// Whether it stands.

/// Runs `rig` until `end`. Returns when the answer of `standstill` changed.
fn watch(rig: &mut Rig, standstill: &mut Standstill, end: Micros) -> Vec<Micros> {
    let mut changes = Vec::new();
    rig.run(end, |event| {
        if let SensorSample::Imu(increment) = event.sample {
            let before = standstill.is_still();
            standstill.update(&increment).unwrap();
            if standstill.is_still() != before {
                changes.push(event.measured_at);
            }
        }
    });
    changes
}

fn default_standstill() -> Standstill {
    Standstill::new(Movement::limits(&noise(), &biases())).unwrap()
}

/// 42,000 looks at vehicles that rest. If each number goes over its limit once in a million looks, at most 0.2 looks go
/// wrong.
#[test]
fn a_vehicle_at_rest_is_found_to_stand_and_goes_on_standing() {
    for pose in poses() {
        for changes in every_seed(RUNS, |seed| {
            watch(&mut Rig::new(pose(), seed), &mut default_standstill(), seconds(30))
        }) {
            assert_eq!(changes, [seconds(2)]);
        }
    }
}

/// Nobody can count what happens once in a million looks. This counts what happens once in a hundred, with limits that
/// are made for that.
#[test]
fn chance_goes_over_a_limit_as_often_as_promised() {
    // The numbers that the squares are below with a probability of 99 %, over those of the default limits.
    let spread = (46.963_f64 / 77.188).sqrt();
    let limits = Movement::limits(&noise(), &biases());
    let over: Vec<[u32; 2]> = every_seed(RUNS, |seed| {
        let mut rig = Rig::new(Box::new(x500_on_grass(|_| rotors_at(0.0))), seed);
        let mut standstill = default_standstill();
        let mut over = [0; 2];
        // Every window once.
        for window in 1..=25 {
            watch(&mut rig, &mut standstill, seconds(2 * window));
            let movement = standstill.movement().unwrap();
            over[0] += u32::from(movement.accel_spread > limits.accel_spread * spread);
            over[1] += u32::from(movement.gyro_spread > limits.gyro_spread * spread);
        }
        over
    });
    // Of 2,500 windows 25, with a deviation of 5.
    for index in 0..2 {
        let count: u32 = over.iter().map(|over| over[index]).sum();
        assert!((10..=40).contains(&count), "{count}");
    }
}

/// How long after `from` a vehicle that stood until then is found to move, for each of [`RUNS`] seeds, sorted.
fn found_after(from: Micros, end: Micros, world: impl Fn() -> Box<dyn World> + Sync) -> Vec<Micros> {
    let mut found = every_seed(RUNS, |seed| {
        let changes = watch(&mut Rig::new(world(), seed), &mut default_standstill(), end);
        assert_eq!(changes[0], seconds(2), "seed {seed}");
        assert!(changes.len() > 1, "seed {seed}: it wasn't found");
        changes[1].since(from).unwrap()
    });
    found.sort();
    found
}

/// When the vehicles start to move. By then, an alignment is done.
const FROM: Micros = Micros(15_000_000);

/// Someone who moves the vehicle by hand, from [`FROM`] on.
fn moved(duration: Micros, by: [f64; 3], turn: f64) -> impl Fn() -> Box<dyn World> {
    let motion = Moved {
        from: FROM,
        duration,
        by: Vector3::from(by),
        turn: degrees(turn),
    };
    move || Box::new(PrescribedMotion::new(origin(), motion))
}

#[test]
fn a_push_a_lift_and_a_launch_are_found_at_once() {
    let block = Micros(200_000);
    let pushed_by_20_cm = found_after(FROM, seconds(16), moved(SECOND, [0.2, 0.0, 0.0], 0.0));
    assert_eq!(pushed_by_20_cm.last(), Some(&block));
    let lifted_by_1_m = found_after(FROM, seconds(17), moved(seconds(2), [0.0, 0.0, -1.0], 0.0));
    assert_eq!(lifted_by_1_m.last(), Some(&block));
    let launched = found_after(FROM, seconds(16), || Box::new(aerosonde_on_launcher(Some(FROM))));
    assert_eq!(launched.last(), Some(&block));
    let turned_by_a_degree = found_after(FROM, seconds(16), moved(SECOND, [0.0; 3], 1.0));
    assert!(turned_by_a_degree.last() <= Some(&seconds(1)), "{turned_by_a_degree:?}");
}

/// The rate is only a little over the limit of 0.42 degrees per second, so a gyroscope whose bias is against it hides it
/// for some time. The documentation of `standstill` has these numbers.
#[test]
fn a_turn_of_half_a_degree_per_second_is_found_within_seconds() {
    for turn in [30.0, -30.0] {
        let found = found_after(FROM, seconds(75), moved(seconds(60), [0.0; 3], turn));
        let (median, worst) = (found[found.len() / 2], found[found.len() - 1]);
        assert!(median <= seconds(2), "{median:?}");
        assert!(worst <= seconds(11), "{worst:?}");
    }
}

/// The rotors of an x500 carry it from 757 rad/s on.
#[test]
fn motors_that_idle_do_not_disturb_and_a_take_off_does() {
    let idling =
        || -> Box<dyn World> { Box::new(x500_on_grass(|time| rotors_at(if time < FROM { 0.0 } else { 400.0 }))) };
    let changes = every_seed(RUNS, |seed| {
        watch(&mut Rig::new(idling(), seed), &mut default_standstill(), seconds(20))
    });
    assert!(changes.iter().all(|changes| changes[..] == [seconds(2)]), "{changes:?}");
    let taking_off =
        || -> Box<dyn World> { Box::new(x500_on_grass(|time| rotors_at(if time < FROM { 0.0 } else { 800.0 }))) };
    let found = found_after(FROM, seconds(17), taking_off);
    assert!(found.last() <= Some(&Micros(400_000)), "{found:?}");
}

/// The simulated motors don't shake the vehicle. Here the IMU has four times the noise that the filter is told, as if
/// they did.
#[test]
fn a_vehicle_that_shakes_more_than_it_is_told_needs_higher_limits() {
    let errors = SensorErrors {
        imu: sensor_errors().imu.with_vibration(4.0),
        ..sensor_errors()
    };
    let on_grass = || Box::new(x500_on_grass(|_| rotors_at(400.0)));
    let limits = Movement::limits(&noise(), &biases());
    every_seed(RUNS, |seed| {
        let mut rig = Rig::with_sensors(on_grass(), &errors, seed);
        assert_eq!(watch(&mut rig, &mut default_standstill(), seconds(20)), []);
    });

    // Its user tells the limits what noise there is, and leaves that of the filter as it is.
    let shaken = InsNoise {
        accel: errors.imu.accel_noise,
        gyro: errors.imu.gyro_noise,
        ..noise()
    };
    let raised = Movement::limits(&shaken, &biases());
    assert!(raised.accel_spread > limits.accel_spread * 3.9);
    every_seed(RUNS, |seed| {
        let mut rig = Rig::with_sensors(on_grass(), &errors, seed);
        let mut standstill = Standstill::new(raised).unwrap();
        assert_eq!(watch(&mut rig, &mut standstill, seconds(20)), [seconds(2)]);
    });
}

// The state it starts from.

fn alignment(ins: InsConfig) -> Alignment {
    Alignment::new(ins, AlignmentConfig::new(&ins.noise, biases())).unwrap()
}

/// How far `start` is from the truth, each number over its standard deviation.
struct Errors {
    /// About north and about east.
    tilt: [f64; 2],
    heading: [f64; 1],
    gyro_bias: [f64; 3],
    /// Along north, east and down.
    position: [f64; 3],
    baro_bias: [f64; 1],
}

fn errors_of(start: &StartState, truth: &NavState19<f64>) -> Errors {
    let to_ned = origin().ned_to_ecef().inverse();
    let turn = to_ned.raw() * (start.attitude.raw() * truth.attitude.raw().inverse()).scaled_axis();
    let position = *(to_ned * (start.position - truth.position)).si();
    let gyro_bias = *(start.biases.gyro - truth.gyro_bias()).si();
    let sigmas = &start.sigmas;
    Errors {
        tilt: [turn.x, turn.y].map(|angle| angle / sigmas.tilt.value),
        heading: [turn.z / sigmas.heading.value],
        gyro_bias: <[f64; 3]>::from(gyro_bias).map(|rate| rate / sigmas.gyro_bias.value),
        position: <[f64; 3]>::from(position).map(|length| length / sigmas.position.value),
        baro_bias: [((start.biases.baro - truth.baro_bias().unwrap()) / sigmas.baro_bias).value],
    }
}

fn mean(values: impl IntoIterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.into_iter().collect();
    values.iter().sum::<f64>() / values.len() as f64
}

/// The mean over all `errors` of the square of what `part` takes from each.
fn mean_square(errors: &[Errors], part: impl Fn(&Errors) -> &[f64]) -> f64 {
    mean(errors.iter().flat_map(part).map(|error| error * error))
}

/// Checks that `found`, a mean of squares over their variances for `numbers` numbers in each of [`RUNS`] runs, is what
/// chance allows with a probability of 95 % if the variances are right.
fn assert_is_chance(found: f64, numbers: u32, what: &str) {
    let (low, high) = chi_squared_bounds(RUNS, numbers, 0.95).unwrap();
    let expected = low / f64::from(numbers)..=high / f64::from(numbers);
    assert!(expected.contains(&found), "{what}: {found} is not in {expected:?}");
}

/// The errors in each pose after 20 s, as deviations from the truth in standard deviations.
fn errors_at_rest(ins: InsConfig) -> [Vec<Errors>; 3] {
    poses().map(|pose| {
        let runs = every_seed(RUNS, |seed| {
            let mut rig = Rig::new(pose(), seed);
            let mut alignment = alignment(ins);
            rig.run(seconds(20), |event| alignment.handle(event).unwrap());
            let truth = rig.truth();
            alignment.start().ok().map(|start| errors_of(&start, &truth))
        });
        runs.into_iter().flatten().collect()
    })
}

/// Three are larger than the errors here on purpose, which the documentation of `align` explains.
///
/// - The position has the deviation of one fix, though the errors of these fixes average out, and that of the height
///   along all axes.
/// - So has the bias of the barometer that of one height.
/// - The heading allows for 5 uT that aren't here. The next test looks at it without them.
#[test]
fn every_deviation_is_as_large_as_the_errors_in_every_pose() {
    for errors in errors_at_rest(ins_config()) {
        // Of 100 magnetometers, one is so far off that it isn't believed.
        assert!((95..=100).contains(&errors.len()), "{}", errors.len());
        assert_is_chance(mean_square(&errors, |errors| &errors.tilt), 2, "tilt");
        assert_is_chance(mean_square(&errors, |errors| &errors.gyro_bias), 3, "gyroscope's bias");
        let careful: [(&str, f64); 3] = [
            ("position", mean_square(&errors, |errors| &errors.position)),
            ("barometer's bias", mean_square(&errors, |errors| &errors.baro_bias)),
            ("heading", mean_square(&errors, |errors| &errors.heading)),
        ];
        for (what, square) in careful {
            assert!((0.001..0.3).contains(&square), "{what}: {square}");
        }
    }
}

#[test]
fn the_heading_is_as_uncertain_as_the_magnetometers_bias_makes_it() {
    let ins = InsConfig {
        unmodeled_magnetic_field: microteslas(0.0),
        ..ins_config()
    };
    for errors in errors_at_rest(ins) {
        assert!((95..=100).contains(&errors.len()), "{}", errors.len());
        let heading = mean_square(&errors, |errors| &errors.heading);
        assert_is_chance(heading, 1, "heading");
    }
}

/// The reasons that `rig` gives at 10 looks a second until `end`.
fn reasons(rig: &mut Rig, alignment: &mut Alignment, end: Micros) -> Vec<Vec<Missing>> {
    let mut all = Vec::new();
    while rig.time < end {
        let next = Micros(rig.time.0.saturating_add(100_000));
        rig.run(next, |event| alignment.handle(event).unwrap());
        all.push(
            alignment
                .start()
                .map_or_else(|missing| missing.reasons().collect(), |_| Vec::new()),
        );
    }
    all
}

/// Checks that a vehicle that stands until [`FROM`] knows its start by then, and starts over when `world` moves it.
/// Returns the vehicle and its alignment after 20 s of that.
fn check_that_it_starts_over(world: Box<dyn World>, seed: u64) -> (Rig, Alignment) {
    let (mut rig, mut alignment) = (Rig::new(world, seed), alignment(ins_config()));
    let before = reasons(&mut rig, &mut alignment, FROM);
    assert_eq!(before.last(), Some(&Vec::new()), "seed {seed}");
    let mut during = reasons(&mut rig, &mut alignment, seconds(35)).into_iter();
    let moves = during.any(|reasons| matches!(reasons[..], [Missing::Moving(_) | Missing::MovingByGnss(_), ..]));
    assert!(moves, "seed {seed}: it didn't start over");
    (rig, alignment)
}

/// The turn is so slow that it takes a while to be found.
#[test]
fn a_vehicle_that_is_moved_starts_over_and_says_so() {
    let check = |world: &(dyn Fn() -> Box<dyn World> + Sync)| {
        every_seed(20, |seed| {
            let (mut rig, mut alignment) = check_that_it_starts_over(world(), seed);
            // A few seconds to be found to stand, and ten to measure again.
            rig.run(seconds(50), |event| alignment.handle(event).unwrap());
            let (start, truth) = (alignment.start().unwrap(), rig.truth());
            let [heading] = errors_of(&start, &truth).heading;
            assert!(heading.abs() < 1.0, "seed {seed}: {heading}");
        });
    };
    check(&moved(SECOND, [0.2, 0.1, 0.0], 0.0));
    check(&moved(seconds(20), [0.0; 3], 10.0));
    check(&moved(seconds(2), [0.0, 0.0, -1.0], 0.0));
}

#[test]
fn a_vehicle_that_is_launched_starts_over_and_does_not_align_in_the_air() {
    every_seed(20, |seed| {
        let (_, alignment) = check_that_it_starts_over(Box::new(aerosonde_on_launcher(Some(FROM))), seed);
        assert!(alignment.start().is_err());
    });
}

/// The filter that stands instead grows sure of a heading that nothing measures, which the documentation of `Ins` has the
/// numbers for.
#[test]
fn ten_minutes_without_a_magnetometer_show_no_heading() {
    let sensors = SensorErrors {
        mag: None,
        ..sensor_errors()
    };
    let stated = StatedHeading {
        heading: degrees(42.0),
        sigma: degrees(5.0),
    };
    let start_after = |minutes: u32, heading| {
        let config = AlignmentConfig {
            heading,
            ..AlignmentConfig::new(&noise(), biases())
        };
        let mut rig = Rig::with_sensors(Box::new(x500_on_grass(|_| rotors_at(0.0))), &sensors, 1);
        let mut alignment = Alignment::new(ins_config(), config).unwrap();
        rig.run(seconds(minutes.saturating_mul(60)), |event| {
            alignment.handle(event).unwrap();
        });
        alignment.start()
    };
    for minutes in [1, 10] {
        let missing = start_after(minutes, None).unwrap_err();
        assert_eq!(missing.reasons().collect::<Vec<_>>(), [Missing::MagSample]);
        // Whoever knows it can say so, and it doesn't get better by waiting either.
        let start = start_after(minutes, Some(stated)).unwrap();
        assert_eq!(start.sigmas.heading, stated.sigma);
    }
}

/// How often a field of `size` in microteslas is found that is added nearby at `angle` to the Earth's field along the
/// ground, and how far the heading is off in the others (RMS), in degrees.
fn disturbed(size: f64, angle: f64) -> (usize, f64) {
    let along = earth_field().si().xy().normalize().push(0.0);
    let turned = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), angle.to_radians()) * along;
    let nearby = Vec3::from_si(turned * microteslas(size).value);
    let errors = every_seed(RUNS, |seed| {
        let mut rig = Rig::new(Box::new(aerosonde_on_launcher(None)), seed);
        rig.nearby = nearby;
        let mut alignment = alignment(ins_config());
        rig.run(seconds(13), |event| alignment.handle(event).unwrap());
        let truth = rig.truth();
        let start = alignment.start().ok()?;
        let [heading] = errors_of(&start, &truth).heading;
        Some(heading * start.sigmas.heading.get::<angle::degree>())
    });
    let found = errors.iter().filter(|error| error.is_none()).count();
    let squares = errors.into_iter().flatten().map(|error| error * error);
    (found, mean(squares).sqrt())
}

/// The documentation of `align` has the numbers for more directions. The heading is stated to 14 degrees.
#[test]
fn a_field_nearby_is_found_unless_it_lies_across_the_earths() {
    for angle in [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0] {
        let across = (90.0_f64 - angle).abs() < 1.0 || (270.0_f64 - angle).abs() < 1.0;
        let (found_5, error_5) = disturbed(5.0, angle);
        assert!(found_5 == RUNS as usize || error_5 < 16.0, "{angle}: {error_5} degrees");
        let (found_10, error_10) = disturbed(10.0, angle);
        assert!(
            if across { error_10 < 30.0 } else { found_10 >= 95 },
            "{angle}: {found_10}, {error_10} degrees"
        );
        for size in [20.0, 50.0] {
            let (found, _) = disturbed(size, angle);
            assert!(found >= 95, "{size} uT at {angle}: only {found}");
        }
    }
}

// The flight after it.

type Matrix19 = SMatrix<f64, 19, 19>;
type MakeFilter<F> = fn(NavState19<f64>, &Matrix19) -> F;

fn ekf(mean: NavState19<f64>, covariance: &Matrix19) -> Ekf<NavState19<f64>> {
    Ekf::new(mean, Dense::new(*covariance).unwrap()).unwrap()
}

fn ukf(mean: NavState19<f64>, covariance: &Matrix19) -> Ukf<NavState19<f64>> {
    Ukf::new(mean, Dense::new(*covariance).unwrap()).unwrap()
}

/// The start that the flights in `aiding.rs` have: the truth, moved by errors with these deviations, and nothing known
/// of the biases.
fn written_by_hand(time: Micros, truth: &NavState19<f64>, seed: u64) -> StartState {
    let sigmas = StartSigmas {
        position: meters(2.0),
        velocity: Velocity::new::<velocity::meter_per_second>(0.2),
        tilt: degrees(1.0),
        heading: degrees(2.0),
        accel_bias: biases().accel,
        gyro_bias: biases().gyro,
        baro_bias: biases().baro,
        mag_bias: biases().mag,
    };
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    // The simulation uses streams 0 to 2 and 4 to 7 of the same seed, and leaves this one to the start.
    rng.set_stream(3);
    let mut draw = || Vector3::from_fn(|_, _| -> f64 { StandardNormal.sample(&mut rng) });
    let position = truth.position + Vec3::from_si(draw() * sigmas.position.value);
    let velocity = truth.velocity + Vec3::from_si(draw() * sigmas.velocity.value);
    let deviations = Vector3::new(sigmas.tilt.value, sigmas.tilt.value, sigmas.heading.value);
    let turn = origin().ned_to_ecef().raw() * draw().component_mul(&deviations);
    StartState {
        time,
        position,
        velocity,
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(turn) * truth.attitude.raw()),
        biases: StartBiases::default(),
        sigmas,
    }
}

/// How right a filter is at one moment of a flight.
#[derive(Clone, Copy)]
struct Moment {
    /// The normalised error squared of all states but the magnetometer's bias.
    nees: f64,
    /// That of the magnetometer's bias.
    nees_of_mag_bias: f64,
    /// The squares of the errors along the ground in m, and of the heading and the tilt in degrees.
    squares: [f64; 3],
}

fn compare<F: InsFilter<f64, 4, 19>>(ins: &Ins<F, f64, 4, 19>, truth: &NavState19<f64>) -> Moment {
    let (state, covariance) = (ins.state(), ins.covariance());
    let first = SMatrix::<f64, 16, 19>::identity();
    let mut last = SMatrix::<f64, 3, 19>::zeros();
    last.fixed_columns_mut::<3>(16).fill_with_identity();
    let to_ned = origin().ned_to_ecef().inverse();
    let turn = to_ned.raw() * (state.attitude.raw() * truth.attitude.raw().inverse()).scaled_axis();
    let turn = turn.map(f64::to_degrees);
    let position = to_ned * (state.position - truth.position);
    Moment {
        nees: projected_nees(&first, &state, &covariance, truth).unwrap(),
        nees_of_mag_bias: projected_nees(&last, &state, &covariance, truth).unwrap(),
        squares: [
            position.si().xy().norm_squared(),
            turn.z.powi(2),
            turn.xy().norm_squared(),
        ],
    }
}

/// The vehicle takes off after 20 s. These are 5, 10, 20 and 60 s of flight.
const MOMENTS: [u32; 4] = [25, 30, 40, 80];

/// Hands over 2 s before the take-off, as after arming, and flies along the weave. Returns the filter's errors at each of
/// the [`MOMENTS`] in [`RUNS`] flights.
fn flights<F: InsFilter<f64, 4, 19>>(filter: MakeFilter<F>, aligned: bool) -> [Vec<Moment>; 4] {
    let runs = every_seed(RUNS, |seed| {
        let motion = AfterRest {
            rest: seconds(20),
            flight: Weave::default(),
        };
        let mut rig = Rig::new(Box::new(PrescribedMotion::new(origin(), motion)), seed);
        let mut alignment = alignment(ins_config());
        rig.run(seconds(18), |event| alignment.handle(event).unwrap());
        let start = if aligned {
            alignment.start().ok()?
        } else {
            written_by_hand(rig.time, &rig.truth(), seed)
        };
        let filter = filter(start.mean(), &start.covariance().unwrap());
        let mut ins = Ins::new(filter, start.time, ins_config()).unwrap();
        Some(MOMENTS.map(|end| {
            rig.run(seconds(end), |event| ins.handle(event, &mut |_| {}).unwrap());
            compare(&ins, &rig.truth())
        }))
    });
    // One in 100 has a magnetometer that is so far off that it isn't believed.
    let runs: Vec<_> = runs.into_iter().flatten().collect();
    assert!(runs.len() >= 97, "{}", runs.len());
    [0, 1, 2, 3].map(|index| runs.iter().map(|moments| moments[index]).collect())
}

/// The root of the mean square of each error.
fn root_mean_squares(moments: &[Moment]) -> [f64; 3] {
    [0, 1, 2].map(|index| mean(moments.iter().map(|moment| moment.squares[index])).sqrt())
}

/// Checks that the filter that `filter` makes is right about its errors when it starts from the alignment, and that these
/// are no larger than when it starts from [`written_by_hand`].
///
/// As in `aiding.rs`, it is too careful about the magnetometer's bias, because it allows for 5 uT that aren't here.
fn assert_starts_well<F: InsFilter<f64, 4, 19>>(filter: MakeFilter<F>) {
    let (aligned, by_hand) = (flights(filter, true), flights(filter, false));
    for (index, end) in MOMENTS.into_iter().enumerate() {
        let moments = &aligned[index];
        let nees = mean(moments.iter().map(|moment| moment.nees));
        assert_is_chance(nees / 16.0, 16, &format!("the errors squared at {end} s"));
        let (_, high) = chi_squared_bounds(RUNS, 3, 0.95).unwrap();
        let nees = mean(moments.iter().map(|moment| moment.nees_of_mag_bias));
        assert!(
            nees <= high,
            "NEES of the magnetometer's bias at {end} s: {nees}, over {high}"
        );
        let errors = [root_mean_squares(moments), root_mean_squares(&by_hand[index])];
        for (aligned, by_hand) in errors[0].into_iter().zip(errors[1]) {
            assert!(aligned < by_hand * 1.1, "{errors:?} at {end} s");
        }
    }
}

#[test]
fn an_ekf_that_starts_from_the_alignment_is_right_in_the_first_minute() {
    assert_starts_well(ekf);
}

#[test]
fn a_ukf_that_starts_from_the_alignment_is_right_in_the_first_minute() {
    assert_starts_well(ukf);
}

// What can be trusted in the air.

const QUANTITIES: [NavQuantity; 5] = [
    NavQuantity::Position,
    NavQuantity::Height,
    NavQuantity::Velocity,
    NavQuantity::Tilt,
    NavQuantity::Heading,
];

/// A vehicle in the air with its filter, and what is said of its solution.
struct Watched {
    rig: Rig,
    ins: Ins<Ekf<NavState19<f64>>, f64, 4, 19>,
    health: NavHealth,
    /// What was doubted at the last look.
    doubts: [Option<Doubt>; 5],
    /// The largest mean NIS of the headings over a second.
    largest_nis: f64,
}

/// A change of what is doubted, and when it was seen.
type Change = (Micros, NavQuantity, Option<Doubt>);

impl Watched {
    /// A vehicle that hovers until `hover` and then flies along the weave. Its filter starts from an alignment, 18 s after
    /// the sensors did. `None` if that finds none, as one in 100 whose magnetometer is too far off to be believed.
    fn new(hover: Micros, seed: u64) -> Option<Self> {
        let motion = AfterRest {
            rest: hover,
            flight: Weave::default(),
        };
        let mut rig = Rig::new(Box::new(PrescribedMotion::new(origin(), motion)), seed);
        let mut alignment = alignment(ins_config());
        rig.run(seconds(18), |event| alignment.handle(event).unwrap());
        let start = alignment.start().ok()?;
        let ins = Ins::new(
            ekf(start.mean(), &start.covariance().unwrap()),
            start.time,
            ins_config(),
        )
        .unwrap();
        Some(Self {
            health: NavHealth::new(HealthLimits::default(), &ins.solution()).unwrap(),
            rig,
            ins,
            doubts: [None; 5],
            largest_nis: 0.0,
        })
    }

    /// Goes on until `end` with the samples that are `kept`, looks 10 times a second, and returns each change.
    fn fly(&mut self, end: Micros, kept: fn(&SensorSample) -> bool) -> Vec<Change> {
        let mut changes = Vec::new();
        let mut headings = Vec::new();
        while self.rig.time < end {
            let next = Micros(self.rig.time.0.saturating_add(100_000));
            let Self { rig, ins, health, .. } = self;
            rig.run(next, |event| {
                if kept(&event.sample) {
                    ins.handle(event, &mut |report| {
                        health.add_report(&report);
                        let heading = report.nis.filter(|_| report.kind == MeasurementKind::MagHeading);
                        headings.extend(heading);
                    })
                    .unwrap();
                    health.add_solution(&ins.solution());
                }
            });
            if headings.len() >= 10 {
                self.largest_nis = self.largest_nis.max(mean(std::mem::take(&mut headings)));
            }
            for (quantity, before) in QUANTITIES.into_iter().zip(&mut self.doubts) {
                let doubt = self.health.check(quantity, next).err();
                if doubt != *before {
                    changes.push((next, quantity, doubt));
                    *before = doubt;
                }
            }
        }
        changes
    }

    /// The deviation of the heading that the filter states, in degrees.
    fn stated_heading(&self) -> f64 {
        self.ins.solution().attitude_covariance.si().m33.sqrt().to_degrees()
    }

    /// How far the heading is off, in degrees.
    fn heading_error(&mut self) -> f64 {
        let truth = self.rig.truth().attitude;
        let turn = (self.ins.solution().attitude.raw() * truth.raw().inverse()).scaled_axis();
        (origin().ned_to_ecef().inverse().raw() * turn).z.to_degrees().abs()
    }
}

/// Runs `flight` with each of the first 20 seeds that align, for vehicles that hover until `hover`.
fn watched_flights<R: Send>(hover: Micros, flight: impl Fn(Watched) -> R + Sync) -> Vec<R> {
    let flights = every_seed(20, |seed| Watched::new(hover, seed).map(&flight));
    let flights: Vec<R> = flights.into_iter().flatten().collect();
    assert!(flights.len() >= 18, "{}", flights.len());
    flights
}

const FOREVER: Micros = Micros(u64::MAX);

fn without_gnss(sample: &SensorSample) -> bool {
    !matches!(sample, SensorSample::Gnss(_))
}

fn without_magnetometer(sample: &SensorSample) -> bool {
    !matches!(sample, SensorSample::Mag(_))
}

/// Checks that `changes` are the ones that are `expected`, each at most 1.5 s after its time in seconds.
fn assert_changes(changes: &[Change], expected: &[(f64, NavQuantity, Option<Doubt>)]) {
    assert_eq!(changes.len(), expected.len(), "{changes:?}");
    for (change, expected) in changes.iter().zip(expected) {
        assert_eq!((change.1, change.2), (expected.1, expected.2), "{changes:?}");
        let later = change.0.as_seconds() - expected.0;
        assert!((0.0..1.5).contains(&later), "{later} s after {expected:?}");
    }
}

/// The alignment gives the position the deviation of one fix, so it takes two or three more until position and height
/// are known to 1.5 m.
#[test]
fn a_start_from_the_alignment_is_trusted_after_three_seconds() {
    use NavQuantity::{Height, Position};
    let uncertain = Some(Doubt::TooUncertain);
    watched_flights(FOREVER, |mut vehicle| {
        let changes = vehicle.fly(seconds(60), |_| true);
        let expected = [
            (18.0, Position, uncertain),
            (18.0, Height, uncertain),
            (19.0, Position, None),
            (20.0, Height, None),
        ];
        assert_changes(&changes, &expected);
    });
}

/// The barometer holds the height, and the gyroscope and the magnetometer the attitude.
#[test]
fn half_a_minute_without_gnss_costs_position_and_velocity_until_it_is_back() {
    use NavQuantity::{Position, Velocity};
    watched_flights(FOREVER, |mut vehicle| {
        vehicle.fly(seconds(60), |_| true);
        let changes = vehicle.fly(seconds(90), without_gnss);
        // The last fix was measured at 59.005 s.
        let since = Micros(59_005_000);
        let expected = [
            (65.0, Position, Some(Doubt::TooUncertain)),
            (67.5, Velocity, Some(Doubt::TooUncertain)),
            (69.0, Position, Some(Doubt::NotMeasured { since })),
            (69.0, Velocity, Some(Doubt::NotMeasured { since })),
        ];
        assert_changes(&changes, &expected);
        let changes = vehicle.fly(seconds(120), |_| true);
        let expected = [
            (90.0, Position, Some(Doubt::TooUncertain)),
            (90.0, Velocity, None),
            (91.0, Position, None),
        ];
        // The gate rejects one good fix in 1,000, which makes the filter less sure. That is within the limits for a filter
        // that has settled, but not always for one that is just coming back.
        assert_changes(changes.first_chunk::<3>().unwrap(), &expected);
        assert_eq!(vehicle.doubts, [None; 5]);
    });
}

/// A field of `size` in microteslas across the Earth's.
fn across(size: f64) -> Vec3<Ned, MagneticField> {
    Vec3::from_si(Vector3::z().cross(earth_field().si()).normalize() * microteslas(size).value)
}

#[test]
fn a_magnetometer_that_is_rejected_costs_the_heading_in_a_hover_only() {
    let changes_with_50_microteslas = |hover| {
        watched_flights(hover, |mut vehicle| {
            vehicle.fly(seconds(60), |_| true);
            vehicle.rig.nearby = across(50.0);
            vehicle.fly(seconds(120), |_| true)
        })
    };
    for changes in changes_with_50_microteslas(FOREVER) {
        assert_changes(&changes, &[(60.0, NavQuantity::Heading, Some(Doubt::Rejected))]);
    }
    // In the weave, the fixes show it.
    for changes in changes_with_50_microteslas(seconds(40)) {
        assert_changes(&changes, &[]);
    }
}

/// **This is no wish, but what [`NavHealth`] can't see**, as its documentation says. The mean NIS over a second is much
/// larger than before, but no larger than that of one good second in 100 where the noise is as large as the filter is
/// told.
#[test]
fn a_field_of_5_microteslas_in_a_hover_goes_unnoticed() {
    let flights = watched_flights(FOREVER, |mut vehicle| {
        vehicle.fly(seconds(60), |_| true);
        let usual = vehicle.largest_nis;
        vehicle.rig.nearby = across(5.0);
        assert_changes(&vehicle.fly(seconds(200), |_| true), &[]);
        let ((_, most), largest) = (chi_squared_bounds(10, 1, 0.98).unwrap(), vehicle.largest_nis);
        assert!(usual < 0.1 && (0.5..most).contains(&largest), "{usual}, {largest}");
        vehicle.heading_error()
    });
    let error = mean(flights);
    assert!(error > 10.0, "only {error} degrees");
}

/// The filter grows sure of a heading that is wrong by up to 40 degrees after such a hover.
#[test]
fn a_heading_that_nothing_shows_is_doubted_until_the_vehicle_accelerates() {
    let hover = seconds(300);
    let errors = watched_flights(hover, |mut vehicle| {
        let changes = vehicle.fly(hover, without_magnetometer);
        let since = seconds(18);
        let lost = (78.0, NavQuantity::Heading, Some(Doubt::NotMeasured { since }));
        assert_changes(changes.last_chunk::<1>().unwrap(), &[lost]);
        let (sure, before) = (vehicle.stated_heading(), vehicle.heading_error());
        while vehicle.doubts[4].is_some() {
            assert!(vehicle.rig.time < seconds(310), "the heading is never trusted again");
            let next = Micros(vehicle.rig.time.0.saturating_add(100_000));
            vehicle.fly(next, without_magnetometer);
        }
        let after = vehicle.heading_error();
        assert!(after < 15.0, "{after} degrees");
        [sure, before, after]
    });
    let [sure, before, after] = [0, 1, 2].map(|index| mean(errors.iter().map(|errors| errors[index].powi(2))).sqrt());
    assert!(sure < 8.0 && before > 10.0 && after < 5.0, "{sure}, {before}, {after}");
}
