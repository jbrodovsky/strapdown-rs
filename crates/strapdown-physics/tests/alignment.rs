//! What a vehicle finds out about itself, checked against the truth of simulated ones: whether it stands, the state it
//! starts from, and what it can trust once it flies.
//!
//! The sensors and their errors are those of the flights in `aiding.rs`, which `common` has.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

mod common;
#[path = "alignment/moving.rs"]
mod moving;
#[path = "alignment/transfer.rs"]
mod transfer;

use std::f64::consts::{PI, TAU};
use std::ops::Range;

use strapdown::estimate::consistency::{chi_squared_bounds, projected_nees};
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{SMatrix, SVector, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, length, time, velocity};
use strapdown::{
    Alignment, AlignmentConfig, BiasSigmas, Doubt, Estimator, FixVelocity, Geodetic, HeadingOrigin, HealthLimits,
    HiddenMovement, ImuIncrement, Ins, InsConfig, InsFilter, InsNoise, LastingGnssError, LatitudeLongitude,
    MagneticField, MeasurementKind, Micros, Missing, Movement, NavHealth, NavQuantity, NavState19, Ned, PositionOrigin,
    RollPitchHeading, SensorEvent, SensorProblem, SensorSample, SensorSource, SourceId, Standstill, StartState,
    StatedHeading, Vec3, standard_atmosphere,
};
use strapdown_physics::{
    Aerosonde, AirRelative, Airframe, BodyState, Earth, Environment, FixedWingActuators, FlightDynamics, Ground,
    ImuGrade, ImuModel, Launcher, LocalMotion, Multirotor, PoseErrors, PrescribedMotion, RollPitchHeadingRate, Seed,
    SensorErrors, SensorSuite, SimulatedSensors, Stationary, Trajectory, Truth, Weave, Wind,
};

use common::{
    IMU_INTERVAL, RUNS, Square, TICK, config, degrees, earth_field, ekf, every_seed, height_bias, mean, meters,
    microteslas, origin, sensor_errors, start_near, start_sigmas, ukf,
};

/// The step of a simulated vehicle.
const STEP: Micros = Micros(1_000);
const SECOND: Micros = Micros(1_000_000);

fn seconds(number: u32) -> Micros {
    Micros::from_seconds(f64::from(number)).unwrap()
}

/// The place below [`origin`].
fn below() -> LatitudeLongitude {
    LatitudeLongitude {
        latitude: origin().latitude(),
        longitude: origin().longitude(),
    }
}

/// The deviations of the biases that the sensors have, which the alignment is told.
fn biases() -> BiasSigmas {
    let sigmas = start_sigmas();
    BiasSigmas {
        accel: sigmas.accel_bias,
        gyro: sigmas.gyro_bias,
        baro: sigmas.baro_bias,
        mag: sigmas.mag_bias,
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
        dynamics: FlightDynamics::on_ground(airframe, calm(), grass, below(), degrees(40.0), still, Micros(0)).unwrap(),
        actuators: rotors,
        launch: None,
    }
}

/// An Aerosonde on its belly and a wing tip, with a bank of 8.5 degrees.
fn aerosonde_on_grass() -> Simulated<Aerosonde> {
    let (airframe, grass) = (Aerosonde::new().unwrap(), Ground::grass(origin().height()));
    let still = SVector::zeros();
    Simulated {
        dynamics: FlightDynamics::on_ground(airframe, calm(), grass, below(), degrees(-110.0), still, Micros(0))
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

/// A vehicle that moves so slowly and evenly that its IMU takes it for one that stands.
#[derive(Clone, Copy, Default)]
struct Creeping {
    /// When it begins and when it ends, in s.
    from: f64,
    until: f64,
    /// How fast it rolls and turns to the right, in degrees per second.
    roll: f64,
    turn: f64,
    /// How fast it goes along north, east and down, in m/s.
    velocity: [f64; 3],
}

impl Trajectory for Creeping {
    fn at(&self, time: Time) -> LocalMotion {
        let time = time.get::<time::second>();
        let since = time.clamp(self.from, self.until) - self.from;
        let pace = if self.from <= time && time < self.until {
            1.0
        } else {
            0.0
        };
        let velocity = Vector3::from(self.velocity);
        let rate = |rate: f64| AngularVelocity::new::<angular_velocity::degree_per_second>(rate * pace);
        LocalMotion {
            position: Vec3::from_si(velocity * since),
            velocity: Vec3::from_si(velocity * pace),
            acceleration: Vec3::zeros(),
            attitude: RollPitchHeading {
                roll: degrees(2.0 + self.roll * since),
                pitch: degrees(-3.0),
                heading: degrees(70.0 + self.turn * since),
            },
            attitude_rate: RollPitchHeadingRate {
                roll: rate(self.roll),
                heading: rate(self.turn),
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
    /// How far off the receiver is to the north: its velocity in m/s, and its position in m.
    receiver_off: [f64; 2],
    time: Micros,
}

impl Rig {
    fn new(world: Box<dyn World>, seed: u64) -> Self {
        Self::with_sensors(world, &sensor_errors(), seed)
    }

    fn with_sensors(world: Box<dyn World>, errors: &SensorErrors, seed: u64) -> Self {
        Self {
            world,
            sensors: SensorSuite::new(*errors, Seed::single(seed)).unwrap(),
            nearby: Vec3::zeros(),
            receiver_off: [0.0; 2],
            time: Micros(0),
        }
    }

    /// Gives `handle` everything that the sensors measure from now until `end`.
    fn run(&mut self, end: Micros, handle: impl FnMut(&SensorEvent)) {
        self.events(end).iter().for_each(handle);
    }

    /// Everything that the sensors measure from now until `end`.
    fn events(&mut self, end: Micros) -> Vec<SensorEvent> {
        let mut events = Vec::new();
        while self.time < end {
            self.time = Micros(self.time.0.saturating_add(TICK.0));
            let state = self.world.go_on(self.time);
            let [speed, distance] = &mut self.receiver_off;
            *distance += *speed * TICK.as_seconds();
            let from = self.time.since(IMU_INTERVAL);
            let from = from.filter(|_| self.time.0.is_multiple_of(IMU_INTERVAL.0));
            let increment = from.map(|from| self.world.increment(from, self.time));
            self.sensors.sample(self.time, &self.seen(state), increment).unwrap();
            events.extend(&mut self.sensors);
        }
        events
    }

    /// What a filter without errors would have as its state now.
    fn truth(&mut self) -> NavState19<f64> {
        let state = self.world.go_on(self.time);
        let place = Geodetic::from_ecef(&state.position).unwrap();
        let (accel_bias, gyro_bias) = self.sensors.imu_biases();
        NavState19::new(state.position, state.velocity, state.attitude)
            .with_biases(accel_bias, gyro_bias)
            .with_baro_bias(height_bias(&place, self.sensors.baro_bias().unwrap()))
            .with_mag_bias(self.sensors.mag_bias().unwrap())
    }

    /// What the sensors see of a vehicle in `state`. Only the receiver looks at its position and velocity.
    fn seen(&self, state: BodyState) -> Truth {
        let place = Geodetic::from_ecef(&state.position).unwrap();
        let [speed, distance] = self.receiver_off;
        let to_ecef = place.ned_to_ecef();
        let state_of_receiver = BodyState {
            position: state.position + to_ecef * Vec3::north_east_down::<length::meter>(distance, 0.0, 0.0),
            velocity: state.velocity + to_ecef * Vec3::north_east_down::<velocity::meter_per_second>(speed, 0.0, 0.0),
            ..state
        };
        Truth {
            state: state_of_receiver,
            air: AirRelative {
                velocity: state.attitude.inverse() * state.velocity,
                air: standard_atmosphere(place.height()).unwrap(),
            },
            magnetic_field: earth_field() + self.nearby,
            height_above_ground: place.height(),
            is_local: false,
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
    Standstill::new(Movement::limits(&config().noise, &biases())).unwrap()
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
    let limits = Movement::limits(&config().noise, &biases());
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
    let limits = Movement::limits(&config().noise, &biases());
    every_seed(RUNS, |seed| {
        let mut rig = Rig::with_sensors(on_grass(), &errors, seed);
        assert_eq!(watch(&mut rig, &mut default_standstill(), seconds(20)), []);
    });

    // Its user tells the limits what noise there is, and leaves that of the filter as it is.
    let shaken = InsNoise {
        accel: errors.imu.accel_noise,
        gyro: errors.imu.gyro_noise,
        ..config().noise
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
    velocity: [f64; 3],
    baro_bias: [f64; 1],
}

impl Errors {
    /// The largest of them.
    fn largest(&self) -> f64 {
        let all = [
            &self.tilt[..],
            &self.heading,
            &self.gyro_bias,
            &self.position,
            &self.velocity,
            &self.baro_bias,
        ];
        all.into_iter()
            .flatten()
            .fold(0.0, |largest, error| largest.max(error.abs()))
    }
}

fn errors_of(start: &StartState, truth: &NavState19<f64>) -> Errors {
    let to_ned = origin().ned_to_ecef().inverse();
    let turn = to_ned.raw() * (start.attitude.raw() * truth.attitude.raw().inverse()).scaled_axis();
    let position = *(to_ned * (start.position - truth.position)).si();
    let velocity = *(to_ned * (start.velocity - truth.velocity)).si();
    let gyro_bias = *(start.biases.gyro - truth.gyro_bias()).si();
    let sigmas = &start.sigmas;
    Errors {
        tilt: [turn.x, turn.y].map(|angle| angle / sigmas.tilt.value),
        heading: [turn.z / sigmas.heading.value],
        gyro_bias: <[f64; 3]>::from(gyro_bias).map(|rate| rate / sigmas.gyro_bias.value),
        position: <[f64; 3]>::from(position).map(|length| length / sigmas.position.value),
        velocity: <[f64; 3]>::from(velocity).map(|speed| speed / sigmas.velocity.value),
        baro_bias: [((start.biases.baro - truth.baro_bias().unwrap()) / sigmas.baro_bias).value],
    }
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
            alignment.start(rig.time).ok().map(|start| errors_of(&start, &truth))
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
    for errors in errors_at_rest(config()) {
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
        ..config()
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
                .start(rig.time)
                .map_or_else(|missing| missing.reasons().collect(), |_| Vec::new()),
        );
    }
    all
}

/// Checks that a vehicle that stands until [`FROM`] knows its start by then, and starts over when `world` moves it.
/// Returns the vehicle and its alignment after 20 s of that.
fn check_that_it_starts_over(world: Box<dyn World>, seed: u64) -> (Rig, Alignment) {
    let (mut rig, mut alignment) = (Rig::new(world, seed), alignment(config()));
    let before = reasons(&mut rig, &mut alignment, FROM);
    assert_eq!(before.last(), Some(&Vec::new()), "seed {seed}");
    let mut during = reasons(&mut rig, &mut alignment, seconds(35)).into_iter();
    let moves = during.any(|reasons| {
        matches!(
            reasons[..],
            [
                Missing::Moving(_) | Missing::HiddenMovement(HiddenMovement::Speed(_)),
                ..
            ]
        )
    });
    assert!(moves, "seed {seed}: it didn't start over");
    (rig, alignment)
}

/// Changes what a sensor says, or what is near the vehicle. Returns whether the event comes at all.
type Disturb = fn(&mut Rig, &mut SensorEvent) -> bool;

/// The largest error of each start that 40 vehicles are given that move as `motion`, in standard deviations. They are
/// asked for one once a second until `end`.
fn errors_while(motion: Creeping, end: u32, disturb: Disturb) -> Vec<f64> {
    let errors = every_seed(40, |seed| {
        let (mut rig, mut alignment) = (creeping(motion, seed), alignment(config()));
        let mut errors = Vec::new();
        for second in 1..=end {
            for mut event in rig.events(seconds(second)) {
                if disturb(&mut rig, &mut event) {
                    alignment.handle(&event).unwrap();
                }
            }
            if let Ok(start) = alignment.start(rig.time) {
                errors.push(errors_of(&start, &rig.truth()).largest());
            }
        }
        errors
    });
    errors.into_iter().flatten().collect()
}

fn creeping(motion: Creeping, seed: u64) -> Rig {
    Rig::new(Box::new(PrescribedMotion::new(origin(), motion)), seed)
}

/// The largest error that chance explains, in standard deviations. A good vehicle that is looked at 24,000 times comes to
/// 4.6, with the bias of its gyroscope.
const MOST_BY_CHANCE: f64 = 5.0;

/// Checks that at most `most` looks at vehicles that move as `motion` find a start, and that none of these is off by more
/// than chance explains.
fn assert_no_wrong_start(what: &str, most: usize, motion: Creeping, disturb: Disturb) {
    let errors = errors_while(motion, 120, disturb);
    assert!(errors.len() <= most, "{what}: {} starts", errors.len());
    let largest = errors.into_iter().fold(0.0, f64::max);
    assert!(
        largest < MOST_BY_CHANCE,
        "{what}: a start is off by {largest} deviations"
    );
}

const UNDISTURBED: Disturb = |_, _| true;

/// The number of looks at 40 vehicles.
const fn looks(seconds: usize) -> usize {
    seconds.saturating_mul(40)
}

/// Ten minutes, of which only the first 11 s are without a start.
#[test]
fn a_vehicle_that_stands_goes_on_having_a_good_start() {
    let errors = errors_while(Creeping::default(), 600, UNDISTURBED);
    assert!(errors.len() >= looks(588), "{}", errors.len());
    assert!(errors.into_iter().fold(0.0, f64::max) < MOST_BY_CHANCE);
}

/// The IMU sees none of these. The documentation of `align` has the numbers for more of them.
#[test]
fn a_vehicle_that_moves_slowly_gets_no_wrong_start() {
    let from_the_start = Creeping {
        until: 120.0,
        ..Creeping::default()
    };
    // The vehicles stand from a minute on, and are found to have done so for long enough 11 or 12 s later.
    for roll in [0.05, 0.1, 0.2] {
        let what = format!("a tilt of {roll} degrees per second");
        let motion = Creeping {
            until: 60.0,
            roll,
            ..from_the_start
        };
        assert_no_wrong_start(&what, looks(60 - 10), motion, UNDISTURBED);
    }
    let drifts = |velocity| Creeping {
        velocity,
        ..from_the_start
    };
    let along = drifts([0.2, 0.0, 0.0]);
    assert_no_wrong_start("a drift of 0.2 m/s", looks(120) / 10, along, UNDISTURBED);
    let up = drifts([0.0, 0.0, -0.4]);
    assert_no_wrong_start("a climb of 0.4 m/s", looks(120) / 10, up, UNDISTURBED);
    for speed in [3.0, 20.0] {
        let what = format!("a flight at {speed} m/s without velocities");
        assert_no_wrong_start(&what, 0, drifts([speed, 0.0, 0.0]), |_, event| {
            take_velocity(event);
            true
        });
    }
}

/// What a fix says of a receiver that measures no velocity.
fn take_velocity(event: &mut SensorEvent) {
    if let SensorSample::Gnss(fix) = &mut event.sample {
        fix.velocity = FixVelocity::None;
    }
}

/// Moves a fix that is measured `during` this time by more than a kilometre.
fn put_far_off(event: &mut SensorEvent, during: Range<Micros>) {
    let is_the_one = during.contains(&event.measured_at);
    if let SensorSample::Gnss(fix) = &mut event.sample
        && is_the_one
    {
        let off = Vec3::north_east_down::<length::meter>(1_000.0, 0.0, -1_000.0);
        fix.position = fix.position + origin().ned_to_ecef() * off;
    }
}

/// Whether an event comes if the receiver needs a minute to its first fix.
fn comes_with_a_cold_receiver(event: &SensorEvent) -> bool {
    !matches!(event.sample, SensorSample::Gnss(_)) || event.measured_at > seconds(60)
}

/// By then, the vehicle has long been found to stand. A single fix would say nothing of whether it is right.
#[test]
fn a_receiver_that_begins_late_gives_no_wrong_start() {
    let rests = Creeping::default();
    // Ten seconds go by until the first fix is out of the way.
    assert_no_wrong_start("the first fix is far off", looks(60 - 10), rests, |_, event| {
        put_far_off(event, seconds(60)..seconds(61));
        comes_with_a_cold_receiver(event)
    });
    let drifts = |speed| Creeping {
        until: 120.0,
        velocity: [speed, 0.0, 0.0],
        ..rests
    };
    assert_no_wrong_start("a drift of 0.5 m/s", 0, drifts(0.5), |_, event| {
        comes_with_a_cold_receiver(event)
    });
    for speed in [5.0, 20.0] {
        let what = format!("a flight at {speed} m/s without velocities");
        assert_no_wrong_start(&what, 0, drifts(speed), |_, event| {
            take_velocity(event);
            comes_with_a_cold_receiver(event)
        });
    }
}

/// Whether an event comes if the receiver gives a fix only every `interval` seconds.
fn comes_with_a_slow_receiver(event: &SensorEvent, interval: u64) -> bool {
    !matches!(event.sample, SensorSample::Gnss(_)) || (event.measured_at.0 / 1_000_000).is_multiple_of(interval)
}

/// The documentation of `align` says how rare fixes may be.
#[test]
fn a_fix_every_few_seconds_is_enough() {
    let every_4_s: Disturb = |_, event| comes_with_a_slow_receiver(event, 4);
    let every_5_s: Disturb = |_, event| comes_with_a_slow_receiver(event, 5);
    for disturb in [every_4_s, every_5_s] {
        let errors = errors_while(Creeping::default(), 120, disturb);
        assert!(errors.len() >= looks(120 - 12), "{}", errors.len());
        assert!(errors.into_iter().fold(0.0, f64::max) < MOST_BY_CHANCE);
    }
}

#[test]
fn a_measurement_that_is_far_off_gives_no_wrong_start() {
    let rests = Creeping::default();
    assert_no_wrong_start("20 uT after a minute", looks(61 - 11), rests, |rig, event| {
        if event.measured_at > seconds(60) {
            rig.nearby = across(20.0);
        }
        true
    });
    // Without it there would be ten seconds more.
    assert_no_wrong_start("a fix far off", looks(120 - 12 - 4), rests, |_, event| {
        put_far_off(event, seconds(6)..seconds(7));
        true
    });
    assert_no_wrong_start("a pressure far off", looks(120 - 12 - 4), rests, |_, event| {
        let is_the_one = (seconds(6)..seconds(7)).contains(&event.measured_at);
        if let SensorSample::Baro(sample) = &mut event.sample
            && is_the_one
        {
            sample.pressure *= 0.9;
        }
        true
    });
}

/// How long it takes in the mean and at most until a movement is found that begins after a minute, in s, and by how much
/// the tilt is off then in the mean, in degrees.
fn found_while_creeping(roll: f64, turn: f64) -> [f64; 3] {
    let motion = Creeping {
        from: 60.0,
        until: 120.0,
        roll,
        turn,
        ..Creeping::default()
    };
    let found: Vec<[f64; 2]> = every_seed(RUNS, |seed| {
        let (mut rig, mut alignment) = (creeping(motion, seed), alignment(config()));
        rig.run(seconds(60), |event| alignment.handle(event).unwrap());
        let mut tilt = 0.0;
        for time in (60_000_000..120_000_000).step_by(100_000).skip(1).map(Micros) {
            rig.run(time, |event| alignment.handle(event).unwrap());
            let Ok(start) = alignment.start(rig.time) else {
                return [time.as_seconds() - motion.from, tilt];
            };
            let [north, east] = errors_of(&start, &rig.truth()).tilt;
            tilt = north.hypot(east) * start.sigmas.tilt.get::<angle::degree>();
        }
        panic!("seed {seed}: it wasn't found");
    });
    let longest = found.iter().map(|[after, _]| *after).fold(0.0, f64::max);
    [
        mean(found.iter().map(|[after, _]| *after)),
        longest,
        mean(found.iter().map(|[_, tilt]| *tilt)),
    ]
}

/// The documentation of `align` has these numbers.
#[test]
fn a_slow_movement_is_found_when_it_has_come_far_enough() {
    for (roll, turn, longest, tilt) in [
        (0.05, 0.0, 8.0, 0.35),
        (0.2, 0.0, 4.0, 0.65),
        (0.0, 0.1, 24.0, 0.25),
        (0.0, 0.3, 10.0, 0.25),
    ] {
        let found = found_while_creeping(roll, turn);
        assert!(found[1] <= longest && found[2] <= tilt, "{roll} and {turn}: {found:?}");
    }
}

/// The turn is so slow that it takes a while to be found.
#[test]
fn a_vehicle_that_is_moved_starts_over_and_says_so() {
    let check = |world: &(dyn Fn() -> Box<dyn World> + Sync)| {
        every_seed(20, |seed| {
            let (mut rig, mut alignment) = check_that_it_starts_over(world(), seed);
            // A few seconds to be found to stand, and ten to measure again.
            rig.run(seconds(50), |event| alignment.handle(event).unwrap());
            let (start, truth) = (alignment.start(rig.time).unwrap(), rig.truth());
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
        let (rig, alignment) = check_that_it_starts_over(Box::new(aerosonde_on_launcher(Some(FROM))), seed);
        assert!(alignment.start(rig.time).is_err());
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
    let start_after = |minutes: u32, heading_from| {
        let told = AlignmentConfig {
            heading_from,
            ..AlignmentConfig::new(&config().noise, biases())
        };
        let mut rig = Rig::with_sensors(Box::new(x500_on_grass(|_| rotors_at(0.0))), &sensors, 1);
        let mut alignment = Alignment::new(config(), told).unwrap();
        rig.run(seconds(minutes.saturating_mul(60)), |event| {
            alignment.handle(event).unwrap();
        });
        alignment.start(rig.time)
    };
    for minutes in [1, 10] {
        let missing = start_after(minutes, HeadingOrigin::Magnetometer).unwrap_err();
        assert_eq!(
            missing.reasons().collect::<Vec<_>>(),
            [Missing::MagSamples(SensorProblem::Silent)]
        );
        // Whoever knows it can say so, and it doesn't get better by waiting either.
        let start = start_after(minutes, HeadingOrigin::Stated(stated)).unwrap();
        assert_eq!(start.sigmas.heading, stated.sigma);
    }
}

/// Motion capture that sees a pose ten times a second.
fn motion_capture() -> PoseErrors {
    PoseErrors {
        source: SourceId(1),
        position: meters(0.02),
        heading: Some(degrees(0.5)),
        lever_arm: Vec3::zeros(),
        interval: Micros(100_000),
        first_at: Micros(100_000),
        delay: Micros(0),
    }
}

/// The largest errors at each second until `end` of 40 vehicles that move as `motion` says, indoors: motion capture gives
/// them their position and their heading, and they have neither GNSS nor a magnetometer.
fn errors_indoors(motion: Creeping, end: u32) -> Vec<f64> {
    let sensors = SensorErrors {
        pose: Some(motion_capture()),
        ..sensor_errors()
    };
    let source = motion_capture().source;
    let told = AlignmentConfig {
        position_from: PositionOrigin::Other(source),
        heading_from: HeadingOrigin::Other(source),
        ..AlignmentConfig::new(&config().noise, biases())
    };
    let ins = InsConfig {
        magnetic_field: None,
        ..config()
    };
    let errors = every_seed(40, |seed| {
        let world = Box::new(PrescribedMotion::new(origin(), motion));
        let mut rig = Rig::with_sensors(world, &sensors, seed);
        let mut alignment = Alignment::new(ins, told).unwrap();
        let mut errors = Vec::new();
        for second in 1..=end {
            for event in rig.events(seconds(second)) {
                if !without_gnss(&event.sample) || !without_magnetometer(&event.sample) {
                    continue;
                }
                alignment.handle(&event).unwrap();
            }
            if let Ok(start) = alignment.start(rig.time) {
                errors.push(errors_of(&start, &rig.truth()).largest());
            }
        }
        errors
    });
    errors.into_iter().flatten().collect()
}

/// The documentation of `align` has the numbers for more turns.
#[test]
fn motion_capture_alone_gives_a_good_start() {
    let errors = errors_indoors(Creeping::default(), 600);
    assert!(errors.len() >= looks(588), "{}", errors.len());
    assert!(errors.into_iter().fold(0.0, f64::max) < MOST_BY_CHANCE);
}

#[test]
fn motion_capture_shows_a_slow_turn() {
    for (turn, most) in [(0.1, looks(300) / 8), (0.2, 0)] {
        let motion = Creeping {
            until: 300.0,
            turn,
            ..Creeping::default()
        };
        let starts = errors_indoors(motion, 300).len();
        assert!(starts <= most, "{turn} degrees per second: {starts} starts");
    }
}

/// How many of [`RUNS`] alignments find a field of `size` in microteslas that is added nearby, at `angle` in degrees to
/// the Earth's along the ground, and how far the heading is off in the others (RMS), in degrees.
fn disturbed(size: f64, angle: f64) -> (usize, f64) {
    let along = earth_field().si().xy().normalize().push(0.0);
    let turned = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), angle.to_radians()) * along;
    let nearby = Vec3::from_si(turned * microteslas(size).value);
    let errors = every_seed(RUNS, |seed| {
        let mut rig = Rig::new(Box::new(aerosonde_on_launcher(None)), seed);
        rig.nearby = nearby;
        let mut alignment = alignment(config());
        rig.run(seconds(13), |event| alignment.handle(event).unwrap());
        let truth = rig.truth();
        let start = alignment.start(rig.time).ok()?;
        let [heading] = errors_of(&start, &truth).heading;
        Some(heading * start.sigmas.heading.get::<angle::degree>())
    });
    let found = errors.iter().filter(|error| error.is_none()).count();
    let squares = errors.into_iter().flatten().map(|error| error * error);
    (found, mean(squares).sqrt())
}

/// The documentation of `align` has the numbers for more directions. The heading is stated to 14 degrees.
#[test]
fn a_field_nearby_is_found_where_it_makes_the_earths_stronger_or_weaker() {
    for angle in [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0] {
        let (found, error) = disturbed(5.0, angle);
        assert!(found == RUNS as usize || error < 16.0, "{angle}: {error} degrees");
        for size in [20.0, 50.0] {
            let (found, _) = disturbed(size, angle);
            assert!(found >= 95, "{size} uT at {angle}: only {found}");
        }
    }
}

/// There, the two fields together are as strong as the Earth's alone, and only point elsewhere.
#[test]
fn a_field_nearby_stays_hidden_where_it_only_turns_the_earths() {
    let earths = earth_field().si().xy().norm();
    for size in [10.0, 20.0, 40.0] {
        let half_turn = (microteslas(size).value / 2.0 / earths).asin().to_degrees();
        let (found, error) = disturbed(size, 90.0 + half_turn);
        assert!(found <= 5, "{size} uT: found in {found}");
        assert!((error - 2.0 * half_turn).abs() < 2.0, "{size} uT: {error} degrees off");
    }
}

// The flight after it.

type MakeFilter<F> = fn(NavState19<f64>, &Square<19>) -> F;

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
        let mut alignment = alignment(config());
        rig.run(seconds(18), |event| alignment.handle(event).unwrap());
        let start = if aligned {
            alignment.start(rig.time).ok()?
        } else {
            start_near(&rig.truth(), rig.time, seed)
        };
        let filter = filter(start.mean(), &start.covariance().unwrap());
        let mut ins = Ins::new(filter, start.time, config()).unwrap();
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
/// are no larger than when it starts from [`start_near`] the truth.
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
        let mut alignment = alignment(config());
        rig.run(seconds(18), |event| alignment.handle(event).unwrap());
        let start = alignment.start(rig.time).ok()?;
        // The default limits are for a filter that says what a receiver states, although the errors here are new in every fix.
        let config = InsConfig {
            lasting_gnss_error: LastingGnssError::AsStated,
            ..config()
        };
        let ins = Ins::new(ekf(start.mean(), &start.covariance().unwrap()), start.time, config).unwrap();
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

fn without_imu(sample: &SensorSample) -> bool {
    !matches!(sample, SensorSample::Imu(_))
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

/// The alignment gives the position the deviation of one fix, which is within the limits for an ordinary receiver.
#[test]
fn a_start_from_the_alignment_is_trusted_at_once() {
    watched_flights(FOREVER, |mut vehicle| {
        let changes = vehicle.fly(seconds(60), |_| true);
        assert_changes(&changes, &[]);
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
            (66.5, Position, Some(Doubt::TooUncertain)),
            (67.5, Velocity, Some(Doubt::TooUncertain)),
            (69.0, Position, Some(Doubt::NotMeasured { since })),
            (69.0, Velocity, Some(Doubt::NotMeasured { since })),
        ];
        assert_changes(&changes, &expected);
        let changes = vehicle.fly(seconds(120), |_| true);
        let expected = [(90.0, Position, None), (90.0, Velocity, None)];
        assert_changes(&changes, &expected);
        assert_eq!(vehicle.doubts, [None; 5]);
    });
}

/// The filter stays where it is. All that goes on is measured, but nothing in its solution can be trusted.
#[test]
fn a_filter_without_imu_data_is_trusted_in_nothing() {
    watched_flights(FOREVER, |mut vehicle| {
        vehicle.fly(seconds(60), |_| true);
        let changes = vehicle.fly(seconds(62), without_imu);
        let stopped = Some(Doubt::Stopped { since: seconds(60) });
        assert_changes(&changes, &QUANTITIES.map(|quantity| (60.5, quantity, stopped)));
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

/// The receiver's velocity and position go off to 3 m/s for 20 s, at once or within 3 s. The filter follows, but the
/// vehicle doesn't move, so nothing shows its heading.
#[test]
fn a_movement_that_only_the_receiver_sees_shows_no_heading() {
    for faster_each_second in [3.0, 1.0] {
        watched_flights(FOREVER, |mut vehicle| {
            vehicle.fly(seconds(100), without_magnetometer);
            assert!(vehicle.doubts[4].is_some());
            let mut changes = Vec::new();
            for second in 1..=20 {
                vehicle.rig.receiver_off[0] = (faster_each_second * f64::from(second)).min(3.0);
                changes.extend(vehicle.fly(seconds(100 + second), without_magnetometer));
            }
            vehicle.rig.receiver_off = [0.0; 2];
            changes.extend(vehicle.fly(seconds(160), without_magnetometer));
            let of_the_heading = changes.iter().any(|change| change.1 == NavQuantity::Heading);
            assert!(!of_the_heading, "{changes:?}");
        });
    }
}

// The heading from the rotation of the Earth.

/// How far off the heading is after `rest`, and its deviation, both in degrees.
fn north_after(grade: ImuGrade, rest: Micros, seed: u64) -> Result<[f64; 2], Vec<Missing>> {
    let heading = seed as f64 * 0.9;
    let attitude = RollPitchHeading {
        roll: degrees(4.0),
        pitch: degrees(-6.0),
        heading: degrees(heading),
    };
    let imu = ImuModel::Typical(grade).errors();
    let motion = PrescribedMotion::new(origin(), Stationary { attitude });
    let gnss = sensor_errors().gnss;
    let mut sensors = SimulatedSensors::new(motion, imu, IMU_INTERVAL, gnss, rest, Seed::single(seed)).unwrap();
    let noise = imu.filter_noise();
    let ins = InsConfig {
        noise: InsNoise {
            accel: noise.accel,
            gyro: noise.gyro,
            accel_bias: noise.accel_bias_walk,
            gyro_bias: noise.gyro_bias_walk,
            ..config().noise
        },
        ..config()
    };
    let biases = BiasSigmas {
        accel: noise.accel_bias,
        gyro: noise.gyro_bias,
        baro: start_sigmas().baro_bias,
        mag: start_sigmas().mag_bias,
    };
    let settings = AlignmentConfig {
        heading_from: HeadingOrigin::EarthRate,
        needs_barometer: false,
        ..AlignmentConfig::new(&ins.noise, biases)
    };
    let mut alignment = Alignment::new(ins, settings).unwrap();
    while let Some(event) = sensors.next().unwrap() {
        alignment.handle(&event).unwrap();
    }
    let start = alignment
        .start(rest)
        .map_err(|missing| missing.reasons().collect::<Vec<_>>())?;
    let found = (origin().ned_to_ecef().inverse() * start.attitude)
        .roll_pitch_heading()
        .heading;
    let off = (found.get::<angle::degree>() - heading + 540.0).rem_euclid(360.0) - 180.0;
    Ok([off, start.sigmas.heading.get::<angle::degree>()])
}

/// The documentation of `align` says how good a gyroscope has to be. A minute at rest, and what the heading is good to then,
/// in degrees.
#[test]
fn a_better_grade_finds_north_better_and_says_how_well() {
    for (grade, expected) in [
        (ImuGrade::Tactical, 5.0..15.0),
        (ImuGrade::Navigation, 0.02..0.2),
        (ImuGrade::Strategic, 0.002..0.05),
    ] {
        let outcomes = every_seed(400, |seed| north_after(grade, Micros(60_000_000), seed));
        // One in 100 is rejected by chance, which are 4.
        let good: Vec<[f64; 2]> = outcomes.into_iter().flatten().collect();
        assert!(good.len() >= 388, "{grade:?}: {}", good.len());
        let rms = mean(good.iter().map(|[off, _]| off * off)).sqrt();
        let stated = mean(good.iter().map(|[_, sigma]| *sigma));
        println!("{grade:?}: off by {rms} (RMS), stated {stated}");
        assert!(expected.contains(&stated), "{grade:?}: {stated}");
        // The deviation of a root mean square of 400 is 3.5 %. The bias of a tactical one is a little better than its sum.
        assert!((0.8..1.12).contains(&(rms / stated)), "{grade:?}: {rms} of {stated}");
    }
}

/// These can't tell their bias from the rotation of the Earth.
#[test]
fn a_cheap_gyroscope_says_that_it_does_not_find_north() {
    for grade in [ImuGrade::Consumer, ImuGrade::Industrial] {
        for outcome in every_seed(20, |seed| north_after(grade, Micros(60_000_000), seed)) {
            let missing = outcome.unwrap_err();
            assert!(matches!(missing[..], [Missing::GyroTooCoarse { .. }]), "{missing:?}");
        }
    }
}
