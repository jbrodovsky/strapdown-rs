//! A robot on flat ground that steers with its two driven wheels.
//!
//! Unlike the vehicles that [`FlightDynamics`](crate::FlightDynamics) moves, it has no forces: the robot
//! goes where its wheels roll. That is enough to test navigation and control at the speeds of a small robot.
//!
//! A wheel can slip, though: it then goes less far than it turns. How much is up to you, since there are no forces to say
//! it. [`WheelSlip`] is the little that wheels always do, and [`DifferentialRover::set_slip`] is for a wet floor or a robot
//! that is stuck. Wheels never slide sideways here.
//!
//! The ground can be a [local plane](TangentPlane::local), which is nowhere on the Earth. Gravity is then the standard
//! 9.80665 m/s^2 straight down, nothing turns below the robot, and the air is that at sea level. Every sensor works
//! there but a GNSS receiver.

use rand_chacha::ChaCha12Rng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::nalgebra::{Rotation2, Vector2, Vector3, try_convert};
use strapdown::uom::si::acceleration::{meter_per_second_squared, standard_gravity};
use strapdown::uom::si::angle::radian;
use strapdown::uom::si::angular_velocity::radian_per_second;
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Time};
use strapdown::uom::si::length::meter;
use strapdown::uom::si::velocity::meter_per_second;
use strapdown::{
    Air, AngularRate, Body, DifferentialDrive, Ecef, EncoderConfig, Geodetic, ImuIncrement, LinearAcceleration,
    LinearVelocity, Ltp, MagneticField, Micros, NavError, Ned, PlanarPose, Plant, Position, RollPitchHeading, Rot,
    SensorEvent, SensorSample, SensorSource, TangentPlane, Vec3, WheelEncoders, WheelRates, WheelTicks, earth_rate,
    gravity, standard_atmosphere,
};

use crate::{AirRelative, BodyState, Seed, SensorSuite, SimulatedPlant, Truth};

/// What the random numbers of the slip are for. The sensors use the smaller ones.
const SLIP_STREAM: u32 = 12;

/// Encoders on the driven wheels of a [`DifferentialRover`].
///
/// They count whole ticks, and the [`WheelEncoders`] of the robot make [odometry](SensorSample::Odometry) of those, as on
/// a real one.
///
/// **What the robot takes for its wheels is in `config`**, and what they truly are is in [`RoverConfig::drive`]. If the two differ, the
/// odometry drifts as with real wheels that were measured badly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoverEncoders {
    /// What the robot knows of its encoders.
    pub config: EncoderConfig,
    /// The time from one reading of the counters to the next.
    pub interval: Micros,
    /// The time of the first reading. The first sample comes with the second.
    pub first_at: Micros,
}

/// How much the wheels of a [`DifferentialRover`] slip all the time, each for itself.
///
/// The slip is the part of its way that a wheel turns without rolling on. It is a first-order Gauss-Markov process with a
/// mean of zero: what a wheel slips on average is the same as a smaller wheel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelSlip {
    /// The standard deviation of the slip: 0.02 is two percent.
    pub deviation: f64,
    /// How fast it changes. After this time, all but 1/e of it is forgotten.
    pub time_constant: Time,
}

/// What a [`DifferentialRover`] is like, and how it lets time pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoverConfig {
    /// The ground. On a [local plane](TangentPlane::local), there is no turning Earth below it.
    pub plane: TangentPlane,
    /// The wheels.
    pub drive: DifferentialDrive,
    /// The time constant with which the wheels reach a new speed. The larger it is, the more slowly the robot answers.
    pub wheel_lag: Time,
    /// The fastest that a wheel turns either way. A command beyond it is cut to it, **each wheel for itself**, so the
    /// robot then takes another curve than it was asked for.
    pub fastest_wheel: AngularVelocity,
    /// The length of a step of the motion.
    pub step: Micros,
    /// The time from one sample of the IMU to the next, a whole number of steps, or `None` if the robot has no IMU.
    pub imu_interval: Option<Micros>,
    /// The encoders on the wheels, if there are any.
    pub encoders: Option<RoverEncoders>,
    /// The Earth's magnetic field, which is the same everywhere on the plane, or `None` if the robot has no
    /// magnetometer. It moves nothing.
    pub magnetic_field: Option<Vec3<Ned, MagneticField>>,
}

impl RoverConfig {
    /// A robot with these wheels, which reach a new speed in 0.1 s and turn at 20 rad/s at most. It has an IMU at 100 Hz,
    /// no encoders, steps of 1 ms and no magnetic field.
    pub fn new(plane: TangentPlane, drive: DifferentialDrive) -> Self {
        Self {
            plane,
            drive,
            wheel_lag: Time::new::<strapdown::uom::si::time::second>(0.1),
            fastest_wheel: AngularVelocity::new::<radian_per_second>(20.0),
            step: Micros(1_000),
            imu_interval: Some(Micros(10_000)),
            encoders: None,
            magnetic_field: None,
        }
    }

    /// Checks that every setting can be used. The error names the one that can't.
    fn check(&self) -> Result<(), NavError> {
        let invalid = |what| Err(NavError::Invalid { what });
        for (number, what) in [
            (self.wheel_lag.value, "rover wheel lag"),
            (self.fastest_wheel.value, "rover fastest wheel"),
        ] {
            check_more_than_zero(number, what)?;
        }
        if self.step == Micros(0) {
            return invalid("rover step: zero");
        }
        if self.encoders.is_some_and(|encoders| encoders.interval == Micros(0)) {
            return invalid("encoder interval: zero");
        }
        if let Some(field) = self.magnetic_field
            && !field.si().iter().all(|number| number.is_finite())
        {
            return Err(NavError::NonFinite {
                what: "rover magnetic field",
            });
        }
        match self.imu_interval {
            Some(Micros(0)) => invalid("imu interval: zero"),
            Some(interval) if !interval.0.is_multiple_of(self.step.0) => {
                invalid("imu interval: not a whole number of rover steps")
            }
            _ => Ok(()),
        }
    }
}

/// Checks that `number` is finite and more than zero. An error calls it `what`.
fn check_more_than_zero(number: f64, what: &'static str) -> Result<(), NavError> {
    if !number.is_finite() {
        return Err(NavError::NonFinite { what });
    }
    if number <= 0.0 {
        return Err(NavError::Invalid { what });
    }
    Ok(())
}

/// How the robot moves at one time, in SI units.
#[derive(Clone, Copy, Debug)]
struct Motion {
    /// North and east of the plane's origin.
    place: Vector2<f64>,
    heading: f64,
    /// How fast the wheels turn.
    wheels: WheelRates,
    /// How fast they would turn at this speed if they didn't slip.
    rolling: WheelRates,
}

/// How much the wheels slip.
#[derive(Clone, Debug, Default)]
struct Slip {
    /// What comes and goes by itself, and where its random numbers are from.
    random: Option<(WheelSlip, ChaCha12Rng)>,
    /// The part of it that comes and goes, left and right.
    wandering: [f64; 2],
    /// What was asked for, and how much of it there is by now.
    asked: [f64; 2],
    reached: [f64; 2],
}

impl Slip {
    /// Goes on by `seconds`. `passed` is the part of a change of the wheels that has happened by then.
    fn step(&mut self, seconds: f64, passed: f64) {
        for (reached, asked) in self.reached.iter_mut().zip(self.asked) {
            *reached += (asked - *reached) * passed;
        }
        if let Some((slip, rng)) = &mut self.random {
            let kept = libm::exp(-seconds / slip.time_constant.value);
            let new = slip.deviation * libm::sqrt(1.0 - kept * kept);
            for part in &mut self.wandering {
                let normal: f64 = StandardNormal.sample(rng);
                *part = *part * kept + new * normal;
            }
        }
    }

    /// How fast wheels that turn at these `rates` roll.
    fn rolling(&self, rates: WheelRates) -> WheelRates {
        let [left, right] = [0, 1].map(|side: usize| {
            let part = |parts: &[f64; 2]| parts.get(side).copied().unwrap_or_default();
            1.0 - part(&self.wandering) - part(&self.reached)
        });
        WheelRates {
            left: rates.left * left,
            right: rates.right * right,
        }
    }
}

/// The counter of one wheel.
#[derive(Clone, Copy, Debug, Default)]
struct Counter {
    ticks: i32,
    /// The part of the next tick that the wheel has gone, from 0 to 1.
    part: f64,
}

impl Counter {
    /// The wheel goes on by `turns`.
    fn go_on(&mut self, turns: f64, ticks_per_turn: u32) -> Result<(), NavError> {
        let gone = self.part + turns * f64::from(ticks_per_turn);
        let whole = libm::floor(gone);
        let ticks = try_convert::<f64, i32>(whole).ok_or(NavError::Invalid {
            what: "wheel rates: too many ticks in one step",
        })?;
        self.ticks = self.ticks.wrapping_add(ticks);
        self.part = gone - whole;
        Ok(())
    }
}

/// The encoders as they run.
#[derive(Clone, Copy, Debug)]
struct Encoders {
    settings: RoverEncoders,
    left: Counter,
    right: Counter,
    /// What makes odometry of the counts, and when it last did. `None` before the first reading.
    running: Option<(WheelEncoders, Micros)>,
}

impl Encoders {
    fn new(settings: RoverEncoders) -> Result<Self, NavError> {
        // Whether the settings can be used shows at once, and not only at the first reading.
        WheelEncoders::new(settings.config, WheelTicks::default())?;
        Ok(Self {
            settings,
            left: Counter::default(),
            right: Counter::default(),
            running: None,
        })
    }

    /// The wheels go on for `seconds` at these mean `rates`.
    fn go_on(&mut self, rates: WheelRates, seconds: f64) -> Result<(), NavError> {
        let ticks = self.settings.config.ticks_per_turn;
        let turns = |rate: AngularVelocity| rate.get::<radian_per_second>() * seconds / core::f64::consts::TAU;
        self.left.go_on(turns(rates.left), ticks)?;
        self.right.go_on(turns(rates.right), ticks)
    }

    const fn ticks(&self) -> WheelTicks {
        WheelTicks {
            left: self.left.ticks,
            right: self.right.ticks,
        }
    }

    /// Reads the counters if that is due at `now`. The sample is of the time since the last reading.
    fn read(&mut self, now: Micros) -> Result<Option<SensorEvent>, NavError> {
        let ticks = self.ticks();
        let Some((encoders, last)) = &mut self.running else {
            if now >= self.settings.first_at {
                self.running = Some((WheelEncoders::new(self.settings.config, ticks)?, now));
            }
            return Ok(None);
        };
        let Some(passed) = now.since(*last).filter(|passed| *passed >= self.settings.interval) else {
            return Ok(None);
        };
        let sample = encoders.step(ticks, passed)?;
        *last = now;
        Ok(Some(SensorEvent {
            measured_at: now,
            available_at: now,
            sample: SensorSample::Odometry(sample),
        }))
    }
}
/// A simulated robot that steers with its two driven wheels, with a [`SensorSuite`] on board.
///
/// It is a [`Plant`] that takes [`WheelRates`]. It starts at a standstill, and a command is held until the next one. The
/// sensors measure after every step, and once at the start. The point that its state describes is in the middle
/// between the wheels, on the ground.
///
/// Take the events as from a [`Simulator`](crate::Simulator): at least once per interval of the fastest sensor.
///
/// # Examples
///
/// A robot without an IMU drives a quarter of a circle, and its wheel encoders are all that it has:
///
/// ```
/// use strapdown::uom::si::f64::{AngularVelocity, Length, Velocity};
/// use strapdown::uom::si::{angle, angular_velocity, length, velocity};
/// use strapdown::{
///     DifferentialDrive, Micros, PlanarPose, Plant, SensorSample, SensorSource, SourceId, TangentPlane,
/// };
/// use strapdown_physics::{
///     DifferentialRover, ImuErrors, OdometryErrors, RoverConfig, Seed, SensorErrors, SensorSuite,
/// };
///
/// let metres = Length::new::<length::meter>;
/// let plane = TangentPlane::local();
/// let drive = DifferentialDrive::new(metres(0.033), metres(0.16))?;
///
/// let wheels = OdometryErrors {
///     source: SourceId(1),
///     forward: Some(Velocity::new::<velocity::meter_per_second>(0.01)),
///     right: Some(Velocity::new::<velocity::meter_per_second>(0.01)),
///     turn_rate: Some(AngularVelocity::new::<angular_velocity::radian_per_second>(0.05)),
///     speed_scale: 0.01,
///     turn_scale: 0.01,
///     interval: Micros(20_000),
///     first_at: Micros(0),
///     delay: Micros(0),
/// };
/// let errors = SensorErrors { odometry: [Some(wheels), None], ..SensorErrors::new(ImuErrors::perfect()) };
/// let sensors = SensorSuite::new(errors, Seed::single(1))?;
/// let config = RoverConfig { imu_interval: None, ..RoverConfig::new(plane, drive) };
/// let mut rover = DifferentialRover::new(config, sensors, Micros(0), PlanarPose::default())?;
///
/// let speed = Velocity::new::<velocity::meter_per_second>(0.2);
/// let turn_rate = AngularVelocity::new::<angular_velocity::degree_per_second>(45.0);
/// rover.command(&drive.wheel_rates(speed, turn_rate))?;
/// // The wheels lag by 0.1 s.
/// for step in 1..=105 {
///     rover.advance(Micros(step * 20_000))?;
///     while let Some(event) = rover.next()? {
///         assert!(matches!(event.sample, SensorSample::Odometry(_)));
///     }
/// }
/// assert!((rover.pose().heading.get::<angle::degree>() - 90.0).abs() < 0.1);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Debug)]
pub struct DifferentialRover {
    config: RoverConfig,
    sensors: SensorSuite,
    motion: Motion,
    slip: Slip,
    encoders: Option<Encoders>,
    /// What the wheels are told to do.
    command: WheelRates,
    time: Micros,
    /// What an ideal IMU has added up since its last sample.
    increment: ImuIncrement,
    /// The air at the origin of the plane.
    air: Air,
    /// How the Earth turns below the plane.
    earth_rate: Vec3<Ecef, AngularRate>,
}

impl DifferentialRover {
    /// A robot that stands at `pose` at `time`. When this returns, the sensors that are due then have measured.
    ///
    /// # Errors
    ///
    /// - [`NavError::Invalid`] if the wheel lag, the speed of the fastest wheel, the step or the interval of the IMU
    ///   isn't more than zero, or that interval isn't a whole number of steps. Also if [`WheelEncoders`] can't use the
    ///   settings of the encoders, or they have an interval of zero.
    /// - [`NavError::Invalid`] if `sensors` has a magnetometer and `config` has no magnetic field, or if it has a GNSS
    ///   receiver and the plane is nowhere on the Earth.
    /// - [`NavError::NonFinite`] if `pose` or one of the settings holds a NaN or an infinity.
    /// - The errors of [`standard_atmosphere`], for the height of the plane.
    pub fn new(config: RoverConfig, sensors: SensorSuite, time: Micros, pose: PlanarPose) -> Result<Self, NavError> {
        config.check()?;
        if sensors.mag_bias().is_some() && config.magnetic_field.is_none() {
            return Err(NavError::Invalid {
                what: "rover magnetic field: a magnetometer needs one",
            });
        }
        let is_local = config.plane.is_local();
        let mut rover = Self {
            config,
            sensors,
            motion: Motion {
                place: Vector2::new(pose.north.get::<meter>(), pose.east.get::<meter>()),
                heading: pose.heading.get::<radian>(),
                wheels: WheelRates::default(),
                rolling: WheelRates::default(),
            },
            slip: Slip::default(),
            encoders: config.encoders.map(Encoders::new).transpose()?,
            command: WheelRates::default(),
            time,
            increment: NOTHING,
            air: standard_atmosphere(ground_height(&config.plane)?)?,
            earth_rate: if is_local { Vec3::zeros() } else { earth_rate() },
        };
        rover.measure()?;
        Ok(rover)
    }

    /// The robot with wheels that always slip a little, as `seed` says.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the deviation is negative or the time constant isn't more than zero, and
    /// [`NavError::NonFinite`] if one of the two is a NaN or an infinity.
    pub fn with_slip(mut self, slip: WheelSlip, seed: Seed) -> Result<Self, NavError> {
        if !slip.deviation.is_finite() {
            return Err(NavError::NonFinite { what: "wheel slip" });
        }
        if slip.deviation < 0.0 {
            return Err(NavError::Invalid { what: "wheel slip" });
        }
        check_more_than_zero(slip.time_constant.value, "wheel slip time constant")?;
        let mut rng = seed.generator(SLIP_STREAM);
        self.slip.wandering = [(); 2].map(|()| {
            let normal: f64 = StandardNormal.sample(&mut rng);
            normal * slip.deviation
        });
        self.slip.random = Some((slip, rng));
        Ok(self)
    }

    /// From now on, the left and the right wheel slip by these parts of their way, on top of what they
    /// [always](Self::with_slip) do: 0 on a good floor, and 1 for a wheel that spins on the spot. The floor gets hold of the wheels, or
    /// loses it, with the time constant with which the wheels answer.
    ///
    /// Any finite number is allowed. Below 0, a wheel goes farther than it turns, as one that slides down a ramp does. Above 1, it goes
    /// the other way than it turns, as when something pushes the robot back.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if one of the two is a NaN or an infinity. The slip stays as it was then.
    pub const fn set_slip(&mut self, left: f64, right: f64) -> Result<(), NavError> {
        if !(left.is_finite() && right.is_finite()) {
            return Err(NavError::NonFinite { what: "wheel slip" });
        }
        self.slip.asked = [left, right];
        Ok(())
    }

    /// What the counters of the encoders show, or `None` if there are none.
    pub fn wheel_ticks(&self) -> Option<WheelTicks> {
        self.encoders.as_ref().map(Encoders::ticks)
    }

    /// Where the robot truly is. The heading counts whole turns.
    pub fn pose(&self) -> PlanarPose {
        PlanarPose {
            north: Length::new::<meter>(self.motion.place.x),
            east: Length::new::<meter>(self.motion.place.y),
            heading: Angle::new::<radian>(self.motion.heading),
        }
    }

    /// How fast the wheels truly turn. If they slip, the robot goes another way.
    pub const fn wheel_rates(&self) -> WheelRates {
        self.motion.wheels
    }

    /// The sensors on board, which know their true biases.
    pub const fn sensors(&self) -> &SensorSuite {
        &self.sensors
    }

    /// The speed ahead in m/s and the turn rate in rad/s with the wheels rolling at these rates.
    fn speeds(&self, wheels: WheelRates) -> (f64, f64) {
        let (forward, turn_rate) = self.config.drive.motion(wheels);
        (forward.get::<meter_per_second>(), turn_rate.get::<radian_per_second>())
    }

    /// The part of a change of the wheels that happens in one step.
    fn passed_in_step(&self) -> f64 {
        -libm::expm1(-(self.config.step.as_time() / self.config.wheel_lag).value)
    }

    /// The rates of the wheels one step after `self.motion.wheels`.
    fn next_wheels(&self) -> WheelRates {
        let passed = self.passed_in_step();
        let fastest = self.config.fastest_wheel.value;
        let next = |now: AngularVelocity, asked: AngularVelocity| {
            let asked = AngularVelocity::new::<radian_per_second>(asked.value.clamp(-fastest, fastest));
            now + (asked - now) * passed
        };
        WheelRates {
            left: next(self.motion.wheels.left, self.command.left),
            right: next(self.motion.wheels.right, self.command.right),
        }
    }

    /// Rolls on by one step: along an arc, with the mean speed and the mean turn rate of the step.
    fn step(&mut self) -> Result<(), NavError> {
        if !(self.command.left.is_finite() && self.command.right.is_finite()) {
            return Err(NavError::NonFinite { what: "wheel rates" });
        }
        let end = self.time.0.checked_add(self.config.step.0).ok_or(NavError::Invalid {
            what: "rover time: the clock ends",
        })?;
        let seconds = self.config.step.as_seconds();
        let wheels = self.next_wheels();
        if let Some(encoders) = &mut self.encoders {
            encoders.go_on(mean(self.motion.wheels, wheels), seconds)?;
        }
        self.slip.step(seconds, self.passed_in_step());
        let rolling = self.slip.rolling(wheels);
        let (before, turning_before) = self.speeds(self.motion.rolling);
        let (after, turning_after) = self.speeds(rolling);
        let speed = f64::midpoint(before, after);
        let turn_rate = f64::midpoint(turning_before, turning_after);
        let turn = turn_rate * seconds;
        let halfway = self.motion.heading + turn / 2.0;
        self.add_increment(halfway, speed, (after - before) / seconds, turn_rate);
        // An arc is as long as its chord times half the angle over the sine of that.
        let half = turn / 2.0;
        let chord = if half.abs() < 1e-6 { 1.0 } else { libm::sin(half) / half };
        self.motion = Motion {
            place: self.motion.place + Rotation2::new(halfway) * Vector2::new(speed * seconds * chord, 0.0),
            heading: self.motion.heading + turn,
            wheels,
            rolling,
        };
        self.time = Micros(end);
        Ok(())
    }

    /// Adds what an ideal IMU feels in a step, from the motion halfway through it.
    fn add_increment(&mut self, heading: f64, speed: f64, acceleration: f64, turn_rate: f64) {
        let attitude = self.attitude(heading);
        let to_body = attitude.inverse();
        let velocity = attitude * Vec3::<Body, LinearVelocity>::from_si(Vector3::new(speed, 0.0, 0.0));
        let coriolis = *self.earth_rate.si() * 2.0;
        let outside = coriolis.cross(velocity.si()) - self.gravity().si();
        let own = Vector3::new(acceleration, speed * turn_rate, 0.0);
        let force = own + to_body.raw() * outside;
        let rate = self.rate(heading, turn_rate);
        let step = self.config.step;
        self.increment = ImuIncrement {
            angle: self.increment.angle + Vec3::from_si(rate.si() * step.as_seconds()),
            velocity: self.increment.velocity + Vec3::from_si(force * step.as_seconds()),
            interval: Micros(self.increment.interval.0.saturating_add(step.0)),
        };
    }

    /// What pulls at the robot. Without an Earth, that is the standard gravity, down from the plane.
    fn gravity(&self) -> Vec3<Ecef, LinearAcceleration> {
        let plane = &self.config.plane;
        if !plane.is_local() {
            return gravity(&self.position());
        }
        let pull = Acceleration::new::<standard_gravity>(1.0).get::<meter_per_second_squared>();
        plane.axes() * Vec3::north_east_down::<meter_per_second_squared>(0.0, 0.0, pull)
    }

    fn attitude(&self, heading: f64) -> Rot<Body, Ecef> {
        let level = Rot::<Body, Ltp>::from_roll_pitch_heading(RollPitchHeading {
            heading: Angle::new::<radian>(heading),
            ..RollPitchHeading::default()
        });
        self.config.plane.axes() * level
    }

    /// The turn rate relative to inertial space.
    fn rate(&self, heading: f64, turn_rate: f64) -> Vec3<Body, AngularRate> {
        self.attitude(heading).inverse() * self.earth_rate + Vec3::from_si(Vector3::new(0.0, 0.0, turn_rate))
    }

    fn position(&self) -> Vec3<Ecef, Position> {
        let place = self.motion.place;
        self.config
            .plane
            .to_ecef(&Vec3::from_si(Vector3::new(place.x, place.y, 0.0)))
    }

    /// Lets every sensor measure that is due and has not measured yet.
    fn measure(&mut self) -> Result<(), NavError> {
        let is_whole = |interval: Micros| self.increment.interval >= interval;
        let increment = self.config.imu_interval.is_some_and(is_whole).then_some(self.increment);
        let state = self.true_state();
        let truth = Truth {
            state,
            is_local: self.config.plane.is_local(),
            air: AirRelative {
                velocity: state.attitude.inverse() * state.velocity,
                air: self.air,
            },
            magnetic_field: self.config.magnetic_field.unwrap_or_else(Vec3::zeros),
            height_above_ground: Length::default(),
        };
        // The counters have only been read if there is room for the sample.
        let mut encoders = self.encoders;
        let odometry = encoders.as_mut().map(|encoders| encoders.read(self.time)).transpose()?;
        self.sensors
            .sample_with(self.time, &truth, increment, odometry.flatten())?;
        self.encoders = encoders;
        if increment.is_some() {
            self.increment = NOTHING;
        }
        Ok(())
    }
}

/// How high the origin of `plane` is above the ellipsoid. A local plane has no height, and counts as at sea level.
fn ground_height(plane: &TangentPlane) -> Result<Length, NavError> {
    if plane.is_local() {
        return Ok(Length::default());
    }
    Ok(Geodetic::from_ecef(&plane.to_ecef(&Vec3::zeros()))?.height())
}

/// The rates halfway between the two.
fn mean(before: WheelRates, after: WheelRates) -> WheelRates {
    WheelRates {
        left: (before.left + after.left) / 2.0,
        right: (before.right + after.right) / 2.0,
    }
}

/// The increment over no time.
const NOTHING: ImuIncrement = ImuIncrement {
    angle: Vec3::from_si(Vector3::new(0.0, 0.0, 0.0)),
    velocity: Vec3::from_si(Vector3::new(0.0, 0.0, 0.0)),
    interval: Micros(0),
};

impl SensorSource for DifferentialRover {
    type Error = NavError;

    /// The next event that is available. This never fails.
    fn next(&mut self) -> Result<Option<SensorEvent>, NavError> {
        Ok(self.sensors.next())
    }
}

impl SimulatedPlant for DifferentialRover {
    fn time(&self) -> Micros {
        self.time
    }

    fn true_state(&self) -> BodyState {
        let (speed, turn_rate) = self.speeds(self.motion.rolling);
        let attitude = self.attitude(self.motion.heading);
        BodyState {
            position: self.position(),
            velocity: attitude * Vec3::<Body, LinearVelocity>::from_si(Vector3::new(speed, 0.0, 0.0)),
            attitude,
            rate: self.rate(self.motion.heading, turn_rate),
        }
    }

    fn true_imu_biases(&self) -> Option<(Vec3<Body, LinearAcceleration>, Vec3<Body, AngularRate>)> {
        Some(self.sensors.imu_biases())
    }
}

impl Plant for DifferentialRover {
    type Actuators = WheelRates;

    /// Tells the wheels how fast to turn from now on. This never fails: a command that isn't finite shows as an error of
    /// the next [`advance`](Plant::advance), and can be replaced then.
    fn command(&mut self, actuators: &WheelRates) -> Result<(), NavError> {
        self.command = *actuators;
        Ok(())
    }

    /// Drives until `until`, which has to be a whole number of steps from now.
    ///
    /// # Errors
    ///
    /// - [`NavError::TimeMismatch`] if `until` is in the past, and [`NavError::Invalid`] if it lies between two
    ///   steps. Nothing has changed then.
    /// - [`NavError::Invalid`] if there may not be room for the next events, because too many weren't taken. Take
    ///   those that are available, and call again.
    /// - [`NavError::NonFinite`] if the command isn't finite.
    fn advance(&mut self, until: Micros) -> Result<(), NavError> {
        let duration = until.since(self.time).ok_or(NavError::TimeMismatch {
            expected: self.time,
            found: until,
        })?;
        if !duration.0.is_multiple_of(self.config.step.0) {
            return Err(NavError::Invalid {
                what: "time to advance to: not a whole number of steps from now",
            });
        }
        // The last call may have failed because the sensors could not measure.
        self.measure()?;
        while self.time < until {
            self.step()?;
            self.measure()?;
        }
        Ok(())
    }
}
