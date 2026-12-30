//! A vehicle and its sensors as one thing that flies, for an autopilot to drive.

use strapdown::uom::si::f64::Length;
use strapdown::{
    AngularRate, Body, ImuIncrement, LinearAcceleration, Micros, NavError, Plant, SensorEvent, SensorSource, Vec3,
};

use crate::{AirRelative, Airframe, BodyState, FlightDynamics, SensorSuite, Touchdown, Truth};

/// How a [`Simulator`] lets time pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimulatorConfig {
    /// The length of a [step](FlightDynamics::step) of the vehicle's motion.
    pub step: Micros,
    /// The time from one sample of the IMU to the next: a whole number of steps.
    pub imu_interval: Micros,
}

impl Default for SimulatorConfig {
    /// Steps of 1 ms, and an IMU at 250 Hz.
    fn default() -> Self {
        Self {
            step: Micros(1_000),
            imu_interval: Micros(4_000),
        }
    }
}

impl SimulatorConfig {
    /// Checks that every setting can be used. The error names the one that can't.
    fn check(&self) -> Result<(), NavError> {
        let invalid = |what| Err(NavError::Invalid { what });
        if self.step == Micros(0) {
            return invalid("simulator step: zero");
        }
        if self.imu_interval == Micros(0) {
            return invalid("imu interval: zero");
        }
        if !self.imu_interval.0.is_multiple_of(self.step.0) {
            return invalid("imu interval: not a whole number of simulator steps");
        }
        Ok(())
    }
}

/// A [`Plant`] that is simulated, and so knows where its vehicle truly is.
///
/// A real vehicle doesn't, which is why [`Plant`] has nothing of the kind. **An autopilot must never see this.** It is
/// for what is around the vehicles: to score an estimate, to measure the range from one vehicle to another, or to find
/// out whether two of them collide.
///
/// A bridge to another simulator implements it too, and can then be in one run with a [`Simulator`]. The state is along
/// the axes of the Earth, which are the same for every vehicle.
///
/// # Examples
///
/// The distance between any two simulated vehicles:
///
/// ```
/// use strapdown::uom::si::f64::Length;
/// use strapdown_physics::SimulatedPlant;
///
/// fn distance(one: &impl SimulatedPlant, other: &impl SimulatedPlant) -> Length {
///     (one.true_state().position - other.true_state().position).norm()
/// }
/// ```
pub trait SimulatedPlant: Plant {
    /// The present time, which [`true_state`](Self::true_state) is for.
    fn time(&self) -> Micros;

    /// Where the vehicle truly is and how it moves.
    fn true_state(&self) -> BodyState;

    /// The true biases of the accelerometer and the gyroscope at the last IMU sample: what they read above the truth. The default
    /// is `None`, for a vehicle that doesn't know them.
    fn true_imu_biases(&self) -> Option<(Vec3<Body, LinearAcceleration>, Vec3<Body, AngularRate>)> {
        None
    }
}

/// A vehicle that flies: [`FlightDynamics`] moves it, and a [`SensorSuite`] measures how.
///
/// It is driven as a [`Plant`]. Time passes in whole steps, and a command is held until the next one. The sensors
/// measure after every step, and once at the start.
///
/// The vehicle can stand on the ground that its dynamics [have](FlightDynamics::with_ground), and a range finder
/// measures down to it. If they have none, the range finder measures down to the ellipsoid. The vehicle falls through
/// that, until its flight ends with an error 1 km below, where the
/// [standard atmosphere](strapdown::standard_atmosphere) does.
///
/// # Taking the events
///
/// Take all that are available **at least once per interval of the fastest sensor**, which usually is the IMU. Then
/// there is always room for the next ones. There is room for 32, and those that are still on their way need some of
/// it.
///
/// # After an error
///
/// Nothing is lost. The simulator stands at the end of the last step that the vehicle could take, and the next
/// [`advance`](Plant::advance) goes on from there. What the sensors could not measure there, they measure first, so
/// events of that moment may come only after it.
///
/// A flight that has left the atmosphere is over: from then on, every call fails.
///
/// # Examples
///
/// A ball that spins as it falls, and a loop that stops the spin:
///
/// ```
/// use strapdown::nalgebra::{Matrix3, Vector1};
/// use strapdown::uom::si::f64::{Mass, Torque};
/// use strapdown::uom::si::{angular_velocity, length, mass, torque};
/// use strapdown::{Geodetic, Micros, NavError, Plant, Rot, SensorSample, SensorSource, Vec3};
/// use strapdown_physics::{
///     Airframe, BodyState, Conditions, Earth, Environment, FlightDynamics, ImuErrors, Loads, MassProperties,
///     Seed, SensorErrors, SensorSuite, Simulator, SimulatorConfig, Wind,
/// };
///
/// /// A ball with a motor that twists it about its forward axis, 20 ms late.
/// struct Ball(MassProperties);
///
/// impl Airframe<1> for Ball {
///     type Actuators = Torque;
///
///     fn mass(&self, _: &Vector1<f64>) -> Result<MassProperties, NavError> {
///         Ok(self.0)
///     }
///
///     fn state_rate(&self, twist: &Vector1<f64>, asked: &Torque, _: &Conditions) -> Vector1<f64> {
///         (Vector1::new(asked.value) - twist) / 0.02
///     }
///
///     fn loads(&self, twist: &Vector1<f64>, _: &Conditions) -> Loads {
///         let torque = Vec3::forward_right_down::<torque::newton_meter>(twist.x, 0.0, 0.0);
///         Loads { force: Vec3::zeros(), torque }
///     }
/// }
///
/// let ball = Ball(MassProperties::new(Mass::new::<mass::kilogram>(0.4), Matrix3::identity() * 5e-4)?);
/// let calm = Environment { earth: Earth::wgs84(), wind: Wind::Calm, magnetic_field: Vec3::zeros() };
/// let position = Vec3::earth_fixed::<length::kilometer>(6_380.0, 0.0, 0.0);
/// let spinning = BodyState {
///     position,
///     velocity: Vec3::zeros(),
///     attitude: Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north(),
///     rate: Vec3::forward_right_down::<angular_velocity::radian_per_second>(3.0, 0.0, 0.0),
/// };
/// let dynamics = FlightDynamics::new(ball, calm, spinning, Vector1::zeros(), Micros(0));
/// let sensors = SensorSuite::new(SensorErrors::new(ImuErrors::bmi088()), Seed::single(1))?;
/// let no_twist = Torque::new::<torque::newton_meter>(0.0);
/// let mut simulator = Simulator::new(dynamics, sensors, no_twist, SimulatorConfig::default())?;
///
/// while simulator.time() < Micros(2_000_000) {
///     // Take the events.
///     while let Some(event) = simulator.next()? {
///         if let SensorSample::Imu(sample) = event.sample {
///             // Compute: against the spin.
///             let spin = (sample.angle / sample.interval.as_time()).si().x;
///             let twist = Torque::new::<torque::newton_meter>(-0.005 * spin);
///             // Command.
///             simulator.command(&twist)?;
///         }
///     }
///     // Advance to the next sample of the IMU.
///     simulator.advance(Micros(simulator.time().0 + 4_000))?;
/// }
/// let spin = simulator.state().rate.norm();
/// assert!(spin.get::<angular_velocity::radian_per_second>() < 0.01);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Simulator<F: Airframe<A>, const A: usize> {
    dynamics: FlightDynamics<F, A>,
    sensors: SensorSuite,
    /// What the actuators are told to do.
    actuators: F::Actuators,
    config: SimulatorConfig,
}

impl<F: Airframe<A>, const A: usize> Simulator<F, A> {
    /// The vehicle of `dynamics` with `sensors`, whose actuators do `actuators` until the first command.
    ///
    /// To start in steady flight, give `dynamics` the state of that flight, and here the actuators that keep it. To
    /// start on the ground or on a launcher, make them with [`FlightDynamics::on_ground`] or
    /// [`FlightDynamics::on_launcher`].
    ///
    /// The flight starts at the time of `dynamics`. When this returns, the sensors that are due then have measured.
    /// The IMU has its first interval ahead of it.
    ///
    /// # Errors
    ///
    /// - [`NavError::Invalid`] if an interval of `config` is zero, or that of the IMU isn't a whole number of steps.
    /// - [`NavError::NonFinite`] if the magnetic field or the state is a NaN or an infinity.
    /// - The errors of [`FlightDynamics::air`], for the place where the flight starts.
    pub fn new(
        mut dynamics: FlightDynamics<F, A>,
        sensors: SensorSuite,
        actuators: F::Actuators,
        config: SimulatorConfig,
    ) -> Result<Self, NavError> {
        config.check()?;
        // Steps that were taken before belong to no interval of this IMU.
        dynamics.take_increment();
        let mut simulator = Self {
            dynamics,
            sensors,
            actuators,
            config,
        };
        simulator.measure()?;
        Ok(simulator)
    }

    /// The present time.
    pub const fn time(&self) -> Micros {
        self.dynamics.time()
    }

    /// Where the vehicle truly is and how it moves.
    pub const fn state(&self) -> &BodyState {
        self.dynamics.state()
    }

    /// The sensors on board, which know their true biases.
    pub const fn sensors(&self) -> &SensorSuite {
        &self.sensors
    }

    /// The true air at the vehicle and how it moves through it.
    ///
    /// # Errors
    ///
    /// The same as [`FlightDynamics::air`].
    pub fn air(&self) -> Result<AirRelative, NavError> {
        self.dynamics.air()
    }

    /// Says how high the ground below the vehicle is from now on, for its legs and for its range finder. The same as
    /// [`FlightDynamics::move_ground`], which says what to do on uneven ground.
    ///
    /// # Errors
    ///
    /// The same as [`FlightDynamics::move_ground`].
    pub fn move_ground(&mut self, height: Length) -> Result<(), NavError> {
        self.dynamics.move_ground(height)
    }

    /// Whether the vehicle truly touches the ground. The same as [`FlightDynamics::is_on_ground`].
    pub fn is_on_ground(&self) -> bool {
        self.dynamics.is_on_ground()
    }

    /// The first time that the vehicle truly came down onto the ground since the last call. The same as
    /// [`FlightDynamics::take_touchdown`], which says how to judge a landing with it.
    pub fn take_touchdown(&mut self) -> Option<Touchdown> {
        self.dynamics.take_touchdown()
    }

    /// Launches the aircraft that waits on a [launcher](crate::launcher), or lets go of a vehicle that is
    /// [moored](FlightDynamics::moored).
    ///
    /// # Errors
    ///
    /// The same as [`FlightDynamics::launch`].
    pub fn launch(&mut self) -> Result<(), NavError> {
        self.dynamics.launch()
    }

    /// Lets every sensor measure that is due and has not measured yet. If there is none, nothing changes.
    fn measure(&mut self) -> Result<(), NavError> {
        let is_whole = |increment: &ImuIncrement| increment.interval >= self.config.imu_interval;
        let increment = self.dynamics.increment().filter(is_whole);
        self.sensors.sample(self.time(), &self.truth()?, increment)?;
        // Taken only now: had the sensors refused it, it would still be needed.
        if increment.is_some() {
            self.dynamics.take_increment();
        }
        Ok(())
    }

    /// What the sensors see.
    fn truth(&self) -> Result<Truth, NavError> {
        let environment = self.dynamics.environment();
        let state = *self.state();
        let height = (environment.earth.height)(&state.position)?;
        let ground_height = self
            .dynamics
            .ground()
            .map_or_else(Length::default, |ground| ground.height);
        Ok(Truth {
            state,
            is_local: environment.earth.is_local,
            air: self.air()?,
            magnetic_field: environment.magnetic_field,
            height_above_ground: height - ground_height,
        })
    }
}

impl<F: Airframe<A>, const A: usize> SensorSource for Simulator<F, A> {
    type Error = NavError;

    /// The next event that is available. This never fails.
    fn next(&mut self) -> Result<Option<SensorEvent>, NavError> {
        Ok(self.sensors.next())
    }
}

impl<F: Airframe<A>, const A: usize> SimulatedPlant for Simulator<F, A> {
    fn time(&self) -> Micros {
        self.dynamics.time()
    }

    fn true_state(&self) -> BodyState {
        *self.state()
    }

    fn true_imu_biases(&self) -> Option<(Vec3<Body, LinearAcceleration>, Vec3<Body, AngularRate>)> {
        Some(self.sensors.imu_biases())
    }
}

impl<F: Airframe<A>, const A: usize> Plant for Simulator<F, A> {
    type Actuators = F::Actuators;

    /// Tells the actuators what to do from now on. This never fails: a command that isn't finite shows as an error of
    /// the next [`advance`](Plant::advance), and can be replaced then.
    fn command(&mut self, actuators: &F::Actuators) -> Result<(), NavError> {
        self.actuators = *actuators;
        Ok(())
    }

    /// Flies until `until`, which has to be a whole number of steps from now.
    ///
    /// # Errors
    ///
    /// - [`NavError::TimeMismatch`] if `until` is in the past, and [`NavError::Invalid`] if it lies between two
    ///   steps. Nothing has changed then.
    /// - [`NavError::Invalid`] if there may not be room for the next events, because too many weren't taken. Take
    ///   those that are available, and call again.
    /// - The errors of [`FlightDynamics::step`]. They end a flight, unless the command was at fault and another one
    ///   takes its place.
    fn advance(&mut self, until: Micros) -> Result<(), NavError> {
        let now = self.time();
        let duration = until.since(now).ok_or(NavError::TimeMismatch {
            expected: now,
            found: until,
        })?;
        if !duration.0.is_multiple_of(self.config.step.0) {
            return Err(NavError::Invalid {
                what: "time to advance to: not a whole number of steps from now",
            });
        }
        // The last call may have failed because the sensors could not measure.
        self.measure()?;
        while self.time() < until {
            self.dynamics.step(&self.actuators, self.config.step)?;
            self.measure()?;
        }
        Ok(())
    }
}
