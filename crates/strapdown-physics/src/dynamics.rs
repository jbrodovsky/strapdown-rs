//! A rigid body that moves by the forces and torques on it.
//!
//! The vehicle is an [`Airframe`]: it says how heavy it is and which [`Loads`] act on it. [`FlightDynamics`] adds
//! gravity and integrates the motion. It works along the axes of the turning Earth, so nothing in it depends on
//! where on the Earth the vehicle is. With [local ground or water](crate::Earth::local), it works along the axes of
//! that, which don't turn.
//!
//! # Equations
//!
//! With the position `p`, the velocity `v`, the quaternion `q` and the rotation `C` from the body's axes to the
//! Earth's, the rate `w` relative to inertial space, the rate `e` of the Earth, the mass `m`, the inertia `I`,
//! the force `f` and the torque `M`:
//!
//! ```text
//! p' = v
//! v' = C f / m + g(p) - 2 e x v        g has the centrifugal acceleration
//! q' = q (w - C^T e) / 2               a quaternion product
//! w' = I^-1 (M - w x I w)
//! ```
//!
//! `m` and `I` are those of the moment, which can change with the [states](Airframe::mass) of the airframe. What a
//! vehicle feels because they change isn't in the equations. For one that burns fuel, that is small, and an airframe
//! for which it isn't adds it to its loads.
//!
//! One step is one step of the fourth-order Runge-Kutta method, with the quaternion brought back to length 1.
//!
//! [`FlightDynamics::with_ground`] puts [ground](crate::ground) below the vehicle. Its forces and torques are then
//! part of `f` and `M`.
//!
//! [`FlightDynamics::afloat`] starts a vehicle that floats on [water](crate::water). What the water does to it is up to its
//! airframe, as with the air. [`FlightDynamics::moored`] holds it there until it is let go.
//!
//! [`FlightDynamics::on_launcher`] starts an aircraft on the rail of a [launcher](crate::launcher). There, the rail
//! gives `v'`, and `q'` and `w'` are zero. An IMU measures `C^T (v' - g(p) + 2 e x v)`.
//!
//! # Examples
//!
//! A ball with drag, dropped from 1 km. It has no actuators and no states of its own:
//!
//! ```
//! use strapdown::nalgebra::{Matrix3, SVector};
//! use strapdown::uom::si::f64::{Angle, Length, Mass};
//! use strapdown::uom::si::{angle, length, mass, velocity};
//! use strapdown::{Geodetic, LatitudeLongitude, Micros, NavError, Rot, Vec3, earth_rate};
//! use strapdown_physics::{
//!     Airframe, BodyState, Conditions, Earth, Environment, FlightDynamics, Loads, MassProperties, Wind,
//! };
//!
//! struct Ball(MassProperties);
//!
//! impl Airframe<0> for Ball {
//!     type Actuators = ();
//!
//!     fn mass(&self, _: &SVector<f64, 0>) -> Result<MassProperties, NavError> {
//!         Ok(self.0)
//!     }
//!
//!     fn state_rate(&self, _: &SVector<f64, 0>, _: &(), _: &Conditions) -> SVector<f64, 0> {
//!         SVector::zeros()
//!     }
//!
//!     fn loads(&self, _: &SVector<f64, 0>, conditions: &Conditions) -> Loads {
//!         // Half the density times the area of 100 cm^2 times a drag coefficient of 0.5.
//!         let air = &conditions.air;
//!         let speed = air.velocity.norm().get::<velocity::meter_per_second>();
//!         let drag = air.velocity.si() * (-0.5 * air.air.density.value * 0.01 * 0.5 * speed);
//!         Loads { force: Vec3::from_si(drag), torque: Vec3::zeros() }
//!     }
//! }
//!
//! let place = Geodetic::new(
//!     LatitudeLongitude {
//!         latitude: Angle::new::<angle::degree>(45.0),
//!         longitude: Angle::new::<angle::degree>(10.0),
//!     },
//!     Length::new::<length::kilometer>(1.0),
//! )?;
//! let attitude = place.ned_to_ecef() * Rot::level_north();
//! let at_rest = BodyState {
//!     position: place.to_ecef(),
//!     velocity: Vec3::zeros(),
//!     attitude,
//!     rate: attitude.inverse() * earth_rate(),
//! };
//! let calm = Environment { earth: Earth::wgs84(), wind: Wind::Calm, magnetic_field: Vec3::zeros() };
//! let ball = Ball(MassProperties::new(Mass::new::<mass::kilogram>(0.4), Matrix3::identity() * 5e-4)?);
//!
//! let mut dynamics = FlightDynamics::new(ball, calm, at_rest, SVector::zeros(), Micros(0));
//! for _ in 0..10_000 {
//!     dynamics.step(&(), Micros(1_000))?;
//! }
//! // By now, the drag carries nearly all of its weight.
//! let speed = dynamics.state().velocity.norm();
//! assert!((speed.get::<velocity::meter_per_second>() - 37.0).abs() < 1.0);
//! # Ok::<(), strapdown::NavError>(())
//! ```

use core::iter;

use strapdown::nalgebra::{Matrix3, Quaternion, SVector, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Angle, Length, Mass, MassDensity, Time};
use strapdown::{
    AngularRate, Body, Ecef, ForceVector, ImuIncrement, LinearAcceleration, LinearVelocity, Micros, NavError,
    RollPitchHeading, Rot, TorqueVector, Vec3,
};

use crate::environment::Place;
use crate::ground::{Footing, check_surface};
use crate::launcher::Rail;
use crate::{
    AirRelative, BodyState, Conditions, ContactPoint, Environment, Ground, Incline, Launcher, StartPlace, Touchdown,
    Water, resting,
};

/// How far an inertia matrix may be from symmetric, as a part of its largest element. Rounding leaves that much
/// when a matrix is turned to other axes.
const ASYMMETRY: f64 = 1e-9;

/// The mass of a body and how it is spread.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MassProperties {
    mass: Mass,
    /// In kg m^2.
    inertia: Matrix3<f64>,
    /// Its inverse, in 1/(kg m^2).
    inverse_inertia: Matrix3<f64>,
}

impl MassProperties {
    /// A body with this `mass` and this inertia about its centre of mass, along the body's axes, **in kg m^2**.
    ///
    /// The elements beside the diagonal are the products of inertia **with a minus sign**: the one of the
    /// forward and the down axis is the sum of `-x z` over the mass.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if one of the numbers is a NaN or an infinity, and [`NavError::Invalid`]
    /// if the mass isn't more than zero or the inertia isn't symmetric and positive definite.
    pub fn new(mass: Mass, inertia_kg_m2: Matrix3<f64>) -> Result<Self, NavError> {
        let inertia = inertia_kg_m2;
        if !mass.value.is_finite() {
            return Err(NavError::NonFinite { what: "mass" });
        }
        if mass.value <= 0.0 {
            return Err(NavError::Invalid { what: "mass" });
        }
        if !inertia.iter().all(|element| element.is_finite()) {
            return Err(NavError::NonFinite { what: "inertia" });
        }
        if (inertia - inertia.transpose()).amax() > ASYMMETRY * inertia.amax() {
            return Err(NavError::Invalid { what: "inertia" });
        }
        let factor = inertia.cholesky().ok_or(NavError::Invalid { what: "inertia" })?;
        Ok(Self {
            mass,
            inertia,
            inverse_inertia: factor.inverse(),
        })
    }

    /// The mass.
    pub const fn mass(&self) -> Mass {
        self.mass
    }

    /// The inertia about the centre of mass, along the body's axes, in kg m^2.
    pub const fn inertia_kg_m2(&self) -> &Matrix3<f64> {
        &self.inertia
    }
}

/// The force and the torque on a body, gravity left out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Loads {
    /// The sum of all forces but gravity.
    pub force: Vec3<Body, ForceVector>,
    /// The sum of their torques about the centre of mass.
    pub torque: Vec3<Body, TorqueVector>,
}

/// A vehicle's shape: what acts on it, given how it moves and what its actuators do.
///
/// An airframe can have `A` states of its own, which are plain numbers: the speeds of rotors, surfaces that lag behind
/// their commands, or the fuel that is left. It gives them their meaning and their units, and says how fast they
/// change. The simulator integrates them with the motion. Without any, `A` is zero.
///
/// The [module](self) has an example.
///
/// # When the mass changes
///
/// The position in a [`BodyState`] is always that of the centre of mass of the moment. If that moves within the
/// vehicle, [`loads`](Self::loads) has to give the torque about where it is now. The
/// [contact points](Self::contact_points) don't move with it.
pub trait Airframe<const A: usize> {
    /// What the actuators are told to do.
    type Actuators: Copy;

    /// The mass and the inertia in these `states`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`MassProperties::new`] if there are none in these `states`, such as after more fuel than
    /// there was has been burnt. They end the flight.
    fn mass(&self, states: &SVector<f64, A>) -> Result<MassProperties, NavError>;

    /// How fast the `states` change, per second, under these `conditions` and while the actuators are told to do
    /// `actuators`.
    fn state_rate(
        &self,
        states: &SVector<f64, A>,
        actuators: &Self::Actuators,
        conditions: &Conditions,
    ) -> SVector<f64, A>;

    /// The force and the torque on the vehicle in these `states` and `conditions`, gravity left out.
    ///
    /// What the ground does to the [contact points](Self::contact_points) is left out too: the simulator adds it. The
    /// ground is in the `conditions` for what else it does, such as the lift that a wing gains close to it, and for a
    /// landing gear that the airframe models by itself. An airframe that works out the whole push of the ground names no contact
    /// points for it. One that leaves the push to the simulator and adds only the grip, as [`Car`](crate::Car) does, names them as
    /// [wheels](ContactPoint::wheel).
    ///
    /// The rate of the body is relative to inertial space. The air turns with the Earth, so relative to the air, a
    /// vehicle turns up to 0.004 deg/s faster or slower.
    fn loads(&self, states: &SVector<f64, A>, conditions: &Conditions) -> Loads;

    /// The points with which it touches the ground, up to 8. Without any, it falls through.
    fn contact_points(&self) -> impl Iterator<Item = ContactPoint> {
        iter::empty()
    }

    /// How high its centre of mass is above still water with this `density` while it floats there, level. `None` if it doesn't
    /// float.
    ///
    /// What the water does to it is part of the [`loads`](Self::loads).
    fn height_afloat(&self, _density: MassDensity) -> Option<Length> {
        None
    }
}

/// A vehicle in flight: its shape, what is around it and how it moves.
///
/// The [module](self) has the equations and an example.
#[derive(Debug, Clone)]
pub struct FlightDynamics<F, const A: usize> {
    airframe: F,
    environment: Environment,
    /// `None` if there is no ground.
    footing: Option<Footing>,
    /// `None` if there is no water.
    water: Option<Water>,
    /// `None` if the vehicle is free, and not on a launcher.
    rail: Option<Rail>,
    moving: Moving<A>,
    time: Micros,
    /// What an IMU has measured since the last call of `take_increment`.
    increment: ImuIncrement,
}

/// An increment over no time.
const NO_INCREMENT: ImuIncrement = ImuIncrement {
    angle: Vec3::from_si(Vector3::new(0.0, 0.0, 0.0)),
    velocity: Vec3::from_si(Vector3::new(0.0, 0.0, 0.0)),
    interval: Micros(0),
};

impl<F: Airframe<A>, const A: usize> FlightDynamics<F, A> {
    /// The vehicle `airframe` in `environment`, which starts at `time` in the state `start`, with its own
    /// `states`.
    pub const fn new(
        airframe: F,
        environment: Environment,
        start: BodyState,
        states: SVector<f64, A>,
        time: Micros,
    ) -> Self {
        Self {
            airframe,
            environment,
            footing: None,
            water: None,
            rail: None,
            moving: Moving { body: start, states },
            time,
            increment: NO_INCREMENT,
        }
    }

    /// The vehicle `airframe` in `environment`, which stands on `ground` from `time` on, with its own
    /// `states`.
    ///
    /// Its centre of mass is above the place `below`, and its nose has the true heading `heading`. One that can't stand
    /// level leans to the right, or back.
    ///
    /// It is at rest, and its springs just carry its weight, so it doesn't bounce. Wind and motors that already turn
    /// push it from the first step on, and it gives by a part of what it sinks in. Finding out how it stands takes less
    /// time than 0.1 s of simulated flight.
    ///
    /// The environment's [`Earth`](crate::Earth) has to measure heights from the ellipsoid, as [`Earth::wgs84`] does, or be
    /// [local](crate::Earth::local).
    ///
    /// [`Earth::wgs84`]: crate::Earth::wgs84
    ///
    /// # Errors
    ///
    /// The same as [`with_ground`](Self::with_ground). Also returns [`NavError::NonFinite`] if `heading` isn't finite,
    /// and [`NavError::Invalid`] if the airframe has no [points](Airframe::contact_points) that can carry it, if it
    /// falls over because they aren't around its centre of mass, if they are so stiff that they hardly give, or if
    /// `below` isn't a place on the Earth or on the local ground, whichever the environment has.
    pub fn on_ground(
        airframe: F,
        environment: Environment,
        ground: Ground,
        below: impl Into<StartPlace>,
        heading: Angle,
        states: SVector<f64, A>,
        time: Micros,
    ) -> Result<Self, NavError> {
        let footing = Footing::new(ground, airframe.contact_points())?;
        let standing = resting::state(
            &footing,
            airframe.mass(&states)?.mass(),
            &environment.earth,
            below.into(),
            heading,
        )?;
        Self::new(airframe, environment, standing, states, time).with_ground(ground)
    }

    /// The vehicle `airframe` in `environment`, which floats on `water` from `time` on, with its own `states`.
    ///
    /// Its centre of mass is above the place `below`, and its nose has the true heading `heading`. It is level and doesn't
    /// move over the ground, as if somebody had held it and lets go now. A current takes it along from the first step on, and
    /// the waves lift it.
    ///
    /// The environment's [`Earth`](crate::Earth) has to measure heights from the ellipsoid, as [`Earth::wgs84`] does, or be
    /// [local](crate::Earth::local).
    ///
    /// [`Earth::wgs84`]: crate::Earth::wgs84
    ///
    /// # Errors
    ///
    /// The same as [`with_water`](Self::with_water). Also returns [`NavError::NonFinite`] if `heading` isn't finite, and
    /// [`NavError::Invalid`] if the airframe doesn't [float](Airframe::height_afloat), or if `below` isn't a place on the
    /// Earth or on the local water, whichever the environment has.
    pub fn afloat(
        airframe: F,
        environment: Environment,
        water: Water,
        below: impl Into<StartPlace>,
        heading: Angle,
        states: SVector<f64, A>,
        time: Micros,
    ) -> Result<Self, NavError> {
        if !heading.is_finite() {
            return Err(NavError::NonFinite { what: "heading" });
        }
        water.check()?;
        water.check_locality(&environment.earth)?;
        let above = airframe.height_afloat(water.density).ok_or(NavError::Invalid {
            what: "airframe: it doesn't float",
        })?;
        let below = below.into();
        let still = below.up(water.level, &environment.earth)?;
        let level = Place {
            height: water.level,
            ned_to_ecef: still.ned_to_ecef,
        };
        let wave = water.surface(&still.position, time, &level.ned_to_ecef).height;
        let place = below.up(water.level + wave + above, &environment.earth)?;
        let turned = Rot::from_roll_pitch_heading(RollPitchHeading {
            roll: Angle::default(),
            pitch: Angle::default(),
            heading,
        });
        let attitude = place.ned_to_ecef * turned;
        let floating = BodyState {
            position: place.position,
            velocity: Vec3::zeros(),
            attitude,
            rate: attitude.inverse() * environment.earth.rate_vector(),
        };
        Self::new(airframe, environment, floating, states, time).with_water(water)
    }

    /// The aircraft `airframe` in `environment`, which lies on the rail of `launcher` from `time` on, with its
    /// own `states`. It stays there until [`launch`](Self::launch).
    ///
    /// The [`launcher`](crate::launcher) module says what the rail does, and has an example.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if a number of `launcher` is a NaN or an infinity, and [`NavError::Invalid`] if
    /// its rail is steeper than 90 degrees, or has no length or no speed. A launcher stands on the Earth, so it is also
    /// invalid in a [local](crate::Earth::local) environment.
    pub fn on_launcher(
        airframe: F,
        environment: Environment,
        launcher: Launcher,
        states: SVector<f64, A>,
        time: Micros,
    ) -> Result<Self, NavError> {
        let (waiting, rail) = launcher.set_up(&environment.earth)?;
        let mut dynamics = Self::new(airframe, environment, waiting, states, time);
        dynamics.rail = Some(rail);
        Ok(dynamics)
    }

    /// Puts `ground` below the vehicle. Without it, there is none, and a vehicle can fall for ever.
    ///
    /// The [`ground`](crate::ground) module has the forces. To start on the ground, use [`on_ground`](Self::on_ground).
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if a number of `ground` or of the airframe's
    /// [contact points](Airframe::contact_points) is a NaN or an infinity, and [`NavError::Invalid`] if a friction, a
    /// stiffness or a damping is negative, or if there are more than 8 points. Also returns the errors of
    /// [`step`](Self::step) for the place where the vehicle is.
    pub fn with_ground(mut self, ground: Ground) -> Result<Self, NavError> {
        let mut footing = Footing::new(ground, self.airframe.contact_points())?;
        // On a launcher, the rail carries the aircraft.
        if self.rail.is_none() {
            let body = &self.moving.body;
            let place = self.environment.place_of(body)?;
            footing.take_hold(body, &place, self.environment.earth.rate_vector());
        }
        self.footing = Some(footing);
        Ok(self)
    }

    /// Puts `water` below or around the vehicle. To start on it, use [`afloat`](Self::afloat).
    ///
    /// Only an airframe that asks for it feels it. The others fall through.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if a number of `water` is a NaN or an infinity, and [`NavError::Invalid`] if its
    /// density isn't more than zero, or if its waves are on the Earth and the environment [isn't](crate::Earth::local), or
    /// the other way round.
    pub fn with_water(mut self, water: Water) -> Result<Self, NavError> {
        water.check()?;
        water.check_locality(&self.environment.earth)?;
        self.water = Some(water);
        Ok(self)
    }

    /// Holds the vehicle still where it is, until [`launch`](Self::launch) lets go of it.
    ///
    /// This is a boat at its pier: neither the current nor the waves move it, and its propellers can turn. A program can
    /// align its navigation then, which a boat that rocks and drifts makes hard.
    ///
    /// **Call it before the first step.** It stops any vehicle at once, also one that flies, and takes it off its launcher.
    #[must_use]
    pub fn moored(mut self) -> Self {
        let body = &mut self.moving.body;
        body.velocity = Vec3::zeros();
        body.rate = body.attitude.inverse() * self.environment.earth.rate_vector();
        self.rail = Some(Rail::mooring());
        self
    }

    /// Launches the aircraft that waits on a launcher, or lets go of a vehicle that is [moored](Self::moored). The next step
    /// is its first one along the rail, or on its own.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if none waits: nothing holds the vehicle, or it was launched before.
    pub fn launch(&mut self) -> Result<(), NavError> {
        let waiting = self.rail.as_mut().filter(|rail| rail.is_waiting());
        let rail = waiting.ok_or(NavError::Invalid {
            what: "launch: nothing holds the vehicle",
        })?;
        rail.launch(self.time);
        Ok(())
    }

    /// Lets `duration` pass, in one step, while the actuators are told to do `actuators`.
    ///
    /// Steps of 1 ms are short enough for small vehicles, whose motors lag by 5 ms or more. **In the air, take none longer
    /// than 10 ms.** After 4 s of hard turning to and fro, this is how far an x500 and an [`Aerosonde`](crate::Aerosonde)
    /// were from where steps of 0.1 ms took them:
    ///
    /// | Step | x500 | Aerosonde |
    /// |---|---|---|
    /// | 1 ms | under 1 µm, 1e-7° | under 1 µm, 1e-9° |
    /// | 10 ms | 0.4 mm, 0.0015° | 4 µm, 1e-5° |
    /// | 20 ms | 2 cm, 0.4° | 0.1 mm, 0.0003° |
    /// | 50 ms | 2 m, 48° | 8 cm, 0.2° |
    /// | 100 ms | an error | an error |
    ///
    /// That was in calm air. Gusts are held over a step, so a longer one also leaves out the quickest of them.
    ///
    /// They are short enough for the [ground](crate::ground) too. A landing does end a few millimetres elsewhere with
    /// other steps, because a step can't tell when within it the first point touched. Steps of 1 ms and of 0.1 ms ended
    /// less than 4 mm apart in 99 of 100 random gentle landings of the vehicles in this crate. A vehicle that is just
    /// about to tip over can do so with one step and not with another.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the vehicle leaves the heights of
    /// [`standard_atmosphere`](strapdown::standard_atmosphere), [`NavError::NearEarthCentre`] if it gets that
    /// far down, and [`NavError::NonFinite`] if the wind or a number of its state would not be finite. Also returns
    /// the errors of the airframe's [`mass`](Airframe::mass). Nothing has changed then.
    pub fn step(&mut self, actuators: &F::Actuators, duration: Micros) -> Result<(), NavError> {
        // These are copies, so that a step that fails changes nothing.
        let mut moving = self.moving;
        let mut increment = self.increment;

        // A vehicle on a rail spends the first part of the step there. If the rail ends within the step, it is free for
        // the rest of it.
        let whole = duration.as_time();
        let part_on_rail = |rail: &Rail| rail.part_of_step(self.time, whole);
        let on_the_rail = self.rail.as_ref().map_or_else(Time::default, part_on_rail);
        let ends_on_the_rail = self.rail.is_some() && on_the_rail >= whole;

        if let Some(rail) = &self.rail {
            let slope = |moving: &Moving<A>| self.slope_on_rail(rail, moving, actuators);
            moving = moving.integrate(slope, on_the_rail, &mut increment)?;
        }
        if !ends_on_the_rail {
            let slope = |moving: &Moving<A>| self.slope(moving, actuators);
            moving = moving.integrate(slope, whole - on_the_rail, &mut increment)?;
            if let Some(footing) = &mut self.footing {
                let before = Touchdown {
                    time: self.time,
                    state: self.moving.body,
                };
                let place = self.environment.place_of(&moving.body)?;
                footing.follow(before, &moving.body, &place, self.environment.earth.rate_vector());
            }
            self.rail = None;
        }

        increment.interval = Micros(increment.interval.0.saturating_add(duration.0));
        self.moving = moving;
        self.increment = increment;
        self.time = Micros(self.time.0.saturating_add(duration.0));
        self.environment.wind.advance(duration);
        Ok(())
    }

    /// What a perfect IMU at the centre of mass has measured since the last call: the integrals of the specific
    /// force and of the rate relative to inertial space, each along the body's axes of the moment.
    ///
    /// `None` if there has been no step since.
    pub fn take_increment(&mut self) -> Option<ImuIncrement> {
        let increment = self.increment();
        self.increment = NO_INCREMENT;
        increment
    }

    /// What [`take_increment`](Self::take_increment) would return now. This takes nothing.
    pub fn increment(&self) -> Option<ImuIncrement> {
        (self.increment.interval > Micros(0)).then_some(self.increment)
    }

    /// Where the vehicle is and how it moves.
    pub const fn state(&self) -> &BodyState {
        &self.moving.body
    }

    /// The airframe's own states, such as the speeds of its rotors. The airframe says what they are.
    pub const fn states(&self) -> &SVector<f64, A> {
        &self.moving.states
    }

    /// The time that this state is for.
    pub const fn time(&self) -> Micros {
        self.time
    }

    /// The air at the vehicle and how it moves through it, gusts included.
    ///
    /// # Errors
    ///
    /// The same as [`step`](Self::step), for the place where the vehicle is.
    pub fn air(&self) -> Result<AirRelative, NavError> {
        let body = &self.moving.body;
        self.environment.air_at(&self.environment.place_of(body)?, body)
    }

    /// Everything around the vehicle that can act on it, as its airframe is told.
    ///
    /// # Errors
    ///
    /// The same as [`step`](Self::step), for the place where the vehicle is.
    pub fn conditions(&self) -> Result<Conditions, NavError> {
        let body = &self.moving.body;
        self.conditions_in(&self.environment.place_of(body)?, body)
    }

    /// The conditions for the vehicle at `body`, which is in `place`.
    fn conditions_in(&self, place: &Place, body: &BodyState) -> Result<Conditions, NavError> {
        Ok(Conditions {
            body: *body,
            air: self.environment.air_at(place, body)?,
            ground: self
                .footing
                .as_ref()
                .map(|footing| footing.relative_to(place, body, self.environment.earth.rate_vector())),
            // The waves of the start of a step last for all of it, as gusts do.
            water: self
                .water
                .as_ref()
                .map(|water| water.relative_to(place, body, self.time, &self.environment.earth)),
        })
    }

    /// What is around the vehicle, with the gusts of the moment.
    pub const fn environment(&self) -> &Environment {
        &self.environment
    }

    /// Says that the ground below the vehicle is at this `height` from now on, and rises from there as `incline` says.
    /// Without [ground](Self::with_ground), nothing changes.
    ///
    /// That is how to have **uneven ground**: call this before each step with the height and the incline of the ground at the
    /// place where the vehicle is. All its points then stand on the plane through that place. The vehicle leans with it, rolls
    /// and slides down, and climbing costs a push.
    ///
    /// The incline has to belong to the heights. If the ground rises and `incline` is level, a vehicle that drives sinks in
    /// deeper the faster it is. It should also change little over the length of the vehicle: a kerb or a sharp bend gives
    /// it a kick that no real one feels.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if a number is a NaN or an infinity, whether there is ground or not. The ground is then
    /// as it was.
    pub fn move_ground(&mut self, height: Length, incline: Incline) -> Result<(), NavError> {
        check_surface(height, incline)?;
        if let Some(footing) = &mut self.footing {
            footing.move_ground(height, incline, self.moving.body.position);
        }
        Ok(())
    }

    /// How high the ground is straight below the vehicle. `None` without ground.
    ///
    /// # Errors
    ///
    /// Returns an error if the vehicle has no place on the Earth, such as in the middle of it.
    pub fn ground_height(&self) -> Result<Option<Length>, NavError> {
        let Some(footing) = &self.footing else { return Ok(None) };
        let body = &self.moving.body;
        let place = self.environment.place_of(body)?;
        Ok(Some(footing.height_below(&body.position, &place)))
    }

    /// The ground below the vehicle, if there is one, with the height that it was moved to last.
    pub fn ground(&self) -> Option<&Ground> {
        self.footing.as_ref().map(Footing::ground)
    }

    /// The water that the vehicle can float on, if there is some.
    pub const fn water(&self) -> Option<&Water> {
        self.water.as_ref()
    }

    /// Whether the vehicle touches the ground with at least one of its [points](Airframe::contact_points).
    ///
    /// An aircraft that is still on a launcher doesn't.
    pub fn is_on_ground(&self) -> bool {
        self.footing.as_ref().is_some_and(Footing::is_on_ground)
    }

    /// The first time that the vehicle came down from the air onto the ground since the last call.
    ///
    /// `None` if it hasn't come down since. Standing on the ground from the start doesn't count.
    ///
    /// To judge a landing, call this when the landing begins, and again when the vehicle is at rest. The second call
    /// gives the first touch of the landing, and not one of the bounces after it, which are usually softer. The first
    /// call drops what came before: a vehicle can hop at take-off, as the x500 does in gusty wind, and without that
    /// call, the end of the hop would be taken for the landing.
    pub fn take_touchdown(&mut self) -> Option<Touchdown> {
        self.footing.as_mut().and_then(Footing::take_touchdown)
    }

    /// The equations of motion of a free vehicle.
    fn slope(&self, moving: &Moving<A>, actuators: &F::Actuators) -> Result<Slope<A>, NavError> {
        let Moving { body, states } = moving;
        let place = self.environment.place_of(body)?;
        let conditions = self.conditions_in(&place, body)?;
        let earth = self.environment.earth;
        let earth_rate = earth.rate_vector();
        let Loads { mut force, mut torque } = self.airframe.loads(states, &conditions);
        if let Some(footing) = &self.footing {
            let from_ground = footing.loads(body, &place, earth_rate);
            force = force + from_ground.force;
            torque = torque + from_ground.torque;
        }
        let MassProperties {
            mass,
            inertia,
            inverse_inertia,
        } = self.airframe.mass(states)?;
        let specific_force = Vec3::<Body, LinearAcceleration>::from_si(force.si() / mass.value);
        let coriolis = earth_rate.cross(body.velocity) * -2.0;
        let rate = body.rate.si();
        let rate_to_earth = body.rate - body.attitude.inverse() * earth_rate;
        Ok(Slope {
            velocity: body.velocity,
            acceleration: body.attitude * specific_force + (earth.gravity)(&body.position) + coriolis,
            attitude: body.attitude.raw().into_inner() * Quaternion::from_imag(rate_to_earth.si() / 2.0),
            angular_acceleration: inverse_inertia * (torque.si() - rate.cross(&(inertia * rate))),
            states: self.airframe.state_rate(states, actuators, &conditions),
            rate: body.rate,
            specific_force,
        })
    }

    /// The equations of motion on `rail`, which moves the aircraft and doesn't let it turn.
    fn slope_on_rail(&self, rail: &Rail, moving: &Moving<A>, actuators: &F::Actuators) -> Result<Slope<A>, NavError> {
        let Moving { body, states } = moving;
        let conditions = self.conditions_in(&self.environment.place_of(body)?, body)?;
        let earth = self.environment.earth;
        let acceleration = rail.acceleration();
        let coriolis = earth.rate_vector().cross(body.velocity) * -2.0;
        Ok(Slope {
            velocity: body.velocity,
            acceleration,
            attitude: Quaternion::from_imag(Vector3::zeros()),
            angular_acceleration: Vector3::zeros(),
            states: self.airframe.state_rate(states, actuators, &conditions),
            rate: body.rate,
            specific_force: body.attitude.inverse() * (acceleration - (earth.gravity)(&body.position) - coriolis),
        })
    }
}

/// Everything that the equations of motion change.
#[derive(Debug, Clone, Copy)]
struct Moving<const A: usize> {
    body: BodyState,
    states: SVector<f64, A>,
}

impl<const A: usize> Moving<A> {
    /// Where this gets in `duration`, in one step of the Runge-Kutta method. What an IMU measures on the way is added
    /// to `increment`.
    fn integrate(
        &self,
        slope: impl Fn(&Self) -> Result<Slope<A>, NavError>,
        duration: Time,
        increment: &mut ImuIncrement,
    ) -> Result<Self, NavError> {
        let half = duration / 2.0;
        let first = slope(self)?;
        let second = slope(&self.after(&first, half)?)?;
        let third = slope(&self.after(&second, half)?)?;
        let fourth = slope(&self.after(&third, duration)?)?;
        let sum = first.plus(&second, 2.0).plus(&third, 2.0).plus(&fourth, 1.0);
        let sixth = duration / 6.0;
        increment.angle = increment.angle + sum.rate * sixth;
        increment.velocity = increment.velocity + sum.specific_force * sixth;
        self.after(&sum, sixth)
    }

    /// Where this gets if it changes with `slope` for `duration`. It is an error if a number of that isn't finite.
    fn after(&self, slope: &Slope<A>, duration: Time) -> Result<Self, NavError> {
        let Self { body, states } = self;
        let seconds = duration.value;
        let attitude = body.attitude.raw().into_inner() + slope.attitude * seconds;
        let after = Self {
            body: BodyState {
                position: body.position + slope.velocity * duration,
                velocity: body.velocity + slope.acceleration * duration,
                attitude: Rot::from_raw(UnitQuaternion::new_normalize(attitude)),
                rate: body.rate + Vec3::from_si(slope.angular_acceleration * seconds),
            },
            states: states + slope.states * seconds,
        };
        if after.is_finite() {
            Ok(after)
        } else {
            Err(NavError::NonFinite {
                what: "state of the simulated body",
            })
        }
    }

    fn is_finite(&self) -> bool {
        let BodyState {
            position,
            velocity,
            attitude,
            rate,
        } = &self.body;
        let vectors = [position.si(), velocity.si(), rate.si()];
        vectors.into_iter().flatten().all(|number| number.is_finite())
            && attitude.raw().coords.iter().all(|number| number.is_finite())
            && self.states.iter().all(|number| number.is_finite())
    }
}

/// How fast a [`Moving`] changes, and what an IMU on it measures.
#[derive(Debug, Clone, Copy)]
struct Slope<const A: usize> {
    velocity: Vec3<Ecef, LinearVelocity>,
    acceleration: Vec3<Ecef, LinearAcceleration>,
    /// Of the quaternion, per second.
    attitude: Quaternion<f64>,
    /// In rad/s^2.
    angular_acceleration: Vector3<f64>,
    /// Per second.
    states: SVector<f64, A>,
    /// Relative to inertial space.
    rate: Vec3<Body, AngularRate>,
    specific_force: Vec3<Body, LinearAcceleration>,
}

impl<const A: usize> Slope<A> {
    /// The sum of this and `weight` times `other`.
    fn plus(&self, other: &Self, weight: f64) -> Self {
        Self {
            velocity: self.velocity + other.velocity * weight,
            acceleration: self.acceleration + other.acceleration * weight,
            attitude: self.attitude + other.attitude * weight,
            angular_acceleration: self.angular_acceleration + other.angular_acceleration * weight,
            states: self.states + other.states * weight,
            rate: self.rate + other.rate * weight,
            specific_force: self.specific_force + other.specific_force * weight,
        }
    }
}

#[cfg(test)]
mod tests {
    use strapdown::NavError;
    use strapdown::nalgebra::Matrix3;
    use strapdown::uom::si::f64::Mass;
    use strapdown::uom::si::mass;

    use super::MassProperties;

    fn properties(kilograms: f64, inertia: Matrix3<f64>) -> Result<MassProperties, NavError> {
        MassProperties::new(Mass::new::<mass::kilogram>(kilograms), inertia)
    }

    #[test]
    fn a_body_needs_a_mass_and_an_inertia_that_exist() {
        let good = Matrix3::new(0.02, -0.003, 0.0, -0.003, 0.05, 0.0, 0.0, 0.0, 0.06);
        assert!(properties(2.0, good).is_ok());
        for bad in [0.0, -1.0] {
            assert_eq!(properties(bad, good), Err(NavError::Invalid { what: "mass" }));
        }
        assert_eq!(properties(f64::NAN, good), Err(NavError::NonFinite { what: "mass" }));

        let mut lopsided = good;
        lopsided.m12 = 0.003;
        let not_positive = Matrix3::from_diagonal(&[0.02, 0.05, -0.01].into());
        for bad in [lopsided, not_positive, Matrix3::zeros()] {
            assert_eq!(properties(2.0, bad), Err(NavError::Invalid { what: "inertia" }));
        }
        let mut unknown = good;
        unknown.m33 = f64::NAN;
        assert_eq!(properties(2.0, unknown), Err(NavError::NonFinite { what: "inertia" }));
    }

    #[test]
    fn rounding_does_not_make_an_inertia_lopsided() {
        let turn = strapdown::nalgebra::Rotation3::from_euler_angles(0.3, -0.8, 1.7);
        let principal = Matrix3::from_diagonal(&[0.02, 0.05, 0.06].into());
        let turned = turn.matrix() * principal * turn.matrix().transpose();
        assert_ne!(turned, turned.transpose());
        assert!(properties(2.0, turned).is_ok());
    }
}
