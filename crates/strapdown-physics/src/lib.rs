//! Exactly known motion and simulated sensors, for testing inertial navigation.
//!
//! A [`Trajectory`] gives position and attitude on a local tangent plane, with their
//! derivatives, at any time. [`PrescribedMotion`] places it on the Earth and returns the true
//! navigation state and the increments a perfect IMU would report. [`SimulatedSensors`] adds the
//! errors of an IMU and a GNSS receiver ([`ImuErrors`], [`GnssErrors`]) and produces the sensor
//! events that an estimator takes, from a seed.
//!
//! [`SensorSuite`] is for a vehicle that a simulator flies. It has the same IMU and receiver, and a
//! barometer, a magnetometer, an airspeed sensor, a range finder, odometry and a pose tracker ([`SensorErrors`]). They
//! measure the [`Truth`] that the simulator gives them, and all but the IMU can report late.
//!
//! [`FlightDynamics`] simulates a vehicle that moves by the forces and torques on it, with gravity, air and
//! wind from an [`Environment`]. The vehicle is an [`Airframe`]: it says how heavy it is and what acts on it,
//! under the [`Conditions`] around it. The ground and the water are somewhere on the Earth, or they are those of a room,
//! a hall or a pool that is [nowhere on it](Earth::local).
//! [`BodyState`] and [`AirRelative`] are the true state that comes out. Three of the airframes here fly: the
//! [`Multirotor`], the [`Aerosonde`], a small fixed-wing aircraft, and the [`QuadPlane`], which has the rotors of the one
//! and the wing of the other. All can stand on flat [`Ground`], land on it
//! and slide over it. A [`Launcher`] brings the aircraft up to flying speed.
//!
//! A [`Simulator`] is such a vehicle with a [`SensorSuite`] on board. It is a [`Plant`](strapdown::Plant): it gives
//! sensor events and takes commands, so an autopilot can fly it. As a [`SimulatedPlant`], it also says where the vehicle
//! truly is.
//!
//! A [`Car`] is an [`Airframe`] too. It steers its front wheels, and its tyres slide if they are asked for more than their
//! grip.
//!
//! A [`Boat`] is one more. It floats on [`Water`], which can flow and have [`Waves`], and steers with its two propellers.
//!
//! A [`DifferentialRover`] is a robot on flat ground that steers with its two driven wheels. It is a [`Plant`](strapdown::Plant)
//! with the same sensors, but it moves as its wheels roll, without forces. The wheels can slip, and have encoders that count.
//!
//! Several vehicles can be in one run. Each has a [`VehicleId`], which its [`Seed`] holds, so that no two of them draw
//! the same random numbers.
//!
//! # Examples
//!
//! ```
//! use strapdown::uom::si::f64::{Angle, Length};
//! use strapdown::uom::si::{angle, length};
//! use strapdown::{Geodetic, LatitudeLongitude, Micros, Motion, mechanize};
//! use strapdown_physics::{PrescribedMotion, Weave};
//!
//! let start = Geodetic::new(
//!     LatitudeLongitude {
//!         latitude: Angle::new::<angle::degree>(45.0),
//!         longitude: Angle::new::<angle::degree>(10.0),
//!     },
//!     Length::new::<length::meter>(100.0),
//! )?;
//! let flight = PrescribedMotion::new(start, Weave::default());
//! let step = Micros(10_000);
//! let sample = flight.increment(Micros(0), step);
//! let state = mechanize(&flight.truth(Micros(0)), &Motion::corrected(None, &sample));
//! let error = state.position - flight.truth(step).position;
//! assert!(error.norm().get::<length::meter>() < 1e-3);
//! # Ok::<(), strapdown::NavError>(())
//! ```

#![no_std]

#[cfg(test)]
extern crate std;

pub mod boat;
pub mod body;
pub mod car;
pub mod dynamics;
pub mod environment;
pub mod fixed_wing;
pub mod ground;
pub mod gusts;
pub mod launcher;
mod limits;
pub mod multirotor;
pub mod plant;
pub mod quad_plane;
mod resting;
pub mod rover;
pub mod seed;
pub mod sensors;
pub mod trajectory;
pub mod water;

pub use boat::{Boat, BoatActuators, Buoyancy, Hulls, Propellers};
pub use body::{AirRelative, BodyState, Conditions, GroundRelative, WaterRelative};
pub use car::{Car, CarActuators, Tyres};
pub use dynamics::{Airframe, FlightDynamics, Loads, MassProperties};
pub use environment::{Earth, Environment, StartPlace, Wind};
pub use fixed_wing::{Aerosonde, FixedWingActuators};
pub use ground::{Contact, ContactPoint, Ground, Incline, Touchdown};
pub use gusts::{GustConditions, Gusts};
pub use launcher::Launcher;
pub use multirotor::{Feet, Multirotor, Rotors};
pub use plant::{SimulatedPlant, Simulator, SimulatorConfig};
pub use quad_plane::{QuadPlane, QuadPlaneActuators};
pub use rover::{DifferentialRover, RoverConfig, RoverEncoders, WheelSlip};
pub use seed::{Seed, VehicleId};
pub use sensors::{
    AddedGnssErrors, AirspeedErrors, AllanTerm, BaroErrors, GnssErrors, GnssGaps, GnssLastingErrors, GnssSky,
    GnssSystems, ImuAllanDeviation, ImuErrors, ImuFilterNoise, ImuGrade, ImuModel, MagErrors, OdometryErrors,
    PoseErrors, RangeErrors, ReadingErrors, SensorErrors, SensorSuite, SimulatedSensors, Street, Truth,
};
pub use trajectory::{LocalMotion, PrescribedMotion, RollPitchHeadingRate, Stationary, StopAndGo, Trajectory, Weave};
pub use water::{Water, Waves};

/// The README, so that its examples are compiled with the documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
