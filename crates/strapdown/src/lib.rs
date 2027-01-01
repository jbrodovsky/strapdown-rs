//! Inertial navigation in the Earth-centred, Earth-fixed frame.
//!
//! It has time ([`Micros`]), vectors that carry
//! their frame and what they measure in the type ([`Vec3`], [`quantity`](mod@quantity)), covariances that
//! do the same ([`Covariance`]), rotations that carry their frames ([`Rot`]), attitudes from roll, pitch
//! and heading ([`RollPitchHeading`]), the WGS84 Earth model ([`Geodetic`], [`gravity`]), the standard
//! atmosphere ([`standard_atmosphere`], [`pressure_height`]), the local tangent plane
//! ([`TangentPlane`]), IMU increments with their coning and sculling corrections ([`ImuIncrement`],
//! [`Motion`]), the navigation state and its mechanization ([`NavState`], [`mechanize`]), the noise of
//! inertial sensors and the random walks of biases ([`noise`]), the process model that lets an `estimate`
//! filter propagate that state ([`InsNoise`]), GNSS fixes with their measurement models
//! ([`GnssFix`], [`PositionModel`], [`GroundPositionModel`], [`VelocityModel`], [`GroundVelocityModel`]), the measurement models of a
//! barometer ([`BaroModel`]), a magnetometer ([`MagModel`]) and those of the way
//! through the air ([`AirspeedModel`], [`SideslipModel`]), time-stamped sensor events
//! ([`SensorEvent`]), the sources that they come from ([`SensorSource`]) and those that can be flown
//! ([`Plant`]), the starting state ([`StartState`]), a detector of vehicles that stand still ([`Standstill`]), the
//! alignment that finds the starting state of one ([`Alignment`]), an inertial navigation system that runs any
//! Gaussian filter from `estimate` on those events ([`Ins`]), also with measurements that this library doesn't know ([`CustomMeasurement`]), one such system for each IMU of a vehicle ([`RedundantIns`]) or for each aiding sensor ([`FederatedIns`]), a judge of what in its solution can be trusted
//! ([`NavHealth`]) and the error type ([`NavError`]).
//!
//! For a vehicle on flat ground, a [`PlanarNavigator`] does without an IMU. It goes by whatever shows how the vehicle
//! moves: wheel encoders, visual odometry, an IMU, motion capture, or several of them.
//!
//! For a vehicle that flies or dives in a room or on a map without a place on the Earth, a [`LocalNavigator`] goes by an IMU and
//! by motion capture, tags, a lidar, a range finder or a barometer.
//!
//! [`layout`] says which states each of these estimates, and which of them each measurement shows.
//!
//! [`estimate`], [`nalgebra`] and [`uom`] appear in the public API, so all three are re-exported: use
//! these re-exports to get matching versions.
//!
//! [`uom`] has the units. Import its modules, as in `use strapdown::uom::si::{length, time};`, and write
//! `length::meter` and `time::second`. A unit is a value too, so one that is imported by its own name
//! gets in the way of a variable of that name. [`units`] adds what datasheets use and `uom` doesn't have:
//! degrees per hour, milli-g and micro-g.
//!
//! [`uom`]: https://docs.rs/uom/0.38

#![no_std]

#[cfg(test)]
extern crate std;

// `uom::unit!` calls other macros of `uom` by their bare names, which only `#[macro_use]` brings into scope.
#[macro_use]
pub extern crate uom;

mod airspeed;
pub mod align;
pub mod atmosphere;
pub mod baro;
pub mod cascade;
pub mod covariance;
pub mod earth;
pub mod error;
pub mod estimator;
pub mod events;
pub mod federated;
pub mod filter;
pub mod frames;
pub mod full_state;
pub mod gnss;
pub mod heading_search;
pub mod health;
pub mod imu;
pub mod ins;
pub mod layout;
pub mod local;
pub mod mag;
pub mod noise;
mod odometry;
pub mod outside;
pub mod planar;
pub mod process;
pub mod quantity;
pub mod redundant;
pub mod standstill;
pub mod start;
pub mod state;
mod surroundings;
pub mod time;
pub mod units;

pub use airspeed::{AirspeedModel, SideslipModel};
pub use align::{
    Aligner, Alignment, AlignmentConfig, ExcessNoise, HeadingOrigin, HiddenMovement, Missing, Mount, MovingAlignment,
    MovingAlignmentConfig, NotAligned, PositionOrigin, RedundantAlignment, RedundantStart, SelfAlignment,
    SensorProblem, StatedHeading, StatedPosition, TransferAlignment,
};
pub use atmosphere::{Air, pressure_height, standard_atmosphere};
pub use baro::BaroModel;
pub use cascade::{CascadedIns, KnownSolution, SecondStage, Stage};
pub use covariance::Covariance;
pub use earth::{Geodetic, LatitudeLongitude, earth_rate, gravity};
pub use error::NavError;
pub use estimate;
pub use estimator::{Estimator, MeasurementKind, MeasurementReport, NavSolution, Outcome};
pub use events::{
    AirspeedSample, BaroSample, CustomSample, HeadingFix, ImuId, MagSample, OdometrySample, Plant, PositionFix,
    RangeSample, Reading, SensorEvent, SensorSample, SensorSource, SourceId, SpareImuSample, VelocityFix,
    WaterSpeedSample,
};
pub use federated::{FederatedIns, FederationConfig, HeardBy, Sensor};
pub use filter::InsFilter;
pub use frames::{Body, Ecef, Frame, Ltp, Ned, NorthEastDown, RollPitchHeading, Rot, TangentPlane, Vec3};
pub use gnss::{
    EcefPoint, FixVelocity, GnssFix, GroundPositionModel, GroundVelocityModel, PositionModel, VelocityModel,
};
pub use heading_search::HeadingSearch;
pub use health::{Doubt, HealthLimits, NavHealth, NavQuantity};
pub use imu::{ImuIncrement, Motion};
pub use ins::{
    CustomMeasurement, CustomUpdate, DelayedHorizonIns, Fused, GateConfig, GravityModel, History, Ins, InsConfig,
    LastingGnssError, NoCustom, OnTime, RestModel, RollbackIns, WithDelayedHorizon, WithRollback,
};
pub use layout::{Giver, Observation, Observer, StateBlock, StateLayout, StateRow, StateSet};
pub use local::{LocalConfig, LocalNavigator};
pub use mag::MagModel;
pub use nalgebra;
pub use noise::{AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, MagBiasWalk, WindWalk};
pub use odometry::BodySpeedModel;
pub use outside::{NoiseWithOutside, OutsideBlock, OutsideStates, WithOutside};
pub use planar::{
    DifferentialDrive, EncoderConfig, PlanarConfig, PlanarMagnetometer, PlanarNavigator, PlanarPose, PlanarStart,
    WheelEncoders, WheelNoise, WheelRates, WheelTicks,
};
pub use process::{BlockNoise, GaussMarkov, InsNoise};
pub use quantity::{
    AngularRate, Cross, ForceVector, LinearAcceleration, LinearVelocity, MagneticField, Position, Quantity,
    RotationVector, Scalar, TorqueVector, UnitOf,
};
pub use redundant::{ImuTrouble, RedundancyConfig, RedundantIns};
pub use standstill::{Movement, Standstill};
pub use start::{BiasSigmas, BlockSigmas, CalibrationSigmas, StartBiases, StartSigmas, StartState};
pub use state::{
    ImuCalibration, NavState, NavState9, NavState15, NavState16, NavState19, NavState21, NavState33, NavState37,
    NavState39, blocks, mechanize,
};
pub use time::Micros;

/// The README, so that its examples are compiled with the documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
