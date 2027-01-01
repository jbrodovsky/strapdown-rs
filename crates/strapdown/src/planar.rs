//! Navigation on flat ground, with whatever shows how the vehicle moves.
//!
//! A [`PlanarNavigator`] is for robots, cars and boats, whose ground can be taken for a plane. It estimates where the
//! vehicle is on that plane, where it points, and how fast it moves and turns.
//!
//! # No sensor is special
//!
//! An [`Ins`](crate::Ins) is built around an IMU: that carries the solution on, and everything else corrects it. Here, the
//! solution goes on by itself, because a vehicle keeps moving about as it did. Every sensor corrects that, each with
//! what it measures:
//!
//! | What it measures | Sensors, for example | Event |
//! |---|---|---|
//! | Speed ahead, speed sideways, turn rate, or some of these | wheel encoders, visual odometry, Doppler log | [`Odometry`](crate::SensorSample::Odometry) |
//! | Turn rate and acceleration | IMU | [`Imu`](crate::SensorSample::Imu) |
//! | Position | motion capture, tags of known place, GNSS | [`Position`](crate::SensorSample::Position), [`Gnss`](crate::SensorSample::Gnss) |
//! | Heading | motion capture, tags of known place | [`Heading`](crate::SensorSample::Heading) |
//! | Magnetic field | magnetometer | [`Mag`](crate::SensorSample::Mag), if the config [says so](PlanarMagnetometer) |
//! | Velocity over the ground | GNSS, radar | [`Velocity`](crate::SensorSample::Velocity), [`Gnss`](crate::SensorSample::Gnss) |
//!
//! **Something has to show the motion**: a sensor of the first two rows, or positions and headings that both come often, as
//! motion capture gives them. Any mix works, and each sensor has its own pace. If one of several fails, the others go on.
//! A wheel encoder and a gyroscope are better together than either, because the encoder shows the
//! gyroscope's bias whenever the robot stands still.
//!
//! What a sensor doesn't show, nobody knows. With odometry alone, the position drifts. With an IMU alone, the
//! speed drifts too, and the position is soon lost: that needs fixes several times a second.
//!
//! # Time
//!
//! The filter goes on to the time of each event. [`Estimator::advance`] moves the solution on from there to the
//! present, for a control loop that runs at its own pace. That stops once no sensor has shown the motion for
//! [`longest_silence`](PlanarConfig::longest_silence).
//!
//! **Fixes count as motion while they come often.** One fix says where the vehicle is, and only several say how it moves.
//! So positions and headings count once both have come for half of `longest_silence`, without a gap as long as that. A tag
//! that is seen every other second doesn't count, and neither do positions without headings, or fixes that are rejected.
//! The time between two fixes and the time that one is on its way have to be less than `longest_silence` together.
//!
//! **Events may come late.** A camera needs a while to find a tag. A position or a heading that is up to half a second
//! old is compared with where the vehicle was then: the navigator remembers how it has moved since. In the same way, odometry
//! and velocities are compared with how fast it was then. So visual odometry may take its time beside an IMU. Only a late
//! IMU reading counts for the present, with more uncertainty. What is older is reported as
//! [unused](crate::Outcome::Unused). An event costs the same whenever it comes.
//!
//! # Wrong fixes
//!
//! A position, a heading or a velocity over the ground that doesn't fit is rejected by a [gate](crate::GateConfig).
//! **Unlike in an [`Ins`](crate::Ins), every such fix has the ways back that only GNSS has there**: when the wheels have
//! slipped, or somebody has carried the robot to another place, it is the navigator that is wrong, and motion capture may
//! be all that there is to say so. With each rejection, the navigator becomes less sure of where the vehicle is and where
//! it points, but no less of how fast it moves. So a source that is wrong for five fixes in a row is believed. Whoever
//! has several sources should decide which goes first. Odometry and IMU readings pass no gate.
//!
//! **Magnetometers have no such way back.** Steel nearby lasts for more than five samples, so a sample that doesn't fit is only
//! rejected. Whoever turns the robot by hand while nothing else shows it has to start the navigator anew.
//!
//! # Lasting errors of GNSS
//!
//! What the ionosphere and reflected signals do to a position stays the same for minutes. A filter that takes it for noise
//! averages fix after fix, and soon believes to know the position to centimetres. With a
//! [`gnss_error`](PlanarConfig::gnss_error), the navigator estimates that error beside the position, and so says how uncertain
//! the position truly is. Fixes alone can't tell the two apart. Other sources of positions can, and then the position
//! is as good as they are.
//!
//! # What it takes for granted
//!
//! - **The ground is flat and level.** On a slope of one degree, an accelerometer reads 0.17 m/s^2 too much. The filter
//!   takes that for the bias of the accelerometer, which only changes slowly. Odometry isn't troubled by a slope.
//! - **The axes of the IMU are those of the vehicle:** forward, right and down.
//! - **The vehicle is near the origin of its plane.** The plane is straight and the Earth isn't: 10 km away, it is 8 m
//!   above the ground.
//!
//! # Without a place on the Earth
//!
//! A robot in a building needs no latitude. Its [plane](PlanarConfig::plane) can be a [local
//! one](crate::TangentPlane::local), and all works as above, but the numbers of a [`NavSolution`] and of a
//! [`PositionFix`] are then coordinates on the axes of that plane. **A GNSS fix is refused**, because nobody has said
//! where on the Earth the plane is.

mod drive;
mod encoders;
mod magnetometer;
mod models;
mod pose_stream;
mod state;
mod travel;

use estimate::covariance::{Covariance as _, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gate::Gate;
use estimate::gaussian::Ekf;
use nalgebra::{Const, Matrix2, Matrix3, Rotation2, SMatrix, Vector1, Vector2, Vector3};
use uom::si::acceleration::meter_per_second_squared;
use uom::si::angle::{degree, radian};
use uom::si::angular_velocity::{degree_per_second, radian_per_second};
use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Time, Velocity};
use uom::si::length::{centimeter, meter};
use uom::si::time::second;
use uom::si::velocity::meter_per_second;

use crate::error::{check_more_than_zero, check_zero_or_more};
use crate::gnss::is_finite;
use crate::ins::{GateDecision, new_in_each_fix, update_through_gate};
use crate::layout::{ANY, by};
use crate::{
    AccelBiasWalk, AccelNoise, AngularRate, Body, Covariance, Estimator, FixVelocity, GateConfig, GaussMarkov,
    Geodetic, GnssFix, GyroBiasWalk, GyroNoise, HeadingFix, ImuIncrement, LinearVelocity, Ltp, MagSample,
    MeasurementKind, MeasurementReport, Micros, NavError, NavSolution, Observation, Observer, OdometrySample, Outcome,
    Position, PositionFix, RollPitchHeading, Rot, SensorEvent, SensorSample, StateBlock, StateLayout, TangentPlane,
    Vec3, VelocityFix,
};
use models::{FieldModel, NumberModel, Point, PointModel, Shown};
use pose_stream::PoseStream;
use state::{PlanarProcess, PlanarState, StateVector, error_over};
use travel::{Since, Travel};

pub use drive::{DifferentialDrive, WheelNoise, WheelRates};
pub use encoders::{EncoderConfig, WheelEncoders, WheelTicks};
pub use magnetometer::PlanarMagnetometer;

/// Where a vehicle is on its plane, and where it points.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlanarPose {
    /// How far north of the origin.
    pub north: Length,
    /// How far east of the origin.
    pub east: Length,
    /// Where the forward axis points, from north towards east.
    pub heading: Angle,
}

/// What is known of a vehicle before its first event. It stands still.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarStart {
    /// The time of the start.
    pub time: Micros,
    /// Where it is.
    pub pose: PlanarPose,
    /// The standard deviation of the position along each axis. Make it large if the first fix will say where the vehicle
    /// is.
    pub position_sigma: Length,
    /// The standard deviation of the heading.
    pub heading_sigma: Angle,
}

/// The settings of a [`PlanarNavigator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarConfig {
    /// The ground. Its origin should be at the height of the floor. Without GNSS, it can be a
    /// [local plane](TangentPlane::local), which is nowhere on the Earth.
    pub plane: TangentPlane,
    /// How hard the vehicle speeds up and brakes, as a standard deviation. Too small a number makes the solution lag
    /// behind, and too large a one makes it noisy.
    pub acceleration: Acceleration,
    /// How long the vehicle typically goes on speeding up or braking.
    pub acceleration_time: Time,
    /// By how much the turn rate typically changes within one second.
    pub turn_rate_change: AngularVelocity,
    /// How far the position is typically off after one metre because of what the sensors don't show, such as a wheel
    /// that slips or is a little smaller than stated. It grows with the root of the distance.
    pub position_drift: Length,
    /// The same for the heading.
    pub heading_drift: Angle,
    /// The noise of the accelerometer, with that of the bumps in the ground.
    pub accel_noise: AccelNoise,
    /// The noise of the gyroscope.
    pub gyro_noise: GyroNoise,
    /// The random walk of the accelerometer's bias.
    pub accel_bias_walk: AccelBiasWalk,
    /// The random walk of the gyroscope's bias.
    pub gyro_bias_walk: GyroBiasWalk,
    /// The standard deviation of the accelerometer's bias at the start, with what a slope adds to it.
    pub accel_bias: Acceleration,
    /// The standard deviation of the gyroscope's bias at the start.
    pub gyro_bias: AngularVelocity,
    /// From the point that the state describes to the GNSS antenna. The part along the down axis doesn't matter.
    pub gnss_lever_arm: Vec3<Body, Position>,
    /// How far the GNSS receiver is off for longer than one fix, along north and along east, or `None` if each fix is off by
    /// another amount. See [lasting errors](self#lasting-errors-of-gnss).
    ///
    /// A receiver states all of its error, so this has to be less than what it states. A receiver that changes between metres
    /// and centimetres, as with RTK, has no one deviation that is right.
    pub gnss_error: Option<GaussMarkov<Length>>,
    /// What the navigator needs to know to go by a magnetometer, or `None` to use none.
    pub magnetometer: Option<PlanarMagnetometer>,
    /// Which fixes are rejected as outliers, or `None` to fuse every one.
    pub gate: Option<GateConfig>,
    /// For how long the solution goes on when nothing shows the motion. Positions and headings that are further apart than
    /// this don't count as [motion](self#time).
    pub longest_silence: Micros,
}

impl PlanarConfig {
    /// Settings for a small robot indoors, with a cheap IMU if it has one, on this `plane`.
    pub fn new(plane: TangentPlane) -> Self {
        Self {
            plane,
            acceleration: Acceleration::new::<meter_per_second_squared>(1.0),
            acceleration_time: Time::new::<second>(0.3),
            turn_rate_change: AngularVelocity::new::<radian_per_second>(3.0),
            position_drift: Length::new::<centimeter>(2.0),
            heading_drift: Angle::new::<degree>(0.3),
            accel_noise: AccelNoise::per_root_hertz::<meter_per_second_squared>(0.02),
            gyro_noise: GyroNoise::per_root_hertz::<degree_per_second>(0.02),
            accel_bias_walk: AccelBiasWalk::per_root_second::<meter_per_second_squared>(1e-3),
            gyro_bias_walk: GyroBiasWalk::per_root_second::<degree_per_second>(1e-3),
            accel_bias: Acceleration::new::<meter_per_second_squared>(0.3),
            gyro_bias: AngularVelocity::new::<degree_per_second>(1.0),
            gnss_lever_arm: Vec3::zeros(),
            gnss_error: None,
            magnetometer: None,
            gate: Some(GateConfig::default()),
            longest_silence: Micros(250_000),
        }
    }

    /// The measurements that a [`PlanarNavigator`] with these settings can fuse, each with the states that it shows.
    pub fn observations(&self) -> impl Iterator<Item = Observation> + use<> {
        use StateBlock::{AccelBias, GnssError, GyroBias, Heading, MagBias, Position, SpeedChange, TurnRate, Velocity};
        let layout = PlanarNavigator::layout();
        let blocks = |blocks: &[StateBlock]| layout.select_blocks(blocks);
        let is_beside = self.gnss_lever_arm.si().xy() != Vector2::zeros();
        let gnss_position: &[_] = match (is_beside, self.gnss_error.is_some()) {
            (true, true) => &[Position, Heading, GnssError],
            (true, false) => &[Position, Heading],
            (false, true) => &[Position, GnssError],
            (false, false) => &[Position],
        };
        let gnss_velocity: &[_] = if is_beside {
            &[Velocity, Heading, TurnRate]
        } else {
            &[Velocity, Heading]
        };
        let on_earth = |observation| (!self.plane.is_local()).then_some(observation);
        [
            Some(Observation {
                observer: Observer::Gyroscope,
                states: blocks(&[TurnRate, GyroBias]),
            }),
            Some(Observation {
                observer: Observer::Accelerometer,
                states: blocks(&[Velocity, TurnRate, SpeedChange, AccelBias]),
            }),
            Some(by(MeasurementKind::Odometry(ANY), blocks(&[Velocity, TurnRate]))),
            Some(by(MeasurementKind::Position(ANY), blocks(&[Position]))),
            Some(by(MeasurementKind::Velocity(ANY), blocks(&[Velocity, Heading]))),
            Some(by(MeasurementKind::Heading(ANY), blocks(&[Heading]))),
            (self.magnetometer.and_then(|sensor| sensor.along_ground()))
                .map(|_| by(MeasurementKind::MagHeading, blocks(&[Heading, MagBias]))),
            on_earth(by(MeasurementKind::GnssPosition, blocks(gnss_position))),
            on_earth(by(MeasurementKind::GnssVelocity, blocks(gnss_velocity))),
        ]
        .into_iter()
        .flatten()
    }

    fn check(&self) -> Result<(), NavError> {
        for (number, what) in [
            (self.acceleration.value, "acceleration"),
            (self.acceleration_time.value, "acceleration time"),
            (self.turn_rate_change.value, "turn rate change"),
            (self.accel_noise.si(), "accelerometer noise"),
            (self.gyro_noise.si(), "gyroscope noise"),
            (self.accel_bias.value, "accelerometer bias"),
            (self.gyro_bias.value, "gyroscope bias"),
        ] {
            check_more_than_zero(number, what)?;
        }
        for (number, what) in [
            (self.position_drift.value, "position drift"),
            (self.heading_drift.value, "heading drift"),
            (self.accel_bias_walk.si(), "accelerometer bias walk"),
            (self.gyro_bias_walk.si(), "gyroscope bias walk"),
        ] {
            check_zero_or_more(number, what)?;
        }
        if !is_finite(self.gnss_lever_arm.si()) {
            return Err(NavError::NonFinite { what: "gnss lever arm" });
        }
        if let Some(error) = &self.gnss_error {
            check_more_than_zero(error.deviation.value, "lasting GNSS error")?;
            check_more_than_zero(error.time_constant.value, "time constant of the lasting GNSS error")?;
        }
        (self.magnetometer.as_ref()).map_or(Ok(()), PlanarMagnetometer::check)?;
        self.gate.as_ref().map_or(Ok(()), GateConfig::check)
    }

    fn process(&self) -> PlanarProcess {
        PlanarProcess {
            acceleration: self.acceleration.get::<meter_per_second_squared>(),
            change_time: self.acceleration_time.get::<second>(),
            turn: self.turn_rate_change.get::<radian_per_second>(),
            drift: self.position_drift.get::<meter>(),
            heading_drift: self.heading_drift.get::<radian>(),
            gyro_bias: self.gyro_bias_walk.si(),
            accel_bias: self.accel_bias_walk.si(),
            gnss_error: self.gnss_error,
            mag_bias: self.magnetometer.map_or(0.0, |sensor| sensor.bias_walk.si()),
        }
    }

    /// The standard deviation of every state at the start.
    fn start_deviations(&self, start: &PlanarStart) -> PlanarState {
        let position = start.position_sigma.get::<meter>();
        let accel_bias = self.accel_bias.get::<meter_per_second_squared>();
        let mag_bias = self.magnetometer.map_or(UNUSED_MAG_BIAS, |sensor| sensor.bias.value);
        let gnss_error = (self.gnss_error).map_or(UNUSED_GNSS_ERROR, |error| error.deviation.get::<meter>());
        PlanarState {
            north: position,
            east: position,
            heading: start.heading_sigma.get::<radian>(),
            forward: REST_SPEED,
            right: REST_SPEED,
            turn_rate: REST_TURN_RATE,
            forward_change: self.acceleration.get::<meter_per_second_squared>(),
            right_change: self.acceleration.get::<meter_per_second_squared>(),
            gyro_bias: self.gyro_bias.get::<radian_per_second>(),
            forward_bias: accel_bias,
            right_bias: accel_bias,
            forward_mag_bias: mag_bias,
            right_mag_bias: mag_bias,
            gnss_north: gnss_error,
            gnss_east: gnss_error,
        }
    }
}

/// The standard deviations of the speed and the turn rate of a vehicle that is said to stand still, in m/s and rad/s.
const REST_SPEED: f64 = 0.05;
const REST_TURN_RATE: f64 = 0.05;
/// The standard deviation of the bias of a magnetometer that isn't used, in teslas. It stays what it is and tells nothing.
const UNUSED_MAG_BIAS: f64 = 1e-6;
/// The same for the lasting error of a GNSS receiver that has none, in metres.
const UNUSED_GNSS_ERROR: f64 = 1.0;

/// The gates of the fixes, each kind for itself.
#[derive(Clone, Debug)]
struct Gates {
    position: Gate<f64, Const<2>>,
    velocity: Gate<f64, Const<2>>,
    heading: Gate<f64, Const<1>>,
    /// This one only rejects.
    field: Gate<f64, Const<2>>,
}

impl Gates {
    /// The gates only judge and count. [`PlanarNavigator::loosen`] is what makes the filter less sure.
    fn new(config: &GateConfig) -> Result<Self, NavError> {
        let config = GateConfig {
            inflation: 1.0,
            ..*config
        };
        let only_reject = GateConfig {
            forced_after: None,
            ..config
        };
        Ok(Self {
            position: config.gate()?,
            velocity: config.gate()?,
            heading: config.gate()?,
            field: only_reject.gate()?,
        })
    }
}

/// Navigates a vehicle on flat ground with whatever shows how it moves. The [module](self) says how.
///
/// It is an [`Estimator`], so whatever goes by a [`NavSolution`] works with it: an autopilot, a log. There, the vehicle
/// is level and on the plane. [`pose`](Self::pose) has the same as north, east and heading on the plane.
///
/// # Examples
///
/// A robot whose wheel encoders say that it drives at 0.5 m/s, for a second. Then a camera on the ceiling sees it 2 cm
/// further ahead than that:
///
/// ```
/// use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Velocity};
/// use strapdown::uom::si::{angle, angular_velocity, length, velocity};
/// use strapdown::{
///     Covariance, DifferentialDrive, Estimator, Micros, PlanarConfig, PlanarNavigator, PlanarPose, PlanarStart,
///     PositionFix, SensorEvent, SensorSample, SourceId, TangentPlane, Vec3, WheelNoise,
/// };
///
/// let metres = Length::new::<length::meter>;
/// // A room, wherever on the Earth it is.
/// let plane = TangentPlane::local();
/// let start = PlanarStart {
///     time: Micros(0),
///     pose: PlanarPose::default(),
///     position_sigma: metres(0.05),
///     heading_sigma: Angle::new::<angle::degree>(2.0),
/// };
/// let mut navigator = PlanarNavigator::new(PlanarConfig::new(plane), start)?;
///
/// let drive = DifferentialDrive::new(metres(0.033), metres(0.16))?;
/// let wheels = drive.wheel_rates(Velocity::new::<velocity::meter_per_second>(0.5), AngularVelocity::default());
/// let noise = WheelNoise {
///     rate: AngularVelocity::new::<angular_velocity::radian_per_second>(0.3),
///     sideways: Velocity::new::<velocity::meter_per_second>(0.01),
/// };
/// for step in 1..=50 {
///     let now = Micros(step * 20_000);
///     let sample = SensorSample::Odometry(drive.odometry(SourceId(1), wheels, noise));
///     navigator.handle(&SensorEvent { measured_at: now, available_at: now, sample }, &mut |_| {})?;
/// }
/// let before = navigator.pose().north;
///
/// // The picture is from 60 ms ago, when the robot was 3 cm further back.
/// let (now, taken) = (Micros(1_000_000), Micros(940_000));
/// let seen = before + metres(0.02) - metres(0.03);
/// let fix = PositionFix {
///     source: SourceId(2),
///     position: plane.to_ecef(&Vec3::north_east_down::<length::meter>(seen.get::<length::meter>(), 0.0, 0.0)),
///     covariance: Covariance::from_standard_deviations::<length::meter>([0.005; 3]),
///     lever_arm: Vec3::zeros(),
///     is_reference: false,
/// };
/// let event = SensorEvent { measured_at: taken, available_at: now, sample: SensorSample::Position(fix) };
/// navigator.handle(&event, &mut |_| {})?;
/// let moved = (navigator.pose().north - before).get::<length::centimeter>();
/// assert!((1.8..2.0).contains(&moved), "{moved}");
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Debug)]
pub struct PlanarNavigator {
    config: PlanarConfig,
    process: PlanarProcess,
    filter: Ekf<StateVector>,
    gates: Option<Gates>,
    travel: Travel,
    /// What the filter's belief is for.
    filter_time: Micros,
    /// What the solution is for: the same or later.
    time: Micros,
    /// The time of the newest odometry or IMU reading, or that of the start.
    motion_at: Micros,
    /// The fixes, which show the motion too if they come often.
    poses: PoseStream,
}

impl PlanarNavigator {
    /// Which states its filter has, in their order.
    pub const fn layout() -> StateLayout {
        StateLayout::on_a_plane()
    }

    /// A navigator for a vehicle that stands still at `start`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a number of `config` or `start` can't be used. The
    /// deviations have to be more than zero.
    pub fn new(config: PlanarConfig, start: PlanarStart) -> Result<Self, NavError> {
        config.check()?;
        check_more_than_zero(start.position_sigma.value, "start position sigma")?;
        check_more_than_zero(start.heading_sigma.value, "start heading sigma")?;
        let mean = PlanarState {
            north: start.pose.north.get::<meter>(),
            east: start.pose.east.get::<meter>(),
            heading: start.pose.heading.get::<radian>(),
            ..PlanarState::default()
        };
        let deviations = config.start_deviations(&start).to_vector();
        let covariance = SMatrix::from_diagonal(&deviations.component_mul(&deviations));
        Ok(Self {
            process: config.process(),
            filter: Ekf::new(mean.to_vector(), Dense::new(covariance)?)?,
            gates: config.gate.as_ref().map(Gates::new).transpose()?,
            travel: Travel::new(start.time),
            filter_time: start.time,
            time: start.time,
            motion_at: start.time,
            poses: PoseStream::new(config.longest_silence),
            config,
        })
    }

    /// Where the vehicle is on the plane at the time of the [`solution`](Estimator::solution).
    pub fn pose(&self) -> PlanarPose {
        let state = self.present();
        PlanarPose {
            north: Length::new::<meter>(state.north),
            east: Length::new::<meter>(state.east),
            heading: wrapped(state.heading),
        }
    }

    /// The filter's mean.
    fn mean(&self) -> PlanarState {
        PlanarState::from_vector(self.filter.belief().mean())
    }

    /// The mean at the time of the solution.
    fn present(&self) -> PlanarState {
        let ahead = self.time.since(self.filter_time).unwrap_or_default();
        self.mean().after(ahead.as_seconds(), self.process.change_time)
    }

    /// The newest time at which something has shown the motion.
    fn motion_shown_at(&self) -> Micros {
        self.poses
            .motion_at()
            .map_or(self.motion_at, |time| time.max(self.motion_at))
    }

    /// The filter goes on to `time`, unless it is there already.
    fn predict(&mut self, time: Micros) -> Result<(), NavError> {
        let Some(step) = time.since(self.filter_time).filter(|step| *step > Micros(0)) else {
            return Ok(());
        };
        let before = self.mean();
        self.filter.predict(&self.process, &step.as_seconds())?;
        self.travel.go_on(time, &before, &self.mean());
        self.filter_time = time;
        self.time = self.time.max(time);
        Ok(())
    }

    /// Makes the filter less sure of what a rejected fix would have changed, as the
    /// [inflation](GateConfig::inflation) of the gate says.
    ///
    /// Only the variances of these states grow, and not their correlations with the others. If those grew too, a robot
    /// that was carried a few metres would seem to have turned or sped up.
    fn loosen(&mut self, decision: &GateDecision, states: &[usize]) -> Result<(), NavError> {
        let inflation = self.config.gate.map_or(1.0, |gate| gate.inflation);
        if decision.outcome != Outcome::Rejected || inflation <= 1.0 {
            return Ok(());
        }
        let belief = self.filter.belief();
        let mut covariance = belief.covariance().dense();
        for state in states {
            if let Some(variance) = covariance.get_mut((*state, *state)) {
                *variance *= inflation;
            }
        }
        self.filter = Ekf::new(*belief.mean(), Dense::new(covariance)?)?;
        Ok(())
    }

    /// How late something is that was measured then, in seconds.
    fn lateness(&self, measured_at: Micros) -> f64 {
        self.filter_time.since(measured_at).unwrap_or_default().as_seconds()
    }

    /// Updates the filter with a number that passes no gate, and gives its normalised innovation squared.
    fn fuse(&mut self, shown: Shown, value: f64, variance: f64) -> Result<f64, NavError> {
        let report = self
            .filter
            .update(&NumberModel { shown, variance }, &Vector1::new(value))?;
        Ok(report.nis())
    }

    /// Fuses each reading, with what has changed `since` added to it. They are independent, so the sum of their NIS is
    /// that of the whole sample.
    fn fuse_odometry(
        &mut self,
        sample: &OdometrySample,
        since: &Since,
        late_by: f64,
    ) -> Result<GateDecision, NavError> {
        let speed = |reading: crate::Reading<Velocity>| {
            let sigma = reading.sigma.get::<meter_per_second>();
            (reading.value.get::<meter_per_second>(), sigma * sigma)
        };
        let turn = |reading: crate::Reading<AngularVelocity>| {
            let sigma = reading.sigma.get::<radian_per_second>();
            (reading.value.get::<radian_per_second>(), sigma * sigma)
        };
        let (changes, unsure) = (since.rates, self.change_variances(late_by));
        let readings = [
            (Shown::Forward, sample.forward.map(speed), changes.x, unsure.x),
            (Shown::Right, sample.right.map(speed), changes.y, unsure.y),
            (Shown::TurnRate, sample.turn_rate.map(turn), changes.z, unsure.z),
        ];
        let mut nis = 0.0;
        for (shown, reading, change, unsure) in readings {
            if let Some((value, variance)) = reading {
                nis += self.fuse(shown, value + change, variance + unsure)?;
            }
        }
        Ok(GateDecision {
            outcome: Outcome::Accepted,
            nis,
        })
    }

    /// By how much the speed and the turn rate may have changed since a reading that is this late: their variances.
    fn change_within(&self, late_by: f64) -> (f64, f64) {
        let speed = self.process.acceleration * late_by;
        (speed * speed, self.process.turn * self.process.turn * late_by)
    }

    /// How uncertain it is by how much the rates have changed since a reading that is this late, as variances. That is no
    /// more than how uncertain the rates themselves are: an IMU, for example, shows how they change.
    fn change_variances(&self, late_by: f64) -> Vector3<f64> {
        let (speed, turn) = self.change_within(late_by);
        let covariance = self.filter.belief().covariance().dense();
        let rates = covariance.fixed_view::<3, 3>(FORWARD, FORWARD).diagonal();
        Vector3::new(speed, speed, turn).inf(&rates)
    }

    /// Fuses a reading of the motion with `fuse`. If it is on time, what it changes is how the vehicle has moved, and
    /// not only a correction of the estimate.
    fn learn_motion<T>(
        &mut self,
        measured_at: Micros,
        fuse: impl FnOnce(&mut Self) -> Result<T, NavError>,
    ) -> Result<T, NavError> {
        let before = self.mean().rates();
        let fused = fuse(self);
        if measured_at == self.filter_time {
            self.travel.show_change(self.mean().rates() - before);
        }
        fused
    }

    fn handle_imu(&mut self, end: Micros, sample: &ImuIncrement) -> Result<(), NavError> {
        sample.check()?;
        if self.is_too_late(end) {
            return Ok(());
        }
        self.predict(end)?;
        self.motion_at = self.motion_at.max(end);
        self.learn_motion(end, |navigator| navigator.fuse_imu(end, sample))
    }

    fn fuse_imu(&mut self, end: Micros, sample: &ImuIncrement) -> Result<(), NavError> {
        let seconds = sample.interval.as_seconds();
        let turn = sample.angle.si().z / seconds;
        let force = sample.velocity.si() / seconds;
        let (gyro, accel) = (self.config.gyro_noise.si(), self.config.accel_noise.si());
        let late_by = self.lateness(end);
        let (_, turn_variance) = self.change_within(late_by);
        // The acceleration can be another one altogether after a while.
        let change = self.process.acceleration * (late_by / self.process.change_time).min(1.0);
        let force_variance = accel * accel / seconds + change * change;
        self.fuse(Shown::Gyro, turn, gyro * gyro / seconds + turn_variance)?;
        self.fuse(Shown::ForwardForce, force.x, force_variance)?;
        self.fuse(Shown::RightForce, force.y, force_variance)?;
        Ok(())
    }

    fn is_too_late(&self, measured_at: Micros) -> bool {
        self.filter_time
            .since(measured_at)
            .is_some_and(|late| late > travel::LATEST)
    }

    /// A model of where a point of the vehicle was `since` ago. In the axes that the vehicle has now, it was somewhere
    /// else then, so it is a point beside the vehicle that a fix of the present would show.
    fn position_model(
        &self,
        shown: Point,
        since: &Since,
        lever_arm: Vec3<Body, Position>,
        covariance: Matrix2<f64>,
        late_by: f64,
    ) -> PointModel {
        let arm = Rotation2::new(-since.turn) * lever_arm.si().xy();
        PointModel {
            shown,
            lever_arm: since.place + arm,
            covariance: covariance + Matrix2::identity() * self.way_variance(late_by),
        }
    }

    /// How uncertain it is, along each axis, how far the vehicle has come within this time.
    fn way_variance(&self, late_by: f64) -> f64 {
        let covariance = self.filter.belief().covariance().dense();
        let speeds = covariance.fixed_view::<2, 2>(FORWARD, FORWARD).trace();
        speeds * late_by * late_by
    }

    /// How uncertain it is how far the vehicle has turned within this time.
    fn turn_variance(&self, late_by: f64) -> f64 {
        let covariance = self.filter.belief().covariance().dense();
        covariance.fixed_view::<1, 1>(TURN_RATE, TURN_RATE).trace() * late_by * late_by
    }

    /// Fuses a position that is `shown` as a [`Point::Position`] or a [`Point::GnssPosition`].
    fn fuse_position(
        &mut self,
        shown: Point,
        position: Vec3<crate::Ecef, Position>,
        covariance: Matrix2<f64>,
        lever_arm: Vec3<Body, Position>,
        measured_at: Micros,
    ) -> Result<Option<GateDecision>, NavError> {
        let Some(since) = self.travel.since(measured_at) else {
            return Ok(None);
        };
        let model = self.position_model(shown, &since, lever_arm, covariance, self.lateness(measured_at));
        let measured = self.config.plane.to_local(&position).si().xy();
        let gate = self.gates.as_mut().map(|gates| &mut gates.position);
        let decision = update_through_gate(&mut self.filter, gate, &model, &measured)?;
        // Whoever carried the vehicle away has turned it too.
        self.loosen(&decision, &[NORTH, EAST, HEADING])?;
        if decision.outcome == Outcome::Accepted {
            self.poses.hear_position(measured_at);
        }
        Ok(Some(decision))
    }

    /// Fuses a velocity along north and east. If it is late, what has changed since is added: how the vehicle has
    /// turned, and how fast it moves and turns.
    fn fuse_velocity(
        &mut self,
        velocity: Vector2<f64>,
        covariance: Matrix2<f64>,
        lever_arm: Vec3<Body, Position>,
        measured_at: Micros,
    ) -> Result<Option<GateDecision>, NavError> {
        let Some(since) = self.travel.since(measured_at) else {
            return Ok(None);
        };
        let turned = Rotation2::new(since.turn);
        let arm = lever_arm.si().xy();
        // How a turn moves the point, along the axes of the vehicle.
        let sideways = Vector2::new(-arm.y, arm.x);
        let gained = since.rates.xy() + sideways * since.rates.z;
        let unsure = self.change_variances(self.lateness(measured_at));
        let gained_covariance = Matrix2::from_diagonal(&unsure.xy()) + sideways * sideways.transpose() * unsure.z;
        let heading = self.mean().to_plane();
        let model = PointModel {
            shown: Point::Velocity,
            lever_arm: arm,
            covariance: turned.matrix() * covariance * turned.matrix().transpose()
                + heading.matrix() * gained_covariance * heading.matrix().transpose(),
        };
        let gate = self.gates.as_mut().map(|gates| &mut gates.velocity);
        let measured = turned * velocity + heading * gained;
        let decision = update_through_gate(&mut self.filter, gate, &model, &measured)?;
        self.loosen(&decision, &[HEADING, FORWARD, RIGHT])?;
        Ok(Some(decision))
    }

    fn fuse_heading(&mut self, fix: &HeadingFix, measured_at: Micros) -> Result<Option<GateDecision>, NavError> {
        let Some(since) = self.travel.since(measured_at) else {
            return Ok(None);
        };
        let sigma = fix.sigma.get::<radian>();
        let model = NumberModel {
            shown: Shown::Heading,
            variance: sigma * sigma + self.turn_variance(self.lateness(measured_at)),
        };
        // The filter's heading counts whole turns, and the fix doesn't. So take the nearest that means the same.
        let heading = self.mean().heading;
        let innovation = wrapped(fix.heading.get::<radian>() + since.turn - heading);
        let measured = Vector1::new(heading + innovation.get::<radian>());
        let gate = self.gates.as_mut().map(|gates| &mut gates.heading);
        let decision = update_through_gate(&mut self.filter, gate, &model, &measured)?;
        self.loosen(&decision, &[HEADING])?;
        if decision.outcome == Outcome::Accepted {
            self.poses.hear_heading(measured_at);
        }
        Ok(Some(decision))
    }

    fn handle_odometry(
        &mut self,
        measured_at: Micros,
        sample: &OdometrySample,
    ) -> Result<Option<GateDecision>, NavError> {
        sample.check()?;
        self.predict(measured_at)?;
        let Some(since) = self.travel.since(measured_at) else {
            return Ok(None);
        };
        self.motion_at = self.motion_at.max(measured_at);
        let late_by = self.lateness(measured_at);
        self.learn_motion(measured_at, |navigator| {
            navigator.fuse_odometry(sample, &since, late_by)
        })
        .map(Some)
    }

    fn handle_heading(&mut self, measured_at: Micros, fix: &HeadingFix) -> Result<Option<GateDecision>, NavError> {
        fix.check()?;
        self.predict(measured_at)?;
        self.fuse_heading(fix, measured_at)
    }

    /// Fuses the part of the field along the ground. If it is late, it is as if the Earth's field had turned with the vehicle
    /// since.
    fn handle_mag(&mut self, measured_at: Micros, sample: &MagSample) -> Result<Option<GateDecision>, NavError> {
        sample.check()?;
        let Some((sensor, field)) =
            (self.config.magnetometer).and_then(|sensor| Some((sensor, sensor.along_ground()?)))
        else {
            return Ok(None);
        };
        self.predict(measured_at)?;
        let Some(since) = self.travel.since(measured_at) else {
            return Ok(None);
        };
        let turned = field.norm_squared() * self.turn_variance(self.lateness(measured_at));
        let model = FieldModel {
            field: Rotation2::new(since.turn) * field,
            variance: sensor.variance(sample) + turned,
        };
        let gate = self.gates.as_mut().map(|gates| &mut gates.field);
        let decision = update_through_gate(&mut self.filter, gate, &model, &sample.field.si().xy())?;
        if decision.outcome == Outcome::Accepted {
            self.poses.hear_heading(measured_at);
        }
        Ok(Some(decision))
    }

    fn handle_position(&mut self, measured_at: Micros, fix: &PositionFix) -> Result<Option<GateDecision>, NavError> {
        // The height isn't used, so the fix needs none.
        fix.check_numbers()?;
        if !self.config.plane.is_local() {
            Geodetic::from_ecef(&fix.position)?;
        }
        self.predict(measured_at)?;
        self.fuse_position(
            Point::Position,
            fix.position,
            along_ground(fix.covariance.si()),
            fix.lever_arm,
            measured_at,
        )
    }

    fn handle_velocity(&mut self, measured_at: Micros, fix: &VelocityFix) -> Result<Option<GateDecision>, NavError> {
        fix.check()?;
        self.predict(measured_at)?;
        let velocity = fix.velocity.si().xy();
        self.fuse_velocity(velocity, along_ground(fix.covariance.si()), fix.lever_arm, measured_at)
    }

    /// What the position of a fix shows, and its covariance. A receiver states all of its error, so what lasts of that is taken
    /// out if the filter has it as states.
    ///
    /// The states are the error of now. Of a fix that is `late_by` seconds, only a part of that was there already, and the rest was another
    /// error, of which the filter knows nothing.
    fn gnss_position(&self, fix: &GnssFix, late_by: f64) -> (Point, Matrix2<f64>) {
        let Some(error) = &self.config.gnss_error else {
            return (Point::Position, along_ground(fix.position_covariance.si()));
        };
        let (kept, changed) = error_over(error, late_by);
        let fix = new_in_each_fix(fix, error.deviation);
        let covariance = along_ground(fix.position_covariance.si()) + Matrix2::identity() * changed;
        (Point::GnssPosition { kept }, covariance)
    }

    /// Fuses the position of a fix, and then its velocity.
    fn handle_gnss(
        &mut self,
        measured_at: Micros,
        fix: &GnssFix,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        if self.config.plane.is_local() {
            let what = "gnss fix: the plane is nowhere on the Earth";
            let refused = Err(NavError::Invalid { what });
            return tell(MeasurementKind::GnssPosition, 2, measured_at, refused, report);
        }
        fix.check()?;
        self.predict(measured_at)?;
        let lever_arm = self.config.gnss_lever_arm;
        let (shown, covariance) = self.gnss_position(fix, self.lateness(measured_at));
        let position = self.fuse_position(shown, fix.position, covariance, lever_arm, measured_at);
        let position = tell(MeasurementKind::GnssPosition, 2, measured_at, position, report);
        let (velocity, covariance) = match &fix.velocity {
            FixVelocity::None => return position,
            FixVelocity::Ground {
                north,
                east,
                covariance,
            } => (
                Vector2::new(north.get::<meter_per_second>(), east.get::<meter_per_second>()),
                *covariance.si(),
            ),
            FixVelocity::Full { velocity, covariance } => {
                let velocity = self.config.plane.axes().inverse() * *velocity;
                (velocity.si().xy(), along_ground(covariance.si()))
            }
        };
        let velocity = self.fuse_velocity(velocity, covariance, lever_arm, measured_at);
        let velocity = tell(MeasurementKind::GnssVelocity, 2, measured_at, velocity, report);
        position.and(velocity)
    }
}

// Where these are among the states.
const NORTH: usize = 0;
const EAST: usize = 1;
const HEADING: usize = 2;
const FORWARD: usize = 3;
const RIGHT: usize = 4;
const TURN_RATE: usize = 5;

/// The part of a covariance that is for north and east.
fn along_ground(covariance: &Matrix3<f64>) -> Matrix2<f64> {
    covariance.fixed_view::<2, 2>(0, 0).into_owned()
}

/// This many radians as an angle from minus half a turn to half a turn.
pub(crate) fn wrapped(radians: f64) -> Angle {
    Angle::new::<radian>(libm::remainder(radians, core::f64::consts::TAU))
}

/// Reports what became of a measurement, and gives its error if it had one.
pub(crate) fn tell(
    kind: MeasurementKind,
    degrees_of_freedom: u8,
    measured_at: Micros,
    result: Result<Option<GateDecision>, NavError>,
    report: &mut dyn FnMut(MeasurementReport),
) -> Result<(), NavError> {
    let unused = MeasurementReport::unused(measured_at, kind, degrees_of_freedom);
    let decision = result.as_ref().ok().copied().flatten();
    report(decision.map_or(unused, |decision| MeasurementReport {
        nis: Some(decision.nis),
        outcome: decision.outcome,
        ..unused
    }));
    result.map(|_| ())
}

impl Estimator for PlanarNavigator {
    /// Takes in one event, as the [module](crate::planar) says. An IMU sample gets no report. A barometer, an
    /// airspeed sensor, a range finder, and a magnetometer that the config doesn't have, change nothing.
    ///
    /// # Errors
    ///
    /// - [`NavError::NonFinite`] or [`NavError::Invalid`] if a number of the event can't be used, or
    ///   [`NavError::NearEarthCentre`]. The event then changes nothing.
    /// - [`NavError::Invalid`] for a GNSS fix on a [local plane](TangentPlane::local), whatever is in it. That changes
    ///   nothing either.
    /// - [`NavError::TimeMismatch`] if it was measured after it became available. That changes nothing either.
    /// - [`NavError::Filter`] if a step of the filter failed.
    ///
    /// A measurement that ends in an error is reported as [`Outcome::Unused`].
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let at = event.measured_at;
        if at > event.available_at {
            return Err(NavError::TimeMismatch {
                expected: event.available_at,
                found: at,
            });
        }
        let (kind, degrees_of_freedom, result) = match &event.sample {
            SensorSample::Imu(sample) => return self.handle_imu(at, sample),
            SensorSample::Gnss(fix) => return self.handle_gnss(at, fix, report),
            SensorSample::Odometry(sample) => (
                MeasurementKind::Odometry(sample.source),
                sample.count(),
                self.handle_odometry(at, sample),
            ),
            SensorSample::Heading(fix) => (MeasurementKind::Heading(fix.source), 1, self.handle_heading(at, fix)),
            SensorSample::Position(fix) => (MeasurementKind::Position(fix.source), 2, self.handle_position(at, fix)),
            SensorSample::Velocity(fix) => (MeasurementKind::Velocity(fix.source), 2, self.handle_velocity(at, fix)),
            SensorSample::Mag(sample) if self.config.magnetometer.is_some() => {
                (MeasurementKind::MagHeading, 2, self.handle_mag(at, sample))
            }
            _ => return Ok(()),
        };
        tell(kind, degrees_of_freedom, at, result, report)
    }

    /// The vehicle on its plane, level. The covariances are those at the time of the newest event, and don't grow until
    /// the time of the solution. They are zero for the height, the vertical speed and the tilt, which this takes for
    /// known.
    fn solution(&self) -> NavSolution {
        let state = self.present();
        let axes = self.config.plane.axes();
        let position = Vec3::<Ltp, Position>::from_si(Vector3::new(state.north, state.east, 0.0));
        let velocity = state.velocity();
        let heading = RollPitchHeading {
            heading: wrapped(state.heading),
            ..RollPitchHeading::default()
        };
        let covariance = self.filter.belief().covariance().dense();
        NavSolution {
            time: self.time,
            position: self.config.plane.to_ecef(&position),
            velocity: axes * Vec3::<Ltp, LinearVelocity>::from_si(Vector3::new(velocity.x, velocity.y, 0.0)),
            attitude: axes * Rot::<Body, Ltp>::from_roll_pitch_heading(heading),
            accel_bias: Vec3::from_si(Vector3::new(state.forward_bias, state.right_bias, 0.0)),
            gyro_bias: Vec3::from_si(Vector3::new(0.0, 0.0, state.gyro_bias)),
            position_covariance: Covariance::from_si(level(&covariance.fixed_view::<2, 2>(0, 0).into_owned())),
            velocity_covariance: Covariance::from_si(level(&velocity_covariance(&state, &covariance))),
            attitude_covariance: Covariance::from_si(Matrix3::from_diagonal(&Vector3::new(
                0.0,
                0.0,
                covariance.fixed_view::<1, 1>(HEADING, HEADING).trace(),
            ))),
        }
    }

    /// Moves the solution on to `now`. An earlier time than that of the solution leaves it as it is.
    fn advance(&mut self, now: Micros) -> Result<(), NavError> {
        let since = self.motion_shown_at();
        if now
            .since(since)
            .is_some_and(|silence| silence > self.config.longest_silence)
        {
            return Err(NavError::NoMotion { since });
        }
        self.time = self.time.max(now);
        Ok(())
    }

    fn rate(&self) -> Option<Vec3<Body, AngularRate>> {
        Some(Vec3::from_si(Vector3::new(0.0, 0.0, self.mean().turn_rate)))
    }
}

/// A covariance along north and east as one along north, east and down.
fn level(along_ground: &Matrix2<f64>) -> Matrix3<f64> {
    along_ground.fixed_resize::<3, 3>(0.0)
}

/// The covariance of the velocity along north and east, which depends on the heading too.
fn velocity_covariance(
    state: &PlanarState,
    covariance: &SMatrix<f64, { state::STATES }, { state::STATES }>,
) -> Matrix2<f64> {
    let velocity = state.velocity();
    let mut derivative = SMatrix::<f64, 2, { state::STATES }>::zeros();
    derivative
        .fixed_view_mut::<2, 1>(0, HEADING)
        .copy_from(&Vector2::new(-velocity.y, velocity.x));
    derivative
        .fixed_view_mut::<2, 2>(0, FORWARD)
        .copy_from(state.to_plane().matrix());
    derivative * covariance * derivative.transpose()
}

#[cfg(test)]
mod tests;
