//! Navigation in three dimensions in a room, a hall or a map that is nowhere on the Earth.
//!
//! A [`LocalNavigator`] is for a vehicle with an IMU that flies, drives or dives where there is no GNSS, and where
//! nobody needs a latitude. It estimates position, velocity, attitude and the biases of the sensors along the axes of a
//! [local plane](crate::TangentPlane::local): north is where you want it, and down is where things fall.
//!
//! # What it goes by
//!
//! The IMU carries the solution on, as in an [`Ins`](crate::Ins), and everything else corrects it:
//!
//! | What it measures | Sensors, for example | Event |
//! |---|---|---|
//! | Position | motion capture, tags of known place, a lidar with a map | [`Position`](crate::SensorSample::Position) |
//! | Heading | the same | [`Heading`](crate::SensorSample::Heading) |
//! | Velocity along the axes of the room | motion capture | [`Velocity`](crate::SensorSample::Velocity) |
//! | Distance to the floor | range finder that looks down | [`Range`](crate::SensorSample::Range) |
//! | Changes of the height | barometer | [`Baro`](crate::SensorSample::Baro) |
//!
//! An IMU alone loses its position within seconds. **Something has to show the position, and something the height.**
//! The heading shows by itself whenever the vehicle speeds up or slows down between position fixes, but in a hover,
//! only heading fixes show it.
//!
//! **A [`GnssFix`](crate::GnssFix) is refused**, because nobody has said where on the Earth the room is. A
//! magnetometer, an airspeed sensor and odometry are reported as [unused](crate::Outcome::Unused). Indoors, steel turns
//! the magnetic field by tens of degrees.
//!
//! # A position without a height
//!
//! A lidar that scans level finds only where on the map the vehicle is. **Give such a fix a height of zero, with a
//! deviation of 1000 km**: a [`PositionFix`](crate::PositionFix) then says nothing of the height, which the range
//! finder and the barometer hold. 1 km isn't enough: at 100 Hz, an hour of such fixes says as much as one of 2 m. The
//! [report](crate::MeasurementReport) of such a fix still says that it has three numbers, but its mean NIS is two.
//!
//! # The barometer and the range finder
//!
//! The pressure doesn't tell how high the floor of a room is. So **the first reading of the barometer says how far it
//! is off**, given the height that the filter has then, and all later ones show changes from there. The weather and the
//! air conditioning change the pressure too, which [`InsNoise::baro_bias`] allows for.
//!
//! The range finder measures to a level [`floor`](LocalConfig::floor). It is unused while the vehicle is tilted by more
//! than 60 degrees. Above a table, its readings don't fit, and the gate rejects them.
//!
//! # Time
//!
//! The IMU data have to be without holes, as for an [`Ins`](crate::Ins): each sample begins where the last one ended,
//! and a hole is an error unless an [`ImuGap`](crate::SensorSample::ImuGap) says so. A gap is bridged as there.
//!
//! **Fixes may come late.** A camera needs a while to find a tag. A measurement that is up to half a second old is
//! compared with where the vehicle was then, how fast it was, and which way it pointed: the navigator remembers what
//! the IMU has shown since. This costs the same however late it is, and takes no filter that goes back. What is older
//! is reported as unused. A measurement from after the newest IMU sample waits for the sample that covers it.
//!
//! # Wrong fixes
//!
//! Every measurement passes a [gate](GateConfig), if there is one. As in an `Ins`, a position that says that it
//! [is a reference](crate::PositionFix::is_reference) forces its way in when it has been rejected for long. **Say so of
//! the source that you trust most**, such as motion capture. Without a reference, a navigator that is wrong and sure of
//! itself can take long to come back. A heading forces its way in too, because no other sensor here could bring it
//! back. All others are only ever rejected.
//!
//! # What it takes for granted
//!
//! - **The room doesn't turn, and gravity is 9.80665 m/s^2.** The real Earth turns by 0.004 degrees per second, and its
//!   gravity differs by up to 0.3 % from place to place. The filter takes both for biases, so leave room for that in
//!   the [start](crate::StartSigmas): 0.03 m/s^2 and 0.004 degrees per second. With an IMU that is good enough to feel
//!   the Earth turn, use an [`Ins`](crate::Ins).
//! - **The axes of the IMU are those of the vehicle:** forward, right and down.

mod models;
mod process;
mod travel;
mod waiting;

use estimate::covariance::{Covariance as _, Dense};
use estimate::filter::{Filter, Predict};
use estimate::gate::{Gate, GateRecovery};
use estimate::gaussian::Ekf;
use nalgebra::{Const, Matrix3, SMatrix, Vector1, Vector3};
use uom::si::angle::radian;
use uom::si::f64::Length;
use uom::si::length::meter;

use crate::baro::height_deviation;
use crate::gnss::is_finite;
use crate::ins::{Gap, GateDecision, OpenGap, update_through_gate};
use crate::planar::{tell, wrapped};
use crate::state::{mechanize_in, remove_biases};
use crate::surroundings::{OnLocalPlane, Surroundings};
use crate::{
    BaroSample, Covariance, Estimator, GateConfig, HeadingFix, ImuIncrement, InsNoise, MeasurementKind,
    MeasurementReport, Micros, Motion, NavError, NavSolution, NavState16, Ned, Outcome, PositionFix, RangeSample,
    SensorEvent, SensorSample, StartState, VelocityFix, pressure_height,
};
use models::{Number, NumberModel, Point, PointModel};
use process::LocalProcess;
use travel::{Since, Travel};
use waiting::{Aid, Stamped, Waiting};

/// The state, whose position and velocity are along the axes of the room.
type State = NavState16<f64>;

/// The settings of a [`LocalNavigator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalConfig {
    /// The noise of the IMU, and how the biases change. Those of a magnetometer and the wind aren't used.
    pub noise: InsNoise,
    /// The least time from one step of the filter to the next, unless a measurement asks for one: more than zero. The
    /// solution is new after every IMU sample all the same.
    pub filter_interval: Micros,
    /// Which measurements are rejected as outliers, or `None` to fuse every one.
    pub gate: Option<GateConfig>,
    /// How high the floor below the range finder is above the origin. It has to be level. `None` leaves the range
    /// finder unused, for a place with stairs or furniture.
    pub floor: Option<Length>,
}

impl LocalConfig {
    /// The default settings for an IMU with this `noise`: a filter step every 10 ms, the [default
    /// gate](GateConfig::default), and a floor at the height of the origin.
    pub fn new(noise: InsNoise) -> Self {
        Self {
            noise,
            filter_interval: Micros(10_000),
            gate: Some(GateConfig::default()),
            floor: Some(Length::default()),
        }
    }

    fn check(&self) -> Result<(), NavError> {
        self.noise.check()?;
        if self.filter_interval == Micros(0) {
            return Err(NavError::Invalid {
                what: "filter interval",
            });
        }
        if self.floor.is_some_and(|floor| !floor.is_finite()) {
            return Err(NavError::NonFinite { what: "floor" });
        }
        self.gate.as_ref().map_or(Ok(()), GateConfig::check)
    }
}

/// The gates, one for each kind of measurement.
#[derive(Clone, Debug)]
struct Gates {
    /// For the positions that are a reference.
    reference: Gate<f64, Const<3>>,
    position: Gate<f64, Const<3>>,
    velocity: Gate<f64, Const<3>>,
    heading: Gate<f64, Const<1>>,
    height: Gate<f64, Const<1>>,
    range: Gate<f64, Const<1>>,
}

impl Gates {
    fn new(config: &GateConfig) -> Result<Self, NavError> {
        let probability = config.probability;
        let refused = |_| NavError::Invalid {
            what: "gate probability",
        };
        Ok(Self {
            reference: config.gate()?,
            position: Gate::new(probability, GateRecovery::none()).map_err(refused)?,
            velocity: Gate::new(probability, GateRecovery::none()).map_err(refused)?,
            heading: config.gate()?,
            height: Gate::new(probability, GateRecovery::none()).map_err(refused)?,
            range: Gate::new(probability, GateRecovery::none()).map_err(refused)?,
        })
    }
}

/// An inertial navigation system for a room, a hall or a map that is nowhere on the Earth. The [module](self) says what
/// it goes by and what it takes for granted.
///
/// It is an [`Estimator`], so whatever goes by a [`NavSolution`] works with it: an autopilot, a log. On the Earth, use
/// an [`Ins`](crate::Ins). For a robot that stays on the floor and may have no IMU, there is the
/// [`PlanarNavigator`](crate::PlanarNavigator).
///
/// # Examples
///
/// A vehicle hovers 1.5 m above the floor. The filter was told that it was 10 cm farther south, and motion capture sees
/// it 100 times a second:
///
/// ```
/// use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
/// use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
/// use strapdown::{
///     AccelBiasWalk, AccelNoise, BaroBiasWalk, Covariance, Estimator, GyroBiasWalk, GyroNoise, ImuIncrement, InsNoise,
///     LocalConfig, LocalNavigator, MagBiasWalk, Micros, PositionFix, Rot, SensorEvent, SensorSample, SourceId, StartBiases,
///     StartSigmas, StartState, TangentPlane, Vec3, WindWalk,
/// };
///
/// // North, east and down from the origin, which is on the floor.
/// let place = Vec3::north_east_down::<length::meter>(2.0, -1.0, -1.5);
/// let assumed = Vec3::north_east_down::<length::meter>(1.9, -1.0, -1.5);
/// let room = TangentPlane::local();
/// let start = StartState {
///     time: Micros(0),
///     position: room.to_ecef(&assumed),
///     velocity: Vec3::zeros(),
///     attitude: room.axes() * Rot::level_north(),
///     biases: StartBiases::default(),
///     sigmas: StartSigmas {
///         position: Length::new::<length::meter>(0.2),
///         velocity: Velocity::new::<velocity::meter_per_second>(0.1),
///         tilt: Angle::new::<angle::degree>(1.0),
///         heading: Angle::new::<angle::degree>(3.0),
///         accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.05),
///         gyro_bias: AngularVelocity::new::<angular_velocity::degree_per_second>(0.1),
///         // The first reading of the barometer says what its bias is, and there is no magnetometer.
///         baro_bias: Length::default(),
///         mag_bias: MagneticFluxDensity::default(),
///     },
/// };
/// let noise = InsNoise {
///     accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.01),
///     gyro: GyroNoise::per_root_hertz::<angular_velocity::degree_per_second>(0.02),
///     accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
///     gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::degree_per_second>(1e-3),
///     baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
///     mag_bias: MagBiasWalk::from_si(0.0),
///     wind: WindWalk::from_si(0.0),
/// };
/// let mut navigator = LocalNavigator::new(LocalConfig::new(noise), start)?;
///
/// let interval = Micros(10_000);
/// // It is held up against standard gravity.
/// let held_up = Vec3::forward_right_down::<acceleration::standard_gravity>(0.0, 0.0, -1.0);
/// for step in 1..=200 {
///     let now = Micros(step * interval.0);
///     let samples = [
///         SensorSample::Imu(ImuIncrement {
///             angle: Vec3::zeros(),
///             velocity: held_up * interval.as_time(),
///             interval,
///         }),
///         SensorSample::Position(PositionFix {
///             source: SourceId(1),
///             position: room.to_ecef(&place),
///             covariance: Covariance::from_standard_deviations::<length::millimeter>([2.0; 3]),
///             lever_arm: Vec3::zeros(),
///             is_reference: true,
///         }),
///     ];
///     for sample in samples {
///         navigator.handle(&SensorEvent { measured_at: now, available_at: now, sample }, &mut |_| {})?;
///     }
/// }
/// let found = room.to_local(&navigator.solution().position);
/// assert!((found - place).norm().get::<length::millimeter>() < 1.0);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Debug)]
pub struct LocalNavigator {
    config: LocalConfig,
    filter: Ekf<State>,
    gates: Option<Gates>,
    travel: Travel,
    /// What the filter's belief is for.
    filter_time: Micros,
    /// The motion from there to the present.
    pending: Option<Motion>,
    /// The end of the newest IMU sample, or of what has been made up for a gap.
    current: Micros,
    /// The newest IMU sample.
    previous: Option<ImuIncrement>,
    /// A gap that no sample has come after yet.
    gap: Option<OpenGap>,
    waiting: Waiting,
    /// Whether the barometer has said how far it is off.
    knows_baro_bias: bool,
}

impl LocalNavigator {
    /// A navigator that starts from `start`. Its position, velocity and attitude are along the axes of a [local
    /// plane](crate::TangentPlane::local), whose [`to_ecef`](crate::TangentPlane::to_ecef) and
    /// [`axes`](crate::TangentPlane::axes) give them. What it says of the barometer and the magnetometer isn't used.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a number of `config` or `start` can't be used. The
    /// error names it.
    pub fn new(config: LocalConfig, start: StartState) -> Result<Self, NavError> {
        config.check()?;
        let mean: State = start.mean();
        for (vector, what) in [
            (mean.position.si(), "start position"),
            (mean.velocity.si(), "start velocity"),
            (&mean.attitude.raw().vector().into_owned(), "start attitude"),
            (mean.accel_bias().si(), "start accelerometer bias"),
            (mean.gyro_bias().si(), "start gyroscope bias"),
        ] {
            if !is_finite(vector) {
                return Err(NavError::NonFinite { what });
            }
        }
        let mean = mean.with_baro_bias(Length::default());
        Ok(Self {
            filter: filter(mean, &start.covariance_on_local_plane()?)?,
            gates: config.gate.as_ref().map(Gates::new).transpose()?,
            travel: Travel::new(start.time),
            filter_time: start.time,
            pending: None,
            current: start.time,
            previous: None,
            gap: None,
            waiting: Waiting::default(),
            knows_baro_bias: false,
            config,
        })
    }

    /// The state at the time of the [`solution`](Estimator::solution). Its position and velocity are along the axes of
    /// the room.
    pub fn state(&self) -> NavState16<f64> {
        let mean = self.mean();
        self.pending
            .map_or(mean, |motion| mechanize_in::<OnLocalPlane, _, _, _>(&mean, &motion))
    }

    /// The covariance of the error of the state, in the order and the units of [`NavState`](crate::NavState). It is
    /// that of the newest step of the filter, up to one [`filter_interval`](LocalConfig::filter_interval) ago.
    pub fn covariance(&self) -> SMatrix<f64, 16, 16> {
        self.filter.belief().covariance().dense()
    }

    fn mean(&self) -> State {
        *self.filter.belief().mean()
    }

    /// When the next IMU interval or gap must start.
    fn next_start(&self) -> Micros {
        self.gap.map_or(self.current, |gap| gap.end)
    }

    /// Checks the numbers of an IMU sample, and that its interval follows on from what came before.
    fn check_imu(&self, end: Micros, sample: &ImuIncrement) -> Result<(), NavError> {
        sample.check()?;
        let start = self.next_start();
        if end.since(sample.interval) == Some(start) {
            return Ok(());
        }
        let expected = Micros(start.0.saturating_add(sample.interval.0));
        Err(NavError::TimeMismatch { expected, found: end })
    }

    fn handle_imu(
        &mut self,
        end: Micros,
        sample: &ImuIncrement,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        self.check_imu(end, sample)?;
        let bridged = self.gap.take().map_or(Ok(()), |gap| self.bridge(&gap, sample, report));
        let noise = self.config.noise;
        let taken_in = self.take_in(end, sample, &noise, report);
        bridged.and(taken_in)
    }

    /// Notes a gap in the IMU data. The first sample after it says how to bridge it.
    fn handle_gap(&mut self, start: Micros, until: Micros) -> Result<(), NavError> {
        if until <= start {
            return Err(NavError::Invalid { what: "imu gap" });
        }
        let expected = self.next_start();
        if start != expected {
            return Err(NavError::TimeMismatch { expected, found: start });
        }
        let gap = self.gap.get_or_insert(OpenGap {
            start,
            end: until,
            before: self.previous,
        });
        gap.end = until;
        Ok(())
    }

    /// Goes on to the end of a gap with samples made up from the one before it and the one `after` it.
    fn bridge(
        &mut self,
        open: &OpenGap,
        after: &ImuIncrement,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let sensors = self.config.noise;
        let mut outcome = self.predict(&sensors);
        let state = self.mean();
        let gap = Gap::with_gravity(open, after, &state, OnLocalPlane::gravity(&state.position));
        let noise = gap.noise(&sensors);
        for (end, sample) in gap.samples(self.current, self.config.filter_interval) {
            let taken_in = self.take_in(end, &sample, &noise, report);
            outcome = outcome.and(taken_in);
        }
        let predicted = self.predict(&noise);
        outcome.and(predicted)
    }

    /// Takes in what the IMU has shown until `end`, with this `noise`, and fuses the measurements that waited for it.
    fn take_in(
        &mut self,
        end: Micros,
        sample: &ImuIncrement,
        noise: &InsNoise,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let mut rest = Motion::corrected(self.previous.as_ref(), sample);
        self.previous = Some(*sample);
        let mut outcome = Ok(());
        while let Some(stamped) = self.waiting.take_oldest_until(end) {
            let whole = end.since(self.current).unwrap_or_default();
            let part = stamped.measured_at.since(self.current).unwrap_or_default();
            if Micros(0) < part && part < whole {
                let (before, after) = rest.split(part.as_seconds() / whole.as_seconds());
                self.move_on(stamped.measured_at, &before);
                rest = after;
            } else if part == whole && whole > Micros(0) {
                self.move_on(end, &rest);
            }
            let fused = self.fuse(&stamped, noise, report);
            outcome = outcome.and(fused);
        }
        if self.current < end {
            self.move_on(end, &rest);
        }
        let lag = self.current.since(self.filter_time).unwrap_or_default();
        if lag >= self.config.filter_interval {
            let predicted = self.predict(noise);
            outcome = outcome.and(predicted);
        }
        outcome
    }

    /// Moves the present on to `time`, by `motion`. The filter follows later.
    fn move_on(&mut self, time: Micros, motion: &Motion) {
        let (rotation, velocity) = remove_biases(&self.mean(), motion);
        self.travel.go_on(time, rotation, velocity, self.gyro());
        self.pending = Some(self.pending.map_or(*motion, |pending| pending.then(motion)));
        self.current = time;
    }

    /// What the gyroscope read over the newest sample, in rad/s.
    fn gyro(&self) -> Vector3<f64> {
        self.previous.map_or_else(Vector3::zeros, |sample| {
            sample.angle.si() / sample.interval.as_seconds()
        })
    }

    /// Brings the filter to the present. If that fails, the next step tries again.
    fn predict(&mut self, noise: &InsNoise) -> Result<(), NavError> {
        if let Some(motion) = &self.pending {
            self.filter.predict(&LocalProcess(*noise), motion)?;
            self.pending = None;
        }
        self.filter_time = self.current;
        Ok(())
    }

    /// Fuses a measurement if its time has come, and keeps it if that is still ahead.
    fn handle_aid(
        &mut self,
        measured_at: Micros,
        aid: Aid,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let stamped = Stamped { measured_at, aid };
        if measured_at <= self.current {
            let noise = self.config.noise;
            return self.fuse(&stamped, &noise, report);
        }
        if let Some(dropped) = self.waiting.insert(stamped) {
            report(dropped.unused());
        }
        Ok(())
    }

    /// Fuses a measurement from no later than the present, and reports what became of it.
    fn fuse(
        &mut self,
        stamped: &Stamped,
        noise: &InsNoise,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let Some(since) = self.travel.since(stamped.measured_at) else {
            report(stamped.unused());
            return Ok(());
        };
        let fused = self.predict(noise).and_then(|()| match &stamped.aid {
            Aid::Position(fix) => self.fuse_position(fix, since).map(Some),
            Aid::Velocity(fix) => self.fuse_velocity(fix, since).map(Some),
            Aid::Heading(fix) => self.fuse_heading(fix, since),
            Aid::Baro(sample) => self.fuse_height(sample, since).map(Some),
            Aid::Range(sample) => self.fuse_range(sample, since),
        });
        let unused = stamped.unused();
        tell(
            unused.kind,
            unused.degrees_of_freedom,
            unused.measured_at,
            fused,
            report,
        )
    }

    fn fuse_position(&mut self, fix: &PositionFix, since: Since) -> Result<GateDecision, NavError> {
        let model = PointModel {
            shown: Point::Position,
            since,
            lever_arm: *fix.lever_arm.si(),
            covariance: *fix.covariance.si(),
        };
        let gate = self.gates.as_mut().map(|gates| {
            if fix.is_reference {
                &mut gates.reference
            } else {
                &mut gates.position
            }
        });
        Ok(update_through_gate(&mut self.filter, gate, &model, fix.position.si())?)
    }

    fn fuse_velocity(&mut self, fix: &VelocityFix, since: Since) -> Result<GateDecision, NavError> {
        let model = PointModel {
            shown: Point::Velocity,
            since,
            lever_arm: *fix.lever_arm.si(),
            covariance: *fix.covariance.si(),
        };
        let gate = self.gates.as_mut().map(|gates| &mut gates.velocity);
        Ok(update_through_gate(&mut self.filter, gate, &model, fix.velocity.si())?)
    }

    /// `None` if the nose points so far up or down that there is no heading.
    fn fuse_heading(&mut self, fix: &HeadingFix, since: Since) -> Result<Option<GateDecision>, NavError> {
        let sigma = fix.sigma.get::<radian>();
        let model = NumberModel {
            shown: Number::Heading,
            since,
            variance: sigma * sigma,
        };
        if !model.is_upright(&self.mean()) {
            return Ok(None);
        }
        // Of all the headings that mean the same, the nearest to what the filter expects.
        let expected = model.expected(&self.mean());
        let measured = expected + wrapped(fix.heading.get::<radian>() - expected).get::<radian>();
        let gate = self.gates.as_mut().map(|gates| &mut gates.heading);
        let decision = update_through_gate(&mut self.filter, gate, &model, &Vector1::new(measured))?;
        Ok(Some(decision))
    }

    /// `None` without a floor, or if the vehicle is tilted by so much that the sensor looks elsewhere.
    fn fuse_range(&mut self, sample: &RangeSample, since: Since) -> Result<Option<GateDecision>, NavError> {
        let Some(floor) = self.config.floor else {
            return Ok(None);
        };
        let sigma = sample.sigma.get::<meter>();
        let model = NumberModel {
            shown: Number::Range {
                floor: floor.get::<meter>(),
            },
            since,
            variance: sigma * sigma,
        };
        if !model.is_upright(&self.mean()) {
            return Ok(None);
        }
        let gate = self.gates.as_mut().map(|gates| &mut gates.range);
        let measured = Vector1::new(sample.distance.get::<meter>());
        Ok(Some(update_through_gate(&mut self.filter, gate, &model, &measured)?))
    }

    fn fuse_height(&mut self, sample: &BaroSample, since: Since) -> Result<GateDecision, NavError> {
        let height = pressure_height(sample.pressure)?;
        let sigma = height_deviation(height, sample.sigma)?.get::<meter>();
        let model = NumberModel {
            shown: Number::BaroHeight,
            since,
            variance: sigma * sigma,
        };
        if !self.knows_baro_bias {
            self.learn_baro_bias(height, &model)?;
            self.knows_baro_bias = true;
            return Ok(GateDecision {
                outcome: Outcome::Accepted,
                nis: 0.0,
            });
        }
        let gate = self.gates.as_mut().map(|gates| &mut gates.height);
        let measured = Vector1::new(height.get::<meter>());
        Ok(update_through_gate(&mut self.filter, gate, &model, &measured)?)
    }

    /// Takes the first reading of the barometer for the height that the filter has, and the rest for the bias. This is
    /// what an update does if nothing was known of the bias, but without the rounding that a huge variance would bring.
    fn learn_baro_bias(&mut self, height: Length, model: &NumberModel) -> Result<(), NavError> {
        const BIAS: usize = 15;
        let mean = self.mean().with_baro_bias(Length::default());
        let bias = height - Length::new::<meter>(model.expected(&mean));
        // The bias is wrong by the noise, and by as much as the height is wrong the other way.
        let mut errors = SMatrix::<f64, 16, 16>::identity();
        let of_height = model.expected_change(&mean).map(|change| -change);
        errors.fixed_view_mut::<1, 16>(BIAS, 0).copy_from(&of_height);
        errors.fixed_view_mut::<1, 1>(BIAS, BIAS).fill(0.0);
        let mut covariance = errors * self.covariance() * errors.transpose();
        covariance
            .fixed_view_mut::<1, 1>(BIAS, BIAS)
            .add_scalar_mut(model.variance);
        let symmetric = (covariance + covariance.transpose()) * 0.5;
        self.filter = filter(mean.with_baro_bias(bias), &symmetric)?;
        Ok(())
    }
}

/// The filter with this belief.
fn filter(mean: State, covariance: &SMatrix<f64, 16, 16>) -> Result<Ekf<State>, NavError> {
    Ok(Ekf::new(mean, Dense::new(*covariance)?)?.with_covariance_reset(true))
}

/// The part of the covariance for three states from `first` on. The axes of the room are north, east and down.
fn block<Q: crate::Quantity>(covariance: &SMatrix<f64, 16, 16>, first: usize) -> Covariance<Ned, Q> {
    let block: Matrix3<f64> = covariance.fixed_view::<3, 3>(first, first).into_owned();
    Covariance::from_si(block)
}

impl Estimator for LocalNavigator {
    /// Takes in one event, as the [module](self) says. A spare IMU changes nothing and gets no report.
    ///
    /// The first reading of the barometer is reported as accepted, with a NIS of zero.
    ///
    /// # Errors
    ///
    /// These change nothing, and the next good event is accepted:
    ///
    /// - [`NavError::NonFinite`] or [`NavError::Invalid`] if a number of the event can't be used, or if an IMU interval
    ///   or a gap is empty.
    /// - [`NavError::TimeMismatch`] if IMU data or a gap don't follow on from what came before. It gives the stamp that
    ///   was needed and the one that was found.
    /// - [`NavError::Invalid`] for any GNSS fix, which is reported as [`Outcome::Unused`].
    ///
    /// [`NavError::Filter`] means that a step of the filter failed. A measurement that needed it is reported as unused,
    /// the rest of the event is handled, and the first error is returned.
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let at = event.measured_at;
        let mut leave = |kind, degrees_of_freedom| {
            report(MeasurementReport::unused(at, kind, degrees_of_freedom));
            Ok(())
        };
        let aid = match event.sample {
            SensorSample::Imu(sample) => return self.handle_imu(at, &sample, report),
            SensorSample::ImuGap { until } => return self.handle_gap(at, until),
            SensorSample::SpareImu(_) => return Ok(()),
            SensorSample::Gnss(fix) => {
                let what = "gnss fix: the navigator is nowhere on the Earth";
                return leave(MeasurementKind::GnssPosition, if fix.has_height { 3 } else { 2 })
                    .and(Err(NavError::Invalid { what }));
            }
            SensorSample::Mag(_) => return leave(MeasurementKind::MagHeading, 1),
            SensorSample::Airspeed(_) => return leave(MeasurementKind::Airspeed, 1),
            SensorSample::Odometry(sample) => {
                return leave(MeasurementKind::Odometry(sample.source), sample.count());
            }
            SensorSample::Baro(sample) => {
                sample.check()?;
                if !sample.has_height() {
                    return leave(MeasurementKind::BaroHeight, 1);
                }
                Aid::Baro(sample)
            }
            SensorSample::Position(fix) => {
                fix.check_numbers()?;
                Aid::Position(fix)
            }
            SensorSample::Velocity(fix) => {
                fix.check()?;
                Aid::Velocity(fix)
            }
            SensorSample::Heading(fix) => {
                fix.check()?;
                Aid::Heading(fix)
            }
            SensorSample::Range(sample) => {
                sample.check()?;
                Aid::Range(sample)
            }
        };
        self.handle_aid(at, aid, report)
    }

    /// The state at the end of the newest IMU sample. While a gap is open, that is where the gap begins. The
    /// covariances are the filter's own, up to one [`filter_interval`](LocalConfig::filter_interval) old.
    fn solution(&self) -> NavSolution {
        let state = self.state();
        let covariance = self.covariance();
        NavSolution {
            time: self.current,
            position: state.position,
            velocity: state.velocity,
            attitude: state.attitude,
            accel_bias: state.accel_bias(),
            gyro_bias: state.gyro_bias(),
            position_covariance: block(&covariance, 0),
            velocity_covariance: block(&covariance, 3),
            attitude_covariance: block(&covariance, 6),
        }
    }
}

#[cfg(test)]
mod tests;
