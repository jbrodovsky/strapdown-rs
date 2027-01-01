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
//! | Speed forward and to the right | visual odometry, a camera that looks at the floor | [`Odometry`](crate::SensorSample::Odometry) |
//! | Distance to the floor | range finder that looks down | [`Range`](crate::SensorSample::Range) |
//! | Changes of the height | barometer | [`Baro`](crate::SensorSample::Baro) |
//!
//! An IMU alone loses its position within seconds. **Something has to show the position, and something the height.**
//! With odometry in place of a position, the error grows with the way and the turns instead of with the time. Of its three numbers, the
//! turn rate isn't used, because the gyroscope measures that already.
//!
//! The heading shows by itself whenever the vehicle speeds up or slows down between position fixes, but in a hover,
//! only heading fixes show it.
//!
//! **A [`GnssFix`](crate::GnssFix) is refused**, because nobody has said where on the Earth the room is. A
//! magnetometer and an airspeed sensor are reported as [unused](crate::Outcome::Unused). Indoors, steel turns the
//! magnetic field by tens of degrees.
//!
//! # A position without a height
//!
//! A lidar that scans level finds only where on the map the vehicle is. **Give such a fix an infinite deviation along
//! down.** It then [has no height](crate::PositionFix::has_height): it is judged and fused as two numbers, and the
//! [report](crate::MeasurementReport) says so. The range finder and the barometer have to hold the height.
//!
//! # The barometer and the range finder
//!
//! The pressure doesn't tell how high the floor of a room is. So **the first reading of the barometer says how far it
//! is off**, given the height that the filter has then, and all later ones show changes from there. The weather and the
//! air conditioning change the pressure too, which [`InsNoise::baro_bias`] allows for. No gate judges that first
//! reading, because there is nothing yet to compare it with. If it was wrong, the later ones are rejected until the
//! filter has become unsure of its height. So wait until the barometer has settled before you give the navigator its
//! readings.
//!
//! The range finder measures to a level [`floor`](LocalConfig::floor). It is unused while the vehicle is tilted by more
//! than 60 degrees. Above a table, its readings don't fit, and the gate rejects them.
//!
//! # Time
//!
//! The IMU data have to be without holes, as for an [`Ins`](crate::Ins): each sample begins where the last one ended,
//! and a hole is an error unless an [`ImuGap`](crate::SensorSample::ImuGap) says so. A gap is bridged as there.
//!
//! **Fixes may come late.** A camera needs a while to find a tag. The navigator remembers the last half second. For a
//! measurement from then, it goes back, fuses it where it belongs, and repeats all that came after it. So the result is
//! nearly that of a measurement on time, also across a gap. The difference is that the motion within one step of the
//! filter counts as even: with a vibration of 30 m/s^2 at 45 Hz, the speed at the time of the fix can be off by up
//! to 0.1 m/s. By the end of the step that is made up for, so no motion is lost. What is older is reported as unused. A
//! measurement from after the newest IMU sample waits for the sample that covers it.
//!
//! - **The longer it was on its way, the more there is to repeat:** at least the time that it is late, and up to 50 ms
//!   more. One that is newer than the last step of the filter costs nothing extra.
//! - **The decision on a measurement is reported once.** A repetition judges the later ones anew, and may decide
//!   otherwise.
//! - **There is room for 256 measurements, and for 256 steps of the filter.** The filter also ends a step at each
//!   measurement. With more than 450 per second of both together, the navigator remembers less than half a second, and
//!   above about 5,000 measurements per second it takes hardly any late one. After hundreds within a few milliseconds,
//!   it takes no late ones until the filter has stepped again.
//! - **A navigator has about 103 kB.** Making or moving it needs as much of the stack, and several times that
//!   without optimization.
//!
//! # Wrong fixes
//!
//! Every measurement passes a [gate](GateConfig), if there is one. As in an `Ins`, a position that says that it
//! [is a reference](crate::PositionFix::is_reference) forces its way in when it has been rejected for long. **Say so of
//! the source that you trust most**, such as motion capture. Without a reference, a navigator that is wrong and sure of
//! itself can take long to come back. A heading forces its way in too, whatever its source, because no other sensor
//! here could bring it back. An [`Ins`](crate::Ins) never forces one. All others are only ever rejected.
//!
//! # What it takes for granted
//!
//! - **The room doesn't turn, and gravity is 9.80665 m/s^2.** The real Earth turns by 0.004 degrees per second, and its
//!   gravity differs by up to 0.3 % from place to place. The filter takes both for biases, so leave room for that in
//!   the [start](crate::StartSigmas): 0.03 m/s^2 and 0.004 degrees per second. With an IMU that is good enough to feel
//!   the Earth turn, use an [`Ins`](crate::Ins).
//! - **The axes of the IMU are those of the vehicle:** forward, right and down.

mod gated;
mod history;
mod list;
mod models;
mod process;
mod waiting;

use nalgebra::{Matrix3, SMatrix};
use uom::si::f64::Length;

use crate::gnss::is_finite;
use crate::ins::{Gap, GateDecision, OpenGap};
use crate::layout::{ANY, by};
use crate::planar::tell;
use crate::state::{Groups, mechanize_in};
use crate::surroundings::{OnLocalPlane, Surroundings};
use crate::{
    Covariance, Estimator, GateConfig, ImuIncrement, InsNoise, MeasurementKind, MeasurementReport, Micros, Motion,
    NavError, NavSolution, NavState16, Ned, Observation, SensorEvent, SensorSample, StartState, StateBlock,
    StateLayout, StateRow, Vec3,
};
use gated::GatedFilter;
use history::{History, LATEST, Step};
use waiting::{Aid, Speed, Stamped, Waiting};

/// The state, whose position and velocity are along the axes of the room.
type State = NavState16<f64>;

/// The settings of a [`LocalNavigator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalConfig {
    /// The noise of the IMU, and how the biases change. Those of a magnetometer and the wind aren't used.
    pub noise: InsNoise,
    /// The least time from one step of the filter to the next, unless a measurement asks for one: more than zero. The
    /// solution is new after every IMU sample all the same. With less than about 2 ms, the navigator [remembers
    /// less](self#time) than half a second.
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

    /// The measurements that a [`LocalNavigator`] with these settings can fuse, each with the states that it shows.
    pub fn observations(&self) -> impl Iterator<Item = Observation> + use<> {
        let layout = LocalNavigator::layout();
        let blocks = |blocks: &[StateBlock]| layout.select_blocks(blocks);
        let height = |state: &StateRow| state.block == StateBlock::Position && state.component == "down";
        // Turning about the vertical doesn't change the distance to a level floor.
        let tilt = |state: &StateRow| state.block == StateBlock::Attitude && state.component != "down";
        let of_baro = layout.select(|state| height(state) || state.block == StateBlock::BaroBias);
        let of_range = layout.select(|state| height(state) || tilt(state));
        [
            Some(by(MeasurementKind::Position(ANY), blocks(&[StateBlock::Position]))),
            Some(by(MeasurementKind::Velocity(ANY), blocks(&[StateBlock::Velocity]))),
            Some(by(MeasurementKind::Heading(ANY), blocks(&[StateBlock::Attitude]))),
            Some(by(
                MeasurementKind::Odometry(ANY),
                blocks(&[StateBlock::Velocity, StateBlock::Attitude]),
            )),
            Some(by(MeasurementKind::BaroHeight, of_baro)),
            self.floor.map(|_| by(MeasurementKind::Range, of_range)),
        ]
        .into_iter()
        .flatten()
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
///     blocks: strapdown::BlockNoise::DEFAULT,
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
    filter: GatedFilter,
    /// What the filter's belief is for.
    filter_time: Micros,
    /// The motion until the present, and what the filter was given.
    history: History,
    /// The end of the newest IMU sample, or of what has been made up for a gap.
    current: Micros,
    /// The newest IMU sample.
    previous: Option<ImuIncrement>,
    /// A gap that no sample has come after yet.
    gap: Option<OpenGap>,
    waiting: Waiting,
}

impl LocalNavigator {
    /// Which states its filter has, in their order.
    pub const fn layout() -> StateLayout {
        StateLayout::in_a_room(Groups::present::<16>())
    }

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
        let filter = GatedFilter::new(mean, &start.covariance_on_local_plane()?, &config)?;
        Ok(Self {
            history: History::new(start.time, &filter),
            filter,
            filter_time: start.time,
            current: start.time,
            previous: None,
            gap: None,
            waiting: Waiting::default(),
            config,
        })
    }

    /// The state at the time of the [`solution`](Estimator::solution). Its position and velocity are along the axes of
    /// the room.
    pub fn state(&self) -> NavState16<f64> {
        let pending = self.history.motion_since(self.filter_time);
        pending.fold(self.filter.mean(), |state, motion| {
            mechanize_in::<OnLocalPlane, _, _, _, _>(&state, &motion)
        })
    }

    /// The covariance of the error of the state, in the order and the units of [`NavState`](crate::NavState). It is
    /// that of the newest step of the filter, up to one [`filter_interval`](LocalConfig::filter_interval) ago.
    pub fn covariance(&self) -> SMatrix<f64, 16, 16> {
        self.filter.covariance()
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
        let mut outcome = self.predict_until(self.current);
        let state = self.filter.mean();
        let gap = Gap::with_gravity(open, after, &state, OnLocalPlane::gravity(&state.position));
        let noise = gap.noise(&sensors);
        for (end, sample) in gap.samples(self.current, self.config.filter_interval) {
            let taken_in = self.take_in(end, &sample, &noise, report);
            outcome = outcome.and(taken_in);
        }
        let predicted = self.predict_until(self.current);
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
                self.move_on(stamped.measured_at, &before, noise);
                rest = after;
            } else if part == whole && whole > Micros(0) {
                self.move_on(end, &rest, noise);
            }
            let fused = self.fuse(&stamped, report);
            outcome = outcome.and(fused);
        }
        if self.current < end {
            self.move_on(end, &rest, noise);
        }
        if self.lag() >= self.config.filter_interval {
            let predicted = self.predict_until(self.current);
            outcome = outcome.and(predicted);
        }
        outcome
    }

    /// How far the filter is behind the present.
    fn lag(&self) -> Micros {
        self.current.since(self.filter_time).unwrap_or_default()
    }

    /// Moves the present on to `end`, by `motion`. The filter follows later.
    fn move_on(&mut self, end: Micros, motion: &Motion, noise: &InsNoise) {
        let gyro = self.previous.map(|sample| sample.angle / sample.interval.as_time());
        let step = Step {
            start: self.current,
            end,
            motion: *motion,
            noise: noise.into(),
            gyro: gyro.unwrap_or_else(Vec3::zeros),
        };
        self.history.add_step(&step, self.filter_time);
        self.current = end;
    }

    /// Brings the filter to `time`, which is no later than the present. If that fails, it stays where it is, and so it
    /// does from then on: it can't leave out the motion that it can't follow.
    fn predict_until(&mut self, time: Micros) -> Result<(), NavError> {
        let followed = self.history.follow(&mut self.filter, &mut self.filter_time, time);
        followed.map_err(NavError::from)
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
            return self.fuse(&stamped, report);
        }
        if let Some(dropped) = self.waiting.insert(stamped) {
            report(dropped.unused());
        }
        Ok(())
    }

    /// Fuses a measurement from no later than the present, and reports what became of it.
    fn fuse(&mut self, stamped: &Stamped, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let fused = if stamped.measured_at >= self.filter_time {
            self.fuse_in_turn(stamped)
        } else {
            self.fuse_late(stamped)
        };
        let unused = stamped.unused();
        tell(
            unused.kind,
            unused.degrees_of_freedom,
            unused.measured_at,
            fused,
            report,
        )
    }

    /// Fuses a measurement that the filter hasn't gone past yet. `None` if it shows nothing.
    fn fuse_in_turn(&mut self, stamped: &Stamped) -> Result<Option<GateDecision>, NavError> {
        self.predict_until(stamped.measured_at)?;
        let decision = self.filter.fuse(&stamped.aid, self.config.floor);
        let shows_something = matches!(decision, Ok(Some(_)));
        self.history
            .stop(stamped.measured_at, shows_something.then_some(stamped.aid));
        decision
    }

    /// Goes back to fuse a measurement. `None` if it shows nothing or is too old.
    fn fuse_late(&mut self, stamped: &Stamped) -> Result<Option<GateDecision>, NavError> {
        let age = self.current.since(stamped.measured_at);
        if age.is_none_or(|age| age > LATEST) {
            return Ok(None);
        }
        // It only lags behind by more than that if it can't follow. Then no measurement helps it any more.
        if self.lag() >= self.config.filter_interval {
            self.predict_until(self.current)?;
        }
        let repeated = self.history.repeat_with(stamped, self.filter_time, self.config.floor);
        let Some((filter, decision)) = repeated.transpose()? else {
            return Ok(None);
        };
        self.filter = filter;
        decision
    }
}

/// The part of the covariance for three states from `first` on. The axes of the room are north, east and down.
fn block<Q: crate::Quantity>(covariance: &SMatrix<f64, 16, 16>, first: usize) -> Covariance<Ned, Q> {
    let block: Matrix3<f64> = covariance.fixed_view::<3, 3>(first, first).into_owned();
    Covariance::from_si(block)
}

impl Estimator for LocalNavigator {
    /// Takes in one event, as the [module](self) says. A spare IMU changes nothing and gets no report.
    ///
    /// Each of the two speeds of an [`OdometrySample`](crate::OdometrySample) has a report of its own.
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
    /// - [`NavError::Invalid`] for any GNSS fix, which is reported as [`Outcome::Unused`](crate::Outcome::Unused).
    ///
    /// [`NavError::Filter`] means that a step of the filter failed. A measurement that needed it is reported as unused,
    /// the rest of the event is handled, and the first error is returned. If it was a prediction, such as after an IMU
    /// sample with an absurd number, **the filter stays behind for good**, and every event that needs it fails. The solution
    /// means nothing from then on, even if it looks plausible again: make a new navigator.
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
                sample.check()?;
                if sample.forward.is_none() && sample.right.is_none() {
                    return leave(MeasurementKind::Odometry(sample.source), sample.count());
                }
                let mut outcome = Ok(());
                for speed in Speed::of(&sample) {
                    let handled = self.handle_aid(at, Aid::Speed(speed), report);
                    outcome = outcome.and(handled);
                }
                return outcome;
            }
            SensorSample::WaterSpeed(sample) => {
                return leave(MeasurementKind::WaterSpeed(sample.source), sample.count());
            }
            SensorSample::Custom(sample) => {
                report(sample.unused(at));
                return Ok(());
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
