//! The start state of a vehicle that moves.
//!
//! A [`MovingAlignment`] is for a vehicle that can't stand still: a boat at sea, a drone that is thrown or dropped, a
//! filter that has to start again in the air. It needs an IMU and velocities, from GNSS or [another
//! source](#where-the-velocity-comes-from), and **no first guess**. Out come the roll, the pitch, the heading, the velocity,
//! the position and the biases of the IMU, each with how uncertain it is.
//!
//! # How it works
//!
//! The IMU adds up how the velocity changes, but along the axes of the body. The fixes show the same change along those of the
//! Earth. The attitude is the rotation that brings the two together. For that rotation there is a closed form, so that
//! it is found from any heading, even one that is upside down. A Kalman filter then goes through the same fixes along that
//! solution. It weighs them by their covariances, takes the noise of the IMU into account and finds the biases and the
//! uncertainty.
//!
//! It looks at the newest fixes that are at least a second apart, by default 32 of them, and forgets the older ones.
//!
//! # What the vehicle has to do
//!
//! **Speed up, brake or turn while it moves.** Gravity shows roll and pitch at any time. What shows the heading is a push along
//! the ground, which the IMU feels along the body and the fixes see along north and east. Until there was one, the start is
//! [missing](Missing::HeadingHidden), with how uncertain the heading still is. How long it takes depends on how much the
//! velocity changes, against the noise of the fixes: with 0.1 m/s of noise, a change of 5 m/s shows it to about 2 degrees.
//! Which way the vehicle goes doesn't matter, so it may well drift, fly sideways or hover in a wind.
//!
//! **At rest, it never finds the heading.** An [`Alignment`](crate::Alignment) does, with a magnetometer or [a good
//! gyroscope](crate::align#a-heading-from-the-rotation-of-the-earth), and a [`SelfAlignment`](crate::SelfAlignment) is both in
//! one.
//!
//! # Where the velocity comes from
//!
//! GNSS, unless [`MovingAlignmentConfig::position_from`] names another source. That has to give a
//! [`VelocityFix`] and a [`PositionFix`] with the same number, no more than a second apart. A fix without a
//! height isn't used, and one without a velocity neither: if there are only such, [the start says so](Missing::Velocities).
//!
//! **A fix may be late** by up to 0.64 s. One that is later is left out.
//!
//! # What it doesn't see
//!
//! - **An error of the receiver that lasts for longer than a second** counts as if it were new in each fix. In simulation, 0.1 m/s
//!   that last for 5 s made the velocity of the start 1.5 times as uncertain as it said. The attitude hardly noticed.
//! - **Scale errors and misalignment of the IMU** are taken for biases. The attitude stays honest, but in simulated hard turns of a
//!   consumer IMU, the bias of the gyroscope was off by up to seven times its deviation.
//! - **A single wrong velocity** [holds the start back](SensorProblem::DisagreesOnVelocity) until it is forgotten, which takes 31 s
//!   with the defaults.

mod solve;
mod stretch;

use nalgebra::{Matrix3, Vector3};
use uom::si::acceleration::meter_per_second_squared;
use uom::si::angle::{degree, radian};
use uom::si::angular_velocity::radian_per_second;
use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Velocity};
use uom::si::length::meter;
use uom::si::velocity::meter_per_second;

use super::rest::HEARD_ENOUGH;
use super::{Aligner, ExcessNoise, IMU_SILENCE, Missing, NotAligned, PositionOrigin, SensorProblem};
use crate::baro::height_deviation;
use crate::error::check_more_than_zero;
use crate::standstill::MOST_OF_THREE;
use crate::{
    BaroSample, BiasSigmas, Ecef, FixVelocity, Geodetic, GnssFix, ImuId, ImuIncrement, InsConfig, LinearVelocity,
    Micros, Motion, NavError, Ned, Position, PositionFix, Rot, SensorEvent, SensorSample, StartBiases, StartSigmas,
    StartState, Vec3, VelocityFix, pressure_height,
};
use solve::{KnownAttitude, Solution, Station, Uncertain, solve};
use stretch::Recent;

/// The least time between two fixes that count. The errors of a receiver don't change much faster.
const SPACING: Micros = Micros(1_000_000);
/// After such a gap between two fixes, the ones before are forgotten.
const LONGEST_GAP: Micros = Micros(10_000_000);
/// How many fixes a start needs, and for how long they have to have been heard.
#[derive(Clone, Copy, Debug)]
pub(super) struct Needs {
    pub(super) heard: Micros,
    pub(super) fixes: usize,
}

/// What a start needs if nothing says how the vehicle lies.
const SEVERAL: Needs = Needs {
    heard: HEARD_ENOUGH,
    fixes: 4,
};
/// How far apart in time the position and the velocity of another source may be, and how old a height of the barometer.
const TOGETHER: Micros = Micros(1_000_000);
/// The deviation of a vertical speed that the receiver doesn't give, in m/s.
const UNKNOWN_CLIMB: f64 = 5.0;
/// The deviation of a heading that may be anything, in radians: that of a uniform distribution over the full circle.
const ANY_HEADING: f64 = 1.813_799_364_234_217_8;

/// What a [`MovingAlignment`] is told besides the [`InsConfig`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MovingAlignmentConfig {
    /// How large the biases of the sensors can be.
    pub biases: BiasSigmas,
    /// How uncertain the heading of a start may be, as a standard deviation. The default is 10 degrees, and that is also the
    /// most. The noise of the fixes looks like a push, too. One vehicle at rest in 60 would seem to know its heading
    /// to 20 degrees, one in 1,500 to 15, and one in ten million to 10.
    pub heading_limit: Angle,
    /// Where the [position and the velocity](self#where-the-velocity-comes-from) come from.
    pub position_from: PositionOrigin,
}

/// Above this, chance shows headings that aren't there. If nothing is known, the heading's inverse variance is distributed as a
/// chi-squared with two degrees of freedom.
fn most_uncertain_heading() -> Angle {
    Angle::new::<degree>(10.0)
}

impl MovingAlignmentConfig {
    /// The settings for sensors with `biases`: GNSS, and a heading that is good to 10 degrees.
    pub fn new(biases: BiasSigmas) -> Self {
        Self {
            biases,
            heading_limit: most_uncertain_heading(),
            position_from: PositionOrigin::Gnss,
        }
    }

    fn check(&self) -> Result<(), NavError> {
        self.biases.check()?;
        check_more_than_zero(self.heading_limit.value, "heading limit")?;
        if self.heading_limit > most_uncertain_heading() {
            return Err(NavError::Invalid { what: "heading limit" });
        }
        Ok(())
    }
}

/// Finds the start state of a vehicle that moves. The [module](self) says how, and what the vehicle has to do.
///
/// Give it every [`SensorEvent`]. Then make a filter from the state that [`start`](Self::start) returns, and give that the
/// events. The first IMU interval of the filter has to follow on from the last one here.
///
/// `FIXES` is how many fixes it looks at, which are at least a second apart. Fewer take less memory and time, but the heading
/// then needs a harder push. It takes about 0.4 kB for each, and 3 kB for the rest. All the work is done when a start is asked for,
/// and it is always the same for the same number of fixes: ask once a second, not at every sample.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Length, MagneticFluxDensity};
/// use strapdown::uom::si::{acceleration, angular_velocity, length, magnetic_flux_density};
/// use strapdown::{
///     BiasSigmas, InsConfig, Micros, MovingAlignment, MovingAlignmentConfig, NavError, SensorEvent, StartState,
/// };
///
/// fn alignment(ins: InsConfig) -> Result<MovingAlignment, NavError> {
///     MovingAlignment::new(ins, MovingAlignmentConfig::new(BiasSigmas {
///         accel: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
///         gyro: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
///         baro: Length::new::<length::meter>(100.0),
///         mag: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
///     }))
/// }
///
/// /// The start, once the vehicle has moved enough to show its heading.
/// fn start(alignment: &mut MovingAlignment, events: &[SensorEvent]) -> Result<Option<StartState>, NavError> {
///     for event in events {
///         alignment.handle(event)?;
///     }
///     let now = events.last().map_or(Micros(0), |event| event.available_at);
///     Ok(alignment.start(now).ok())
/// }
/// ```
#[derive(Clone, Debug)]
pub struct MovingAlignment<const FIXES: usize = 32> {
    ins: InsConfig,
    config: MovingAlignmentConfig,
    /// The end of the newest IMU data.
    time: Option<Micros>,
    previous: Option<ImuIncrement>,
    recent: Recent,
    /// The oldest first. The empty ones are at the front.
    fixes: [Option<UsedFix>; FIXES],
    /// A fix from after the newest IMU data.
    waiting: Option<Aid>,
    /// The newest position of another source than GNSS.
    other_position: Option<(Micros, PositionFix)>,
    /// When a fix came that had no velocity.
    without_velocity: Option<Micros>,
    /// The newest height of the barometer in m, with its variance.
    baro_height: Option<(Micros, f64, f64)>,
}

/// A fix that the IMU data have reached.
#[derive(Clone, Copy, Debug)]
struct UsedFix {
    time: Micros,
    station: Station,
    /// The largest deviation of the position along any axis, and that along down, in m.
    position_sigmas: [f64; 2],
    persistent_speed_sigma: f64,
}

/// Where something was at one time, and how fast.
#[derive(Clone, Copy, Debug)]
pub(super) struct Aid {
    pub(super) time: Micros,
    pub(super) position: Vec3<Ecef, Position>,
    /// Along north, east and down, in m^2.
    pub(super) position_covariance: Matrix3<f64>,
    pub(super) velocity: Vec3<Ecef, LinearVelocity>,
    /// Along north, east and down, in (m/s)^2.
    pub(super) velocity_covariance: Matrix3<f64>,
    /// From the IMU to what the position is of and to what the velocity is of, along the axes of the body and in m.
    pub(super) lever_arms: [Vector3<f64>; 2],
    /// How far off the end of the second one may be, in m.
    pub(super) lever_sigma: f64,
    /// Velocity error shared across fixes, in m/s.
    pub(super) persistent_speed_sigma: f64,
    /// How the vehicle lies, if that is known.
    pub(super) attitude: Option<KnownAttitude>,
}

impl Aid {
    /// What a fix of GNSS says, or `None` if it has no height or no velocity.
    fn of_gnss(time: Micros, fix: &GnssFix, lever_arm: Vector3<f64>) -> Option<Self> {
        let to_ecef = Geodetic::from_ecef(&fix.position).ok()?.ned_to_ecef();
        let (velocity, velocity_covariance) = match &fix.velocity {
            FixVelocity::None => return None,
            FixVelocity::Full { velocity, covariance } => (*velocity, *covariance.si()),
            FixVelocity::Ground {
                north,
                east,
                covariance,
            } => {
                let mut padded = Matrix3::from_diagonal_element(UNKNOWN_CLIMB * UNKNOWN_CLIMB);
                padded.fixed_view_mut::<2, 2>(0, 0).copy_from(covariance.si());
                let velocity = Vec3::<Ned, _>::from_si(Vector3::new(north.value, east.value, 0.0));
                (to_ecef * velocity, padded)
            }
        };
        fix.has_height.then_some(Self {
            time,
            position: fix.position,
            position_covariance: *fix.position_covariance.si(),
            velocity,
            velocity_covariance,
            lever_arms: [lever_arm; 2],
            lever_sigma: 0.0,
            persistent_speed_sigma: 0.0,
            attitude: None,
        })
    }

    /// What another source says, whose position is from `age` seconds before its velocity.
    fn of_other(time: Micros, position: &PositionFix, age: f64, velocity: &VelocityFix) -> Option<Self> {
        let to_ecef = Geodetic::from_ecef(&position.position).ok()?.ned_to_ecef();
        let along_ecef = to_ecef * velocity.velocity;
        Some(Self {
            time,
            position: position.position + Vec3::from_si(along_ecef.si() * age),
            position_covariance: *position.covariance.si(),
            velocity: along_ecef,
            velocity_covariance: *velocity.covariance.si(),
            lever_arms: [*position.lever_arm.si(), *velocity.lever_arm.si()],
            lever_sigma: 0.0,
            persistent_speed_sigma: 0.0,
            attitude: None,
        })
    }

    /// The fix with the IMU data before it, at whose end the body turned with `rate` in rad/s.
    fn used(&self, since_last: stretch::Stretch, rate: &Vector3<f64>) -> Option<UsedFix> {
        let place = Geodetic::from_ecef(&self.position).ok()?;
        let to_ecef: Rot<Ned, Ecef> = place.ned_to_ecef();
        let turn = to_ecef.raw().to_rotation_matrix().into_inner();
        let variances = self.position_covariance.diagonal();
        let [to_position, to_velocity] = self.lever_arms;
        let swing_sigma = rate.norm() * self.lever_sigma;
        let by_swing = Matrix3::from_diagonal_element(swing_sigma * swing_sigma);
        Some(UsedFix {
            time: self.time,
            station: Station {
                since_last,
                velocity: self.velocity,
                covariance: turn * self.velocity_covariance * turn.transpose() + by_swing,
                position: self.position,
                lever_arm: to_position,
                swing: rate.cross(&to_velocity),
                attitude: self.attitude,
            },
            position_sigmas: [variances.max(), variances.z].map(libm::sqrt),
            persistent_speed_sigma: self.persistent_speed_sigma,
        })
    }
}

impl<const FIXES: usize> MovingAlignment<FIXES> {
    /// An alignment for a vehicle whose filter will have the settings `ins`. It uses the noise and the lever arm.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a number can't be used, and says which one.
    pub fn new(ins: InsConfig, config: MovingAlignmentConfig) -> Result<Self, NavError> {
        ins.check()?;
        config.check()?;
        Ok(Self {
            ins,
            config,
            time: None,
            previous: None,
            recent: Recent::new(Micros(0)),
            fixes: [None; FIXES],
            waiting: None,
            other_position: None,
            without_velocity: None,
            baro_height: None,
        })
    }

    /// Takes in one event.
    ///
    /// It uses the IMU, the fixes of the [source that is asked](self#where-the-velocity-comes-from) and the barometer. All
    /// others change nothing.
    ///
    /// # Errors
    ///
    /// The next good event is accepted after all of these.
    ///
    /// - [`NavError::NonFinite`] if the event holds a NaN or an infinity.
    /// - [`NavError::TimeMismatch`] if IMU data don't follow on from those before.
    /// - [`NavError::Invalid`] if an IMU interval is empty, or if a covariance of a fix can't be one.
    /// - [`NavError::NearEarthCentre`] if a fix is within 50 km of the Earth's centre.
    ///
    /// If it was an IMU sample, the alignment also starts over, because nobody knows what the vehicle did meanwhile.
    pub fn handle(&mut self, event: &SensorEvent) -> Result<(), NavError> {
        let time = event.measured_at;
        match &event.sample {
            SensorSample::Imu(increment) => return self.handle_imu(time, increment),
            SensorSample::ImuGap { .. } => self.start_over(),
            SensorSample::Gnss(fix) => return self.handle_gnss(time, fix),
            SensorSample::Position(fix) => {
                fix.check()?;
                if self.config.position_from == PositionOrigin::Other(fix.source) {
                    self.other_position = Some((time, *fix));
                }
            }
            SensorSample::Velocity(fix) => return self.handle_velocity(time, fix),
            SensorSample::Baro(sample) => return self.handle_baro(time, sample),
            SensorSample::SpareImu(_)
            | SensorSample::Airspeed(_)
            | SensorSample::Heading(_)
            | SensorSample::Mag(_)
            | SensorSample::Range(_)
            | SensorSample::Odometry(_)
            | SensorSample::WaterSpeed(_)
            | SensorSample::Custom(_) => {}
        }
        Ok(())
    }

    /// Takes the [position and the velocity](self#where-the-velocity-comes-from) from `origin` from now on. If that is another
    /// source than before, all fixes so far are forgotten.
    pub fn take_positions_from(&mut self, origin: PositionOrigin) {
        if self.config.position_from != origin {
            self.config.position_from = origin;
            self.forget_fixes();
        }
    }

    /// Where the position and the velocity come from at the moment.
    pub const fn position_from(&self) -> PositionOrigin {
        self.config.position_from
    }

    /// Forgets all measurements. The next IMU sample may begin at any time.
    pub fn start_over(&mut self) {
        self.time = None;
        self.previous = None;
        self.baro_height = None;
        self.forget_fixes();
    }

    /// The state of the vehicle at the end of the newest IMU data. `now` is the present time on the clock of the events.
    ///
    /// # Errors
    ///
    /// Returns what is still missing for it:
    ///
    /// - [`Missing::ImuData`] or [`Missing::ImuSilent`] without an IMU.
    /// - [`Missing::Fixes`], or [`Missing::Positions`] for another source, if there haven't been fixes for 5 s, if the last one is
    ///   more than 5 s old, or if one [is wrong](SensorProblem::DisagreesOnVelocity).
    /// - [`Missing::Velocities`] if the fixes have no velocity.
    /// - [`Missing::HeadingHidden`] until the vehicle has sped up, braked or turned enough.
    pub fn start(&self, now: Micros) -> Result<StartState, NotAligned> {
        self.search(now, &SEVERAL)
            .and_then(|start| is_known(start, &self.config))
            .map_err(NotAligned::because)
    }

    /// The start, however uncertain its heading is.
    pub(super) fn search(&self, now: Micros, needs: &Needs) -> Result<StartState, Missing> {
        let time = self.time.ok_or(Missing::ImuData)?;
        if now.since(time).is_some_and(|silence| silence > IMU_SILENCE) {
            return Err(Missing::ImuSilent { since: time });
        }
        let (first, last) = self.enough_fixes(now, needs)?;
        let imu = Uncertain::new(self.ins.noise, self.config.biases);
        let others = self.fixes.iter().flatten().skip(1).map(|fix| fix.station);
        let hidden = Missing::HeadingHidden {
            sigma: Angle::new::<radian>(ANY_HEADING),
        };
        let solution = solve(&first.station, &others, &imu).ok_or(hidden)?;
        let (nis, off) = solution.worst;
        if nis > MOST_OF_THREE {
            let off = Velocity::new::<meter_per_second>(off);
            return Err(self.missing_fixes(SensorProblem::DisagreesOnVelocity(off)));
        }
        let solution = solution.after(&self.recent.all(), &imu);
        self.state(time, last, &solution).map_err(|_| hidden)
    }

    /// The first and the last fix, if there are enough for a start.
    fn enough_fixes(&self, now: Micros, needs: &Needs) -> Result<(&UsedFix, &UsedFix), Missing> {
        let mut fixes = self.fixes.iter().flatten();
        let is_new = |time: Micros| now.since(time).is_none_or(|age| age <= HEARD_ENOUGH);
        let ends = fixes.next().zip(self.fixes.last().and_then(Option::as_ref));
        let Some((first, last)) = ends.filter(|(_, last)| is_new(last.time)) else {
            return Err(if self.without_velocity.is_some_and(is_new) {
                Missing::Velocities
            } else {
                self.missing_fixes(SensorProblem::Silent)
            });
        };
        let heard = last.time.since(first.time).unwrap_or(Micros(0));
        if heard < needs.heard || self.fixes.iter().flatten().count() < needs.fixes {
            return Err(self.missing_fixes(SensorProblem::HeardFor(heard)));
        }
        Ok((first, last))
    }

    /// What is missing if the source of the position has this problem.
    const fn missing_fixes(&self, problem: SensorProblem) -> Missing {
        match self.config.position_from {
            PositionOrigin::Gnss => Missing::Fixes(problem),
            PositionOrigin::Other(source) => Missing::Positions { source, problem },
            PositionOrigin::Stated(_) => Missing::Velocities,
        }
    }

    fn forget_fixes(&mut self) {
        self.fixes = [None; FIXES];
        self.waiting = None;
        self.other_position = None;
        self.without_velocity = None;
        self.recent = Recent::new(self.time.unwrap_or(Micros(0)));
    }

    fn handle_imu(&mut self, end: Micros, increment: &ImuIncrement) -> Result<(), NavError> {
        let follows = increment
            .check()
            .and_then(|()| self.check_time(end, increment.interval));
        if follows.is_err() {
            self.start_over();
        }
        increment.check()?;
        if self.time.is_none() {
            self.recent = Recent::new(Micros(end.0.saturating_sub(increment.interval.0)));
        }
        self.recent.add(
            &Motion::corrected(self.previous.as_ref(), increment),
            increment.interval,
        );
        self.previous = Some(*increment);
        self.time = Some(end);
        self.use_waiting();
        follows
    }

    /// Checks that IMU data follow on from those before.
    fn check_time(&self, end: Micros, interval: Micros) -> Result<(), NavError> {
        let expected = |start: Micros| Micros(start.0.saturating_add(interval.0));
        match self.time.map(expected) {
            Some(expected) if expected != end => Err(NavError::TimeMismatch { expected, found: end }),
            _ => Ok(()),
        }
    }

    fn handle_gnss(&mut self, time: Micros, fix: &GnssFix) -> Result<(), NavError> {
        fix.check()?;
        if self.config.position_from == PositionOrigin::Gnss {
            if fix.velocity == FixVelocity::None {
                self.without_velocity = Some(time);
            }
            if let Some(aid) = Aid::of_gnss(time, fix, *self.ins.gnss_lever_arm.si()) {
                self.wait_for_imu(aid);
            }
        }
        Ok(())
    }

    fn handle_velocity(&mut self, time: Micros, fix: &VelocityFix) -> Result<(), NavError> {
        fix.check()?;
        let is_asked = self.config.position_from == PositionOrigin::Other(fix.source);
        if let Some((measured_at, position)) = self.other_position.filter(|_| is_asked) {
            let age = time.as_seconds() - measured_at.as_seconds();
            if age.abs() <= TOGETHER.as_seconds()
                && let Some(aid) = Aid::of_other(time, &position, age, fix)
            {
                self.wait_for_imu(aid);
            }
        }
        Ok(())
    }

    fn handle_baro(&mut self, time: Micros, sample: &BaroSample) -> Result<(), NavError> {
        sample.check()?;
        if sample.has_height() {
            let height = pressure_height(sample.pressure)?;
            let sigma = height_deviation(height, sample.sigma)?.value;
            self.baro_height = Some((time, height.value, sigma * sigma));
        }
        Ok(())
    }

    /// Uses a fix as soon as there are IMU data from its time, unless it is too soon after the last one.
    pub(super) fn wait_for_imu(&mut self, aid: Aid) {
        let last = self.fixes.last().and_then(Option::as_ref).map(|fix| fix.time);
        let is_due = |last: Micros| aid.time.since(last).is_some_and(|gap| gap >= SPACING);
        if self.waiting.is_none() && last.is_none_or(is_due) {
            self.waiting = Some(aid);
            self.use_waiting();
        }
    }

    /// Uses the fix that waits, if the IMU data have reached it.
    fn use_waiting(&mut self) {
        let is_reached = |aid: &Aid| self.time.is_some() && aid.time <= self.recent.last_cut();
        let Some(aid) = self.waiting.filter(is_reached) else {
            return;
        };
        self.waiting = None;
        let Some((since_last, rate)) = self.recent.cut(aid.time) else {
            return;
        };
        if since_last.seconds > LONGEST_GAP.as_seconds() {
            self.fixes = [None; FIXES];
        }
        if let Some(used) = aid.used(since_last, &rate) {
            self.fixes.rotate_left(1);
            if let Some(newest) = self.fixes.last_mut() {
                *newest = Some(used);
            }
        }
    }

    /// Puts the parts together.
    fn state(&self, time: Micros, last: &UsedFix, solution: &Solution) -> Result<StartState, NavError> {
        let [attitude, velocity] = solution.covariances()?;
        let position = Vec3::<Ecef, Position>::from_si(solution.position);
        let place = Geodetic::from_ecef(&position)?;
        let height = place.height().value;
        let [gyro_sigma, accel_sigma] = solution.bias_deviations();
        let speed_sigma = libm::hypot(libm::sqrt(velocity.diagonal().max()), last.persistent_speed_sigma);
        let since = time.as_seconds() - last.time.as_seconds();
        let BiasSigmas { baro, mag, .. } = self.config.biases;
        let baro_height = self.baro_height.and_then(|(measured_at, measured, variance)| {
            let age = time.since(measured_at).filter(|age| *age <= TOGETHER)?;
            Some((measured, variance, age.as_seconds()))
        });
        let [largest, vertical] = last.position_sigmas;
        let (baro_bias, baro_sigma) = baro_height.map_or((0.0, baro.value), |(measured, variance, age)| {
            let down = (place.ned_to_ecef().inverse() * Vec3::<Ecef, LinearVelocity>::from_si(solution.velocity))
                .si()
                .z;
            let height_at_sample = height + down * age;
            let height_sigma = vertical + speed_sigma * age;
            (
                measured - height_at_sample,
                libm::sqrt(height_sigma * height_sigma + variance),
            )
        });
        Ok(StartState {
            time,
            position,
            velocity: Vec3::from_si(solution.velocity),
            attitude: Rot::from_raw(solution.attitude),
            biases: StartBiases {
                accel: Vec3::from_si(solution.biases.accel),
                gyro: Vec3::from_si(solution.biases.gyro),
                baro: Length::new::<meter>(baro_bias),
                ..StartBiases::default()
            },
            // One number holds for every direction, so it must cover the worst one.
            sigmas: StartSigmas {
                position: Length::new::<meter>(libm::hypot(largest, speed_sigma * since)),
                velocity: Velocity::new::<meter_per_second>(speed_sigma),
                tilt: Angle::new::<radian>(libm::sqrt(attitude.m11.max(attitude.m22))),
                heading: Angle::new::<radian>(libm::sqrt(attitude.m33)),
                accel_bias: Acceleration::new::<meter_per_second_squared>(accel_sigma),
                gyro_bias: AngularVelocity::new::<radian_per_second>(gyro_sigma),
                baro_bias: Length::new::<meter>(baro_sigma),
                mag_bias: mag,
            },
        })
    }
}

/// The start, if its heading is as good as it has to be.
fn is_known(start: StartState, config: &MovingAlignmentConfig) -> Result<StartState, Missing> {
    let sigma = start.sigmas.heading;
    if sigma <= config.heading_limit {
        return Ok(start);
    }
    let sigma = if sigma.value < ANY_HEADING {
        sigma
    } else {
        Angle::new::<radian>(ANY_HEADING)
    };
    Err(Missing::HeadingHidden { sigma })
}

impl<const FIXES: usize> Aligner for MovingAlignment<FIXES> {
    type Start = StartState;

    fn handle(&mut self, event: &SensorEvent) -> Result<(), NavError> {
        Self::handle(self, event)
    }

    fn start(&self, now: Micros) -> Result<StartState, NotAligned> {
        Self::start(self, now)
    }

    fn start_over(&mut self) {
        Self::start_over(self);
    }

    fn take_positions_from(&mut self, origin: PositionOrigin) {
        Self::take_positions_from(self, origin);
    }

    fn position_from(&self) -> PositionOrigin {
        Self::position_from(self)
    }

    /// None: a vehicle has to stand for its noise to be measured.
    fn excess_noise(&self) -> Option<(ImuId, ExcessNoise)> {
        None
    }
}

#[cfg(test)]
mod tests;
