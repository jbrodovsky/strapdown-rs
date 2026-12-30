//! One navigation filter for each IMU of a vehicle, and which of them to believe.

mod held;

use core::iter;

use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use uom::si::f64::{Angle, Length, Velocity};
use uom::si::{angle, velocity};

use crate::error::check_more_than_zero;
use crate::gnss::is_finite;
use crate::state::mechanize;
use crate::{
    AngularRate, Body, Covariance, Estimator, Geodetic, ImuId, ImuIncrement, LinearAcceleration, MeasurementReport,
    Micros, Motion, NavError, NavSolution, NavState15, Ned, Quantity, Rot, SensorEvent, SensorSample, StateLayout,
    StateRow, Vec3, earth_rate,
};
use held::{Held, PastCosts};

/// The most that one measurement adds to a cost, so that one wrong fix changes little.
const COST_LIMIT: f64 = 5.0;
/// For how many seconds a measurement counts in a cost.
const COST_MEMORY: f64 = 10.0;
/// How much worse than the best a filter may fit before another one takes the lead. The measurements of the last seconds
/// are then `exp(20)`, or 500 million, times as likely with the best one.
const MARGIN: f64 = 20.0;
/// The same while two IMUs contradict each other and there is no third. One of them is wrong then, so less has to show
/// which.
const MARGIN_IF_SPLIT: f64 = 3.0;
/// What is left of a difference between two filters when it isn't worth adding any more.
const BLENDED: f64 = 1e-3;

/// The settings of a [`RedundantIns`]. The [default](Self::default) suits a small aircraft.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RedundancyConfig {
    /// An IMU that has sent nothing for longer than this has failed. Until then, the solution goes on with the motion of
    /// its last sample. The default is 20 ms.
    pub longest_silence: Micros,
    /// How far an IMU may turn away from the others within the [`memory`](Self::memory) before it counts as wrong. This
    /// is about how wrong the attitude is when it is found out. The default is 3 degrees.
    pub angle_limit: Angle,
    /// The same for its velocity. The default is 0.5 m/s.
    ///
    /// IMUs that sit apart measure different accelerations when the vehicle turns, and this has to leave room for that:
    /// 0.5 m/s^2 with 2 cm between them at 5 rad/s.
    pub velocity_limit: Velocity,
    /// For how long a difference between the IMUs is remembered. One that lasts is found if it is more than the limit
    /// divided by this. The default is 1 s, so that these are 3 degrees per second and 0.5 m/s^2.
    pub memory: Micros,
    /// How long an IMU that has failed has to be good before it is believed again. The default is 10 s.
    pub probation: Micros,
    /// The time constant with which the solution goes over from one filter to another. The default is 1 s.
    pub blend: Micros,
    /// Whether the estimators that aren't selected [run a step or two behind](RedundantIns#the-longest-step), so that
    /// not all fuse a GNSS fix in the same step. The default is `false`.
    pub spread_fixes: bool,
}

impl Default for RedundancyConfig {
    fn default() -> Self {
        Self {
            longest_silence: Micros(20_000),
            angle_limit: Angle::new::<angle::degree>(3.0),
            velocity_limit: Velocity::new::<velocity::meter_per_second>(0.5),
            memory: Micros(1_000_000),
            probation: Micros(10_000_000),
            blend: Micros(1_000_000),
            spread_fixes: false,
        }
    }
}

impl RedundancyConfig {
    fn check(&self) -> Result<(), NavError> {
        check_more_than_zero(self.angle_limit.value, "angle limit between imus")?;
        check_more_than_zero(self.velocity_limit.value, "velocity limit between imus")?;
        let times = [self.longest_silence, self.memory, self.blend];
        if times.contains(&Micros(0)) {
            return Err(NavError::Invalid {
                what: "time in the settings of a redundant ins",
            });
        }
        Ok(())
    }
}

/// Why a [`RedundantIns`] doesn't believe an IMU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImuTrouble {
    /// It has sent nothing usable for [too long](RedundancyConfig::longest_silence).
    Silent,
    /// It says something else than most of the others.
    Disagrees,
}

/// Navigates with several IMUs at once: a filter for each, and a choice between them.
///
/// Each of the estimators is a whole one, usually an [`Ins`](crate::Ins). It gets the samples of its own IMU, and
/// everything else that the vehicle measures. The [solution](Self::solution) is that of one of them, the
/// [selected](Self::selected) one. If its IMU fails, another one takes over. PX4 does the same with its EKF2.
///
/// The samples of the first IMU are [`SensorSample::Imu`], and those of the others [`SensorSample::SpareImu`]. So a
/// vehicle with one IMU needs nothing of this, and an estimator that knows of one IMU works with the data of a vehicle that
/// has several.
///
/// # Axes
///
/// The samples of every IMU have to be along the axes of the [body](Body), however it is mounted. The IMUs are compared
/// axis by axis, and the solution goes from one to another. [`SpareImuSample`](crate::SpareImuSample#axes) shows how to turn
/// them. One whose axes are a few degrees off can already count as wrong: 3 degrees are 0.5 m/s^2 of gravity.
///
/// # When another one takes over
///
/// - **An IMU is silent** for [too long](RedundancyConfig::longest_silence).
/// - **An IMU disagrees with the others.** Each one's turn rate and specific force, without the biases that its filter has
///   found, are added up over the [last second](RedundancyConfig::memory) or so. One that is too far from the median is
///   wrong. This takes three that work. It finds sudden failures within a few samples.
/// - **A filter fits the measurements far worse than another.** This also finds what develops slowly, and it is all that
///   there is with two IMUs. Its cost is half the sum of the [NIS](MeasurementReport::nis) of the last 10 s or so, of which
///   one measurement adds at most 5. Another takes over if its cost is lower by 20, or by 3 while two IMUs disagree and
///   there is no third.
///
/// There is no way back just because the first is good again: nothing changes without a reason. An IMU that has failed
/// is believed again after it has been good for a [while](RedundancyConfig::probation).
///
/// **An error that all IMUs share isn't found**, such as one of temperature or vibration, nor one of GNSS. All filters get
/// the same fixes.
///
/// # No jump
///
/// Two filters never agree exactly. When another takes over, the solution stays where it is, and the difference fades
/// away with a [time constant](RedundancyConfig::blend). Until then, the stated covariance includes it.
///
/// # Time
///
/// The present is given to [`advance`](Self::advance), as a [`PlanarNavigator`](crate::PlanarNavigator) needs it too. The
/// solution is then for that time, whichever IMU has sent a sample by then, and [`rate`](Self::rate) says how fast the
/// vehicle turns. Without a call of it, the solution is for the end of the newest sample of the selected IMU.
///
/// A sample that is lost needs no [`ImuGap`](SensorSample::ImuGap): the next one of its IMU shows the hole.
///
/// This costs as much time and memory as all the estimators together.
///
/// # The longest step
///
/// A GNSS fix is what an estimator needs the longest for, and all of them fuse it in the same step. On a
/// microcontroller, that step can take longer than the time until the next sample. With
/// [`RedundancyConfig::spread_fixes`], only the selected estimator takes in each event as it comes. The next one runs one
/// sample of its IMU behind, and the third one two, and each takes in a measurement only when one sample more than
/// that has come after it. Each still gets its events in their order, so it calculates the same as without this, only
/// a few steps later. That holds for an [`Ins`](crate::Ins) with a delayed horizon too, which fuses a fix some time
/// after it came.
///
/// - **No other estimator fuses a fix in the same turn of the loop as the selected one,** whether the loop hands over
///   its fix before the samples of the turn or after them. With three, the two spares are a turn apart as well if the
///   loop keeps to one order. They can meet only if a fix is handed over between the samples of their two IMUs.
/// - **The IMUs are compared as their samples come,** so a failure is found as fast as without this.
/// - **An estimator that takes over catches up** with its next event. Until then, its solution is
///   [carried on](Self#time) with the last sample of its IMU.
/// - **How well two estimators fit the measurements** is compared at the time of the one that is behind.
/// - **Eight events can wait for an estimator.** If more come, it takes in the oldest ones early.
///
/// # Examples
///
/// ```
/// use strapdown::estimate::covariance::Dense;
/// use strapdown::estimate::gaussian::Ekf;
/// use strapdown::{
///     Estimator, ImuId, Ins, InsConfig, NavError, NavState15, RedundancyConfig, RedundantIns, StartState,
/// };
///
/// type Filter = Ekf<NavState15<f64>>;
///
/// fn with_three_imus(start: &StartState, config: InsConfig) -> Result<impl Estimator, NavError> {
///     let filter: Filter = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
///     let ins = Ins::new(filter, start.time, config)?;
///     let redundant = RedundantIns::new(ins.clone(), [ins.clone(), ins], RedundancyConfig::default())?;
///     assert_eq!(redundant.selected(), ImuId::FIRST);
///     Ok(redundant)
/// }
/// ```
#[derive(Clone, Debug)]
pub struct RedundantIns<I, const SPARES: usize> {
    first: Lane<I>,
    spares: [Lane<I>; SPARES],
    selected: ImuId,
    switches: u32,
    /// Whether two IMUs are left and contradict each other.
    is_split: bool,
    /// How far the solution was from that of the selected filter when that took over.
    offset: Option<Offset>,
    /// The time of the last [`advance`](Estimator::advance).
    advanced_to: Micros,
    config: RedundancyConfig,
}

/// An IMU and its estimator.
#[derive(Clone, Debug)]
struct Lane<I> {
    estimator: I,
    /// How far its IMU data have come.
    data_end: Micros,
    newest: Option<ImuIncrement>,
    /// What the estimator last said of the IMU.
    gyro_bias: Vec3<Body, AngularRate>,
    accel_bias: Vec3<Body, LinearAcceleration>,
    /// The Earth's rotation along the axes of the body when the estimator took in the last measurement. That is good
    /// enough: it is 0.004 degrees per second.
    earth_rate: Vec3<Body, AngularRate>,
    motion: RecentMotion,
    /// Whether samples have come since the IMUs were compared last.
    is_new: bool,
    /// Half the sum of the NIS of the last measurements.
    cost: f64,
    trouble: Option<ImuTrouble>,
    /// The last time that something was wrong.
    troubled_at: Micros,
    /// What the estimator takes in later, if it runs behind.
    held: Held,
    /// Until when the IMU has sent samples, if the estimator runs behind them.
    heard_end: Micros,
    /// The costs after its last samples, if it runs behind.
    past_costs: PastCosts,
}

/// The sum of what an IMU measured, of which the older parts fade away.
#[derive(Clone, Copy, Debug, Default)]
struct RecentMotion {
    /// In radians.
    angle: Vector3<f64>,
    /// In m/s.
    velocity: Vector3<f64>,
    /// Whether samples are missing in it.
    has_hole: bool,
}

/// The difference between two solutions, from the new one to the old one. In SI units, along the Earth-fixed axes.
#[derive(Clone, Copy, Debug)]
struct Offset {
    since: Micros,
    position: Vector3<f64>,
    velocity: Vector3<f64>,
    turn: Vector3<f64>,
}

impl<I: Estimator, const SPARES: usize> RedundantIns<I, SPARES> {
    /// An estimator for the [first](ImuId::FIRST) IMU and those for the spare ones, in the order of their numbers. The
    /// first one is selected.
    ///
    /// Each should start with what its own IMU shows, above all with the bias of its own gyroscope. A
    /// [`RedundantAlignment`](crate::RedundantAlignment) finds that. The IMUs needn't measure at the same moments, so
    /// neither do the starts have to be for the same one.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] or [`NavError::NonFinite`] if a limit or a time in `config` isn't more than zero, and
    /// [`NavError::TimeMismatch`] if an estimator starts earlier than another one by more than the
    /// [longest silence](RedundancyConfig::longest_silence).
    pub fn new(first: I, spares: [I; SPARES], config: RedundancyConfig) -> Result<Self, NavError> {
        config.check()?;
        let first = Lane::new(first);
        let spares = spares.map(Lane::new);
        let newest = spares
            .iter()
            .map(|spare| spare.data_end)
            .fold(first.data_end, Micros::max);
        let is_late = |lane: &&Lane<I>| lane.is_silent(newest, config.longest_silence);
        if let Some(late) = iter::once(&first).chain(&spares).find(is_late) {
            return Err(NavError::TimeMismatch {
                expected: newest,
                found: late.data_end,
            });
        }
        Ok(Self {
            advanced_to: newest,
            first,
            spares,
            selected: ImuId::FIRST,
            switches: 0,
            is_split: false,
            offset: None,
            config,
        })
    }

    /// The IMU whose estimator gives the solution.
    pub const fn selected(&self) -> ImuId {
        self.selected
    }

    /// How often another estimator has taken over.
    pub const fn switches(&self) -> u32 {
        self.switches
    }

    /// Why `imu` isn't believed. `None` if it is, or if there is no such IMU.
    pub fn trouble(&self, imu: ImuId) -> Option<ImuTrouble> {
        self.lane(imu)?.trouble
    }

    /// How many IMUs are believed.
    pub fn working(&self) -> usize {
        self.lanes().filter(|(_, lane)| lane.trouble.is_none()).count()
    }

    /// The states of all filters, if each has those in `layout`. A filter has the states of its own IMU, so an
    /// [index](StateRow::index) counts within that filter.
    pub fn states(&self, layout: StateLayout) -> impl Iterator<Item = (ImuId, StateRow)> {
        self.lanes()
            .flat_map(move |(imu, _)| layout.states().map(move |state| (imu, state)))
    }

    /// The estimator of `imu`, or `None` if there is no such IMU.
    ///
    /// If the estimators are [borrowed](Estimator#impl-Estimator-for-&mut+I), `I` is `&mut` an estimator, and this is a
    /// reference to that. Its functions can be called on it all the same.
    pub fn estimator(&self, imu: ImuId) -> Option<&I> {
        self.lane(imu).map(|lane| &lane.estimator)
    }

    fn lanes(&self) -> impl Iterator<Item = (ImuId, &Lane<I>)> + Clone {
        (0..=u8::MAX)
            .map(ImuId)
            .zip(iter::once(&self.first).chain(&self.spares))
    }

    fn lanes_mut(&mut self) -> impl Iterator<Item = (ImuId, &mut Lane<I>)> {
        (0..=u8::MAX)
            .map(ImuId)
            .zip(iter::once(&mut self.first).chain(&mut self.spares))
    }

    fn lane(&self, imu: ImuId) -> Option<&Lane<I>> {
        self.lanes().find_map(|(id, lane)| (id == imu).then_some(lane))
    }

    fn selected_lane(&self) -> &Lane<I> {
        self.lane(self.selected).unwrap_or(&self.first)
    }

    /// The estimator of `imu` takes in a sample.
    fn take_in_sample(
        &mut self,
        imu: ImuId,
        event: &SensorEvent,
        increment: &ImuIncrement,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let is_selected = imu == self.selected;
        let memory = self.config.memory.as_seconds();
        let lag = self.lag(imu);
        let Some((_, lane)) = self.lanes_mut().find(|(id, _)| *id == imu) else {
            return Err(NavError::Invalid { what: "imu number" });
        };
        let mut report = |one| {
            if is_selected {
                report(one);
            }
        };
        let outcome = match lag {
            None => lane.take_in_sample(event, increment, memory, &mut report),
            Some(lag) => {
                let sample = SensorSample::Imu(*increment);
                lane.take_in_behind(&SensorEvent { sample, ..*event }, lag, memory, &mut report)
            }
        };
        let newest = self.lanes().map(|(_, lane)| lane.heard_until()).max();
        self.look_for_silence(newest.unwrap_or_default());
        self.compare();
        self.select();
        outcome
    }

    /// How many samples of its IMU the estimator of `imu` runs behind: none if it is selected, and one more for each
    /// other. `None` if the [fixes aren't spread](RedundancyConfig::spread_fixes).
    fn lag(&self, imu: ImuId) -> Option<usize> {
        if !self.config.spread_fixes {
            return None;
        }
        let ahead = self.lanes().take_while(|(id, _)| *id != imu);
        let others_ahead = ahead.filter(|(id, _)| *id != self.selected).count();
        Some(if imu == self.selected {
            0
        } else {
            others_ahead.saturating_add(1)
        })
    }

    /// Every estimator gets an event that isn't of an IMU. The reports and the error are those of the selected one.
    fn give_to_each(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let selected = self.selected;
        let memory = self.config.memory.as_seconds();
        let is_spread = self.config.spread_fixes;
        let mut outcome = Ok(());
        let mut others: usize = 0;
        for (imu, lane) in self.lanes_mut() {
            let is_selected = imu == selected;
            others = others.saturating_add(usize::from(!is_selected));
            let lag = if is_selected { 0 } else { others };
            let mut report = |one| {
                if is_selected {
                    report(one);
                }
            };
            let done = if is_spread {
                lane.take_in_behind(event, lag, memory, &mut report)
            } else {
                lane.take_in_measurement(event, &mut report)
            };
            if is_selected {
                outcome = done;
            }
        }
        self.select();
        outcome
    }

    /// Every estimator takes in what waits for it, and then all that it still has to fuse. The reports and the error
    /// are those of the selected one.
    fn finish_each(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let selected = self.selected;
        let mut outcome = Ok(());
        for (imu, lane) in self.lanes_mut() {
            let is_selected = imu == selected;
            let mut report = |one| {
                if is_selected {
                    report(one);
                }
            };
            let caught_up = lane.catch_up(&mut report);
            let finished = lane.act(&mut Estimator::finish, &mut report);
            lane.note_solution();
            if is_selected {
                outcome = caught_up.and(finished);
            }
        }
        self.select();
        outcome
    }

    /// Notes which IMUs are silent at the time `now`.
    fn look_for_silence(&mut self, now: Micros) {
        let longest = self.config.longest_silence;
        for (_, lane) in self.lanes_mut() {
            if lane.is_silent(now, longest) {
                lane.note_trouble(ImuTrouble::Silent, now);
            }
        }
    }

    /// Compares the IMUs once each has something new, but for those that are silent.
    fn compare(&mut self) {
        let is_waiting = |lane: &Lane<I>| !lane.is_new && lane.trouble != Some(ImuTrouble::Silent);
        if self.lanes().any(|(_, lane)| is_waiting(lane)) {
            return;
        }
        let references = self.lanes().filter(|(_, lane)| lane.is_reference());
        let count = references.clone().count();
        let usual = RecentMotion {
            angle: median(&references.clone().map(|(_, lane)| lane.motion.angle), count),
            velocity: median(&references.map(|(_, lane)| lane.motion.velocity), count),
            has_hole: false,
        };
        let config = self.config;
        // With two, each is half of the difference away from the middle.
        self.is_split = count == 2
            && (self.lanes()).any(|(_, lane)| lane.is_reference() && lane.motion.is_far(&usual, &config, 2.0));
        // If none is believed, any that sends something is better than nothing.
        let probation = if self.working() > 0 {
            config.probation
        } else {
            Micros(0)
        };
        for (_, lane) in self.lanes_mut().filter(|(_, lane)| lane.is_new) {
            lane.is_new = false;
            if lane.motion.has_hole {
                lane.motion = usual;
            }
            lane.judge(&usual, count, &RedundancyConfig { probation, ..config });
        }
    }

    /// Lets another estimator take over if there is a reason.
    fn select(&mut self) {
        let present = self.selected_lane();
        let rank = |lane: &Lane<I>| match lane.trouble {
            None => 0,
            Some(ImuTrouble::Disagrees) => 1,
            Some(ImuTrouble::Silent) => 2,
        };
        // If some run behind, all are compared at the time of the one that is furthest behind, where all have had the
        // same measurements.
        let common = self.lanes().map(|(_, lane)| lane.data_end).min().unwrap_or_default();
        let is_spread = self.config.spread_fixes;
        let cost = |lane: &Lane<I>| {
            if is_spread {
                lane.past_costs.at(common)
            } else {
                lane.cost
            }
        };
        let better = |(_, one): &(ImuId, &Lane<I>), (_, other): &(ImuId, &Lane<I>)| {
            rank(one).cmp(&rank(other)).then(cost(one).total_cmp(&cost(other)))
        };
        let Some((best, lane)) = self.lanes().min_by(better) else {
            return;
        };
        let margin = if self.is_split { MARGIN_IF_SPLIT } else { MARGIN };
        let fits_better = self.cost_above(present, lane) > margin;
        let is_better = rank(lane) < rank(present) || rank(lane) == rank(present) && fits_better;
        if best != self.selected && is_better {
            self.switch_to(best);
        }
    }

    /// How much more fitting the measurements has cost `one` than `other`. If one of them runs behind, they are compared
    /// at the time of that one, where both have had the same measurements.
    fn cost_above(&self, one: &Lane<I>, other: &Lane<I>) -> f64 {
        if !self.config.spread_fixes {
            return one.cost - other.cost;
        }
        let common = one.data_end.min(other.data_end);
        one.past_costs.at(common) - other.past_costs.at(common)
    }

    fn switch_to(&mut self, imu: ImuId) {
        // Both for the same time, so that the way flown in between is no part of the difference. That also keeps the time
        // of the solution from going back.
        let behind = self.solution().time;
        let time = self.lane(imu).map_or(behind, |lane| lane.data_end.max(behind));
        self.advanced_to = time;
        let before = self.solution();
        self.selected = imu;
        self.switches = self.switches.saturating_add(1);
        self.offset = Offset::between(&self.selected_lane().solution_at(time), &before);
    }
}

impl<I: Estimator> Lane<I> {
    fn new(estimator: I) -> Self {
        let start = estimator.solution();
        let mut lane = Self {
            estimator,
            data_end: start.time,
            newest: None,
            gyro_bias: start.gyro_bias,
            accel_bias: start.accel_bias,
            earth_rate: Vec3::zeros(),
            motion: RecentMotion::default(),
            is_new: false,
            cost: 0.0,
            trouble: None,
            troubled_at: start.time,
            held: Held::new(),
            heard_end: start.time,
            past_costs: PastCosts::new(start.time),
        };
        lane.note_solution();
        lane
    }

    /// The estimator does `act`, and what it reports is added to the cost.
    fn act(
        &mut self,
        act: &mut impl FnMut(&mut I, &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError>,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let Self { estimator, cost, .. } = self;
        act(estimator, &mut |one| {
            if let Some(nis) = one.nis {
                // A NaN costs the most as well.
                *cost += (0.5 * nis).min(COST_LIMIT);
            }
            report(one);
        })
    }

    /// An event has come for an estimator that runs `lag` samples of its IMU behind. It goes behind those that wait, and
    /// the estimator takes in the oldest ones while more than `lag` samples wait.
    ///
    /// So a measurement waits until one sample more than `lag` has come after it. However the samples and the
    /// measurements of a turn of the loop are ordered, it is then taken in a turn later than by the selected estimator,
    /// which takes in everything as it comes.
    ///
    /// A sample comes as [`SensorSample::Imu`] here, also that of a spare IMU.
    fn take_in_behind(
        &mut self,
        event: &SensorEvent,
        lag: usize,
        memory: f64,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        if let SensorSample::Imu(increment) = event.sample {
            self.hear(event.measured_at, &increment, memory);
        }
        if lag == 0 && self.held.is_empty() {
            return self.take_in_event(event, report);
        }
        let mut outcome = Ok(());
        let mut waiting = *event;
        while let Err(back) = self.held.push(waiting) {
            // There is no room for it, so the oldest one doesn't wait any longer.
            let done = self.take_in_oldest(report);
            outcome = outcome.and(done);
            waiting = back;
        }
        while self.held.samples() > lag || lag == 0 && self.held.starts_with_a_measurement() {
            let done = self.take_in_oldest(report);
            outcome = outcome.and(done);
        }
        outcome
    }

    /// Takes in all that waits.
    fn catch_up(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let mut outcome = Ok(());
        while self.held.samples() > 0 || self.held.starts_with_a_measurement() {
            let done = self.take_in_oldest(report);
            outcome = outcome.and(done);
        }
        outcome
    }

    /// The estimator takes in the oldest event that waits.
    fn take_in_oldest(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let Some(event) = self.held.pop() else {
            return Ok(());
        };
        self.take_in_event(&event, report)
    }

    /// The estimator takes in an event that has waited, or that needn't.
    fn take_in_event(
        &mut self,
        event: &SensorEvent,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        match event.sample {
            SensorSample::Imu(increment) => {
                let taken_in = self.give_sample(event, &increment, report);
                self.fade_cost(&increment);
                // Noted with a sample only: a measurement that follows it may still wait in another estimator, and counts
                // from the next sample on in all of them.
                self.past_costs.note(self.data_end, self.cost);
                taken_in
            }
            _ => self.take_in_measurement(event, report),
        }
    }

    /// The estimator takes in an event that isn't of an IMU.
    fn take_in_measurement(
        &mut self,
        event: &SensorEvent,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let done = self.act(&mut |estimator, report| estimator.handle(event, report), report);
        self.note_solution();
        done
    }

    /// Notes a sample that ends at `end` for the comparison of the IMUs, before the estimator takes it in.
    fn hear(&mut self, end: Micros, increment: &ImuIncrement, memory: f64) {
        if end <= self.heard_end {
            return;
        }
        let start = end.since(increment.interval);
        if start.is_some_and(|start| start > self.heard_end) {
            self.motion.has_hole = true;
        }
        self.heard_end = end;
        self.newest = Some(*increment);
        self.is_new = true;
        self.add_motion(increment, memory);
    }

    /// Until when its IMU has sent samples, also those that the estimator hasn't taken in yet.
    fn heard_until(&self) -> Micros {
        self.heard_end.max(self.data_end)
    }

    /// Takes in a sample, after a gap if one before it is missing.
    fn take_in_sample(
        &mut self,
        event: &SensorEvent,
        increment: &ImuIncrement,
        memory: f64,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let before = self.data_end;
        let start = event.measured_at.since(increment.interval);
        if start.is_some_and(|start| start > before) {
            self.motion.has_hole = true;
        }
        let taken_in = self.give_sample(event, increment, report);
        if self.data_end > before && taken_in.is_ok() {
            self.newest = Some(*increment);
            self.is_new = true;
            self.add_motion(increment, memory);
            self.fade_cost(increment);
        }
        taken_in
    }

    /// The estimator takes in a sample, after a gap if one before it is missing.
    fn give_sample(
        &mut self,
        event: &SensorEvent,
        increment: &ImuIncrement,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let before = self.data_end;
        let start = event.measured_at.since(increment.interval);
        let bridged = start.filter(|start| *start > before).map_or(Ok(()), |until| {
            let sample = SensorSample::ImuGap { until };
            self.take_in(before, event.available_at, sample, until, report)
        });
        let sample = SensorSample::Imu(*increment);
        let taken_in = self.take_in(event.measured_at, event.available_at, sample, event.measured_at, report);
        bridged.and(taken_in)
    }

    /// The estimator takes in IMU data or a gap that last until `end`.
    fn take_in(
        &mut self,
        measured_at: Micros,
        available_at: Micros,
        sample: SensorSample,
        end: Micros,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let event = SensorEvent {
            measured_at,
            available_at,
            sample,
        };
        let taken_in = self.act(&mut |estimator, report| estimator.handle(&event, report), report);
        self.data_end = match (taken_in, sample) {
            (Ok(()), _) => end,
            // It says where the data have to go on.
            (Err(NavError::TimeMismatch { expected, .. }), SensorSample::Imu(sample)) => {
                expected.since(sample.interval).unwrap_or(self.data_end)
            }
            (Err(NavError::TimeMismatch { expected, .. }), _) => expected,
            // If only a step of its filter failed, it has taken in the data all the same.
            _ => self.data_end.max(self.estimator.solution().time),
        };
        taken_in
    }

    fn add_motion(&mut self, increment: &ImuIncrement, memory: f64) {
        let time = increment.interval.as_time();
        let seconds = increment.interval.as_seconds();
        self.motion.fade(seconds / memory);
        self.motion.angle += (increment.angle - self.gyro_bias * time).si();
        self.motion.velocity += (increment.velocity - self.accel_bias * time).si();
    }

    /// Forgets a part of the cost, as much as fits the time of a sample.
    fn fade_cost(&mut self, increment: &ImuIncrement) {
        self.cost *= (1.0 - increment.interval.as_seconds() / COST_MEMORY).max(0.0);
    }

    /// Keeps what the estimator says of the IMU. Only a measurement changes that, so this isn't needed after a sample.
    fn note_solution(&mut self) {
        let solution = self.estimator.solution();
        self.gyro_bias = solution.gyro_bias;
        self.accel_bias = solution.accel_bias;
        self.earth_rate = solution.attitude.inverse() * earth_rate();
    }

    fn is_silent(&self, now: Micros, longest: Micros) -> bool {
        now.since(self.heard_until()).is_some_and(|silence| silence > longest)
    }

    /// Whether the others are held against this one.
    const fn is_reference(&self) -> bool {
        self.trouble.is_none() && !self.motion.has_hole
    }

    const fn note_trouble(&mut self, trouble: ImuTrouble, now: Micros) {
        self.trouble = Some(trouble);
        self.troubled_at = now;
    }

    /// Compares it with what is `usual` among `count` others that are believed.
    fn judge(&mut self, usual: &RecentMotion, count: usize, config: &RedundancyConfig) {
        // Two that contradict each other don't show which one is wrong. For one that isn't believed, a single good one
        // is enough to go by.
        let can_tell = count > 2 || self.trouble.is_some() && count > 0;
        if can_tell && self.motion.is_far(usual, config, 1.0) {
            self.note_trouble(ImuTrouble::Disagrees, self.data_end);
        }
        let good_for = self.data_end.since(self.troubled_at).unwrap_or_default();
        if good_for >= config.probation {
            self.trouble = None;
        }
    }

    /// The solution at `time`, which is a little later than its own at most.
    fn solution_at(&self, time: Micros) -> NavSolution {
        let solution = self.estimator.solution();
        let ahead = time.since(solution.time).filter(|ahead| *ahead > Micros(0));
        let Some((ahead, newest)) = ahead.zip(self.newest) else {
            return solution;
        };
        let part = ahead.as_seconds() / newest.interval.as_seconds();
        let motion = Motion::corrected(
            None,
            &ImuIncrement {
                angle: newest.angle * part,
                velocity: newest.velocity * part,
                interval: ahead,
            },
        );
        let state = NavState15::<f64>::new(solution.position, solution.velocity, solution.attitude)
            .with_biases(solution.accel_bias, solution.gyro_bias);
        let state = mechanize(&state, &motion);
        NavSolution {
            time,
            position: state.position,
            velocity: state.velocity,
            attitude: state.attitude,
            ..solution
        }
    }
}

impl RecentMotion {
    /// Forgets this `part` of it.
    fn fade(&mut self, part: f64) {
        let kept = (1.0 - part).max(0.0);
        self.angle *= kept;
        self.velocity *= kept;
    }

    /// Whether `times` the difference from `other` is above a limit. A NaN is.
    fn is_far(&self, other: &Self, config: &RedundancyConfig, times: f64) -> bool {
        let angle = (self.angle - other.angle).norm() * times;
        let velocity = (self.velocity - other.velocity).norm() * times;
        let is_near = angle <= config.angle_limit.value && velocity <= config.velocity_limit.value;
        !is_near
    }
}

impl Offset {
    /// From `new` to `old`. `None` if one of the two isn't finite.
    fn between(new: &NavSolution, old: &NavSolution) -> Option<Self> {
        let offset = Self {
            since: new.time,
            position: *(old.position - new.position).si(),
            velocity: *(old.velocity - new.velocity).si(),
            turn: (old.attitude.raw() * new.attitude.raw().inverse()).scaled_axis(),
        };
        let parts = [offset.position, offset.velocity, offset.turn];
        parts.iter().all(is_finite).then_some(offset)
    }

    /// `solution` with what is left of the difference at its time, which fades with the time constant `blend`.
    fn add_to(&self, solution: &NavSolution, blend: Micros) -> NavSolution {
        let age = solution.time.since(self.since).unwrap_or_default();
        let left = libm::exp(-age.as_seconds() / blend.as_seconds());
        let Ok(place) = Geodetic::from_ecef(&solution.position) else {
            return *solution;
        };
        if left < BLENDED {
            return *solution;
        }
        let to_ned = place.ned_to_ecef().inverse();
        let [position, velocity, turn] = [self.position, self.velocity, self.turn].map(|part| part * left);
        let along_ned = |part: Vector3<f64>| to_ned.raw() * part;
        NavSolution {
            position: solution.position + Vec3::from_si(position),
            velocity: solution.velocity + Vec3::from_si(velocity),
            attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(turn) * solution.attitude.raw()),
            position_covariance: widened(&solution.position_covariance, &along_ned(position)),
            velocity_covariance: widened(&solution.velocity_covariance, &along_ned(velocity)),
            attitude_covariance: widened(&solution.attitude_covariance, &along_ned(turn)),
            ..*solution
        }
    }
}

impl<I: Estimator, const SPARES: usize> Estimator for RedundantIns<I, SPARES> {
    /// Gives a sample of an IMU to its estimator, and any other event to each of them. `report` gets the reports of the
    /// selected one.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if there is no IMU with the number of a sample. Otherwise, the error is that of the
    /// estimator of this IMU, or that of the selected one for any other event.
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        match event.sample {
            SensorSample::Imu(increment) => self.take_in_sample(ImuId::FIRST, event, &increment, report),
            SensorSample::SpareImu(sample) if sample.imu == ImuId::FIRST => {
                Err(NavError::Invalid { what: "imu number" })
            }
            SensorSample::SpareImu(sample) => self.take_in_sample(sample.imu, event, &sample.increment, report),
            // The next sample shows it.
            SensorSample::ImuGap { .. } => Ok(()),
            _ => self.give_to_each(event, report),
        }
    }

    fn solution(&self) -> NavSolution {
        let lane = self.selected_lane();
        let solution = lane.solution_at(self.advanced_to);
        self.offset
            .map_or(solution, |offset| offset.add_to(&solution, self.config.blend))
    }

    /// Moves the solution on to `now`, and finds the IMUs that are silent.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NoMotion`] if all of them are.
    fn advance(&mut self, now: Micros) -> Result<(), NavError> {
        self.look_for_silence(now);
        self.select();
        let lane = self.selected_lane();
        if lane.is_silent(now, self.config.longest_silence) {
            return Err(NavError::NoMotion { since: lane.data_end });
        }
        self.advanced_to = self.advanced_to.max(now);
        Ok(())
    }

    fn finish(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.finish_each(report)
    }

    fn lasting_position_error(&self) -> [Length; 3] {
        self.selected_lane().estimator.lasting_position_error()
    }

    /// The turn rate that the selected IMU measured last, without its bias. Zero before its first sample.
    fn rate(&self) -> Option<Vec3<Body, AngularRate>> {
        let lane = self.selected_lane();
        let rate = lane.newest.map_or_else(Vec3::zeros, |sample| {
            sample.angle / sample.interval.as_time() - lane.gyro_bias - lane.earth_rate
        });
        Some(rate)
    }

    fn goes_by_imu(&self) -> bool {
        true
    }
}

/// The median of each component of the `count` vectors. Zero if there is none.
fn median(vectors: &(impl Iterator<Item = Vector3<f64>> + Clone), count: usize) -> Vector3<f64> {
    let middle = |component: fn(&Vector3<f64>) -> f64| {
        let values = vectors.clone().map(|vector| component(&vector));
        let last = count.saturating_sub(1);
        f64::midpoint(nth_smallest(&values, last / 2), nth_smallest(&values, count / 2))
    };
    Vector3::new(
        middle(|vector| vector.x),
        middle(|vector| vector.y),
        middle(|vector| vector.z),
    )
}

/// The value that `rank` others come before in order. Zero if there are too few.
fn nth_smallest(values: &(impl Iterator<Item = f64> + Clone), rank: usize) -> f64 {
    let is_it = |value: &f64| {
        let below = values.clone().filter(|other| other < value).count();
        let up_to = values.clone().filter(|other| other <= value).count();
        (below..up_to).contains(&rank)
    };
    values.clone().find(is_it).unwrap_or_default()
}

/// `covariance` with the square of a known error, along the same axes.
fn widened<Q: Quantity>(covariance: &Covariance<Ned, Q>, error: &Vector3<f64>) -> Covariance<Ned, Q> {
    let square: Matrix3<f64> = error * error.transpose();
    Covariance::from_si(covariance.si() + square)
}

#[cfg(test)]
mod tests;
