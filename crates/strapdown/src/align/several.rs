//! The start state of a vehicle with several IMUs.

use core::iter;

use nalgebra::Matrix3;

use super::rest::beyond_doubt;
use super::{Alignment, ExcessNoise, Missing, NotAligned, PositionOrigin};
use crate::{
    Body, ImuId, ImuTrouble, InsNoise, LinearAcceleration, Micros, NavError, NavSolution, SensorEvent, SensorSample,
    StartState, Vec3,
};

/// What finds the start of a vehicle at rest: an [`Alignment`] for one IMU, or a [`RedundantAlignment`] for several.
///
/// A program that is generic over this works for both.
pub trait Aligner {
    /// What the estimator begins with. As a [`StartState`], it is that of the first IMU.
    type Start: AsRef<StartState>;

    /// Takes in one event, as [`Alignment::handle`] does.
    ///
    /// # Errors
    ///
    /// Returns a [`NavError`] if the event can't be used. The next good one is accepted.
    fn handle(&mut self, event: &SensorEvent) -> Result<(), NavError>;

    /// The start at the end of the newest IMU data. `now` is the present time on the clock of the events.
    ///
    /// # Errors
    ///
    /// Returns all that is still missing for it.
    fn start(&self, now: Micros) -> Result<Self::Start, NotAligned>;

    /// Forgets all measurements, as [`Alignment::start_over`] does.
    fn start_over(&mut self);

    /// Starts over after a run that ended with the solution `end`.
    ///
    /// The default is [`start_over`](Self::start_over): one that measures where the vehicle is does that anew. One that was
    /// told where the vehicle is can go on from `end` instead, because the vehicle has moved since then. **A type that wraps
    /// another aligner must pass this on to it.**
    fn start_over_after(&mut self, _end: &NavSolution) {
        self.start_over();
    }

    /// Takes the position from `origin` from now on, as [`Alignment::take_positions_from`] does.
    fn take_positions_from(&mut self, origin: PositionOrigin);

    /// Where the position comes from at the moment.
    fn position_from(&self) -> PositionOrigin;

    /// The IMU that is noisier than stated, if one is, and [by how much](Alignment::excess_noise). Of several, it is the
    /// one with the most.
    fn excess_noise(&self) -> Option<(ImuId, ExcessNoise)>;
}

impl Aligner for Alignment {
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

    fn start_over_after(&mut self, end: &NavSolution) {
        Self::start_over_after(self, end);
    }

    fn take_positions_from(&mut self, origin: PositionOrigin) {
        Self::take_positions_from(self, origin);
    }

    fn position_from(&self) -> PositionOrigin {
        Self::position_from(self)
    }

    fn excess_noise(&self) -> Option<(ImuId, ExcessNoise)> {
        Self::excess_noise(self).map(|excess| (ImuId::FIRST, excess))
    }
}

/// The start state for the estimator of each IMU.
///
/// They differ in what an IMU shows: the bias of its gyroscope, and how the vehicle leans, which has the bias of its
/// accelerometer in it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RedundantStart<const SPARES: usize> {
    /// That of the [first](ImuId::FIRST) one.
    pub first: StartState,
    /// Those of the spare ones, in the order of their numbers.
    pub spares: [StartState; SPARES],
}

impl<const SPARES: usize> AsRef<StartState> for RedundantStart<SPARES> {
    fn as_ref(&self) -> &StartState {
        &self.first
    }
}

/// Finds the start states of a vehicle at rest that has several IMUs: with an [`Alignment`] for each.
///
/// Each estimator of a [`RedundantIns`](crate::RedundantIns) has to start with the state that its own IMU shows. The
/// bias of a gyroscope is measured here to about 0.02 degrees per second, and that of another one can be off by far more.
///
/// # What it checks
///
/// The vehicle stands still, so all IMUs have to say the same. There is no start while one of them doesn't, and
/// [`Missing::Imu`] names it:
///
/// - It is [silent](ImuTrouble::Silent), but another one isn't.
/// - It [shows a movement](ImuTrouble::Disagrees), but another one doesn't. A bias above the
///   [limits](crate::AlignmentConfig::limits) looks like one, too. When the vehicle comes to stand, this may show for a
///   moment, because one finds out before the other.
/// - It [measures another specific force](ImuTrouble::Disagrees) than the others, by more than the
///   [biases](crate::AlignmentConfig::biases) and the noise of the two explain. Chance takes it there about once in a million
///   times.
///
/// So a vehicle doesn't take off with a spare IMU that has failed. If it is to fly without that one, make an alignment
/// without it. **With two IMUs, nobody can say which one is wrong** if they measure different forces, and it is the spare
/// one that is named.
///
/// **An IMU whose samples aren't along the axes of the [body](crate::Body) isn't always found.** One that is turned about
/// the vertical measures the same gravity as the others at rest, and contradicts them only once the vehicle moves.
/// [`SpareImuSample`](crate::SpareImuSample#axes) shows how to turn its samples.
///
/// It takes as much memory as all the alignments together.
///
/// # Examples
///
/// ```
/// use strapdown::{Alignment, Estimator, NavError, RedundancyConfig, RedundantAlignment, RedundantIns, RedundantStart};
/// use strapdown::StartState;
///
/// /// `make` gives the estimator of one IMU.
/// fn estimator<I: Estimator>(
///     start: &RedundantStart<2>,
///     make: impl Fn(&StartState) -> Result<I, NavError>,
/// ) -> Result<RedundantIns<I, 2>, NavError> {
///     let [second, third] = &start.spares;
///     RedundantIns::new(make(&start.first)?, [make(second)?, make(third)?], RedundancyConfig::default())
/// }
///
/// /// The IMUs are of the same type here. Otherwise, each alignment has settings of its own.
/// fn alignment(one: Alignment) -> RedundantAlignment<2> {
///     RedundantAlignment::new(one.clone(), [one.clone(), one])
/// }
/// ```
#[derive(Clone, Debug)]
pub struct RedundantAlignment<const SPARES: usize> {
    first: Alignment,
    spares: [Alignment; SPARES],
}

impl<const SPARES: usize> RedundantAlignment<SPARES> {
    /// The alignments for the [first](ImuId::FIRST) IMU and for the spare ones, in the order of their numbers.
    ///
    /// They should differ only in what depends on the IMU: its noise, its biases and the limits that follow from these.
    pub const fn new(first: Alignment, spares: [Alignment; SPARES]) -> Self {
        Self { first, spares }
    }

    /// The noise that the filter of `imu` should be told, as [`Alignment::noise`] says. `None` if there is no such IMU.
    pub fn noise_of(&self, imu: ImuId) -> Option<InsNoise> {
        self.lanes().find(|(id, _)| *id == imu).map(|(_, lane)| lane.noise())
    }

    fn lanes(&self) -> impl Iterator<Item = (ImuId, &Alignment)> + Clone {
        (0..=u8::MAX)
            .map(ImuId)
            .zip(iter::once(&self.first).chain(&self.spares))
    }

    fn lanes_mut(&mut self) -> impl Iterator<Item = (ImuId, &mut Alignment)> {
        (0..=u8::MAX)
            .map(ImuId)
            .zip(iter::once(&mut self.first).chain(&mut self.spares))
    }

    /// The IMU that shows no rest, or no data at all, while another one shows that the vehicle stands.
    fn without_rest(&self, now: Micros) -> Option<Missing> {
        let mut resting = self.lanes().filter(|(_, lane)| lane.rest(now).is_ok());
        resting.next()?;
        self.lanes().find_map(|(imu, lane)| {
            let trouble = match lane.rest(now).err()? {
                Missing::ImuData | Missing::ImuSilent { .. } => ImuTrouble::Silent,
                _ => ImuTrouble::Disagrees,
            };
            Some(Missing::Imu { imu, trouble })
        })
    }

    /// The IMU whose specific force is another one than that of the most others.
    fn with_another_force(&self, now: Micros) -> Option<Missing> {
        let forces = self.lanes().filter_map(|(imu, lane)| Some((imu, lane.force(now)?)));
        let contradicted = forces.clone().map(|(imu, force)| {
            let others = forces.clone().filter(|(_, other)| force.contradicts(other));
            (imu, others.count())
        });
        // Of two that contradict each other, this is the last.
        let (imu, count) = contradicted.max_by_key(|(_, count)| *count)?;
        (count > 0).then_some(Missing::Imu {
            imu,
            trouble: ImuTrouble::Disagrees,
        })
    }
}

impl<const SPARES: usize> Aligner for RedundantAlignment<SPARES> {
    type Start = RedundantStart<SPARES>;

    /// Gives a sample of an IMU to its alignment, and any other event to each of them.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if there is no IMU with the number of a sample, and otherwise the first error of an
    /// [`Alignment`].
    fn handle(&mut self, event: &SensorEvent) -> Result<(), NavError> {
        let (imu, sample) = match event.sample {
            SensorSample::Imu(_) | SensorSample::ImuGap { .. } => (ImuId::FIRST, event.sample),
            SensorSample::SpareImu(spare) if spare.imu != ImuId::FIRST => {
                (spare.imu, SensorSample::Imu(spare.increment))
            }
            SensorSample::SpareImu(_) => return Err(NavError::Invalid { what: "imu number" }),
            _ => {
                let handled = self.lanes_mut().map(|(_, lane)| lane.handle(event));
                return handled.fold(Ok(()), Result::and);
            }
        };
        let (_, lane) = self
            .lanes_mut()
            .find(|(id, _)| *id == imu)
            .ok_or(NavError::Invalid { what: "imu number" })?;
        lane.handle(&SensorEvent { sample, ..*event })
    }

    /// The start state for each IMU.
    ///
    /// # Errors
    ///
    /// Returns the IMU that [contradicts the others](RedundantAlignment#what-it-checks), or else all that an
    /// [`Alignment`] lacks.
    fn start(&self, now: Micros) -> Result<RedundantStart<SPARES>, NotAligned> {
        if let Some(imu) = self.without_rest(now).or_else(|| self.with_another_force(now)) {
            return Err(NotAligned::because(imu));
        }
        let first = self.first.start(now)?;
        let mut spares = [first; SPARES];
        for (start, lane) in spares.iter_mut().zip(&self.spares) {
            *start = lane.start(now)?;
        }
        Ok(RedundantStart { first, spares })
    }

    fn start_over(&mut self) {
        self.lanes_mut().for_each(|(_, lane)| lane.start_over());
    }

    fn start_over_after(&mut self, end: &NavSolution) {
        self.lanes_mut().for_each(|(_, lane)| lane.start_over_after(end));
    }

    fn take_positions_from(&mut self, origin: PositionOrigin) {
        self.lanes_mut().for_each(|(_, lane)| lane.take_positions_from(origin));
    }

    fn position_from(&self) -> PositionOrigin {
        self.first.position_from()
    }

    fn excess_noise(&self) -> Option<(ImuId, ExcessNoise)> {
        let noisy = self.lanes().filter_map(|(imu, lane)| Some((imu, lane.excess_noise()?)));
        noisy.max_by(|(_, one), (_, other)| one.largest().total_cmp(&other.largest()))
    }
}

/// The mean specific force that an IMU measured at rest.
struct Force {
    mean: Vec3<Body, LinearAcceleration>,
    /// That of each component, in (m/s^2)^2, with the bias in it.
    variance: f64,
}

impl Force {
    fn contradicts(&self, other: &Self) -> bool {
        let covariance = Matrix3::from_diagonal_element(self.variance + other.variance);
        beyond_doubt((self.mean - other.mean).si(), &covariance).is_some()
    }
}

impl Alignment {
    /// `None` if the vehicle doesn't stand or hasn't for ten seconds.
    fn force(&self, now: Micros) -> Option<Force> {
        let rest = self.rest(now).ok().filter(|rest| rest.too_short().is_none())?;
        let averages = rest.newest();
        let bias = self.config.biases.accel.value;
        Some(Force {
            mean: averages.imu.specific_force(),
            variance: bias * bias + self.force_variance(&averages),
        })
    }
}
