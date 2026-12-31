//! The start state of a vehicle at rest.
//!
//! A filter can't find its own start while the vehicle stands. Nothing that it measures shows the heading, and [it
//! grows sure of one all the same](crate::Ins#standing-still). An [`Alignment`] takes the filter's place until the
//! vehicle moves. It averages what the sensors measured in the last 10 s and makes a [`StartState`] of it, or says what
//! is missing.
//!
//! | Part | From | Its deviation |
//! |---|---|---|
//! | Tilt | the mean specific force | the accelerometer's bias, over gravity |
//! | Heading | the mean magnetic field, levelled with the tilt, [the rotation of the Earth](#a-heading-from-the-rotation-of-the-earth) or [another source](#a-heading-from-elsewhere) | see [below](#the-heading) |
//! | Position | the mean of the fixes of [one source](#where-the-position-comes-from) | that of one fix, along the axis where it is largest |
//! | Velocity | zero | 0.1 m/s |
//! | Gyroscope's bias | the mean rate of turn less the Earth's | what is left of the noise, and the walk since |
//! | Barometer's bias | its mean height less that of the fixes | that of the height of one fix |
//! | Accelerometer's and magnetometer's bias | can't be seen at rest, so zero | as told |
//!
//! Some of these are larger than they seem to have to be, on purpose:
//!
//! - **The position isn't as good as the mean of so many fixes.** The errors of real fixes last for minutes, so that
//!   ten in ten seconds are hardly better than one.
//! - **The velocity isn't exactly zero.** Even a good receiver shows [no slower drift](#a-vehicle-that-moves-slowly)
//!   than about 0.2 m/s, and a UKF can't start from a deviation of zero.
//!
//! At rest, a tilt can't be told apart from a bias of the accelerometer, or a heading from one of the magnetometer. So
//! the errors of the two belong together, but the start state has them apart. That does no harm. In 1,600 simulated
//! flights, the mean normalised error squared of the 16 states besides the magnetometer's bias, which should be 16, was
//! 13.7 at the end of the rest and between 16.1 and 16.3 in the minute of flight after it.
//!
//! # Where the position comes from
//!
//! From one source: GNSS, unless [`AlignmentConfig::position_from`] names another one, such as motion capture or a camera
//! that sees markers. Two that disagree would show no movement, and nobody could say which is right. What this page says
//! of the fixes then holds for the [`PositionFix`]es of that source, and GNSS isn't asked at all, not even for its
//! velocity. A [`VelocityFix`](crate::VelocityFix) isn't used, so only the way shows that the vehicle drifts.
//!
//! **The source has to know the height too.** One number states how uncertain the position is, and it is that of the worst
//! axis. The position of a fix that [has no height](GnssFix::has_height) counts for nothing here, but its velocity still shows
//! whether the vehicle moves.
//!
//! [`Alignment::take_positions_from`] changes the source, for instance if the one before has fallen silent. The vehicle
//! needn't stand for ten more seconds then, but the new source has to be heard for long enough:
//!
//! ## A place that nothing measures
//!
//! A vehicle needs no source of positions. [`PositionOrigin::Stated`] takes the place from the caller, for instance for a flight in a
//! building or a boat under water. The filter needs one for gravity and the rotation of the Earth, and for these a few kilometres
//! make no difference. If only the way from the start matters, state any place nearby with a small deviation: the start is then the
//! origin of that way. Nothing checks the place, and the vehicle can start as soon as it has stood for 10 s.
//!
//! # How long a sensor has to be heard
//!
//! One measurement alone may be wrong, and there is nothing to [hold it against](#a-measurement-that-is-far-off). So a
//! start needs some of every sensor from both halves of the last 10 s. If a sensor begins after the IMU, as GNSS does
//! after a cold start, or if it was silent for long, the start comes 5 to 6 s after its first measurement. It is gone
//! again when the newest one is 5 to 6 s old, its delay included. Until then, whatever only that sensor would show stays
//! hidden.
//!
//! **A fix every 5 s is enough if none is lost.** In simulation, a vehicle at rest had a start for 88 % of the time with
//! a fix every 5.5 s, for 74 % with one every 6 s, and for 4 % with one every 10 s. If one fix in ten was lost, a fix
//! every second was still enough for all of the time, but one every 3 s for 95 % and one every 5 s for 82 %.
//!
//! # A measurement that is far off
//!
//! It [holds the start back](SensorProblem::Disagrees) until it is more than 10 s old.
//!
//! - **A fix** is found if it is further from the others than the errors of two fixes explain. That is about 12 m along
//!   the ground and 23 m up or down, if they are good to 1.5 and 3 m.
//! - **The barometer** is found if its mean over one second is about 22 m off the rest, which is 270 Pa. Less may be the
//!   wind, or a door that opens. In simulation, a wind of 10 m/s that pressed onto the sensor with all its strength never
//!   held a start back, one of 15 m/s did for 0.03 % of the time, and one of 20 m/s for 3 to 8 %.
//! - **The magnetometer** seems to show [another field](HiddenMovement::FieldChange), so the alignment starts over.
//! - **A [heading from another source](#a-heading-from-elsewhere)** is found if its mean over one second is further
//!   from the rest than the errors of two of them explain. That is about 8 degrees, if they are good to 1 degree. They
//!   may not be further than 5.5 deviations (RMS) from their own mean either, be it within one second or in all.
//!
//! What stays below that isn't noticed. If the barometer is off for one second, the start has its bias wrong by up to 2 m
//! then, and states 3. But if the pressure changes for good, the bias lags behind for the next 10 s, and a start can have
//! it wrong by up to 20 m. That takes a change of less than 40 m, or 480 Pa, because a larger one holds the start back
//! all that time. A sensor that is off by the same amount for longer can't be found either. For the barometer, that is what
//! its bias is for.
//!
//! # A vehicle that moves slowly
//!
//! [`Standstill`] can't see a slow tilt, a slow turn or a drift at a constant speed. So once a second, the newest 5 s
//! are held against the first 5 s after the vehicle came to stand. If gravity, the magnetic field, the position or a
//! [heading from another source](#a-heading-from-elsewhere) has moved by more than the noise, the walk of the biases
//! and the errors of the fixes explain, or if the mean velocity of the fixes isn't zero, the alignment starts over and
//! [says what it was](HiddenMovement). Chance alone does that about once in 20 hours, and it costs 12 s.
//!
//! What counts is how far the vehicle has moved, so a slow movement is found late. Until then, the start is wrong. In
//! simulation, with the sensors of a small vehicle that shakes, and for movements that began while it stood:
//!
//! | Movement | Found after | How wrong the start was by then |
//! |---|---|---|
//! | A tilt of 0.05 degrees per second | 6.5 s, 8 at most | the tilt by 0.3 degrees |
//! | A tilt of 0.2 degrees per second | 3.4 s, 4 at most | the tilt by 0.6 degrees |
//! | A turn about the vertical of 0.1 degrees per second | 18 s, 24 at most | the gyroscope's bias by 0.1 degrees per second |
//! | A turn about the vertical of 0.3 degrees per second | 7 s, 10 at most | the gyroscope's bias by 0.2 degrees per second |
//!
//! From the first start on, that is 10 s after the vehicle was found to stand, none was wrong because of a tilt that had
//! gone on since then at 0.05 degrees per second or more.
//!
//! **A turn about the vertical can stay hidden.** The start takes it for a bias of the gyroscope, which is then wrong
//! by the rate of the turn, where 0.02 degrees per second are stated.
//!
//! - **One that goes on** is found, but 12 s later there is a start again, and it is as wrong. Vehicles that turned for
//!   ten minutes at 0.1, 0.15, 0.2 or 0.3 degrees per second had a start for 44, 30, 18 or 3 % of the time. From 0.15
//!   on, nearly all of these were off by more than five times their deviation.
//! - **A swing to and fro**, as of a boat at its anchor, averages out. With 0.5 degrees to each side in 20 s there was
//!   a start for 99 % of the time, and 1 in 10 was off by more than five times its deviation. With 1 degree it was
//!   there for 59 % of the time, and 6 in 10 were that far off, by up to 0.26 degrees per second.
//! - **With a [stated heading](HeadingOrigin::Stated), no turn is found**, because nobody asks the magnetometer.
//!   After 5 minutes at 0.1 or 0.2 degrees per second, nearly all vehicles had a start with a heading that was 30 or
//!   60 degrees off.
//!
//! After a turn at 0.1 or 0.2 degrees per second, or a swing of 1 degree, a filter with a magnetometer had a heading
//! that was 4 to 5 degrees off (RMS) after a minute in a hover, instead of 3. If the magnetometer failed at the start,
//! it was 29 to 52 degrees off after four minutes, instead of 14.
//!
//! **A drift** of 0.2 m/s along the ground, or of 0.4 m/s up or down, shows in the mean velocity of ten fixes in most
//! cases, if these are good to 0.1 m/s: vehicles that drifted so had a start for 5 % of the time. Half of that only
//! shows when the vehicle is about 12 m from where it came to stand, or 23 m above or below it, because two fixes may
//! be off by as much. Until then the start is wrong by that speed, and by the way that it makes in 5 s.
//!
//! **A worse receiver shows less.** This is for how much of the time there was a start, which says each time that the
//! velocity is zero to within 0.1 m/s:
//!
//! | Velocities good to | Drift of 0.2 m/s | 0.3 m/s | 0.5 m/s | 1 m/s |
//! |---|---|---|---|---|
//! | 0.1 m/s | 5 % | never | never | never |
//! | 0.3 m/s | 89 % | 76 % | 28 % | never |
//! | 0.5 m/s | 89 % | 78 % | 64 % | 4 % |
//!
//! **If the receiver gives no velocity**, only the way shows a drift: 3 m/s at once, 1 m/s after about 17 s and 0.5 m/s
//! after half a minute. If GNSS begins after the vehicle came to stand, the first start rests on fewer fixes. Then only
//! 5 m/s shows at once, and the start of a vehicle that drifts at 3, 1 or 0.5 m/s lasts for about 1, 9 or 21 s. If a
//! vehicle could be drifting, let it wait for longer.
//!
//! A bias that changes faster than its [walk](crate::InsNoise) looks the same, as that of a sensor that warms up. If a
//! vehicle starts over again and again although nothing moves it, that walk is set too low.
//!
//! # The heading
//!
//! It is where the field along the ground points, against [that of the Earth](crate::InsConfig::magnetic_field). Its
//! deviation is what can turn the measured field, over the strength of the Earth's along the ground: the magnetometer's
//! bias and noise, the [field that isn't modeled](crate::InsConfig::unmodeled_magnetic_field), and the error of the tilt
//! times the field along down. With 1 uT of bias and the default of 5 uT for the rest, that is 14 degrees at 45 degrees
//! north, where 21 uT are along the ground.
//!
//! **Without a magnetometer there is no heading,** unless it comes [from the rotation of the
//! Earth](#a-heading-from-the-rotation-of-the-earth) or [from elsewhere](#a-heading-from-elsewhere). The
//! nose of the vehicle must not point up or down then, because the error of the tilt turns the heading. In simulation,
//! one that was stated without an error was 1 degree off (RMS) with the nose 80 degrees up, 10 at 89 degrees, and
//! useless at 90. The magnetometer doesn't mind.
//!
//! **Near a magnetic pole the magnetometer shows none.** The limit is a deviation of 30 degrees, which is under 10 uT
//! along the ground with the numbers above. A UKF [should know its heading to 40](crate::mag#with-an-unscented-filter),
//! and the deviation is worked out for small angles. In truth it is 37 degrees by then.
//!
//! # A heading from elsewhere
//!
//! [`AlignmentConfig::heading_from`] names where the heading comes from, if not from the magnetometer. That isn't asked
//! at all then, so it doesn't matter what disturbs it.
//!
//! - **[Another source](HeadingOrigin::Other)**, such as motion capture or two GNSS antennas. The start has the mean
//!   of its [`HeadingFix`]es, and the deviation of one of them, because an error such as that of badly placed markers
//!   doesn't average out. The source [has to be heard for long enough](#how-long-a-sensor-has-to-be-heard) and has to
//!   agree with itself. If its headings are worse than 30 degrees, [there is
//!   none](Missing::HeadingTooUncertain). It shows a slow turn sooner than a magnetometer: with ten headings a second
//!   that were good to 0.5 degrees, vehicles that turned for five minutes at 0.05, 0.1 or 0.2 degrees per second had
//!   a start for 35, 9 or 0 % of the time. The bias of the gyroscope was wrong by more than five deviations in 0.5 %
//!   and in 32 % of those at 0.05 and at 0.1.
//!
//!   **An error that wanders looks like a turn**, such as one of two antennas that a reflection causes: for a turn, each
//!   heading counts as if it had an error of its own. With ten a second that are good to 0.5 degrees, the alignment starts
//!   over if their mean over 5 s has moved by 0.55 degrees. If a source wanders by more while the vehicle stands, state
//!   a larger deviation for it.
//! - **[The caller](HeadingOrigin::Stated)**, for a recording in which no magnetometer was on board, or for a vehicle
//!   that always starts from the same stand. Nothing checks that heading.
//!
//! [`Alignment::take_heading_from`] changes this at any time.
//!
//! # A heading from the rotation of the Earth
//!
//! With [`HeadingOrigin::EarthRate`] the vehicle needs neither a magnetometer nor anything outside but its position. Along
//! the ground, the Earth's rotation points north, and a gyroscope at rest measures it. This is called gyrocompassing.
//!
//! **It takes a good gyroscope.** At 45 degrees north, only 10.6 degrees per hour are along the ground, and [the bias that the
//! gyroscope may have](BiasSigmas::gyro) can't be told apart from them. That bias over the 10.6 is the deviation of the
//! heading, in radians. It grows towards the poles, with one over the cosine of the latitude:
//!
//! | Bias (degrees per hour) | Heading at 45 degrees north |
//! |---|---|
//! | 0.01 | 0.05 degrees |
//! | 0.1 | 0.5 |
//! | 1 | 5.4 |
//! | 5 | 27 |
//! | 30, as of a small MEMS sensor that was calibrated | [none](Missing::GyroTooCoarse) |
//!
//! The limit is 30 degrees, as for a magnetometer. The noise counts as well, and it averages out over all the time that the
//! vehicle has stood. With 0.1 degrees per root hour, it alone leaves 10 degrees after 10 s, 4 after a minute and 1.3 after
//! ten. So **let the vehicle stand for longer** than the 10 s of the first start, and ask again: the start says how good it is.
//! In simulation, a typical tactical IMU had a heading that was 11 degrees off (RMS) after a minute, one for navigation 0.09
//! and a strategic one 0.02, which was what they stated. A consumer and an industrial one never had any.
//!
//! The rate has to be that of the Earth, along the ground and along down, or [there is no
//! heading](Missing::NotTheEarthRate). That rejects one good gyroscope in 100. It also finds slow turns that a magnetometer
//! doesn't: anything above three times the bias.
//!
//! The filter has to be told of the same bias, and the start does so: the heading is only as good as that, and the bias of the
//! gyroscope along east stays as unknown as before.
//!
//! # A disturbed field
//!
//! Before the field is believed, its strength along the ground and along down has to be that of the Earth's within what
//! the magnetometer's bias and noise and the tilt explain. That rejects one good magnetometer in 100. What isn't modeled
//! doesn't count here, because it is what this looks for: with 1 uT of bias, the limit is 3 uT.
//!
//! This finds the steel under a vehicle in most cases, but **not a field that turns the Earth's without making it
//! stronger or weaker.** For every added field up to twice as strong as the Earth's along the ground, there are two
//! such directions along the ground, one to each side. They lie across the Earth's field for a weak one, and more and
//! more against it for a strong one. In simulation, where the Earth's was 21 uT along the ground and the deviation that
//! was stated 14 degrees, this is how often an added field was found, and how far the heading was off (RMS) in the
//! others:
//!
//! | Added | Along the Earth's field, up or down | Across it | In the hidden direction | Any direction along the ground | Any direction in space |
//! |---|---|---|---|---|---|
//! | 5 uT | 98 %, else 2 degrees | 3 %, else 14 | 1 %, else 14 (at 97 degrees to the Earth's) | 59 % | 78 % |
//! | 10 uT | all | 26 %, else 26 | 1 %, else 28 (at 104) | 81 % | 96 % |
//! | 20 uT | all | all | **1 %, else 57** (at 118) | 89 % | 98.7 % |
//! | 30 uT | all | all | **1 %, else 91** (at 135) | 91 % | 99.3 % |
//! | 40 uT | all | all | **1 %, else 144** (at 162, and 22 %, else 178, at 180) | 85 % | 99.1 % |
//! | 50 uT | all | all | there is none | all | all |
//!
//! A field that comes near while the vehicle stands shows as [a change](HiddenMovement::FieldChange), from about half a
//! microtesla on. But it does so only once: 12 s later the new field is measured like any other. It shows even if it
//! would do no harm. With 1 uT that came and went every 20 s, there was a start for only 40 % of the time, and with a
//! magnetometer that changed by 5 uT while it warmed up for 59 %, although no heading was further off than it may be.
//!
//! **At a place where the field is disturbed,** move the vehicle away from whatever it is, or take the heading
//! [from elsewhere](#a-heading-from-elsewhere). If neither
//! can be done, say that the magnetometer has a [larger bias](BiasSigmas::mag). That widens the check, and the
//! deviation of the heading with it, so that the start stays honest: where the Earth's field is 21 uT along the ground,
//! a bias of 1, 3, 5 or 8 uT lets 3, 9, 15 or 24 uT along down pass, and states a heading to 14, 16, 19 or 26 degrees.
//! From 9.8 uT on there [is none](Missing::MagBiasTooLarge). The same helps if a vehicle is refused wherever it stands.
//! Then its magnetometer is worse than it is said to be, and a calibration is better.
//!
//! # An IMU that is noisier than stated
//!
//! Its noise goes over the limits of the [`Standstill`], so the vehicle [never has a start](Missing::TooNoisy). That is
//! right for a filter that believes in the stated noise. If you can tell the filter a larger one, say how much is allowed
//! in [`AlignmentConfig::most_noise`]. The alignment then measures the noise while the vehicle stands, makes its limits and
//! the deviations of the start from that, and [says it](Alignment::noise). [`Alignment::excess_noise`] is for a warning.
//! An IMU that is noisier than allowed is refused, even if it stays within the usual limits. One that does and is no noisier
//! than allowed counts as good, and the filter gets the stated noise.
//!
//! **A movement isn't taken for noise.** Only what is new every 20 ms counts, so a vehicle that sways, turns or is pushed is
//! as noisy as before. Neither is a spike now and then, because the median counts. But the limits get wider, so a
//! movement has to be larger to be found. In simulation, this is what was found in all of 20 cases, with a gyroscope that is
//! good to 1e-3 rad/s per root hertz:
//!
//! | | As noisy as stated | Four times as noisy |
//! |---|---|---|
//! | A steady turn | 0.6 degrees per second | 1.7 |
//! | Swaying to and fro every 2 s | up to 0.6 degrees per second | up to 2.9 |
//!
//! The noise was found to 3 % then, and an IMU as noisy as stated never got more. Close below the limit, the start comes and
//! goes: at 4.7 times the noise with 5 allowed, it was there for 83 % of the time.
//!
//! It is the noise of the vehicle at rest, without what the motors add. So nothing below the stated noise is ever used.
//!
//! # Several IMUs
//!
//! An [`Alignment`] goes by the first IMU and passes over the samples of the others. A [`RedundantAlignment`] has one of
//! them for each IMU, so that every estimator of a [`RedundantIns`](crate::RedundantIns) starts with the bias of its own
//! gyroscope, and it finds an IMU that contradicts the others.

mod averages;
mod excess;
mod missing;
mod noise_meter;
mod rest;
mod several;

use core::f64::consts::FRAC_PI_6;

use nalgebra::{Matrix3, UnitQuaternion, Vector2, Vector3};
use uom::si::angle::radian;
use uom::si::angular_velocity::radian_per_second;
use uom::si::f64::{Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use uom::si::length::meter;
use uom::si::magnetic_flux_density::tesla;
use uom::si::velocity::meter_per_second;

use crate::error::check_zero_or_more;
use crate::mag::horizontal;
use crate::{
    BiasSigmas, Body, FixVelocity, Geodetic, GnssFix, HeadingFix, ImuIncrement, InsConfig, InsNoise, MagneticField,
    Micros, Movement, NavError, NavSolution, Ned, Position, PositionFix, RollPitchHeading, Rot, SensorEvent,
    SensorSample, SourceId, Standstill, StartBiases, StartSigmas, StartState, Vec3, earth_rate,
};
use averages::Averages;
use excess::check_most_noise;
use noise_meter::NoiseMeter;
use rest::{HEARD_ENOUGH, Rest, beyond_doubt};

pub use excess::ExcessNoise;
pub use missing::{HiddenMovement, Missing, NotAligned, SensorProblem};
pub use several::{Aligner, RedundantAlignment, RedundantStart};

/// How old the newest IMU data may be, so that the vehicle is still said to stand.
const IMU_SILENCE: Micros = Micros(500_000);
/// The deviation of the velocity, in m/s.
const VELOCITY_SIGMA: f64 = 0.1;
/// The largest deviation of a heading, in radians: 30 degrees.
const MOST_UNCERTAIN_HEADING: f64 = FRAC_PI_6;
/// The squares of two independent numbers with a deviation of 1 add up to more than this with a probability of 1 %.
const MOST_OF_TWO: f64 = 9.210_34;

/// A heading that the caller knows, and how well.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StatedHeading {
    /// The true heading.
    pub heading: Angle,
    /// Its standard deviation. [`StartSigmas::heading`] says what a filter does with one that is too small.
    pub sigma: Angle,
}

/// A place that the caller knows, and how well.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StatedPosition {
    /// The place.
    pub place: Geodetic,
    /// Its standard deviation along each axis.
    pub sigma: Length,
}

impl StatedPosition {
    /// Where the vehicle is at the `end` of a run.
    fn moved_to(self, end: &NavSolution) -> Self {
        let largest = end.position_covariance.si().diagonal().max();
        let place = Geodetic::from_ecef(&end.position).ok();
        let (place, sigma) = place
            .filter(|_| largest.is_finite() && largest >= 0.0)
            .map_or((self.place, f64::INFINITY), |place| (place, libm::sqrt(largest)));
        Self {
            place,
            sigma: Length::new::<meter>(sigma),
        }
    }
}

/// Which source an [`Alignment`] takes the [position](self#where-the-position-comes-from) from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum PositionOrigin {
    /// The receiver: each [`SensorSample::Gnss`].
    #[default]
    Gnss,
    /// Each [`SensorSample::Position`] of this source.
    Other(SourceId),
    /// The caller, who [knows it](self#a-place-that-nothing-measures). [No drift is found](self#a-vehicle-that-moves-slowly) then.
    Stated(StatedPosition),
}

impl PositionOrigin {
    /// Checks the numbers of a stated position.
    fn check(&self) -> Result<(), NavError> {
        let Self::Stated(stated) = self else {
            return Ok(());
        };
        check_zero_or_more(stated.sigma.value, "stated position sigma")
    }
}

/// Where an [`Alignment`] takes the [heading](self#the-heading) from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum HeadingOrigin {
    /// The magnetometer: each [`SensorSample::Mag`].
    #[default]
    Magnetometer,
    /// The gyroscope, which measures [how the Earth turns](self#a-heading-from-the-rotation-of-the-earth). It has to be a
    /// good one.
    EarthRate,
    /// Each [`SensorSample::Heading`] of this source.
    Other(SourceId),
    /// The caller, who knows it. [No slow turn is found](self#a-vehicle-that-moves-slowly) then, so state one only for
    /// a vehicle that can't turn meanwhile.
    Stated(StatedHeading),
}

impl HeadingOrigin {
    /// Checks the numbers of a stated heading.
    fn check(&self) -> Result<(), NavError> {
        let Self::Stated(stated) = self else {
            return Ok(());
        };
        if !stated.heading.is_finite() {
            return Err(NavError::NonFinite { what: "stated heading" });
        }
        check_zero_or_more(stated.sigma.value, "stated heading sigma")
    }
}

impl StatedHeading {
    /// Where the vehicle points at the `end` of a run.
    fn turned_to(self, end: &NavSolution) -> Self {
        let variance = end.attitude_covariance.si().m33;
        let place = Geodetic::from_ecef(&end.position).ok();
        let heading = place.map(|place| {
            (place.ned_to_ecef().inverse() * end.attitude)
                .roll_pitch_heading()
                .heading
        });
        let (heading, sigma) = heading
            .filter(|heading| heading.is_finite() && variance.is_finite() && variance >= 0.0)
            .map_or((self.heading, f64::INFINITY), |heading| (heading, libm::sqrt(variance)));
        Self {
            heading,
            sigma: Angle::new::<radian>(sigma),
        }
    }
}

/// What an [`Alignment`] is told besides the [`InsConfig`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlignmentConfig {
    /// How large the biases of the sensors can be. That of the barometer only matters if there is none. The one of the
    /// magnetometer also says how far the field may be off [at a disturbed place](self#a-disturbed-field).
    pub biases: BiasSigmas,
    /// What still counts as standing. If the vehicle isn't found to stand, [`Missing::Moving`] shows what it measured
    /// against these.
    pub limits: Movement,
    /// How many times the [stated noise](InsConfig::noise) the IMU may have. With 1, only the `limits` count, and
    /// they have room for a little more noise. With more, [a noisy IMU](self#an-imu-that-is-noisier-than-stated) stands,
    /// too, but none that is measured to be noisier than this.
    ///
    /// **Then give the filter the noise that [`Alignment::noise`] returns.** One with the stated noise would be too sure
    /// of itself.
    pub most_noise: f64,
    /// Where the [heading](self#the-heading) comes from.
    pub heading_from: HeadingOrigin,
    /// Whether to wait until the barometer has been heard [for long enough](self#how-long-a-sensor-has-to-be-heard)
    /// and [agrees with itself](self#a-measurement-that-is-far-off). Without it, the start state has the deviation in
    /// `biases` for its bias.
    pub needs_barometer: bool,
    /// Where the [position](self#where-the-position-comes-from) comes from.
    pub position_from: PositionOrigin,
}

impl AlignmentConfig {
    /// The settings for an IMU with `noise` and for sensors with `biases`: the [limits](Movement::limits) that follow
    /// from them, no more noise than stated, a heading from the magnetometer, a barometer, and
    /// positions from GNSS.
    pub fn new(noise: &InsNoise, biases: BiasSigmas) -> Self {
        Self {
            biases,
            limits: Movement::limits(noise, &biases),
            most_noise: 1.0,
            heading_from: HeadingOrigin::Magnetometer,
            needs_barometer: true,
            position_from: PositionOrigin::Gnss,
        }
    }

    /// Checks that every number can be used but the limits, which [`Standstill::new`] checks.
    fn check(&self) -> Result<(), NavError> {
        self.heading_from.check()?;
        self.position_from.check()?;
        check_most_noise(self.most_noise)?;
        let named = [
            (self.biases.accel.value, "accelerometer bias sigma"),
            (self.biases.gyro.value, "gyroscope bias sigma"),
            (self.biases.baro.value, "barometer bias sigma"),
            (self.biases.mag.value, "magnetometer bias sigma"),
        ];
        named
            .into_iter()
            .try_for_each(|(deviation, what)| check_zero_or_more(deviation, what))
    }
}

/// Finds the start state of a vehicle at rest. The [module](self) says how.
///
/// Give it every [`SensorEvent`] until the vehicle is to move. Then make a filter from the state that
/// [`start`](Self::start) returns, and give that the events. The first IMU interval of the filter has to follow on from
/// the last one here.
///
/// **It starts over whenever the vehicle moves**, and after a gap in the IMU data. The
/// [module](self#a-vehicle-that-moves-slowly) says which slow movements it finds, and when.
///
/// It remembers one mean per second and sensor, and the noise of the last 2 s. That takes about 9 kB, however many
/// samples there are.
///
/// **Ask for the start before anything pushes the vehicle.** A push of 0.5 m/s^2 or more isn't noticed for 0.2 s, and a
/// gentle one for longer: one of 0.2 m/s^2 for up to 0.5 s, and one of 0.1 for up to 3, by when the vehicle goes at
/// 0.3 m/s. In a launch with 50 m/s^2, a start that is asked for after 0.19 s is wrong by 9.5 m/s and 5 degrees.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity};
/// use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};
/// use strapdown::{
///     AccelBiasWalk, AccelNoise, Alignment, AlignmentConfig, BaroBiasWalk, BiasSigmas, Covariance, FixVelocity,
///     Geodetic, GnssFix, GyroBiasWalk, GyroNoise, HeadingOrigin, ImuIncrement, InsConfig, InsNoise,
///     LatitudeLongitude, MagBiasWalk, WindWalk, Micros, Missing, SensorEvent, SensorProblem, SensorSample, StatedHeading, Vec3,
///     earth_rate,
/// };
///
/// let ins = InsConfig::new(InsNoise {
///     accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.01),
///     gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-3),
///     accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
///     gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
///     baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
///     mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.0),
///     wind: WindWalk::LIGHT_TURBULENCE,
///     blocks: strapdown::BlockNoise::DEFAULT,
/// });
/// let biases = BiasSigmas {
///     accel: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
///     gyro: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
///     baro: Length::new::<length::meter>(100.0),
///     mag: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
/// };
/// // This recording has neither a magnetometer nor a barometer, but somebody noted the heading.
/// let config = AlignmentConfig {
///     heading_from: HeadingOrigin::Stated(StatedHeading {
///         heading: Angle::new::<angle::degree>(90.0),
///         sigma: Angle::new::<angle::degree>(5.0),
///     }),
///     needs_barometer: false,
///     ..AlignmentConfig::new(&ins.noise, biases)
/// };
/// let mut alignment = Alignment::new(ins, config)?;
///
/// // The IMU of a level vehicle at rest, for 15 s.
/// let event = |measured_at, sample| SensorEvent { measured_at, available_at: measured_at, sample };
/// let increment = SensorSample::Imu(ImuIncrement {
///     angle: Vec3::zeros(),
///     velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 0.0, -0.09806),
///     interval: Micros(10_000),
/// });
/// for hundredth in 1..=1_500 {
///     alignment.handle(&event(Micros(hundredth * 10_000), increment))?;
/// }
/// let missing = alignment.start(Micros(15_000_000)).unwrap_err();
/// assert_eq!(missing.reasons().collect::<Vec<_>>(), [Missing::Fixes(SensorProblem::Silent)]);
/// assert_eq!(missing.to_string(), "nothing from GNSS in the last 5 s");
///
/// // Then the receiver begins to give a fix every second. The first ones have to agree before there is a start.
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(45.0),
///         longitude: Angle::new::<angle::degree>(10.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let fix = GnssFix {
///     position: place.to_ecef(),
///     position_covariance: Covariance::from_standard_deviations::<length::meter>([1.5, 1.5, 3.0]),
///     has_height: true,
///     velocity: FixVelocity::None,
/// };
/// for hundredth in 1_501..=2_200 {
///     let now = Micros(hundredth * 10_000);
///     alignment.handle(&event(now, increment))?;
///     if hundredth % 100 == 0 {
///         alignment.handle(&event(now, SensorSample::Gnss(fix)))?;
///     }
/// }
///
/// let start = alignment.start(Micros(22_000_000))?;
/// assert_eq!(start.time, Micros(22_000_000));
/// assert_eq!(start.sigmas.position, Length::new::<length::meter>(3.0));
/// let angles = (place.ned_to_ecef().inverse() * start.attitude).roll_pitch_heading();
/// assert!((angles.heading.get::<angle::degree>() - 90.0).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct Alignment {
    ins: InsConfig,
    config: AlignmentConfig,
    standstill: Standstill,
    noise_meter: NoiseMeter,
    /// The end of the newest IMU data.
    time: Option<Micros>,
    /// What was measured since the vehicle stands, or why it isn't said to stand.
    standing: Result<Rest, Missing>,
    /// How much noisier than stated the IMU was measured to be, averaged while the vehicle stands.
    measured: Option<ExcessNoise>,
    /// The same, if the vehicle stands only with that allowed.
    excess: Option<ExcessNoise>,
}

impl Alignment {
    /// An alignment for a vehicle whose filter will have the settings `ins`. It uses the noise, the lever arm and the
    /// two settings of the magnetic field.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a number can't be used, and says which one.
    pub fn new(ins: InsConfig, config: AlignmentConfig) -> Result<Self, NavError> {
        ins.check()?;
        config.check()?;
        Ok(Self {
            ins,
            standstill: Standstill::new(config.limits)?,
            noise_meter: NoiseMeter::new(),
            config,
            time: None,
            standing: Err(Missing::ImuData),
            measured: None,
            excess: None,
        })
    }

    /// Takes in one event.
    ///
    /// Of the measurements, it uses those from after the vehicle was found to stand. Airspeeds, ranges,
    /// velocities that aren't from GNSS, and positions and headings from other sources than [those that are
    /// asked](AlignmentConfig) change nothing. Neither does a pressure that belongs to a height below -1 km or above 20
    /// km.
    ///
    /// # Errors
    ///
    /// The next good event is accepted after all of these.
    ///
    /// - [`NavError::NonFinite`] if the event holds a NaN or an infinity.
    /// - [`NavError::TimeMismatch`] if IMU data don't follow on from those before.
    /// - [`NavError::Invalid`] if an IMU interval is empty, if a covariance of a fix can't be one, or if a deviation
    ///   is not more than zero.
    /// - [`NavError::NearEarthCentre`] if a fix is within 50 km of the Earth's centre.
    ///
    /// If it was an IMU sample, the alignment also starts over, because nobody knows what the vehicle did meanwhile.
    /// Any other bad measurement is left out.
    pub fn handle(&mut self, event: &SensorEvent) -> Result<(), NavError> {
        match &event.sample {
            SensorSample::Imu(increment) => return self.handle_imu(event.measured_at, increment),
            SensorSample::ImuGap { .. } => self.start_over(),
            SensorSample::Gnss(fix) => return self.handle_gnss(event.measured_at, fix),
            SensorSample::Position(fix) => return self.handle_other_position(event.measured_at, fix),
            SensorSample::Baro(sample) => {
                sample.check()?;
                if let Some(second) = self.second_of(event.measured_at).filter(|_| sample.has_height()) {
                    second.add_baro(sample)?;
                }
            }
            SensorSample::Mag(sample) => {
                sample.check()?;
                // A heading from elsewhere doesn't depend on the field, so that may change.
                let asked = self.config.heading_from == HeadingOrigin::Magnetometer;
                if let Some(second) = self.second_of(event.measured_at).filter(|_| asked) {
                    second.add_mag(sample);
                }
            }
            SensorSample::Heading(fix) => return self.handle_heading(event.measured_at, fix),
            SensorSample::SpareImu(_)
            | SensorSample::Airspeed(_)
            | SensorSample::Range(_)
            | SensorSample::Velocity(_)
            | SensorSample::Odometry(_)
            | SensorSample::WaterSpeed(_)
            | SensorSample::Custom(_) => {}
        }
        Ok(())
    }

    /// Takes the [position](self#where-the-position-comes-from) from `origin` from now on. If that is another source than
    /// before, all fixes so far are forgotten. What the other sensors measured stays.
    pub fn take_positions_from(&mut self, origin: PositionOrigin) {
        if self.config.position_from == origin {
            return;
        }
        self.config.position_from = origin;
        if let Ok(rest) = &mut self.standing {
            rest.forget_fixes();
        }
    }

    /// Where the [position](self#where-the-position-comes-from) comes from at the moment.
    pub const fn position_from(&self) -> PositionOrigin {
        self.config.position_from
    }

    /// Takes the [heading](self#the-heading) from `origin` from now on. If that is another one than before, all
    /// headings and magnetic fields so far are forgotten. What the other sensors measured stays.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a stated heading or its deviation can't be used. The
    /// origin is the one from before then.
    pub fn take_heading_from(&mut self, origin: HeadingOrigin) -> Result<(), NavError> {
        origin.check()?;
        if self.config.heading_from == origin {
            return Ok(());
        }
        self.config.heading_from = origin;
        if let Ok(rest) = &mut self.standing {
            rest.forget_headings();
        }
        Ok(())
    }

    /// Where the [heading](self#the-heading) comes from at the moment.
    pub const fn heading_from(&self) -> HeadingOrigin {
        self.config.heading_from
    }

    /// Forgets all measurements, for instance because the vehicle has flown since the last one. The next IMU sample may
    /// begin at any time.
    pub fn start_over(&mut self) {
        self.time = None;
        self.start_over_because(Missing::ImuData);
    }

    /// The same after a run that ended with `end`. What is [stated](PositionOrigin::Stated) held for the start of that run, and
    /// the vehicle has moved since. So it is taken from `end` now, with the deviations that this has. If `end` has none that can be
    /// used, alignment waits for a new stated position or heading.
    pub fn start_over_after(&mut self, end: &NavSolution) {
        if let PositionOrigin::Stated(stated) = &mut self.config.position_from {
            *stated = stated.moved_to(end);
        }
        if let HeadingOrigin::Stated(stated) = &mut self.config.heading_from {
            *stated = stated.turned_to(end);
        }
        self.start_over();
    }

    /// The state of the vehicle at the end of the newest IMU data. `now` is the present time on the clock of the
    /// events. It shows whether the IMU still measures. That is [missing](Missing::ImuSilent) after half a second
    /// without data, and any other sensor [after 5 to 6 s](self#how-long-a-sensor-has-to-be-heard).
    ///
    /// # Errors
    ///
    /// Returns all that is still missing for it, each with its reason. While the vehicle doesn't stand, and in the first
    /// 5 s after it came to stand, that is the only one. If it was a
    /// [movement that the IMU doesn't show](HiddenMovement), the reason goes on to say so until the vehicle has stood for
    /// 10 s again.
    pub fn start(&self, now: Micros) -> Result<StartState, NotAligned> {
        let rest = self.rest(now).map_err(NotAligned::because)?;
        if matches!(self.config.position_from, PositionOrigin::Stated(stated) if !stated.sigma.value.is_finite())
            || matches!(self.config.heading_from, HeadingOrigin::Stated(stated) if !stated.sigma.value.is_finite())
        {
            return Err(NotAligned::because(Missing::RestartUncertainty));
        }
        if let Some(time) = rest.too_short().filter(|_| rest.stood() < HEARD_ENOUGH) {
            // The other sensors haven't had the time to be heard.
            return Err(NotAligned::because(time));
        }
        let averages = rest.newest();
        let tilt = self.tilt(&averages);
        let antenna = self.antenna(rest);
        let heading = self.heading(rest, &tilt, antenna.as_ref().ok());
        let baro_height = self.baro_height(rest);
        match (rest.too_short(), antenna, heading, baro_height) {
            (None, Ok(antenna), Ok(heading), Ok(baro_height)) => {
                Ok(self.state(&averages, &tilt, &antenna, heading, baro_height))
            }
            (standing, antenna, heading, baro_height) => Err(NotAligned {
                standing,
                fixes: antenna.err().map(|problem| self.missing_fixes(problem)),
                heading: heading.err().flatten(),
                baro_samples: baro_height.err(),
            }),
        }
    }

    /// What was measured since the vehicle stands, or why it isn't said to stand `now`.
    fn rest(&self, now: Micros) -> Result<&Rest, Missing> {
        let silent = |since: &Micros| now.since(*since).is_some_and(|silence| silence > IMU_SILENCE);
        if let Some(since) = self.time.filter(silent) {
            return Err(Missing::ImuSilent { since });
        }
        self.standing.as_ref().map_err(|reason| *reason)
    }

    /// Looks whether the vehicle stands, and adds the increment to what was measured at rest if it does.
    fn handle_imu(&mut self, end: Micros, increment: &ImuIncrement) -> Result<(), NavError> {
        let follows = self.check_imu(end, increment);
        if follows.is_err() {
            self.start_over_because(Missing::ImuData);
        }
        self.time = None;
        self.standstill.update(increment)?;
        self.noise_meter.add(increment);
        self.time = Some(end);
        let is_new = self.standstill.finished_block().is_some();
        if is_new {
            self.allow_for_noise();
        }
        if self.is_at_rest() {
            if let Err(reason) = self.standing {
                let since = Micros(end.0.saturating_sub(increment.interval.0));
                self.standing = Ok(Rest::since(since, reason.hidden_movement()));
            }
            let noise = self.noise();
            let rest = self.standing.as_mut().ok();
            if let Some(moved) = rest.and_then(|rest| rest.add_increment(increment, &noise)) {
                self.start_over_because(Missing::HiddenMovement(moved));
            }
        } else if let Some(movement) = self.standstill.movement().filter(|_| is_new) {
            let excess = self.excess_in_the_way();
            self.standing = Err(excess.map_or(Missing::Moving(movement), Missing::TooNoisy));
        }
        follows
    }

    /// Checks the numbers of an IMU sample, and that it follows on from the one before.
    fn check_imu(&self, end: Micros, increment: &ImuIncrement) -> Result<(), NavError> {
        increment.check()?;
        let expected = |start: Micros| Micros(start.0.saturating_add(increment.interval.0));
        match self.time.map(expected) {
            Some(expected) if expected != end => Err(NavError::TimeMismatch { expected, found: end }),
            _ => Ok(()),
        }
    }

    /// Adds a fix of GNSS to what was measured at rest, unless its velocity says that the vehicle moves.
    fn handle_gnss(&mut self, measured_at: Micros, fix: &GnssFix) -> Result<(), NavError> {
        fix.check()?;
        if self.config.position_from != PositionOrigin::Gnss {
            return Ok(());
        }
        let velocity = velocity_along_ned(fix);
        let speed = velocity.and_then(|(velocity, covariance)| beyond_doubt(&velocity, &covariance));
        if let Some(speed) = speed {
            let speed = HiddenMovement::Speed(Velocity::new::<meter_per_second>(speed));
            self.start_over_because(Missing::HiddenMovement(speed));
        } else if let Some(second) = self.second_of(measured_at) {
            if fix.has_height {
                second.add_fix(&fix.position, &fix.position_covariance);
            }
            if let Some((velocity, covariance)) = velocity {
                second.add_velocity(velocity, covariance);
            }
        }
        Ok(())
    }

    /// Adds a position from another source than GNSS to what was measured at rest, if it is the one that is asked.
    fn handle_other_position(&mut self, measured_at: Micros, fix: &PositionFix) -> Result<(), NavError> {
        fix.check()?;
        if self.config.position_from == PositionOrigin::Other(fix.source)
            && let Some(second) = self.second_of(measured_at)
        {
            second.add_fix(&fix.position, &fix.covariance);
            second.add_lever_arm(&fix.lever_arm);
        }
        Ok(())
    }

    /// Adds a heading to what was measured at rest, if it is from the source that is asked.
    fn handle_heading(&mut self, measured_at: Micros, fix: &HeadingFix) -> Result<(), NavError> {
        fix.check()?;
        if self.config.heading_from == HeadingOrigin::Other(fix.source)
            && let Some(second) = self.second_of(measured_at)
        {
            second.add_heading(fix);
        }
        Ok(())
    }

    /// What is missing if the source of the position has this problem.
    const fn missing_fixes(&self, problem: SensorProblem) -> Missing {
        match self.config.position_from {
            // Nothing is ever missing of a stated one.
            PositionOrigin::Gnss | PositionOrigin::Stated(_) => Missing::Fixes(problem),
            PositionOrigin::Other(source) => Missing::Positions { source, problem },
        }
    }

    fn start_over_because(&mut self, reason: Missing) {
        self.excess = None;
        self.measured = None;
        self.noise_meter = NoiseMeter::new();
        self.standstill.start_over();
        self.standing = Err(reason);
    }

    /// Where to put a measurement from `measured_at`: nowhere if the vehicle didn't stand then.
    fn second_of(&mut self, measured_at: Micros) -> Option<&mut Averages> {
        self.standing.as_mut().ok()?.second_of(measured_at)
    }

    /// Levels the vehicle with the mean specific force, which points up at rest (Groves section 5.6.3).
    fn tilt(&self, averages: &Averages) -> Tilt {
        let force = averages.imu.specific_force();
        let (forward, right, down) = (force.si().x, force.si().y, force.si().z);
        let levelled = Rot::from_roll_pitch_heading(RollPitchHeading {
            roll: Angle::new::<radian>(libm::atan2(-right, -down)),
            pitch: Angle::new::<radian>(libm::atan2(forward, libm::hypot(right, down))),
            heading: Angle::default(),
        });
        let uncertain = libm::sqrt(self.force_variance(averages));
        let sigma = libm::hypot(self.config.biases.accel.value, uncertain) / force.si().norm();
        Tilt { levelled, sigma }
    }

    /// The variance that the noise and the walk of the bias leave in the mean specific force, in (m/s^2)^2.
    fn force_variance(&self, averages: &Averages) -> f64 {
        let InsNoise { accel, accel_bias, .. } = self.noise();
        averages.averaged(accel.si()) + averages.walked(accel_bias.si())
    }

    /// Where the antenna is, or whatever else the fixes are of.
    fn antenna(&self, rest: &Rest) -> Result<Antenna, SensorProblem> {
        if let PositionOrigin::Stated(stated) = self.config.position_from {
            return Ok(Antenna::at(&stated));
        }
        let (position, covariance) = rest.position()?;
        let place = Geodetic::from_ecef(&Vec3::from_si(position)).map_err(|_| SensorProblem::Silent)?;
        let lever_arm = rest.lever_arm().map_or(self.ins.gnss_lever_arm, Vec3::from_si);
        Ok(Antenna {
            place,
            lever_arm,
            covariance,
        })
    }

    /// The heading from where the settings say.
    ///
    /// # Errors
    ///
    /// Returns why there is none, or `None` if all that it lacks is the position.
    fn heading(&self, rest: &Rest, tilt: &Tilt, antenna: Option<&Antenna>) -> Result<StatedHeading, Option<Missing>> {
        let heading = match self.config.heading_from {
            HeadingOrigin::Magnetometer => self.magnetic_heading(rest, tilt),
            HeadingOrigin::EarthRate => self.heading_from_earth_rate(rest, tilt, &antenna.ok_or(None)?.place),
            HeadingOrigin::Other(source) => outside_heading(rest, source),
            HeadingOrigin::Stated(stated) => Ok(stated),
        };
        heading.map_err(Some)
    }

    /// The heading at `place` that the mean rate of turn shows since the vehicle stands: that of the Earth points north
    /// along the ground.
    fn heading_from_earth_rate(&self, rest: &Rest, tilt: &Tilt, place: &Geodetic) -> Result<StatedHeading, Missing> {
        let all = rest.all();
        let noise = libm::sqrt(all.averaged(self.noise().gyro.si()));
        // The bias that the gyroscope may have at any time. What it walks meanwhile is in there.
        let sensor = libm::hypot(self.config.biases.gyro.value, noise);
        let earth = *(place.ned_to_ecef().inverse() * earth_rate()).si();
        heading_from_rate(*(tilt.levelled * all.imu.rate()).si(), earth, sensor, tilt.sigma)
    }

    fn magnetic_heading(&self, rest: &Rest, tilt: &Tilt) -> Result<StatedHeading, Missing> {
        let earth = self.ins.magnetic_field.ok_or(Missing::MagneticModel)?;
        let (measured, noise) = rest.field().map_err(Missing::MagSamples)?;
        let measured = tilt.levelled * Vec3::<Body, MagneticField>::from_si(measured);
        let off = FieldSigmas {
            sensor: libm::hypot(self.config.biases.mag.value, libm::sqrt(noise.m11)),
            unmodeled: self.ins.unmodeled_magnetic_field.value,
            tilt: tilt.sigma,
        };
        heading_of(measured, earth, &off)
    }

    /// The mean height that the barometer gives, with its variance. `None` if there is no barometer and none is needed.
    ///
    /// # Errors
    ///
    /// Returns what is wrong with its samples, if the barometer is needed.
    fn baro_height(&self, rest: &Rest) -> Result<Option<(f64, f64)>, SensorProblem> {
        match rest.baro_height() {
            Ok((height, noise)) => {
                let walked = rest.newest().walked(self.ins.noise.baro_bias.si());
                Ok(Some((height.x, noise.x + walked)))
            }
            Err(problem) if self.config.needs_barometer => Err(problem),
            Err(_) => Ok(None),
        }
    }

    /// Puts the parts together.
    fn state(
        &self,
        averages: &Averages,
        tilt: &Tilt,
        antenna: &Antenna,
        heading: StatedHeading,
        baro_height: Option<(f64, f64)>,
    ) -> StartState {
        let AlignmentConfig { biases, .. } = self.config;
        let InsNoise { gyro, gyro_bias, .. } = self.noise();
        let turn = Rot::<Ned, Ned>::from_raw(UnitQuaternion::from_axis_angle(
            &Vector3::z_axis(),
            heading.heading.value,
        ));
        let to_ned = turn * tilt.levelled;
        let attitude = antenna.place.ned_to_ecef() * to_ned;
        let lever_arm = antenna.lever_arm;
        // The lever arm along down makes the antenna lower.
        let height = antenna.place.height().value + (to_ned * lever_arm).si().z;
        // A heading that is off turns the part of the Earth's rate that is along the ground.
        let earth_along_ground = earth_rate().norm().value * libm::cos(antenna.place.latitude().value);
        let turned = earth_along_ground * heading.sigma.value;
        let gyro_variance = averages.averaged(gyro.si()) + averages.walked(gyro_bias.si()) + turned * turned;
        let (baro, baro_sigma) = baro_height.map_or((0.0, biases.baro.value), |(baro_height, variance)| {
            (baro_height - height, libm::sqrt(antenna.covariance.m33 + variance))
        });
        StartState {
            time: averages.end(),
            position: antenna.place.to_ecef() - attitude * lever_arm,
            velocity: Vec3::zeros(),
            attitude,
            biases: StartBiases {
                gyro: averages.imu.rate() - attitude.inverse() * earth_rate(),
                baro: Length::new::<meter>(baro),
                ..StartBiases::default()
            },
            sigmas: StartSigmas {
                // One number holds for every direction, so it must cover the worst one.
                position: Length::new::<meter>(libm::sqrt(antenna.covariance.diagonal().max())),
                velocity: Velocity::new::<meter_per_second>(VELOCITY_SIGMA),
                tilt: Angle::new::<radian>(tilt.sigma),
                heading: heading.sigma,
                accel_bias: biases.accel,
                gyro_bias: AngularVelocity::new::<radian_per_second>(libm::sqrt(gyro_variance)),
                baro_bias: Length::new::<meter>(baro_sigma),
                mag_bias: biases.mag,
            },
        }
    }
}

/// The heading that `source` gave.
fn outside_heading(rest: &Rest, source: SourceId) -> Result<StatedHeading, Missing> {
    let (heading, sigma) = rest
        .heading()
        .map_err(|problem| Missing::Headings { source, problem })?;
    if sigma.value > MOST_UNCERTAIN_HEADING {
        return Err(Missing::HeadingTooUncertain { source, sigma });
    }
    Ok(StatedHeading { heading, sigma })
}

/// The heading of a vehicle that would measure the rate `levelled` if it headed north, where the Earth turns at `earth`. All
/// along north, east and down in rad/s. The rate is uncertain by `sensor` on each axis, and the levelling by `tilt` in
/// radians.
fn heading_from_rate(
    levelled: Vector3<f64>,
    earth: Vector3<f64>,
    sensor: f64,
    tilt: f64,
) -> Result<StatedHeading, Missing> {
    let (found, expected) = (levelled.xy(), earth.xy());
    let off_horizontal = libm::hypot(sensor, tilt * earth.z);
    let off_vertical = libm::hypot(sensor, tilt * expected.norm());
    let sigma = Angle::new::<radian>(off_horizontal / expected.norm());
    if sigma.value > MOST_UNCERTAIN_HEADING {
        return Err(Missing::GyroTooCoarse { sigma });
    }
    let faster = found.norm() - expected.norm();
    let deeper = levelled.z - earth.z;
    let normalized = |residual: f64, deviation: f64| {
        if residual == 0.0 { 0.0 } else { residual / deviation }
    };
    if Vector2::new(normalized(faster, off_horizontal), normalized(deeper, off_vertical)).norm_squared() > MOST_OF_TWO {
        return Err(Missing::NotTheEarthRate {
            horizontal: AngularVelocity::new::<radian_per_second>(faster),
            vertical: AngularVelocity::new::<radian_per_second>(deeper),
        });
    }
    let heading = Angle::new::<radian>(libm::atan2(found.perp(&expected), found.dot(&expected)));
    Ok(StatedHeading { heading, sigma })
}

/// How a vehicle leans.
struct Tilt {
    /// Its attitude if it headed north.
    levelled: Rot<Body, Ned>,
    /// The standard deviation about north and about east, in radians.
    sigma: f64,
}

/// Where the antenna is, or whatever else the fixes are of.
struct Antenna {
    place: Geodetic,
    /// From the point that the state describes to it.
    lever_arm: Vec3<Body, Position>,
    /// That of one fix along north, east and down, in m^2.
    covariance: Matrix3<f64>,
}

impl Antenna {
    /// The point that the state describes, where the caller says that it is.
    fn at(stated: &StatedPosition) -> Self {
        Self {
            place: stated.place,
            lever_arm: Vec3::zeros(),
            covariance: Matrix3::from_diagonal_element(stated.sigma.value * stated.sigma.value),
        }
    }
}

/// How far a levelled magnetic field is off, as standard deviations.
struct FieldSigmas {
    /// By the magnetometer's bias and noise on each axis, in teslas.
    sensor: f64,
    /// By fields that aren't modeled, on each axis, in teslas.
    unmodeled: f64,
    /// By the levelling, in radians.
    tilt: f64,
}

/// The heading of a vehicle that would measure the field `levelled` if it headed north, where that of the Earth is
/// `earth`.
fn heading_of(
    levelled: Vec3<Ned, MagneticField>,
    earth: Vec3<Ned, MagneticField>,
    off: &FieldSigmas,
) -> Result<StatedHeading, Missing> {
    let (found, expected) = (levelled.si().xy(), earth.si().xy());
    // A tilt turns a part of the field along down into one along the ground, and the other way round.
    let off_horizontal = libm::hypot(off.sensor, off.tilt * earth.si().z);
    let off_vertical = libm::hypot(off.sensor, off.tilt * expected.norm());
    let sigma = Angle::new::<radian>(libm::hypot(off_horizontal, off.unmodeled) / expected.norm());
    if sigma.value > MOST_UNCERTAIN_HEADING {
        let with_a_perfect_sensor = libm::hypot(off.tilt * earth.si().z, off.unmodeled) / expected.norm();
        return Err(if with_a_perfect_sensor > MOST_UNCERTAIN_HEADING {
            Missing::FieldTooWeak { sigma }
        } else {
            Missing::MagBiasTooLarge { sigma }
        });
    }
    let stronger = found.norm() - expected.norm();
    let deeper = levelled.si().z - earth.si().z;
    let squares = Vector2::new(stronger / off_horizontal, deeper / off_vertical).norm_squared();
    if squares > MOST_OF_TWO || horizontal(levelled).is_none() {
        return Err(Missing::Disturbed {
            horizontal: MagneticFluxDensity::new::<tesla>(stronger),
            vertical: MagneticFluxDensity::new::<tesla>(deeper),
        });
    }
    // The further the vehicle has turned to the right, the further to the left the field seems to point.
    let heading = Angle::new::<radian>(libm::atan2(found.perp(&expected), found.dot(&expected)));
    Ok(StatedHeading { heading, sigma })
}

/// The velocity of a fix along north, east and down in m/s, with its covariance. `None` if it has none.
fn velocity_along_ned(fix: &GnssFix) -> Option<(Vector3<f64>, Matrix3<f64>)> {
    match &fix.velocity {
        FixVelocity::None => None,
        FixVelocity::Ground {
            north,
            east,
            covariance,
        } => {
            // Down isn't known. As a zero it says nothing, whatever its variance is.
            let mut padded = Matrix3::identity();
            padded.fixed_view_mut::<2, 2>(0, 0).copy_from(covariance.si());
            Some((Vector3::new(north.value, east.value, 0.0), padded))
        }
        FixVelocity::Full { velocity, covariance } => {
            let to_ned = Geodetic::from_ecef(&fix.position).ok()?.ned_to_ecef().inverse();
            Some((*(to_ned * *velocity).si(), *covariance.si()))
        }
    }
}

#[cfg(test)]
mod tests;
