//! A vehicle that seems to stand, and whether it really does.
//!
//! What it measured last is held against what it measured when it came to stand. Everything that can creep away unseen
//! by the [`Standstill`](crate::Standstill) shows there, if one waits long enough.

use estimate::consistency::nees;
use nalgebra::{Matrix3, Vector3};
use uom::si::angle::radian;
use uom::si::f64::{Angle, Length, MagneticFluxDensity, Velocity};
use uom::si::length::meter;
use uom::si::magnetic_flux_density::tesla;
use uom::si::velocity::meter_per_second;

use super::averages::{Averages, Mean};
use super::missing::{HiddenMovement, Missing};
use crate::standstill::MOST_OF_THREE;
use crate::{Geodetic, ImuIncrement, InsNoise, Micros, Vec3};

const SECOND: Micros = Micros(1_000_000);
/// The ten newest seconds, and the one that goes on.
///
/// In ten, a receiver that measures once a second gives ten fixes, and the noise of a small gyroscope on a vehicle that
/// shakes it is down to 0.02 degrees per second.
const SECONDS: usize = 11;
/// The first five seconds are compared with the newest five.
const HALF: usize = 5;
/// For how long a sensor has to be heard, so that it has measured in both halves of the newest ten seconds.
pub(super) const HEARD_ENOUGH: Micros = Micros(5_000_000);

/// What was measured since a vehicle came to stand: the newest ten seconds, and the first five to compare them with.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rest {
    since: Micros,
    /// The movement that ended the rest before this one.
    after: Option<HiddenMovement>,
    /// The first five seconds, or the first second of a sensor that began later. `None` until ten seconds are over.
    first: Option<Averages>,
    /// The newest seconds. The last one goes on. Those that are still to come are empty, and at the front.
    seconds: [Averages; SECONDS],
}

impl Rest {
    pub(super) fn since(since: Micros, after: Option<HiddenMovement>) -> Self {
        Self {
            since,
            after,
            first: None,
            seconds: [Averages::since(since); SECONDS],
        }
    }

    /// Adds what the IMU measured next. At the end of each second, it returns what has moved since the vehicle came to
    /// stand, if something has.
    pub(super) fn add_increment(&mut self, increment: &ImuIncrement, noise: &InsNoise) -> Option<HiddenMovement> {
        let [.., current] = &mut self.seconds;
        current.add_increment(increment);
        if current.imu.duration < SECOND {
            return None;
        }
        self.seconds.rotate_left(1);
        let [.., last, current] = &mut self.seconds;
        *current = Averages::since(last.end());
        if !self.is_long_enough() {
            return None;
        }
        self.remember_first();
        self.moved(noise)
    }

    /// Keeps the first of what each sensor measured, before that is too old to be among the newest.
    fn remember_first(&mut self) {
        let mut older = Averages::of_all(self.seconds.split_at(HALF).0);
        if self.stray_fix().is_some() {
            // Nobody knows yet which of them are right.
            older.antenna = Mean::new();
        }
        let first = self.first.get_or_insert(older);
        if first.field.is_empty() {
            first.field = older.field;
        }
        if first.antenna.is_empty() {
            first.antenna = older.antenna;
        }
    }

    /// Whether ten seconds are over.
    const fn is_long_enough(&self) -> bool {
        let [oldest, ..] = &self.seconds;
        oldest.imu.duration.0 > 0
    }

    /// The second that a measurement from `measured_at` belongs to. `None` if that is too old, or from before the
    /// vehicle stood.
    pub(super) fn second_of(&mut self, measured_at: Micros) -> Option<&mut Averages> {
        self.seconds.iter_mut().rev().find(|second| second.since <= measured_at)
    }

    /// The newest ten seconds, or all if there haven't been as many.
    pub(super) fn newest(&self) -> Averages {
        Averages::of_all(&self.seconds)
    }

    /// The mean of what a sensor measured in the newest ten seconds. `None` if it hasn't measured in both halves of
    /// them, because there is nothing then to hold its newest measurements against.
    ///
    /// Until ten seconds are over, the newer half is enough. There is no start by then anyway.
    pub(super) fn mean_of<const D: usize>(&self, sensor: fn(&Averages) -> &Mean<D>) -> Option<Mean<D>> {
        let (older, newer) = self.seconds.split_at(HALF);
        let has_measured = |half: &[Averages]| half.iter().any(|second| !sensor(second).is_empty());
        let is_enough = has_measured(newer) && (has_measured(older) || !self.is_long_enough());
        is_enough.then(|| Mean::of_all(self.seconds.iter().map(sensor)))
    }

    /// For how many full seconds a sensor has been heard that has no [mean](Self::mean_of): those after the second of
    /// its first measurement in the newer half, without the one that goes on.
    pub(super) fn heard<const D: usize>(&self, sensor: fn(&Averages) -> &Mean<D>) -> Micros {
        let newer = self.seconds.iter().skip(HALF);
        let since_the_first = newer.skip_while(|second| sensor(second).is_empty());
        Micros(since_the_first.skip(2).map(|_| SECOND.0).sum())
    }

    /// Why this rest isn't enough for a start yet.
    pub(super) fn doubt(&self) -> Option<Missing> {
        if self.is_long_enough() {
            self.stray_fix().map(Missing::FixesDisagree)
        } else {
            Some(Missing::Time {
                since: self.since,
                after: self.after,
            })
        }
    }

    /// What is different now from when the vehicle came to stand, if noise, the walk of the biases and the errors of the
    /// fixes don't explain it.
    fn moved(&self, noise: &InsNoise) -> Option<HiddenMovement> {
        let first = self.first.as_ref()?;
        let newest = Averages::of_all(self.seconds.split_at(HALF).1);
        speed(&self.newest())
            .or_else(|| tilted(first, &newest, noise))
            .or_else(|| field_changed(first, &newest, noise))
            .or_else(|| self.displaced(first, &newest))
    }

    /// How far the vehicle is from where it came to stand. A stray fix is no movement: that holds the start back for as
    /// long as it is among the newest.
    fn displaced(&self, first: &Averages, newest: &Averages) -> Option<HiddenMovement> {
        let displaced = distance(&first.antenna, &newest.antenna)?;
        self.stray_fix()
            .is_none()
            .then_some(HiddenMovement::Distance(displaced))
    }

    /// How far the fixes of one second are from all others, if their errors don't explain it. The largest such distance.
    fn stray_fix(&self) -> Option<Length> {
        let seconds = || self.seconds.iter().enumerate();
        let to_others = |(index, second): (usize, &Averages)| {
            let others = seconds().filter(|(other, _)| *other != index);
            distance(&second.antenna, &Mean::of_all(others.map(|(_, other)| &other.antenna)))
        };
        seconds()
            .filter_map(to_others)
            .max_by(|one, other| one.value.total_cmp(&other.value))
    }
}

/// The length of `difference`, if it is more than errors with this covariance explain. Chance takes it there once in a
/// million times, and less often if one of the three numbers is always zero.
pub(super) fn beyond_doubt(difference: &Vector3<f64>, covariance: &Matrix3<f64>) -> Option<f64> {
    let squares = nees(difference, covariance, &Vector3::zeros()).ok()?;
    (squares > MOST_OF_THREE).then(|| difference.norm())
}

/// The mean velocity that the fixes give, if it isn't zero.
fn speed(averages: &Averages) -> Option<HiddenMovement> {
    let (velocity, covariance) = averages.velocity.with_covariance()?;
    let speed = beyond_doubt(&velocity, &covariance)?;
    Some(HiddenMovement::Speed(Velocity::new::<meter_per_second>(speed)))
}

/// How far the direction of gravity along the body axes has turned.
fn tilted(first: &Averages, newest: &Averages, noise: &InsNoise) -> Option<HiddenMovement> {
    let [before, after] = [first, newest].map(|part| *part.imu.specific_force().si());
    let averaged = first.averaged(noise.accel.si()) + newest.averaged(noise.accel.si());
    let variance = averaged + walked_between(first, newest, noise.accel_bias.si());
    // For small angles, the turn from one vector to the other in radians.
    let turn = before.cross(&after) / before.norm_squared();
    let variance = Matrix3::from_diagonal_element(variance / before.norm_squared());
    beyond_doubt(&turn, &variance).map(|angle| HiddenMovement::Tilt(Angle::new::<radian>(angle)))
}

/// How much the magnetic field has changed along the body axes.
fn field_changed(first: &Averages, newest: &Averages, noise: &InsNoise) -> Option<HiddenMovement> {
    let (before, uncertain_before) = first.field.with_covariance()?;
    let (after, uncertain_after) = newest.field.with_covariance()?;
    let walked = Matrix3::from_diagonal_element(walked_between(first, newest, noise.mag_bias.si()));
    let change = beyond_doubt(&(after - before), &(uncertain_before + uncertain_after + walked))?;
    Some(HiddenMovement::FieldChange(MagneticFluxDensity::new::<tesla>(change)))
}

/// The variance of a random walk of the density `walk` from the end of `first` until that of `newest`.
fn walked_between(first: &Averages, newest: &Averages, walk: f64) -> f64 {
    let seconds = newest.end().as_seconds() - first.end().as_seconds();
    walk * walk * seconds
}

/// How far two means of positions are apart, if the errors of single fixes don't explain it.
fn distance(here: &Mean<3>, there: &Mean<3>) -> Option<Length> {
    let (here, uncertain_here) = here.with_covariance_of_one()?;
    let (there, uncertain_there) = there.with_covariance_of_one()?;
    let to_ned = Geodetic::from_ecef(&Vec3::from_si(here)).ok()?.ned_to_ecef().inverse();
    let apart = to_ned.raw() * (there - here);
    beyond_doubt(&apart, &(uncertain_here + uncertain_there)).map(Length::new::<meter>)
}
