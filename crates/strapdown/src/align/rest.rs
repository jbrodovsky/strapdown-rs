//! A vehicle that seems to stand, and whether it really does.
//!
//! What it measured last is held against what it measured when it came to stand. Everything that can creep away unseen
//! by the [`Standstill`](crate::Standstill) shows there, if one waits long enough.

use estimate::consistency::nees;
use nalgebra::{Matrix1, Matrix3, Vector1, Vector2, Vector3};
use uom::si::angle::radian;
use uom::si::f64::{Angle, Length, MagneticFluxDensity, Velocity};
use uom::si::length::meter;
use uom::si::magnetic_flux_density::tesla;
use uom::si::velocity::meter_per_second;

use super::averages::{Averages, Mean};
use super::missing::{HiddenMovement, Missing, SensorProblem};
use crate::standstill::{ImuSum, MOST_OF_THREE};
use crate::{Geodetic, ImuIncrement, InsNoise, Micros, Vec3};

const SECOND: Micros = Micros(1_000_000);
/// The ten newest seconds, and the one that goes on.
///
/// In ten, a receiver that measures once a second gives ten fixes, and the noise of a small gyroscope on a vehicle that
/// shakes it is down to 0.02 degrees per second.
const SECONDS: usize = 11;
/// The first five seconds are compared with the newest five.
const HALF: usize = 5;
/// For how long a vehicle has to stand, so that all but the second that goes on are over.
pub(super) const STOOD_ENOUGH: Micros = Micros(10_000_000);
/// For how long a sensor has to be heard, so that it has measured in both halves of the newest ten seconds.
pub(super) const HEARD_ENOUGH: Micros = Micros(5_000_000);
/// How much the height of a barometer changes with the wind and with doors, as a deviation in m. 4 m are 48 Pa.
///
/// It takes 22 m to be [`beyond_doubt`] then, or 270 Pa, which is all the pressure of a wind of 21 m/s. One second that
/// is off by less puts the mean of all of them off by 2 m, and the height of a fix is hardly known as well as that.
const PRESSURE_VARIES: f64 = 4.0;

/// How far two means of one sensor are apart, in SI units, if its errors don't explain it.
type Apart<const D: usize> = fn(&Mean<D>, &Mean<D>) -> Option<f64>;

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
    /// All that the IMU measured since the vehicle stands.
    imu: ImuSum,
}

impl Rest {
    pub(super) fn since(since: Micros, after: Option<HiddenMovement>) -> Self {
        Self {
            since,
            after,
            first: None,
            seconds: [Averages::since(since); SECONDS],
            imu: ImuSum::zero(),
        }
    }

    /// Adds what the IMU measured next. At the end of each second, it returns what has moved since the vehicle came to
    /// stand, if something has.
    pub(super) fn add_increment(&mut self, increment: &ImuIncrement, noise: &InsNoise) -> Option<HiddenMovement> {
        self.imu.add(increment);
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
        if self.stray_heading().is_some() {
            older.heading = Mean::new();
        }
        let first = self.first.get_or_insert(older);
        if first.field.is_empty() {
            first.field = older.field;
        }
        if first.heading.is_empty() {
            first.heading = older.heading;
        }
        if first.antenna.is_empty() {
            first.antenna = older.antenna;
        }
    }

    /// Forgets the fixes, because others follow that can't be compared with them.
    pub(super) fn forget_fixes(&mut self) {
        let first = self.first.iter_mut();
        first.chain(&mut self.seconds).for_each(Averages::forget_fixes);
    }

    /// Forgets all that shows the heading, because that comes from elsewhere from now on.
    pub(super) fn forget_headings(&mut self) {
        let first = self.first.iter_mut();
        first.chain(&mut self.seconds).for_each(Averages::forget_headings);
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

    /// What the IMU measured since the vehicle stands. It has nothing of the other sensors.
    pub(super) fn all(&self) -> Averages {
        Averages {
            imu: self.imu,
            ..Averages::since(self.since)
        }
    }

    /// For how long the vehicle has stood.
    pub(super) fn stood(&self) -> Micros {
        let [.., current] = &self.seconds;
        current.end().since(self.since).unwrap_or(Micros(0))
    }

    /// Why this rest is too short for a start, if it is.
    pub(super) fn too_short(&self) -> Option<Missing> {
        (!self.is_long_enough()).then(|| Missing::Time {
            stood: self.stood(),
            after: self.after,
        })
    }

    /// The mean position of the fixes, and how uncertain one of them is.
    pub(super) fn position(&self) -> Result<(Vector3<f64>, Matrix3<f64>), SensorProblem> {
        let fixes = self.mean_of(|second| &second.antenna, positions_apart, off_by_length)?;
        fixes.with_covariance_of_one().ok_or(SensorProblem::Silent)
    }

    /// The mean lever arm of the fixes. `None` if they brought none.
    pub(super) fn lever_arm(&self) -> Option<Vector3<f64>> {
        let (lever_arm, _) = self.newest().lever_arm.with_covariance_of_one()?;
        Some(lever_arm)
    }

    /// The mean height that the barometer gave, and how uncertain that is.
    pub(super) fn baro_height(&self) -> Result<(Vector1<f64>, Matrix1<f64>), SensorProblem> {
        let samples = self.mean_of(|second| &second.baro_height, heights_apart, off_by_length)?;
        samples.with_covariance().ok_or(SensorProblem::Silent)
    }

    /// The mean magnetic field, and how uncertain that is. A stray sample [shows as a change](field_changed).
    pub(super) fn field(&self) -> Result<(Vector3<f64>, Matrix3<f64>), SensorProblem> {
        let samples = self.mean_of(|second| &second.field, |_, _| None, off_by_length)?;
        samples.with_covariance().ok_or(SensorProblem::Silent)
    }

    /// The mean heading that another source gave, and how uncertain one of its headings is.
    pub(super) fn heading(&self) -> Result<(Angle, Angle), SensorProblem> {
        let off_by = |angle| SensorProblem::DisagreesOnHeading(Angle::new::<radian>(angle));
        let headings = self.mean_of(|second| &second.heading, headings_apart, off_by)?;
        if let Some(angle) = self.scattered_headings() {
            return Err(off_by(angle));
        }
        let (arrow, covariance) = headings.with_covariance_of_one().ok_or(SensorProblem::Silent)?;
        Ok((
            Angle::new::<radian>(libm::atan2(arrow.y, arrow.x)),
            Angle::new::<radian>(libm::sqrt(covariance.m11)),
        ))
    }

    /// The mean of what a sensor measured in the newest ten seconds. `off_by` says that one of them is so far off.
    ///
    /// It has to have measured in both halves of them, because there is nothing otherwise to hold its newest measurements
    /// against. Until ten seconds are over, the newer half is enough. There is no start by then anyway.
    fn mean_of<const D: usize>(
        &self,
        sensor: fn(&Averages) -> &Mean<D>,
        apart: Apart<D>,
        off_by: fn(f64) -> SensorProblem,
    ) -> Result<Mean<D>, SensorProblem> {
        let (older, newer) = self.seconds.split_at(HALF);
        let has_measured = |half: &[Averages]| half.iter().any(|second| !sensor(second).is_empty());
        if !has_measured(newer) {
            return Err(SensorProblem::Silent);
        }
        if self.is_long_enough() && !has_measured(older) {
            // The second of its first measurement and the one that goes on aren't full ones.
            let since_the_first = newer.iter().skip_while(|second| sensor(second).is_empty());
            let full_seconds = since_the_first.skip(2).map(|_| SECOND.0);
            return Err(SensorProblem::HeardFor(Micros(full_seconds.sum())));
        }
        if let Some(distance) = self.stray_second(sensor, apart) {
            return Err(off_by(distance));
        }
        Ok(Mean::of_all(self.seconds.iter().map(sensor)))
    }

    /// What is different now from when the vehicle came to stand, if noise, the walk of the biases and the errors of the
    /// fixes don't explain it.
    fn moved(&self, noise: &InsNoise) -> Option<HiddenMovement> {
        let first = self.first.as_ref()?;
        let newest = Averages::of_all(self.seconds.split_at(HALF).1);
        speed(&self.newest())
            .or_else(|| tilted(first, &newest, noise))
            .or_else(|| field_changed(first, &newest, noise))
            .or_else(|| self.turned(first, &newest))
            .or_else(|| self.displaced(first, &newest))
    }

    /// How far the vehicle is from where it came to stand. A stray fix is no movement: that holds the start back for as
    /// long as it is among the newest.
    fn displaced(&self, first: &Averages, newest: &Averages) -> Option<HiddenMovement> {
        let displaced = positions_apart(&first.antenna, &newest.antenna)?;
        self.stray_fix()
            .is_none()
            .then_some(HiddenMovement::Distance(Length::new::<meter>(displaced)))
    }

    /// How far the heading that another source gives has turned. A stray one is no movement either.
    fn turned(&self, first: &Averages, newest: &Averages) -> Option<HiddenMovement> {
        let turn = turned(first, newest)?;
        self.stray_heading()
            .is_none()
            .then_some(HiddenMovement::Turn(Angle::new::<radian>(turn)))
    }

    /// How far what a sensor measured in one second is [`Apart`] from all the rest. The largest such distance.
    fn stray_second<const D: usize>(&self, sensor: fn(&Averages) -> &Mean<D>, apart: Apart<D>) -> Option<f64> {
        let seconds = || self.seconds.iter().map(sensor).enumerate();
        let from_others = |(index, second): (usize, &Mean<D>)| {
            let others = seconds().filter(|(other, _)| *other != index);
            apart(second, &Mean::of_all(others.map(|(_, other)| other)))
        };
        seconds().filter_map(from_others).max_by(f64::total_cmp)
    }

    fn stray_fix(&self) -> Option<f64> {
        self.stray_second(|second| &second.antenna, positions_apart)
    }

    /// How far a heading is off the others, if one is stray. It doesn't matter whether that is within a second.
    fn stray_heading(&self) -> Option<f64> {
        self.scattered_headings()
            .or_else(|| self.stray_second(|second| &second.heading, headings_apart))
    }

    /// How far the headings of one second, or all of them, are [`scattered`]. The largest such angle.
    fn scattered_headings(&self) -> Option<f64> {
        let all = self.newest().heading;
        let seconds = self.seconds.iter().map(|second| &second.heading);
        seconds.chain([&all]).filter_map(scattered).max_by(f64::total_cmp)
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

/// The angle between two parts of a rest, if the errors of the headings from another source don't explain it.
///
/// Each heading counts as if it had an error of its own, unlike in [`headings_apart`]. An error that wanders can then look
/// like a turn. But if ten headings a second counted as one, a vehicle that turns at 0.2 degrees per second would have a
/// start for a quarter of the time, and each with a wrong bias of the gyroscope.
fn turned(first: &Averages, newest: &Averages) -> Option<f64> {
    let (before, uncertain_before) = first.heading.with_covariance()?;
    let (after, uncertain_after) = newest.heading.with_covariance()?;
    angle_beyond_doubt(before, after, uncertain_before.m11 + uncertain_after.m11)
}

/// The variance of a random walk of the density `walk` from the end of `first` until that of `newest`.
fn walked_between(first: &Averages, newest: &Averages, walk: f64) -> f64 {
    let seconds = newest.end().as_seconds() - first.end().as_seconds();
    walk * walk * seconds
}

/// How far two means of positions are apart, if the errors of single fixes don't explain it.
fn positions_apart(here: &Mean<3>, there: &Mean<3>) -> Option<f64> {
    let (here, uncertain_here) = here.with_covariance_of_one()?;
    let (there, uncertain_there) = there.with_covariance_of_one()?;
    let to_ned = Geodetic::from_ecef(&Vec3::from_si(here)).ok()?.ned_to_ecef().inverse();
    let apart = to_ned.raw() * (there - here);
    beyond_doubt(&apart, &(uncertain_here + uncertain_there))
}

/// How far two means of heights are apart, if neither their noise nor wind and doors explain it.
fn heights_apart(here: &Mean<1>, there: &Mean<1>) -> Option<f64> {
    let (here, uncertain_here) = here.with_covariance()?;
    let (there, uncertain_there) = there.with_covariance()?;
    let weather = Matrix1::new(PRESSURE_VARIES * PRESSURE_VARIES);
    let variance = uncertain_here + uncertain_there + weather;
    let apart = Vector3::new(there.x - here.x, 0.0, 0.0);
    beyond_doubt(&apart, &Matrix3::from_diagonal_element(variance.x))
}

/// How far two means of headings are apart, if the errors of single ones don't explain it.
fn headings_apart(here: &Mean<2>, there: &Mean<2>) -> Option<f64> {
    let (here, uncertain_here) = here.with_covariance_of_one()?;
    let (there, uncertain_there) = there.with_covariance_of_one()?;
    angle_beyond_doubt(here, there, uncertain_here.m11 + uncertain_there.m11)
}

/// How far headings are from their mean, if the errors of single ones don't explain it. The mean of headings that point
/// every way says nothing, although it has a direction.
///
/// Their arrows, all of length 1, have a mean that is the shorter the more they differ. For normal errors, its length
/// gives their variance.
fn scattered(headings: &Mean<2>) -> Option<f64> {
    let (arrow, uncertain) = headings.with_covariance_of_one()?;
    let length = arrow.norm().min(1.0);
    let variance = -2.0 * libm::log(length);
    // Two headings that differ by twice this angle have such a mean.
    (variance > MOST_OF_THREE * uncertain.m11).then(|| libm::acos(length))
}

/// The angle between two arrows, if it is more than errors with this variance explain.
fn angle_beyond_doubt(here: Vector2<f64>, there: Vector2<f64>, variance: f64) -> Option<f64> {
    let angle = libm::atan2(here.perp(&there), here.dot(&there));
    beyond_doubt(
        &Vector3::new(angle, 0.0, 0.0),
        &Matrix3::from_diagonal_element(variance),
    )
}

/// Says that a sensor was off by `distance` in m.
fn off_by_length(distance: f64) -> SensorProblem {
    SensorProblem::Disagrees(Length::new::<meter>(distance))
}
