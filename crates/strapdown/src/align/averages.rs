//! What the sensors measured during a part of a rest, averaged.

use nalgebra::{Matrix1, Matrix3, SMatrix, SVector, Vector1, Vector2, Vector3};

use crate::baro::height_deviation;
use crate::standstill::ImuSum;
use crate::{
    BaroSample, Body, Covariance, Ecef, HeadingFix, ImuIncrement, MagSample, Micros, NavError, Ned, Position, Vec3,
    pressure_height,
};

/// Independent measurements of the same `D` numbers, in SI units.
#[derive(Clone, Copy, Debug)]
pub(super) struct Mean<const D: usize> {
    count: f64,
    sum: SVector<f64, D>,
    covariances: SMatrix<f64, D, D>,
}

impl<const D: usize> Mean<D> {
    pub(super) fn new() -> Self {
        Self {
            count: 0.0,
            sum: SVector::zeros(),
            covariances: SMatrix::zeros(),
        }
    }

    /// All the measurements of `parts` in one.
    pub(super) fn of_all<'a>(parts: impl Iterator<Item = &'a Self>) -> Self {
        parts.fold(Self::new(), |mut all, part| {
            all.count += part.count;
            all.sum += part.sum;
            all.covariances += part.covariances;
            all
        })
    }

    fn add(&mut self, numbers: SVector<f64, D>, covariance: SMatrix<f64, D, D>) {
        self.count += 1.0;
        self.sum += numbers;
        self.covariances += covariance;
    }

    /// Whether nothing was measured.
    pub(super) const fn is_empty(&self) -> bool {
        self.count <= 0.0
    }

    /// The mean, and how uncertain **one** of the measurements is. This is for errors that last, which don't average
    /// out. `None` if nothing was measured.
    pub(super) fn with_covariance_of_one(&self) -> Option<(SVector<f64, D>, SMatrix<f64, D, D>)> {
        (!self.is_empty()).then(|| (self.sum / self.count, self.covariances / self.count))
    }

    /// The mean, and how uncertain it is if every measurement has errors of its own. `None` if nothing was measured.
    pub(super) fn with_covariance(&self) -> Option<(SVector<f64, D>, SMatrix<f64, D, D>)> {
        let (mean, covariance_of_one) = self.with_covariance_of_one()?;
        Some((mean, covariance_of_one / self.count))
    }
}

/// All that was measured during some time.
#[derive(Clone, Copy, Debug)]
pub(super) struct Averages {
    /// When that time began. The IMU data have its length.
    pub(super) since: Micros,
    pub(super) imu: ImuSum,
    /// The positions of the antenna along the Earth-fixed axes, with covariances along north, east and down.
    pub(super) antenna: Mean<3>,
    /// The lever arms that the positions came with. None if they are from GNSS, whose lever arm is a setting.
    pub(super) lever_arm: Mean<3>,
    /// The velocities of the antenna along north, east and down.
    pub(super) velocity: Mean<3>,
    /// What the barometer takes for the height.
    pub(super) baro_height: Mean<1>,
    /// What the magnetometer read along the body axes.
    pub(super) field: Mean<3>,
    /// The headings from another source, as arrows of length 1 along north and east. Angles have no mean where they jump
    /// from 180 to -180 degrees.
    pub(super) heading: Mean<2>,
}

impl Averages {
    pub(super) fn since(since: Micros) -> Self {
        Self {
            since,
            imu: ImuSum::zero(),
            antenna: Mean::new(),
            lever_arm: Mean::new(),
            velocity: Mean::new(),
            baro_height: Mean::new(),
            field: Mean::new(),
            heading: Mean::new(),
        }
    }

    /// All of `parts` in one, which follow on from one another.
    pub(super) fn of_all(parts: &[Self]) -> Self {
        let mut imu = ImuSum::zero();
        for part in parts {
            imu.append(&part.imu);
        }
        Self {
            since: parts.first().map_or(Micros(0), |first| first.since),
            imu,
            antenna: Mean::of_all(parts.iter().map(|part| &part.antenna)),
            lever_arm: Mean::of_all(parts.iter().map(|part| &part.lever_arm)),
            velocity: Mean::of_all(parts.iter().map(|part| &part.velocity)),
            baro_height: Mean::of_all(parts.iter().map(|part| &part.baro_height)),
            field: Mean::of_all(parts.iter().map(|part| &part.field)),
            heading: Mean::of_all(parts.iter().map(|part| &part.heading)),
        }
    }

    pub(super) fn add_increment(&mut self, increment: &ImuIncrement) {
        self.imu.add(increment);
    }

    pub(super) fn add_fix(&mut self, position: &Vec3<Ecef, Position>, covariance: &Covariance<Ned, Position>) {
        self.antenna.add(*position.si(), *covariance.si());
    }

    /// Adds the lever arm of a fix that brings its own.
    pub(super) fn add_lever_arm(&mut self, lever_arm: &Vec3<Body, Position>) {
        self.lever_arm.add(*lever_arm.si(), Matrix3::zeros());
    }

    /// Adds a velocity along north, east and down.
    pub(super) fn add_velocity(&mut self, velocity: Vector3<f64>, covariance: Matrix3<f64>) {
        self.velocity.add(velocity, covariance);
    }

    /// Forgets the fixes and all that came with them.
    pub(super) fn forget_fixes(&mut self) {
        self.antenna = Mean::new();
        self.lever_arm = Mean::new();
        self.velocity = Mean::new();
    }

    pub(super) fn add_baro(&mut self, sample: &BaroSample) -> Result<(), NavError> {
        let height = pressure_height(sample.pressure)?;
        let deviation = height_deviation(height, sample.sigma)?.value;
        self.baro_height
            .add(Vector1::new(height.value), Matrix1::new(deviation * deviation));
        Ok(())
    }

    pub(super) fn add_mag(&mut self, sample: &MagSample) {
        let variance = sample.sigma.value * sample.sigma.value;
        self.field
            .add(*sample.field.si(), SMatrix::from_diagonal_element(variance));
    }

    /// Adds a heading, with its variance in square radians along both axes.
    pub(super) fn add_heading(&mut self, fix: &HeadingFix) {
        let (sin, cos) = libm::sincos(fix.heading.value);
        let variance = fix.sigma.value * fix.sigma.value;
        self.heading
            .add(Vector2::new(cos, sin), SMatrix::from_diagonal_element(variance));
    }

    /// Forgets all that shows the heading.
    pub(super) fn forget_headings(&mut self) {
        self.field = Mean::new();
        self.heading = Mean::new();
    }

    /// The time of the newest IMU data.
    pub(super) const fn end(&self) -> Micros {
        Micros(self.since.0.saturating_add(self.imu.duration.0))
    }

    /// The variance that white noise of the density `noise` leaves in the mean of a sensor.
    pub(super) fn averaged(&self, noise: f64) -> f64 {
        noise * noise / self.imu.duration.as_seconds()
    }

    /// How far a random walk of the density `walk` is at the end from its mean over all this time, as a variance.
    pub(super) fn walked(&self, walk: f64) -> f64 {
        walk * walk * self.imu.duration.as_seconds() / 3.0
    }
}
