//! What the sensors measured since a vehicle stands, averaged.

use nalgebra::{Matrix1, SMatrix, SVector, Vector1};

use crate::baro::height_deviation;
use crate::standstill::ImuSum;
use crate::{BaroSample, GnssFix, ImuIncrement, MagSample, Micros, NavError, pressure_height};

/// Independent measurements of the same `D` numbers, in SI units.
#[derive(Clone, Copy, Debug)]
pub(super) struct Mean<const D: usize> {
    pub(super) count: f64,
    sum: SVector<f64, D>,
    covariances: SMatrix<f64, D, D>,
}

impl<const D: usize> Mean<D> {
    fn new() -> Self {
        Self {
            count: 0.0,
            sum: SVector::zeros(),
            covariances: SMatrix::zeros(),
        }
    }

    fn add(&mut self, numbers: SVector<f64, D>, covariance: SMatrix<f64, D, D>) {
        self.count += 1.0;
        self.sum += numbers;
        self.covariances += covariance;
    }

    /// The mean of the measurements, and that of their covariances: how uncertain one of them is, not their mean.
    /// `None` if nothing was measured.
    pub(super) fn get(&self) -> Option<(SVector<f64, D>, SMatrix<f64, D, D>)> {
        (self.count > 0.0).then(|| (self.sum / self.count, self.covariances / self.count))
    }
}

/// All that was measured since a vehicle stands.
#[derive(Clone, Copy, Debug)]
pub(super) struct Averages {
    /// Since when it stands.
    pub(super) since: Micros,
    pub(super) imu: ImuSum,
    /// The positions of the antenna along the Earth-fixed axes, with covariances along north, east and down.
    pub(super) antenna: Mean<3>,
    /// What the barometer takes for the height.
    pub(super) baro_height: Mean<1>,
    /// What the magnetometer read along the body axes.
    pub(super) field: Mean<3>,
}

impl Averages {
    pub(super) fn since(since: Micros) -> Self {
        Self {
            since,
            imu: ImuSum::zero(),
            antenna: Mean::new(),
            baro_height: Mean::new(),
            field: Mean::new(),
        }
    }

    pub(super) fn add_increment(&mut self, increment: &ImuIncrement) {
        self.imu.add(increment);
    }

    pub(super) fn add_fix(&mut self, fix: &GnssFix) {
        self.antenna.add(*fix.position.si(), *fix.position_covariance.si());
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

    /// The time of the newest IMU data.
    pub(super) const fn end(&self) -> Micros {
        Micros(self.since.0.saturating_add(self.imu.duration.0))
    }

    /// The variance of the mean of a sensor over all this time, as that of its bias at the end. White noise of the
    /// density `noise` averages out. But the bias has gone on since the middle, as a random walk of the density `walk`.
    pub(super) fn variance(&self, noise: f64, walk: f64) -> f64 {
        let seconds = self.imu.duration.as_seconds();
        noise * noise / seconds + self.walked(walk)
    }

    /// How far a random walk of the density `walk` is at the end from its mean over all this time, as a variance.
    pub(super) fn walked(&self, walk: f64) -> f64 {
        walk * walk * self.imu.duration.as_seconds() / 3.0
    }
}
