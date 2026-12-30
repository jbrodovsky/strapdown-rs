//! The magnetometer, which reads the magnetic field along the body axes.

use strapdown::uom::si::f64::MagneticFluxDensity;
use strapdown::uom::si::magnetic_flux_density;
use strapdown::{Body, MagSample, MagneticField, Micros, NavError, SensorSample, Vec3};

use super::suite::Sensor;
use super::{Gauge, MAG_STREAM, ReadingErrors, Truth};
use crate::Seed;

/// The errors of a simulated magnetometer. Every axis has the same, independently of the others.
///
/// It reads the field at the vehicle, turned into the body axes. The bias is what a calibration leaves of the
/// vehicle's own field.
pub type MagErrors = ReadingErrors<MagneticFluxDensity>;

/// The magnetometer as it runs. Its gauge reads teslas.
#[derive(Clone, Debug)]
pub(super) struct Magnetometer(Gauge<3>);

impl Magnetometer {
    pub(super) fn new(errors: MagErrors, seed: Seed) -> Result<Self, NavError> {
        let errors = errors.map(|field| field.value);
        Gauge::new(errors, "magnetometer errors", seed, MAG_STREAM).map(Self)
    }

    /// The bias at the last measurement, or that of turning it on before the first.
    pub(super) fn bias(&self) -> Vec3<Body, MagneticField> {
        Vec3::from_si(self.0.bias().into())
    }
}

impl Sensor for Magnetometer {
    /// `None` where there is no north, east and down.
    fn measure(&mut self, time: Micros, truth: &Truth) -> Option<SensorSample> {
        let field = truth.body_to_ned()?.inverse() * truth.magnetic_field;
        let [forward, right, down] = self.0.read(time, (*field.si()).into());
        Some(SensorSample::Mag(MagSample {
            field: Vec3::forward_right_down::<magnetic_flux_density::tesla>(forward, right, down),
            sigma: MagneticFluxDensity::new::<magnetic_flux_density::tesla>(self.0.sigma()),
        }))
    }
}
