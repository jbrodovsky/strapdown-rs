//! The barometer, which reads the static pressure of the air at the vehicle.

use strapdown::uom::si::f64::Pressure;
use strapdown::uom::si::pressure;
use strapdown::{BaroSample, Micros, NavError, SensorSample};

use super::suite::Sensor;
use super::{BARO_STREAM, Gauge, ReadingErrors, Truth};
use crate::Seed;

/// The errors of a simulated barometer.
///
/// It reads the static pressure of the air at the vehicle, whatever its attitude and airspeed.
pub type BaroErrors = ReadingErrors<Pressure>;

/// The barometer as it runs. Its gauge reads pascals.
#[derive(Clone, Debug)]
pub(super) struct Barometer(Gauge<1>);

impl Barometer {
    pub(super) fn new(errors: BaroErrors, seed: Seed) -> Result<Self, NavError> {
        let errors = errors.map(|pressure| pressure.value);
        Gauge::new(errors, "barometer errors", seed, BARO_STREAM).map(Self)
    }

    /// The bias at the last measurement, or that of turning it on before the first.
    pub(super) fn bias(&self) -> Pressure {
        let [bias] = self.0.bias();
        Pressure::new::<pressure::pascal>(bias)
    }
}

impl Sensor for Barometer {
    fn measure(&mut self, time: Micros, truth: &Truth) -> Option<SensorSample> {
        let [reading] = self.0.read(time, [truth.air.air.pressure.value]);
        Some(SensorSample::Baro(BaroSample {
            pressure: Pressure::new::<pressure::pascal>(reading),
            sigma: Pressure::new::<pressure::pascal>(self.0.sigma()),
        }))
    }
}
