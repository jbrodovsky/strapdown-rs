//! The airspeed sensor, a pitot tube that points forward.

use strapdown::uom::si::f64::{Pressure, Velocity};
use strapdown::uom::si::{pressure, velocity};
use strapdown::{AirspeedSample, Micros, NavError, SensorSample};

use super::suite::Sensor;
use super::{AIRSPEED_STREAM, Gauge, ReadingErrors, Truth};
use crate::Seed;

/// The errors of a simulated airspeed sensor.
///
/// It reads the dynamic pressure of the air that comes from ahead: `density * speed^2 / 2`, where the speed is
/// the forward component of the velocity through the air. Air from behind reads zero. The errors come on top,
/// so a reading can be negative.
pub type AirspeedErrors = ReadingErrors<Pressure>;

/// The airspeed sensor as it runs. Its gauge reads pascals.
#[derive(Clone, Debug)]
pub(super) struct AirspeedSensor(Gauge<1>);

impl AirspeedSensor {
    pub(super) fn new(errors: AirspeedErrors, seed: Seed) -> Result<Self, NavError> {
        let errors = errors.map(|pressure| pressure.value);
        Gauge::new(errors, "airspeed errors", seed, AIRSPEED_STREAM).map(Self)
    }
}

impl Sensor for AirspeedSensor {
    fn measure(&mut self, time: Micros, truth: &Truth) -> Option<SensorSample> {
        let forward = truth.air.velocity.si().x.max(0.0);
        let speed = Velocity::new::<velocity::meter_per_second>(forward);
        let dynamic_pressure: Pressure = 0.5 * truth.air.air.density * speed * speed;
        let [reading] = self.0.read(time, [dynamic_pressure.value]);
        Some(SensorSample::Airspeed(AirspeedSample {
            dynamic_pressure: Pressure::new::<pressure::pascal>(reading),
            sigma: Pressure::new::<pressure::pascal>(self.0.sigma()),
        }))
    }
}
