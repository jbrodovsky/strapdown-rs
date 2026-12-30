//! The range finder, which looks down from the vehicle's belly.

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::Length;
use strapdown::uom::si::length;
use strapdown::{Micros, NavError, RangeSample, SensorSample};

use super::suite::Sensor;
use super::{Gauge, RANGE_STREAM, ReadingErrors, Truth};
use crate::Seed;

/// The errors of a simulated range finder.
///
/// It looks along the body's down axis over flat ground, so it reads the height above the ground divided by the
/// cosine of the tilt. It gives nothing when the vehicle is below the ground, while the ground is beyond its
/// limit, or while it looks level or upwards.
pub type RangeErrors = ReadingErrors<Length>;

/// The range finder as it runs. Its gauge reads metres.
#[derive(Clone, Debug)]
pub(super) struct RangeFinder(Gauge<1>);

impl RangeFinder {
    pub(super) fn new(errors: RangeErrors, seed: Seed) -> Result<Self, NavError> {
        let errors = errors.map(|distance| distance.value);
        Gauge::new(errors, "range finder errors", seed, RANGE_STREAM).map(Self)
    }
}

impl Sensor for RangeFinder {
    fn measure(&mut self, time: Micros, truth: &Truth) -> Option<SensorSample> {
        let distance = distance_to_ground(truth).filter(|distance| (0.0..=self.0.limit()).contains(distance))?;
        let [reading] = self.0.read(time, [distance]);
        Some(SensorSample::Range(RangeSample {
            distance: Length::new::<length::meter>(reading),
            sigma: Length::new::<length::meter>(self.0.sigma()),
        }))
    }
}

/// How far away the ground is along the body's down axis, in metres: negative below the ground. `None` if that
/// axis doesn't point down.
fn distance_to_ground(truth: &Truth) -> Option<f64> {
    let down_axis = truth.body_to_ned()?.raw() * Vector3::z();
    let cosine_of_tilt = down_axis.z;
    (cosine_of_tilt > 0.0).then(|| truth.height_above_ground.value / cosine_of_tilt)
}
