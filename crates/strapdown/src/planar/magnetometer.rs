//! What a navigator on flat ground needs to know of a magnetometer.

use nalgebra::Vector2;
use uom::si::f64::MagneticFluxDensity;
use uom::si::magnetic_flux_density::{microtesla, tesla};

use crate::error::{check_more_than_zero, check_zero_or_more};
use crate::gnss::is_finite;
use crate::mag::horizontal;
use crate::{MagBiasWalk, MagSample, MagneticField, NavError, Ned, Vec3};

/// A magnetometer, for the heading of a vehicle on [flat ground](crate::planar).
///
/// The vehicle is level, so only the part of the field along the ground counts. The navigator compares that with the field of
/// the Earth, and estimates the [`bias`](Self::bias) of the magnetometer beside the heading. **While the vehicle keeps its
/// heading, nobody can tell the two apart**: a bias of 1 uT across a field of 20 uT looks like a turn of 3 degrees. When the
/// vehicle turns, the bias turns with it and the Earth's field doesn't.
///
/// # What to look out for
///
/// - **It is for the outdoors.** The steel in a building, a car or a manhole cover turns the field by any angle. The navigator
///   can't know of it, and rejects a sample only if it is far off.
/// - **On a slope, the magnetometer feels some of the field's vertical part**, which is mostly the larger one. With 45 uT
///   downwards, a slope of 3 degrees adds 2.4 uT, or up to 7 degrees of heading.
/// - **The start has to be right within about 60 degrees**, and its deviation has to say how far off it may be. From farther
///   off, the navigator may reject every sample.
/// - Calibrate the magnetometer on the vehicle first. The navigator finds what is left of the bias, but not that the
///   vehicle's own steel bends the field.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::magnetic_flux_density::microtesla;
/// use strapdown::{PlanarConfig, PlanarMagnetometer, TangentPlane, Vec3};
///
/// let field = Vec3::north_east_down::<microtesla>(20.0, 2.0, 45.0);
/// let config = PlanarConfig {
///     magnetometer: Some(PlanarMagnetometer::new(field)),
///     ..PlanarConfig::new(TangentPlane::local())
/// };
/// # assert!(config.magnetometer.is_some());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarMagnetometer {
    /// The Earth's magnetic field where the vehicle is. The World Magnetic Model gives it for a place and a date. On a [local
    /// plane](crate::TangentPlane::local), this is the field along the axes of the plane. If less than 2 uT of it is along the
    /// ground, as near the magnetic poles, no sample is fused.
    pub field: Vec3<Ned, MagneticField>,
    /// The standard deviation of the bias on each axis at the start, after the calibration.
    pub bias: MagneticFluxDensity,
    /// The random walk of the bias. Without any, the navigator is soon too sure of its heading.
    pub bias_walk: MagBiasWalk,
    /// How far each sample is off for other reasons than its noise and the bias, as a standard deviation: small slopes,
    /// currents on board, steel nearby. As a variance, it is added to that of each sample.
    pub unmodeled: MagneticFluxDensity,
}

impl PlanarMagnetometer {
    /// A calibrated magnetometer in this field: a bias of 1 uT that walks by 2 uT per root hour, and 5 uT that nothing
    /// explains.
    pub fn new(field: Vec3<Ned, MagneticField>) -> Self {
        Self {
            field,
            bias: MagneticFluxDensity::new::<microtesla>(1.0),
            bias_walk: MagBiasWalk::per_root_hour::<microtesla>(2.0),
            unmodeled: MagneticFluxDensity::new::<microtesla>(5.0),
        }
    }

    pub(super) fn check(&self) -> Result<(), NavError> {
        if !is_finite(self.field.si()) {
            return Err(NavError::NonFinite { what: "magnetic field" });
        }
        check_more_than_zero(self.bias.value, "magnetometer bias")?;
        check_zero_or_more(self.bias_walk.si(), "magnetometer bias walk")?;
        check_zero_or_more(self.unmodeled.value, "unmodeled magnetic field")
    }

    /// The field along north and east in teslas, or `None` if it is too weak to show a direction.
    pub(super) fn along_ground(&self) -> Option<Vector2<f64>> {
        horizontal(self.field)
    }

    /// The variance of a sample on each axis, without the bias.
    pub(super) fn variance(&self, sample: &MagSample) -> f64 {
        let (noise, unmodeled) = (sample.sigma.get::<tesla>(), self.unmodeled.get::<tesla>());
        noise * noise + unmodeled * unmodeled
    }
}
