//! The air of the U.S. Standard Atmosphere of 1976 (NOAA-S/T 76-1562), from -1 to 20 km.
//!
//! [`standard_atmosphere`] is the air at a height. [`pressure_height`] goes the other way, from the pressure
//! that a barometer measures to a height.
//!
//! # Which height
//!
//! Heights here are above the WGS84 ellipsoid, like all heights in this library. The standard counts from the
//! level of the sea, which is up to about 100 m above or below the ellipsoid. **That difference is left out**,
//! so the air is that of a height up to 100 m off. Near the sea, 100 m are 1.2 % of the pressure.
//!
//! The standard defines its layers by geopotential height, which grows more slowly than the height that a ruler
//! measures, since gravity gets weaker further up: 20 km are 19 937 m. Both functions convert between the two,
//! so their callers never see a geopotential height.

use core::ops::RangeInclusive;

use uom::si::f64::{Length, MassDensity, Pressure, ThermodynamicTemperature};
use uom::si::{length, mass_density, pressure, thermodynamic_temperature};

use crate::NavError;

/// The lowest height that is accepted, in metres.
const LOWEST: f64 = -1_000.0;
/// The greatest height that is accepted, in metres.
const HIGHEST: f64 = 20_000.0;

/// The standard's gravity at the level of the sea, in m/s^2.
const GRAVITY: f64 = 9.806_65;
/// The standard's radius of the Earth, in metres.
const EARTH_RADIUS: f64 = 6_356_766.0;
/// The gas constant of air, in J/(kg K): the standard's R* over its mean molar mass M0.
const GAS_CONSTANT_OF_AIR: f64 = 8_314.32 / 28.9644;

/// The temperature at the level of the sea, in kelvins.
const SEA_LEVEL_TEMPERATURE: f64 = 288.15;
/// The pressure at the level of the sea, in pascals.
const SEA_LEVEL_PRESSURE: f64 = 101_325.0;
/// How the temperature changes with geopotential height in the lower layer, in K/m.
const TEMPERATURE_SLOPE: f64 = -6.5e-3;
/// The geopotential height where the lower layer ends, in metres. Above it, the temperature stays the same.
const TROPOPAUSE: f64 = 11_000.0;
/// The temperature from there on, in kelvins.
const UPPER_TEMPERATURE: f64 = SEA_LEVEL_TEMPERATURE + TEMPERATURE_SLOPE * TROPOPAUSE;

/// In the lower layer, the pressure goes with this power of the temperature.
const LOWER_EXPONENT: f64 = -GRAVITY / (GAS_CONSTANT_OF_AIR * TEMPERATURE_SLOPE);
/// In the upper layer, the pressure falls by a factor of e over this geopotential height, in metres.
const UPPER_SCALE: f64 = GAS_CONSTANT_OF_AIR * UPPER_TEMPERATURE / GRAVITY;

/// The state of the air at one place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Air {
    /// The temperature, from absolute zero.
    pub temperature: ThermodynamicTemperature,
    /// The static pressure.
    pub pressure: Pressure,
    /// The density.
    pub density: MassDensity,
}

/// The air of a standard day at `height` above the ellipsoid, from -1 to 20 km.
///
/// The [module](self) says how that differs from a height above the sea.
///
/// # Errors
///
/// Returns [`NavError::NonFinite`] if `height` is a NaN or an infinity, and [`NavError::Invalid`] if it is
/// below -1 km or above 20 km.
///
/// # Examples
///
/// ```
/// use strapdown::standard_atmosphere;
/// use strapdown::uom::si::f64::Length;
/// use strapdown::uom::si::{length, thermodynamic_temperature};
///
/// let air = standard_atmosphere(Length::new::<length::kilometer>(0.0))?;
/// assert_eq!(air.temperature.get::<thermodynamic_temperature::degree_celsius>(), 15.0);
/// # Ok::<(), strapdown::NavError>(())
/// ```
pub fn standard_atmosphere(height: Length) -> Result<Air, NavError> {
    let height = height.value;
    check_within(height, LOWEST..=HIGHEST, "height in the standard atmosphere")?;
    let geopotential = geopotential_height(height);
    let temperature = temperature_at(geopotential);
    let pressure = pressure_at(geopotential);
    Ok(Air {
        temperature: ThermodynamicTemperature::new::<thermodynamic_temperature::kelvin>(temperature),
        pressure: Pressure::new::<pressure::pascal>(pressure),
        density: MassDensity::new::<mass_density::kilogram_per_cubic_meter>(
            pressure / (GAS_CONSTANT_OF_AIR * temperature),
        ),
    })
}

/// The height above the ellipsoid where a standard day has this `pressure`: the inverse of
/// [`standard_atmosphere`].
///
/// # Errors
///
/// Returns [`NavError::NonFinite`] if `pressure` is a NaN or an infinity, and [`NavError::Invalid`] if it
/// belongs to a height below -1 km or above 20 km. Those have more than about 1139 hPa and less than about
/// 55 hPa.
///
/// # Examples
///
/// ```
/// use strapdown::pressure_height;
/// use strapdown::uom::si::f64::Pressure;
/// use strapdown::uom::si::{length, pressure};
///
/// let height = pressure_height(Pressure::new::<pressure::hectopascal>(540.48))?;
/// assert!((height.get::<length::meter>() - 5000.0).abs() < 0.1);
/// # Ok::<(), strapdown::NavError>(())
/// ```
pub fn pressure_height(pressure: Pressure) -> Result<Length, NavError> {
    let pressure = pressure.value;
    let least = pressure_at(geopotential_height(HIGHEST));
    let greatest = pressure_at(geopotential_height(LOWEST));
    check_within(pressure, least..=greatest, "pressure in the standard atmosphere")?;
    // At a limit, rounding can take the height just past it, where `standard_atmosphere` would refuse it.
    let height = geometric_height(geopotential_at(pressure)).clamp(LOWEST, HIGHEST);
    Ok(Length::new::<length::meter>(height))
}

/// Checks that `number` is finite and in `range`. An error calls it `what`.
fn check_within(number: f64, range: RangeInclusive<f64>, what: &'static str) -> Result<(), NavError> {
    if !number.is_finite() {
        return Err(NavError::NonFinite { what });
    }
    if !range.contains(&number) {
        return Err(NavError::Invalid { what });
    }
    Ok(())
}

// Everything below is in SI units.

/// The geopotential height of a height that a ruler measures.
fn geopotential_height(height: f64) -> f64 {
    EARTH_RADIUS * height / (EARTH_RADIUS + height)
}

/// The inverse of [`geopotential_height`].
fn geometric_height(geopotential: f64) -> f64 {
    EARTH_RADIUS * geopotential / (EARTH_RADIUS - geopotential)
}

/// The temperature at a geopotential height.
fn temperature_at(geopotential: f64) -> f64 {
    if geopotential < TROPOPAUSE {
        SEA_LEVEL_TEMPERATURE + TEMPERATURE_SLOPE * geopotential
    } else {
        UPPER_TEMPERATURE
    }
}

/// The pressure where the two layers meet.
fn tropopause_pressure() -> f64 {
    SEA_LEVEL_PRESSURE * libm::pow(UPPER_TEMPERATURE / SEA_LEVEL_TEMPERATURE, LOWER_EXPONENT)
}

/// The pressure at a geopotential height.
fn pressure_at(geopotential: f64) -> f64 {
    if geopotential < TROPOPAUSE {
        SEA_LEVEL_PRESSURE * libm::pow(temperature_at(geopotential) / SEA_LEVEL_TEMPERATURE, LOWER_EXPONENT)
    } else {
        tropopause_pressure() * libm::exp((TROPOPAUSE - geopotential) / UPPER_SCALE)
    }
}

/// The geopotential height of a pressure: the inverse of [`pressure_at`].
fn geopotential_at(pressure: f64) -> f64 {
    let tropopause = tropopause_pressure();
    if pressure > tropopause {
        let temperature = SEA_LEVEL_TEMPERATURE * libm::pow(pressure / SEA_LEVEL_PRESSURE, 1.0 / LOWER_EXPONENT);
        (temperature - SEA_LEVEL_TEMPERATURE) / TEMPERATURE_SLOPE
    } else {
        TROPOPAUSE - UPPER_SCALE * libm::log(pressure / tropopause)
    }
}

#[cfg(test)]
mod tests {
    use uom::si::f64::{Length, Pressure};
    use uom::si::{length, mass_density, pressure, thermodynamic_temperature};

    use super::{pressure_height, standard_atmosphere};
    use crate::NavError;

    fn meters(number: f64) -> Length {
        Length::new::<length::meter>(number)
    }

    fn pascals(number: f64) -> Pressure {
        Pressure::new::<pressure::pascal>(number)
    }

    /// Every 500 m from -1 to 20 km.
    fn heights() -> impl Iterator<Item = f64> {
        (-2..=40).map(|step| f64::from(step) * 500.0)
    }

    /// Temperature in K, pressure in Pa and density in kg/m^3 at a height in metres.
    fn air_at(height: f64) -> [f64; 3] {
        let air = standard_atmosphere(meters(height)).unwrap();
        [
            air.temperature.get::<thermodynamic_temperature::kelvin>(),
            air.pressure.get::<pressure::pascal>(),
            air.density.get::<mass_density::kilogram_per_cubic_meter>(),
        ]
    }

    #[test]
    fn matches_the_published_tables() {
        // By geometric height. In the tables by geopotential height, 11 km has 216.650 K. The row for 5 km is from
        // PDAS, "Tables of the U.S. Standard Atmosphere, 1976", with five digits. The others are from the table in
        // the tests of the Python package `ambiance`, with six.
        let table = [
            (0.0, [288.150, 1.013_25e5, 1.2250]),
            (5_000.0, [255.676, 5.4048e4, 7.3643e-1]),
            (11_000.0, [216.774, 2.269_99e4, 3.648_01e-1]),
            (15_000.0, [216.650, 1.211_18e4, 1.947_55e-1]),
            (20_000.0, [216.650, 5.529_29e3, 8.890_97e-2]),
        ];
        for (height, published) in table {
            for (found, published) in air_at(height).into_iter().zip(published) {
                assert!((found / published - 1.0).abs() < 1e-4, "{found} at {height} m");
            }
        }
    }

    /// Unlike the table, this also covers what is below the level of the sea.
    #[test]
    fn over_one_metre_the_pressure_falls_by_the_weight_of_the_air() {
        for height in heights().filter(|height| (-999.0..19_999.0).contains(height)) {
            let [_, below, _] = air_at(height - 0.5);
            let [_, above, _] = air_at(height + 0.5);
            let [_, _, density] = air_at(height);
            // The Earth's pull falls with the square of the distance from its centre.
            let distance = 6_356_766.0 / (6_356_766.0 + height);
            let weight = density * 9.806_65 * distance * distance;
            assert!(((below - above) / weight - 1.0).abs() < 1e-8, "{height} m");
        }
    }

    #[test]
    fn a_pressure_gives_its_height_back() {
        // The layers meet between 11 019 and 11 020 m.
        for height in heights().chain([11_019.0, 11_020.0]) {
            let air = standard_atmosphere(meters(height)).unwrap();
            let found = pressure_height(air.pressure).unwrap();
            assert!((found - meters(height)).abs() < meters(1e-3), "{height} m");
        }
    }

    #[test]
    fn the_height_of_a_pressure_at_a_limit_is_accepted() {
        for limit in [-1_000.0, 20_000.0] {
            let air = standard_atmosphere(meters(limit)).unwrap();
            let found = pressure_height(air.pressure).unwrap();
            assert!(standard_atmosphere(found).is_ok(), "{limit} m became {found:?}");
        }
    }

    #[test]
    fn heights_outside_are_refused() {
        for height in [-1e9, -1_000.1, 20_000.1, 1e9] {
            let what = "height in the standard atmosphere";
            assert_eq!(standard_atmosphere(meters(height)), Err(NavError::Invalid { what }));
        }
    }

    #[test]
    fn pressures_from_outside_are_refused() {
        // At -1 km there are 113 931 Pa, and at 20 km 5529.3 Pa.
        for number in [-1e5, -0.0, 0.0, 5_529.0, 113_932.0, 1e9] {
            let what = "pressure in the standard atmosphere";
            assert_eq!(pressure_height(pascals(number)), Err(NavError::Invalid { what }));
        }
    }

    #[test]
    fn numbers_that_are_not_finite_are_refused() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let what = "height in the standard atmosphere";
            assert_eq!(standard_atmosphere(meters(bad)), Err(NavError::NonFinite { what }));
            let what = "pressure in the standard atmosphere";
            assert_eq!(pressure_height(pascals(bad)), Err(NavError::NonFinite { what }));
        }
    }
}
