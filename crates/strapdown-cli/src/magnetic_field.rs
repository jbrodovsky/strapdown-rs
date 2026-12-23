//! The Earth's magnetic field, which a filter needs to get a heading from a magnetometer.

use strapdown::nalgebra::convert;
use strapdown::uom::si::{angle, length};
use strapdown::{Ecef, Geodetic, MagneticField, NavError, Ned, Position, Vec3};
use world_magnetic_model::time::{Date as CalendarDate, Month};
use world_magnetic_model::uom::si::f32::{Angle, Length};
use world_magnetic_model::uom::si::magnetic_flux_density::tesla;
use world_magnetic_model::{Error, GeomagneticField};

use crate::config::Date;

/// The Earth's magnetic field at `position` on `date`, by the World Magnetic Model.
///
/// The RMS error of the model is about 0.14 uT. It doesn't know of buildings and of currents nearby, which can add far
/// more.
///
/// # Errors
///
/// Returns [`NavError::Invalid`] if there is no such date, if it isn't in the years that the model covers, 2020 to 2029,
/// or if `position` is more than 1 km below the ellipsoid or more than 850 km above it. Returns
/// [`NavError::NearEarthCentre`] if `position` is within 50 km of the Earth's centre.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::magnetic_flux_density::microtesla;
/// use strapdown::uom::si::{angle, length};
/// use strapdown::{Geodetic, LatitudeLongitude};
/// use strapdown_cli::config::Date;
/// use strapdown_cli::magnetic_field::earth_magnetic_field;
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(45.0),
///         longitude: Angle::new::<angle::degree>(10.0),
///     },
///     Length::new::<length::meter>(200.0),
/// )?;
/// let field = earth_magnetic_field(&place.to_ecef(), Date { year: 2026, month: 6, day: 21 })?;
/// let north_east_down = field.get::<microtesla>();
/// // A compass there points 4 degrees east of north.
/// let declination = north_east_down.y.atan2(north_east_down.x).to_degrees();
/// assert!((declination - 4.0).abs() < 0.5);
/// # Ok::<(), strapdown::NavError>(())
/// ```
pub fn earth_magnetic_field(position: &Vec3<Ecef, Position>, date: Date) -> Result<Vec3<Ned, MagneticField>, NavError> {
    let place = Geodetic::from_ecef(position)?;
    // The model computes with `f32`, which is far more precise than the model is.
    let height = Length::new::<length::meter>(convert(place.height().get::<length::meter>()));
    let latitude = Angle::new::<angle::degree>(convert(place.latitude().get::<angle::degree>()));
    let longitude = Angle::new::<angle::degree>(convert(place.longitude().get::<angle::degree>()));
    let field = GeomagneticField::new(height, latitude, longitude, calendar_date(date)?).map_err(unusable)?;
    let [north, east, down] = [field.x(), field.y(), field.z()].map(|part| f64::from(part.get::<tesla>()));
    Ok(Vec3::north_east_down::<tesla>(north, east, down))
}

/// `date` as the model takes it.
fn calendar_date(date: Date) -> Result<CalendarDate, NavError> {
    Month::try_from(date.month)
        .and_then(|month| CalendarDate::from_calendar_date(i32::from(date.year), month, date.day))
        .map_err(|_| NavError::Invalid {
            what: "date: there is no such day",
        })
}

/// What `error` of the model says about the date or the place.
const fn unusable(error: Error) -> NavError {
    let what = match error {
        Error::DateOutsideOfValidityRange { .. } => "date: the World Magnetic Model covers the years 2020 to 2029",
        Error::HeightOutsideOfValidityRange { .. } => {
            "height: the World Magnetic Model reaches from 1 km below the ellipsoid to 850 km above it"
        }
        Error::InvalidLatitude | Error::InvalidLongitude => "latitude or longitude",
    };
    NavError::Invalid { what }
}

#[cfg(test)]
mod tests {
    use strapdown::uom::si::f64::{Angle, Length};
    use strapdown::uom::si::magnetic_flux_density::microtesla;
    use strapdown::uom::si::{angle, length};
    use strapdown::{Geodetic, LatitudeLongitude, NavError, Vec3};

    use super::earth_magnetic_field;
    use crate::config::Date;

    fn place(latitude: f64, longitude: f64, height: f64) -> Geodetic {
        let place = LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(latitude),
            longitude: Angle::new::<angle::degree>(longitude),
        };
        Geodetic::new(place, Length::new::<length::meter>(height)).unwrap()
    }

    const fn date(year: u16, month: u8, day: u8) -> Date {
        Date { year, month, day }
    }

    /// The example in the documentation of `world_magnetic_model`, whose results it checks against those that NOAA
    /// publishes: a declination of -0.17 degrees.
    #[test]
    fn the_place_and_the_date_reach_the_model() {
        let field = earth_magnetic_field(&place(37.03, -7.91, 100.0).to_ecef(), date(2029, 1, 15)).unwrap();
        let north_east_down = field.get::<microtesla>();
        let declination = north_east_down.y.atan2(north_east_down.x).to_degrees();
        assert!((declination + 0.17).abs() < 0.005, "{declination} degrees");
        // The Earth's field is 22 to 67 uT, and points down north of the equator.
        assert!((22.0..67.0).contains(&north_east_down.norm()), "{north_east_down}");
        assert!(north_east_down.z > 0.0, "{north_east_down}");
    }

    #[test]
    fn dates_and_places_that_the_model_does_not_have_are_refused() {
        let ground = place(45.0, 10.0, 200.0).to_ecef();
        for (day, valid) in [
            (date(2019, 12, 31), false),
            (date(2020, 1, 1), true),
            (date(2029, 12, 31), true),
            (date(2030, 1, 1), false),
            (date(2025, 2, 29), false),
            (date(2025, 13, 1), false),
        ] {
            let field = earth_magnetic_field(&ground, day);
            assert_eq!(field.is_ok(), valid, "{day}: {field:?}");
            if let Err(error) = field {
                assert!(error.to_string().starts_with("invalid date: "), "{error}");
            }
        }
        let day = date(2026, 6, 21);
        for height in [-1_100.0, 851e3] {
            let error = earth_magnetic_field(&place(45.0, 10.0, height).to_ecef(), day).unwrap_err();
            assert!(error.to_string().starts_with("invalid height: "), "{error}");
        }
        assert_eq!(
            earth_magnetic_field(&Vec3::zeros(), day),
            Err(NavError::NearEarthCentre)
        );
        // Where the longitude jumps, and at a pole, there is a field like anywhere else.
        for (latitude, longitude) in [(0.0, 180.0), (0.0, -180.0), (90.0, 0.0), (-90.0, 0.0)] {
            earth_magnetic_field(&place(latitude, longitude, 0.0).to_ecef(), day).unwrap();
        }
    }
}
