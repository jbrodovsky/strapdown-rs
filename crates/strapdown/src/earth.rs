//! The WGS84 Earth: geodetic positions, Earth rotation and gravity.
//!
//! Positions are resolved in [`Ecef`]. Gravity includes the point mass, the oblateness term J2
//! and the centrifugal acceleration of the turning frame.

use core::f64::consts::FRAC_PI_2;
use core::fmt;

use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use uom::si::f64::{Angle, Length};
use uom::si::{angle, length};

use crate::frames::{Shown, in_degrees};
use crate::{AngularRate, Ecef, LinearAcceleration, NavError, Ned, Position, Rot, Vec3};

/// WGS84 semi-major axis, in metres.
const SEMI_MAJOR_AXIS: f64 = 6_378_137.0;
/// WGS84 flattening.
const FLATTENING: f64 = 1.0 / 298.257_223_563;
/// Square of the first eccentricity of the ellipsoid.
const ECCENTRICITY_SQUARED: f64 = FLATTENING * (2.0 - FLATTENING);
/// The Earth's gravitational constant, in m^3/s^2.
const GRAVITATIONAL_CONSTANT: f64 = 3.986_004_418e14;
/// The second zonal harmonic of the Earth's gravity field.
const J2: f64 = 1.082_627e-3;
/// The Earth's rotation rate, in rad/s.
const ROTATION_RATE: f64 = 7.292_115e-5;
/// Latitude and height are refused within this distance of the Earth's centre, in metres. Closer than
/// a e^2 (42.7 km) in the plane of the equator, and about 42.8 km on the polar axis, geodetic coordinates
/// aren't unique, and Bowring's iteration can give a latitude beyond 90 degrees.
const CENTRE_EXCLUSION_RADIUS: f64 = 50_000.0;

/// A place on the ellipsoid, by its two angles. With a height, it is a [`Geodetic`].
///
/// Most places are still one with the two swapped, so no check would find that mistake. That is why each has
/// its name here.
///
/// # Examples
///
/// ```
/// use strapdown::LatitudeLongitude;
/// use strapdown::uom::si::angle;
/// use strapdown::uom::si::f64::Angle;
///
/// // 40 degrees north and 75 degrees west.
/// let philadelphia = LatitudeLongitude {
///     latitude: Angle::new::<angle::degree>(40.0),
///     longitude: Angle::new::<angle::degree>(-75.0),
/// };
/// ```
#[derive(Clone, Copy, PartialEq)]
pub struct LatitudeLongitude {
    /// The geodetic latitude, positive north.
    pub latitude: Angle,
    /// The longitude, positive east. It may be any finite angle: 190 degrees east is 170 degrees west.
    pub longitude: Angle,
}

impl fmt::Debug for LatitudeLongitude {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LatitudeLongitude")
            .field("latitude", &in_degrees(self.latitude))
            .field("longitude", &in_degrees(self.longitude))
            .finish()
    }
}

/// A position given by WGS84 latitude, longitude and height.
///
/// # Examples
///
/// ```
/// use strapdown::{Geodetic, LatitudeLongitude};
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
///
/// let position = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(40.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let back = Geodetic::from_ecef(&position.to_ecef())?;
/// assert!((back.height() - position.height()).get::<length::meter>().abs() < 1e-8);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Copy, PartialEq)]
pub struct Geodetic {
    latitude: Angle,
    longitude: Angle,
    height: Length,
}

impl fmt::Debug for Geodetic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Geodetic")
            .field("latitude", &in_degrees(self.latitude))
            .field("longitude", &in_degrees(self.longitude))
            .field("height", &Shown(self.height.get::<length::meter>(), " m"))
            .finish()
    }
}

impl Geodetic {
    /// The position `height` above `place` on the ellipsoid, or below it if that is negative.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if one of the three is a NaN or an infinity,
    /// [`NavError::Invalid`] if the latitude is beyond 90 degrees either way, and
    /// [`NavError::NearEarthCentre`] if the position is within 50 km of the Earth's centre.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::{Geodetic, LatitudeLongitude};
    /// use strapdown::uom::si::f64::{Angle, Length};
    /// use strapdown::uom::si::{angle, length};
    ///
    /// let place = LatitudeLongitude {
    ///     latitude: Angle::new::<angle::degree>(45.0),
    ///     longitude: Angle::new::<angle::degree>(10.0),
    /// };
    /// let position = Geodetic::new(place, Length::new::<length::meter>(100.0))?;
    /// # Ok::<(), strapdown::NavError>(())
    /// ```
    ///
    /// A bare number does not say whether it is in degrees or in radians:
    ///
    /// ```compile_fail,E0308
    /// use strapdown::{Geodetic, LatitudeLongitude};
    /// use strapdown::uom::si::f64::{Angle, Length};
    /// use strapdown::uom::si::{angle, length};
    ///
    /// let place = LatitudeLongitude {
    ///     latitude: 45.0,
    ///     longitude: Angle::new::<angle::degree>(10.0),
    /// };
    /// let position = Geodetic::new(place, Length::new::<length::meter>(100.0))?;
    /// # Ok::<(), strapdown::NavError>(())
    /// ```
    pub fn new(place: LatitudeLongitude, height: Length) -> Result<Self, NavError> {
        let position = Self::anywhere(place, height)?;
        if is_near_centre(position.to_ecef().si()) {
            return Err(NavError::NearEarthCentre);
        }
        Ok(position)
    }

    /// Like [`new`](Self::new), but doesn't check the distance from the Earth's centre.
    fn anywhere(place: LatitudeLongitude, height: Length) -> Result<Self, NavError> {
        let LatitudeLongitude { latitude, longitude } = place;
        if !(latitude.value.is_finite() && longitude.value.is_finite() && height.value.is_finite()) {
            return Err(NavError::NonFinite {
                what: "geodetic position",
            });
        }
        if latitude.value.abs() > FRAC_PI_2 {
            return Err(NavError::Invalid { what: "latitude" });
        }
        Ok(Self {
            latitude,
            longitude,
            height,
        })
    }

    /// The geodetic latitude, positive north.
    pub const fn latitude(&self) -> Angle {
        self.latitude
    }

    /// The longitude, positive east.
    pub const fn longitude(&self) -> Angle {
        self.longitude
    }

    /// The height above the ellipsoid, positive up.
    pub const fn height(&self) -> Length {
        self.height
    }

    /// This position in Earth-centred, Earth-fixed coordinates (Groves eq. 2.112).
    pub fn to_ecef(&self) -> Vec3<Ecef, Position> {
        let (latitude, longitude, height) = (self.latitude.value, self.longitude.value, self.height.value);
        let (sin_latitude, cos_latitude) = libm::sincos(latitude);
        let (sin_longitude, cos_longitude) = libm::sincos(longitude);
        // Radius of curvature in the prime vertical (Groves eq. 2.106).
        let radius = SEMI_MAJOR_AXIS / libm::sqrt(1.0 - ECCENTRICITY_SQUARED * sin_latitude * sin_latitude);
        let from_axis = (radius + height) * cos_latitude;
        Vec3::earth_fixed::<length::meter>(
            from_axis * cos_longitude,
            from_axis * sin_longitude,
            (radius * (1.0 - ECCENTRICITY_SQUARED) + height) * sin_latitude,
        )
    }

    /// The geodetic position of `position`, by Bowring's iteration.
    ///
    /// The latitude is always within 90 degrees either way.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if `position` holds a NaN or an infinity, or is so far away that
    /// its height is beyond what an `f64` holds, and [`NavError::NearEarthCentre`] if it is within 50 km
    /// of the Earth's centre.
    pub fn from_ecef(position: &Vec3<Ecef, Position>) -> Result<Self, NavError> {
        let r = position.si();
        if !r.iter().all(|component| component.is_finite()) {
            return Err(NavError::NonFinite { what: "position" });
        }
        if is_near_centre(r) {
            return Err(NavError::NearEarthCentre);
        }
        let from_axis = libm::hypot(r.x, r.y);
        let latitude = bowring_latitude(from_axis, r.z);
        let (sin_latitude, cos_latitude) = libm::sincos(latitude);
        // Unlike `from_axis / cos_latitude - radius`, this form holds at the poles.
        let height = from_axis * cos_latitude + r.z * sin_latitude
            - SEMI_MAJOR_AXIS * libm::sqrt(1.0 - ECCENTRICITY_SQUARED * sin_latitude * sin_latitude);
        let place = LatitudeLongitude {
            latitude: Angle::new::<angle::radian>(latitude),
            longitude: Angle::new::<angle::radian>(libm::atan2(r.y, r.x)),
        };
        Self::anywhere(place, Length::new::<length::meter>(height))
    }

    /// The rotation from north, east, down at this position to the Earth-fixed axes
    /// (Groves eq. 2.150).
    pub fn ned_to_ecef(&self) -> Rot<Ned, Ecef> {
        let about_pole = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), self.longitude.value);
        let about_east = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), -self.latitude.value - FRAC_PI_2);
        Rot::from_raw(about_pole * about_east)
    }
}

/// Whether the Earth-fixed `position`, in metres, is too close to the Earth's centre for geodetic coordinates.
fn is_near_centre(position: &Vector3<f64>) -> bool {
    position.norm() < CENTRE_EXCLUSION_RADIUS
}

/// The geodetic latitude of a point `from_axis` metres from the polar axis and `z` metres north
/// of the equatorial plane (Bowring 1976).
fn bowring_latitude(from_axis: f64, z: f64) -> f64 {
    let semi_minor_axis = SEMI_MAJOR_AXIS * (1.0 - FLATTENING);
    let second_eccentricity_squared = ECCENTRICITY_SQUARED / (1.0 - ECCENTRICITY_SQUARED);
    let mut parametric = libm::atan2(SEMI_MAJOR_AXIS * z, semi_minor_axis * from_axis);
    let mut latitude = 0.0;
    for _ in 0..3 {
        let (sin_parametric, cos_parametric) = libm::sincos(parametric);
        latitude = libm::atan2(
            z + second_eccentricity_squared * semi_minor_axis * libm::pow(sin_parametric, 3.0),
            from_axis - ECCENTRICITY_SQUARED * SEMI_MAJOR_AXIS * libm::pow(cos_parametric, 3.0),
        );
        let (sin_latitude, cos_latitude) = libm::sincos(latitude);
        parametric = libm::atan2((1.0 - FLATTENING) * sin_latitude, cos_latitude);
    }
    latitude
}

/// The Earth's rotation rate relative to inertial space.
pub const fn earth_rate() -> Vec3<Ecef, AngularRate> {
    Vec3::from_si(Vector3::new(0.0, 0.0, ROTATION_RATE))
}

/// The acceleration due to gravity at `position`.
///
/// This is gravity as felt on the turning Earth, so an accelerometer at rest reads its negative:
/// gravitation with the J2 oblateness term (Groves eq. 2.142), plus the centrifugal acceleration.
/// Callers must not add the centrifugal term again.
///
/// The model is singular at the Earth's centre, where the result is not finite.
pub fn gravity(position: &Vec3<Ecef, Position>) -> Vec3<Ecef, LinearAcceleration> {
    let r = position.si();
    let distance = r.norm();
    let sine = r.z / distance;
    let oblateness = 1.5 * J2 * (SEMI_MAJOR_AXIS / distance) * (SEMI_MAJOR_AXIS / distance);
    let equatorial = 1.0 + oblateness * (1.0 - 5.0 * sine * sine);
    let polar = 1.0 + oblateness * (3.0 - 5.0 * sine * sine);
    let gravitation = Vector3::new(r.x * equatorial, r.y * equatorial, r.z * polar)
        * (-GRAVITATIONAL_CONSTANT / (distance * distance * distance));
    let centrifugal = Vector3::new(r.x, r.y, 0.0) * (ROTATION_RATE * ROTATION_RATE);
    Vec3::from_si(gravitation + centrifugal)
}

/// The derivative of [`gravity`] with respect to position, in 1/s^2.
///
/// Only the point-mass term is differentiated: J2 and the centrifugal term change the result by
/// less than 1 % near the Earth's surface, which is enough for propagating uncertainty. The
/// model is singular at the Earth's centre, where the result is not finite.
pub(crate) fn gravity_gradient(position: &Vec3<Ecef, Position>) -> Matrix3<f64> {
    let r = position.si();
    let distance = r.norm();
    let outward = r / distance;
    (outward * outward.transpose() * 3.0 - Matrix3::identity())
        * (GRAVITATIONAL_CONSTANT / (distance * distance * distance))
}

#[cfg(test)]
mod tests {
    use super::{Geodetic, LatitudeLongitude, earth_rate, gravity, gravity_gradient};
    use crate::{NavError, Vec3};
    use nalgebra::{Matrix3, Vector3};
    use rand_chacha::ChaCha12Rng;
    use rand_chacha::rand_core::{Rng, SeedableRng};
    use std::format;
    use uom::si::f64::{Angle, Length};
    use uom::si::{acceleration, angle, angular_velocity, length};

    fn place(latitude_degrees: f64, longitude_degrees: f64, height_meters: f64) -> Geodetic {
        new_in_degrees(latitude_degrees, longitude_degrees, height_meters).unwrap()
    }

    #[test]
    fn matches_independent_ecef_points() {
        let near = |g: Geodetic, x, y, z| {
            let expected = Vec3::earth_fixed::<length::meter>(x, y, z);
            assert!((g.to_ecef() - expected).norm().get::<length::meter>() < 1e-6);
        };
        near(
            place(40.0, -75.0, 100.0),
            1_266_345.735_705_79,
            -4_726_066.625_602_19,
            4_078_049.850_961_34,
        );
        near(
            place(-33.5, 151.25, 2500.0),
            -4_669_581.972_082_84,
            2_561_820.395_577_85,
            -3_501_714.130_485_64,
        );
    }

    #[test]
    fn a_place_keeps_what_it_was_made_from() {
        let g = place(45.0, 10.0, 100.0);
        assert_eq!(g.latitude().value.to_bits(), 45_f64.to_radians().to_bits());
        assert_eq!(g.longitude().value.to_bits(), 10_f64.to_radians().to_bits());
        assert_eq!(g.height(), Length::new::<length::meter>(100.0));
    }

    #[test]
    fn a_place_is_printed_in_degrees_and_metres() {
        let philadelphia = LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(40.0),
            longitude: Angle::new::<angle::degree>(-75.0),
        };
        assert_eq!(
            format!("{philadelphia:?}"),
            "LatitudeLongitude { latitude: 40°, longitude: -75° }"
        );
        assert_eq!(
            format!("{:?}", place(40.0, -75.0, 100.0)),
            "Geodetic { latitude: 40°, longitude: -75°, height: 100 m }"
        );
    }

    #[test]
    fn degrees_are_read_with_the_bits_of_to_degrees() {
        let mut random = ChaCha12Rng::seed_from_u64(1);
        let mut within = |degrees: f64| (f64::from(random.next_u32()) / f64::from(u32::MAX) * 2.0 - 1.0) * degrees;
        for _ in 0..10_000 {
            let g = place(within(90.0), within(180.0), 0.0);
            for angle in [g.latitude(), g.longitude()] {
                let degrees = angle.get::<angle::degree>();
                assert_eq!(degrees.to_bits(), angle.value.to_degrees().to_bits(), "{degrees}");
            }
        }
    }

    fn new_in_degrees(latitude: f64, longitude: f64, height: f64) -> Result<Geodetic, NavError> {
        Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(latitude),
                longitude: Angle::new::<angle::degree>(longitude),
            },
            Length::new::<length::meter>(height),
        )
    }

    #[test]
    fn latitude_ends_at_the_poles_and_longitude_nowhere() {
        for latitude in [-90.0, 90.0] {
            assert!(new_in_degrees(latitude, 0.0, 0.0).is_ok());
        }
        for latitude in [-90.000_001, 90.000_001] {
            assert_eq!(
                new_in_degrees(latitude, 0.0, 0.0),
                Err(NavError::Invalid { what: "latitude" })
            );
        }
        let east = place(10.0, 190.0, 0.0).to_ecef();
        let west = place(10.0, -170.0, 0.0).to_ecef();
        assert!((east - west).norm().get::<length::meter>() < 1e-8);
    }

    #[test]
    fn places_within_50_km_of_the_centre_are_refused() {
        // The equatorial and polar radii, in metres.
        for (latitude, down_to_centre) in [(0.0, 6_378_137.0), (90.0, 6_356_752.3), (-90.0, 6_356_752.3)] {
            for from_centre in [-49_999.0, 0.0, 49_999.0] {
                assert_eq!(
                    new_in_degrees(latitude, 30.0, from_centre - down_to_centre),
                    Err(NavError::NearEarthCentre)
                );
            }
            assert!(new_in_degrees(latitude, 30.0, 50_001.0 - down_to_centre).is_ok());
        }
    }

    #[test]
    fn non_finite_places_are_refused() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for [latitude, longitude, height] in [[bad, 0.0, 0.0], [0.0, bad, 0.0], [0.0, 0.0, bad]] {
                assert_eq!(
                    new_in_degrees(latitude, longitude, height),
                    Err(NavError::NonFinite {
                        what: "geodetic position"
                    })
                );
            }
        }
    }

    /// Rounding doesn't take the latitude beyond 90 degrees there.
    #[test]
    fn a_pole_found_from_coordinates_is_a_place() {
        for latitude in [-90.0, 90.0] {
            let found = Geodetic::from_ecef(&place(latitude, 30.0, 100.0).to_ecef());
            assert!(found.is_ok(), "{latitude}: {found:?}");
        }
        for z in [-7e6, 7e6] {
            let found = Geodetic::from_ecef(&Vec3::earth_fixed::<length::meter>(0.0, 0.0, z));
            assert!(found.is_ok(), "{z}: {found:?}");
        }
    }

    #[test]
    fn round_trip_is_exact_everywhere_including_the_poles() {
        for lat in [-90.0, -89.99999, -45.0, 0.0, 1e-9, 60.0, 89.99999, 90.0] {
            for lon in [-180.0, -75.0, 0.0, 180.0] {
                for height in [-10e3, 0.0, 30e3, 1e6] {
                    let r = place(lat, lon, height).to_ecef();
                    let g = Geodetic::from_ecef(&r).unwrap();
                    assert!(
                        (g.to_ecef() - r).norm().get::<length::meter>() < 1e-8
                            && (g.height().get::<length::meter>() - height).abs() < 1e-8
                    );
                }
            }
        }
        assert!(Geodetic::from_ecef(&Vec3::zeros()).is_err());
    }

    #[test]
    fn positions_within_50_km_of_the_centre_are_refused() {
        assert_eq!(
            Geodetic::from_ecef(&Vec3::earth_fixed::<length::meter>(0.0, 0.0, 49_999.0)),
            Err(NavError::NearEarthCentre)
        );
        assert!(Geodetic::from_ecef(&Vec3::earth_fixed::<length::meter>(0.0, 0.0, 50_001.0)).is_ok());
    }

    /// Every half degree from pole to pole, the equator among them.
    #[test]
    fn a_position_outside_50_km_has_a_latitude() {
        for half_degrees in -180..=180 {
            let (sine, cosine) = (f64::from(half_degrees) / 2.0).to_radians().sin_cos();
            let at = |distance: f64| {
                Geodetic::from_ecef(&Vec3::earth_fixed::<length::meter>(
                    distance * cosine,
                    0.0,
                    distance * sine,
                ))
            };
            // A millimetre further out, so that rounding can't bring the first one inside.
            for distance in [50_000.001, 51_000.0, 100_000.0, 6_000_000.0] {
                let found = at(distance);
                assert!(found.is_ok(), "{half_degrees} half degrees at {distance} m: {found:?}");
            }
            assert_eq!(at(49_900.0), Err(NavError::NearEarthCentre));
        }
    }

    #[test]
    fn a_position_too_far_for_its_height_to_be_a_number_is_refused() {
        assert_eq!(
            Geodetic::from_ecef(&Vec3::earth_fixed::<length::meter>(f64::MAX, f64::MAX, f64::MAX)),
            Err(NavError::NonFinite {
                what: "geodetic position"
            })
        );
    }

    #[test]
    fn non_finite_positions_are_refused() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for r in [
                Vec3::earth_fixed::<length::meter>(bad, 0.0, 0.0),
                Vec3::earth_fixed::<length::meter>(7e6, bad, 0.0),
                Vec3::earth_fixed::<length::meter>(7e6, 0.0, bad),
            ] {
                assert_eq!(Geodetic::from_ecef(&r), Err(NavError::NonFinite { what: "position" }));
            }
        }
    }

    #[test]
    fn ned_axes_point_north_east_and_down() {
        let axes = place(0.0, 0.0, 0.0).ned_to_ecef();
        let along = |north, east, down| {
            (axes * Vec3::north_east_down::<length::meter>(north, east, down)).get::<length::meter>()
        };
        assert!((along(1.0, 0.0, 0.0) - Vector3::new(0.0, 0.0, 1.0)).norm() < 1e-15);
        assert!((along(0.0, 1.0, 0.0) - Vector3::new(0.0, 1.0, 0.0)).norm() < 1e-15);
        assert!((along(0.0, 0.0, 1.0) - Vector3::new(-1.0, 0.0, 0.0)).norm() < 1e-15);
    }

    #[test]
    fn ned_down_points_against_height() {
        for lat in [-90.0, -33.5, 0.0, 40.0, 90.0] {
            let start = place(lat, -75.0, 100.0);
            let step = start.ned_to_ecef() * Vec3::north_east_down::<length::meter>(0.0, 0.0, -1.0);
            let raised = Geodetic::from_ecef(&(start.to_ecef() + step)).unwrap();
            assert!(((raised.height() - start.height()).get::<length::meter>() - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn earth_turns_about_the_polar_axis() {
        let expected = Vec3::earth_fixed::<angular_velocity::radian_per_second>(0.0, 0.0, 7.292_115e-5);
        assert_eq!(earth_rate(), expected);
    }

    #[test]
    fn gravity_is_right_at_the_equator_and_pole() {
        let g = |lat| {
            gravity(&place(lat, 0.0, 0.0).to_ecef())
                .norm()
                .get::<acceleration::meter_per_second_squared>()
        };
        assert!((g(0.0) - 9.780_325_3).abs() < 1.5e-4); // published normal gravity; J2 is up to 12 micro-g off
        assert!((g(90.0) - 9.832_184_9).abs() < 1.5e-4);
    }

    #[test]
    fn gravity_points_down_the_ellipsoid_normal() {
        for lat in [-60.0, -45.0, 30.0, 45.0] {
            let place = place(lat, 120.0, 0.0);
            let local = place.ned_to_ecef().inverse() * gravity(&place.to_ecef());
            let local = local.get::<acceleration::meter_per_second_squared>();
            assert!(local.z > 9.7 && local.x.hypot(local.y) < 1e-4, "{local:?}");
        }
    }

    #[test]
    fn gradient_is_the_slope_of_gravity() {
        let r = place(40.0, -75.0, 100.0).to_ecef();
        let step = 10.0;
        let slope = Matrix3::from_fn(|row, column| {
            let mut offset = Vector3::zeros();
            offset[column] = step;
            let offset = Vec3::from_si(offset);
            (gravity(&(r + offset)) - gravity(&(r - offset))).si()[row] / (2.0 * step)
        });
        // The gradient leaves out J2 and the centrifugal term, which are under 1 % of it.
        assert!((gravity_gradient(&r) - slope).norm() < 1e-2 * slope.norm());
    }
}
