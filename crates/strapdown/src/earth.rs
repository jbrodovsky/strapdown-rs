//! The WGS84 Earth: geodetic positions, Earth rotation and gravity.
//!
//! Positions are resolved in [`Ecef`]. Gravity includes the point mass, the oblateness term J2
//! and the centrifugal acceleration of the turning frame.

use core::f64::consts::FRAC_PI_2;

use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use uom::si::length;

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
/// Latitude and height are refused within this distance of the Earth's centre, in metres.
const CENTRE_EXCLUSION_RADIUS: f64 = 1_000.0;

/// A position given by WGS84 latitude, longitude and height.
///
/// # Examples
///
/// ```
/// use strapdown::Geodetic;
///
/// let position = Geodetic::from_degrees(40.0, -75.0, 100.0);
/// let back = Geodetic::from_ecef(&position.to_ecef())?;
/// assert!((back.height - 100.0).abs() < 1e-8);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geodetic {
    /// Geodetic latitude, in radians, positive north.
    pub latitude: f64,
    /// Longitude, in radians, positive east.
    pub longitude: f64,
    /// Height above the ellipsoid, in metres, positive up.
    pub height: f64,
}

impl Geodetic {
    /// The position at `latitude` and `longitude` in degrees and `height` metres.
    pub const fn from_degrees(latitude: f64, longitude: f64, height: f64) -> Self {
        Self {
            latitude: latitude.to_radians(),
            longitude: longitude.to_radians(),
            height,
        }
    }

    /// This position in Earth-centred, Earth-fixed coordinates (Groves eq. 2.112).
    pub fn to_ecef(&self) -> Vec3<Ecef, Position> {
        let (sin_latitude, cos_latitude) = libm::sincos(self.latitude);
        let (sin_longitude, cos_longitude) = libm::sincos(self.longitude);
        // Radius of curvature in the prime vertical (Groves eq. 2.106).
        let radius = SEMI_MAJOR_AXIS / libm::sqrt(1.0 - ECCENTRICITY_SQUARED * sin_latitude * sin_latitude);
        let from_axis = (radius + self.height) * cos_latitude;
        Vec3::new::<length::meter>(
            from_axis * cos_longitude,
            from_axis * sin_longitude,
            (radius * (1.0 - ECCENTRICITY_SQUARED) + self.height) * sin_latitude,
        )
    }

    /// The geodetic position of `position`, by Bowring's iteration.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if `position` holds a NaN or an infinity, and
    /// [`NavError::NearEarthCentre`] if it is within 1 km of the Earth's centre.
    pub fn from_ecef(position: &Vec3<Ecef, Position>) -> Result<Self, NavError> {
        let r = position.si();
        if !r.iter().all(|component| component.is_finite()) {
            return Err(NavError::NonFinite { what: "position" });
        }
        if r.norm() < CENTRE_EXCLUSION_RADIUS {
            return Err(NavError::NearEarthCentre);
        }
        let from_axis = libm::hypot(r.x, r.y);
        let latitude = bowring_latitude(from_axis, r.z);
        let (sin_latitude, cos_latitude) = libm::sincos(latitude);
        // Unlike `from_axis / cos_latitude - radius`, this form holds at the poles.
        let height = from_axis * cos_latitude + r.z * sin_latitude
            - SEMI_MAJOR_AXIS * libm::sqrt(1.0 - ECCENTRICITY_SQUARED * sin_latitude * sin_latitude);
        Ok(Self {
            latitude,
            longitude: libm::atan2(r.y, r.x),
            height,
        })
    }

    /// The rotation from north, east, down at this position to the Earth-fixed axes
    /// (Groves eq. 2.150).
    pub fn ned_to_ecef(&self) -> Rot<Ned, Ecef> {
        let about_pole = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), self.longitude);
        let about_east = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), -self.latitude - FRAC_PI_2);
        Rot::from_raw(about_pole * about_east)
    }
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
    use super::{Geodetic, earth_rate, gravity, gravity_gradient};
    use crate::{Ecef, NavError, Ned, Vec3};
    use core::f64::consts::FRAC_PI_2;
    use nalgebra::{Matrix3, Vector3};
    use uom::si::{acceleration, angular_velocity, length};

    #[test]
    fn matches_independent_ecef_points() {
        let near = |g: Geodetic, x, y, z| {
            let expected = Vec3::new::<length::meter>(x, y, z);
            assert!((g.to_ecef() - expected).norm().get::<length::meter>() < 1e-6);
        };
        near(
            Geodetic::from_degrees(40.0, -75.0, 100.0),
            1_266_345.735_705_79,
            -4_726_066.625_602_19,
            4_078_049.850_961_34,
        );
        near(
            Geodetic::from_degrees(-33.5, 151.25, 2500.0),
            -4_669_581.972_082_84,
            2_561_820.395_577_85,
            -3_501_714.130_485_64,
        );
    }

    #[test]
    fn degrees_become_radians() {
        let g = Geodetic::from_degrees(90.0, -90.0, 5.0);
        assert_eq!(
            g,
            Geodetic {
                latitude: FRAC_PI_2,
                longitude: -FRAC_PI_2,
                height: 5.0
            }
        );
    }

    #[test]
    fn round_trip_is_exact_everywhere_including_the_poles() {
        for lat in [-90.0, -89.99999, -45.0, 0.0, 1e-9, 60.0, 89.99999, 90.0] {
            for lon in [-180.0, -75.0, 0.0, 180.0] {
                for height in [-10e3, 0.0, 30e3, 1e6] {
                    let r = Geodetic::from_degrees(lat, lon, height).to_ecef();
                    let g = Geodetic::from_ecef(&r).unwrap();
                    assert!((g.to_ecef() - r).norm().get::<length::meter>() < 1e-8 && (g.height - height).abs() < 1e-8);
                }
            }
        }
        assert!(Geodetic::from_ecef(&Vec3::zeros()).is_err());
    }

    #[test]
    fn positions_within_a_kilometre_of_the_centre_are_refused() {
        assert_eq!(
            Geodetic::from_ecef(&Vec3::new::<length::meter>(0.0, 0.0, 999.0)),
            Err(NavError::NearEarthCentre)
        );
        assert!(Geodetic::from_ecef(&Vec3::new::<length::meter>(0.0, 0.0, 1001.0)).is_ok());
    }

    #[test]
    fn non_finite_positions_are_refused() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for r in [
                Vec3::new::<length::meter>(bad, 0.0, 0.0),
                Vec3::new::<length::meter>(7e6, bad, 0.0),
                Vec3::new::<length::meter>(7e6, 0.0, bad),
            ] {
                assert_eq!(Geodetic::from_ecef(&r), Err(NavError::NonFinite { what: "position" }));
            }
        }
    }

    #[test]
    fn ned_axes_point_north_east_and_down() {
        let axes = Geodetic::from_degrees(0.0, 0.0, 0.0).ned_to_ecef();
        let along = |x, y, z| (axes * Vec3::<Ned, _>::new::<length::meter>(x, y, z)).get::<length::meter>();
        assert!((along(1.0, 0.0, 0.0) - Vector3::new(0.0, 0.0, 1.0)).norm() < 1e-15);
        assert!((along(0.0, 1.0, 0.0) - Vector3::new(0.0, 1.0, 0.0)).norm() < 1e-15);
        assert!((along(0.0, 0.0, 1.0) - Vector3::new(-1.0, 0.0, 0.0)).norm() < 1e-15);
    }

    #[test]
    fn ned_down_points_against_height() {
        for lat in [-90.0, -33.5, 0.0, 40.0, 90.0] {
            let start = Geodetic::from_degrees(lat, -75.0, 100.0);
            let step = start.ned_to_ecef() * Vec3::<Ned, _>::new::<length::meter>(0.0, 0.0, -1.0);
            let raised = Geodetic::from_ecef(&(start.to_ecef() + step)).unwrap();
            assert!((raised.height - start.height - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn earth_turns_about_the_polar_axis() {
        let expected = Vec3::<Ecef, _>::new::<angular_velocity::radian_per_second>(0.0, 0.0, 7.292_115e-5);
        assert_eq!(earth_rate(), expected);
    }

    #[test]
    fn gravity_is_right_at_the_equator_and_pole() {
        let g = |lat| {
            gravity(&Geodetic::from_degrees(lat, 0.0, 0.0).to_ecef())
                .norm()
                .get::<acceleration::meter_per_second_squared>()
        };
        assert!((g(0.0) - 9.780_325_3).abs() < 1.5e-4); // published normal gravity; J2 is up to 12 micro-g off
        assert!((g(90.0) - 9.832_184_9).abs() < 1.5e-4);
    }

    #[test]
    fn gravity_points_down_the_ellipsoid_normal() {
        for lat in [-60.0, -45.0, 30.0, 45.0] {
            let place = Geodetic::from_degrees(lat, 120.0, 0.0);
            let local = place.ned_to_ecef().inverse() * gravity(&place.to_ecef());
            let local = local.get::<acceleration::meter_per_second_squared>();
            assert!(local.z > 9.7 && local.x.hypot(local.y) < 1e-4, "{local:?}");
        }
    }

    #[test]
    fn gradient_is_the_slope_of_gravity() {
        let r = Geodetic::from_degrees(40.0, -75.0, 100.0).to_ecef();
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
