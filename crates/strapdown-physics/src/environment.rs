//! What is around a simulated vehicle: the Earth with its gravity and its air, or a room without a place on it, the wind,
//! and the Earth's magnetic field.

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::acceleration::standard_gravity;
use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Length};
use strapdown::uom::si::length::meter;
use strapdown::{
    AngularRate, Ecef, Geodetic, LatitudeLongitude, LinearAcceleration, LinearVelocity, Ltp, MagneticField, Micros,
    NavError, Ned, Position, Rot, TangentPlane, Vec3, earth_rate, gravity, standard_atmosphere,
};

use crate::{AirRelative, BodyState, Gusts};

/// Everything around the vehicle.
#[derive(Debug, Clone)]
pub struct Environment {
    /// The Earth, or [local ground](Earth::local) without a place on it.
    pub earth: Earth,
    /// The wind.
    pub wind: Wind,
    /// The Earth's magnetic field. It is the same during the whole flight. It moves nothing: it is there for
    /// magnetometers.
    pub magnetic_field: Vec3<Ned, MagneticField>,
}

impl Environment {
    /// Where a body is over the Earth.
    pub(crate) fn place_of(&self, body: &BodyState) -> Result<Place, NavError> {
        self.earth.place_at(&body.position)
    }

    /// The air at a body in `place`, and how the body moves through it.
    pub(crate) fn air_at(&self, place: &Place, body: &BodyState) -> Result<AirRelative, NavError> {
        let wind = place.ned_to_ecef * self.wind.at(place.height)?;
        Ok(AirRelative {
            velocity: body.attitude.inverse() * (body.velocity - wind),
            air: standard_atmosphere(place.height)?,
        })
    }
}

/// How high a body is, and which way north, east and down are there.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Place {
    /// Above the surface of the [`Earth`].
    pub(crate) height: Length,
    /// The axes of WGS84, on a round Earth too. There, they are up to 0.2 degrees off.
    pub(crate) ned_to_ecef: Rot<Ned, Ecef>,
}

/// How the Earth turns and pulls, and where its surface is.
///
/// [`Earth::wgs84`] is the real one. Reference cases for simulators have others too, such as a round one that
/// doesn't turn. [`Earth::local`] is none at all, but the flat ground of a room.
///
/// ```
/// use strapdown::uom::si::f64::{AngularVelocity, Length};
/// use strapdown::uom::si::{angular_velocity, length};
/// use strapdown::{NavError, Vec3};
/// use strapdown_physics::Earth;
///
/// let round = Earth {
///     rate: AngularVelocity::new::<angular_velocity::radian_per_second>(0.0),
///     gravity: |position| {
///         let r = position.get::<length::meter>();
///         Vec3::from_si(r * (-3.986_004_418e14 / r.norm().powi(3)))
///     },
///     height: |position| Ok(position.norm() - Length::new::<length::meter>(6_371_000.0)),
///     is_local: false,
/// };
/// let position = Vec3::earth_fixed::<length::kilometer>(0.0, 0.0, 6_381.0);
/// assert_eq!((round.height)(&position)?, Length::new::<length::kilometer>(10.0));
/// # Ok::<(), NavError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Earth {
    /// The rate relative to inertial space, about the polar axis.
    pub rate: AngularVelocity,
    /// Gravity at a position. **It includes the centrifugal acceleration of `rate`**, as
    /// [`strapdown::gravity`] does for the real Earth. On an Earth that doesn't turn, there is none.
    pub gravity: fn(&Vec3<Ecef, Position>) -> Vec3<Ecef, LinearAcceleration>,
    /// The height of a position above the surface. The air and a [`Wind::Shear`] are taken at this height.
    pub height: fn(&Vec3<Ecef, Position>) -> Result<Length, NavError>,
    /// Whether this is no Earth, but a [local plane](TangentPlane::local) that is nowhere on it. The first two axes of a
    /// position are then north and east, and the third one is down.
    pub is_local: bool,
}

impl Earth {
    /// The Earth of `strapdown`, with heights above the WGS84 ellipsoid.
    pub fn wgs84() -> Self {
        Self {
            rate: earth_rate().norm(),
            gravity,
            height: |position| Ok(Geodetic::from_ecef(position)?.height()),
            is_local: false,
        }
    }

    /// Flat ground or water that is nowhere on the Earth: a room, a hall, a pool. It doesn't turn, and
    /// everything falls with standard gravity, 9.80665 m/s^2, everywhere.
    ///
    /// Positions are those of [`TangentPlane::local`]: north, east and down are the axes, and the height is above the origin.
    /// The air is that of [`standard_atmosphere`] at this height. **A simulated GNSS receiver is refused**, as the
    /// [`Truth`](crate::Truth) says.
    ///
    /// # Examples
    ///
    /// An x500 that stands on the floor, 2 m north of the origin:
    ///
    /// ```
    /// use strapdown::nalgebra::SVector;
    /// use strapdown::uom::si::f64::{Angle, Length};
    /// use strapdown::uom::si::length;
    /// use strapdown::{Micros, Vec3};
    /// use strapdown_physics::{Earth, Environment, FlightDynamics, Ground, Multirotor, StartPlace, Wind};
    ///
    /// let metres = Length::new::<length::meter>;
    /// let room = Environment { earth: Earth::local(), wind: Wind::Calm, magnetic_field: Vec3::zeros() };
    /// let floor = Ground::grass(metres(0.0));
    /// let below = StartPlace::Local { north: metres(2.0), east: metres(0.0) };
    /// let (north, stopped) = (Angle::default(), SVector::zeros());
    /// let x500 = FlightDynamics::on_ground(Multirotor::x500()?, room, floor, below, north, stopped, Micros(0))?;
    /// let position = x500.state().position.get::<length::meter>();
    /// // It is above the floor, and down is positive.
    /// assert!(position.x == 2.0 && position.y == 0.0 && position.z < 0.0);
    /// # Ok::<(), strapdown::NavError>(())
    /// ```
    pub fn local() -> Self {
        Self {
            rate: AngularVelocity::default(),
            gravity: |_| Vec3::from_si(Vector3::new(0.0, 0.0, Acceleration::new::<standard_gravity>(1.0).value)),
            height: |position| Ok(Length::new::<meter>(-position.si().z)),
            is_local: true,
        }
    }

    /// How high `position` is, and its axes.
    pub(crate) fn place_at(&self, position: &Vec3<Ecef, Position>) -> Result<Place, NavError> {
        Ok(Place {
            height: (self.height)(position)?,
            ned_to_ecef: self.ned_to_ecef(position)?,
        })
    }

    /// Which way north, east and down are at a position.
    pub(crate) fn ned_to_ecef(&self, position: &Vec3<Ecef, Position>) -> Result<Rot<Ned, Ecef>, NavError> {
        if self.is_local {
            return Ok(axes_of(&TangentPlane::local()));
        }
        Ok(Geodetic::from_ecef(position)?.ned_to_ecef())
    }

    /// Its rate of turning, about its axis.
    pub(crate) const fn rate_vector(&self) -> Vec3<Ecef, AngularRate> {
        Vec3::from_si(Vector3::new(0.0, 0.0, self.rate.value))
    }
}

/// The axes of a local plane, which are north, east and down everywhere on it.
const fn axes_of(plane: &TangentPlane) -> Rot<Ned, Ecef> {
    Rot::from_raw(*plane.axes().raw())
}

/// Above which point of the ground or the water a vehicle starts.
///
/// It has to be of the same kind as the [`Earth`] of the environment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StartPlace {
    /// On the Earth. A [`LatitudeLongitude`] can be given as it is.
    OnEarth(LatitudeLongitude),
    /// On [local ground](Earth::local), so far from the origin.
    Local {
        /// To the north.
        north: Length,
        /// To the east.
        east: Length,
    },
}

impl From<LatitudeLongitude> for StartPlace {
    fn from(place: LatitudeLongitude) -> Self {
        Self::OnEarth(place)
    }
}

/// A point above a [`StartPlace`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct StartPoint {
    pub(crate) position: Vec3<Ecef, Position>,
    /// Which way north, east and down are there.
    pub(crate) ned_to_ecef: Rot<Ned, Ecef>,
}

impl StartPlace {
    /// The point so high above this place.
    pub(crate) fn up(self, height: Length, earth: &Earth) -> Result<StartPoint, NavError> {
        match self {
            Self::OnEarth(below) if !earth.is_local => {
                let place = Geodetic::new(below, height)?;
                Ok(StartPoint {
                    position: place.to_ecef(),
                    ned_to_ecef: place.ned_to_ecef(),
                })
            }
            Self::Local { north, east } if earth.is_local => {
                let point = Vector3::new(north.value, east.value, -height.value);
                if !point.iter().all(|number| number.is_finite()) {
                    return Err(NavError::NonFinite { what: "start" });
                }
                let plane = TangentPlane::local();
                Ok(StartPoint {
                    position: plane.to_ecef(&Vec3::<Ltp, Position>::from_si(point)),
                    ned_to_ecef: axes_of(&plane),
                })
            }
            _ => Err(NavError::Invalid {
                what: "start: on the Earth, but the environment isn't, or the other way round",
            }),
        }
    }
}

/// The velocity of the air relative to the ground. A west wind comes from the west and blows to the east, so
/// its second component is positive.
#[derive(Debug, Clone)]
pub enum Wind {
    /// None.
    Calm,
    /// The same everywhere.
    Steady(Vec3<Ned, LinearVelocity>),
    /// A wind that changes linearly with the height, below zero and above `height` too.
    Shear {
        /// The wind at a height of zero.
        ground: Vec3<Ned, LinearVelocity>,
        /// The wind at `height`.
        aloft: Vec3<Ned, LinearVelocity>,
        /// The height of `aloft`. It can't be zero: the wind is refused then.
        height: Length,
    },
    /// A steady wind with gusts.
    Gusts(Gusts),
}

impl Wind {
    /// The wind at `height`. One that isn't finite is an error.
    pub(crate) fn at(&self, height: Length) -> Result<Vec3<Ned, LinearVelocity>, NavError> {
        let wind = match self {
            Self::Calm => Vec3::zeros(),
            Self::Steady(wind) => *wind,
            Self::Shear {
                ground,
                aloft,
                height: top,
            } => *ground + (*aloft - *ground) * (height.value / top.value),
            Self::Gusts(gusts) => gusts.wind(),
        };
        if wind.si().iter().all(|component| component.is_finite()) {
            Ok(wind)
        } else {
            Err(NavError::NonFinite { what: "wind" })
        }
    }

    /// Lets `duration` pass. Only gusts change with time.
    pub(crate) fn advance(&mut self, duration: Micros) {
        if let Self::Gusts(gusts) = self {
            gusts.advance(duration);
        }
    }
}

#[cfg(test)]
mod tests {
    use strapdown::nalgebra::Vector3;
    use strapdown::uom::si::f64::{Angle, Length};
    use strapdown::uom::si::{angle, angular_velocity, length, velocity};
    use strapdown::{Geodetic, LatitudeLongitude, LinearVelocity, NavError, Ned, Rot, Vec3, standard_atmosphere};

    use super::{Earth, Environment, Wind};
    use crate::{AirRelative, BodyState};

    fn meters(number: f64) -> Length {
        Length::new::<length::meter>(number)
    }

    fn wind(north: f64, east: f64, down: f64) -> Vec3<Ned, LinearVelocity> {
        Vec3::north_east_down::<velocity::meter_per_second>(north, east, down)
    }

    #[test]
    fn a_shear_is_linear_at_every_height() {
        let shear = Wind::Shear {
            ground: wind(1.0, -20.0, 0.0),
            aloft: wind(3.0, 10.0, 0.0),
            height: meters(1_000.0),
        };
        let cases = [
            (-500.0, wind(0.0, -35.0, 0.0)),
            (0.0, wind(1.0, -20.0, 0.0)),
            (500.0, wind(2.0, -5.0, 0.0)),
            (1_000.0, wind(3.0, 10.0, 0.0)),
            (2_000.0, wind(5.0, 40.0, 0.0)),
        ];
        for (height, expected) in cases {
            assert_eq!(shear.at(meters(height)), Ok(expected), "{height} m");
        }
    }

    #[test]
    fn a_wind_that_is_not_finite_is_refused() {
        let nowhere = Wind::Shear {
            ground: wind(0.0, 5.0, 0.0),
            aloft: wind(0.0, 10.0, 0.0),
            height: meters(0.0),
        };
        for wind in [nowhere, Wind::Steady(wind(f64::NAN, 0.0, 0.0))] {
            for height in [0.0, 1_000.0] {
                assert_eq!(wind.at(meters(height)), Err(NavError::NonFinite { what: "wind" }));
            }
        }
    }

    /// A body that flies north at 20 m/s, 1 km up, with its axes along north, east and down.
    fn northbound() -> BodyState {
        let place = Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(-30.0),
                longitude: Angle::new::<angle::degree>(100.0),
            },
            meters(1_000.0),
        )
        .unwrap();
        BodyState {
            position: place.to_ecef(),
            velocity: place.ned_to_ecef() * wind(20.0, 0.0, 0.0),
            attitude: Rot::from_raw(*place.ned_to_ecef().raw()),
            rate: Vec3::zeros(),
        }
    }

    /// How [`northbound`] moves through the air.
    fn found(environment: &Environment) -> AirRelative {
        let place = environment.place_of(&northbound()).unwrap();
        environment.air_at(&place, &northbound()).unwrap()
    }

    #[test]
    fn a_west_wind_comes_from_the_left_of_a_vehicle_that_heads_north() {
        let environment = Environment {
            earth: Earth::wgs84(),
            wind: Wind::Steady(wind(-2.0, 5.0, 0.0)),
            magnetic_field: Vec3::zeros(),
        };
        let found = found(&environment);
        // It moves to the left through the air, and the two metres per second of headwind add to its speed.
        let off = found.velocity.si() - Vector3::new(22.0, -5.0, 0.0);
        assert!(off.norm() < 1e-12, "{:?}", found.velocity);
        let expected = standard_atmosphere(meters(1_000.0)).unwrap();
        assert!(((found.air.pressure / expected.pressure).value - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_air_is_that_of_the_earths_own_height() {
        let environment = Environment {
            earth: Earth {
                height: |_| Ok(Length::new::<length::kilometer>(15.0)),
                ..Earth::wgs84()
            },
            wind: Wind::Calm,
            magnetic_field: Vec3::zeros(),
        };
        let found = found(&environment);
        assert_eq!(found.air, standard_atmosphere(meters(15_000.0)).unwrap());
    }

    #[test]
    fn the_real_earth_turns_once_in_a_sidereal_day() {
        let rate = Earth::wgs84().rate.get::<angular_velocity::revolution_per_hour>();
        assert!((1.0 / rate - 23.934_47).abs() < 1e-5, "{rate}");
    }
}
