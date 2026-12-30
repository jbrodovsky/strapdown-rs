//! Water that a vehicle can float on, with a current and waves.
//!
//! The water is a [`Water`]: how high it is, how dense, where it flows, and its [`Waves`]. Only an
//! [`Airframe`](crate::Airframe) that asks for it feels it, such as the [`Boat`](crate::Boat).
//!
//! # Equations
//!
//! The waves are a sum of 12 plain ones that all go the same way, over water that is deep compared to their length. With
//! the amplitude `a`, the frequency `w`, the phase `p` and the distance `x` along their way, measured in the water that the
//! current carries, each one adds:
//!
//! ```text
//! phase        = w t - w^2 / g x + p
//! height       = a cos(phase)
//! velocity     = a w cos(phase) along their way, and -a w sin(phase) up
//! acceleration = -a w^2 sin(phase) along their way, and -a w^2 cos(phase) up
//! ```
//!
//! Their frequencies are those of a spectrum of Bretschneider, `exp(-1.25 (w_peak / w)^4)`, cut into 12 parts of the same
//! energy. So all have the same amplitude, and more of them are where the sea has more energy.
//!
//! # What is left out
//!
//! - Waves that come from several directions, that break, or that feel the bottom.
//! - The water below the surface: the current and the waves are the same at every depth. This is right for a vehicle whose
//!   draft is short compared to the waves.

use core::f64::consts::TAU;

use rand_distr::{Distribution, StandardUniform};
use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Angle, Length, MassDensity, Time};
use strapdown::uom::si::mass_density;
use strapdown::{
    Ecef, Geodetic, LinearAcceleration, LinearVelocity, Ltp, Micros, NavError, Ned, Position, Rot, TangentPlane, Vec3,
};

use crate::environment::Place;
use crate::sensors::check_magnitudes;
use crate::{BodyState, Earth, Seed, WaterRelative};

/// Of the random numbers of a run, those of the waves.
const WAVE_STREAM: u32 = 32;

/// How many plain waves make up a sea.
const WAVE_COUNT: u32 = 12;

/// Standard gravity in m/s^2, by which long waves are faster than short ones.
const GRAVITY: f64 = 9.806_65;

/// Water with a flat or a wavy surface.
#[derive(Debug, Clone)]
pub struct Water {
    /// The height of the still surface above the ellipsoid, or above the origin of [local water](Earth::local).
    pub level: Length,
    /// The mass of a cubic metre.
    pub density: MassDensity,
    /// Where the water flows to, and how fast.
    pub current: Vec3<Ned, LinearVelocity>,
    /// `None` if the surface is flat.
    pub waves: Option<Waves>,
}

impl Water {
    /// Still sea water at `level`, with 1025 kg in a cubic metre.
    pub fn sea(level: Length) -> Self {
        Self {
            level,
            density: MassDensity::new::<mass_density::kilogram_per_cubic_meter>(1_025.0),
            current: Vec3::zeros(),
            waves: None,
        }
    }

    /// Still fresh water at `level`, with 1000 kg in a cubic metre. Boats lie deeper in it.
    pub fn fresh(level: Length) -> Self {
        Self {
            density: MassDensity::new::<mass_density::kilogram_per_cubic_meter>(1_000.0),
            ..Self::sea(level)
        }
    }

    /// The height of the surface straight above or below `position` at `time`, counted as the [`level`](Self::level) is.
    ///
    /// It is for whoever draws the water, or checks what a vehicle does in it.
    ///
    /// # Errors
    ///
    /// Returns a [`NavError`] if a number of the water or of `position` is a NaN or an infinity, the density isn't more than zero, there is
    /// no such place on this `earth`, or if the waves are on the Earth and `earth` isn't, or the other way round.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::uom::si::f64::{Angle, Length, Time};
    /// use strapdown::uom::si::{length, time};
    /// use strapdown::{Micros, TangentPlane, Vec3};
    /// use strapdown_physics::{Earth, Seed, Water, Waves};
    ///
    /// let meters = Length::new::<length::meter>;
    /// let plane = TangentPlane::local();
    /// let period = Time::new::<time::second>(3.0);
    /// let waves = Waves::on_plane(plane, Angle::default(), meters(0.3), period, Seed::single(1))?;
    /// let still = Water::fresh(meters(2.0));
    /// let wavy = Water { waves: Some(waves), ..still.clone() };
    ///
    /// let here = plane.to_ecef(&Vec3::zeros());
    /// assert_eq!(still.surface_height(&here, Micros(0), &Earth::local())?, meters(2.0));
    /// assert_ne!(wavy.surface_height(&here, Micros(0), &Earth::local())?, meters(2.0));
    /// # Ok::<(), strapdown::NavError>(())
    /// ```
    pub fn surface_height(
        &self,
        position: &Vec3<Ecef, Position>,
        time: Micros,
        earth: &Earth,
    ) -> Result<Length, NavError> {
        self.check()?;
        self.check_locality(earth)?;
        if !position.si().iter().all(|number| number.is_finite()) {
            return Err(NavError::NonFinite { what: "position" });
        }
        let ned_to_ecef = earth.ned_to_ecef(position)?;
        Ok(self.level + self.surface(position, time, &ned_to_ecef).height)
    }

    pub(crate) fn check(&self) -> Result<(), NavError> {
        let density = self.density.value;
        if !self.level.value.is_finite() || !self.current.si().iter().all(|number| number.is_finite()) {
            return Err(NavError::NonFinite { what: "water" });
        }
        check_magnitudes("density of the water", &[density])?;
        if density <= 0.0 {
            return Err(NavError::Invalid {
                what: "density of the water",
            });
        }
        Ok(())
    }

    /// Checks that the waves are on the Earth if the water is, and only then.
    pub(crate) fn check_locality(&self, earth: &Earth) -> Result<(), NavError> {
        if self
            .waves
            .as_ref()
            .is_some_and(|waves| waves.is_local != earth.is_local)
        {
            return Err(NavError::Invalid {
                what: "waves: on the Earth, but the environment isn't, or the other way round",
            });
        }
        Ok(())
    }

    /// The surface straight above or below `position` at `time`.
    pub(crate) fn surface(
        &self,
        position: &Vec3<Ecef, Position>,
        time: Micros,
        ned_to_ecef: &Rot<Ned, Ecef>,
    ) -> Surface {
        let still = Surface::default();
        self.waves
            .as_ref()
            .map_or(still, |waves| waves.surface(position, time, ned_to_ecef, &self.current))
    }

    /// How `body`, which is in `place`, is in this water at `time`.
    pub(crate) fn relative_to(&self, place: &Place, body: &BodyState, time: Micros, earth: &Earth) -> WaterRelative {
        let surface = self.surface(&body.position, time, &place.ned_to_ecef);
        let to_body = body.attitude.inverse();
        let ned_to_body = to_body * place.ned_to_ecef;
        let gravity = place.ned_to_ecef.inverse() * (earth.gravity)(&body.position);
        let pull = gravity.si() - surface.acceleration;
        // The surface is square to the pull.
        let slant = pull.z / pull.norm().max(f64::MIN_POSITIVE);
        let water: Vec3<Ned, LinearVelocity> = self.current + Vec3::from_si(surface.velocity);
        WaterRelative {
            height: (place.height - self.level - surface.height) * slant,
            velocity: to_body * body.velocity - ned_to_body * water,
            rate: body.rate - to_body * earth.rate_vector(),
            pull: ned_to_body * Vec3::<Ned, LinearAcceleration>::from_si(pull),
            density: self.density,
        }
    }
}

/// The surface of the water at one place, along north, east and down in SI units.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Surface {
    /// Above the still level.
    pub(crate) height: Length,
    velocity: Vector3<f64>,
    acceleration: Vector3<f64>,
}

impl Default for Surface {
    fn default() -> Self {
        Self {
            height: Length::default(),
            velocity: Vector3::zeros(),
            acceleration: Vector3::zeros(),
        }
    }
}

/// Waves as the wind makes them. The [module](self) has the equations.
///
/// Vehicles whose waters have a copy of the same waves are on the same sea.
///
/// They are laid out on a plane that touches the Earth at their origin. Up to 100 km from there, that makes them longer by less than a
/// part in 5000. Much farther away, take waves with an origin of their own.
#[derive(Debug, Clone)]
pub struct Waves {
    /// The phases are for here.
    origin: Vec3<Ecef, Position>,
    /// Where the waves go to: a direction along the surface at the origin, with the length 1.
    towards: Vector3<f64>,
    /// Whether the origin is nowhere on the Earth.
    is_local: bool,
    /// Of each plain wave, in m.
    amplitude: f64,
    /// The frequency in rad/s and the phase in rad of each.
    plain: [(f64, f64); WAVE_COUNT as usize],
}

impl Waves {
    /// Waves near `origin` that go `towards` this true direction, with the significant height `height` and the peak period
    /// `period`.
    ///
    /// The significant height is the mean height of the highest third, from trough to crest. The peak period is that of the
    /// waves with the most energy. In a light breeze over open water, 0.3 m and 3 s are usual.
    ///
    /// Only `run` of the `seed` counts, so that all vehicles of a run are on the same sea.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if a number is a NaN or an infinity, and [`NavError::Invalid`] if the height is
    /// negative, the period isn't more than zero, or the waves are so steep that they would break: higher than a seventh of
    /// their length.
    pub fn new(origin: Geodetic, towards: Angle, height: Length, period: Time, seed: Seed) -> Result<Self, NavError> {
        Self::on_plane(TangentPlane::new(origin), towards, height, period, seed)
    }

    /// The same waves on a `plane`, near its origin. With a [local](TangentPlane::local) one, they are for a vehicle on
    /// [local water](Earth::local).
    ///
    /// # Errors
    ///
    /// The same as [`new`](Self::new).
    pub fn on_plane(
        plane: TangentPlane,
        towards: Angle,
        height: Length,
        period: Time,
        seed: Seed,
    ) -> Result<Self, NavError> {
        if !towards.value.is_finite() || !period.value.is_finite() {
            return Err(NavError::NonFinite { what: "waves" });
        }
        check_magnitudes("height of the waves", &[height.value])?;
        if period.value <= 0.0 {
            return Err(NavError::Invalid {
                what: "period of the waves",
            });
        }
        let length = GRAVITY * period.value * period.value / TAU;
        if height.value > length / 7.0 {
            return Err(NavError::Invalid {
                what: "waves: so steep that they would break",
            });
        }
        let (sin, cos) = libm::sincos(towards.value);
        let along: Vec3<Ltp, Position> = Vec3::from_si(Vector3::new(cos, sin, 0.0));

        let mut rng = Seed::single(seed.run).generator(WAVE_STREAM);
        let peak = TAU / period.value;
        let mut parts = 0..WAVE_COUNT;
        let plain = [(); WAVE_COUNT as usize].map(|()| {
            let part = f64::from(parts.next().unwrap_or_default());
            let within: f64 = StandardUniform.sample(&mut rng);
            let turn: f64 = StandardUniform.sample(&mut rng);
            // The part of the energy that slower waves have. The very ends would have no frequency.
            let slower = ((part + within) / f64::from(WAVE_COUNT)).clamp(1e-3, 0.99);
            let frequency = peak * libm::pow(-1.25 / libm::log(slower), 0.25);
            (frequency, TAU * turn)
        });
        Ok(Self {
            origin: plane.to_ecef(&Vec3::zeros()),
            towards: *(plane.axes() * along).si(),
            is_local: plane.is_local(),
            // The variance of the surface is the square of a quarter of the significant height.
            amplitude: height.value / 4.0 * libm::sqrt(2.0 / f64::from(WAVE_COUNT)),
            plain,
        })
    }

    fn surface(
        &self,
        position: &Vec3<Ecef, Position>,
        time: Micros,
        ned_to_ecef: &Rot<Ned, Ecef>,
        current: &Vec3<Ned, LinearVelocity>,
    ) -> Surface {
        let seconds = time.as_seconds();
        let towards = ned_to_ecef.inverse() * Vec3::<Ecef, Position>::from_si(self.towards);
        let along = Vector3::new(towards.si().x, towards.si().y, 0.0);
        // The current carries the waves with it.
        let distance = (*position - self.origin).si().dot(&self.towards) - current.si().dot(&along) * seconds;

        let mut height = 0.0;
        let mut velocity = Vector3::zeros();
        let mut acceleration = Vector3::zeros();
        for (frequency, phase) in &self.plain {
            let number = frequency * frequency / GRAVITY;
            let (sin, cos) = libm::sincos(frequency * seconds - number * distance + phase);
            let fast = self.amplitude * frequency;
            height += self.amplitude * cos;
            velocity += along * (fast * cos) + Vector3::z() * (fast * sin);
            acceleration += (Vector3::z() * cos - along * sin) * (fast * frequency);
        }
        Surface {
            height: Length::new::<strapdown::uom::si::length::meter>(height),
            velocity,
            acceleration,
        }
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::FRAC_PI_2;

    use strapdown::nalgebra::Vector3;
    use strapdown::uom::si::f64::{Angle, Length, Time};
    use strapdown::uom::si::{length, time, velocity};
    use strapdown::{Ecef, Geodetic, LatitudeLongitude, Micros, NavError, Position, TangentPlane, Vec3};

    use super::{Surface, Water, Waves};
    use crate::{Earth, Seed};

    fn meters(number: f64) -> Length {
        Length::new::<length::meter>(number)
    }

    fn here() -> Geodetic {
        let place = LatitudeLongitude {
            latitude: Angle::new::<strapdown::uom::si::angle::degree>(63.4),
            longitude: Angle::new::<strapdown::uom::si::angle::degree>(10.4),
        };
        Geodetic::new(place, meters(40.0)).unwrap()
    }

    /// Waves to the east.
    fn waves(height: f64, period: f64, run: u64) -> Result<Waves, NavError> {
        let towards = Angle::new::<strapdown::uom::si::angle::radian>(FRAC_PI_2);
        let period = Time::new::<time::second>(period);
        Waves::new(here(), towards, meters(height), period, Seed::single(run))
    }

    /// The surface so many metres to the east.
    fn surface(water: &Water, east: f64, seconds: f64) -> Surface {
        let ned_to_ecef = here().ned_to_ecef();
        let away = ned_to_ecef * Vec3::north_east_down::<length::meter>(0.0, east, 0.0);
        water.surface(
            &(here().to_ecef() + away),
            Micros::from_seconds(seconds).unwrap(),
            &ned_to_ecef,
        )
    }

    #[test]
    fn the_waves_are_as_high_as_asked() {
        // The variance over many runs is the square of a quarter of the significant height.
        let runs = 400_u32;
        let mut sum = 0.0;
        for run in 0..runs {
            let water = Water {
                waves: Some(waves(0.8, 4.0, u64::from(run)).unwrap()),
                ..Water::sea(meters(40.0))
            };
            for second in 0..20_u32 {
                sum += surface(&water, 0.0, 7.0 * f64::from(second)).height.value.powi(2);
            }
        }
        let found = 4.0 * (sum / f64::from(20 * runs)).sqrt();
        assert!((found - 0.8).abs() < 0.03, "{found}");
    }

    #[test]
    fn the_water_moves_as_its_surface_does() {
        let water = Water {
            waves: Some(waves(0.5, 3.0, 4).unwrap()),
            ..Water::sea(meters(40.0))
        };
        let step = 1e-3;
        for (east, seconds) in [(0.0, 1.0), (13.0, 8.0), (-250.0, 100.0)] {
            let now = surface(&water, east, seconds);
            let [before, after] = [-step, step].map(|by| surface(&water, east, seconds + by));
            let rise = (after.height - before.height).value / (2.0 * step);
            assert!((rise + now.velocity.z).abs() < 1e-5, "{rise}");
            let faster = (after.velocity - before.velocity) / (2.0 * step);
            assert!((faster - now.acceleration).norm() < 1e-4, "{faster}");
            // The surface is square to what a cork on it feels, for low waves.
            let [west, away] = [-step, step].map(|by| surface(&water, east + by, seconds));
            let slope = (away.height - west.height).value / (2.0 * step);
            assert!((slope + now.acceleration.y / 9.806_65).abs() < 1e-5, "{slope}");
            assert!(now.velocity.x.abs() < 1e-9, "these waves go to the east");
        }
    }

    #[test]
    fn a_current_carries_the_waves() {
        let still = Water {
            waves: Some(waves(0.5, 3.0, 4).unwrap()),
            ..Water::sea(meters(40.0))
        };
        let flowing = Water {
            current: Vec3::north_east_down::<velocity::meter_per_second>(0.3, 2.0, 0.0),
            ..still.clone()
        };
        let off = surface(&still, 5.0, 10.0).height - surface(&flowing, 25.0, 10.0).height;
        // The surface that it is measured on isn't quite flat, because the Earth isn't.
        assert!(off.value.abs() < 1e-3, "{off:?}");
    }

    #[test]
    fn the_height_of_the_surface_is_that_of_the_waves_above_the_still_level() {
        let water = Water {
            // It carries the waves along the axes of the place, and not along those of the origin.
            current: Vec3::north_east_down::<velocity::meter_per_second>(0.3, 2.0, 0.0),
            waves: Some(waves(0.5, 3.0, 4).unwrap()),
            ..Water::sea(meters(40.0))
        };
        let away = here().ned_to_ecef() * Vec3::north_east_down::<length::meter>(0.0, 13.0, 0.0);
        let (place, time) = (here().to_ecef() + away, Micros::from_seconds(8.0).unwrap());
        let height = water.surface_height(&place, time, &Earth::wgs84()).unwrap();
        let above = height - water.level - surface(&water, 13.0, 8.0).height;
        // The direction of north there is that at the origin, but for a part in a million.
        assert!(above.value.abs() < 1e-6, "{above:?}");
        assert!(
            water.surface_height(&place, time, &Earth::local()).is_err(),
            "the waves are on the Earth"
        );
        let plane = TangentPlane::local();
        let period = Time::new::<time::second>(3.0);
        let of_a_room = Water {
            waves: Some(Waves::on_plane(plane, Angle::default(), meters(0.3), period, Seed::single(1)).unwrap()),
            ..Water::sea(meters(0.0))
        };
        let origin = plane.to_ecef(&Vec3::zeros());
        assert!(of_a_room.surface_height(&origin, time, &Earth::local()).is_ok());
        assert!(
            of_a_room.surface_height(&place, time, &Earth::wgs84()).is_err(),
            "the waves are nowhere on the Earth"
        );
    }

    fn local_height(water: &Water, place: &Vec3<Ecef, Position>) -> Result<Length, NavError> {
        water.surface_height(place, Micros(0), &Earth::local())
    }

    #[test]
    fn water_that_cannot_be_and_places_that_are_none_have_no_surface() {
        let still = Water::sea(meters(2.0));
        let origin = TangentPlane::local().to_ecef(&Vec3::zeros());
        assert_eq!(local_height(&still, &origin), Ok(meters(2.0)));
        let of_water = Err(NavError::NonFinite { what: "water" });
        assert_eq!(local_height(&Water::sea(meters(f64::INFINITY)), &origin), of_water);
        let flowing = Water {
            current: Vec3::north_east_down::<velocity::meter_per_second>(f64::NAN, 0.0, 0.0),
            ..still.clone()
        };
        assert_eq!(local_height(&flowing, &origin), of_water);
        for number in [f64::NAN, f64::INFINITY] {
            let nowhere = Vec3::from_si(Vector3::new(0.0, number, 0.0));
            assert_eq!(
                local_height(&still, &nowhere),
                Err(NavError::NonFinite { what: "position" })
            );
            assert!(still.surface_height(&nowhere, Micros(0), &Earth::wgs84()).is_err());
        }
    }

    #[test]
    fn vehicles_of_one_run_are_on_the_same_sea() {
        let seed = |vehicle| Seed {
            run: 3,
            vehicle: crate::VehicleId(vehicle),
        };
        let sea = |vehicle| {
            let period = Time::new::<time::second>(3.0);
            let waves = Waves::new(here(), Angle::default(), meters(0.3), period, seed(vehicle)).unwrap();
            let water = Water {
                waves: Some(waves),
                ..Water::sea(meters(40.0))
            };
            surface(&water, 1.0, 2.0).height
        };
        assert_eq!(sea(0), sea(9));
    }

    #[test]
    fn waves_that_cannot_be_are_refused() {
        let kind = |waves: Result<Waves, NavError>| waves.map(|_| ());
        let steep = Err(NavError::Invalid {
            what: "waves: so steep that they would break",
        });
        assert_eq!(kind(waves(1.0, 2.0, 0)), steep);
        assert_eq!(kind(waves(0.8, 2.0, 0)), Ok(()));
        assert!(waves(-0.1, 2.0, 0).is_err() && waves(0.1, 0.0, 0).is_err() && waves(f64::NAN, 2.0, 0).is_err());
        assert!(waves(0.1, f64::INFINITY, 0).is_err());
        let nowhere = Water::sea(meters(f64::NAN));
        assert_eq!(nowhere.check(), Err(NavError::NonFinite { what: "water" }));
        for density in [0.0, -1.0] {
            let nothing = Water {
                density: super::MassDensity::new::<super::mass_density::kilogram_per_cubic_meter>(density),
                ..Water::sea(meters(1.0))
            };
            let error = NavError::Invalid {
                what: "density of the water",
            };
            assert_eq!(nothing.check(), Err(error));
        }
        assert_eq!(surface(&Water::fresh(meters(1.0)), 3.0, 4.0).velocity, Vector3::zeros());
    }
}
