//! Errors for the fixes of a real receiver, on top of its own.

use rand_chacha::ChaCha12Rng;
use strapdown::nalgebra::{Matrix2, Matrix3, Vector3};
use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::uom::si::velocity::meter_per_second;
use strapdown::{Covariance, Geodetic, GnssFix, Micros, NavError, Ned, Rot, Vec3};
use strapdown::{Ecef, FixVelocity};

use super::gnss::Lasting;
use super::{ADDED_GNSS_LASTING_STREAM, ADDED_GNSS_STREAM, GnssLastingErrors, check_magnitudes, normals};
use crate::Seed;

/// Errors that are added to the fixes of a recording, to see how an estimator does with a worse receiver.
///
/// They are those of [`GnssErrors`](crate::GnssErrors): noise that is new in every fix, and errors that last. **Each fix
/// also states them**: their variances are added to those that it had. The random numbers are not those of a
/// [`SensorSuite`](crate::SensorSuite) with the same seed, so the errors of a simulated recording don't come twice.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length, Velocity};
/// use strapdown::uom::si::{angle, length};
/// use strapdown::{Covariance, FixVelocity, Geodetic, GnssFix, LatitudeLongitude, Micros};
/// use strapdown_physics::{AddedGnssErrors, Seed};
///
/// let place = LatitudeLongitude {
///     latitude: Angle::new::<angle::degree>(45.0),
///     longitude: Angle::new::<angle::degree>(-75.0),
/// };
/// let recorded = GnssFix {
///     position: Geodetic::new(place, Length::new::<length::meter>(100.0))?.to_ecef(),
///     position_covariance: Covariance::from_standard_deviations::<length::meter>([3.0, 3.0, 5.0]),
///     has_height: true,
///     velocity: FixVelocity::None,
/// };
/// let noise = [4.0, 4.0, 12.0].map(Length::new::<length::meter>);
/// let mut errors = AddedGnssErrors::new(noise, [Velocity::default(); 3], None, Seed::single(1))?;
/// let worse = errors.add_to(Micros(1_000_000), &recorded)?;
///
/// assert_ne!(worse.position, recorded.position);
/// // 3 m and 4 m make 5 m, and 5 m and 12 m make 13 m.
/// let stated = Covariance::from_standard_deviations::<length::meter>([5.0, 5.0, 13.0]);
/// assert_eq!(worse.position_covariance, stated);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Debug)]
pub struct AddedGnssErrors {
    /// The standard deviations of the noise of the position, in metres, and of the velocity, in m/s.
    noise: [Vector3<f64>; 2],
    rng: ChaCha12Rng,
    lasting: Option<Lasting>,
}

impl AddedGnssErrors {
    /// Errors whose noise has these standard deviations along north, east and down.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a deviation or a time constant cannot be used.
    pub fn new(
        position_ned: [Length; 3],
        velocity_ned: [Velocity; 3],
        lasting: Option<GnssLastingErrors>,
        seed: Seed,
    ) -> Result<Self, NavError> {
        let position = position_ned.map(|deviation| deviation.value);
        let velocity = velocity_ned.map(|deviation| deviation.value);
        check_magnitudes("gnss position noise", &position)?;
        check_magnitudes("gnss velocity noise", &velocity)?;
        if let Some(lasting) = &lasting {
            lasting.check()?;
        }
        Ok(Self {
            noise: [position.into(), velocity.into()],
            rng: seed.generator(ADDED_GNSS_STREAM),
            lasting: lasting.map(|lasting| Lasting::new(lasting, seed.generator(ADDED_GNSS_LASTING_STREAM))),
        })
    }

    /// `fix`, which was measured at `time`, with the errors. A part of the velocity that it doesn't have gets none.
    ///
    /// Give it every fix, in the order of time, also those that nobody uses: the errors of a fix depend on those before.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NearEarthCentre`] or [`NavError::NonFinite`] if the fix is at no place with a north.
    pub fn add_to(&mut self, time: Micros, fix: &GnssFix) -> Result<GnssFix, NavError> {
        let ned_to_ecef = Geodetic::from_ecef(&fix.position)?.ned_to_ecef();
        let [lasting_position, lasting_velocity] = self
            .lasting
            .as_mut()
            .map_or_else(|| [Vector3::zeros(); 2], |lasting| lasting.step_to(time));
        let [position_noise, velocity_noise] = self.noise;
        let position = normals::<3>(&mut self.rng).component_mul(&position_noise) + lasting_position;
        let velocity = normals::<3>(&mut self.rng).component_mul(&velocity_noise) + lasting_velocity;
        let [position_variances, velocity_variances] = self.variances();
        Ok(GnssFix {
            position: fix.position + ned_to_ecef * Vec3::from_si(position),
            position_covariance: Covariance::from_si(
                fix.position_covariance.si() + Matrix3::from_diagonal(&position_variances),
            ),
            has_height: fix.has_height,
            velocity: with_velocity_error(&fix.velocity, ned_to_ecef, velocity, velocity_variances),
        })
    }

    /// The variances of all of the error, along north, east and down, in m^2 and in (m/s)^2.
    fn variances(&self) -> [Vector3<f64>; 2] {
        let square = |deviations: Vector3<f64>| deviations.component_mul(&deviations);
        let [position, velocity] = self.noise.map(square);
        let [lasting_position, lasting_velocity] = self
            .lasting
            .as_ref()
            .map_or_else(|| [Vector3::zeros(); 2], |lasting| lasting.deviations().map(square));
        [position + lasting_position, velocity + lasting_velocity]
    }
}

/// `velocity` with `error` along north, east and down, in m/s, and with its `variances`.
fn with_velocity_error(
    velocity: &FixVelocity,
    ned_to_ecef: Rot<Ned, Ecef>,
    error: Vector3<f64>,
    variances: Vector3<f64>,
) -> FixVelocity {
    match *velocity {
        FixVelocity::None => FixVelocity::None,
        FixVelocity::Ground {
            north,
            east,
            covariance,
        } => FixVelocity::Ground {
            north: north + Velocity::new::<meter_per_second>(error.x),
            east: east + Velocity::new::<meter_per_second>(error.y),
            covariance: Covariance::from_si(covariance.si() + Matrix2::from_diagonal(&variances.xy())),
        },
        FixVelocity::Full { velocity, covariance } => FixVelocity::Full {
            velocity: velocity + ned_to_ecef * Vec3::from_si(error),
            covariance: Covariance::from_si(covariance.si() + Matrix3::from_diagonal(&variances)),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use strapdown::nalgebra::Vector3;
    use strapdown::uom::si::f64::{Angle, Length, Time, Velocity};
    use strapdown::uom::si::{angle, length, time, velocity};
    use strapdown::{Covariance, FixVelocity, Geodetic, GnssFix, LatitudeLongitude, Micros, NavError, Vec3};

    use super::AddedGnssErrors;
    use crate::{GnssLastingErrors, Seed};

    fn place() -> Geodetic {
        let place = LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(40.0),
            longitude: Angle::new::<angle::degree>(20.0),
        };
        Geodetic::new(place, Length::new::<length::meter>(300.0)).unwrap()
    }

    fn recorded(velocity: FixVelocity) -> GnssFix {
        GnssFix {
            position: place().to_ecef(),
            position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0, 2.0, 3.0]),
            has_height: true,
            velocity,
        }
    }

    fn still() -> FixVelocity {
        FixVelocity::Full {
            velocity: Vec3::zeros(),
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
        }
    }

    fn lasting(seconds: f64) -> GnssLastingErrors {
        let time_constant = Time::new::<time::second>(seconds);
        GnssLastingErrors {
            position_ned: [3.0, 4.0, 5.0].map(Length::new::<length::meter>),
            position_time_constant: time_constant,
            velocity_ned: [0.3, 0.2, 0.1].map(Velocity::new::<velocity::meter_per_second>),
            velocity_time_constant: time_constant,
        }
    }

    fn errors(noise: f64, lasting: Option<GnssLastingErrors>) -> AddedGnssErrors {
        let position = [Length::new::<length::meter>(noise); 3];
        let velocity = [Velocity::new::<velocity::meter_per_second>(noise); 3];
        AddedGnssErrors::new(position, velocity, lasting, Seed::single(4)).unwrap()
    }

    /// The errors of the position along north, east and down at a fix each second, in metres.
    fn position_errors(mut errors: AddedGnssErrors, count: u64) -> Vec<Vector3<f64>> {
        let fix = recorded(still());
        let to_ned = place().ned_to_ecef().inverse();
        (0..count)
            .map(|second| {
                let worse = errors
                    .add_to(Micros::from_seconds(second as f64).unwrap(), &fix)
                    .unwrap();
                *(to_ned * (worse.position - fix.position)).si()
            })
            .collect()
    }

    #[test]
    fn the_errors_are_as_large_as_asked_for_and_as_stated() {
        let count = 20_000;
        let mut variances = Vector3::zeros();
        for error in position_errors(errors(2.0, Some(lasting(1.0))), count) {
            variances += error.component_mul(&error) / count as f64;
        }
        // 2 m of noise, and what lasts.
        let expected = Vector3::new(13.0, 20.0, 29.0);
        let ratio = variances.component_div(&expected);
        assert!((ratio - Vector3::repeat(1.0)).amax() < 0.05, "{ratio}");

        let worse = errors(2.0, Some(lasting(1.0)))
            .add_to(Micros(0), &recorded(still()))
            .unwrap();
        let stated = worse.position_covariance.si().diagonal();
        assert!((stated - Vector3::new(14.0, 24.0, 38.0)).amax() < 1e-9, "{stated}");
    }

    #[test]
    fn what_lasts_hardly_changes_from_one_fix_to_the_next() {
        let errors = position_errors(errors(0.0, Some(lasting(1e6))), 100);
        for pair in errors.windows(2) {
            assert!((pair[1] - pair[0]).amax() < 0.1);
        }
        assert!(errors[0].amax() > 0.1);
    }

    #[test]
    fn a_velocity_gets_the_errors_of_the_parts_that_it_has() {
        let speed = Velocity::new::<velocity::meter_per_second>;
        let ground = FixVelocity::Ground {
            north: speed(0.0),
            east: speed(0.0),
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 2]),
        };
        let add = |velocity| {
            errors(0.5, None)
                .add_to(Micros(0), &recorded(velocity))
                .unwrap()
                .velocity
        };
        assert_eq!(add(FixVelocity::None), FixVelocity::None);
        let (
            FixVelocity::Ground {
                north,
                east,
                covariance,
            },
            FixVelocity::Full { velocity, .. },
        ) = (add(ground), add(still()))
        else {
            panic!("a velocity stays of its kind");
        };
        let full = *(place().ned_to_ecef().inverse() * velocity).si();
        assert!((north.value - full.x).abs() < 1e-12 && (east.value - full.y).abs() < 1e-12);
        assert_ne!(north, speed(0.0));
        assert!((covariance.si()[(0, 0)] - 0.26).abs() < 1e-12);
    }

    #[test]
    fn numbers_that_cannot_be_errors_are_refused() {
        let none = [Velocity::default(); 3];
        let new = |meters: f64, lasting| {
            AddedGnssErrors::new(
                [Length::new::<length::meter>(meters); 3],
                none,
                lasting,
                Seed::single(0),
            )
        };
        assert!(matches!(new(-1.0, None), Err(NavError::Invalid { .. })));
        assert!(matches!(new(f64::NAN, None), Err(NavError::NonFinite { .. })));
        assert!(matches!(new(1.0, Some(lasting(0.0))), Err(NavError::Invalid { .. })));
        let no_place = GnssFix {
            position: Vec3::zeros(),
            ..recorded(still())
        };
        assert!(errors(1.0, None).add_to(Micros(0), &no_place).is_err());
    }
}
