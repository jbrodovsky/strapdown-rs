//! Where a filter starts, and how sure it is of that.

use nalgebra::{RealField, SMatrix, SVector};
use uom::si::angle;
use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Velocity};

use crate::error::check_zero_or_more;
use crate::gnss::ned_covariance_in_ecef;
use crate::state::narrow;
use crate::{
    Body, Covariance, Ecef, LinearVelocity, Micros, NavError, NavState, Ned, Position, Rot, RotationVector, Vec3,
};

/// The state in which a run starts, and its uncertainty.
///
/// # Examples
///
/// ```
/// use strapdown::nalgebra::SMatrix;
/// use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Velocity};
/// use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
/// use strapdown::{
///     Body, Geodetic, LatitudeLongitude, Micros, NavState15, Ned, Rot, StartSigmas, StartState, Vec3,
/// };
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(45.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let start = StartState {
///     time: Micros(0),
///     position: place.to_ecef(),
///     velocity: Vec3::zeros(),
///     // Level, and heading north.
///     attitude: place.ned_to_ecef() * Rot::<Body, Ned>::identity(),
///     sigmas: StartSigmas {
///         position: Length::new::<length::meter>(2.0),
///         velocity: Velocity::new::<velocity::meter_per_second>(0.2),
///         tilt: Angle::new::<angle::degree>(1.0),
///         heading: Angle::new::<angle::degree>(3.0),
///         accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
///         gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
///     },
/// };
/// let mean: NavState15<f64> = start.mean();
/// let covariance: SMatrix<f64, 15, 15> = start.covariance([])?;
/// assert_eq!(mean.position, start.position);
/// // In m^2.
/// assert_eq!(covariance[(0, 0)], 4.0);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartState {
    /// When the run starts.
    pub time: Micros,
    /// Position along the Earth-fixed axes.
    pub position: Vec3<Ecef, Position>,
    /// Velocity relative to the Earth, along the Earth-fixed axes. [`Geodetic::ned_to_ecef`] turns one that is
    /// along north, east and down.
    ///
    /// [`Geodetic::ned_to_ecef`]: crate::Geodetic::ned_to_ecef
    pub velocity: Vec3<Ecef, LinearVelocity>,
    /// The rotation from the body axes to the Earth-fixed axes.
    pub attitude: Rot<Body, Ecef>,
    /// How uncertain the state is.
    pub sigmas: StartSigmas,
}

/// The standard deviations of the errors of a [`StartState`].
///
/// [`StartState::covariance`] refuses those that are negative or not finite. To an EKF, zero says that a part
/// of the state is known exactly.
///
/// A UKF needs every deviation to be above zero, so give it a small one instead. With a zero it is made
/// without an error, but fails at the first IMU sample: "covariance is not positive definite". A zero tilt or
/// heading may get past that, depending on how it is rounded.
///
/// # Examples
///
/// Each deviation has its unit:
///
/// ```
/// use strapdown::StartSigmas;
/// use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Velocity};
/// use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
///
/// let sigmas = StartSigmas {
///     position: Length::new::<length::meter>(5.0),
///     velocity: Velocity::new::<velocity::meter_per_second>(1.0),
///     tilt: Angle::new::<angle::radian>(0.3),
///     heading: Angle::new::<angle::degree>(60.0),
///     accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.1),
///     gyro_bias: AngularVelocity::new::<angular_velocity::degree_per_second>(0.2),
/// };
/// ```
///
/// A bare number does not say whether it is in degrees or in radians:
///
/// ```compile_fail,E0308
/// use strapdown::StartSigmas;
/// use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Velocity};
/// use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
///
/// let sigmas = StartSigmas {
///     position: Length::new::<length::meter>(5.0),
///     velocity: Velocity::new::<velocity::meter_per_second>(1.0),
///     tilt: 0.3,
///     heading: Angle::new::<angle::degree>(60.0),
///     accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.1),
///     gyro_bias: AngularVelocity::new::<angular_velocity::degree_per_second>(0.2),
/// };
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartSigmas {
    /// Of the position along every axis.
    pub position: Length,
    /// Of the velocity along every axis.
    pub velocity: Velocity,
    /// Of the attitude about the north axis and about the east axis.
    pub tilt: Angle,
    /// Of the attitude about the down axis.
    ///
    /// **State how uncertain it really is.** A filter that is told too little rejects whatever would put it right. In
    /// simulated weaves with a magnetometer, an EKF that was told 60 degrees came right within 7 s, even from 179
    /// degrees off. When it was told 2 degrees, it took minutes from 90 degrees off, and was up to 392 m away in the
    /// meantime. In a hover it rarely came right at all.
    ///
    /// A UKF with a magnetometer needs [less than 41 degrees](crate::mag#with-an-unscented-filter). When it was told
    /// 30, it came right within 7 s from 90 degrees off, but took up to two minutes from 179.
    pub heading: Angle,
    /// Of the accelerometer bias along every axis.
    pub accel_bias: Acceleration,
    /// Of the gyroscope bias along every axis.
    pub gyro_bias: AngularVelocity,
}

impl StartSigmas {
    /// Checks that these and those of the `extra` states are finite and not negative. The error names the bad
    /// one.
    fn check(&self, extra: &[f64]) -> Result<(), NavError> {
        let named = [
            (self.position.value, "start position sigma"),
            (self.velocity.value, "start velocity sigma"),
            (self.tilt.value, "start tilt sigma"),
            (self.heading.value, "start heading sigma"),
            (self.accel_bias.value, "start accelerometer bias sigma"),
            (self.gyro_bias.value, "start gyroscope bias sigma"),
        ];
        let extra = extra.iter().map(|deviation| (*deviation, "start extra sigma"));
        named
            .into_iter()
            .chain(extra)
            .try_for_each(|(deviation, what)| check_zero_or_more(deviation, what))
    }
}

impl StartState {
    /// The mean a filter starts from. The biases and the extra states are zero.
    pub fn mean<T: RealField + Copy, const E: usize, const N: usize>(&self) -> NavState<T, E, N> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        NavState::new(self.position, self.velocity, self.attitude)
    }

    /// The covariance a filter starts from, in the order of the error state of [`NavState`] and in SI
    /// units. `extra` holds the standard deviations of the [extra states](NavState#extra-states).
    ///
    /// # How large those have to be
    ///
    /// **The bias of a barometer:** 100 m, if nothing better is known. The weather and the geoid can be that large
    /// together.
    ///
    /// **The bias of a magnetometer**, along each axis: what a calibration leaves of the field on board, with the
    /// motors running. 1 uT across the horizontal part of the Earth's field, which is 21 uT at 45 degrees north,
    /// turns the heading by 2.7 degrees.
    ///
    /// **A filter that is told too little is sure of a wrong heading**, because a bias doesn't average out. In
    /// simulation, the magnetometer had a bias with a deviation of 1 uT on each axis. This is how many of 600 hovers of
    /// 10 minutes left three of the standard deviations that the filter stated, and how far the heading was off at
    /// their end:
    ///
    /// | Told | Hovers outside | Error at the end (RMS) |
    /// |---|---|---|
    /// | 0 | 73 % | 2.9 degrees |
    /// | 0.5 uT | 17 % | 2.2 degrees |
    /// | 1 uT | 2 % | 1.9 degrees |
    /// | 2 uT | 2 % | 2.2 degrees |
    /// | 5 uT | 2 % | 2.4 degrees |
    ///
    /// So tell it what is expected, rather more than less. Without a calibration, a small sensor can be tens of
    /// microteslas off. Telling the filter so doesn't help, because it [only handles a small
    /// bias](crate::mag#what-the-bias-covers).
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if a standard deviation, also one of `extra`, or the position holds a
    /// NaN or an infinity, and [`NavError::Invalid`] if a standard deviation is negative. Both name it. Returns
    /// [`NavError::NearEarthCentre`] if the position is within 50 km of the Earth's centre, where tilt and
    /// heading have no meaning.
    pub fn covariance<T: RealField + Copy, const E: usize, const N: usize>(
        &self,
        extra: [f64; E],
    ) -> Result<SMatrix<T, N, N>, NavError> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        self.sigmas.check(&extra)?;
        let square = |sigma: f64| sigma * sigma;
        let sigmas = &self.sigmas;
        let mut covariance = SMatrix::<f64, N, N>::zeros();
        for (start, sigma) in [
            (0, sigmas.position.value),
            (3, sigmas.velocity.value),
            (9, sigmas.accel_bias.value),
            (12, sigmas.gyro_bias.value),
        ] {
            covariance
                .fixed_view_mut::<3, 3>(start, start)
                .fill_diagonal(square(sigma));
        }
        covariance
            .fixed_view_mut::<3, 3>(6, 6)
            .copy_from(self.attitude_covariance()?.si());
        let extra = SVector::<f64, E>::from(extra).map(square);
        covariance
            .fixed_view_mut::<E, E>(15, 15)
            .copy_from(&SMatrix::from_diagonal(&extra));
        Ok(covariance.map(narrow))
    }

    /// The covariance of the attitude error along the Earth-fixed axes.
    fn attitude_covariance(&self) -> Result<Covariance<Ecef, RotationVector>, NavError> {
        let StartSigmas { tilt, heading, .. } = self.sigmas;
        let deviations = [tilt, tilt, heading].map(|deviation| deviation.get::<angle::radian>());
        let along_ned = Covariance::<Ned, _>::from_standard_deviations::<angle::radian>(deviations);
        ned_covariance_in_ecef(&self.position, &along_ned)
    }
}

#[cfg(test)]
mod tests {
    use estimate::manifold::Manifold;
    use nalgebra::{Matrix3, SMatrix, Vector1, Vector3};
    use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Velocity};
    use uom::si::{acceleration, angle, angular_velocity, length, velocity};

    use super::{StartSigmas, StartState};
    use crate::{
        Body, Geodetic, LatitudeLongitude, Micros, NavError, NavState15, NavState16, Ned, RollPitchHeading, Rot, Vec3,
    };

    fn place(latitude_degrees: f64, longitude_degrees: f64, height_meters: f64) -> Geodetic {
        Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(latitude_degrees),
                longitude: Angle::new::<angle::degree>(longitude_degrees),
            },
            Length::new::<length::meter>(height_meters),
        )
        .unwrap()
    }

    fn sigmas() -> StartSigmas {
        StartSigmas {
            position: Length::new::<length::meter>(2.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.2),
            tilt: Angle::new::<angle::radian>(0.01),
            heading: Angle::new::<angle::radian>(0.1),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        }
    }

    fn start_at(place: Geodetic) -> StartState {
        let angles = RollPitchHeading {
            roll: Angle::new::<angle::radian>(0.1),
            pitch: Angle::new::<angle::radian>(-0.2),
            heading: Angle::new::<angle::radian>(0.7),
        };
        StartState {
            time: Micros(5),
            position: place.to_ecef(),
            velocity: Vec3::earth_fixed::<velocity::meter_per_second>(1.0, 2.0, 3.0),
            attitude: place.ned_to_ecef() * Rot::<Body, Ned>::from_roll_pitch_heading(angles),
            sigmas: sigmas(),
        }
    }

    #[test]
    fn the_mean_has_no_biases() {
        let start = start_at(place(45.0, -75.0, 100.0));
        let mean: NavState16<f32> = start.mean();
        assert_eq!(mean.position, start.position);
        assert_eq!(mean.velocity, start.velocity);
        assert_eq!(mean.attitude, start.attitude);
        assert_eq!(mean.accel_bias(), Vec3::zeros());
        assert_eq!(mean.gyro_bias(), Vec3::zeros());
        assert_eq!(mean.extra, Vector1::zeros());
    }

    #[test]
    fn sigmas_become_variances_in_the_order_of_the_error_state() {
        let start = start_at(place(45.0, -75.0, 100.0));
        let covariance: SMatrix<f64, 16, 16> = start.covariance([0.5]).unwrap();
        assert!((covariance - covariance.transpose()).amax() < 1e-15);
        for (first, sigma) in [(0, 2.0), (3, 0.2), (9, 0.03), (12, 1e-3)] {
            let expected = Matrix3::from_diagonal_element(sigma * sigma);
            let error = (covariance.fixed_view::<3, 3>(first, first) - expected).amax();
            assert!(error < 1e-15, "block {first}: {error:e}");
        }
        assert!((covariance[(15, 15)] - 0.25).abs() < 1e-15);
        // Nothing couples the blocks.
        let mut rest = covariance;
        for first in [0, 3, 6, 9, 12] {
            rest.fixed_view_mut::<3, 3>(first, first).fill(0.0);
        }
        rest[(15, 15)] = 0.0;
        assert!(rest.amax() < 1e-300);
    }

    #[test]
    fn heading_is_about_the_down_axis() {
        // At longitude 90 degrees east on the equator, north is +z, east is -x and down is -y.
        let start = start_at(place(0.0, 90.0, 0.0));
        let covariance: SMatrix<f64, 15, 15> = start.covariance([]).unwrap();
        let expected = Matrix3::from_diagonal(&Vector3::new(1e-4, 1e-2, 1e-4));
        assert!((covariance.fixed_view::<3, 3>(6, 6) - expected).amax() < 1e-15);
    }

    #[test]
    fn a_heading_error_turns_the_vehicle_by_the_heading_sigma() {
        let place = place(45.0, -75.0, 100.0);
        let start = start_at(place);
        let mean: NavState15<f64> = start.mean();
        let heading_error = RollPitchHeading {
            heading: sigmas().heading,
            ..RollPitchHeading::default()
        };
        // A turn about the down axis, from north, east and down to north, east and down.
        let mut turned = mean;
        turned.attitude = Rot::from_raw(
            place.ned_to_ecef().raw()
                * Rot::<Body, Ned>::from_roll_pitch_heading(heading_error).raw()
                * place.ned_to_ecef().raw().inverse()
                * start.attitude.raw(),
        );
        let error = turned.boxminus(&mean);
        let covariance: SMatrix<f64, 15, 15> = start.covariance([]).unwrap();
        let attitude_error = error.fixed_rows::<3>(6).into_owned();
        let information = covariance.fixed_view::<3, 3>(6, 6).try_inverse().unwrap();
        // One standard deviation away.
        assert!(((attitude_error.transpose() * information * attitude_error).x - 1.0).abs() < 1e-9);
    }

    /// Sets one deviation of a start in the SI unit, or that of its extra state.
    type Set = fn(&mut StartSigmas, &mut f64, f64);

    /// Every deviation, with what an error calls it.
    const DEVIATIONS: [(&str, Set); 7] = [
        ("start position sigma", |sigmas, _, x| {
            sigmas.position = Length::new::<length::meter>(x);
        }),
        ("start velocity sigma", |sigmas, _, x| {
            sigmas.velocity = Velocity::new::<velocity::meter_per_second>(x);
        }),
        ("start tilt sigma", |sigmas, _, x| {
            sigmas.tilt = Angle::new::<angle::radian>(x);
        }),
        ("start heading sigma", |sigmas, _, x| {
            sigmas.heading = Angle::new::<angle::radian>(x);
        }),
        ("start accelerometer bias sigma", |sigmas, _, x| {
            sigmas.accel_bias = Acceleration::new::<acceleration::meter_per_second_squared>(x);
        }),
        ("start gyroscope bias sigma", |sigmas, _, x| {
            sigmas.gyro_bias = AngularVelocity::new::<angular_velocity::radian_per_second>(x);
        }),
        ("start extra sigma", |_, extra, x| *extra = x),
    ];

    #[test]
    fn a_deviation_that_is_negative_or_not_finite_is_refused_by_name() {
        for (what, set) in DEVIATIONS {
            let covariance = |deviation| -> Result<SMatrix<f64, 16, 16>, NavError> {
                let mut start = start_at(place(45.0, -75.0, 100.0));
                let mut extra = 0.5;
                set(&mut start.sigmas, &mut extra, deviation);
                start.covariance([extra])
            };
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let error = covariance(bad).unwrap_err();
                assert_eq!(error, NavError::NonFinite { what }, "{bad}");
            }
            let error = covariance(-1.0).unwrap_err();
            assert_eq!(error, NavError::Invalid { what });
            let exact = covariance(0.0).unwrap();
            assert!(exact.iter().all(|value| value.is_finite()), "{what}");
        }
    }

    #[test]
    fn a_start_without_a_latitude_has_no_covariance() {
        let covariance = |position| -> Result<SMatrix<f64, 15, 15>, NavError> {
            let start = StartState {
                position,
                ..start_at(place(45.0, -75.0, 100.0))
            };
            start.covariance([])
        };
        assert_eq!(covariance(Vec3::zeros()), Err(NavError::NearEarthCentre));
        let lost = Vec3::earth_fixed::<length::meter>(f64::NAN, 0.0, 0.0);
        assert_eq!(covariance(lost), Err(NavError::NonFinite { what: "position" }));
    }
}
