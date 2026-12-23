//! Where a filter starts, and how sure it is of that.

use nalgebra::{Matrix3, RealField, SMatrix, SVector, Vector3};

use crate::gnss::ned_covariance_in_ecef;
use crate::state::narrow;
use crate::{Body, Ecef, LinearVelocity, Micros, NavState, Position, Rot, Vec3};

/// The state in which a run starts, and its uncertainty.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
/// use strapdown::nalgebra::SMatrix;
/// use strapdown::{Body, Geodetic, Micros, NavState15, Ned, Rot, StartSigmas, StartState, Vec3};
///
/// let place = Geodetic::new(
///     Angle::new::<angle::degree>(45.0),
///     Angle::new::<angle::degree>(-75.0),
///     Length::new::<length::meter>(100.0),
/// )?;
/// let start = StartState {
///     time: Micros(0),
///     position: place.to_ecef(),
///     velocity: Vec3::zeros(),
///     // Level, and heading north.
///     attitude: place.ned_to_ecef() * Rot::<Body, Ned>::identity(),
///     sigmas: StartSigmas {
///         position: 2.0,
///         velocity: 0.2,
///         tilt: 0.02,
///         heading: 0.05,
///         accel_bias: 0.03,
///         gyro_bias: 1e-3,
///     },
/// };
/// let mean: NavState15<f64> = start.mean();
/// let covariance: SMatrix<f64, 15, 15> = start.covariance([]);
/// assert_eq!(mean.position, start.position);
/// assert_eq!(covariance[(0, 0)], 4.0);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartState {
    /// When the run starts.
    pub time: Micros,
    /// Position.
    pub position: Vec3<Ecef, Position>,
    /// Velocity relative to the Earth.
    pub velocity: Vec3<Ecef, LinearVelocity>,
    /// The rotation from the body axes to the Earth-fixed axes.
    pub attitude: Rot<Body, Ecef>,
    /// How uncertain the state is.
    pub sigmas: StartSigmas,
}

/// The standard deviations of the errors of a [`StartState`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartSigmas {
    /// Of the position along every axis, in metres.
    pub position: f64,
    /// Of the velocity along every axis, in m/s.
    pub velocity: f64,
    /// Of the attitude about the north axis and about the east axis, in radians.
    pub tilt: f64,
    /// Of the attitude about the down axis, in radians.
    pub heading: f64,
    /// Of the accelerometer bias along every axis, in m/s^2.
    pub accel_bias: f64,
    /// Of the gyroscope bias along every axis, in rad/s.
    pub gyro_bias: f64,
}

impl StartState {
    /// The mean a filter starts from. The biases and the extra states are zero.
    pub fn mean<T: RealField + Copy, const E: usize, const N: usize>(&self) -> NavState<T, E, N> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        NavState {
            position: self.position,
            velocity: self.velocity,
            attitude: self.attitude,
            accel_bias: Vector3::zeros(),
            gyro_bias: Vector3::zeros(),
            extra: SVector::zeros(),
        }
    }

    /// The covariance a filter starts from, in the order of the error state of [`NavState`].
    /// `extra` holds the standard deviations of the extra states.
    ///
    /// The attitude block is NaN if the position has no latitude, being within 50 km of the Earth's
    /// centre or not finite. Filters refuse such a covariance.
    pub fn covariance<T: RealField + Copy, const E: usize, const N: usize>(&self, extra: [f64; E]) -> SMatrix<T, N, N> {
        let () = NavState::<T, E, N>::DIMENSIONS_AGREE;
        let square = |sigma: f64| sigma * sigma;
        let sigmas = &self.sigmas;
        let mut covariance = SMatrix::<f64, N, N>::zeros();
        for (start, sigma) in [
            (0, sigmas.position),
            (3, sigmas.velocity),
            (9, sigmas.accel_bias),
            (12, sigmas.gyro_bias),
        ] {
            covariance
                .fixed_view_mut::<3, 3>(start, start)
                .fill_diagonal(square(sigma));
        }
        covariance
            .fixed_view_mut::<3, 3>(6, 6)
            .copy_from(&self.attitude_covariance());
        let extra = SVector::<f64, E>::from(extra).map(square);
        covariance
            .fixed_view_mut::<E, E>(15, 15)
            .copy_from(&SMatrix::from_diagonal(&extra));
        covariance.map(narrow)
    }

    /// The covariance of the attitude error along the Earth-fixed axes.
    fn attitude_covariance(&self) -> Matrix3<f64> {
        let StartSigmas { tilt, heading, .. } = self.sigmas;
        let along_ned = Matrix3::from_diagonal(&Vector3::new(tilt * tilt, tilt * tilt, heading * heading));
        ned_covariance_in_ecef(&self.position, &along_ned).unwrap_or_else(|_| Matrix3::repeat(f64::NAN))
    }
}

#[cfg(test)]
mod tests {
    use estimate::manifold::Manifold;
    use nalgebra::{Matrix3, SMatrix, Vector1, Vector3};
    use uom::si::f64::{Angle, Length};
    use uom::si::{angle, length, velocity};

    use super::{StartSigmas, StartState};
    use crate::{Body, Geodetic, Micros, NavState15, NavState16, Ned, RollPitchHeading, Rot, Vec3};

    fn place(latitude_degrees: f64, longitude_degrees: f64, height_meters: f64) -> Geodetic {
        Geodetic::new(
            Angle::new::<angle::degree>(latitude_degrees),
            Angle::new::<angle::degree>(longitude_degrees),
            Length::new::<length::meter>(height_meters),
        )
        .unwrap()
    }

    const SIGMAS: StartSigmas = StartSigmas {
        position: 2.0,
        velocity: 0.2,
        tilt: 0.01,
        heading: 0.1,
        accel_bias: 0.03,
        gyro_bias: 1e-3,
    };

    fn start_at(place: Geodetic) -> StartState {
        let angles = RollPitchHeading {
            roll: Angle::new::<angle::radian>(0.1),
            pitch: Angle::new::<angle::radian>(-0.2),
            heading: Angle::new::<angle::radian>(0.7),
        };
        StartState {
            time: Micros(5),
            position: place.to_ecef(),
            velocity: Vec3::new::<velocity::meter_per_second>(1.0, 2.0, 3.0),
            attitude: place.ned_to_ecef() * Rot::<Body, Ned>::from_roll_pitch_heading(angles),
            sigmas: SIGMAS,
        }
    }

    #[test]
    fn the_mean_has_no_biases() {
        let start = start_at(place(45.0, -75.0, 100.0));
        let mean: NavState16<f32> = start.mean();
        assert_eq!(mean.position, start.position);
        assert_eq!(mean.velocity, start.velocity);
        assert_eq!(mean.attitude, start.attitude);
        assert_eq!(mean.accel_bias, Vector3::zeros());
        assert_eq!(mean.gyro_bias, Vector3::zeros());
        assert_eq!(mean.extra, Vector1::zeros());
    }

    #[test]
    fn sigmas_become_variances_in_the_order_of_the_error_state() {
        let start = start_at(place(45.0, -75.0, 100.0));
        let covariance: SMatrix<f64, 16, 16> = start.covariance([0.5]);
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
        let covariance: SMatrix<f64, 15, 15> = start.covariance([]);
        let expected = Matrix3::from_diagonal(&Vector3::new(1e-4, 1e-2, 1e-4));
        assert!((covariance.fixed_view::<3, 3>(6, 6) - expected).amax() < 1e-15);
    }

    #[test]
    fn a_heading_error_turns_the_vehicle_by_the_heading_sigma() {
        let place = place(45.0, -75.0, 100.0);
        let start = start_at(place);
        let mean: NavState15<f64> = start.mean();
        let heading_error = RollPitchHeading {
            heading: Angle::new::<angle::radian>(SIGMAS.heading),
            ..RollPitchHeading::default()
        };
        // A turn about the down axis, from north, east and down to north, east and down.
        let turned = place.ned_to_ecef().raw()
            * Rot::<Body, Ned>::from_roll_pitch_heading(heading_error).raw()
            * place.ned_to_ecef().raw().inverse()
            * start.attitude.raw();
        let error = NavState15 {
            attitude: Rot::from_raw(turned),
            ..mean
        }
        .boxminus(&mean);
        let covariance: SMatrix<f64, 15, 15> = start.covariance([]);
        let attitude_error = error.fixed_rows::<3>(6).into_owned();
        let information = covariance.fixed_view::<3, 3>(6, 6).try_inverse().unwrap();
        // One standard deviation away.
        assert!(((attitude_error.transpose() * information * attitude_error).x - 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_start_without_a_latitude_has_no_attitude_covariance() {
        let start = StartState {
            position: Vec3::zeros(),
            ..start_at(place(45.0, -75.0, 100.0))
        };
        let covariance: SMatrix<f64, 15, 15> = start.covariance([]);
        assert!(covariance.fixed_view::<3, 3>(6, 6).iter().all(|value| value.is_nan()));
    }
}
