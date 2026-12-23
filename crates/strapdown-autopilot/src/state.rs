//! What control and guidance know about the vehicle.

use strapdown::uom::si::f64::{Length, Pressure};
use strapdown::{
    AngularRate, Body, Geodetic, LinearVelocity, Ltp, Micros, NavError, NavSolution, Position, Rot, TangentPlane, Vec3,
    earth_rate,
};

/// Where a vehicle is and how it moves, relative to a tangent plane.
///
/// [`FlightState::new`] makes it from a navigation solution. A test can fill it in from a simulated body
/// instead.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlightState {
    /// The time that the state is for.
    pub time: Micros,
    /// The position on the tangent plane.
    ///
    /// Its down axis is straight, and the Earth is round: 10 km from the origin, a vehicle that has kept its
    /// height is 8 m below the plane. Use [`height`](Self::height) for heights.
    pub position: Vec3<Ltp, Position>,
    /// The velocity relative to the Earth.
    pub velocity: Vec3<Ltp, LinearVelocity>,
    /// The rotation from the body axes to those of the plane.
    pub attitude: Rot<Body, Ltp>,
    /// How fast the vehicle turns relative to the plane, which turns with the Earth.
    pub rate: Vec3<Body, AngularRate>,
    /// The height above the ellipsoid.
    pub height: Length,
    /// The dynamic pressure that the airspeed sensor measures, if the vehicle has one.
    pub dynamic_pressure: Option<Pressure>,
}

impl FlightState {
    /// The state of a vehicle with this navigation `solution`, relative to `plane`.
    ///
    /// `gyro_rate` is what the gyroscope measures at the time of the solution, with its bias: for the newest
    /// IMU sample, `sample.angle / sample.interval.as_time()`.
    ///
    /// # Errors
    ///
    /// Returns what [`Geodetic::from_ecef`] returns if the position of the solution has no height: a
    /// [`NavError::NonFinite`] or a [`NavError::NearEarthCentre`]. No other number is checked.
    pub fn new(
        solution: &NavSolution,
        gyro_rate: Vec3<Body, AngularRate>,
        plane: &TangentPlane,
        dynamic_pressure: Option<Pressure>,
    ) -> Result<Self, NavError> {
        let to_plane = plane.axes().inverse();
        let earth_rate = solution.attitude.inverse() * earth_rate();
        Ok(Self {
            time: solution.time,
            position: plane.to_local(&solution.position),
            velocity: to_plane * solution.velocity,
            attitude: to_plane * solution.attitude,
            rate: gyro_rate - solution.gyro_bias - earth_rate,
            height: Geodetic::from_ecef(&solution.position)?.height(),
            dynamic_pressure,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::FlightState;
    use strapdown::uom::si::f64::{Angle, Length, Pressure};
    use strapdown::uom::si::{acceleration, angle, angular_velocity, length, pressure, velocity};
    use strapdown::{
        AngularRate, Body, Covariance, Geodetic, LatitudeLongitude, Ltp, Micros, NavError, NavSolution,
        RollPitchHeading, Rot, TangentPlane, Vec3, earth_rate,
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

    fn origin() -> Geodetic {
        place(45.0, 10.0, 100.0)
    }

    fn attitude() -> Rot<Body, Ltp> {
        Rot::from_roll_pitch_heading(RollPitchHeading {
            roll: Angle::new::<angle::degree>(20.0),
            pitch: Angle::new::<angle::degree>(-10.0),
            heading: Angle::new::<angle::degree>(130.0),
        })
    }

    fn gyro_bias() -> Vec3<Body, AngularRate> {
        Vec3::forward_right_down::<angular_velocity::degree_per_second>(0.3, -0.2, 0.1)
    }

    /// The solution of a vehicle at rest at `place`, with [`attitude`] and [`gyro_bias`].
    fn at_rest(place: Geodetic) -> NavSolution {
        NavSolution {
            time: Micros(5_000_000),
            position: place.to_ecef(),
            velocity: Vec3::zeros(),
            attitude: TangentPlane::new(origin()).axes() * attitude(),
            accel_bias: Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.1, 0.2, 0.3),
            gyro_bias: gyro_bias(),
            position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0; 3]),
            velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
            attitude_covariance: Covariance::from_standard_deviations::<angle::degree>([1.0; 3]),
        }
    }

    /// What a gyroscope with [`gyro_bias`] reads on a vehicle that turns at `rate` relative to the Earth.
    fn gyro_reading(solution: &NavSolution, rate: Vec3<Body, AngularRate>) -> Vec3<Body, AngularRate> {
        rate + solution.attitude.inverse() * earth_rate() + gyro_bias()
    }

    fn flight_state(solution: &NavSolution, rate: Vec3<Body, AngularRate>) -> Result<FlightState, NavError> {
        let plane = TangentPlane::new(origin());
        FlightState::new(solution, gyro_reading(solution, rate), &plane, None)
    }

    #[test]
    fn the_height_is_right_10_km_from_the_origin() {
        // 0.09 degrees of latitude are 10.0 km.
        let state = flight_state(&at_rest(place(45.09, 10.0, 150.0)), Vec3::zeros()).unwrap();
        let north = state.position.get::<length::meter>().x;
        assert!((north - 10_000.0).abs() < 10.0, "{north} m north");
        let height = state.height.get::<length::meter>();
        assert!((height - 150.0).abs() < 1e-6, "{height} m high");
        // The plane is above the curved Earth there, by d^2 / 2R: 1e8 / (2 * 6.37e6) = 7.85 m.
        let from_the_plane = 100.0 - state.position.get::<length::meter>().z;
        assert!((height - from_the_plane - 7.85).abs() < 0.1, "{from_the_plane} m high");
    }

    #[test]
    fn at_rest_the_rate_is_zero() {
        let state = flight_state(&at_rest(origin()), Vec3::zeros()).unwrap();
        let rate = state.rate.norm().get::<angular_velocity::radian_per_second>();
        assert!(rate < 1e-12, "{rate} rad/s");
    }

    #[test]
    fn a_turn_relative_to_the_earth_is_the_rate() {
        let turn = Vec3::forward_right_down::<angular_velocity::degree_per_second>(10.0, -20.0, 30.0);
        let state = flight_state(&at_rest(origin()), turn).unwrap();
        let off = (state.rate - turn).norm().get::<angular_velocity::radian_per_second>();
        assert!(off < 1e-12, "{off} rad/s");
    }

    #[test]
    fn position_velocity_and_attitude_are_along_the_plane() {
        let plane = TangentPlane::new(origin());
        let position = Vec3::<Ltp, _>::north_east_down::<length::meter>(300.0, -400.0, -50.0);
        let velocity = Vec3::<Ltp, _>::north_east_down::<velocity::meter_per_second>(5.0, 6.0, -7.0);
        let solution = NavSolution {
            position: plane.to_ecef(&position),
            velocity: plane.axes() * velocity,
            ..at_rest(origin())
        };
        let pressure = Some(Pressure::new::<pressure::pascal>(120.0));
        let state = FlightState::new(&solution, Vec3::zeros(), &plane, pressure).unwrap();
        assert_eq!(state.time, solution.time);
        assert!((state.position - position).norm().get::<length::meter>() < 1e-8);
        assert!((state.velocity - velocity).norm().get::<velocity::meter_per_second>() < 1e-12);
        assert!(state.attitude.raw().angle_to(attitude().raw()) < 1e-7);
        assert_eq!(state.dynamic_pressure, pressure);
    }

    #[test]
    fn a_position_without_a_height_is_refused() {
        let solution = NavSolution {
            position: Vec3::earth_fixed::<length::meter>(f64::NAN, 0.0, 0.0),
            ..at_rest(origin())
        };
        let refused = flight_state(&solution, Vec3::zeros());
        assert_eq!(refused, Err(NavError::NonFinite { what: "position" }));
    }
}
