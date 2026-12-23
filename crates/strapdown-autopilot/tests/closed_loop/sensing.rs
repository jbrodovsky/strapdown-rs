//! What a flight begins with: its place, its sensors, and an estimator that starts a little wrong.

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::nalgebra::{SMatrix, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, time, velocity,
};
use strapdown::{
    AccelBiasWalk, Geodetic, GyroBiasWalk, Ins, InsConfig, InsFilter, InsNoise, LatitudeLongitude, MagneticField,
    Micros, NavState, Ned, Rot, StartSigmas, StartState, TangentPlane, Vec3,
};
use strapdown_physics::{Airframe, BaroErrors, GnssErrors, ImuErrors, MagErrors, SensorErrors, Simulator};

/// The filter's extra states: the bias of the barometer, and that of the magnetometer along each axis.
pub(crate) const EXTRA_STATES: usize = 4;
pub(crate) const STATES: usize = 15 + EXTRA_STATES;

pub(crate) type State = NavState<f64, EXTRA_STATES, STATES>;
pub(crate) type StateCovariance = SMatrix<f64, STATES, STATES>;
pub(crate) type InsWith<F> = Ins<F, f64, EXTRA_STATES, STATES>;

pub(crate) fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

pub(crate) fn meters_per_second(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

pub(crate) fn seconds(number: f64) -> Time {
    Time::new::<time::second>(number)
}

pub(crate) fn pascals(number: f64) -> Pressure {
    Pressure::new::<pressure::pascal>(number)
}

pub(crate) fn microtesla(number: f64) -> MagneticFluxDensity {
    MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(number)
}

/// Where the plane touches the Earth, at a height of 200 m.
pub(crate) fn origin() -> Geodetic {
    let origin = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    Geodetic::new(origin, meters(200.0)).unwrap()
}

pub(crate) fn plane() -> TangentPlane {
    TangentPlane::new(origin())
}

pub(crate) fn magnetic_field() -> Vec3<Ned, MagneticField> {
    Vec3::north_east_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0)
}

/// How uncertain the start is, and the turn-on biases of the IMU.
pub(crate) fn start_sigmas() -> StartSigmas {
    StartSigmas {
        position: meters(2.0),
        velocity: meters_per_second(0.2),
        tilt: Angle::new::<angle::degree>(1.0),
        heading: Angle::new::<angle::degree>(2.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
    }
}

/// The magnetometer's bias along each axis, which stays the same throughout a flight.
pub(crate) fn mag_bias() -> MagneticFluxDensity {
    microtesla(1.0)
}

/// What the filter is told of the magnetometer's noise: more than there is. It doesn't know that an error of its tilt
/// turns the heading too, and would be too sure of its heading in turns. `crates/strapdown-physics/tests/aiding.rs`
/// shows that it is consistent with this.
pub(crate) fn told_mag_noise() -> MagneticFluxDensity {
    microtesla(2.5)
}

/// A BMI088 on a vehicle that vibrates, and usual sensors beside it. Nothing comes late.
pub(crate) fn sensor_errors() -> SensorErrors {
    let imu = ImuErrors {
        accel_turn_on: start_sigmas().accel_bias,
        gyro_turn_on: start_sigmas().gyro_bias,
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        ..ImuErrors::bmi088().with_vibration(5.0)
    };
    let gnss = GnssErrors {
        position_ned: [1.5, 1.5, 3.0].map(meters),
        velocity_ned: [0.1, 0.1, 0.2].map(meters_per_second),
        interval: Micros(1_000_000),
        first_at: Micros(1_002_000),
        lever_arm: Vec3::forward_right_down::<length::meter>(0.0, 0.0, -0.1),
    };
    let baro = BaroErrors {
        noise: pascals(2.0),
        bias: pascals(500.0),
        bias_time_constant: Time::new::<time::hour>(24.0),
        limit: pascals(125_000.0),
        interval: Micros(40_000),
        first_at: Micros(1_000),
        delay: Micros(0),
    };
    let mag = MagErrors {
        noise: microtesla(0.5),
        bias: mag_bias(),
        bias_time_constant: Time::new::<time::hour>(1_000.0),
        limit: microtesla(4_900.0),
        interval: Micros(100_000),
        first_at: Micros(3_000),
        delay: Micros(0),
    };
    SensorErrors {
        gnss: Some(gnss),
        baro: Some(baro),
        mag: Some(mag),
        ..SensorErrors::new(imu)
    }
}

/// With the covariance reset, as an [`Ins`] recommends for IMU data with gaps.
pub(crate) fn ekf(mean: State, covariance: &StateCovariance) -> Ekf<State> {
    let filter = Ekf::new(mean, Dense::new(*covariance).unwrap()).unwrap();
    filter.with_covariance_reset(true)
}

pub(crate) fn ukf(mean: State, covariance: &StateCovariance) -> Ukf<State> {
    let filter = Ukf::new(mean, Dense::new(*covariance).unwrap()).unwrap();
    filter.with_covariance_reset(true)
}

/// An estimator that starts one standard deviation away from the true state, in each direction.
pub(crate) fn ins<K, F>(filter: fn(State, &StateCovariance) -> K, world: &Simulator<F, 4>) -> InsWith<K>
where
    K: InsFilter<f64, EXTRA_STATES, STATES>,
    F: Airframe<4>,
{
    let truth = world.state();
    let axes = plane().axes();
    let turn = Vector3::new(1.0, -1.0, 2.0).map(f64::to_radians);
    let start = StartState {
        time: world.time(),
        position: truth.position + axes * Vec3::north_east_down::<length::meter>(2.0, -2.0, 2.0),
        velocity: truth.velocity + axes * Vec3::north_east_down::<velocity::meter_per_second>(-0.2, 0.2, 0.2),
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(axes.raw() * turn) * truth.attitude.raw()),
        sigmas: start_sigmas(),
    };
    // The 500 Pa of the barometer are 42 m, and change with a time constant of a day.
    let baro_bias = 42.0;
    let baro_walk = baro_bias * (2.0_f64 / 86_400.0).sqrt();
    let covariance = start.covariance(extra_states(baro_bias, mag_bias().value)).unwrap();

    let SensorErrors { imu, gnss, .. } = sensor_errors();
    let noise = InsNoise {
        accel: imu.accel_noise,
        gyro: imu.gyro_noise,
        accel_bias: imu.accel_bias_walk,
        gyro_bias: imu.gyro_bias_walk,
        extra: extra_states(baro_walk, 0.0),
    };
    let config = InsConfig {
        gnss_lever_arm: gnss.unwrap().lever_arm,
        magnetic_field: Some(magnetic_field()),
        ..InsConfig::new(noise)
    };
    Ins::new(filter(start.mean(), &covariance), world.time(), config).unwrap()
}

pub(crate) fn extra_states(baro: f64, mag: f64) -> [f64; EXTRA_STATES] {
    [baro, mag, mag, mag]
}
