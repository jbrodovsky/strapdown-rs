//! A simulated x500 in the air, for the programs that fly.

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::SVector;
use strapdown::uom::si::f64::{Length, MagneticFluxDensity, Pressure, Time};
use strapdown::uom::si::{angular_velocity, length, magnetic_flux_density, pressure, time, velocity};
use strapdown::{
    Geodetic, Ins, InsConfig, MagneticField, Micros, NavState15, NavState19, Ned, RollPitchHeading, Rot, StartSigmas,
    StartState, TangentPlane, Vec3, earth_rate,
};
use strapdown_autopilot::{PathPoint, x500};
use strapdown_physics::{
    BaroErrors, BodyState, Earth, Environment, FlightDynamics, GnssErrors, MagErrors, Multirotor, Seed, SensorErrors,
    SensorSuite, Simulator, SimulatorConfig, Wind,
};

use crate::setup::{gnss_errors, imu_errors, ins_config, meters, place, start_near, start_sigmas};

/// The time from one IMU sample to the next.
pub const SAMPLE: Micros = Micros(4_000);

/// The simulated world: an x500, its sensors and the wind.
pub type World = Simulator<Multirotor, 4>;

/// An INS that also uses a barometer and a magnetometer.
pub type Navigation = Ins<Ekf<NavState19<f64>>, f64, 4, 19>;

/// The plane on which the vehicle flies. It touches the Earth at the [`place`].
///
/// # Errors
///
/// None in practice: the numbers are good.
pub fn plane() -> Result<TangentPlane, strapdown::NavError> {
    Ok(TangentPlane::new(place()?))
}

/// A point on the [`plane`], with its height above the ellipsoid. All in metres.
pub fn point(north: f64, east: f64, height: f64) -> PathPoint {
    PathPoint {
        north: meters(north),
        east: meters(east),
        height: meters(height),
    }
}

fn magnetic_field() -> Vec3<Ned, MagneticField> {
    Vec3::north_east_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0)
}

/// Usual sensors for a small multirotor.
fn sensor_errors() -> SensorErrors {
    let baro = BaroErrors {
        noise: Pressure::new::<pressure::pascal>(2.0),
        bias: Pressure::new::<pressure::pascal>(500.0),
        bias_time_constant: Time::new::<time::hour>(24.0),
        limit: Pressure::new::<pressure::pascal>(125_000.0),
        interval: Micros(40_000),
        first_at: Micros(1_000),
        delay: Micros(0),
    };
    let mag = MagErrors {
        noise: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(0.5),
        bias: start_sigmas().mag_bias,
        bias_time_constant: Time::new::<time::hour>(1_000.0),
        limit: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(4_900.0),
        interval: Micros(100_000),
        first_at: Micros(3_000),
        delay: Micros(0),
    };
    SensorErrors {
        gnss: Some(GnssErrors {
            first_at: Micros(1_002_000),
            ..gnss_errors()
        }),
        baro: Some(baro),
        mag: Some(mag),
        ..SensorErrors::new(imu_errors())
    }
}

// --8<-- [start:hovering]
/// An x500 that hovers 150 m above the ellipsoid with its nose to the north, in a wind of 5 m/s.
///
/// # Errors
///
/// None in practice: the numbers are good.
pub fn hovering(seed: u64) -> Result<World, Box<dyn std::error::Error>> {
    let plane = plane()?;
    let attitude = plane.axes() * Rot::from_roll_pitch_heading(RollPitchHeading::default());
    let at_rest = BodyState {
        position: plane.to_ecef(&Vec3::north_east_down::<length::meter>(0.0, 0.0, -50.0)),
        velocity: Vec3::zeros(),
        attitude,
        rate: attitude.inverse() * earth_rate(),
    };
    let environment = Environment {
        earth: Earth::wgs84(),
        wind: Wind::Steady(Vec3::north_east_down::<velocity::meter_per_second>(3.0, -4.0, 0.0)),
        magnetic_field: magnetic_field(),
    };
    let rotor_speeds = SVector::repeat(x500::hover_speed().get::<angular_velocity::radian_per_second>());
    let dynamics = FlightDynamics::new(Multirotor::x500()?, environment, at_rest, rotor_speeds, Micros(0));
    let sensors = SensorSuite::new(sensor_errors(), Seed::single(seed))?;
    Ok(Simulator::new(
        dynamics,
        sensors,
        [x500::hover_speed(); 4],
        SimulatorConfig::default(),
    )?)
}
// --8<-- [end:hovering]

/// An INS that starts a little beside the true state of `world`.
///
/// # Errors
///
/// None in practice: the numbers are good.
pub fn navigation(world: &World) -> Result<Navigation, Box<dyn std::error::Error>> {
    let truth = world.state();
    let state = NavState15::new(truth.position, truth.velocity, truth.attitude);
    let start = StartState {
        // The bias of the barometer: 500 Pa.
        sigmas: StartSigmas {
            baro_bias: meters(42.0),
            ..start_sigmas()
        },
        ..start_near(&state, world.time())?
    };
    // --8<-- [start:filter]
    let filter: Ekf<NavState19<f64>> =
        Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?.with_covariance_reset(true);
    let config = InsConfig {
        magnetic_field: Some(magnetic_field()),
        ..ins_config()
    };
    let ins = Ins::new(filter, start.time, config)?;
    // --8<-- [end:filter]
    Ok(ins)
}

/// Where the vehicle of `world` is.
///
/// # Errors
///
/// None in practice: the position is near the plane.
pub fn position(world: &World) -> Result<PathPoint, strapdown::NavError> {
    let position = &world.state().position;
    let [north, east, _]: [f64; 3] = plane()?.to_local(position).get::<length::meter>().into();
    let height: Length = Geodetic::from_ecef(position)?.height();
    Ok(PathPoint {
        north: meters(north),
        east: meters(east),
        height,
    })
}
