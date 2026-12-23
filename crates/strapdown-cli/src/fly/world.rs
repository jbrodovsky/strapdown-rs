//! The simulated world of a flight: the wind, the sensors, and the vehicle in steady flight.

use strapdown::nalgebra::{UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::magnetic_flux_density::microtesla;
use strapdown::uom::si::pressure::pascal;
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, time, velocity};
use strapdown::{
    AccelBiasWalk, Geodetic, GyroBiasWalk, LatitudeLongitude, LinearVelocity, Micros, Ned, Rot, StartSigmas,
    StartState, TangentPlane, Vec3, earth_rate,
};
use strapdown_autopilot::PathPoint;
use strapdown_physics::{
    AirspeedErrors, BaroErrors, BodyState, Earth, Environment, FlightDynamics, GnssErrors, GustConditions, Gusts,
    ImuErrors, MagErrors, SensorErrors, SensorSuite, Simulator, SimulatorConfig, Wind,
};

use super::error::{FlightError, Section};
use super::vehicle::{SimulatedVehicle, SteadyFlight};
use crate::config::{SensorsConfig, SimulatorSource, StartConfig, WindConfig};
use crate::magnetic_field::earth_magnetic_field;

/// The start of a flight as the config has it, checked.
pub(super) struct Start {
    /// Touches the Earth at the height of the start, so the vehicle begins at its origin.
    pub(super) plane: TangentPlane,
    pub(super) place: Geodetic,
    pub(super) course: Angle,
    pub(super) speed: Velocity,
}

impl Start {
    /// The start that `config` asks for, for the vehicle `V`. Whether it can fly at this speed isn't checked.
    pub(super) fn new<V: SimulatedVehicle>(config: &StartConfig) -> Result<Self, FlightError> {
        let section = Section::new("[source.start]");
        let place = LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(section.finite("latitude_deg", config.latitude_deg)?),
            longitude: Angle::new::<angle::degree>(section.finite("longitude_deg", config.longitude_deg)?),
        };
        let height = Length::new::<length::meter>(section.finite("height_m", config.height_m)?);
        let place = Geodetic::new(place, height)
            .map_err(|error| section.refuse(format!("latitude_deg, longitude_deg, height_m: {error}")))?;
        let speed = section.zero_or_more("speed_m_s", config.speed_m_s.unwrap_or(V::START_SPEED))?;
        Ok(Self {
            plane: TangentPlane::new(place),
            place,
            course: Angle::new::<angle::degree>(section.finite("course_deg", config.course_deg)?),
            speed: Velocity::new::<velocity::meter_per_second>(speed),
        })
    }

    /// Where the first leg begins.
    pub(super) fn point(&self) -> PathPoint {
        PathPoint {
            north: Length::default(),
            east: Length::default(),
            height: self.place.height(),
        }
    }
}

/// The wind without its gusts.
pub(super) fn mean_wind(config: &WindConfig) -> Result<Vec3<Ned, LinearVelocity>, FlightError> {
    match *config {
        WindConfig::None => Ok(Vec3::zeros()),
        WindConfig::Steady {
            to_north_m_s,
            to_east_m_s,
        }
        | WindConfig::Gusts {
            to_north_m_s,
            to_east_m_s,
            ..
        } => {
            let section = Section::new("[source.wind]");
            Ok(Vec3::north_east_down::<velocity::meter_per_second>(
                section.finite("to_north_m_s", to_north_m_s)?,
                section.finite("to_east_m_s", to_east_m_s)?,
                0.0,
            ))
        }
    }
}

fn wind(config: &WindConfig, seed: u64) -> Result<Wind, FlightError> {
    let mean = mean_wind(config)?;
    match *config {
        WindConfig::None => Ok(Wind::Calm),
        WindConfig::Steady { .. } => Ok(Wind::Steady(mean)),
        WindConfig::Gusts {
            speed_at_20_feet_m_s,
            height_above_ground_m,
            airspeed_m_s,
            ..
        } => {
            let section = Section::new("[source.wind]");
            let speed = |number| Velocity::new::<velocity::meter_per_second>(number);
            let conditions = GustConditions {
                mean,
                speed_at_20_feet: speed(section.zero_or_more("speed_at_20_feet_m_s", speed_at_20_feet_m_s)?),
                height_above_ground: Length::new::<length::meter>(
                    section.more_than_zero("height_above_ground_m", height_above_ground_m)?,
                ),
                airspeed: speed(section.more_than_zero("airspeed_m_s", airspeed_m_s)?),
            };
            // Only the largest height is left to refuse.
            let gusts = Gusts::new(conditions, seed).map_err(|_| {
                section.refuse("height_above_ground_m: the gusts are known up to 304.8 m, or 1000 feet")
            })?;
            Ok(Wind::Gusts(gusts))
        }
    }
}

/// The sensors that `config` asks for, with the errors of the autopilot's own tests where it doesn't say. All but the fixes
/// are available at once.
fn sensors(config: &SensorsConfig, needs_airspeed: bool, seed: u64) -> Result<SensorSuite, FlightError> {
    let section = Section::new("[source.sensors]");
    let vibration = section.zero_or_more("imu_vibration", config.imu_vibration)?;
    let sigmas = start_sigmas();
    let imu = ImuErrors {
        accel_turn_on: sigmas.accel_bias,
        gyro_turn_on: sigmas.gyro_bias,
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        ..ImuErrors::bmi088().with_vibration(vibration)
    };
    // At 25 m/s, 3 Pa are 0.1 m/s.
    let airspeed = AirspeedErrors {
        noise: pascals(3.0),
        bias: pascals(5.0),
        bias_time_constant: Time::new::<time::second>(300.0),
        limit: pascals(4_000.0),
        interval: Micros(20_000),
        first_at: Micros(2_000),
        delay: Micros(0),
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
        noise: MagneticFluxDensity::new::<microtesla>(0.5),
        bias: sigmas.mag_bias,
        bias_time_constant: Time::new::<time::hour>(1_000.0),
        limit: MagneticFluxDensity::new::<microtesla>(4_900.0),
        interval: Micros(100_000),
        first_at: Micros(3_000),
        delay: Micros(0),
    };
    let delay = section.zero_or_more("gnss_delay_s", config.gnss_delay_s)?;
    let errors = SensorErrors {
        gnss: config.gnss.then(|| receiver(config, &section)).transpose()?,
        gnss_delay: Micros::from_seconds(delay).unwrap_or(Micros(u64::MAX)),
        baro: config.baro.then_some(baro),
        mag: config.mag.then_some(mag),
        airspeed: config.airspeed.unwrap_or(needs_airspeed).then_some(airspeed),
        ..SensorErrors::new(imu)
    };
    SensorSuite::new(errors, seed)
        .map_err(|_| section.refuse("gnss_delay_s: it is so long that too many fixes would be on their way at once"))
}

/// The GNSS receiver that `config` asks for.
fn receiver(config: &SensorsConfig, section: &Section) -> Result<GnssErrors, FlightError> {
    let position = section.all_more_than_zero("gnss_position_m", config.gnss_position_m)?;
    let velocity = section.all_more_than_zero("gnss_velocity_m_s", config.gnss_velocity_m_s)?;
    let interval = Micros::from_seconds(config.gnss_interval_s)
        .filter(|interval| *interval >= Micros(1_000))
        .ok_or_else(|| section.refuse("gnss_interval_s: it must be 0.001 or more"))?;
    let [forward, right, down] = config.gnss_lever_arm_m;
    for component in config.gnss_lever_arm_m {
        section.finite("gnss_lever_arm_m", component)?;
    }
    Ok(GnssErrors {
        position_ned: position.map(Length::new::<length::meter>),
        velocity_ned: velocity.map(Velocity::new::<velocity::meter_per_second>),
        interval,
        // Between two samples of the IMU, as those of a real receiver are.
        first_at: Micros(interval.0.saturating_add(2_000)),
        lever_arm: Vec3::forward_right_down::<length::meter>(forward, right, down),
    })
}

/// The vehicle in `steady_flight` from `start`, with everything around it.
pub(super) fn simulator<V: SimulatedVehicle>(
    config: &SimulatorSource,
    start: &Start,
    steady_flight: &SteadyFlight<V>,
) -> Result<Simulator<V::Airframe, 4>, FlightError> {
    let source = Section::new("[source]");
    let position = start.place.to_ecef();
    let environment = Environment {
        earth: Earth::wgs84(),
        wind: wind(&config.wind, config.seed)?,
        magnetic_field: earth_magnetic_field(&position, config.date).map_err(|error| source.refuse(error))?,
    };
    let attitude = start.place.ned_to_ecef() * steady_flight.attitude;
    let state = BodyState {
        position,
        velocity: start.place.ned_to_ecef() * steady_flight.velocity,
        attitude,
        // It turns with the Earth.
        rate: attitude.inverse() * earth_rate(),
    };
    let sensors = sensors(&config.sensors, V::NEEDS_AIRSPEED, config.seed)?;
    let airframe = V::airframe().map_err(|error| source.refuse(error))?;
    let dynamics = FlightDynamics::new(airframe, environment, state, steady_flight.lag, Micros(0));
    let actuators = V::for_airframe(&steady_flight.actuators);
    Simulator::new(dynamics, sensors, actuators, SimulatorConfig::default()).map_err(|error| source.refuse(error))
}

/// How far the estimator's start may be from the true one, and how large the biases of the sensors are.
pub(super) fn start_sigmas() -> StartSigmas {
    StartSigmas {
        position: Length::new::<length::meter>(2.0),
        velocity: Velocity::new::<velocity::meter_per_second>(0.2),
        tilt: Angle::new::<angle::degree>(1.0),
        heading: Angle::new::<angle::degree>(2.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        // The barometer's 500 Pa.
        baro_bias: Length::new::<length::meter>(42.0),
        mag_bias: MagneticFluxDensity::new::<microtesla>(1.0),
    }
}

/// Where the estimator starts: one standard deviation away from the true state in each direction. That is the same in
/// every flight, whatever its seed.
pub(super) fn estimator_start(truth: &BodyState, plane: &TangentPlane) -> StartState {
    let axes = plane.axes();
    let turn = Vector3::new(1.0, -1.0, 2.0).map(f64::to_radians);
    StartState {
        time: Micros(0),
        position: truth.position + axes * Vec3::north_east_down::<length::meter>(2.0, -2.0, 2.0),
        velocity: truth.velocity + axes * Vec3::north_east_down::<velocity::meter_per_second>(-0.2, 0.2, 0.2),
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(axes.raw() * turn) * truth.attitude.raw()),
        sigmas: start_sigmas(),
    }
}

fn pascals(number: f64) -> Pressure {
    Pressure::new::<pascal>(number)
}
