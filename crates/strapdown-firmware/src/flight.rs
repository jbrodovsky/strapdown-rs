//! The flight: an x500 in gusts, with sensors that have errors, and an EKF and a UKF that navigate by them.

use core::fmt::{self, Write};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::nalgebra::{Vector3, Vector4};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, time, velocity,
};
use strapdown::{
    AccelBiasWalk, AngularRate, BaroBiasWalk, Body, Estimator, Geodetic, GyroBiasWalk, Ins, InsConfig, InsNoise,
    LatitudeLongitude, MagBiasWalk, Micros, NavError, NavSolution, NavState19, Plant, Rot, SensorSource, StartBiases,
    StartSigmas, StartState, Vec3, earth_rate,
};
use strapdown_physics::{
    BaroErrors, BodyState, Earth, Environment, FlightDynamics, GnssErrors, GustConditions, Gusts, ImuErrors, MagErrors,
    Multirotor, Seed, SensorErrors, SensorSuite, Simulator, SimulatorConfig, Wind,
};

/// How long the flight takes, in seconds.
const SECONDS: u64 = 10;
/// The time from one command to the next, and from one IMU sample to the next.
const SAMPLE: Micros = Micros(4_000);

/// The speed at which the rotors about carry the vehicle, in rad/s.
const HOVER: f64 = 757.0;

/// Why there is no whole flight.
#[derive(Debug)]
pub(crate) enum Failure {
    /// The simulation or the navigation failed.
    Flight(NavError),
    /// The numbers could not be written.
    Output,
}

impl fmt::Display for Failure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Flight(cause) => write!(formatter, "the flight failed: {cause}"),
            Self::Output => write!(formatter, "the output failed"),
        }
    }
}

impl From<NavError> for Failure {
    fn from(cause: NavError) -> Self {
        Self::Flight(cause)
    }
}

impl From<fmt::Error> for Failure {
    fn from(_: fmt::Error) -> Self {
        Self::Output
    }
}

/// A running FNV-1a checksum of the bits of numbers.
struct Bits(u64);

impl Bits {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn add<'a>(&mut self, numbers: impl IntoIterator<Item = &'a f64>) {
        for byte in numbers.into_iter().flat_map(|number| number.to_bits().to_le_bytes()) {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn add_state(&mut self, state: &BodyState) {
        self.add(state.position.si());
        self.add(state.velocity.si());
        self.add(state.attitude.raw().coords.iter());
        self.add(state.rate.si());
    }

    fn add_solution(&mut self, solution: &NavSolution) {
        self.add(solution.position.si());
        self.add(solution.velocity.si());
        self.add(solution.attitude.raw().coords.iter());
        self.add(solution.accel_bias.si());
        self.add(solution.gyro_bias.si());
        self.add(solution.position_covariance.si());
        self.add(solution.velocity_covariance.si());
        self.add(solution.attitude_covariance.si());
    }
}

/// Flies, and writes a line for every second: checksums of all true states and all solutions so far, and the bits of the
/// height in the solution of the EKF.
///
/// The solution of the EKF also steers the vehicle, so a bit that differs in it changes everything after.
///
/// # Errors
///
/// Returns a [`Failure`] if the simulation or the navigation fails, or `out` can't be written to.
pub(crate) fn fly(out: &mut impl Write) -> Result<(), Failure> {
    let mut world = world()?;
    let start = start(&world)?;
    let covariance = Dense::new(start.covariance()?).map_err(NavError::from)?;
    let mean = start.mean();
    let ekf: Ekf<NavState19<f64>> = Ekf::new(mean, covariance.clone()).map_err(NavError::from)?;
    let ukf: Ukf<NavState19<f64>> = Ukf::new(mean, covariance).map_err(NavError::from)?;
    let mut ekf = Ins::new(ekf, start.time, config())?;
    let mut ukf = Ins::new(ukf, start.time, config())?;
    let (mut truth_bits, mut ekf_bits, mut ukf_bits) = (Bits::new(), Bits::new(), Bits::new());
    for second in 0..SECONDS {
        let end = Micros(second.saturating_add(1).saturating_mul(1_000_000));
        while world.time() < end {
            while let Some(event) = world.next()? {
                ekf.handle(&event, &mut |_report| {})?;
                ukf.handle(&event, &mut |_report| {})?;
                ekf_bits.add_solution(&ekf.solution());
                ukf_bits.add_solution(&ukf.solution());
            }
            world.command(&command(&ekf.solution(), &world.state().rate)?)?;
            world.advance(Micros(world.time().0.saturating_add(SAMPLE.0)))?;
            truth_bits.add_state(world.state());
        }
        writeln!(
            out,
            "{:2} s  truth {:016x}  ekf {:016x}  ukf {:016x}  height {:016x}",
            second.saturating_add(1),
            truth_bits.0,
            ekf_bits.0,
            ukf_bits.0,
            Geodetic::from_ecef(&ekf.solution().position)?.height().value.to_bits(),
        )?;
    }
    // A vehicle that tumbles would be a poor test.
    let height = Geodetic::from_ecef(&world.state().position)?.height() - place()?.height();
    if height.abs() > Length::new::<length::meter>(20.0) {
        return Err(NavError::Invalid {
            what: "height: the vehicle fell",
        }
        .into());
    }
    Ok(())
}

/// The rotors hold the vehicle level by the attitude in `solution` and its true `rate`, while it is told to tilt and
/// to turn to and fro.
fn command(solution: &NavSolution, rate: &Vec3<Body, AngularRate>) -> Result<[AngularVelocity; 4], NavError> {
    let phase = solution.time.as_seconds() * core::f64::consts::TAU;
    let to_ned = Geodetic::from_ecef(&solution.position)?.ned_to_ecef().inverse();
    let down = (to_ned * solution.attitude).inverse().raw() * Vector3::z();
    let roll = libm::cos(phase / 2.0) - down.y * 8.0 - rate.si().x * 1.6;
    let pitch = libm::sin(phase / 3.0) + down.x * 8.0 - rate.si().y * 1.6;
    let yaw = libm::cos(phase / 4.0) - rate.si().z;
    // Front right, back left, front left, back right. Each number says how a rotor helps to roll right, to pitch up and
    // to turn right.
    let rotors = [[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0], [-1.0, -1.0, -1.0]];
    Ok(rotors.map(|[rolls, pitches, turns]| {
        let change = (rolls * roll + pitches * pitch + turns * yaw) * 20.0;
        AngularVelocity::new::<angular_velocity::radian_per_second>(HOVER + change)
    }))
}

/// 1 km above 45 degrees north and 10 degrees east.
fn place() -> Result<Geodetic, NavError> {
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    Geodetic::new(below, Length::new::<length::meter>(1_000.0))
}

fn microteslas(number: f64) -> MagneticFluxDensity {
    MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(number)
}

fn world() -> Result<Simulator<Multirotor, 4>, NavError> {
    let attitude = place()?.ned_to_ecef() * Rot::level_north();
    let hovering = BodyState {
        position: place()?.to_ecef(),
        velocity: Vec3::zeros(),
        attitude,
        rate: attitude.inverse() * earth_rate(),
    };
    let gusts = GustConditions {
        mean: Vec3::north_east_down::<velocity::meter_per_second>(3.0, -4.0, 0.0),
        speed_at_20_feet: Velocity::new::<velocity::knot>(15.0),
        height_above_ground: Length::new::<length::meter>(100.0),
        airspeed: Velocity::new::<velocity::meter_per_second>(5.0),
    };
    let environment = Environment {
        earth: Earth::wgs84(),
        wind: Wind::Gusts(Gusts::new(gusts, Seed::single(1))?),
        magnetic_field: Vec3::north_east_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0),
    };
    let hover = AngularVelocity::new::<angular_velocity::radian_per_second>(HOVER);
    let turning = Vector4::repeat(HOVER);
    let dynamics = FlightDynamics::new(Multirotor::x500()?, environment, hovering, turning, Micros(0));
    let sensors = SensorSuite::new(sensor_errors(), Seed::single(1))?;
    Simulator::new(dynamics, sensors, [hover; 4], SimulatorConfig::default())
}

fn sensor_errors() -> SensorErrors {
    let meters = Length::new::<length::meter>;
    let pascals = Pressure::new::<pressure::pascal>;
    let speed = Velocity::new::<velocity::meter_per_second>;
    SensorErrors {
        gnss: Some(GnssErrors {
            position_ned: [1.5, 1.5, 3.0].map(meters),
            velocity_ned: [0.1, 0.1, 0.2].map(speed),
            interval: Micros(200_000),
            first_at: Micros(100_000),
            lever_arm: Vec3::zeros(),
        }),
        baro: Some(BaroErrors {
            noise: pascals(2.0),
            bias: pascals(100.0),
            bias_time_constant: Time::new::<time::hour>(1.0),
            limit: pascals(125_000.0),
            interval: Micros(40_000),
            first_at: Micros(1_000),
            delay: Micros(0),
        }),
        mag: Some(MagErrors {
            noise: microteslas(0.5),
            bias: microteslas(1.0),
            bias_time_constant: Time::new::<time::hour>(1.0),
            limit: microteslas(4_900.0),
            interval: Micros(100_000),
            first_at: Micros(3_000),
            delay: Micros(0),
        }),
        ..SensorErrors::new(ImuErrors::bmi088())
    }
}

/// A start that is a little beside the truth.
fn start(world: &Simulator<Multirotor, 4>) -> Result<StartState, NavError> {
    let truth = world.state();
    let axes = place()?.ned_to_ecef();
    Ok(StartState {
        time: world.time(),
        position: truth.position + axes * Vec3::north_east_down::<length::meter>(1.0, -1.0, 1.0),
        velocity: truth.velocity,
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(2.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.2),
            tilt: Angle::new::<angle::degree>(1.0),
            heading: Angle::new::<angle::degree>(2.0),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: Length::new::<length::meter>(10.0),
            mag_bias: microteslas(1.0),
        },
    })
}

fn config() -> InsConfig {
    let imu = ImuErrors::bmi088();
    InsConfig {
        magnetic_field: Some(Vec3::north_east_down::<magnetic_flux_density::microtesla>(
            21.0, 1.5, 43.0,
        )),
        ..InsConfig::new(InsNoise {
            accel: imu.accel_noise,
            gyro: imu.gyro_noise,
            accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
            gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
            baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
            mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.1),
        })
    }
}
