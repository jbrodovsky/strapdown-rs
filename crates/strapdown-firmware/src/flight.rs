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
    AccelBiasWalk, AngularRate, BaroBiasWalk, Body, Estimator, Geodetic, GyroBiasWalk, Ins, InsConfig, InsFilter,
    InsNoise, LastingGnssError, LatitudeLongitude, MagBiasWalk, MeasurementKind, MeasurementReport, Micros, NavError,
    NavSolution, NavState19, Outcome, Plant, Rot, SensorEvent, SensorSource, StartBiases, StartSigmas, StartState,
    Vec3, WindWalk, earth_rate,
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

/// What both filters have to fuse for the flight to be a test of it.
const KINDS: [MeasurementKind; 4] = [
    MeasurementKind::GnssPosition,
    MeasurementKind::GnssVelocity,
    MeasurementKind::BaroHeight,
    MeasurementKind::MagHeading,
];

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

/// An INS with a checksum of its solutions, and how many measurements of each of the [`KINDS`] it has fused.
struct Navigator<F> {
    ins: Ins<F, f64, 4, 19>,
    bits: Bits,
    fused: [u32; 4],
}

impl<F: InsFilter<f64, 4, 19>> Navigator<F> {
    fn new(filter: F, start: Micros) -> Result<Self, NavError> {
        Ok(Self {
            ins: Ins::new(filter, start, config())?,
            bits: Bits::new(),
            fused: [0; 4],
        })
    }

    fn handle(&mut self, event: &SensorEvent) -> Result<(), NavError> {
        let fused = &mut self.fused;
        self.ins.handle(event, &mut |report| count(fused, &report))?;
        self.bits.add_solution(&self.ins.solution());
        Ok(())
    }

    /// Without this, a sensor that is no longer fused would go unnoticed.
    fn check_that_all_were_fused(&self) -> Result<(), NavError> {
        if self.fused.contains(&0) {
            return Err(NavError::Invalid {
                what: "sensors: the filter fused nothing of one of them",
            });
        }
        Ok(())
    }
}

fn count(fused: &mut [u32; 4], report: &MeasurementReport) {
    for (kind, number) in KINDS.iter().zip(fused) {
        if report.kind == *kind && report.outcome == Outcome::Accepted {
            *number = number.saturating_add(1);
        }
    }
}

/// Flies, and writes a line for every second: checksums of all true states and all solutions so far, and the bits of the
/// height in the solution of the EKF. The last line says how many measurements of each of the [`KINDS`] were fused.
///
/// The solution of the EKF also steers the vehicle, so a bit that differs in it changes everything after.
///
/// # Errors
///
/// Returns a [`Failure`] if the simulation or the navigation fails, if a filter fused nothing of one of the [`KINDS`], or
/// if `out` can't be written to.
pub(crate) fn fly(out: &mut impl Write) -> Result<(), Failure> {
    let mut world = world()?;
    let start = start(&world)?;
    let covariance = Dense::new(start.covariance()?).map_err(NavError::from)?;
    let mean = start.mean();
    let ekf: Ekf<NavState19<f64>> = Ekf::new(mean, covariance.clone()).map_err(NavError::from)?;
    let ukf: Ukf<NavState19<f64>> = Ukf::new(mean, covariance).map_err(NavError::from)?;
    let mut ekf = Navigator::new(ekf, start.time)?;
    let mut ukf = Navigator::new(ukf, start.time)?;
    let mut truth_bits = Bits::new();
    navigate(&mut world, &mut ekf, &mut ukf)?;
    for second in 0..SECONDS {
        let end = Micros(second.saturating_add(1).saturating_mul(1_000_000));
        while world.time() < end {
            world.command(&command(&ekf.ins.solution(), &world.state().rate)?)?;
            world.advance(Micros(world.time().0.saturating_add(SAMPLE.0)))?;
            truth_bits.add_state(world.state());
            navigate(&mut world, &mut ekf, &mut ukf)?;
        }
        writeln!(
            out,
            "{:2} s  truth {:016x}  ekf {:016x}  ukf {:016x}  height {:016x}",
            second.saturating_add(1),
            truth_bits.0,
            ekf.bits.0,
            ukf.bits.0,
            Geodetic::from_ecef(&ekf.ins.solution().position)?
                .height()
                .value
                .to_bits(),
        )?;
    }
    writeln!(out, "fused by the EKF {:?}, by the UKF {:?}", ekf.fused, ukf.fused)?;
    ekf.check_that_all_were_fused()?;
    ukf.check_that_all_were_fused()?;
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

/// Gives both filters all that the sensors have measured.
fn navigate<E, U>(
    world: &mut Simulator<Multirotor, 4>,
    ekf: &mut Navigator<E>,
    ukf: &mut Navigator<U>,
) -> Result<(), NavError>
where
    E: InsFilter<f64, 4, 19>,
    U: InsFilter<f64, 4, 19>,
{
    while let Some(event) = world.next()? {
        ekf.handle(&event)?;
        ukf.handle(&event)?;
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
            sky: None,
            position_ned: [1.5, 1.5, 3.0].map(meters),
            velocity_ned: [0.1, 0.1, 0.2].map(speed),
            interval: Micros(200_000),
            first_at: Micros(100_000),
            lever_arm: Vec3::zeros(),
            lasting: None,
            gaps: None,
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
        lasting_gnss_error: LastingGnssError::NONE,
        ..InsConfig::new(InsNoise {
            accel: imu.accel_noise,
            gyro: imu.gyro_noise,
            accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
            gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
            baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
            mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.1),
            wind: WindWalk::LIGHT_TURBULENCE,
            blocks: strapdown::BlockNoise::DEFAULT,
        })
    }
}
