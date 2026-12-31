//! The INS and what it navigates by: a vehicle that stands still, with an IMU and a GNSS receiver.

use core::fmt::Write;

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};
use strapdown::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, Body, Covariance, Ecef, Estimator, FixVelocity, Geodetic, GnssFix,
    GyroBiasWalk, GyroNoise, ImuIncrement, Ins, InsConfig, InsNoise, LastingGnssError, LatitudeLongitude, MagBiasWalk,
    Micros, NavError, NavSolution, NavState19, Ned, Rot, SensorEvent, SensorSample, StartBiases, StartSigmas,
    StartState, Vec3, WindWalk, earth_rate, gravity,
};

/// The time from one IMU sample to the next.
const STEP: Micros = Micros(4_000);
/// A GNSS fix comes with every this many steps, and so does a line.
pub(crate) const FIX_EVERY: u32 = 50;
/// How many steps the run takes: 5 s.
pub(crate) const STEPS: u32 = 1_250;

// --8<-- [start:ins]
/// The INS of this crate: an EKF with 19 states, whose error state and covariance are `f32`.
type OwnIns = Ins<Ekf<NavState19<f32>>, f32, 4, 19>;
// --8<-- [end:ins]

/// Why there are no lines.
#[derive(Debug)]
pub(crate) enum Failure {
    /// The navigation failed.
    Navigation(NavError),
    /// The lines could not be written.
    Output,
}

impl core::fmt::Display for Failure {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Navigation(cause) => write!(formatter, "{cause}"),
            Self::Output => formatter.write_str("the lines could not be written"),
        }
    }
}

impl From<NavError> for Failure {
    fn from(cause: NavError) -> Self {
        Self::Navigation(cause)
    }
}

/// Numbers that look random, between -1 and 1, and are the same in every run.
pub(crate) struct Noise(u32);

impl Noise {
    pub(crate) const fn new(seed: u32) -> Self {
        Self(seed)
    }

    pub(crate) fn three(&mut self, size: f64) -> [f64; 3] {
        [(); 3].map(|()| {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (f64::from(self.0) / f64::from(u32::MAX) * 2.0 - 1.0) * size
        })
    }
}

/// Navigates for 5 s and writes a line for each fix.
///
/// # Errors
///
/// Returns a [`Failure`] if the navigation fails or `out` can't be written to.
pub(crate) fn run(out: &mut impl Write) -> Result<(), Failure> {
    let place = place()?;
    let start = start(&place);
    let filter =
        Ekf::new(start.mean(), Dense::new(start.covariance()?).map_err(NavError::from)?).map_err(NavError::from)?;
    let mut ins = OwnIns::new(filter, start.time, config())?;
    let mut noise = Noise::new(1);
    for step in 1..=STEPS {
        ins.handle(
            &event(step, SensorSample::Imu(increment(&place, &start.attitude, &mut noise))),
            &mut |_| {},
        )?;
        if step.is_multiple_of(FIX_EVERY) {
            ins.handle(&event(step, SensorSample::Gnss(fix(&place, &mut noise))), &mut |_| {})?;
            line(out, step, &ins.solution()).map_err(|_| Failure::Output)?;
        }
    }
    Ok(())
}

/// What a sensor gives at the end of this step.
pub(crate) fn event(step: u32, sample: SensorSample) -> SensorEvent {
    let time = Micros(u64::from(step) * STEP.0);
    SensorEvent {
        measured_at: time,
        available_at: time,
        sample,
    }
}

// --8<-- [start:line]
/// One line: the step, then a name and the bits of each state, with two spaces between them.
fn line(out: &mut impl Write, step: u32, solution: &NavSolution) -> core::fmt::Result {
    write!(out, "step {step:04}")?;
    let names = [
        "position_x",
        "position_y",
        "position_z",
        "velocity_x",
        "velocity_y",
        "velocity_z",
    ];
    let numbers = solution.position.si().iter().chain(solution.velocity.si());
    for (name, number) in names.iter().zip(numbers) {
        write!(out, "  {name} {:016x}", number.to_bits())?;
    }
    for (name, number) in ["attitude_i", "attitude_j", "attitude_k", "attitude_w"]
        .iter()
        .zip(&solution.attitude.raw().coords)
    {
        write!(out, "  {name} {:016x}", number.to_bits())?;
    }
    writeln!(out)
}
// --8<-- [end:line]

/// 1 km above 45 degrees north and 10 degrees east.
pub(crate) fn place() -> Result<Geodetic, NavError> {
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    Geodetic::new(below, Length::new::<length::meter>(1_000.0))
}

/// Level, with the nose to the north, and a little beside the truth.
pub(crate) fn start(place: &Geodetic) -> StartState {
    let beside = Vec3::<Ned, _>::north_east_down::<length::meter>(1.0, -1.0, 1.0);
    StartState {
        time: Micros(0),
        position: place.to_ecef() + place.ned_to_ecef() * beside,
        velocity: Vec3::zeros(),
        attitude: place.ned_to_ecef() * Rot::level_north(),
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(2.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.2),
            tilt: Angle::new::<angle::degree>(1.0),
            heading: Angle::new::<angle::degree>(2.0),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: Length::new::<length::meter>(10.0),
            mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
        },
    }
}

/// The noise of a BMI088. Without a magnetic field, the INS takes no heading from a magnetometer.
pub(crate) fn config() -> InsConfig {
    InsConfig {
        lasting_gnss_error: LastingGnssError::NONE,
        ..InsConfig::new(InsNoise {
            accel: AccelNoise::per_root_hertz::<acceleration::standard_gravity>(175e-6),
            gyro: GyroNoise::per_root_hertz::<angular_velocity::degree_per_second>(14e-3),
            accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
            gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
            baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
            mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.1),
            wind: WindWalk::LIGHT_TURBULENCE,
            blocks: strapdown::BlockNoise::DEFAULT,
        })
    }
}

/// The floor holds the vehicle against gravity, and the Earth turns it.
pub(crate) fn increment(place: &Geodetic, attitude: &Rot<Body, Ecef>, noise: &mut Noise) -> ImuIncrement {
    let seconds = STEP.as_seconds();
    let to_body = attitude.inverse();
    let force = to_body * -gravity(&place.to_ecef());
    let rate = to_body * earth_rate();
    let [forward, right, down] = noise.three(2e-3);
    let [roll, pitch, turn] = noise.three(2e-5);
    ImuIncrement {
        angle: Vec3::from_si(rate.si() * seconds)
            + Vec3::<Body, _>::forward_right_down::<angle::radian>(roll, pitch, turn),
        velocity: Vec3::from_si(force.si() * seconds)
            + Vec3::<Body, _>::forward_right_down::<velocity::meter_per_second>(forward, right, down),
        interval: STEP,
    }
}

/// A fix that is off by up to 1.5 m and 0.1 m/s along each axis.
fn fix(place: &Geodetic, noise: &mut Noise) -> GnssFix {
    let axes = place.ned_to_ecef();
    let [north, east, down] = noise.three(1.5);
    let beside = Vec3::<Ned, _>::north_east_down::<length::meter>(north, east, down);
    let [north, east, down] = noise.three(0.1);
    let moving = Vec3::<Ned, _>::north_east_down::<velocity::meter_per_second>(north, east, down);
    GnssFix {
        position: place.to_ecef() + axes * beside,
        position_covariance: Covariance::from_standard_deviations::<length::meter>([1.5; 3]),
        has_height: true,
        velocity: FixVelocity::Full {
            velocity: axes * moving,
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
        },
    }
}
