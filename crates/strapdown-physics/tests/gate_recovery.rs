//! A gate that must not lose a run for good.
//!
//! The simulated drive has the faults of a phone's recording. The receiver states standard
//! deviations 8 times smaller than its errors and gives a velocity along north and east only, the
//! filter is told an accelerometer 30 times quieter than the one in use, and it starts with a
//! heading that is 143 degrees wrong while it takes it to be right to 3 degrees.
//!
//! The filter is then surer of itself than it should be, and its two gates take turns: while
//! positions are rejected, the variance of the position and its correlations grow, and a velocity
//! that is accepted then throws the position far off. With inflation as its only way back, the
//! filter is lost. Forcing the fifth failure in a row ends that.
//!
//! It is the gate that loses the run: without one, the same filter runs this drive with a worst error
//! of 18 m and a median of 4 m. The default gate, though it keeps the run, is still worse here than
//! none.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Frequency, Length, MagneticFluxDensity, Time, Velocity,
};
use strapdown::uom::si::{acceleration, angle, angular_velocity, frequency, length, time, velocity};
use strapdown::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, Covariance, Estimator, FixVelocity, GateConfig, Geodetic, GnssFix,
    GyroBiasWalk, Ins, InsConfig, InsNoise, LastingGnssError, LatitudeLongitude, MagBiasWalk, Micros, NavState15,
    Outcome, Rot, SensorEvent, SensorSample, SensorSource, StartBiases, StartSigmas, StartState, Vec3, WindWalk,
};
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Weave};

const SEED: u64 = 1;
const DURATION: Micros = Micros(900_000_000);
const IMU_INTERVAL: Micros = Micros(10_000);
/// What the receiver's true standard deviations are divided by in what it states.
const UNDERSTATED: f64 = 8.0;
/// How far the heading at the start is from the true one, in radians.
const HEADING_ERROR: f64 = 2.5;
/// The accelerometer noise that the filter is told, in m/s^2 per root hertz.
const TOLD_ACCEL_NOISE: AccelNoise = AccelNoise::from_si(0.01);
/// The accelerometer noise of the simulated vehicle, in the same units.
const TRUE_ACCEL_NOISE: AccelNoise = AccelNoise::from_si(0.3);
/// An error of the position, in metres, beyond which the filter is lost.
const LOST: f64 = 10_000.0;
/// The largest error allowed at any fix with the default gate, in metres. It is 50 times the
/// receiver's true standard deviation along north, and far short of [`LOST`]. The largest errors
/// come while the filter is still finding its heading.
const WORST: f64 = 200.0;
/// The largest median error allowed with the default gate, in metres: 5 times the receiver's true
/// standard deviation along north.
const MEDIAN: f64 = 20.0;
/// The largest error and the largest median error allowed without a gate, in metres: about twice
/// what they are.
const WORST_WITHOUT_A_GATE: f64 = 40.0;
const MEDIAN_WITHOUT_A_GATE: f64 = 8.0;

/// A calm drive: north at 15 m/s, weaving gently.
fn drive_weave() -> Weave {
    Weave::new(
        Velocity::new::<velocity::meter_per_second>(15.0),
        Acceleration::new::<acceleration::meter_per_second_squared>(2.0),
        Time::new::<time::second>(30.0),
        AngularVelocity::new::<angular_velocity::radian_per_second>(0.05),
        Frequency::new::<frequency::hertz>(0.2),
    )
    .unwrap()
}

fn origin() -> Geodetic {
    Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(45.0),
            longitude: Angle::new::<angle::degree>(10.0),
        },
        Length::new::<length::meter>(100.0),
    )
    .unwrap()
}

fn imu_errors() -> ImuErrors {
    ImuErrors {
        accel_noise: TRUE_ACCEL_NOISE,
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_turn_on: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        ..ImuErrors::bmi088().with_vibration(5.0)
    }
}

fn gnss_errors() -> GnssErrors {
    GnssErrors {
        sky: None,
        position_ned: [4.0, 4.0, 8.0].map(Length::new::<length::meter>),
        velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(1_000_000),
        first_at: Micros(1_004_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    }
}

/// The true state at the start, but for the heading.
fn start(truth: &NavState15<f64>) -> StartState {
    let about_down = origin().ned_to_ecef().raw() * Vector3::new(0.0, 0.0, HEADING_ERROR);
    StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(about_down) * truth.attitude.raw()),
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(2.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.2),
            tilt: Angle::new::<angle::radian>(0.02),
            heading: Angle::new::<angle::radian>(0.05),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: Length::default(),
            mag_bias: MagneticFluxDensity::default(),
        },
    }
}

/// `fix` as a phone would report it: a velocity along north and east, and standard deviations that
/// are [`UNDERSTATED`].
fn as_reported(fix: GnssFix) -> GnssFix {
    let variance_share = 1.0 / (UNDERSTATED * UNDERSTATED);
    let FixVelocity::Full { velocity, covariance } = fix.velocity else {
        panic!("the simulated receiver gives a full velocity");
    };
    let to_ned = Geodetic::from_ecef(&fix.position).unwrap().ned_to_ecef().inverse();
    let velocity = (to_ned * velocity).get::<velocity::meter_per_second>();
    GnssFix {
        position_covariance: Covariance::from_si(fix.position_covariance.si() * variance_share),
        velocity: FixVelocity::Ground {
            north: Velocity::new::<velocity::meter_per_second>(velocity.x),
            east: Velocity::new::<velocity::meter_per_second>(velocity.y),
            // It is along north and east already, so this needs no turning.
            covariance: Covariance::from_si(covariance.si().fixed_view::<2, 2>(0, 0).into_owned() * variance_share),
        },
        ..fix
    }
}

/// The errors of the position after each fix of the drive with `gate`, in metres, and how many
/// measurements were forced. It stops if the filter fails, as a replay would.
fn drive(gate: Option<GateConfig>) -> (Vec<f64>, usize) {
    let motion = PrescribedMotion::new(origin(), drive_weave());
    let gnss = Some(gnss_errors());
    let mut sensors =
        SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, Seed::single(SEED)).unwrap();
    let start = start(&sensors.truth());
    let imu = imu_errors();
    let config = InsConfig {
        gate,
        lasting_gnss_error: LastingGnssError::NONE,
        ..InsConfig::new(InsNoise {
            accel: TOLD_ACCEL_NOISE,
            gyro: imu.gyro_noise,
            accel_bias: imu.accel_bias_walk,
            gyro_bias: imu.gyro_bias_walk,
            baro_bias: BaroBiasWalk::from_si(0.0),
            mag_bias: MagBiasWalk::from_si(0.0),
            wind: WindWalk::LIGHT_TURBULENCE,
            blocks: strapdown::BlockNoise::DEFAULT,
        })
    };
    let covariance = Dense::new(start.covariance().unwrap()).unwrap();
    let filter: Ekf<NavState15<f64>> = Ekf::new(start.mean(), covariance).unwrap().with_covariance_reset(true);
    let mut ins = Ins::new(filter, start.time, config).unwrap();

    let (mut errors, mut forced) = (Vec::new(), 0_usize);
    loop {
        let Ok(next) = sensors.next();
        let Some(mut event) = next else { break };
        if let SensorSample::Gnss(fix) = event.sample {
            event = SensorEvent {
                sample: SensorSample::Gnss(as_reported(fix)),
                ..event
            };
        }
        let handled = ins.handle(&event, &mut |report| {
            forced = forced.saturating_add(usize::from(report.outcome == Outcome::Forced));
        });
        if matches!(event.sample, SensorSample::Gnss(_)) {
            let error = ins.solution().position - sensors.truth().position;
            errors.push(error.norm().get::<length::meter>());
        }
        if handled.is_err() {
            break;
        }
    }
    (errors, forced)
}

fn largest(errors: &[f64]) -> f64 {
    errors.iter().copied().fold(0.0, f64::max)
}

fn median(errors: &[f64]) -> f64 {
    let mut sorted = errors.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

#[test]
fn inflation_alone_can_lose_a_run_and_the_default_gate_does_not() {
    let inflation_alone = GateConfig {
        forced_after: None,
        ..GateConfig::default()
    };
    let (errors, forced) = drive(Some(inflation_alone));
    assert_eq!(forced, 0);
    assert!(largest(&errors) > LOST, "not lost: {} m at worst", largest(&errors));

    let (without, _) = drive(None);
    let (errors, forced) = drive(Some(GateConfig::default()));
    let (worst, typical) = (largest(&errors), median(&errors));
    let (worst_without, typical_without) = (largest(&without), median(&without));
    println!("default: {worst} m at worst, median {typical} m, {forced} forced");
    println!("no gate: {worst_without} m at worst, median {typical_without} m");
    // Both ran to the end: a fix a second from 1.004 s.
    assert_eq!((errors.len(), without.len()), (899, 899));
    assert!(forced > 0);
    assert!(
        worst < WORST && typical < MEDIAN,
        "{worst} m at worst, median {typical} m"
    );
    assert!(
        worst_without < WORST_WITHOUT_A_GATE && typical_without < MEDIAN_WITHOUT_A_GATE,
        "without a gate: {worst_without} m at worst, median {typical_without} m"
    );
    assert!(worst_without < worst && typical_without < typical);
}
