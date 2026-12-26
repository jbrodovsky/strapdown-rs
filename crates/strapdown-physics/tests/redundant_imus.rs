//! Three IMUs, one INS for each, and a failure of the first IMU: the choice has to leave it before the solution suffers.

#![cfg(test)]

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, Estimator, Geodetic, GyroBiasWalk, ImuId, ImuIncrement, ImuTrouble, Ins, InsConfig,
    InsNoise, LastingGnssError, LatitudeLongitude, MagBiasWalk, Micros, NavState15, RedundancyConfig, RedundantIns,
    SensorEvent, SensorSample, SensorSource, SpareImuSample, StartBiases, StartSigmas, StartState, Vec3, WindWalk,
};
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Weave};

type Nav = Ins<Ekf<NavState15<f64>>, f64, 0, 15>;

const IMU_INTERVAL: Micros = Micros(10_000);
const FAILS_AT: Micros = Micros(60_000_000);
const DURATION: Micros = Micros(100_000_000);
const RUNS: u64 = 4;

/// What the first IMU sends at this many seconds after its failure, instead of a sample.
type Failure = fn(f64, ImuIncrement) -> Option<ImuIncrement>;

/// `sample` with a turn rate, in rad/s, and a specific force, in m/s^2, that aren't there.
fn off(sample: ImuIncrement, rate: f64, force: f64) -> ImuIncrement {
    let axis = Vector3::new(0.48, 0.6, 0.64) * sample.interval.as_seconds();
    ImuIncrement {
        angle: sample.angle + Vec3::from_si(axis * rate),
        velocity: sample.velocity + Vec3::from_si(axis * force),
        ..sample
    }
}

fn sigmas() -> StartSigmas {
    StartSigmas {
        position: Length::new::<length::meter>(1.0),
        velocity: Velocity::new::<velocity::meter_per_second>(0.1),
        tilt: Angle::new::<angle::degree>(0.5),
        heading: Angle::new::<angle::degree>(1.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        baro_bias: Length::default(),
        mag_bias: MagneticFluxDensity::default(),
    }
}

fn imu_errors() -> ImuErrors {
    ImuErrors {
        accel_turn_on: sigmas().accel_bias,
        gyro_turn_on: sigmas().gyro_bias,
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        ..ImuErrors::bmi088().with_vibration(5.0)
    }
}

/// The sensors of a weave. Only one IMU of a vehicle comes with a GNSS receiver.
fn sensors(seed: u64, has_gnss: bool) -> SimulatedSensors<Weave> {
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    let place = Geodetic::new(below, Length::new::<length::meter>(100.0)).unwrap();
    let motion = PrescribedMotion::new(place, Weave::default());
    let gnss = has_gnss.then(|| GnssErrors {
        sky: None,
        position_ned: [1.0; 3].map(Length::new::<length::meter>),
        velocity_ned: [0.1; 3].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(200_000),
        first_at: Micros(200_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    });
    SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, gnss, DURATION, Seed::single(seed)).unwrap()
}

fn ins(truth: &NavState15<f64>) -> Nav {
    let imu = imu_errors();
    let config = InsConfig {
        lasting_gnss_error: LastingGnssError::NONE,
        ..InsConfig::new(InsNoise {
            accel: imu.accel_noise,
            gyro: imu.gyro_noise,
            accel_bias: imu.accel_bias_walk,
            gyro_bias: imu.gyro_bias_walk,
            baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(0.0),
            mag_bias: MagBiasWalk::per_root_hour::<strapdown::uom::si::magnetic_flux_density::microtesla>(0.0),
            wind: WindWalk::LIGHT_TURBULENCE,
        })
    };
    let start = StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: sigmas(),
    };
    let filter = Ekf::new(start.mean(), Dense::new(start.covariance().unwrap()).unwrap()).unwrap();
    Ins::new(filter, start.time, config).unwrap()
}

/// What a flight showed after the failure.
#[derive(Clone, Copy, Debug, Default)]
struct Outcome {
    switches: u32,
    /// How long after the failure another INS took over, in seconds.
    found_after: f64,
    /// In metres.
    worst_error: f64,
    /// In degrees.
    worst_turn: f64,
    trouble: Option<ImuTrouble>,
}

/// No two IMUs of all the runs have the same noise.
const fn imu_seed(run: u64, imu: u64) -> u64 {
    run.saturating_mul(10).saturating_add(imu)
}

/// Flies with an IMU that fails and `SPARES` that don't.
fn fly<const SPARES: usize>(seed: u64, failure: Failure) -> Outcome {
    let mut first = sensors(imu_seed(seed, 0), true);
    let mut spares: [_; SPARES] =
        core::array::from_fn(|index| sensors(imu_seed(seed, (index as u64).saturating_add(1)), false));
    let one = ins(&first.truth());
    let mut all = RedundantIns::new(
        one.clone(),
        [(); SPARES].map(|()| one.clone()),
        RedundancyConfig::default(),
    )
    .unwrap();
    let mut outcome = Outcome::default();
    while let Some(event) = first.next().unwrap() {
        let mut give = |sample| all.handle(&SensorEvent { sample, ..event }, &mut |_| {}).unwrap();
        let SensorSample::Imu(sample) = event.sample else {
            give(event.sample);
            continue;
        };
        let since = event.measured_at.since(FAILS_AT).map(Micros::as_seconds);
        if let Some(changed) = since.map_or(Some(sample), |since| failure(since, sample)) {
            give(SensorSample::Imu(changed));
        }
        for (number, spare) in (1..).zip(&mut spares) {
            let SensorSample::Imu(increment) = spare.next().unwrap().unwrap().sample else {
                panic!("a spare IMU has no receiver");
            };
            let imu = ImuId(number);
            give(SensorSample::SpareImu(SpareImuSample { imu, increment }));
        }
        all.advance(event.measured_at).unwrap();
        let (truth, solution) = (first.truth(), all.solution());
        assert_eq!(solution.time, event.measured_at);
        if let Some(since) = since {
            if all.switches() == 0 {
                outcome.found_after = since;
            }
            let turn = solution.attitude.raw() * truth.attitude.raw().inverse();
            outcome.worst_error = outcome
                .worst_error
                .max((solution.position - truth.position).si().norm());
            outcome.worst_turn = outcome.worst_turn.max(turn.angle().to_degrees());
        }
    }
    outcome.switches = all.switches();
    outcome.trouble = all.trouble(ImuId::FIRST);
    outcome
}

/// Checks that the failure is found within `seconds`, each time, and that the solution stays good.
fn assert_found<const SPARES: usize>(failure: Failure, seconds: f64, turn: f64) {
    for seed in 1..=RUNS {
        let outcome = fly::<SPARES>(seed, failure);
        assert_eq!(outcome.switches, 1, "seed {seed}: {outcome:?}");
        assert!(outcome.found_after <= seconds, "seed {seed}: {outcome:?}");
        assert!(outcome.worst_error < 4.0, "seed {seed}: {outcome:?}");
        assert!(outcome.worst_turn < turn, "seed {seed}: {outcome:?}");
    }
}

#[test]
fn without_a_failure_the_first_stays() {
    for seed in 1..=RUNS {
        let outcome = fly::<2>(seed, |_, sample| Some(sample));
        assert_eq!((outcome.switches, outcome.trouble), (0, None));
    }
}

#[test]
fn an_imu_that_stops_is_left() {
    assert_found::<2>(|_, _| None, 0.05, 2.0);
}

#[test]
fn a_gyroscope_that_jumps_is_left() {
    assert_found::<2>(|_, sample| Some(off(sample, 1.0, 0.0)), 0.2, 5.0);
}

#[test]
fn an_accelerometer_that_jumps_is_left() {
    assert_found::<2>(|_, sample| Some(off(sample, 0.0, 3.0)), 0.5, 2.0);
}

#[test]
fn a_gyroscope_that_drifts_is_left() {
    assert_found::<2>(|since, sample| Some(off(sample, 0.01 * since, 0.0)), 12.0, 10.0);
}

#[test]
fn an_accelerometer_that_drifts_is_left() {
    assert_found::<2>(|since, sample| Some(off(sample, 0.0, 0.1 * since)), 12.0, 4.0);
}

#[test]
fn two_imus_are_enough_to_leave_one_that_jumps() {
    assert_found::<1>(|_, sample| Some(off(sample, 0.2, 0.0)), 3.0, 25.0);
}
