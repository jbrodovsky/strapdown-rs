use std::vec::Vec;

use nalgebra::{UnitQuaternion, Vector3};
use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};

use super::super::Aligner;
use super::{Mount, TransferAlignment};
use crate::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, BiasSigmas, BlockNoise, Covariance, Geodetic, GyroBiasWalk, GyroNoise,
    ImuIncrement, InsConfig, InsNoise, LatitudeLongitude, MagBiasWalk, Micros, Missing, NavError, NavSolution,
    PositionOrigin, Rot, SensorEvent, SensorProblem, SensorSample, SourceId, StartState, Vec3, WindWalk, earth_rate,
    gravity,
};

const STEP: Micros = Micros(10_000);

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn place() -> Geodetic {
    let below = LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    };
    Geodetic::new(below, Length::new::<length::meter>(1_000.0)).unwrap()
}

/// How a vehicle sits that points to the right and leans a little.
fn mount() -> Mount {
    Mount {
        attitude: Rot::from_raw(UnitQuaternion::from_euler_angles(0.1, -0.2, 1.5)),
        position: Vec3::forward_right_down::<length::meter>(0.5, -3.0, 0.8),
        sigma: degrees(2.0),
        flutter: Velocity::default(),
    }
}

fn biases() -> BiasSigmas {
    BiasSigmas {
        accel: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        baro: Length::new::<length::meter>(100.0),
        mag: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
    }
}

fn ins() -> InsConfig {
    InsConfig::new(InsNoise {
        accel: AccelNoise::from_si(1e-2),
        gyro: GyroNoise::from_si(1e-3),
        accel_bias: AccelBiasWalk::from_si(1e-4),
        gyro_bias: GyroBiasWalk::from_si(1e-5),
        baro_bias: BaroBiasWalk::from_si(0.1),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::LIGHT_TURBULENCE,
        blocks: BlockNoise::DEFAULT,
    })
}

fn alignment() -> TransferAlignment {
    TransferAlignment::new(ins(), biases(), mount()).unwrap()
}

/// A carrier at rest, which points north.
fn carrier(time: Micros) -> NavSolution {
    NavSolution {
        time,
        position: place().to_ecef(),
        velocity: Vec3::zeros(),
        attitude: place().ned_to_ecef() * Rot::level_north(),
        accel_bias: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0; 3]),
        velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.05; 3]),
        attitude_covariance: Covariance::from_standard_deviations::<angle::degree>([0.1, 0.1, 0.5]),
    }
}

/// What the IMU of the vehicle measures on it, if it sits like this.
fn imu(end: Micros, mount: &Mount) -> SensorEvent {
    let to_body = (carrier(end).attitude * mount.attitude).inverse();
    let seconds = STEP.as_seconds();
    SensorEvent {
        measured_at: end,
        available_at: end,
        sample: SensorSample::Imu(ImuIncrement {
            angle: Vec3::from_si(to_body.raw() * earth_rate().si() * seconds),
            velocity: Vec3::from_si(to_body.raw() * -gravity(&place().to_ecef()).si() * seconds),
            interval: STEP,
        }),
    }
}

/// The start after so many steps of the IMU, with a solution of the carrier every second.
fn after(alignment: &mut TransferAlignment, steps: u64, sits: &Mount) -> Result<StartState, Vec<Missing>> {
    let mut now = Micros(0);
    for step in 1..=steps {
        now = Micros(step.saturating_mul(STEP.0));
        alignment.handle(&imu(now, sits)).unwrap();
        if step % 100 == 2 {
            alignment.take_carrier(&carrier(now)).unwrap();
        }
    }
    alignment.start(now).map_err(|missing| missing.reasons().collect())
}

/// At once, and still the same after a while.
#[test]
fn the_vehicle_lies_as_the_mount_says() {
    for steps in [2, 1_000] {
        let start = after(&mut alignment(), steps, &mount()).unwrap();
        let truth = carrier(Micros(0)).attitude * mount().attitude;
        assert!(start.attitude.raw().angle_to(truth.raw()) < 1e-3);
        assert!(start.velocity.si().norm() < 1e-2);
        let position = place().to_ecef() + carrier(Micros(0)).attitude * mount().position;
        assert!((start.position - position).si().norm() < 0.01);
        let sigma = start.sigmas.heading.get::<angle::degree>();
        assert!((sigma - 2.0_f64.hypot(0.5)).abs() < 0.05, "{sigma}");
        // What the carrier has wrong isn't averaged away.
        assert!(start.sigmas.velocity.value >= 0.05);
    }
}

/// Gravity shows how the vehicle leans, without the carrier doing anything.
#[test]
fn a_mount_that_leans_is_found_at_rest() {
    let turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.03, -0.02, 0.0));
    let sits = Mount {
        attitude: Rot::from_raw(turn * mount().attitude.raw()),
        ..mount()
    };
    let start = after(&mut alignment(), 1_000, &sits).unwrap();
    let truth = carrier(Micros(0)).attitude * sits.attitude;
    let off = start.attitude.raw().angle_to(truth.raw());
    assert!(off < 2e-3, "{off}");
    assert!(start.sigmas.tilt < degrees(0.4));
}

/// 20 degrees, of which nobody said anything.
#[test]
fn a_vehicle_that_sits_otherwise_gets_no_start_for_long() {
    let turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.35, 0.0, 0.0));
    let sits = Mount {
        attitude: Rot::from_raw(turn * mount().attitude.raw()),
        ..mount()
    };
    let missing = after(&mut alignment(), 300, &sits).unwrap_err();
    assert!(
        matches!(missing[..], [Missing::Carrier(SensorProblem::DisagreesOnVelocity(_))]),
        "{missing:?}"
    );
}

#[test]
fn it_says_what_is_missing() {
    let mut alignment = alignment();
    let reasons =
        |alignment: &TransferAlignment, now| -> Vec<Missing> { alignment.start(now).unwrap_err().reasons().collect() };
    assert_eq!(reasons(&alignment, Micros(0)), [Missing::ImuData]);
    alignment.handle(&imu(STEP, &mount())).unwrap();
    assert_eq!(reasons(&alignment, STEP), [Missing::Carrier(SensorProblem::Silent)]);
    assert!(after(&mut self::alignment(), 100, &mount()).is_ok());
    // Where the vehicle is asked for later doesn't matter here.
    let origin = PositionOrigin::Other(SourceId(2));
    alignment.take_positions_from(origin);
    assert_eq!(alignment.position_from(), origin);
    alignment.start_over();
    assert_eq!(reasons(&alignment, STEP), [Missing::ImuData]);
}

#[test]
fn numbers_that_cannot_be_are_refused() {
    let bad_mounts = [
        Mount {
            sigma: degrees(-1.0),
            ..mount()
        },
        Mount {
            flutter: Velocity::new::<velocity::meter_per_second>(f64::NAN),
            ..mount()
        },
        Mount {
            position: Vec3::from_si(Vector3::new(f64::INFINITY, 0.0, 0.0)),
            ..mount()
        },
    ];
    for bad in bad_mounts {
        assert!(TransferAlignment::<8>::new(ins(), biases(), bad).is_err(), "{bad:?}");
    }
    let mut alignment = alignment();
    let lost = NavSolution {
        position: Vec3::zeros(),
        ..carrier(Micros(0))
    };
    assert_eq!(alignment.take_carrier(&lost), Err(NavError::NearEarthCentre));
    let unsure = NavSolution {
        attitude_covariance: Covariance::from_standard_deviations::<angle::degree>([f64::NAN; 3]),
        ..carrier(Micros(0))
    };
    assert!(matches!(
        alignment.take_carrier(&unsure),
        Err(NavError::NonFinite { .. })
    ));
}

#[test]
fn unused_carrier_solution_does_not_change_uncertainty() {
    let mut alignment = alignment();
    let start = after(&mut alignment, 2, &mount()).unwrap();
    let mut unused = carrier(Micros(20_001));
    unused.velocity_covariance = Covariance::from_standard_deviations::<velocity::meter_per_second>([0.001; 3]);
    alignment.take_carrier(&unused).unwrap();
    assert_eq!(
        start.sigmas.velocity,
        alignment.start(Micros(20_000)).unwrap().sigmas.velocity
    );
}
