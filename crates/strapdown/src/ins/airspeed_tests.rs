//! How an [`Ins`] deals with the samples of an airspeed sensor.

use std::vec::Vec;

use estimate::covariance::Dense;
use estimate::gaussian::{Ekf, Ukf};
use uom::si::f64::{Angle, Length, MagneticFluxDensity, Pressure, Velocity};
use uom::si::{angle, length, magnetic_flux_density, pressure, velocity};

use super::tests::{Unreliable, both, config, event, gnss, handle_all, imu, rest, start, summary, try_handle};
use super::{Ins, InsConfig};
use crate::{
    AirspeedSample, Body, Geodetic, ImuIncrement, InsFilter, MeasurementKind, Micros, NavError, NavState21, Ned,
    Outcome, RollPitchHeading, Rot, SensorEvent, SensorSample, StartState, Vec3, WindWalk, standard_atmosphere,
};

const AIRSPEED: MeasurementKind = MeasurementKind::Airspeed;
const SIDESLIP: MeasurementKind = MeasurementKind::Sideslip;

type AirspeedIns<F> = Ins<F, f64, 6, 21>;

fn meters_per_second(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

fn level() -> RollPitchHeading {
    RollPitchHeading {
        heading: Angle::new::<angle::radian>(0.8),
        ..RollPitchHeading::default()
    }
}

/// A vehicle that flies ahead with 20 m/s over the ground, in level flight and in the direction of its nose. It may have
/// neither a barometer nor a magnetometer, but an unscented filter needs their deviations.
fn flying() -> StartState {
    let mut flying = start();
    let to_ecef = Geodetic::from_ecef(&flying.position).unwrap().ned_to_ecef();
    flying.attitude = to_ecef * Rot::<Body, Ned>::from_roll_pitch_heading(level());
    flying.velocity = flying.attitude * Vec3::forward_right_down::<velocity::meter_per_second>(20.0, 0.0, 0.0);
    flying.sigmas.baro_bias = Length::new::<length::meter>(1.0);
    flying.sigmas.mag_bias = MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0);
    flying
}

fn ekf_with(config: InsConfig) -> AirspeedIns<Ekf<NavState21<f64>>> {
    let covariance = Dense::new(flying().covariance().unwrap()).unwrap();
    Ins::new(Ekf::new(flying().mean(), covariance).unwrap(), flying().time, config).unwrap()
}

fn on_wings() -> InsConfig {
    InsConfig {
        sideslip: Some(Angle::new::<angle::degree>(5.0)),
        ..config()
    }
}

/// What the sensor reads at the start with this airspeed, with the noise that is 0.5 m/s at 20 m/s.
fn airspeed(meters_per_second: f64) -> SensorSample {
    let density = standard_atmosphere(Length::new::<length::meter>(100.0))
        .unwrap()
        .density
        .value;
    SensorSample::Airspeed(AirspeedSample {
        dynamic_pressure: Pressure::new::<pressure::pascal>(0.5 * density * meters_per_second.powi(2)),
        sigma: Pressure::new::<pressure::pascal>(density * 20.0 * 0.5),
    })
}

fn flown(at: u64, meters_per_second: f64) -> SensorEvent {
    event(at, airspeed(meters_per_second))
}

/// The wind along the nose and to the right, in m/s, and whether the filter still has the start's velocity to 0.5 m/s.
fn wind_seen_from_the_vehicle<F: InsFilter<f64, 6, 21>>(ins: &AirspeedIns<F>) -> [f64; 2] {
    let state = ins.state();
    let to_ecef = Geodetic::from_ecef(&state.position).unwrap().ned_to_ecef();
    let wind = state.attitude.inverse() * (to_ecef * state.wind().unwrap());
    let over_ground = (state.velocity - flying().velocity).norm();
    assert!(over_ground < meters_per_second(0.5), "{over_ground:?}");
    [wind.si().x, wind.si().y]
}

#[test]
fn it_needs_states_for_the_wind() {
    let mut ins = Unreliable::ins(&[]);
    handle_all(&mut ins, &[imu(10_000)]);
    let before = (ins.state(), ins.covariance());
    let broken = SensorSample::Airspeed(AirspeedSample {
        dynamic_pressure: Pressure::new::<pressure::pascal>(f64::NAN),
        sigma: Pressure::new::<pressure::pascal>(1.0),
    });
    for sample in [airspeed(20.0), broken] {
        for at in [4_000, 10_000, 17_000] {
            let reports = handle_all(&mut ins, &[event(at, sample)]);
            assert_eq!(summary(&reports), [(at, AIRSPEED, Outcome::Unused)]);
            assert_eq!((reports[0].nis, reports[0].degrees_of_freedom), (None, 1));
            assert_eq!((ins.state(), ins.covariance()), before);
        }
    }
}

/// The wind that `ins` finds from this many samples, 10 ms apart, of a vehicle that flies against 5 m/s.
fn wind_after<F: InsFilter<f64, 6, 21>>(mut ins: AirspeedIns<F>, samples: usize) -> [f64; 2] {
    for at in (10_000..).step_by(10_000).take(samples) {
        let level = Rot::<Body, Ned>::from_roll_pitch_heading(level()).inverse();
        let steady = ImuIncrement {
            velocity: level * Vec3::north_east_down::<velocity::meter_per_second>(0.0, 0.0, -9.806 * 0.01),
            ..rest(Micros(10_000))
        };
        let reports = handle_all(&mut ins, &[event(at, SensorSample::Imu(steady)), flown(at, 25.0)]);
        let accepted = [AIRSPEED, SIDESLIP].map(|kind| (at, kind, Outcome::Accepted));
        assert_eq!(summary(&reports), accepted);
    }
    wind_seen_from_the_vehicle(&ins)
}

#[test]
fn it_shows_the_wind_while_the_velocity_is_known() {
    let ukf = || {
        let covariance = Dense::new(flying().covariance().unwrap()).unwrap();
        Ins::new(
            Ukf::new(flying().mean(), covariance).unwrap(),
            flying().time,
            on_wings(),
        )
        .unwrap()
    };
    let is_right = |[along, across]: [f64; 2]| (along + 5.0).abs() < 0.1 && across.abs() < 0.1;
    assert!(is_right(wind_after(ekf_with(on_wings()), 1)));
    // It also tries winds that are faster than the vehicle, so it takes some more.
    assert!(!is_right(wind_after(ukf(), 1)) && is_right(wind_after(ukf(), 5)));
}

#[test]
fn the_sideslip_is_only_used_if_the_vehicle_flies_on_its_wings() {
    let across_deviation = |config, expected: &[MeasurementKind]| {
        let mut ins = ekf_with(config);
        let reports = handle_all(&mut ins, &[imu(10_000), flown(10_000, 25.0)]);
        assert!(reports.iter().map(|report| &report.kind).eq(expected));
        // Of the wind across the nose, which points to 0.8 rad.
        let covariance = ins.covariance();
        let (sin, cos) = 0.8_f64.sin_cos();
        let across = [-sin, cos];
        let variance = |row: usize, column: usize| across[row] * covariance[(19 + row, 19 + column)] * across[column];
        (variance(0, 0) + variance(0, 1) + variance(1, 0) + variance(1, 1)).sqrt()
    };
    assert!(across_deviation(config(), &[AIRSPEED]) > 9.0);
    assert!(across_deviation(on_wings(), &[AIRSPEED, SIDESLIP]) < 3.0);
}

#[test]
fn a_sample_is_fused_at_its_own_time() {
    let mut ins = ekf_with(on_wings());
    // The sample waits for the motion up to its time, and the fix after it.
    assert_eq!(
        handle_all(&mut ins, &[imu(10_000), flown(14_000, 21.0), gnss(16_000)]),
        []
    );
    let reports = handle_all(&mut ins, &[imu(20_000)]);
    assert_eq!(reports[0].measured_at.0, 14_000);
    let kinds: Vec<_> = reports.iter().map(|report| report.kind).collect();
    let [position, velocity] = [MeasurementKind::GnssPosition, MeasurementKind::GnssVelocity];
    assert_eq!(kinds, [AIRSPEED, SIDESLIP, position, velocity]);
    // One that is from before the filter's time comes too late.
    let late = handle_all(&mut ins, &[flown(9_000, 21.0)]);
    assert_eq!(
        summary(&late),
        [AIRSPEED, SIDESLIP].map(|kind| (9_000, kind, Outcome::Unused))
    );
}

#[test]
fn a_low_airspeed_is_unused() {
    let at_least = |least| InsConfig {
        least_airspeed: meters_per_second(least),
        ..on_wings()
    };
    let outcomes = |least, speed| {
        let mut ins = ekf_with(at_least(least));
        handle_all(&mut ins, &[imu(10_000)]);
        let before = ins.state();
        let reports = handle_all(&mut ins, &[flown(10_000, speed)]);
        assert!(reports.iter().map(|report| report.kind).eq([AIRSPEED, SIDESLIP]));
        let is_unused = reports.iter().all(|report| report.outcome == Outcome::Unused);
        assert_eq!(ins.state() == before, is_unused);
        is_unused
    };
    assert_eq!(InsConfig::new(config().noise).least_airspeed, meters_per_second(8.0));
    assert!(outcomes(8.0, 7.9) && !outcomes(8.0, 8.1));
    assert!(outcomes(18.0, 17.9) && !outcomes(18.0, 18.1));
    // On the ground, noise can make the pressure negative.
    let mut ins = ekf_with(on_wings());
    let negative = SensorSample::Airspeed(AirspeedSample {
        dynamic_pressure: Pressure::new::<pressure::pascal>(-2.0),
        sigma: Pressure::new::<pressure::pascal>(3.0),
    });
    let reports = handle_all(&mut ins, &[imu(10_000), event(10_000, negative)]);
    assert!(reports.iter().all(|report| report.outcome == Outcome::Unused));
}

/// The wind is taken to be zero at the start, so a vehicle that hardly moves in a strong one contradicts its sensor.
#[test]
fn a_vehicle_that_stands_in_an_unknown_wind_makes_no_use_of_its_airspeed() {
    let outcomes = |over_ground: f64| {
        let mut state = flying();
        state.velocity = state.velocity * (over_ground / 20.0);
        let covariance = Dense::new(state.covariance().unwrap()).unwrap();
        let ekf = Ekf::new(state.mean(), covariance).unwrap();
        let mut ins: AirspeedIns<_> = Ins::new(ekf, state.time, on_wings()).unwrap();
        let reports = handle_all(&mut ins, &[flown(state.time.0, 12.0)]);
        reports.iter().map(|report| report.outcome).collect::<Vec<_>>()
    };
    for over_ground in [0.0, 1e-9, 0.9] {
        assert_eq!(outcomes(over_ground), [Outcome::Unused; 2], "{over_ground}");
    }
    assert_eq!(outcomes(1.1), [Outcome::Accepted; 2]);
}

#[test]
fn an_airspeed_that_cannot_be_is_rejected_and_nothing_else_is() {
    let mut ins = ekf_with(on_wings());
    // So that the wind is known.
    let first: Vec<_> = (1..=20)
        .flat_map(|step| [imu(step * 10_000), flown(step * 10_000, 20.0)])
        .collect();
    assert!(
        handle_all(&mut ins, &first)
            .iter()
            .all(|report| report.outcome == Outcome::Accepted)
    );
    let reports = handle_all(&mut ins, &[imu(210_000), flown(210_000, 45.0)]);
    let expected = [(AIRSPEED, Outcome::Rejected), (SIDESLIP, Outcome::Accepted)];
    assert_eq!(
        summary(&reports),
        expected.map(|(kind, outcome)| (210_000, kind, outcome))
    );
}

#[test]
fn a_bad_sample_is_refused() {
    let sample = |pressure, sigma| {
        SensorSample::Airspeed(AirspeedSample {
            dynamic_pressure: Pressure::new::<pressure::pascal>(pressure),
            sigma: Pressure::new::<pressure::pascal>(sigma),
        })
    };
    let (pressure, sigma) = ("dynamic pressure", "airspeed sensor sigma");
    let cases = [
        (sample(f64::NAN, 1.0), NavError::NonFinite { what: pressure }),
        (sample(240.0, f64::INFINITY), NavError::NonFinite { what: sigma }),
        (sample(240.0, 0.0), NavError::Invalid { what: sigma }),
    ];
    for (sample, error) in cases {
        let mut ins = ekf_with(on_wings());
        handle_all(&mut ins, &[imu(10_000)]);
        let before = ins.state();
        assert_eq!(try_handle(&mut ins, &event(10_000, sample)), (Vec::new(), Err(error)));
        assert_eq!(ins.state(), before);
    }
}

#[test]
fn settings_that_cannot_be_used_are_refused() {
    let refusal = |config| {
        let covariance = Dense::new(flying().covariance().unwrap()).unwrap();
        let ekf = Ekf::<NavState21<f64>>::new(flying().mean(), covariance).unwrap();
        AirspeedIns::new(ekf, flying().time, config).err()
    };
    for number in [0.0, -1.0] {
        let least_airspeed = meters_per_second(number);
        let what = "least airspeed";
        assert_eq!(
            refusal(InsConfig {
                least_airspeed,
                ..config()
            }),
            Some(NavError::Invalid { what })
        );
        let sideslip = Some(Angle::new::<angle::radian>(number));
        let what = "sideslip";
        assert_eq!(
            refusal(InsConfig { sideslip, ..config() }),
            Some(NavError::Invalid { what })
        );
    }
    let mut config = config();
    config.noise.wind = WindWalk::from_si(f64::NAN);
    assert_eq!(refusal(config), Some(NavError::NonFinite { what: "wind walk" }));
}

#[test]
fn fixes_are_as_before_without_an_airspeed_sensor() {
    let mut ins = ekf_with(on_wings());
    let reports = handle_all(&mut ins, &[imu(10_000), gnss(10_000)]);
    assert_eq!(reports.len(), both(10_000, Outcome::Accepted).len());
    // Nothing shows the wind, so the filter says that it doesn't know it.
    assert_eq!(ins.state().wind().unwrap(), Vec3::zeros());
    assert!(ins.covariance()[(20, 20)] > 99.9);
}
