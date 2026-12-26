//! Raw signals: physical signs, seeded bytes, per-epoch fixes and integration with a moving plant.
#![cfg(test)]

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Angle, Frequency, Length, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, frequency, length, time, velocity};
use strapdown::{
    DifferentialDrive, FixVelocity, Geodetic, LatitudeLongitude, Micros, NavError, PlanarPose, Plant, Rot,
    SensorSource, TangentPlane, Vec3, WheelRates,
};
use strapdown_physics::sensors::raw_gnss::{
    GnssEpoch, GnssSignalModel, RawGnss, SignalErrors, SignalFault, SignalFaultEffect, SignalGeometry,
    SignalObservation, SignalOffsets, SimpleSignalModel,
};
use strapdown_physics::{
    BodyState, DifferentialRover, GnssSystems, ImuErrors, RoverConfig, Seed, SensorErrors, SensorSuite, SimulatedPlant,
};

fn meters(value: f64) -> Length {
    Length::new::<length::meter>(value)
}
fn hertz(value: f64) -> Frequency {
    Frequency::new::<frequency::hertz>(value)
}
fn degrees(value: f64) -> Angle {
    Angle::new::<angle::degree>(value)
}
fn start() -> Geodetic {
    Geodetic::new(
        LatitudeLongitude {
            latitude: degrees(45.0),
            longitude: degrees(10.0),
        },
        meters(100.0),
    )
    .unwrap()
}
fn antenna() -> BodyState {
    BodyState {
        position: start().to_ecef(),
        velocity: Vec3::earth_fixed::<velocity::meter_per_second>(5.0, -3.0, 1.0),
        attitude: start().ned_to_ecef() * Rot::level_north(),
        rate: Vec3::zeros(),
    }
}
fn receiver(errors: SignalErrors, seed: u64) -> RawGnss<SimpleSignalModel> {
    RawGnss::new(
        GnssSystems::GpsAndGalileo,
        degrees(10.0),
        Time::new::<time::second>(3600.0),
        SimpleSignalModel::new(errors, Seed::single(seed)).unwrap(),
        Seed::single(seed),
    )
    .unwrap()
}
fn noiseless() -> SignalErrors {
    SignalErrors {
        satellite_clock: meters(0.0),
        satellite_clock_drift: Velocity::default(),
        ionosphere: meters(0.0),
        troposphere: meters(0.0),
        code_noise: meters(0.0),
        doppler_noise: hertz(0.0),
        phase_noise: degrees(0.0),
        ..SignalErrors::default()
    }
}

// Explicit field serialization, never native struct bytes (which contain padding).
fn bytes(epoch: &GnssEpoch) -> Vec<u8> {
    let mut bytes = epoch.time.0.to_le_bytes().to_vec();
    for measurement in epoch.measurements() {
        bytes.extend(measurement.satellite.0.to_le_bytes());
        for number in measurement.position.si().iter().chain(measurement.velocity.si()) {
            bytes.extend(number.to_le_bytes());
        }
        let signal = measurement.signal;
        for number in [
            signal.pseudorange.value,
            signal.doppler.value,
            signal.carrier_phase.value,
            signal.code_sigma.value,
            signal.doppler_sigma.value,
            signal.phase_sigma.value,
            signal.wavelength.value,
        ] {
            bytes.extend(number.to_le_bytes());
        }
    }
    bytes
}

#[test]
fn same_seed_gives_the_same_bytes_and_outages_leave_later_signals_unchanged() {
    let mut one = receiver(SignalErrors::default(), 9);
    let mut two = receiver(SignalErrors::default(), 9);
    let mut other = receiver(SignalErrors::default(), 10);
    let outage = SignalFault {
        start: Micros(1_000_000),
        end: Micros(2_000_000),
        satellite: None,
        effect: SignalFaultEffect::Outage,
    };
    for tick in 0..4 {
        let time = Micros(tick * 1_000_000);
        let first = one.epoch(time, &antenna(), &[]).unwrap();
        let second = two.epoch(time, &antenna(), &[outage]).unwrap();
        let different = other.epoch(time, &antenna(), &[]).unwrap();
        if tick == 1 {
            assert_eq!(second.measurements().count(), 0);
        } else {
            assert_eq!(bytes(&first), bytes(&second));
        }
        assert_ne!(bytes(&first), bytes(&different));
    }
}

#[test]
fn clean_code_has_clock_offset_and_carrier_rate_has_the_opposite_doppler_sign() {
    // No tracking noise, but include persistent clocks and atmosphere in the derivative check.
    let errors = SignalErrors {
        code_noise: meters(0.0),
        doppler_noise: hertz(0.0),
        phase_noise: degrees(0.0),
        ..SignalErrors::default()
    };
    let body = antenna();
    let mut raw = receiver(errors, 1);
    let before = raw
        .epoch(
            Micros(999_000),
            &BodyState {
                position: body.position - body.velocity * Time::new::<time::second>(0.001),
                ..body
            },
            &[],
        )
        .unwrap();
    let middle = raw.epoch(Micros(1_000_000), &body, &[]).unwrap();
    let after = raw
        .epoch(
            Micros(1_001_000),
            &BodyState {
                position: body.position + body.velocity * Time::new::<time::second>(0.001),
                ..body
            },
            &[],
        )
        .unwrap();
    for ((before, middle), after) in before
        .measurements()
        .zip(middle.measurements())
        .zip(after.measurements())
    {
        assert_eq!(before.satellite, after.satellite);
        let phase_rate = (after.signal.carrier_phase - before.signal.carrier_phase).get::<angle::revolution>() / 0.002;
        // Subtraction of ~1e8 cycles limits this finite difference to ~1e-5 Hz.
        assert!((phase_rate + middle.signal.doppler.value).abs() < 1e-3);
    }
    let clean = receiver(noiseless(), 1).epoch(Micros(1_000_000), &body, &[]).unwrap();
    for measurement in clean.measurements() {
        let range = (measurement.position - body.position).norm();
        assert!((measurement.signal.pseudorange.value - range.value - 30_010.0).abs() < 1e-7);
        let direction = (measurement.position.si() - body.position.si()).normalize();
        let rate = direction.dot(&(measurement.velocity.si() - body.velocity.si())) + 10.0;
        assert!((measurement.signal.doppler.value + rate / measurement.signal.wavelength.value).abs() < 1e-8);
    }
}

#[test]
fn fixes_recover_position_velocity_and_clock_from_actual_observables() {
    // Tiny but positive deviations allow weighted least squares with effectively exact signals.
    let errors = SignalErrors {
        code_noise: meters(1e-6),
        doppler_noise: hertz(1e-6),
        ..noiseless()
    };
    let body = antenna();
    let epoch = receiver(errors, 2).epoch(Micros(7_000_000), &body, &[]).unwrap();
    let initial = body.position + Vec3::earth_fixed::<length::meter>(10_000.0, -8000.0, 5000.0);
    let fix = epoch.least_squares(initial).unwrap();
    assert!((fix.position - body.position).norm().value < 1e-4);
    let FixVelocity::Full { velocity, .. } = fix.velocity else {
        panic!("velocity fix");
    };
    assert!((velocity - body.velocity).norm().value < 1e-5);
}

#[test]
fn marginal_fix_errors_match_the_reported_covariances() {
    // 2000 independent seeds, 3 unknown spatial components. A mean squared normalised
    // error of 3 has standard error sqrt(6/2000)=0.055; allow five such standard errors.
    // Check two epochs, including clock drift uncertainty accumulated for 600 seconds.
    let body = antenna();
    for time in [Micros(0), Micros(600_000_000)] {
        let mut position_score = 0.0;
        let mut velocity_score = 0.0;
        for seed in 0..2000 {
            let epoch = receiver(SignalErrors::default(), seed).epoch(time, &body, &[]).unwrap();
            let fix = epoch.least_squares(body.position).unwrap();
            let position_error = (start().ned_to_ecef().inverse() * (fix.position - body.position))
                .si()
                .into_owned();
            position_score +=
                position_error.dot(&fix.position_covariance.si().cholesky().unwrap().solve(&position_error));
            let FixVelocity::Full { velocity, covariance } = fix.velocity else {
                panic!("velocity fix");
            };
            let velocity_error = (start().ned_to_ecef().inverse() * (velocity - body.velocity))
                .si()
                .into_owned();
            velocity_score += velocity_error.dot(&covariance.si().cholesky().unwrap().solve(&velocity_error));
        }
        assert!(
            (position_score / 2000.0 - 3.0).abs() < 0.28,
            "position: {}",
            position_score / 2000.0
        );
        assert!(
            (velocity_score / 2000.0 - 3.0).abs() < 0.28,
            "velocity: {}",
            velocity_score / 2000.0
        );
    }
}

#[test]
fn per_satellite_bias_noise_and_outage_have_explicit_boundaries() {
    let body = antenna();
    let errors = noiseless();
    let mut clean = receiver(errors, 3);
    let mut faulty = receiver(errors, 3);
    let first = clean.epoch(Micros(0), &body, &[]).unwrap();
    let id = first.measurements().next().unwrap().satellite;
    let offsets = SignalOffsets {
        code: meters(12.0),
        doppler: hertz(-2.0),
        phase: Angle::new::<angle::revolution>(3.0),
    };
    let bias = SignalFault {
        start: Micros(1),
        end: Micros(3),
        satellite: Some(id),
        effect: SignalFaultEffect::Bias(offsets),
    };
    let noise = SignalFault {
        effect: SignalFaultEffect::Noise(SignalOffsets {
            doppler: hertz(2.0),
            ..offsets
        }),
        ..bias
    };
    for tick in 0..4 {
        let expected = if tick == 0 {
            first.clone()
        } else {
            clean.epoch(Micros(tick), &body, &[]).unwrap()
        };
        let biased = faulty.epoch(Micros(tick), &body, &[bias]).unwrap();
        for (expected, biased) in expected.measurements().zip(biased.measurements()) {
            if (1..3).contains(&tick) && expected.satellite == id {
                assert!((biased.signal.pseudorange.value - expected.signal.pseudorange.value - 12.0).abs() < 1e-8);
                assert!((biased.signal.doppler.value - expected.signal.doppler.value + 2.0).abs() < 1e-8);
                assert!(
                    (biased.signal.carrier_phase.value - expected.signal.carrier_phase.value - offsets.phase.value)
                        .abs()
                        < 1e-6
                );
                assert_eq!(biased.signal.code_sigma, expected.signal.code_sigma);
            } else {
                assert_eq!(biased, expected);
            }
        }
    }
    let noisy = receiver(errors, 3).epoch(Micros(1), &body, &[noise]).unwrap();
    let signal = noisy
        .measurements()
        .find(|measurement| measurement.satellite == id)
        .unwrap()
        .signal;
    assert_eq!(signal.code_sigma, meters(12.0));
    assert_eq!(signal.doppler_sigma, hertz(2.0));
    let outage = SignalFault {
        effect: SignalFaultEffect::Outage,
        ..bias
    };
    let epoch = receiver(errors, 3).epoch(Micros(1), &body, &[outage]).unwrap();
    assert_eq!(epoch.measurements().count(), first.measurements().count() - 1);
    assert!(epoch.measurements().all(|measurement| measurement.satellite != id));
}

// A second implementation proves that signal prediction can be replaced without changing the sky.
#[derive(Debug)]
struct ExactModel;
impl GnssSignalModel for ExactModel {
    fn observe(&mut self, geometry: &SignalGeometry) -> Result<Option<SignalObservation>, NavError> {
        Ok(Some(SignalObservation {
            pseudorange: geometry.range,
            doppler: hertz(-geometry.range_rate.value),
            carrier_phase: Angle::new::<angle::revolution>(geometry.range.value),
            wavelength: meters(1.0),
            code_sigma: meters(1.0),
            doppler_sigma: hertz(1.0),
            phase_sigma: degrees(1.0),
        }))
    }
}

#[test]
fn raw_epochs_work_inside_the_moving_simulator_loop_with_a_replacement_model() {
    let sensors = SensorSuite::new(SensorErrors::new(ImuErrors::perfect()), Seed::single(4)).unwrap();
    let config = RoverConfig::new(
        TangentPlane::new(start()),
        DifferentialDrive::new(meters(0.033), meters(0.16)).unwrap(),
    );
    let mut rover = DifferentialRover::new(config, sensors, Micros(0), PlanarPose::default()).unwrap();
    let mut raw = RawGnss::new(
        GnssSystems::All,
        degrees(10.0),
        Time::new::<time::second>(0.0),
        ExactModel,
        Seed::single(4),
    )
    .unwrap();
    rover
        .command(&WheelRates {
            left: strapdown::uom::si::f64::AngularVelocity::new::<angular_velocity::radian_per_second>(10.0),
            right: strapdown::uom::si::f64::AngularVelocity::new::<angular_velocity::radian_per_second>(12.0),
        })
        .unwrap();
    for tick in 0..100 {
        let time = Micros(tick * 10_000);
        rover.advance(time).unwrap();
        while rover.next().unwrap().is_some() {}
        let body = rover.true_state();
        let epoch = raw.epoch(rover.time(), &body, &[]).unwrap();
        assert_eq!(epoch.time, time);
        let fix = epoch
            .least_squares(body.position + Vec3::from_si(Vector3::repeat(100.0)))
            .unwrap();
        assert!((fix.position - body.position).norm().value < 1e-5);
    }
}

#[test]
fn invalid_configuration_epochs_and_missing_geometry_are_rejected() {
    let body = antenna();
    let mut raw = receiver(SignalErrors::default(), 0);
    raw.epoch(Micros(1), &body, &[]).unwrap();
    assert!(raw.epoch(Micros(1), &body, &[]).is_err());
    assert!(raw.epoch(Micros(0), &body, &[]).is_err());
    let bad = SignalFault {
        start: Micros(1),
        end: Micros(1),
        satellite: None,
        effect: SignalFaultEffect::Outage,
    };
    assert!(raw.epoch(Micros(2), &body, &[bad]).is_err());
    for value in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(
            SimpleSignalModel::new(
                SignalErrors {
                    code_noise: meters(value),
                    ..noiseless()
                },
                Seed::single(0)
            )
            .is_err()
        );
    }
    let mut hidden = RawGnss::new(
        GnssSystems::Gps,
        degrees(90.0),
        Time::default(),
        ExactModel,
        Seed::single(0),
    )
    .unwrap();
    let empty = hidden.epoch(Micros(0), &body, &[]).unwrap();
    assert_eq!(empty.measurements().count(), 0);
    assert!(empty.least_squares(body.position).is_err());
}

#[test]
fn ionosphere_has_opposite_code_and_phase_signs_and_troposphere_has_the_same_sign() {
    let body = antenna();
    let base = noiseless();
    let ionosphere = SignalErrors {
        ionosphere: meters(2.0),
        ..base
    };
    let troposphere = SignalErrors {
        troposphere: meters(2.0),
        ..base
    };
    let clean = receiver(base, 11).epoch(Micros(0), &body, &[]).unwrap();
    for (errors, sign) in [(ionosphere, -1.0), (troposphere, 1.0)] {
        let changed = receiver(errors, 11).epoch(Micros(0), &body, &[]).unwrap();
        for (clean, changed) in clean.measurements().zip(changed.measurements()) {
            let code = changed.signal.pseudorange.value - clean.signal.pseudorange.value;
            let carrier = (changed.signal.carrier_phase - clean.signal.carrier_phase).get::<angle::revolution>()
                * clean.signal.wavelength.value;
            assert!((code - sign * carrier).abs() < 1e-7);
            assert!(changed.signal.code_sigma.value > 0.0);
            assert!(changed.signal.phase_sigma.value > 0.0);
        }
    }
}

#[test]
fn added_fault_noise_matches_its_reported_variance() {
    let body = antenna();
    let fault = SignalFault {
        start: Micros(0),
        end: Micros(1),
        satellite: None,
        effect: SignalFaultEffect::Noise(SignalOffsets {
            code: meters(2.0),
            doppler: hertz(0.5),
            phase: Angle::new::<angle::revolution>(0.02),
        }),
    };
    let mut score = 0.0;
    for seed in 0..2000 {
        let epoch = receiver(noiseless(), seed).epoch(Micros(0), &body, &[fault]).unwrap();
        let fix = epoch.least_squares(body.position).unwrap();
        let error = (start().ned_to_ecef().inverse() * (fix.position - body.position))
            .si()
            .into_owned();
        score += error.dot(&fix.position_covariance.si().cholesky().unwrap().solve(&error));
    }
    assert!((score / 2000.0 - 3.0).abs() < 0.28, "{}", score / 2000.0);
}

#[test]
fn velocity_uncertainty_includes_the_code_derived_geometry() {
    // A precise Doppler channel still inherits errors of its code-derived lines of sight.
    let errors = SignalErrors {
        code_noise: meters(100.0),
        doppler_noise: hertz(1e-6),
        ..noiseless()
    };
    let body = antenna();
    let mut score = 0.0;
    for seed in 0..2000 {
        let epoch = receiver(errors, seed).epoch(Micros(0), &body, &[]).unwrap();
        let fix = epoch.least_squares(body.position).unwrap();
        let FixVelocity::Full { velocity, covariance } = fix.velocity else {
            panic!("velocity fix");
        };
        let error = (start().ned_to_ecef().inverse() * (velocity - body.velocity))
            .si()
            .into_owned();
        score += error.dot(&covariance.si().cholesky().unwrap().solve(&error));
    }
    assert!((score / 2000.0 - 3.0).abs() < 0.28, "{}", score / 2000.0);
}
