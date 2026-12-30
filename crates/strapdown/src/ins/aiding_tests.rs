//! How an [`Ins`] deals with the samples of a barometer and of a magnetometer.

use core::num::NonZeroU32;
use std::vec::Vec;

use estimate::covariance::Considered;
use estimate::covariance::{Covariance as _, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Ekf, KalmanFilter};
use estimate::manifold::Manifold;
use nalgebra::{Const, Matrix3, SMatrix, Vector1, Vector3};
use uom::si::f64::{Angle, Length, MagneticFluxDensity, Pressure};
use uom::si::{angle, length, magnetic_flux_density, pressure};

use super::tests::{
    Unreliable, both, config, ekf, ekf_with_baro_bias, event, fix, gap, gnss, handle_all, imu, moving, start, summary,
    try_handle,
};
use super::{Ins, InsConfig};
use crate::{
    BaroModel, BaroSample, BlockSigmas, Body, Covariance, Estimator, FixVelocity, GateConfig, Geodetic, GnssFix,
    InsFilter, MagModel, MagSample, MagneticField, MeasurementKind, Micros, Motion, NavError, NavSolution, NavState,
    NavState19, NavState39, Ned, Outcome, RollPitchHeading, Rot, SensorEvent, SensorSample, Vec3, blocks,
    pressure_height, standard_atmosphere,
};

type AidedEkf = Ekf<NavState19<f64>>;
type AidedIns = Ins<AidedEkf, f64, 4, 19>;

/// Makes a sample stamped at a time in microseconds.
type SampleAt = fn(u64) -> SensorEvent;

const HEIGHT: MeasurementKind = MeasurementKind::BaroHeight;
const HEADING: MeasurementKind = MeasurementKind::MagHeading;

fn along_ned(north: f64, east: f64, down: f64) -> Vec3<Ned, MagneticField> {
    Vec3::north_east_down::<magnetic_flux_density::microtesla>(north, east, down)
}

/// The Earth's field at the start, about.
fn earth_field() -> Vec3<Ned, MagneticField> {
    along_ned(17.0, -4.0, 50.0)
}

/// The settings of an INS that can fuse everything.
fn aided_config() -> InsConfig {
    InsConfig {
        magnetic_field: Some(earth_field()),
        ..config()
    }
}

/// An EKF with the states of both sensors.
fn aided_ekf() -> AidedEkf {
    Ekf::new(start().mean(), Dense::new(start().covariance().unwrap()).unwrap()).unwrap()
}

/// An INS that can fuse everything.
fn aided_with(config: InsConfig) -> AidedIns {
    Ins::new(aided_ekf(), start().time, config).unwrap()
}

/// What a barometer reads `offset` metres above the start.
fn pressure_at(offset: f64) -> BaroSample {
    let height = Length::new::<length::meter>(100.0 + offset);
    BaroSample {
        pressure: standard_atmosphere(height).unwrap().pressure,
        sigma: Pressure::new::<pressure::pascal>(2.0),
    }
}

/// What a magnetometer reads in `field` on the vehicle at the start, turned to the right by `degrees`.
fn field_after_turn(field: Vec3<Ned, MagneticField>, degrees: f64) -> MagSample {
    let turn = Rot::<Body, Ned>::from_roll_pitch_heading(RollPitchHeading {
        heading: Angle::new::<angle::radian>(0.8) + Angle::new::<angle::degree>(degrees),
        ..RollPitchHeading::default()
    });
    MagSample {
        field: turn.inverse() * field,
        sigma: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(0.5),
    }
}

fn baro(at: u64, offset: f64) -> SensorEvent {
    event(at, SensorSample::Baro(pressure_at(offset)))
}

fn mag(at: u64, degrees: f64) -> SensorEvent {
    event(at, SensorSample::Mag(field_after_turn(earth_field(), degrees)))
}

/// Everything about an INS that an event which is not used must not change.
fn snapshot<F: InsFilter<f64, E, N>, const E: usize, const N: usize>(
    ins: &Ins<F, f64, E, N>,
) -> (NavState<f64, E, N>, SMatrix<f64, N, N>, Micros, NavSolution) {
    (ins.state(), ins.covariance(), ins.filter_time(), ins.solution())
}

/// Checks that `ins` reports each of `samples` as unused, whether it is late, on time or early, and does nothing
/// else.
fn assert_unused<F: InsFilter<f64, E, N>, const E: usize, const N: usize>(
    mut ins: Ins<F, f64, E, N>,
    kind: MeasurementKind,
    samples: &[SensorSample],
) {
    handle_all(&mut ins, &[imu(10_000)]);
    let before = snapshot(&ins);
    for sample in samples {
        for at in [4_000, 10_000, 17_000] {
            let reports = handle_all(&mut ins, &[event(at, *sample)]);
            assert_eq!(summary(&reports), [(at, kind, Outcome::Unused)]);
            assert_eq!((reports[0].nis, reports[0].degrees_of_freedom), (None, 1));
            assert_eq!(snapshot(&ins), before);
        }
    }
    assert_eq!(handle_all(&mut ins, &[imu(20_000)]), []);
}

#[test]
fn a_barometer_needs_a_state_for_its_bias() {
    let good = pressure_at(0.0);
    let dead = BaroSample {
        pressure: Pressure::new::<pressure::pascal>(0.0),
        ..good
    };
    let ins = Unreliable::ins(&[]);
    // The numbers of a sample that isn't used don't matter.
    assert_unused(ins, HEIGHT, &[good, dead].map(SensorSample::Baro));
}

#[test]
fn a_magnetometer_needs_the_field_of_the_earth() {
    let samples = [earth_field(), along_ned(f64::NAN, 0.0, 0.0)].map(|field| field_after_turn(field, 0.0));
    let without_field = InsConfig {
        magnetic_field: None,
        ..aided_config()
    };
    assert_eq!(InsConfig::new(config().noise).magnetic_field, None);
    let samples = samples.map(SensorSample::Mag);
    assert_unused(aided_with(without_field), HEADING, &samples);
    assert_unused(Unreliable::ins(&[]), HEADING, &samples);
}

#[test]
fn a_barometer_needs_no_magnetometer() {
    let mut ins = Ins::new(ekf_with_baro_bias(), start().time, config()).unwrap();
    let reports = handle_all(&mut ins, &[imu(10_000), baro(10_000, 0.2), mag(10_000, 0.0)]);
    let expected = [(10_000, HEIGHT, Outcome::Accepted), (10_000, HEADING, Outcome::Unused)];
    assert_eq!(summary(&reports), expected);
}

/// As at a magnetic pole, or as a dead sensor reads it.
#[test]
fn a_field_without_a_horizontal_part_shows_no_heading() {
    let at_the_pole = along_ned(1.0, -1.0, 57.0);
    let config_at_the_pole = InsConfig {
        magnetic_field: Some(at_the_pole),
        ..aided_config()
    };
    let samples = [earth_field(), at_the_pole].map(|field| SensorSample::Mag(field_after_turn(field, 0.0)));
    assert_unused(aided_with(config_at_the_pole), HEADING, &samples);

    let mut ins = aided_with(aided_config());
    handle_all(&mut ins, &[imu(10_000)]);
    let before = snapshot(&ins);
    for field in [at_the_pole, Vec3::zeros()] {
        let weak = event(10_000, SensorSample::Mag(field_after_turn(field, 0.0)));
        let reports = handle_all(&mut ins, &[weak]);
        assert_eq!(summary(&reports), [(10_000, HEADING, Outcome::Unused)]);
        assert_eq!((reports[0].nis, reports[0].degrees_of_freedom), (None, 1));
        assert_eq!(snapshot(&ins), before);
    }
}

/// Updates `filter` with `sample` by hand, and returns the NIS.
fn fuse_height(filter: &mut AidedEkf, sample: &BaroSample) -> f64 {
    let height = pressure_height(sample.pressure).unwrap();
    let model = BaroModel::new(height, sample.sigma).unwrap();
    let measured = Vector1::new(height.get::<length::meter>());
    filter.update(&model, &measured).unwrap().nis()
}

/// The same for a magnetometer. The noise of the sample is 0.5 uT, and the settings allow for 5 uT more.
fn fuse_heading(filter: &mut AidedEkf, sample: &MagSample) -> f64 {
    let sigma = MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(25.25_f64.sqrt());
    let model = MagModel::new(filter.belief().mean(), earth_field(), sigma).unwrap();
    let measured = model.measured_turn(sample.field).unwrap();
    filter.update(&model, &measured).unwrap().nis()
}

/// Checks the state and covariance of `ins` against a filter that was run by hand.
fn assert_matches(ins: &AidedIns, by_hand: &AidedEkf) {
    let error = ins.state().boxminus(by_hand.belief().mean()).amax();
    assert!(error < 1e-8, "state differs by {error:e}");
    let error = (ins.covariance() - by_hand.belief().covariance().dense()).amax();
    assert!(error < 1e-10, "covariance differs by {error:e}");
}

#[test]
fn a_sample_is_fused_at_its_own_time() {
    let (a, b) = (moving(0), moving(1));
    let mut ins = aided_with(aided_config());
    let reports = handle_all(
        &mut ins,
        &[
            event(10_000, SensorSample::Imu(a)),
            // The later one comes first.
            mag(17_000, 2.0),
            baro(14_000, 0.6),
            event(20_000, SensorSample::Imu(b)),
            baro(20_000, 0.4),
            mag(20_000, 1.0),
        ],
    );
    let noise = aided_config().noise;
    let mut by_hand = aided_ekf();
    by_hand.predict(&noise, &Motion::corrected(None, &a)).unwrap();
    let (first, rest) = Motion::corrected(Some(&a), &b).split(0.4);
    let (second, third) = rest.split(0.5);
    by_hand.predict(&noise, &first).unwrap();
    let mut nis = Vec::new();
    nis.push(fuse_height(&mut by_hand, &pressure_at(0.6)));
    by_hand.predict(&noise, &second).unwrap();
    nis.push(fuse_heading(&mut by_hand, &field_after_turn(earth_field(), 2.0)));
    by_hand.predict(&noise, &third).unwrap();
    nis.push(fuse_height(&mut by_hand, &pressure_at(0.4)));
    nis.push(fuse_heading(&mut by_hand, &field_after_turn(earth_field(), 1.0)));
    assert_matches(&ins, &by_hand);
    let expected = [
        (14_000, HEIGHT, Outcome::Accepted),
        (17_000, HEADING, Outcome::Accepted),
        (20_000, HEIGHT, Outcome::Accepted),
        (20_000, HEADING, Outcome::Accepted),
    ];
    assert_eq!(summary(&reports), expected);
    for (report, nis) in reports.iter().zip(nis) {
        assert_eq!(report.degrees_of_freedom, 1);
        assert!(
            (report.nis.unwrap() - nis).abs() < 1e-9 * nis.max(1.0),
            "{report:?}, not {nis}"
        );
    }
}

#[test]
fn samples_are_late_or_in_a_gap_as_fixes_are() {
    let mut ins = aided_with(aided_config());
    handle_all(&mut ins, &[imu(10_000)]);
    let before = snapshot(&ins);
    let late = handle_all(&mut ins, &[baro(9_999, 0.0), mag(4_000, 0.0)]);
    let expected = [(9_999, HEIGHT, Outcome::Unused), (4_000, HEADING, Outcome::Unused)];
    assert_eq!(summary(&late), expected);
    assert_eq!(snapshot(&ins), before);

    // Two are there before the gap opens, and the others come when it is open. All wait for its end.
    let events = [
        baro(30_000, 0.0),
        mag(40_000, 0.0),
        gap(10_000, 100_000),
        baro(50_000, 0.0),
        mag(60_000, 0.0),
    ];
    assert_eq!(handle_all(&mut ins, &events), []);
    let reports = handle_all(&mut ins, &[imu(110_000)]);
    let expected = [
        (30_000, HEIGHT, Outcome::Accepted),
        (40_000, HEADING, Outcome::Accepted),
        (50_000, HEIGHT, Outcome::Accepted),
        (60_000, HEADING, Outcome::Accepted),
    ];
    assert_eq!(summary(&reports), expected);
}

/// Four of each sensor can wait, however many of another there are.
#[test]
fn a_smaller_room_is_one_for_each_sensor_too() {
    let mut ins = aided_with(aided_config()).with_room_ahead::<1>(|_| {});
    handle_all(&mut ins, &[imu(10_000)]);
    let first_of_each = [mag(11_000, 0.0), baro(12_000, 0.0), gnss(13_000)];
    assert_eq!(handle_all(&mut ins, &first_of_each), []);
    let dropped = summary(&handle_all(&mut ins, &[baro(14_000, 0.0)]));
    assert_eq!(dropped, [(14_000, HEIGHT, Outcome::Unused)]);
    let accepted = summary(&handle_all(&mut ins, &[imu(20_000)]));
    let expected = [
        Vec::from([
            (11_000, HEADING, Outcome::Accepted),
            (12_000, HEIGHT, Outcome::Accepted),
        ]),
        both(13_000, Outcome::Accepted).to_vec(),
    ];
    assert_eq!(accepted, expected.concat());
}

#[test]
fn a_fast_sensor_keeps_no_other_from_waiting() {
    let mut ins = aided_with(aided_config());
    handle_all(&mut ins, &[imu(10_000)]);
    let times = [11_000, 12_000, 13_000, 14_000];
    let with_a_fifth = |sample: SampleAt| -> Vec<_> { times.into_iter().chain([15_000]).map(sample).collect() };
    let sensors: [(SampleAt, _); 3] = [
        (|at| mag(at, 0.0), Vec::from([(15_000, HEADING, Outcome::Unused)])),
        (|at| baro(at, 0.0), Vec::from([(15_000, HEIGHT, Outcome::Unused)])),
        (gnss, both(15_000, Outcome::Unused).to_vec()),
    ];
    for (sample, dropped) in sensors {
        assert_eq!(summary(&handle_all(&mut ins, &with_a_fifth(sample))), dropped);
    }
    let mut accepted = summary(&handle_all(&mut ins, &[imu(20_000)]));
    let mut expected: Vec<_> = times
        .into_iter()
        .flat_map(|at| {
            let [position, velocity] = both(at, Outcome::Accepted);
            [
                position,
                velocity,
                (at, HEIGHT, Outcome::Accepted),
                (at, HEADING, Outcome::Accepted),
            ]
        })
        .collect();
    assert!(accepted.is_sorted_by_key(|(at, ..)| *at));
    let kinds = [
        MeasurementKind::GnssPosition,
        MeasurementKind::GnssVelocity,
        HEIGHT,
        HEADING,
    ];
    let order = |line: &(u64, MeasurementKind, Outcome)| (line.0, kinds.iter().position(|kind| *kind == line.1));
    accepted.sort_by_key(order);
    expected.sort_by_key(order);
    assert_eq!(accepted, expected);
}

/// A fix that waits may be later than all of them.
#[test]
fn a_fast_sensor_throws_out_no_sample_of_another() {
    let mut ins = aided_with(aided_config());
    handle_all(&mut ins, &[imu(10_000), gnss(19_000)]);
    let samples = [11_000, 12_000, 13_000, 14_000, 15_000].map(|at| mag(at, 0.0));
    assert_eq!(
        summary(&handle_all(&mut ins, &samples)),
        [(15_000, HEADING, Outcome::Unused)]
    );
    let reports = summary(&handle_all(&mut ins, &[imu(20_000)]));
    assert_eq!(reports[4..], both(19_000, Outcome::Accepted));
}

/// Whatever waited in between and is gone.
#[test]
fn samples_of_the_same_time_are_fused_in_the_order_in_which_they_came() {
    let (fix, height, heading) = (gnss(29_000), baro(29_000, 0.0), mag(29_000, 0.0));
    let of_fix = both(29_000, Outcome::Accepted).to_vec();
    let of_height = Vec::from([(29_000, HEIGHT, Outcome::Accepted)]);
    let of_heading = Vec::from([(29_000, HEADING, Outcome::Accepted)]);
    let orders = [
        ([fix, height, heading], [&of_fix, &of_height, &of_heading]),
        ([heading, height, fix], [&of_heading, &of_height, &of_fix]),
        ([height, heading, fix], [&of_height, &of_heading, &of_fix]),
    ];
    for (events, expected) in orders {
        for earlier in [Vec::new(), Vec::from([baro(12_000, 0.0), mag(12_000, 0.0)])] {
            let mut ins = aided_with(aided_config());
            handle_all(&mut ins, &[imu(10_000)]);
            handle_all(&mut ins, &earlier);
            // The first of the three waits together with the earlier samples, and the others come after those.
            handle_all(&mut ins, &events[..1]);
            handle_all(&mut ins, &[imu(20_000)]);
            handle_all(&mut ins, &events[1..]);
            assert_eq!(
                summary(&handle_all(&mut ins, &[imu(30_000)])),
                expected.map(Vec::clone).concat()
            );
        }
    }
}

/// What became of one sample of each sensor per 10 ms at rest, if the heights are `height` metres off and the
/// magnetometer is turned by `degrees`.
fn outcomes_with(height: f64, degrees: f64) -> [Vec<Outcome>; 2] {
    let mut ins = aided_with(aided_config());
    let mut outcomes = [Vec::new(), Vec::new()];
    for end in (10_000..=60_000).step_by(10_000) {
        let reports = handle_all(&mut ins, &[imu(end), baro(end, height), mag(end, degrees)]);
        assert_eq!(reports.len(), 2);
        for (outcomes, report) in outcomes.iter_mut().zip(reports) {
            outcomes.push(report.outcome);
        }
    }
    outcomes
}

#[test]
fn each_kind_has_a_gate_of_its_own() {
    let (good, bad) = (Vec::from([Outcome::Accepted; 6]), Vec::from([Outcome::Rejected; 6]));
    assert_eq!(outcomes_with(0.0, 0.0), [good.clone(), good.clone()]);
    assert_eq!(outcomes_with(5_000.0, 0.0), [bad.clone(), good.clone()]);
    // The start knows the heading to 1.7 degrees, and the settings allow the magnetometer another 14.
    assert_eq!(outcomes_with(0.0, 170.0), [good, bad]);
}

/// GNSS is the reference, and the others only help. One that is wrong mustn't make the filter unsure of what GNSS says.
#[test]
fn a_rejected_height_or_heading_changes_nothing() {
    let mut ins = aided_with(aided_config());
    handle_all(&mut ins, &[imu(10_000)]);
    let before = snapshot(&ins);
    // More than it takes to force a fix.
    for _ in 0..20 {
        let reports = handle_all(&mut ins, &[baro(10_000, 5_000.0), mag(10_000, 170.0)]);
        let expected = [
            (10_000, HEIGHT, Outcome::Rejected),
            (10_000, HEADING, Outcome::Rejected),
        ];
        assert_eq!(summary(&reports), expected);
        assert_eq!(snapshot(&ins), before);
    }
}

#[test]
fn a_bad_sample_is_refused_and_forgotten() {
    let mut ins = aided_with(aided_config());
    handle_all(&mut ins, &[imu(10_000)]);
    let before = snapshot(&ins);
    let (good_height, good_field) = (pressure_at(0.0), field_after_turn(earth_field(), 0.0));
    let height = |pascals| {
        SensorSample::Baro(BaroSample {
            pressure: Pressure::new::<pressure::pascal>(pascals),
            ..good_height
        })
    };
    let height_sigma = |pascals| {
        SensorSample::Baro(BaroSample {
            sigma: Pressure::new::<pressure::pascal>(pascals),
            ..good_height
        })
    };
    let field = |north| SensorSample::Mag(field_after_turn(along_ned(north, 0.0, 0.0), 0.0));
    let field_sigma = |teslas| {
        SensorSample::Mag(MagSample {
            sigma: MagneticFluxDensity::new::<magnetic_flux_density::tesla>(teslas),
            ..good_field
        })
    };
    let not_finite = |what| NavError::NonFinite { what };
    let invalid = |what| NavError::Invalid { what };
    for (sample, error) in [
        (height(f64::NAN), not_finite("barometer pressure")),
        (height_sigma(f64::INFINITY), not_finite("barometer sigma")),
        (height_sigma(0.0), invalid("barometer sigma")),
        (field(f64::NAN), not_finite("magnetometer field")),
        (field_sigma(f64::NAN), not_finite("magnetometer sigma")),
        (field_sigma(-1e-6), invalid("magnetometer sigma")),
    ] {
        // Whether it would wait, be fused at once or be too old.
        for at in [14_000, 10_000, 5_000] {
            let (reports, result) = try_handle(&mut ins, &event(at, sample));
            assert_eq!((reports, result), (Vec::new(), Err(error)));
            assert_eq!(snapshot(&ins), before);
        }
    }
    assert_eq!(handle_all(&mut ins, &[imu(20_000)]), []);
}

/// One bad sample must not end a replay, which stops at the first error.
#[test]
fn a_pressure_that_has_no_height_is_unused() {
    let mut ins = aided_with(aided_config());
    handle_all(&mut ins, &[imu(10_000)]);
    let before = snapshot(&ins);
    for pascals in [-1.0, 0.0, 5_000.0, 120_000.0] {
        // Whether it would wait, be fused at once or be too old.
        for at in [14_000, 10_000, 5_000] {
            let sample = BaroSample {
                pressure: Pressure::new::<pressure::pascal>(pascals),
                ..pressure_at(0.0)
            };
            let reports = handle_all(&mut ins, &[event(at, SensorSample::Baro(sample))]);
            assert_eq!(summary(&reports), [(at, HEIGHT, Outcome::Unused)], "{pascals} Pa");
            assert_eq!(snapshot(&ins), before);
        }
    }
    assert_eq!(handle_all(&mut ins, &[imu(20_000)]), []);
}

#[test]
fn an_allowance_that_is_negative_or_not_finite_is_refused() {
    let what = "unmodeled magnetic field";
    let refusal = |teslas| {
        let config = InsConfig {
            unmodeled_magnetic_field: MagneticFluxDensity::new::<magnetic_flux_density::tesla>(teslas),
            ..aided_config()
        };
        Ins::new(aided_ekf(), start().time, config).err()
    };
    for number in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(refusal(number), Some(NavError::NonFinite { what }), "{number}");
    }
    assert_eq!(refusal(-1e-6), Some(NavError::Invalid { what }));
    assert_eq!(refusal(0.0), None);
}

#[test]
fn a_field_that_is_not_finite_is_refused() {
    for number in [f64::NAN, f64::INFINITY] {
        let config = InsConfig {
            magnetic_field: Some(along_ned(17.0, number, 50.0)),
            ..aided_config()
        };
        let refusal = Ins::new(aided_ekf(), start().time, config).err();
        assert_eq!(refusal, Some(NavError::NonFinite { what: "magnetic field" }));
    }
}

/// The filter can't tell which of them is wrong, so each takes its share by how uncertain it was.
#[test]
fn a_turn_is_shared_between_the_vehicle_and_the_magnetometer() {
    let only_noise = InsConfig {
        unmodeled_magnetic_field: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(0.0),
        ..aided_config()
    };
    let mut ins = aided_with(only_noise);
    let reports = handle_all(&mut ins, &[imu(10_000), mag(10_000, 1.0)]);
    assert_eq!(summary(&reports), [(10_000, HEADING, Outcome::Accepted)]);
    let to_ned = Geodetic::from_ecef(&ins.solution().position)
        .unwrap()
        .ned_to_ecef()
        .inverse();
    let attitude = to_ned * ins.solution().attitude;
    let heading = attitude.roll_pitch_heading().heading.get::<angle::radian>() - 0.8;
    let bias = attitude * ins.state().mag_bias().unwrap();
    // What the bias along the ground turns the measurement by. Further to the right is a turn to the left.
    let (earth, horizontal) = (earth_field(), 17.0_f64.hypot(4.0) * 1e-6);
    let magnetometer = -earth.si().xy().perp(&bias.si().xy()) / (horizontal * horizontal);

    let vehicle = start().sigmas.heading.get::<angle::radian>().powi(2);
    let (own, noise) = (
        (start().sigmas.mag_bias.value / horizontal).powi(2),
        (0.5e-6 / horizontal).powi(2),
    );
    let gain = 1.0_f64.to_radians() / (vehicle + own + noise);
    // In 10 ms, the noise of the gyroscope adds a hundred-thousandth to the variances of the vehicle. The update
    // moves the attitude by a few thousandths, so that the axes of the bias aren't quite those from before.
    assert!((heading / (gain * vehicle) - 1.0).abs() < 1e-2, "{heading}");
    assert!((magnetometer / (gain * own) - 1.0).abs() < 1e-2, "{magnetometer}");
}

/// Without states for the magnetometer's bias, a filter would take a wrong field for a turn and be sure of it.
#[test]
fn a_field_for_a_filter_without_the_magnetometers_bias_is_refused() {
    let refusal = Some(NavError::Invalid {
        what: "magnetic field for a filter without a magnetometer's bias",
    });
    let time = start().time;
    assert_eq!(Ins::new(ekf(), time, aided_config()).err(), refusal);
    assert_eq!(Ins::new(ekf_with_baro_bias(), time, aided_config()).err(), refusal);
    assert_eq!(Ins::new(aided_ekf(), time, aided_config()).err(), None);
}

#[test]
fn a_failed_update_leaves_the_sample_unused() {
    let failure = estimate::FilterError::Degenerate;
    for (sample, kind) in [(baro(0, 0.0), HEIGHT), (mag(0, 0.0), HEADING)] {
        let filter = Unreliable::new(aided_ekf(), &[Some(failure)]);
        let mut ins = Ins::new(filter, start().time, aided_config()).unwrap();
        let (reports, result) = try_handle(&mut ins, &sample);
        assert_eq!(result, Err(NavError::Filter(failure)));
        assert_eq!(summary(&reports), [(0, kind, Outcome::Unused)]);
        assert_eq!(reports[0].nis, None);
        let reports = handle_all(&mut ins, &[sample]);
        assert_eq!(summary(&reports), [(0, kind, Outcome::Accepted)]);
    }
}

/// Fixes whose height is a stand-in, 300 m off, for a minute. The barometer keeps the height.
#[test]
fn a_fix_without_a_height_leaves_the_height_to_the_barometer() {
    let mut fix = fix(0.0);
    let to_ecef = Geodetic::from_ecef(&fix.position).unwrap().ned_to_ecef();
    fix.position = fix.position + to_ecef * Vec3::north_east_down::<length::meter>(0.0, 0.0, 300.0);
    fix.position_covariance = Covariance::from_standard_deviations::<length::meter>([1.5, 1.5, 1000.0]);
    let height_error = |has_height: bool| {
        let mut ins = aided_with(aided_config());
        let sample = SensorSample::Gnss(GnssFix { has_height, ..fix });
        for end in (10_000..=60_000_000).step_by(10_000) {
            let mut events = std::vec![imu(end)];
            if end % 100_000 == 0 {
                events.push(baro(end, 0.0));
                events.push(event(end, sample));
            }
            for report in handle_all(&mut ins, &events) {
                if report.kind == MeasurementKind::GnssPosition {
                    assert_eq!(report.outcome, Outcome::Accepted);
                    assert_eq!(report.degrees_of_freedom, if has_height { 3 } else { 2 });
                }
            }
        }
        let off = to_ecef.inverse() * (ins.solution().position - start().position);
        assert!(off.si().xy().norm() < 0.5, "{off:?}");
        off.si().z.abs()
    };
    let (without, with) = (height_error(false), height_error(true));
    assert!(without < 0.01, "{without}");
    assert!(with > 0.05, "{with}");
}

/// The gate has 2 degrees of freedom, and what is said of the height plays no part in it.
#[test]
fn a_place_that_is_far_off_is_rejected_until_it_is_forced() {
    let mut far_off = fix(0.0);
    let to_ecef = Geodetic::from_ecef(&far_off.position).unwrap().ned_to_ecef();
    far_off.position = far_off.position + to_ecef * Vec3::north_east_down::<length::meter>(500.0, 0.0, 0.0);
    far_off.has_height = false;
    far_off.velocity = FixVelocity::None;
    let config = InsConfig {
        gate: Some(GateConfig {
            inflation: 1.0,
            forced_after: NonZeroU32::new(3),
            ..GateConfig::default()
        }),
        ..aided_config()
    };
    let mut ins = aided_with(config);
    let mut outcomes = Vec::new();
    for end in (10_000..=30_000).step_by(10_000) {
        let reports = handle_all(&mut ins, &[imu(end), event(end, SensorSample::Gnss(far_off))]);
        for report in reports {
            assert_eq!(report.degrees_of_freedom, 2);
            outcomes.push(report.outcome);
        }
    }
    assert_eq!(outcomes, [Outcome::Rejected, Outcome::Rejected, Outcome::Forced]);
}

/// A receiver without a height may have nothing to say about how good it is.
#[test]
fn a_fix_without_a_height_needs_a_covariance_only_for_the_place() {
    let handled = |has_height, down: f64, north: f64| {
        let variances = Vector3::new(north, 2.0, down);
        let sample = SensorSample::Gnss(GnssFix {
            has_height,
            position_covariance: Covariance::from_si(Matrix3::from_diagonal(&variances)),
            ..fix(0.0)
        });
        let mut ins = aided_with(aided_config());
        try_handle(&mut ins, &imu(10_000)).1.unwrap();
        try_handle(&mut ins, &event(10_000, sample)).1
    };
    let what = "gnss position covariance";
    for down in [0.0, -1.0, f64::NAN] {
        assert_eq!(handled(false, down, 2.0), Ok(()));
        assert!(handled(true, down, 2.0).is_err());
    }
    assert_eq!(handled(false, 1.0, 0.0), Err(NavError::Invalid { what }));
    assert_eq!(handled(false, 1.0, f64::NAN), Err(NavError::NonFinite { what }));
}

/// A state with the bias of the magnetometer and none of a barometer, which no standard state has.
type Compass = NavState<f64, 3, 18, { blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::MAG_BIAS }>;
/// Every block, listed: the standard state of 39 dimensions.
type Listed = NavState<f64, 24, 39, { blocks::ACCEL_BIAS | blocks::GYRO_BIAS | ALL_EXTRA }>;
const ALL_EXTRA: u32 = blocks::BARO_BIAS | blocks::MAG_BIAS | blocks::WIND | blocks::IMU_CALIBRATION;

/// An EKF with the mean and the covariance of the start for a state with a list of blocks.
fn listed_ekf<const E: usize, const N: usize, const B: u32>() -> Ekf<NavState<f64, E, N, B>> {
    let mean = start().mean_with_blocks();
    let covariance = start()
        .covariance_with_blocks::<f64, N, B>(&BlockSigmas::default())
        .unwrap();
    Ekf::new(mean, Dense::new(covariance).unwrap()).unwrap()
}

/// A flight of a second with fixes, a barometer and a magnetometer.
fn short_flight() -> Vec<SensorEvent> {
    let mut events = Vec::new();
    for step in 1..=100_u32 {
        let at = u64::from(step) * 10_000;
        events.push(event(at, SensorSample::Imu(moving(step % 7))));
        if step % 20 == 0 {
            events.extend([gnss(at), baro(at, 0.5), mag(at, 2.0)]);
        }
    }
    events
}

#[test]
fn an_ins_of_nine_states_navigates() {
    let mut ins = Ins::new(listed_ekf::<0, 9, { blocks::NONE }>(), start().time, config()).unwrap();
    let reports = summary(&handle_all(&mut ins, &short_flight()));
    let fixes = reports
        .iter()
        .filter(|(_, kind, _)| *kind == MeasurementKind::GnssPosition);
    assert_eq!(fixes.clone().count(), 5);
    assert!(
        fixes.clone().all(|(_, _, outcome)| *outcome == Outcome::Accepted),
        "{reports:?}"
    );
    // It has no state for the barometer, so it leaves its samples, as a state of fifteen does.
    let others = reports.iter().filter(|(_, kind, _)| *kind == HEIGHT);
    assert!(
        others.clone().all(|(_, _, outcome)| *outcome == Outcome::Unused),
        "{reports:?}"
    );
    assert_eq!(ins.state().accel_bias(), Vec3::zeros());
    assert!(ins.covariance().iter().all(|number| number.is_finite()));
}

#[test]
fn a_magnetometer_needs_no_state_of_a_barometer_any_more() {
    let mut ins = Ins::new(listed_ekf(), start().time, aided_config()).unwrap();
    let _: Compass = ins.state();
    let reports = summary(&handle_all(&mut ins, &short_flight()));
    let of = |kind| reports.iter().filter(move |(_, found, _)| *found == kind);
    assert_eq!(of(HEADING).count(), 5);
    assert!(
        of(HEADING).all(|(_, _, outcome)| *outcome == Outcome::Accepted),
        "{reports:?}"
    );
    assert!(
        of(HEIGHT).all(|(_, _, outcome)| *outcome == Outcome::Unused),
        "{reports:?}"
    );
}

/// An INS on a state that lists the blocks of a standard one is that INS: every bit of its state and covariance.
#[test]
fn an_ins_on_a_list_of_the_standard_blocks_gives_the_same_bits() {
    let standard: Ekf<NavState39<f64>> =
        Ekf::new(start().mean(), Dense::new(start().covariance().unwrap()).unwrap()).unwrap();
    let mut standard = Ins::new(standard, start().time, aided_config()).unwrap();
    let mut listed = Ins::new(listed_ekf(), start().time, aided_config()).unwrap();
    let _: Listed = listed.state();
    let expected = handle_all(&mut standard, &short_flight());
    assert_eq!(handle_all(&mut listed, &short_flight()), expected);
    let (standard, listed) = (standard.state(), listed.state());
    assert_eq!(listed.position, standard.position);
    assert_eq!(listed.attitude, standard.attitude);
    let zero = NavState39::<f64>::new(standard.position, standard.velocity, standard.attitude);
    let listed_zero = Listed::new(standard.position, standard.velocity, standard.attitude);
    assert_eq!(
        listed.boxminus(&listed_zero).map(f64::to_bits),
        standard.boxminus(&zero).map(f64::to_bits)
    );
}

#[test]
fn an_ins_on_a_list_of_the_standard_blocks_has_the_same_covariance() {
    let standard: Ekf<NavState39<f64>> =
        Ekf::new(start().mean(), Dense::new(start().covariance().unwrap()).unwrap()).unwrap();
    let mut standard = Ins::new(standard, start().time, aided_config()).unwrap();
    let mut listed: Ins<Ekf<Listed>, f64, 24, 39> = Ins::new(listed_ekf(), start().time, aided_config()).unwrap();
    handle_all(&mut standard, &short_flight());
    handle_all(&mut listed, &short_flight());
    assert_eq!(
        listed.covariance().map(f64::to_bits),
        standard.covariance().map(f64::to_bits)
    );
    assert_eq!(listed.solution(), standard.solution());
}

/// Late measurements are for any state.
#[test]
fn an_ins_with_a_list_of_blocks_goes_back_and_waits() {
    // A report comes when nothing can change it any more, so the flight goes on for a while.
    let mut late = Vec::from([imu(10_000), imu(20_000), gnss(15_000)]);
    late.extend((3..40).map(|step| imu(step * 10_000)));
    let mut back = Ins::new(listed_ekf::<3, 18, _>(), start().time, aided_config())
        .unwrap()
        .with_rollback::<8>();
    let _: Compass = back.state();
    assert_eq!(summary(&handle_all(&mut back, &late)), both(15_000, Outcome::Accepted));
    let mut waiting = Ins::new(listed_ekf::<3, 18, _>(), start().time, aided_config())
        .unwrap()
        .with_delayed_horizon::<8, 4>()
        .unwrap();
    let _: Compass = waiting.state();
    assert_eq!(
        summary(&handle_all(&mut waiting, &late)),
        both(15_000, Outcome::Accepted)
    );
}

use crate::StateBlock;

/// An EKF on 19 states whose covariance can consider some of them (Schmidt, 1966).
type ConsideringEkf = KalmanFilter<NavState19<f64>, Considered<Dense<f64, Const<19>>, Const<19>>>;

/// That filter at the start, with `blocks` considered and not estimated.
fn considering(blocks: &[StateBlock]) -> ConsideringEkf {
    let covariance = Dense::new(start().covariance().unwrap()).unwrap();
    let rows = NavState19::<f64>::layout().rows(blocks);
    KalmanFilter::new(start().mean(), Considered::new(covariance).considering(&rows)).unwrap()
}

#[test]
fn a_considered_block_keeps_its_estimate_and_the_others_move() {
    let mut considered = Ins::new(considering(&[StateBlock::MagBias]), start().time, aided_config()).unwrap();
    let mut estimated = Ins::new(considering(&[]), start().time, aided_config()).unwrap();
    let reports = summary(&handle_all(&mut considered, &short_flight()));
    handle_all(&mut estimated, &short_flight());
    let headings = reports.iter().filter(|(_, kind, _)| *kind == HEADING);
    assert!(headings.clone().count() == 5 && headings.clone().all(|(_, _, outcome)| *outcome == Outcome::Accepted));
    let at_the_start: NavState19<f64> = start().mean();
    assert_eq!(considered.state().mag_bias(), at_the_start.mag_bias());
    assert_ne!(estimated.state().mag_bias(), at_the_start.mag_bias());
    assert_ne!(considered.state().baro_bias(), at_the_start.baro_bias());
}

/// With no block considered, the filter is the EKF: every bit of its reports, state and covariance.
#[test]
fn an_ins_that_considers_nothing_gives_the_same_bits() {
    let plain: Ekf<NavState19<f64>> =
        Ekf::new(start().mean(), Dense::new(start().covariance().unwrap()).unwrap()).unwrap();
    let mut plain = Ins::new(plain, start().time, aided_config()).unwrap();
    let mut considering = Ins::new(considering(&[]), start().time, aided_config()).unwrap();
    assert_eq!(
        handle_all(&mut considering, &short_flight()),
        handle_all(&mut plain, &short_flight())
    );
    let zero = NavState19::<f64>::new(plain.state().position, plain.state().velocity, plain.state().attitude);
    assert_eq!(considering.state().position, plain.state().position);
    assert_eq!(
        considering.state().boxminus(&zero).map(f64::to_bits),
        plain.state().boxminus(&zero).map(f64::to_bits)
    );
    assert_eq!(
        considering.covariance().map(f64::to_bits),
        plain.covariance().map(f64::to_bits)
    );
}

/// The heading is no surer than the considered bias lets it be, where a filter that estimates the bias gets surer.
#[test]
fn a_considered_bias_keeps_what_it_shows_unsure() {
    let variance_of_heading = |blocks: &[StateBlock]| {
        let mut ins = Ins::new(considering(blocks), start().time, aided_config()).unwrap();
        handle_all(&mut ins, &short_flight());
        ins.covariance()[(8, 8)]
    };
    assert!(variance_of_heading(&[StateBlock::MagBias]) > variance_of_heading(&[]));
}

/// A filter with states for the lasting error of the GNSS position counts that error itself.
#[test]
fn an_ins_with_states_for_the_lasting_error_adds_none_to_its_solution() {
    const LIST: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::GNSS_ERROR;
    let ins_with = |lasting_gnss_error| {
        let config = InsConfig {
            lasting_gnss_error,
            ..config()
        };
        let mut ins = Ins::new(listed_ekf::<3, 18, LIST>(), start().time, config).unwrap();
        handle_all(&mut ins, &short_flight());
        ins
    };
    let told = super::LastingGnssError::NorthEastDown([3.0, 4.0, 5.0].map(Length::new::<length::meter>));
    let (with, without) = (ins_with(told), ins_with(super::LastingGnssError::NONE));
    assert_eq!(with.solution(), without.solution());
    assert_eq!(
        with.state()
            .gnss_error()
            .map(|error| error.si().iter().all(|part| part.is_finite())),
        Some(true)
    );
    // The fixes have moved the states for the error away from zero, and made them surer than at the start.
    let covariance = with.covariance();
    assert_ne!(with.state().gnss_error(), Some(Vec3::zeros()));
    assert!((15..18).all(|state| covariance[(state, state)] < 1.5 * 1.5));
}

/// Such a fix needn't state how far its height is off, so nothing may come of what is there.
#[test]
fn what_is_new_in_a_fix_without_a_height_goes_by_north_and_east_alone() {
    use super::gated::new_in_each_fix;
    let lasting = Length::new::<length::meter>(3.0);
    for down in [25.0, 0.01, 0.0, -1.0, f64::NAN] {
        let fix = GnssFix {
            position: start().position,
            position_covariance: Covariance::from_si(Matrix3::from_diagonal(&Vector3::new(25.0, 36.0, down))),
            has_height: false,
            velocity: FixVelocity::None,
        };
        let left = new_in_each_fix(&fix, lasting).position_covariance;
        let level = [left.si()[(0, 0)], left.si()[(1, 1)]];
        assert!(
            (level[0] - 16.0).abs() < 1e-12 && (level[1] - 27.0).abs() < 1e-12,
            "{level:?} with {down}"
        );
        assert!(!fix.states_less_than(lasting), "{down}");
        assert!(fix.states_less_than(Length::new::<length::meter>(5.1)), "{down}");
    }
}

#[test]
fn what_is_new_in_a_fix_is_what_its_receiver_states_less_the_part_that_lasts() {
    use super::gated::new_in_each_fix;
    let fix = |deviations: [f64; 3]| GnssFix {
        position: start().position,
        position_covariance: crate::Covariance::from_standard_deviations::<length::meter>(deviations),
        has_height: true,
        velocity: crate::FixVelocity::None,
    };
    let metres = Length::new::<length::meter>;
    let left = |deviations, lasting| {
        new_in_each_fix(&fix(deviations), metres(lasting))
            .position_covariance
            .si()
            .diagonal()
    };
    assert!((left([5.0, 5.0, 13.0], 3.0) - Vector3::new(16.0, 16.0, 160.0)).amax() < 1e-12);
    // Never more than 15/16 of the smallest variance: a fix stays a quarter as uncertain as its receiver says.
    assert!((left([2.0, 4.0, 4.0], 3.0) - Vector3::new(0.25, 12.25, 12.25)).amax() < 1e-12);
    assert_eq!(
        new_in_each_fix(&fix([2.0, 2.0, 2.0]), metres(0.0)),
        fix([2.0, 2.0, 2.0])
    );
    assert_eq!(
        new_in_each_fix(&fix([2.0, 2.0, 2.0]), metres(f64::NAN)),
        fix([2.0, 2.0, 2.0])
    );
    // The velocity and the rest of the fix stay.
    assert_eq!(
        new_in_each_fix(&fix([5.0; 3]), metres(3.0)).position,
        fix([5.0; 3]).position
    );
}
