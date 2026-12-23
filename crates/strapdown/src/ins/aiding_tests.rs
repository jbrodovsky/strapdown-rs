//! How an [`Ins`] deals with the samples of a barometer and of a magnetometer.

use std::vec::Vec;

use estimate::covariance::{Covariance as _, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::Ekf;
use estimate::manifold::Manifold;
use nalgebra::{SMatrix, Vector1};
use uom::si::f64::{Angle, Length, MagneticFluxDensity, Pressure};
use uom::si::{angle, length, magnetic_flux_density, pressure};

use super::tests::{
    Unreliable, both, config, config_with_extra, ekf, ekf_with_extra, event, gap, gnss, handle_all, imu, moving, start,
    summary, try_handle,
};
use super::{Ins, InsConfig};
use crate::{
    BaroModel, BaroSample, Body, Estimator, Geodetic, InsFilter, MagModel, MagSample, MagneticField, MeasurementKind,
    Micros, Motion, NavError, NavSolution, NavState, NavState19, Ned, Outcome, RollPitchHeading, Rot, SensorEvent,
    SensorSample, Vec3, pressure_height, standard_atmosphere,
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
fn aided_config() -> InsConfig<4> {
    InsConfig {
        magnetic_field: Some(earth_field()),
        gnss_lever_arm: config().gnss_lever_arm,
        ..config_with_extra([0.1, 0.0, 0.0, 0.0])
    }
}

/// How far the magnetometer may be off on each axis, as a standard deviation in teslas.
const MAG_BIAS: f64 = 0.4e-6;

/// An EKF with the states of both sensors. The barometer may be off by 0.5 m.
fn aided_ekf() -> AidedEkf {
    let covariance = start().covariance([0.5, MAG_BIAS, MAG_BIAS, MAG_BIAS]).unwrap();
    Ekf::new(start().mean(), Dense::new(covariance).unwrap()).unwrap()
}

/// An INS that can fuse everything.
fn aided_with(config: InsConfig<4>) -> AidedIns {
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
    let mut ins = Ins::new(ekf_with_extra(), start().time, config_with_extra([0.1])).unwrap();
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

    // Two wait for the gap to open over them, and the others come when it is open.
    let events = [
        baro(30_000, 0.0),
        mag(40_000, 0.0),
        gap(10_000, 100_000),
        baro(50_000, 0.0),
        mag(60_000, 0.0),
    ];
    let reports = handle_all(&mut ins, &events);
    let expected = [
        (30_000, HEIGHT, Outcome::Accepted),
        (40_000, HEADING, Outcome::Accepted),
        (50_000, HEIGHT, Outcome::Accepted),
        (60_000, HEADING, Outcome::Accepted),
    ];
    assert_eq!(summary(&reports), expected);
    assert_eq!(ins.solution().time, Micros(60_000));
    assert_eq!(handle_all(&mut ins, &[imu(110_000)]), []);
}

/// Four of each sensor can wait, however many of another there are.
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
    let order = |line: &(u64, MeasurementKind, Outcome)| (line.0, line.1 as u8);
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
    let air = "pressure in the standard atmosphere";
    for (sample, error) in [
        (height(f64::NAN), not_finite(air)),
        (height(0.0), invalid(air)),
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
    let (own, noise) = ((MAG_BIAS / horizontal).powi(2), (0.5e-6 / horizontal).powi(2));
    let gain = 1.0_f64.to_radians() / (vehicle + own + noise);
    // In 10 ms, the noise of the gyroscope adds a hundred-thousandth to the variances of the vehicle. The update
    // moves the attitude by a few thousandths, so that the axes of the bias aren't quite those from before.
    assert!((heading / (gain * vehicle) - 1.0).abs() < 1e-2, "{heading}");
    assert!((magnetometer / (gain * own) - 1.0).abs() < 1e-2, "{magnetometer}");
}

/// Without states for the magnetometer's bias, a filter would take a wrong field for a turn and be sure of it.
#[test]
fn a_field_for_a_filter_without_the_magnetometers_bias_is_refused() {
    fn with_field<const E: usize>(config: InsConfig<E>) -> InsConfig<E> {
        InsConfig {
            magnetic_field: Some(earth_field()),
            ..config
        }
    }
    let refusal = Some(NavError::Invalid {
        what: "magnetic field for a filter without a magnetometer's bias",
    });
    let time = start().time;
    assert_eq!(Ins::new(ekf(), time, with_field(config())).err(), refusal);
    let with_baro = with_field(config_with_extra([0.1]));
    assert_eq!(Ins::new(ekf_with_extra(), time, with_baro).err(), refusal);
    // These would hold the bias along forward and right only.
    let without_down: Ekf<NavState<f64, 3, 18>> = {
        let covariance = start().covariance([0.5, MAG_BIAS, MAG_BIAS]).unwrap();
        Ekf::new(start().mean(), Dense::new(covariance).unwrap()).unwrap()
    };
    let config = with_field(config_with_extra([0.1, 0.0, 0.0]));
    assert_eq!(Ins::new(without_down, time, config).err(), refusal);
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
