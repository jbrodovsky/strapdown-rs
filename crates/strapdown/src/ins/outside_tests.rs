//! How an [`Ins`] deals with fixes that aren't from GNSS, and with measurements that this library doesn't know.

use std::vec::Vec;

use estimate::FilterError;
use estimate::covariance::{Covariance as _, Dense};
use estimate::filter::{Filter, InflateObserved, Predict, Update};
use estimate::gaussian::{Ekf, GaussianReport, Ukf};
use estimate::manifold::Manifold;
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Const, RealField, SMatrix, SVector, Vector3};
use uom::si::{length, velocity};

use super::tests::{
    EkfIns, State, Unreliable, both, config, ekf, event, fix, gap, gnss, handle_all, imu, ins_with, moving, snapshot,
    start, summary, try_handle,
};
use super::{CustomMeasurement, CustomUpdate, Fused, Ins, InsConfig, NoCustom};
use crate::state::{narrow, wide};
use crate::{
    Body, Covariance, CustomSample, EcefPoint, Estimator, FixVelocity, GateConfig, GnssFix, InsFilter, MeasurementKind,
    MeasurementReport, Micros, Motion, NavError, NavState, NavState15, Outcome, Position, PositionFix, PositionModel,
    SensorEvent, SensorSample, SourceId, Vec3, VelocityFix, VelocityModel,
};

const MAP: SourceId = SourceId(3);
const CAMERA: SourceId = SourceId(200);
const SHOWN_BY_MAP: MeasurementKind = MeasurementKind::Position(MAP);
const SHOWN_BY_CAMERA: MeasurementKind = MeasurementKind::Velocity(CAMERA);

fn lever_arm() -> Vec3<Body, Position> {
    Vec3::forward_right_down::<length::meter>(-0.5, 0.2, 0.4)
}

/// A position of the vehicle at rest, `offset` metres off along each Earth-fixed axis.
fn position_fix(offset: f64) -> PositionFix {
    PositionFix {
        source: MAP,
        position: start().position
            + start().attitude * lever_arm()
            + Vec3::earth_fixed::<length::meter>(offset, -offset, offset),
        covariance: Covariance::from_standard_deviations::<length::meter>([2.0, 3.0, 4.0]),
        lever_arm: lever_arm(),
        is_reference: false,
    }
}

/// A velocity of the vehicle at rest, `offset` m/s off along each axis.
fn velocity_fix(offset: f64) -> VelocityFix {
    VelocityFix {
        source: CAMERA,
        velocity: Vec3::north_east_down::<velocity::meter_per_second>(offset, -offset, offset),
        covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1, 0.2, 0.3]),
        lever_arm: lever_arm(),
    }
}

fn map(at: u64, offset: f64) -> SensorEvent {
    event(at, SensorSample::Position(position_fix(offset)))
}

fn camera(at: u64, offset: f64) -> SensorEvent {
    event(at, SensorSample::Velocity(velocity_fix(offset)))
}

/// They are fused with the models of a fix, at their own time and with their own lever arm.
#[test]
fn other_fixes_are_fused_as_by_hand() {
    let (a, b) = (moving(0), moving(1));
    let mut ins = ins_with(config());
    let events = [
        event(10_000, SensorSample::Imu(a)),
        map(14_000, 0.5),
        camera(14_000, 0.05),
        event(20_000, SensorSample::Imu(b)),
    ];
    let reports = handle_all(&mut ins, &events);
    let expected = [SHOWN_BY_MAP, SHOWN_BY_CAMERA].map(|kind| (14_000, kind, Outcome::Accepted));
    assert_eq!(summary(&reports), expected);
    assert!(reports.iter().all(|report| report.degrees_of_freedom == 3));

    let mut by_hand = ekf();
    by_hand.predict(&config().noise, &Motion::corrected(None, &a)).unwrap();
    let (before, _) = Motion::corrected(Some(&a), &b).split(0.4);
    by_hand.predict(&config().noise, &before).unwrap();
    let position = position_fix(0.5);
    let as_gnss = GnssFix {
        position: position.position,
        position_covariance: position.covariance,
        has_height: true,
        velocity: FixVelocity::None,
    };
    let model = PositionModel::new(&as_gnss, lever_arm()).unwrap();
    let nis = by_hand
        .update(&model, &EcefPoint::new(position.position))
        .unwrap()
        .nis();
    assert!(reports[0].nis.is_some_and(|reported| (reported - nis).abs() < 1e-9));
    let velocity = velocity_fix(0.05);
    let to_ecef = crate::Geodetic::from_ecef(&position.position).unwrap().ned_to_ecef();
    let rate = b.angle / b.interval.as_time();
    let model = VelocityModel::of_other(&position.position, &velocity.covariance, lever_arm(), rate).unwrap();
    let nis = by_hand
        .update(&model, (to_ecef * velocity.velocity).si())
        .unwrap()
        .nis();
    // The axes at the fix are a few metres from those at the vehicle.
    assert!(reports[1].nis.is_some_and(|reported| (reported - nis).abs() < 1e-5));
    assert!(ins.state().boxminus(by_hand.belief().mean()).amax() < 1e-6);
    assert!((ins.covariance() - by_hand.belief().covariance().dense()).amax() < 1e-8);
}

/// However often it comes, a wrong position never gets in, and it doesn't make the filter less sure. That of GNSS does both.
#[test]
fn an_other_fix_that_is_wrong_changes_nothing() {
    for wrong in [map(0, 500.0), camera(0, 50.0)] {
        let mut ins = ins_with(config());
        let before = snapshot(&ins);
        for _ in 0..20 {
            let reports = handle_all(&mut ins, &[wrong]);
            assert_eq!(reports.len(), 1);
            assert_eq!(reports[0].outcome, Outcome::Rejected);
            assert!(reports[0].nis.is_some_and(|nis| nis > 16.3));
        }
        assert_eq!(snapshot(&ins), before);
        // Nor does it use up the patience with GNSS, or the other way round.
        let far = GnssFix {
            velocity: FixVelocity::None,
            ..fix(500.0)
        };
        let outcomes: Vec<_> = (0..5)
            .flat_map(|_| handle_all(&mut ins, &[wrong, event(0, SensorSample::Gnss(far))]))
            .filter(|report| report.kind == MeasurementKind::GnssPosition)
            .map(|report| report.outcome)
            .collect();
        assert_eq!(outcomes[..4], [Outcome::Rejected; 4]);
        assert_eq!(outcomes[4], Outcome::Forced);
    }
}

/// It has the way back that GNSS has. Neither GNSS nor a source that is no reference counts towards it, or the other way
/// round.
#[test]
fn a_reference_that_disagrees_for_long_brings_the_filter_over() {
    let mut ins = ins_with(config());
    let reference = PositionFix {
        source: SourceId(9),
        is_reference: true,
        ..position_fix(500.0)
    };
    let reference = event(0, SensorSample::Position(reference));
    let far_gnss = GnssFix {
        velocity: FixVelocity::None,
        ..fix(500.0)
    };
    for _ in 0..4 {
        let reports = handle_all(&mut ins, &[map(0, 500.0), reference]);
        assert!(reports.iter().all(|report| report.outcome == Outcome::Rejected));
    }
    let reports = handle_all(&mut ins, &[event(0, SensorSample::Gnss(far_gnss)), reference]);
    let outcomes: Vec<_> = reports.iter().map(|report| report.outcome).collect();
    assert_eq!(outcomes, [Outcome::Rejected, Outcome::Forced]);
    let error = ins.solution().position - (start().position + Vec3::earth_fixed::<length::meter>(500.0, -500.0, 500.0));
    assert!(error.si().norm() < 20.0, "{error:?}");
    let reports = handle_all(&mut ins, &[map(0, 500.0)]);
    assert_eq!(reports[0].outcome, Outcome::Accepted);
}

#[test]
fn without_a_gate_an_other_fix_always_gets_in() {
    let mut ins = ins_with(InsConfig { gate: None, ..config() });
    let reports = handle_all(&mut ins, &[map(0, 500.0), camera(0, 50.0)]);
    assert!(reports.iter().all(|report| report.outcome == Outcome::Accepted));
}

#[test]
fn an_other_fix_that_is_late_or_one_too_many_is_unused() {
    let mut ins = ins_with(config());
    handle_all(&mut ins, &[imu(10_000)]);
    let before = snapshot(&ins);
    for late in [map(9_999, 0.0), camera(9_999, 0.0)] {
        let reports = handle_all(&mut ins, &[late]);
        assert_eq!((reports[0].outcome, reports[0].nis), (Outcome::Unused, None));
    }
    assert_eq!(snapshot(&ins), before);
    // Four of each kind wait, and leave room for the others.
    for at in 11_000..15_000 {
        if at % 1_000 == 0 {
            assert_eq!(handle_all(&mut ins, &[map(at, 0.1), camera(at, 0.0), gnss(at)]), []);
        }
    }
    let dropped = handle_all(&mut ins, &[map(15_000, 0.1), camera(15_000, 0.0)]);
    let expected = [SHOWN_BY_MAP, SHOWN_BY_CAMERA].map(|kind| (15_000, kind, Outcome::Unused));
    assert_eq!(summary(&dropped), expected);
    let reports = handle_all(&mut ins, &[imu(20_000)]);
    assert_eq!(reports.len(), 16);
    assert!(reports.iter().all(|report| report.outcome == Outcome::Accepted));
}

#[test]
fn an_other_fix_with_bad_numbers_is_refused_by_name() {
    let (position, velocity) = (position_fix(0.0), velocity_fix(0.0));
    let nan = f64::NAN;
    let singular = SMatrix::from_diagonal(&Vector3::new(1.0, 1.0, 0.0));
    let positions = [
        (
            PositionFix {
                position: Vec3::from_si(Vector3::new(nan, 0.0, 0.0)),
                ..position
            },
            NavError::NonFinite { what: "position fix" },
        ),
        (
            PositionFix {
                covariance: Covariance::from_si(SMatrix::repeat(nan)),
                ..position
            },
            NavError::NonFinite {
                what: "position fix covariance",
            },
        ),
        // It has no height, and an INS needs one.
        (
            PositionFix {
                covariance: Covariance::from_standard_deviations::<length::meter>([1.0, 1.0, f64::INFINITY]),
                ..position
            },
            NavError::NonFinite {
                what: "position fix covariance",
            },
        ),
        (
            PositionFix {
                covariance: Covariance::from_si(singular),
                ..position
            },
            NavError::Invalid {
                what: "position fix covariance",
            },
        ),
        (
            PositionFix {
                lever_arm: Vec3::from_si(Vector3::new(0.0, nan, 0.0)),
                ..position
            },
            NavError::NonFinite {
                what: "position fix lever arm",
            },
        ),
        (
            PositionFix {
                position: Vec3::zeros(),
                ..position
            },
            NavError::NearEarthCentre,
        ),
    ]
    .map(|(fix, error)| (SensorSample::Position(fix), error));
    let velocities = [
        (
            VelocityFix {
                velocity: Vec3::from_si(Vector3::new(0.0, 0.0, nan)),
                ..velocity
            },
            NavError::NonFinite { what: "velocity fix" },
        ),
        (
            VelocityFix {
                covariance: Covariance::from_si(singular),
                ..velocity
            },
            NavError::Invalid {
                what: "velocity fix covariance",
            },
        ),
        (
            VelocityFix {
                lever_arm: Vec3::from_si(Vector3::new(0.0, nan, 0.0)),
                ..velocity
            },
            NavError::NonFinite {
                what: "velocity fix lever arm",
            },
        ),
    ]
    .map(|(fix, error)| (SensorSample::Velocity(fix), error));
    let mut ins = ins_with(config());
    let before = snapshot(&ins);
    for (sample, error) in positions.into_iter().chain(velocities) {
        for at in [0, 5_000] {
            assert_eq!(try_handle(&mut ins, &event(at, sample)), (Vec::new(), Err(error)));
        }
    }
    assert_eq!(snapshot(&ins), before);
}

#[test]
fn a_failed_update_with_an_other_fix_is_reported() {
    let error = FilterError::NotPositiveDefinite;
    for sample in [map(0, 0.0), camera(0, 0.0)] {
        let mut ins = Unreliable::ins(&[Some(error)]);
        let (reports, result) = try_handle(&mut ins, &sample);
        assert_eq!(result, Err(NavError::Filter(error)));
        assert_eq!((reports.len(), reports[0].outcome), (1, Outcome::Unused));
    }
}

/// The first `M` coordinates of the position: a measurement of `M` numbers that another crate might have.
#[derive(Clone, Copy, Debug)]
struct Coordinates<const M: usize> {
    measured: SVector<f64, M>,
    sigma: f64,
    /// What it says that it has.
    stated: u8,
    /// Whether it finds out that it shows nothing.
    is_empty: bool,
}

impl<const M: usize> Coordinates<M> {
    /// Of the vehicle at rest, each `offset` metres off.
    fn new(offset: f64) -> Self {
        let position = start().position;
        Self {
            measured: SVector::from_fn(|row, _| position.si()[row] + offset),
            sigma: 2.0,
            stated: u8::try_from(M).unwrap(),
            is_empty: false,
        }
    }
}

/// The model takes the measured numbers off, so that an `f32` filter doesn't round them.
impl<T: RealField + Copy, const E: usize, const N: usize, const M: usize> MeasurementModel<NavState<T, E, N>>
    for Coordinates<M>
{
    type Z = SVector<T, M>;
}

impl<T: RealField + Copy, const E: usize, const N: usize, const M: usize> GaussianMeasurement<NavState<T, E, N>>
    for Coordinates<M>
{
    fn observe(&self, state: &NavState<T, E, N>) -> SVector<T, M> {
        SVector::from_fn(|row, _| narrow(state.position.si()[row] - self.measured[row]))
    }

    fn measurement_noise(&self, _: &NavState<T, E, N>) -> SMatrix<T, M, M> {
        SMatrix::identity() * narrow::<T>(self.sigma * self.sigma)
    }
}

impl<T: RealField + Copy, const E: usize, const N: usize, const M: usize> LinearizeMeasurement<NavState<T, E, N>>
    for Coordinates<M>
{
    fn observation_jacobian(&self, _: &NavState<T, E, N>) -> Result<SMatrix<T, M, N>, FilterError> {
        Ok(SMatrix::identity())
    }
}

const BEACON: MeasurementKind = MeasurementKind::Custom(SourceId(9));
const BAD: NavError = NavError::Invalid { what: "coordinates" };

/// For every filter that can update with it.
impl<F, T> CustomMeasurement<F, T> for Coordinates<2>
where
    F: Update<Self, Report = GaussianReport<T, Const<2>>> + InflateObserved<Self> + Clone,
    T: RealField + Copy,
    Self: MeasurementModel<F::State, Z = SVector<T, 2>>,
{
    fn kind(&self) -> MeasurementKind {
        BEACON
    }

    fn degrees_of_freedom(&self) -> u8 {
        self.stated
    }

    fn check(&self) -> Result<(), NavError> {
        if self.sigma > 0.0 { Ok(()) } else { Err(BAD) }
    }

    fn from_sample(sample: &CustomSample) -> Option<Self> {
        let [north, east, sigma] = *sample.values() else {
            return None;
        };
        let is_ours = sample.source() == SourceId(9);
        let measured = Self::new(0.0).measured + SVector::from([north, east]);
        is_ours.then_some(Self {
            measured,
            sigma,
            ..Self::new(0.0)
        })
    }

    fn fuse(&self, update: CustomUpdate<'_, F, T>) -> Result<Fused, NavError> {
        if self.is_empty {
            return Ok(update.skip());
        }
        update.with(self, &SVector::zeros())
    }
}

type BeaconIns = Ins<Ekf<State>, f64, 0, 15, Coordinates<2>>;

fn beacon_ins() -> BeaconIns {
    Ins::with_custom(ekf(), start().time, config()).unwrap()
}

/// Hands `measurement` in and returns what was reported, with the result.
fn hand_in<F: InsFilter<f64, 0, 15>, X: CustomMeasurement<F, f64>>(
    ins: &mut Ins<F, f64, 0, 15, X>,
    at: u64,
    measurement: X,
) -> (Vec<MeasurementReport>, Result<(), NavError>) {
    let mut reports = Vec::new();
    let result = ins.handle_custom(Micros(at), measurement, &mut |report| reports.push(report));
    (reports, result)
}

#[test]
fn a_custom_measurement_is_fused_at_its_own_time() {
    let mut ins = beacon_ins();
    handle_all(&mut ins, &[imu(10_000)]);
    let measurement = Coordinates::new(1.0);
    assert_eq!(hand_in(&mut ins, 14_000, measurement), (Vec::new(), Ok(())));
    let reports = handle_all(&mut ins, &[imu(20_000)]);
    assert_eq!(summary(&reports), [(14_000, BEACON, Outcome::Accepted)]);
    assert_eq!((reports[0].degrees_of_freedom, ins.filter_time()), (2, Micros(14_000)));

    // The same IMU data, split by hand.
    let SensorSample::Imu(whole) = imu(20_000).sample else {
        panic!("an IMU sample");
    };
    let mut filter = ekf();
    let first = Motion::corrected(None, &whole);
    let (second, _) = Motion::corrected(Some(&whole), &whole).split(0.4);
    filter.predict(&config().noise, &first).unwrap();
    filter.predict(&config().noise, &second).unwrap();
    let report = filter.update(&measurement, &SVector::zeros()).unwrap();
    assert!(reports[0].nis.is_some_and(|nis| (nis - report.nis()).abs() < 1e-9));
    assert!(ins.state().boxminus(filter.belief().mean()).amax() < 1e-8);
    assert!((ins.covariance() - filter.belief().covariance().dense()).amax() < 1e-10);
}

fn sample_of(source: u8, values: &[f64]) -> SensorSample {
    SensorSample::Custom(CustomSample::new(SourceId(source), values).unwrap())
}

#[test]
fn a_custom_sample_is_fused_as_the_measurement_that_is_read_from_it() {
    let mut by_hand = beacon_ins();
    let (expected, _) = hand_in(&mut by_hand, 0, Coordinates::new(1.0));
    let mut ins = beacon_ins();
    let sigma = Coordinates::<2>::new(1.0).sigma;
    let reports = handle_all(&mut ins, &[event(0, sample_of(9, &[1.0, 1.0, sigma]))]);
    assert_eq!((reports, ins.state()), (expected, by_hand.state()));

    // One that can't be read, and one whose numbers are bad.
    let reports = handle_all(&mut ins, &[event(0, sample_of(8, &[1.0, 1.0, sigma]))]);
    let unused = (0, MeasurementKind::Custom(SourceId(8)), Outcome::Unused);
    assert_eq!(
        (summary(&reports), reports[0].degrees_of_freedom),
        ([unused].to_vec(), 3)
    );
    let (reports, result) = try_handle(&mut ins, &event(0, sample_of(9, &[1.0, 1.0, 0.0])));
    assert_eq!((reports, result), (Vec::new(), Err(BAD)));
}

#[test]
fn an_ins_without_custom_measurements_leaves_a_custom_sample_out() {
    let mut ins = ins_with(config());
    let before = (ins.state(), ins.covariance());
    let reports = handle_all(&mut ins, &[event(0, sample_of(9, &[1.0]))]);
    assert_eq!(summary(&reports), [(0, BEACON, Outcome::Unused)]);
    assert_eq!((ins.state(), ins.covariance()), before);
}

#[test]
fn a_custom_measurement_passes_a_gate_with_no_way_back() {
    let mut ins = beacon_ins();
    let (state, covariance) = (ins.state(), ins.covariance());
    for _ in 0..20 {
        let (reports, result) = hand_in(&mut ins, 0, Coordinates::new(100.0));
        assert_eq!(
            (summary(&reports), result),
            ([(0, BEACON, Outcome::Rejected)].to_vec(), Ok(()))
        );
        // The limit for two numbers and a probability of 0.999.
        assert!(reports[0].nis.is_some_and(|nis| nis > 13.8));
    }
    assert_eq!((ins.state(), ins.covariance()), (state, covariance));
    let ungated = InsConfig { gate: None, ..config() };
    let mut ins: BeaconIns = Ins::with_custom(ekf(), start().time, ungated).unwrap();
    let (reports, _) = hand_in(&mut ins, 0, Coordinates::new(100.0));
    assert_eq!(reports[0].outcome, Outcome::Accepted);
}

#[test]
fn a_custom_measurement_waits_in_a_gap_and_leaves_room_for_others() {
    let mut ins = beacon_ins();
    handle_all(&mut ins, &[imu(10_000), gap(10_000, 50_000)]);
    for at in [20_000, 25_000, 30_000, 35_000] {
        assert_eq!(hand_in(&mut ins, at, Coordinates::new(0.0)).0, []);
    }
    let (dropped, _) = hand_in(&mut ins, 40_000, Coordinates::new(0.0));
    assert_eq!(summary(&dropped), [(40_000, BEACON, Outcome::Unused)]);
    assert_eq!(dropped[0].degrees_of_freedom, 2);
    let reports = handle_all(&mut ins, &[gnss(30_000), imu(60_000)]);
    let accepted = |at| (at, BEACON, Outcome::Accepted);
    let expected = [
        &[accepted(20_000), accepted(25_000), accepted(30_000)][..],
        &both(30_000, Outcome::Accepted),
        &[accepted(35_000)],
    ];
    assert_eq!(summary(&reports), expected.concat());
    let (late, result) = hand_in(&mut ins, 59_000, Coordinates::new(0.0));
    assert_eq!(
        (summary(&late), result),
        ([(59_000, BEACON, Outcome::Unused)].to_vec(), Ok(()))
    );
}

#[test]
fn a_custom_measurement_that_cannot_be_used_changes_nothing() {
    let good = Coordinates::new(0.0);
    let mut ins = beacon_ins();
    let before = (ins.state(), ins.covariance());
    let bad = Coordinates { sigma: 0.0, ..good };
    assert_eq!(hand_in(&mut ins, 0, bad), (Vec::new(), Err(BAD)));
    let empty = Coordinates { is_empty: true, ..good };
    let (reports, result) = hand_in(&mut ins, 0, empty);
    assert_eq!(
        (summary(&reports), result),
        ([(0, BEACON, Outcome::Unused)].to_vec(), Ok(()))
    );
    let mislabeled = Coordinates { stated: 3, ..good };
    let (reports, result) = hand_in(&mut ins, 0, mislabeled);
    let what = "degrees of freedom of a custom measurement";
    assert_eq!(result, Err(NavError::Invalid { what }));
    assert_eq!(summary(&reports), [(0, BEACON, Outcome::Unused)]);
    assert_eq!((ins.state(), ins.covariance()), before);
}

/// One that waits fails in the call that would have fused it, which still takes in its own event.
#[test]
fn a_custom_measurement_that_fails_later_is_reported_then() {
    let error = FilterError::NotPositiveDefinite;
    let filter = Unreliable::new(ekf(), &[Some(error)]);
    let mut ins = Ins::<_, f64, 0, 15, Coordinates<2>>::with_custom(filter, start().time, config()).unwrap();
    assert_eq!(hand_in(&mut ins, 4_000, Coordinates::new(0.0)), (Vec::new(), Ok(())));
    let (reports, result) = try_handle(&mut ins, &imu(10_000));
    assert_eq!(result, Err(NavError::Filter(error)));
    assert_eq!(summary(&reports), [(4_000, BEACON, Outcome::Unused)]);
    assert_eq!(ins.solution().time, Micros(10_000));
}

#[test]
fn a_custom_measurement_works_with_every_filter_and_scalar() {
    fn settled<F: InsFilter<T, 0, 15>, T: RealField + Copy>(filter: F) -> [f64; 2]
    where
        Coordinates<2>: CustomMeasurement<F, T>,
    {
        let mut ins = Ins::<_, T, 0, 15, _>::with_custom(filter, start().time, config()).unwrap();
        for _ in 0..50 {
            let accepted = &mut |report: MeasurementReport| assert_eq!(report.outcome, Outcome::Accepted);
            ins.handle_custom(Micros(0), Coordinates::<2>::new(1.0), accepted)
                .unwrap();
        }
        let moved = ins.state().position - start().position;
        assert!(wide(ins.covariance()[(0, 0)]) < 0.1);
        [moved.si().x, moved.si().y]
    }
    let covariance = || Dense::new(start().covariance().unwrap()).unwrap();
    let double = settled(Ekf::<NavState15<f64>>::new(start().mean(), covariance()).unwrap());
    let unscented = settled(Ukf::<NavState15<f64>>::new(start().mean(), covariance()).unwrap());
    let covariance = Dense::new(start().covariance().unwrap()).unwrap();
    let single = settled(Ekf::<NavState15<f32>>::new(start().mean(), covariance).unwrap());
    for moved in [double, unscented, single] {
        assert!(moved.iter().all(|moved| (0.9..1.0).contains(moved)), "{moved:?}");
    }
}

/// What a sensor off the centre of the vehicle needs for its model.
#[test]
fn a_custom_measurement_sees_the_state_and_the_rate() {
    #[derive(Clone, Copy, Debug)]
    struct Look;

    impl CustomMeasurement<Ekf<State>, f64> for Look {
        fn kind(&self) -> MeasurementKind {
            BEACON
        }

        fn degrees_of_freedom(&self) -> u8 {
            1
        }

        fn check(&self) -> Result<(), NavError> {
            Ok(())
        }

        fn fuse(&self, update: CustomUpdate<'_, Ekf<State>, f64>) -> Result<Fused, NavError> {
            let is_right = update.gyro_rate() == moving(1).angle / moving(1).interval.as_time()
                && update.state() != start().mean();
            if is_right { Ok(update.skip()) } else { Err(BAD) }
        }
    }

    let mut ins: Ins<_, _, 0, 15, Look> = Ins::with_custom(ekf(), start().time, config()).unwrap();
    handle_all(&mut ins, &[event(10_000, SensorSample::Imu(moving(1)))]);
    assert_eq!(hand_in(&mut ins, 10_000, Look).1, Ok(()));
}

/// Each dimension has the limit of its own chi-squared distribution.
#[test]
fn every_dimension_up_to_six_has_its_gate() {
    let mut gates = super::gates::Gates::<f64>::new(&GateConfig::default()).unwrap().others;
    let limits = [
        gates.for_dimension::<1>().threshold(),
        gates.for_dimension::<2>().threshold(),
        gates.for_dimension::<3>().threshold(),
        gates.for_dimension::<4>().threshold(),
        gates.for_dimension::<5>().threshold(),
        gates.for_dimension::<6>().threshold(),
    ];
    let from_a_table = [10.828, 13.816, 16.266, 18.467, 20.515, 22.458];
    for (limit, expected) in limits.into_iter().zip(from_a_table) {
        assert!((limit - expected).abs() < 1e-3, "{limit} {expected}");
    }
}

/// Who has no custom measurement pays nothing for it.
#[test]
fn an_ins_without_custom_measurements_is_no_larger_for_them() {
    let plain = size_of::<EkfIns>();
    assert_eq!(plain, size_of::<Ins<Ekf<State>, f64, 0, 15, NoCustom>>());
    let mut custom = beacon_ins();
    let mut ins = ins_with(config());
    for event in [imu(10_000), gnss(14_000), imu(20_000)] {
        handle_all(&mut custom, &[event]);
        handle_all(&mut ins, &[event]);
    }
    assert_eq!((custom.state(), custom.covariance()), (ins.state(), ins.covariance()));
}
