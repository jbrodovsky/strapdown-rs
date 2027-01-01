//! An estimator of a config with states of one's own.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::iter;
use std::path::{Path, PathBuf};

use strapdown::estimate::FilterError;
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::filter::{Filter, InflateObserved, Update};
use strapdown::estimate::gaussian::{Ekf, GaussianReport};
use strapdown::estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use strapdown::nalgebra::{Const, Matrix1, SMatrix, Vector1};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    BlockSigmas, CustomMeasurement, CustomSample, CustomUpdate, Ecef, Estimator, Fused, Geodetic, Ins,
    LatitudeLongitude, MeasurementKind, MeasurementReport, Micros, NavError, NavState, Outcome, OutsideBlock,
    OutsideStates, Position, SensorEvent, SensorSample, SensorSource, SourceId, StartBiases, StartSigmas, StartState,
    StateBlock, Vec3, WithOutside, blocks,
};
use strapdown_cli::config::{BlockRole, EstimatorConfig, EstimatorKind, LateMeasurements};
use strapdown_cli::log::{LogItem, LogWriter};
use strapdown_cli::replay::{AnyIns, OwnBlock, OwnStates};
use strapdown_cli::settings::EstimatorSettings;
use strapdown_cli::simulation::{ObservabilityReport, error_budget_of_log, observability_of_log};
use strapdown_cli::states::FilterReport;
use strapdown_physics::{
    GnssErrors, ImuErrors, PrescribedMotion, Seed, SensorErrors, SimulatedSensors, VehicleId, Weave,
};

const SONAR: SourceId = SourceId(1);
/// What the distances of the sonar are multiplied by.
const TRUE_SCALE: f64 = 1.03;

#[derive(Clone, Copy, Debug)]
struct SonarScale {
    sigma: f64,
}

impl OutsideBlock<1> for SonarScale {
    const STATES: &'static OutsideStates = &OutsideStates {
        name: "sonar scale",
        states: &[("error", "")],
    };

    fn start_covariance(&self) -> Matrix1<f64> {
        Matrix1::new(self.sigma * self.sigma)
    }

    fn process_noise(&self, interval: Time) -> Matrix1<f64> {
        Matrix1::new(1e-10 * interval.value)
    }
}

impl OwnBlock<1> for SonarScale {
    const SOURCES: &'static [SourceId] = &[SONAR];
    type Measurement = SonarRange;

    const SEEN_WITH: &'static [StateBlock] = &[StateBlock::Position];
}

/// The distance to a beacon, in metres.
#[derive(Clone, Copy, Debug)]
struct SonarRange {
    beacon: Vec3<Ecef, Position>,
    distance: f64,
}

impl<const E: usize, const N: usize, const B: u32> MeasurementModel<NavState<f64, E, N, B>> for SonarRange {
    type Z = Vector1<f64>;
}

impl<const E: usize, const N: usize, const B: u32> GaussianMeasurement<NavState<f64, E, N, B>> for SonarRange {
    fn observe(&self, state: &NavState<f64, E, N, B>) -> Vector1<f64> {
        let scale = state.outside::<1>().map_or(0.0, |scale| scale.x);
        Vector1::new((state.position - self.beacon).si().norm() * (1.0 + scale))
    }

    fn measurement_noise(&self, _: &NavState<f64, E, N, B>) -> Matrix1<f64> {
        Matrix1::new(4.0)
    }
}

impl<const E: usize, const N: usize, const B: u32> LinearizeMeasurement<NavState<f64, E, N, B>> for SonarRange {
    fn observation_jacobian(&self, state: &NavState<f64, E, N, B>) -> Result<SMatrix<f64, 1, N>, FilterError> {
        let away = (state.position - self.beacon).si().into_owned();
        let scale = state.outside::<1>().map_or(0.0, |scale| scale.x);
        let mut jacobian = SMatrix::<f64, 1, N>::zeros();
        let of_position = away.normalize() * (1.0 + scale);
        jacobian
            .fixed_view_mut::<1, 3>(0, 0)
            .copy_from(&of_position.transpose());
        if let Some(last) = jacobian.iter_mut().last() {
            *last = away.norm();
        }
        Ok(jacobian)
    }
}

impl<F> CustomMeasurement<F, f64> for SonarRange
where
    Self: MeasurementModel<F::State, Z = Vector1<f64>>,
    F: Filter + Update<Self, Report = GaussianReport<f64, Const<1>>> + InflateObserved<Self> + Clone,
{
    fn kind(&self) -> MeasurementKind {
        MeasurementKind::Custom(SONAR)
    }

    fn degrees_of_freedom(&self) -> u8 {
        1
    }

    fn check(&self) -> Result<(), NavError> {
        Ok(())
    }

    fn from_sample(sample: &CustomSample) -> Option<Self> {
        let [x, y, z, distance] = *sample.values() else {
            return None;
        };
        let beacon = Vec3::from_si(strapdown::nalgebra::Vector3::new(x, y, z));
        (sample.source() == SONAR).then_some(Self { beacon, distance })
    }

    fn fuse(&self, update: CustomUpdate<'_, F, f64>) -> Result<Fused, NavError> {
        update.with(self, &Vector1::new(self.distance))
    }
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// The start of a weave of 60 s, and what an IMU, a GNSS receiver and the sonar measure in it. After 30 s, there are no fixes.
fn drive() -> (StartState, Vec<SensorEvent>, Vec3<Ecef, Position>) {
    let place = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    let place = Geodetic::new(place, meters(100.0)).unwrap();
    let motion = PrescribedMotion::new(place, Weave::default());
    let receiver = GnssErrors {
        sky: None,
        position_ned: [1.5, 1.5, 3.0].map(meters),
        velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(1_000_000),
        first_at: Micros(500_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    };
    let (step, end) = (Micros(10_000), Micros(60_000_000));
    let mut sensors =
        SimulatedSensors::new(motion, ImuErrors::bmi088(), step, Some(receiver), end, Seed::single(7)).unwrap();
    let truth = sensors.truth();
    let start = StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: meters(2.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.2),
            tilt: Angle::new::<angle::radian>(0.02),
            heading: Angle::new::<angle::radian>(0.05),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: Length::default(),
            mag_bias: strapdown::uom::si::f64::MagneticFluxDensity::default(),
        },
    };
    let beacons = [[1500.0, 1500.0, 80.0], [3000.0, -1500.0, 90.0], [500.0, 1000.0, 100.0]];
    let mut beacons = (beacons.iter()).cycle().map(|[north, east, down]| {
        place.to_ecef() + place.ned_to_ecef() * Vec3::north_east_down::<length::meter>(*north, *east, *down)
    });
    let mut events = Vec::new();
    while let Some(event) = sensors.next().unwrap() {
        let is_fix = matches!(event.sample, SensorSample::Gnss(_));
        if !is_fix || event.measured_at < Micros(30_000_000) {
            events.push(event);
        }
        if !is_fix && event.measured_at.0.is_multiple_of(500_000) {
            let beacon = beacons.next().unwrap();
            let distance = (sensors.truth().position - beacon).si().norm() * TRUE_SCALE;
            let at = beacon.si();
            let sample = CustomSample::new(SONAR, &[at.x, at.y, at.z, distance]).unwrap();
            events.push(SensorEvent {
                measured_at: event.measured_at,
                available_at: event.measured_at,
                sample: SensorSample::Custom(sample),
            });
        }
    }
    (start, events, sensors.truth().position)
}

fn with_scale(role: BlockRole) -> EstimatorConfig {
    EstimatorConfig {
        own_states: Some(OwnStates::new(SonarScale { sigma: 0.05 }).with_role(role)),
        ..EstimatorConfig::new(EstimatorKind::Ekf)
    }
}

fn fly(ins: &mut dyn Estimator, events: &[SensorEvent]) -> Vec<MeasurementReport> {
    let mut reports = Vec::new();
    for event in events {
        ins.handle(event, &mut |report| reports.push(report)).unwrap();
    }
    reports
}

/// How many of the sonar's distances had each outcome.
fn outcomes(reports: &[MeasurementReport]) -> [usize; 3] {
    [Outcome::Accepted, Outcome::Rejected, Outcome::Unused].map(|outcome| {
        let is_one =
            |report: &&MeasurementReport| report.kind == MeasurementKind::Custom(SONAR) && report.outcome == outcome;
        reports.iter().filter(is_one).count()
    })
}

/// How far off the position is, and what the filter stated for that.
fn off(ins: &AnyIns, end: Vec3<Ecef, Position>) -> [f64; 2] {
    let solution = ins.solution();
    let stated = solution.position_covariance.si().trace().sqrt();
    [(solution.position - end).si().norm(), stated]
}

#[test]
fn the_filter_is_that_of_the_library_with_the_block() {
    const LIST: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::outside(1);
    let (start, events, _) = drive();
    let mut chosen = AnyIns::new(&with_scale(BlockRole::Estimated), &start, None).unwrap();
    let block = SonarScale { sigma: 0.05 };
    let covariance = start.covariance_with_outside::<f64, _, 1, 16, LIST>(&BlockSigmas::default(), &block);
    let filter: Ekf<NavState<f64, 1, 16, LIST>> =
        Ekf::new(start.mean_with_blocks(), Dense::new(covariance.unwrap()).unwrap()).unwrap();
    let settings = EstimatorConfig::new(EstimatorKind::Ekf).ins_config().unwrap();
    let filter = WithOutside::new(filter.with_covariance_reset(true), block);
    let mut listed: Ins<_, f64, 1, 16, SonarRange> = Ins::with_custom(filter, start.time, settings).unwrap();
    let (reports, expected) = (fly(&mut chosen, &events), fly(&mut listed, &events));
    assert_eq!(outcomes(&reports), [120, 0, 0]);
    assert_eq!(outcomes(&expected), [120, 0, 0]);
    let off = (chosen.solution().position - listed.solution().position).si().norm();
    assert!(off < 1e-6, "{off} m apart");
    let (believed, expected) = (chosen.joint_covariance(), listed.joint_covariance());
    for (believed, expected) in believed.diagonal().iter().zip(expected.diagonal().iter()) {
        assert!((believed / expected - 1.0).abs() < 1e-6, "{believed} is not {expected}");
    }
    assert_eq!(chosen.clone().solution(), chosen.solution());
    let scale = listed.state().outside::<1>().unwrap().x;
    assert!((scale - TRUE_SCALE + 1.0).abs() < 2e-3, "{scale}");
}

#[test]
fn the_block_is_what_makes_the_sensor_of_use() {
    let (start, events, end) = drive();
    let error = |config: &EstimatorConfig| {
        let mut ins = AnyIns::new(config, &start, None).unwrap();
        let reports = fly(&mut ins, &events);
        (off(&ins, end), outcomes(&reports))
    };
    let ([with, stated], all) = error(&with_scale(BlockRole::Estimated));
    let ([without, stated_without], none) = error(&EstimatorConfig::new(EstimatorKind::Ekf));
    assert_eq!((all, none), ([120, 0, 0], [0, 0, 120]));
    assert!(
        with < 2.0 * stated && 2.0 * stated < stated_without,
        "{with} {stated} {stated_without}"
    );
    assert!(without > 2.0 * with, "{without}");
    assert_eq!(
        error(&with_scale(BlockRole::LeftOut)),
        ([without, stated_without], none)
    );
    // As uncertain as at the start, the scale leaves little of a distance.
    let ([_, considered], _) = error(&with_scale(BlockRole::Considered));
    assert!(considered > stated, "{considered}");
}

#[test]
fn every_way_with_late_measurements_takes_the_sensor() {
    let (start, events, end) = drive();
    // A delayed filter hasn't got to the last one yet.
    for (late_measurements, fused) in [
        (LateMeasurements::Rollback, 120),
        (LateMeasurements::DelayedHorizon, 119),
    ] {
        let config = EstimatorConfig {
            late_measurements,
            ..with_scale(BlockRole::Estimated)
        };
        let mut ins = AnyIns::new(&config, &start, None).unwrap();
        let mut reports = fly(&mut ins, &events);
        ins.finish(&mut |report| reports.push(report)).unwrap();
        assert_eq!(outcomes(&reports), [fused, 0, 0]);
        let [off, stated] = off(&ins, end);
        assert!(off < 2.0 * stated, "{off} {stated}");
    }
}

#[test]
fn the_list_of_states_has_the_block() {
    let report = FilterReport::of(&with_scale(BlockRole::Considered)).unwrap();
    let state = report.states.last().unwrap();
    assert_eq!(
        (state.index, state.block, state.component),
        (15, "sonar scale", "error")
    );
    assert!(state.considered && report.states.iter().filter(|state| state.considered).count() == 1);
    let sonar = report.measurements.iter().find(|seen| seen.name == "custom").unwrap();
    assert_eq!(sonar.shows, [0, 1, 2, 15]);
    let without = FilterReport::of(&with_scale(BlockRole::LeftOut)).unwrap();
    assert_eq!(
        without,
        FilterReport::of(&EstimatorConfig::new(EstimatorKind::Ekf)).unwrap()
    );
}

#[test]
fn only_an_ekf_can_have_states_of_ones_own() {
    let config = EstimatorConfig {
        kind: EstimatorKind::Ukf,
        ..with_scale(BlockRole::Estimated)
    };
    let refusal = AnyIns::new(&config, &drive().0, None).unwrap_err().to_string();
    assert!(
        refusal.contains("only `kind = \"ekf\"` can choose its blocks"),
        "{refusal}"
    );
}

#[test]
fn equal_states_have_the_same_settings_and_role() {
    let of = |sigma| OwnStates::new(SonarScale { sigma });
    assert_eq!(of(0.05), of(0.05));
    assert_ne!(of(0.05), of(0.06));
    assert_ne!(of(0.05), of(0.05).with_role(BlockRole::Considered));
}

#[test]
fn the_settings_of_the_filter_name_them() {
    let own = |config: &EstimatorConfig| EstimatorSettings::of(config).unwrap().own_states;
    let considered = own(&with_scale(BlockRole::Considered)).unwrap();
    assert_eq!((considered.name, considered.states), ("sonar scale", 1));
    assert!(considered.is_considered);
    assert!(!own(&with_scale(BlockRole::Estimated)).unwrap().is_considered);
    assert_eq!(own(&with_scale(BlockRole::LeftOut)), None);
    assert_eq!(own(&EstimatorConfig::new(EstimatorKind::Ekf)), None);
}

/// The log of the [`drive`], in a file with this `name`.
fn log_of_the_drive(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let (start, events, _) = drive();
    let mut writer = LogWriter::create(&path).unwrap();
    let items = events.into_iter().map(LogItem::Event);
    for item in iter::once(LogItem::Start(start)).chain(items) {
        writer.write(VehicleId::default(), &item).unwrap();
    }
    writer.finish().unwrap();
    path
}

#[test]
fn a_log_shows_the_scale_of_its_sonar() {
    let log = log_of_the_drive("observed_sonar.mcap");
    let estimators = [BlockRole::Estimated, BlockRole::Considered, BlockRole::LeftOut].map(with_scale);
    let reports = observability_of_log(&log, None, &estimators).unwrap();
    let scale = |report: &ObservabilityReport| {
        let found = report.states.iter().find(|state| state.name() == "sonar scale error");
        found.map(|state| (state.at_the_start, state.left_at_the_end()))
    };
    let found: Vec<_> = reports.iter().map(scale).collect();
    let (at_the_start, left) = found[0].unwrap();
    assert!((at_the_start - 5.0).abs() < 1e-9 && left < 0.1, "{found:?}");
    let (_, considered) = found[1].unwrap();
    assert!((considered / left - 1.0).abs() < 0.05, "{found:?}");
    assert_eq!(found[2], None);
}

#[test]
fn states_of_ones_own_have_no_budget() {
    let log = log_of_the_drive("budgeted_sonar.mcap");
    let every = Time::new::<strapdown::uom::si::time::second>(10.0);
    let errors = SensorErrors::new(ImuErrors::bmi088());
    let budget = |role| error_budget_of_log(&log, None, &[with_scale(role)], &errors, every);
    let refusal = budget(BlockRole::Estimated).unwrap_err().to_string();
    assert!(refusal.contains("own_states: nothing says how large"), "{refusal}");
    assert!(budget(BlockRole::LeftOut).is_ok());
}
