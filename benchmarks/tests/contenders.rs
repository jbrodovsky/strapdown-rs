//! The contenders of the head-to-head comparison, on simulated drives whose truth is known.

use std::fs;
use std::path::{Path, PathBuf};

use strapdown::nalgebra::{Matrix3, UnitQuaternion};
use strapdown::{
    Body, Estimator, Geodetic, Micros, NavError, NavSolution, Rot, SensorEvent, SensorSample, SensorSource,
    StartSigmas, StartState, Vec3,
};
use strapdown_benchmarks::contenders::{CONTENDERS, Contender, Navigator, Start, Tuning};
use strapdown_benchmarks::harness::{Score, score};
use strapdown_cli::log::{LogItem, LogWriter};
use strapdown_cli::score::Withhold;
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, SimulatedSensors, Trajectory, Weave};

const SECOND: u64 = 1_000_000;
/// The time between IMU samples: 10 ms.
const STEP: Micros = Micros(10_000);

/// How well the start is known.
const SIGMAS: StartSigmas = StartSigmas {
    position: 2.0,
    velocity: 0.2,
    tilt: 0.02,
    heading: 0.05,
    accel_bias: 0.05,
    gyro_bias: 2e-3,
};

/// A receiver like a phone's: a fix a second, each 4 ms after an IMU sample.
const RECEIVER: GnssErrors = GnssErrors {
    position_ned: [2.0, 2.0, 3.0],
    velocity_ned: [0.2, 0.2, 0.3],
    interval: Micros(SECOND),
    first_at: Micros(1_004_000),
    lever_arm: Vec3::new(0.0, 0.0, 0.0),
};

const fn origin() -> Geodetic {
    Geodetic::from_degrees(45.0, 10.0, 100.0)
}

fn weave() -> PrescribedMotion<Weave> {
    PrescribedMotion::new(origin(), Weave::default())
}

/// A recording: the true start, and what the sensors report from there.
#[derive(Clone)]
struct Drive {
    start: StartState,
    events: Vec<SensorEvent>,
}

/// `seconds` of `motion` with the noise of a good IMU.
fn drive<M: Trajectory>(motion: PrescribedMotion<M>, receiver: GnssErrors, seconds: u64) -> Drive {
    let duration = Micros(seconds * SECOND);
    let mut sensors = SimulatedSensors::new(motion, ImuErrors::BMI088, STEP, Some(receiver), duration, 7).unwrap();
    let truth = sensors.truth();
    let start = StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        sigmas: SIGMAS,
    };
    let mut events = Vec::new();
    while let Ok(Some(event)) = sensors.next() {
        events.push(event);
    }
    Drive { start, events }
}

impl Drive {
    /// The same drive with the IMU mounted differently: `mount` turns its old axes into the new ones.
    fn mounted(mut self, mount: UnitQuaternion<f64>) -> Self {
        let mount: Rot<Body, Body> = Rot::from_raw(mount);
        self.start.attitude = self.start.attitude * mount.inverse();
        for event in &mut self.events {
            if let SensorSample::Imu(increment) = &mut event.sample {
                increment.angle = mount * increment.angle;
                increment.velocity = mount * increment.velocity;
            }
        }
        self
    }

    /// Writes the drive to a log with this name. Each test needs its own.
    fn write(&self, name: &str) -> PathBuf {
        let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("contenders");
        fs::create_dir_all(&folder).unwrap();
        let path = folder.join(format!("{name}.mcap"));
        let mut log = LogWriter::create(&path).unwrap();
        log.write(&LogItem::Start(self.start)).unwrap();
        for event in &self.events {
            log.write(&LogItem::Event(*event)).unwrap();
        }
        log.finish().unwrap();
        path
    }
}

/// The middle one of `values`.
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// The horizontal distance of `solution` from the truth of `motion` at its time, in metres.
fn horizontal_error<M: Trajectory>(solution: &NavSolution, motion: &PrescribedMotion<M>) -> f64 {
    let truth = motion.truth(solution.time).position;
    let to_ned = Geodetic::from_ecef(&truth).unwrap().ned_to_ecef().inverse();
    let error = to_ned * (solution.position - truth);
    error.raw().x.hypot(error.raw().y)
}

/// A contender with its documented defaults, at the start of `drive`.
fn started(contender: &Contender, drive: &Drive) -> Box<dyn Navigator> {
    (contender.start)(&drive.start, &contender.documented_defaults).unwrap()
}

/// The solution after each IMU sample of `drive`.
fn solutions(contender: &Contender, drive: &Drive) -> Vec<NavSolution> {
    let mut navigator = started(contender, drive);
    let mut solutions = Vec::new();
    for event in &drive.events {
        navigator.handle(event, &mut |_| {}).unwrap();
        if matches!(event.sample, SensorSample::Imu(_)) {
            solutions.push(navigator.solution());
        }
    }
    solutions
}

#[test]
fn each_contender_tracks_a_clean_simulated_run() {
    let drive = drive(weave(), RECEIVER, 300);
    for contender in &CONTENDERS {
        let solutions = solutions(contender, &drive);
        let last_minute = &solutions[solutions.len() - 6000..];
        assert_eq!(
            last_minute.last().unwrap().time,
            Micros(300 * SECOND),
            "{}",
            contender.name
        );
        let errors = last_minute
            .iter()
            .map(|solution| horizontal_error(solution, &weave()))
            .collect();
        let median = median(errors);
        println!("{}: median horizontal error {median:.3} m", contender.name);
        assert!(median < 3.0, "{}: {median} m", contender.name);
    }
}

/// The harness turns the body axes so that the vehicle starts level. How the IMU was mounted then
/// makes no difference.
#[test]
fn the_mount_of_the_imu_changes_no_score() {
    let level = drive(weave(), RECEIVER, 180);
    let upside_down = UnitQuaternion::from_euler_angles(std::f64::consts::PI, 0.0, 0.0);
    let on_edge = UnitQuaternion::from_euler_angles(0.4, 1.5, -2.0);
    let withhold = Withhold::KeepEvery(Micros(5 * SECOND));
    let logs = [
        level.write("mount_level"),
        level.clone().mounted(upside_down).write("mount_upside_down"),
        level.mounted(on_edge).write("mount_on_edge"),
    ];
    for contender in &CONTENDERS {
        let [level, others @ ..] = logs
            .each_ref()
            .map(|log| score(contender, &contender.documented_defaults, log, withhold).unwrap());
        // Fixes from 120.004 s to 179.004 s. Those near 120, 125, ... 175 s are used.
        assert_eq!(level.errors.count, 60 - 12, "{}: {level:?}", contender.name);
        assert_eq!(level.solutions, 6001, "{}: {level:?}", contender.name);
        for other in others {
            // An upside-down vehicle may be levelled about another axis, so its axes can end up
            // turned in the plane. That only moves rounding errors, which `f32` makes the larger.
            let difference = (level.errors.rms - other.errors.rms).abs();
            assert!(
                difference < 0.02 * level.errors.rms,
                "{}: {level:?} {other:?}",
                contender.name
            );
            let difference = (level.nis_per_degree - other.nis_per_degree).abs();
            assert!(
                difference < 0.02 * level.nis_per_degree,
                "{}: {level:?} {other:?}",
                contender.name
            );
        }
    }
}

/// A navigator that stands still at the start, and does what a test needs besides.
struct Still {
    solution: NavSolution,
    valid_until: Micros,
    lost_at: Micros,
}

impl Still {
    fn boxed(start: &StartState, valid_until: u64, lost_at: u64) -> Box<dyn Navigator> {
        Box::new(Self {
            solution: NavSolution {
                time: start.time,
                position: start.position,
                velocity: start.velocity,
                attitude: start.attitude,
                accel_bias: Vec3::zeros(),
                gyro_bias: Vec3::zeros(),
                position_covariance: Matrix3::identity(),
                velocity_covariance: Matrix3::identity(),
                attitude_covariance: Matrix3::identity(),
            },
            valid_until: Micros(valid_until),
            lost_at: Micros(lost_at),
        })
    }
}

impl Estimator for Still {
    fn handle(
        &mut self,
        event: &SensorEvent,
        _report: &mut dyn FnMut(strapdown::MeasurementReport),
    ) -> Result<(), NavError> {
        self.solution.time = event.measured_at;
        if event.measured_at >= self.lost_at {
            self.solution.position = Vec3::new(f64::NAN, 0.0, 0.0);
        }
        Ok(())
    }

    fn solution(&self) -> NavSolution {
        self.solution
    }
}

impl Navigator for Still {
    fn is_valid(&self) -> bool {
        self.solution.time < self.valid_until
    }
}

const NO_TUNING: Tuning = Tuning {
    accel_noise: 0.0,
    gyro_noise: 0.0,
    accel_bias_walk: 0.0,
    gyro_bias_walk: 0.0,
    gnss_scale: 1.0,
};

/// The score of a [`Contender`] that `start` makes, over 150 s.
fn score_of(start: Start, log: &str) -> Result<Score, String> {
    let contender = Contender {
        name: "still",
        documented_defaults: NO_TUNING,
        start,
    };
    let log = drive(weave(), RECEIVER, 150).write(log);
    score(&contender, &NO_TUNING, &log, Withhold::KeepEvery(Micros(5 * SECOND)))
}

#[test]
fn solutions_that_are_not_valid_are_counted_after_the_settling_time() {
    let still = |start: &StartState, _: &Tuning| Ok(Still::boxed(start, 140 * SECOND, u64::MAX));
    let score = score_of(still, "validity").unwrap();
    // One after each IMU sample from 120 s to 150 s, and those from 140 s are not valid.
    assert_eq!((score.solutions, score.not_valid), (3001, 1001));
    // It stood still while the vehicle went on at 25 m/s, and had no NIS.
    assert!(score.errors.median > 1000.0, "{score:?}");
    assert!(score.nis_per_degree.is_nan(), "{score:?}");
}

#[test]
fn a_contender_that_fails_is_named_with_the_reason() {
    let refuse = |_: &StartState, _: &Tuning| Err(NavError::Invalid { what: "no thanks" });
    let error = score_of(refuse, "refusal").unwrap_err();
    assert!(error.contains("still") && error.contains("no thanks"), "{error}");

    let lost = |start: &StartState, _: &Tuning| Ok(Still::boxed(start, u64::MAX, 130 * SECOND));
    let error = score_of(lost, "lost").unwrap_err();
    assert!(error.contains("still") && error.contains("position"), "{error}");
}
