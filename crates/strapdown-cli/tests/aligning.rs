//! Replays that find their own start while the vehicle is at rest.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Time, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, time, velocity};
use strapdown::{
    Geodetic, LatitudeLongitude, MagSample, Micros, NavSolution, RollPitchHeading, Rot, SensorEvent, SensorSample,
    SensorSource, StartBiases, StartSigmas, StartState, Vec3,
};
use strapdown_cli::config::{CorruptFixes, Date, EstimatorConfig, EstimatorKind, Output, ReplayConfig, Source};
use strapdown_cli::log::{LogItem, LogReader, LogWriter};
use strapdown_cli::magnetic_field::earth_magnetic_field;
use strapdown_cli::replay::{Summary, run};
use strapdown_cli::scenario::GnssLasting;
use strapdown_physics::{
    GnssErrors, ImuErrors, LocalMotion, PrescribedMotion, RollPitchHeadingRate, Seed, SimulatedSensors, Trajectory,
    VehicleId,
};

const SECOND: u64 = 1_000_000;
const DATE: Date = Date {
    year: 2026,
    month: 6,
    day: 21,
};

/// A car that stands, then speeds up for 10 s, and goes on straight ahead.
#[derive(Clone, Copy)]
struct Departure {
    /// When it begins to move, in seconds.
    at: u32,
}

/// Where its nose points, in degrees.
const HEADING: f64 = 40.0;

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

impl Trajectory for Departure {
    fn at(&self, time: Time) -> LocalMotion {
        let moving = (time.get::<time::second>() - f64::from(self.at)).max(0.0);
        let speeding_up = moving.min(10.0);
        // 1.5 m/s^2 for 10 s.
        let acceleration = if moving > 0.0 && moving < 10.0 { 1.5 } else { 0.0 };
        let speed = 1.5 * speeding_up;
        let distance = 0.5 * speed * speeding_up + speed * (moving - speeding_up);
        let (east, north) = HEADING.to_radians().sin_cos();
        LocalMotion {
            position: Vec3::north_east_down::<length::meter>(north * distance, east * distance, 0.0),
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(north * speed, east * speed, 0.0),
            acceleration: Vec3::north_east_down::<acceleration::meter_per_second_squared>(
                north * acceleration,
                east * acceleration,
                0.0,
            ),
            attitude: RollPitchHeading {
                heading: degrees(HEADING),
                ..RollPitchHeading::default()
            },
            attitude_rate: RollPitchHeadingRate::default(),
        }
    }
}

fn origin() -> Geodetic {
    let place = LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    };
    Geodetic::new(place, Length::new::<length::meter>(100.0)).unwrap()
}

/// What an IMU, a receiver and a magnetometer say of a car that stands for `rest` seconds and drives for 40 s. The start
/// has a heading that is `off` degrees wrong, and says that it is good to `sigma` degrees.
fn recording(rest: u32, off: f64, sigma: f64) -> (StartState, Vec<SensorEvent>) {
    let motion = PrescribedMotion::new(origin(), Departure { at: rest });
    let receiver = GnssErrors {
        sky: None,
        position_ned: [1.5, 1.5, 3.0].map(Length::new::<length::meter>),
        velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(SECOND),
        first_at: Micros(1_004_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    };
    let duration = Micros(u64::from(rest).saturating_add(40).saturating_mul(SECOND));
    let mut sensors = SimulatedSensors::new(
        motion,
        ImuErrors::bmi088(),
        Micros(10_000),
        Some(receiver),
        duration,
        Seed::single(7),
    )
    .unwrap();
    let truth = sensors.truth();
    let wrong = Rot::from_roll_pitch_heading(RollPitchHeading {
        heading: degrees(HEADING + off),
        ..RollPitchHeading::default()
    });
    let start = StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: origin().ned_to_ecef() * wrong,
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(2.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.2),
            tilt: degrees(1.0),
            heading: degrees(sigma),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: Length::default(),
            mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
        },
    };
    let field = earth_magnetic_field(&truth.position, DATE).unwrap();
    let mut events = Vec::new();
    while let Some(event) = sensors.next().unwrap() {
        events.push(event);
        if matches!(event.sample, SensorSample::Imu(_)) && event.measured_at.0.is_multiple_of(100_000) {
            let sample = SensorSample::Mag(MagSample {
                field: motion.truth(event.measured_at).attitude.inverse() * origin().ned_to_ecef() * field,
                sigma: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(0.5),
            });
            events.push(SensorEvent { sample, ..event });
        }
    }
    (start, events)
}

/// A new folder with a log of `runs`.
fn folder(name: &str, runs: &[(StartState, Vec<SensorEvent>)]) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("aligning").join(name);
    if folder.exists() {
        fs::remove_dir_all(&folder).unwrap();
    }
    fs::create_dir_all(&folder).unwrap();
    let mut writer = LogWriter::create(&folder.join("drive.mcap")).unwrap();
    for (start, events) in runs {
        writer.write(VehicleId(0), &LogItem::Start(*start)).unwrap();
        for event in events {
            writer.write(VehicleId(0), &LogItem::Event(*event)).unwrap();
        }
    }
    writer.finish().unwrap();
    folder
}

/// What a replay of the log in a folder gives.
struct Replayed {
    summary: Summary,
    starts: Vec<StartState>,
    solutions: Vec<NavSolution>,
}

fn replay(folder: &Path, align: bool, mag: bool) -> Replayed {
    let estimator = EstimatorConfig {
        mag,
        ..EstimatorConfig::new(EstimatorKind::Ekf)
    };
    replay_with(folder, align, estimator)
}

fn replay_with(folder: &Path, align: bool, estimator: EstimatorConfig) -> Replayed {
    let output = folder.join(format!("align-{align}-search-{}", estimator.heading_search));
    let config = ReplayConfig {
        source: Source::Recording {
            path: folder.join("drive.mcap"),
            date: Some(DATE),
            align,
        },
        withhold: None,
        corrupt: None,
        estimator: vec![estimator],
        parts: None,
        output: Output::new(output.clone()),
    };
    let mut summaries = run(&config).unwrap();
    let mut replayed = Replayed {
        summary: summaries.remove(0),
        starts: Vec::new(),
        solutions: Vec::new(),
    };
    for record in LogReader::open(&output.join("replay.mcap")).unwrap() {
        match record.unwrap().item {
            LogItem::Start(start) => replayed.starts.push(start),
            LogItem::Solution { solution, .. } => replayed.solutions.push(solution),
            _ => {}
        }
    }
    replayed
}

/// How far the heading of `solution` is off, and its standard deviation, in degrees.
fn heading_error(solution: &NavSolution) -> (f64, f64) {
    let to_ned = Geodetic::from_ecef(&solution.position).unwrap().ned_to_ecef().inverse();
    let heading = (to_ned * solution.attitude).roll_pitch_heading().heading;
    let sigma = solution.attitude_covariance.si().m33.sqrt().to_degrees();
    ((heading.get::<angle::degree>() - HEADING).abs(), sigma)
}

#[test]
fn a_filter_that_starts_after_the_rest_knows_that_it_does_not_know_the_heading() {
    let folder = folder("no_magnetometer", &[recording(120, 50.0, 57.0)]);
    let one_filter = EstimatorConfig {
        heading_search: false,
        ..EstimatorConfig::new(EstimatorKind::Ekf)
    };
    let as_logged = replay_with(&folder, false, one_filter);
    let (searched, aligned) = (replay(&folder, false, false), replay(&folder, true, false));
    assert_eq!((as_logged.summary.aligned, aligned.summary.aligned), (0, 1));
    // It starts some seconds before the car moves, and the estimator gets nothing from before that.
    let start = aligned.starts[0];
    assert!(
        (Micros(115 * SECOND)..=Micros(118 * SECOND)).contains(&start.time),
        "{:?}",
        start.time
    );
    assert!(aligned.solutions[0].time > start.time);
    assert!(aligned.solutions[0].time < Micros(start.time.0 + SECOND));
    // One filter that ran through the rest has grown sure of a heading that it never saw.
    let departure = |replayed: &Replayed| {
        let last = replayed
            .solutions
            .iter()
            .rev()
            .find(|solution| solution.time <= Micros(120 * SECOND));
        heading_error(last.unwrap())
    };
    let ((logged_error, logged_sigma), (error, sigma)) = (departure(&as_logged), departure(&aligned));
    println!("at the departure: {logged_error:.2} ({logged_sigma:.2}) as logged, {error:.2} ({sigma:.2}) aligned");
    assert!(logged_error > 2.0 * logged_sigma && logged_sigma < 40.0);
    assert!(error < sigma && sigma > 50.0);
    // Several that ran through it still say that they don't know.
    let (error, sigma) = departure(&searched);
    println!("at the departure: {error:.2} ({sigma:.2}) with a search");
    assert!(error < sigma && sigma > 50.0);
    let ((logged_error, logged_sigma), (error, sigma)) = (
        heading_error(as_logged.solutions.last().unwrap()),
        heading_error(aligned.solutions.last().unwrap()),
    );
    println!("at the end: {logged_error:.2} ({logged_sigma:.2}) as logged, {error:.2} ({sigma:.2}) aligned");
    assert!(error < 3.0 * sigma && error < 1.0);
}

#[test]
fn the_heading_is_that_of_the_magnetometer_if_the_estimator_uses_one() {
    let folder = folder("magnetometer", &[recording(30, 120.0, 10.0)]);
    let aligned = replay(&folder, true, true);
    let (error, sigma) = heading_error(&aligned.solutions[0]);
    assert!(error < 3.0, "{error}, {sigma}");
    assert!(error < sigma && sigma > 5.0, "{error}, {sigma}");
}

#[test]
fn a_run_that_does_not_begin_at_rest_keeps_the_start_of_the_log() {
    let short = recording(5, 0.0, 3.0);
    let mut later = recording(20, 0.0, 3.0);
    let by = 1_000 * SECOND;
    later.0.time.0 += by;
    for event in &mut later.1 {
        event.measured_at.0 += by;
        event.available_at.0 += by;
    }
    let folder = folder("two_runs", &[short.clone(), later]);
    let (as_logged, aligned) = (replay(&folder, false, false), replay(&folder, true, false));
    assert_eq!((aligned.summary.segments, aligned.summary.aligned), (2, 1));
    assert_eq!(aligned.starts[0], short.0);
    assert!(aligned.starts[1].time > Micros(by + 10 * SECOND));
    // Not a bit of the first run is different.
    let first = |replayed: &Replayed| {
        let run = replayed.solutions.iter().filter(|solution| solution.time < Micros(by));
        run.copied().collect::<Vec<_>>()
    };
    assert_eq!(first(&as_logged), first(&aligned));
    assert!(first(&aligned).len() > 400);
}

/// A gentle push isn't noticed at once. The start is from before it was noticed, and at most 2 s after it began.
#[test]
fn a_start_is_from_before_a_gentle_push_was_noticed() {
    let (start, mut events) = recording(20, 0.0, 3.0);
    // 0.1 m/s^2 forward, from 5 s before the end of the log.
    events.retain(|event| event.measured_at <= Micros(20 * SECOND));
    let pushed = 15 * SECOND;
    for event in &mut events {
        if let SensorSample::Imu(increment) = &mut event.sample
            && event.measured_at.0 > pushed
        {
            increment.velocity =
                increment.velocity + Vec3::forward_right_down::<velocity::meter_per_second>(0.001, 0.0, 0.0);
        }
    }
    let folder = folder("push", &[(start, events)]);
    let found = replay(&folder, true, false).starts[0];
    assert!(
        found.time > Micros(10 * SECOND) && found.time <= Micros(17 * SECOND),
        "{:?}",
        found.time
    );
}

#[test]
fn the_command_says_how_many_runs_have_no_rest() {
    let folder = folder("command", &[recording(5, 0.0, 3.0)]);
    let config = |align: &str| {
        format!(
            "[source]\nkind = \"recording\"\npath = \"drive.mcap\"\n{align}\n[[estimator]]\nkind = \"ekf\"\n\
             [output]\nfolder = \"out\"\n"
        )
    };
    let said = |align: &str| {
        fs::write(folder.join("replay.toml"), config(align)).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_strapdown"))
            .args(["replay", "replay.toml"])
            .current_dir(&folder)
            .output()
            .unwrap();
        assert!(output.status.success());
        String::from_utf8(output.stderr).unwrap()
    };
    assert_eq!(said(""), "");
    let warning = said("align = true");
    assert!(warning.contains("1 of 1 runs start as the log says"), "{warning}");
}

/// The search for the starts leaves a run once the car moves, and the replay goes on to its end. Both must give the next
/// run the same errors all the same. The clock of the second run begins at zero again.
#[test]
fn every_run_starts_where_its_corrupted_fixes_are() {
    let folder = folder("corrupted", &[recording(20, 0.0, 3.0), recording(20, 0.0, 3.0)]);
    let output = folder.join("out");
    let config = ReplayConfig {
        source: Source::Recording {
            path: folder.join("drive.mcap"),
            date: Some(DATE),
            align: true,
        },
        withhold: None,
        corrupt: Some(CorruptFixes {
            seed: 5,
            lasting: Some(GnssLasting {
                position_ned_m: [100.0; 3],
                position_time_constant_s: 10_000.0,
                ..GnssLasting::default()
            }),
            ..CorruptFixes::default()
        }),
        estimator: vec![EstimatorConfig::new(EstimatorKind::Ekf)],
        parts: None,
        output: Output::new(output.clone()),
    };
    assert_eq!(run(&config).unwrap()[0].aligned, 2);

    // Each start with the first fix after it.
    let (mut starts, mut fixes) = (Vec::new(), Vec::new());
    for record in LogReader::open(&output.join("replay.mcap")).unwrap() {
        match record.unwrap().item {
            LogItem::Start(start) => starts.push(start.position),
            LogItem::Event(event) => {
                if let (SensorSample::Gnss(fix), true) = (event.sample, fixes.len() < starts.len()) {
                    fixes.push(fix.position);
                }
            }
            _ => {}
        }
    }
    assert_eq!((starts.len(), fixes.len()), (2, 2));
    for (start, fix) in starts.iter().zip(&fixes) {
        let distance = (*fix - *start).si().norm();
        assert!(distance < 25.0, "{distance}");
    }
    let between = (fixes[1] - fixes[0]).si().norm();
    assert!(between > 50.0, "each run has errors of its own: {between}");
}
