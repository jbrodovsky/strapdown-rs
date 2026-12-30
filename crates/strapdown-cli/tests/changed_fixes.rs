//! Replays that withhold or corrupt some of the fixes of a log.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::fs;
use std::path::{Path, PathBuf};

use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    Geodetic, GnssFix, LatitudeLongitude, Micros, RollPitchHeading, SensorSample, SensorSource, StartBiases,
    StartSigmas, StartState, Vec3,
};
use strapdown_cli::config::ReplayConfig;
use strapdown_cli::log::{LogItem, LogReader, LogWriter};
use strapdown_cli::replay::{ReplayError, Summary, run, summary_table};
use strapdown_cli::score::{Withhold, score_withheld};
use strapdown_physics::{
    GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Stationary, Trajectory, VehicleId, Weave,
};

const SECOND: u64 = 1_000_000;

/// Writes the log of `seconds` of `motion` into an empty folder of this name, and returns the folder.
fn recording<M: Trajectory>(name: &str, motion: M, seconds: u64) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("changed_fixes").join(name);
    if folder.exists() {
        fs::remove_dir_all(&folder).unwrap();
    }
    fs::create_dir_all(&folder).unwrap();
    let place = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    let origin = Geodetic::new(place, Length::new::<length::meter>(100.0)).unwrap();
    let receiver = GnssErrors {
        sky: None,
        position_ned: [1.5, 1.5, 3.0].map(Length::new::<length::meter>),
        velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(SECOND),
        // On whole seconds, where the times of the configs here begin and end.
        first_at: Micros(SECOND),
        lever_arm: Vec3::forward_right_down::<length::meter>(1.0, 0.0, -1.0),
        lasting: None,
        gaps: None,
    };
    let mut sensors = SimulatedSensors::new(
        PrescribedMotion::new(origin, motion),
        ImuErrors::bmi088(),
        Micros(10_000),
        Some(receiver),
        Micros(seconds.saturating_mul(SECOND)),
        Seed::single(7),
    )
    .unwrap();
    let truth = sensors.truth();
    let start = StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(2.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.2),
            tilt: Angle::new::<angle::radian>(0.02),
            heading: Angle::new::<angle::radian>(0.05),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: Length::default(),
            mag_bias: MagneticFluxDensity::default(),
        },
    };
    let mut writer = LogWriter::create(&folder.join("drive.mcap")).unwrap();
    writer.write(VehicleId(0), &LogItem::Start(start)).unwrap();
    while let Ok(Some(event)) = sensors.next() {
        writer.write(VehicleId(0), &LogItem::Event(event)).unwrap();
    }
    writer.finish().unwrap();
    folder
}

/// The config of a replay in `folder` by two estimators, with `sections` added.
fn config(folder: &Path, align: bool, sections: &str) -> ReplayConfig {
    let toml = format!(
        "[source]\nkind = \"recording\"\npath = {:?}\nalign = {align}\n\
         [[estimator]]\nkind = \"ekf\"\ngnss_lever_arm_m = [1.0, 0.0, -1.0]\n\
         [[estimator]]\nkind = \"ukf\"\ngnss_lever_arm_m = [1.0, 0.0, -1.0]\n\
         [output]\nfolder = {:?}\n{sections}",
        folder.join("drive.mcap"),
        folder.join("out"),
    );
    let path = folder.join("replay.toml");
    fs::write(&path, toml).unwrap();
    ReplayConfig::read(&path).unwrap()
}

/// What a replay gave the estimators, and what it said about the fixes that they didn't get.
struct Output {
    summaries: Vec<Summary>,
    start: Option<StartState>,
    fixes: Vec<(Micros, GnssFix)>,
    /// Their times, whether each was withheld, and the positions as they are in JSON.
    recorded: Vec<(Micros, bool, String)>,
}

fn items(log: &Path) -> impl Iterator<Item = LogItem> {
    LogReader::open(log).unwrap().map(|record| record.unwrap().item)
}

fn replayed(config: &ReplayConfig) -> Output {
    let mut output = Output {
        summaries: run(config).unwrap(),
        start: None,
        fixes: Vec::new(),
        recorded: Vec::new(),
    };
    for item in items(&config.output.folder.join("replay.mcap")) {
        match item {
            LogItem::Start(start) => output.start = Some(start),
            LogItem::Event(event) => {
                if let SensorSample::Gnss(fix) = event.sample {
                    output.fixes.push((event.measured_at, fix));
                }
            }
            LogItem::Extra { name, time, fields } => {
                assert_eq!(name, "recorded_fix");
                let withheld = fields["withheld"].as_bool().unwrap();
                output
                    .recorded
                    .push((time, withheld, fields["position_ecef_m"].to_string()));
            }
            _ => {}
        }
    }
    output
}

/// The fixes of the log itself.
fn recorded_fixes(folder: &Path) -> Vec<(Micros, GnssFix)> {
    let fix = |item| match item {
        LogItem::Event(event) => match event.sample {
            SensorSample::Gnss(fix) => Some((event.measured_at, fix)),
            _ => None,
        },
        _ => None,
    };
    items(&folder.join("drive.mcap")).filter_map(fix).collect()
}

fn position_text(fix: &GnssFix) -> String {
    let position: [f64; 3] = (*fix.position.si()).into();
    serde_json::Value::from(position.to_vec()).to_string()
}

/// How far `fix` is from `recorded` along north, east and down, in metres.
fn moved(fix: &GnssFix, recorded: &GnssFix) -> [f64; 3] {
    let to_ned = Geodetic::from_ecef(&recorded.position).unwrap().ned_to_ecef().inverse();
    (*(to_ned * (fix.position - recorded.position)).si()).into()
}

#[test]
fn withheld_fixes_reach_no_estimator_and_are_what_it_is_compared_with() {
    let folder = recording("withheld", Weave::default(), 60);
    let sections = "[withhold]\nkind = \"outages\"\non_s = 20.0\noff_s = 10.0\n";
    let config = config(&folder, false, sections);
    let output = replayed(&config);
    let in_outage = |time: Micros| time.0 % (30 * SECOND) >= 20 * SECOND;
    let (withheld, given): (Vec<_>, Vec<_>) = recorded_fixes(&folder)
        .into_iter()
        .partition(|(time, _)| in_outage(*time));
    assert_eq!(withheld.len(), 20);
    assert_eq!(output.fixes, given);
    let expected: Vec<_> = withheld
        .iter()
        .map(|(time, fix)| (*time, true, position_text(fix)))
        .collect();
    assert_eq!(output.recorded, expected);

    let outage = Withhold::Outage {
        on: Micros(20 * SECOND),
        off: Micros(10 * SECOND),
    };
    for (estimator, summary) in config.estimator.iter().zip(&output.summaries) {
        let score = score_withheld(estimator, &folder.join("drive.mcap"), outage).unwrap();
        assert_eq!(summary.errors_at_recorded_fixes, Some(score.errors));
    }
    let table = summary_table(&output.summaries);
    assert!(table.contains("distance from the recorded fixes"), "{table}");
}

#[test]
fn corrupted_fixes_are_off_as_the_config_says_and_state_the_noise() {
    let folder = recording("corrupted", Weave::default(), 60);
    let noise = "[corrupt]\nseed = 3\nposition_ned_m = [4.0, 4.0, 6.0]\n";
    let noisy = replayed(&config(&folder, false, noise));
    let recorded = recorded_fixes(&folder);
    assert_eq!(noisy.fixes.len(), recorded.len());
    assert!(noisy.recorded.iter().all(|(_, withheld, _)| !withheld));
    assert_eq!(noisy.recorded.len(), recorded.len());
    let mut squares = 0.0;
    for ((_, fix), (_, original)) in noisy.fixes.iter().zip(&recorded) {
        squares += moved(fix, original)[0].powi(2);
        assert_eq!(fix.velocity, original.velocity);
        let added = fix.position_covariance.si() - original.position_covariance.si();
        assert!((added[(0, 0)] - 16.0).abs() < 1e-9 && (added[(2, 2)] - 36.0).abs() < 1e-9);
    }
    let rms = (squares / recorded.len() as f64).sqrt();
    assert!((2.8..5.2).contains(&rms), "{rms}");
    for summary in &noisy.summaries {
        assert_eq!(summary.errors_at_recorded_fixes.unwrap().count, recorded.len());
    }

    // An offset comes on top and is not stated. It holds after its beginning and up to its end.
    let offset = "[[corrupt.offset]]\noffset_ned_m = [0.0, 50.0, 0.0]\nfrom_s = 30.0\nuntil_s = 40.0\n";
    let jump = replayed(&config(&folder, false, &format!("{noise}{offset}")));
    for ((time, fix), (_, without)) in jump.fixes.iter().zip(&noisy.fixes) {
        let expected = if time.0 > 30 * SECOND && time.0 <= 40 * SECOND {
            50.0
        } else {
            0.0
        };
        assert!((moved(fix, without)[1] - expected).abs() < 1e-3, "{time:?}");
        assert_eq!(fix.position_covariance, without.position_covariance);
    }

    // Nor do the errors of a fix depend on which others are withheld.
    let withhold = "[withhold]\nkind = \"keep_every\"\nevery_s = 5.0\n";
    let few = replayed(&config(&folder, false, &format!("{noise}{withhold}")));
    // The first comes a second after the start, which is too early.
    assert_eq!(few.fixes.len(), 12);
    assert!(few.fixes.iter().all(|fix| noisy.fixes.contains(fix)));
    let other_seed = replayed(&config(&folder, false, &noise.replace('3', "4")));
    assert_ne!(other_seed.fixes, noisy.fixes);
}

/// The start that is found at rest is from the fixes too, and must not know better than they do.
#[test]
fn a_start_at_rest_is_found_from_the_changed_fixes() {
    let standing = Stationary {
        attitude: RollPitchHeading::default(),
    };
    let folder = recording("at_rest", standing, 60);
    let offset = "[[corrupt.offset]]\noffset_ned_m = [100.0, 0.0, 0.0]\nfrom_s = 0.0\n";
    let [plain, moved] = ["", offset].map(|sections| replayed(&config(&folder, true, sections)));
    assert_eq!(moved.summaries[0].aligned, 1);
    let distance = moved.start.unwrap().position - plain.start.unwrap().position;
    assert!((distance.si().norm() - 100.0).abs() < 1.0, "{distance:?}");
}

/// It must not pass for a fix that is withheld.
#[test]
fn a_fix_that_is_moved_to_no_place_is_an_error() {
    let folder = recording("no_place", Weave::default(), 5);
    let to_the_centre = "[[corrupt.offset]]\noffset_ned_m = [0.0, 0.0, 6.368e6]\nfrom_s = 0.0\n";
    let twice = to_the_centre.repeat(2);
    let error = run(&config(&folder, false, &twice)).unwrap_err();
    assert!(
        matches!(
            error,
            ReplayError::Fix {
                time: Micros(SECOND),
                ..
            }
        ),
        "{error}"
    );
}

#[test]
fn a_config_without_changes_says_nothing_about_recorded_fixes() {
    let folder = recording("unchanged", Weave::default(), 5);
    let output = replayed(&config(&folder, false, ""));
    assert_eq!(output.fixes, recorded_fixes(&folder));
    assert_eq!(output.recorded.len(), 0);
    assert_eq!(output.summaries[0].errors_at_recorded_fixes, None);
    assert!(!summary_table(&output.summaries).contains("recorded"));
}

#[test]
fn settings_that_cannot_be_used_are_named() {
    let folder = recording("refused", Weave::default(), 1);
    for (sections, named) in [
        ("[withhold]\nkind = \"keep_every\"\nevery_s = 0.0\n", "withhold.every_s"),
        (
            "[withhold]\nkind = \"outages\"\non_s = -1.0\noff_s = 1.0\n",
            "withhold.on_s",
        ),
        (
            "[withhold]\nkind = \"outages\"\non_s = 1.0\noff_s = nan\n",
            "withhold.off_s",
        ),
        ("[corrupt]\nposition_ned_m = [1.0, -1.0, 1.0]\n", "position noise"),
        ("[corrupt.lasting]\nposition_time_constant_s = 0.0\n", "time constants"),
        (
            "[[corrupt.offset]]\noffset_ned_m = [1.0, 0.0, 0.0]\nfrom_s = 5.0\nuntil_s = 4.0\n",
            "corrupt.offset",
        ),
        (
            "[[corrupt.offset]]\noffset_ned_m = [inf, 0.0, 0.0]\nfrom_s = 5.0\n",
            "corrupt.offset.offset_ned_m",
        ),
    ] {
        let error = run(&config(&folder, false, sections)).unwrap_err().to_string();
        assert!(error.contains(named), "{sections}: {error}");
    }
    assert!(!folder.join("out").exists());
}
