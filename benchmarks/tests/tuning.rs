//! The tuner and the comparison, on short simulated drives.

use std::cell::Cell;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use strapdown::uom::si::{angle, length, velocity};
use strapdown::{
    Covariance, Estimator, Geodetic, MeasurementReport, NavError, NavSolution, SensorEvent, StartState, Vec3,
};
use strapdown_benchmarks::comparison::{Drive, Noise, STRAPDOWN, Settings, compare};
use strapdown_benchmarks::contenders::{CONTENDERS, Contender, Navigator, Tuning};
use strapdown_benchmarks::degradation::Degradation;
use strapdown_benchmarks::recordings::{Logs, Recording, Split, Use};
use strapdown_benchmarks::simulation::{Simulated, SimulatedDrive, simulate};
use strapdown_benchmarks::tune::{SAMPLES, factors, tune, tuning_drives};

fn threads(threads: usize) -> NonZeroUsize {
    NonZeroUsize::new(threads).unwrap()
}

/// An empty folder for the test with this name.
fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("tuning").join(name);
    let _ = fs::remove_dir_all(&folder);
    fs::create_dir_all(&folder).unwrap();
    folder
}

/// Logs of simulated drives of `seconds`, with the seeds 1, 2 and so on.
fn drives(name: &str, seconds: &[u64]) -> Vec<Drive> {
    let folder = folder(name);
    let write = |(number, seconds): (usize, &u64)| {
        let log = folder.join(format!("{number}.mcap"));
        SimulatedDrive::new(*seconds, number as u64 + 1).write(&log).unwrap();
        Drive::new(&number.to_string(), log).unwrap()
    };
    seconds.iter().enumerate().map(write).collect()
}

/// Every drive has the same route.
static ROUTE: LazyLock<SimulatedDrive> = LazyLock::new(|| SimulatedDrive::new(400, 0));

/// A navigator that knows the drive, and is off to the north by as much as its tuning says.
struct Knowing {
    solution: NavSolution,
    off: f64,
    lost: bool,
}

impl Knowing {
    fn boxed(start: &StartState, off: f64, lost: bool) -> Box<dyn Navigator> {
        let solution = NavSolution {
            time: start.time,
            position: start.position,
            velocity: start.velocity,
            attitude: start.attitude,
            accel_bias: Vec3::zeros(),
            gyro_bias: Vec3::zeros(),
            position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0; 3]),
            velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([1.0; 3]),
            attitude_covariance: Covariance::from_standard_deviations::<angle::radian>([1.0; 3]),
        };
        Box::new(Self { solution, off, lost })
    }
}

impl Estimator for Knowing {
    fn handle(&mut self, event: &SensorEvent, _: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        if self.lost {
            return Err(NavError::Invalid { what: "this tuning" });
        }
        let truth = ROUTE.position(event.measured_at);
        let north =
            Geodetic::from_ecef(&truth)?.ned_to_ecef() * Vec3::north_east_down::<length::meter>(self.off, 0.0, 0.0);
        self.solution.time = event.measured_at;
        self.solution.position = truth + north;
        Ok(())
    }

    fn solution(&self) -> NavSolution {
        self.solution
    }
}

impl Navigator for Knowing {
    fn is_valid(&self) -> bool {
        true
    }
}

const ONES: Tuning = Tuning {
    accel_noise: 1.0,
    gyro_noise: 1.0,
    accel_bias_walk: 1.0,
    gyro_bias_walk: 1.0,
    gnss_scale: 1.0,
    degradation: Degradation::NONE,
    moves_nose_first: false,
};

/// It is further off the further its gyroscope noise is from 3, and fails with much accelerometer noise.
const PICKY: Contender = Contender {
    name: "picky",
    documented_defaults: ONES,
    start: |start, tuning| {
        let off = 1000.0 * (tuning.gyro_noise / 3.0).ln().abs();
        Ok(Knowing::boxed(start, off, tuning.accel_noise > 2.0))
    },
};

#[test]
fn the_tuner_chooses_the_set_with_the_lowest_error_of_those_that_never_fail() {
    let drives = drives("picky", &[160, 170]);
    let off = |factors: &[f64; 5]| (factors[1] / 3.0).ln().abs();
    let runs = |factors: &&[f64; 5]| factors[0] <= 2.0;
    let least = |a: &&[f64; 5], b: &&[f64; 5]| off(a).total_cmp(&off(b));
    // The first seed for which the set that would be best fails.
    let sets = (0..)
        .map(factors)
        .find(|sets| !runs(&sets.iter().min_by(least).unwrap()));
    let sets = sets.unwrap();
    let best = sets.iter().filter(runs).min_by(least).unwrap();
    let search = tune(&PICKY, &drives, &sets, threads(8)).unwrap();
    assert_eq!(search.chosen().factors, *best);

    assert_eq!(search.samples.len(), SAMPLES);
    let (ran, out): (Vec<_>, Vec<_>) = search.samples.iter().partition(|sample| sample.error.is_ok());
    assert_eq!(ran.len(), sets.iter().filter(runs).count());
    assert!(
        search.samples[..ran.len()].iter().all(|sample| sample.error.is_ok()),
        "those that are out are last"
    );
    assert!(ran.is_sorted_by(|a, b| a.error <= b.error));
    assert!(
        out.iter()
            .all(|sample| sample.error.as_ref().unwrap_err().contains("this tuning"))
    );
}

/// 100 m off in one drive and 10 km in the other is as good as 1 km in both.
#[test]
fn the_tuner_compares_ratios_of_errors() {
    thread_local!(static STARTS: Cell<u32> = const { Cell::new(0) });
    const UNEVEN: Contender = Contender {
        name: "uneven",
        documented_defaults: ONES,
        start: |start, _| {
            STARTS.set(STARTS.get() + 1);
            Ok(Knowing::boxed(
                start,
                if STARTS.get() % 2 == 1 { 100.0 } else { 10_000.0 },
                false,
            ))
        },
    };
    let drives = drives("uneven", &[160, 160]);
    // One thread does the jobs in turn: the two drives of each set follow one another.
    let search = tune(&UNEVEN, &drives, &factors(1), threads(1)).unwrap();
    let error = search.chosen().error.clone().unwrap();
    assert!((error / 1000.0 - 1.0).abs() < 0.05, "{error}");
    assert_eq!(search.samples.len(), SAMPLES);
}

#[test]
fn if_nothing_is_better_the_documented_settings_stay() {
    const SAME: Contender = Contender {
        name: "same",
        documented_defaults: ONES,
        start: |start, _| Ok(Knowing::boxed(start, 5.0, false)),
    };
    let search = tune(&SAME, &drives("same", &[160]), &factors(1), threads(8)).unwrap();
    assert_eq!((search.chosen().number, search.chosen().tuning), (0, ONES));
}

#[test]
fn a_contender_that_always_fails_is_an_error_with_its_reason() {
    const REFUSING: Contender = Contender {
        name: "refusing",
        documented_defaults: ONES,
        start: |_, _| Err(NavError::Invalid { what: "no thanks" }),
    };
    let error = tune(&REFUSING, &drives("refusing", &[160]), &factors(1), threads(8)).unwrap_err();
    assert!(error.contains("refusing") && error.contains("no thanks"), "{error}");
}

fn recording(name: &str, purpose: Use) -> Recording {
    Recording {
        name: name.to_owned(),
        purpose,
        reason: None,
        prototype_was_scored: false,
        fix_offset_s: 0.0,
    }
}

/// Every filter that is compared, on real threads. Opening any file but the logs to tune on would be an
/// error, because the others are no logs.
#[test]
fn the_tuner_gives_the_same_again_and_opens_only_the_recordings_to_tune_on() {
    let folder = folder("split");
    let recordings = vec![
        recording("first", Use::Tune),
        recording("secret", Use::Score),
        recording("second", Use::Tune),
        recording("useless", Use::LeaveOut),
    ];
    for (seed, name) in [(1, "first"), (2, "second")] {
        let log = folder.join(format!("{name}.mcap"));
        SimulatedDrive::new(250, seed).write(&log).unwrap();
    }
    for name in ["secret", "useless"] {
        fs::write(folder.join(format!("{name}.mcap")), "no log").unwrap();
    }
    let logs = Logs::new(Split { recordings }, folder, true);
    let drives = tuning_drives(&logs).unwrap();
    let names: Vec<&str> = drives.iter().map(|drive| drive.name.as_str()).collect();
    assert_eq!(names, ["first", "second"]);

    // A few sets are enough here, and quick.
    let sets = &factors(3)[..5];
    for contender in &CONTENDERS {
        let search = tune(contender, &drives, sets, threads(8)).unwrap();
        assert_eq!(
            search,
            tune(contender, &drives, sets, threads(3)).unwrap(),
            "{}",
            contender.name
        );
        assert!(
            search.chosen().error.as_ref().unwrap() <= documented(&search.samples),
            "{}",
            contender.name
        );
    }
}

/// The error of the settings that the authors document.
fn documented(samples: &[strapdown_benchmarks::tune::Sample]) -> &f64 {
    samples
        .iter()
        .find(|sample| sample.number == 0)
        .unwrap()
        .error
        .as_ref()
        .unwrap()
}

/// Of 200 s, 80 count, and the first outage would begin after 240 s.
#[test]
fn a_drive_without_a_withheld_fix_is_left_out_of_that_schedule_for_all() {
    let drives = drives("short", &[200, 320]);
    assert_eq!(
        drives.iter().map(|drive| drive.withheld).collect::<Vec<_>>(),
        [[64, 0], [160, 60]]
    );
    let settings = [Settings::documented(&CONTENDERS)];
    let fields = compare(&CONTENDERS, &settings, &drives, threads(8)).unwrap();
    let [every_5_s, outages] = fields.as_slice() else {
        panic!("{fields:?}")
    };
    assert_eq!(
        (every_5_s.drives.as_slice(), outages.drives.as_slice()),
        (["0", "1"].map(String::from).as_slice(), ["1".to_owned()].as_slice())
    );
    for (contender, outcomes) in CONTENDERS.iter().zip(&every_5_s.outcomes) {
        let counts: Vec<usize> = outcomes
            .iter()
            .map(|outcome| outcome.as_ref().unwrap().errors.count)
            .collect();
        assert_eq!(counts, [64, 160], "{}", contender.name);
    }
    assert_eq!(fields, compare(&CONTENDERS, &settings, &drives, threads(3)).unwrap());
}

/// The scores from the truth and from the fixes are of the same track: only what it is compared with differs.
#[test]
fn a_simulated_drive_is_scored_from_the_truth_and_from_the_fixes() {
    const TRUTH: Contender = Contender {
        name: "truth",
        documented_defaults: ONES,
        start: |start, _| Ok(Knowing::boxed(start, 0.0, false)),
    };
    let contenders: Vec<Contender> = CONTENDERS.into_iter().chain([TRUTH]).collect();
    let documented = Settings::documented(&contenders);
    let mut noisier = documented.clone();
    noisier.noise = Noise::Tuned;
    noisier.tunings.iter_mut().for_each(|tuning| tuning.accel_noise *= 5.0);
    let folder = folder("simulated");
    // What another run keeps beside it is none of its business.
    fs::write(folder.join("drive-1"), "of another run").unwrap();
    let run = |threads| {
        simulate(
            &contenders,
            &[documented.clone(), noisier.clone()],
            (3, 320),
            &folder,
            threads,
        )
    };
    let results = run(threads(8)).unwrap();
    assert_eq!(results.len(), 4);
    for (number, result) in results.iter().enumerate() {
        assert_eq!(result.from_truth.noise, [Noise::Documented, Noise::Tuned][number % 2]);
        assert_eq!(result.from_truth.schedule, result.from_fixes.schedule);
        assert_eq!(result.from_truth.drives, ["drive 1", "drive 2", "drive 3"]);
        for contender in 0..contenders.len() {
            for (truth, fixes) in result.from_truth.outcomes[contender]
                .iter()
                .zip(&result.from_fixes.outcomes[contender])
            {
                let (truth, fixes) = (truth.as_ref().unwrap(), fixes.as_ref().unwrap());
                assert_eq!((truth.solutions, truth.not_valid), (fixes.solutions, fixes.not_valid));
                assert!(
                    truth.nis_per_degree.total_cmp(&fixes.nis_per_degree).is_eq(),
                    "{truth:?} {fixes:?}"
                );
                assert_ne!(truth.errors, fixes.errors);
            }
        }
        // Of the truth, the distance from the fixes is their error: 3.5 m along each axis.
        let truth = CONTENDERS.len();
        assert!(
            result.from_truth.overall(truth).max < 1e-3,
            "{:?}",
            result.from_truth.overall(truth)
        );
        assert!(
            (1.5..9.0).contains(&result.from_fixes.overall(truth).rms),
            "{:?}",
            result.from_fixes.overall(truth)
        );
        assert!(result.from_truth.overall(STRAPDOWN).median > 0.1);
    }
    assert_ne!(
        results[0].from_truth.outcomes[STRAPDOWN],
        results[1].from_truth.outcomes[STRAPDOWN]
    );
    let again = run(threads(2)).unwrap();
    let truths = |results: &[Simulated]| format!("{results:?}");
    assert_eq!(truths(&results), truths(&again));
    let left: Vec<_> = fs::read_dir(&folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(left, ["drive-1"], "only the logs are removed");
}
