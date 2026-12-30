//! Runs the contenders over recordings and prints how each did, or writes the results page.

use std::fs;
use std::io::ErrorKind;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use clap::Parser;
use strapdown::uom::si::length;
use strapdown::{Micros, Vec3};
use strapdown_benchmarks::comparison::{Drive, Noise, Settings, compare};
use strapdown_benchmarks::contenders::{CONTENDERS, Contender, Tuning, WITH_EVERY_SENSOR};
use strapdown_benchmarks::degradation::Degradation;
use strapdown_benchmarks::forecast::{ForecastScore, score_forecasts};
use strapdown_benchmarks::harness::{SETTLING, Score, score, sensor_rates};
use strapdown_benchmarks::page::{self, Results};
use strapdown_benchmarks::recordings::{Logs, Split, Use};
use strapdown_benchmarks::reference::{Reference, ReferenceScore, score_against};
use strapdown_benchmarks::simulation::{DRIVES, SECONDS, simulate};
use strapdown_benchmarks::tune::{SEED, factors, tune, tuning_drives};
use strapdown_cli::score::Withhold;

/// Compares strapdown with other published filters on the same recordings.
///
/// Each filter is compared with the GNSS fixes that it wasn't given. These are the same receiver's as the
/// fixes that it was given, so the errors are distances from GNSS, not from the truth. For the first 120 s
/// of each run they all get every fix and nothing counts.
///
/// Given logs, it runs each filter on them with the noise that its authors document, and prints how they
/// did. Given --recordings, it does the published comparison: it tunes each filter on the recordings that
/// recordings.toml names for that, compares them, runs them on simulated drives too, and writes the tables of
/// the results page.
#[derive(Debug, Parser)]
struct Arguments {
    /// Logs that `strapdown import` wrote.
    #[arg(required_unless_present = "recordings", conflicts_with = "recordings")]
    logs: Vec<PathBuf>,
    /// Give them one fix in this many seconds, and withhold the others.
    #[arg(long, value_name = "SECONDS", default_value = "5", value_parser = seconds, conflicts_with = "recordings")]
    keep_every: Micros,
    /// Instead, give them every fix for ON seconds, then none for OFF seconds, and so on.
    #[arg(long, num_args = 2, value_names = ["ON", "OFF"], value_parser = seconds,
          conflicts_with_all = ["keep_every", "recordings"])]
    outage: Option<Vec<Micros>>,
    /// Instead, give them every fix, and compare each with where they say that it will be before they get it. Prints also the
    /// normalised innovation squared (NIS, 1 is right) and the log score (lower is better) of position and velocity, per axis.
    #[arg(long, conflicts_with_all = ["keep_every", "outage", "recordings", "reference"])]
    every_fix: bool,
    /// The noise of the accelerometer, in m/s^2 per root hertz, and of the gyroscope, in rad/s per root hertz, that every filter is
    /// told, in place of what its authors document.
    #[arg(long, num_args = 2, value_names = ["ACCEL", "GYRO"], conflicts_with = "recordings")]
    imu_noise: Option<Vec<f64>>,
    /// The random walk of the gyroscope's bias, in rad/s per root second, that every filter is told, in place of what its authors
    /// document.
    #[arg(long, value_name = "WALK", conflicts_with = "recordings")]
    gyro_bias_walk: Option<f64>,
    /// Take the magnetometer away.
    #[arg(long, conflicts_with = "recordings")]
    without_mag: bool,
    /// Give the IMU ten times the noise of a typical consumer IMU, and a constant bias of three times what one has, on top of its
    /// own errors. The filters aren't told.
    #[arg(long, conflicts_with = "recordings")]
    noisy_imu: bool,
    /// Hand over each fix this much later than it was measured, with the time at which it was. At most 0.5 s.
    #[arg(long, value_name = "SECONDS", default_value = "0", value_parser = delay, conflicts_with = "recordings")]
    late_gnss: Micros,
    /// Also run strapdown and EKF2 with every sensor in the log that they can use, and print how often each of
    /// these sensors measured.
    #[arg(long, conflicts_with = "recordings")]
    all_sensors: bool,
    /// Tell strapdown with every sensor that the vehicle only moves along its nose, as a rover and most boats do. EKF2 has no
    /// such setting.
    #[arg(long, requires = "all_sensors")]
    nose_first: bool,
    /// Compare them with this track instead of the fixes: a CSV table with the columns
    /// time_s,lat,lon,height of where the antenna was. The time is that of the log.
    #[arg(long, value_name = "FILE", conflicts_with = "recordings")]
    reference: Option<PathBuf>,
    /// How far forward, right and down of the IMU the antenna is, in metres.
    #[arg(long, num_args = 3, value_names = ["FORWARD", "RIGHT", "DOWN"], requires = "reference",
          allow_negative_numbers = true)]
    lever_arm: Option<Vec<f64>>,
    /// The folder with the logs of the recordings in recordings.toml, for the published comparison.
    #[arg(long, value_name = "FOLDER")]
    recordings: Option<PathBuf>,
    /// Open the recordings that the filters are scored on, and compare them on those.
    ///
    /// Without it none of them is opened, and the filters are compared on the recordings that they were
    /// tuned on, to try out the program.
    #[arg(long)]
    score: bool,
    /// The page whose tables to write [default: RESULTS.md beside the manifest of this program with --score;
    /// without it they are printed].
    #[arg(long, value_name = "FILE", requires = "recordings")]
    page: Option<PathBuf>,
    /// Only print the commands that make the logs from the raw recordings in this folder.
    #[arg(long, value_name = "RAW", requires = "recordings")]
    import_commands: Option<PathBuf>,
    /// How many threads to use [default: one for each core].
    #[arg(long, value_name = "NUMBER", requires = "recordings")]
    threads: Option<NonZeroUsize>,
}

fn seconds(text: &str) -> Result<Micros, String> {
    let seconds = text.parse().map_err(|error| format!("{error}"))?;
    Micros::from_seconds(seconds).ok_or_else(|| "it must be zero or more".to_owned())
}

/// The longest delay of a fix that every contender can be set up for.
const LONGEST_DELAY: Micros = Micros(500_000);

fn delay(text: &str) -> Result<Micros, String> {
    let delay = seconds(text)?;
    (delay <= LONGEST_DELAY)
        .then_some(delay)
        .ok_or_else(|| "it must be 0.5 s or less".to_owned())
}

impl Arguments {
    fn withhold(&self) -> Withhold {
        match self.outage.as_deref() {
            Some(&[on, off]) => Withhold::Outage { on, off },
            _ => Withhold::KeepEvery(self.keep_every),
        }
    }

    /// The settings of `contender`: those that its authors document, but for the noise in the arguments.
    fn tuning(&self, contender: &Contender) -> Tuning {
        let documented = Tuning {
            degradation: Degradation {
                without_mag: self.without_mag,
                noisy_imu: self.noisy_imu,
                gnss_delay: self.late_gnss,
            },
            moves_nose_first: self.nose_first,
            gyro_bias_walk: self
                .gyro_bias_walk
                .unwrap_or(contender.documented_defaults.gyro_bias_walk),
            ..contender.documented_defaults
        };
        match self.imu_noise.as_deref() {
            Some(&[accel_noise, gyro_noise]) => Tuning {
                accel_noise,
                gyro_noise,
                ..documented
            },
            _ => documented,
        }
    }

    /// The page to write, if any.
    fn page(&self) -> Option<PathBuf> {
        let default = || {
            self.score
                .then(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("RESULTS.md"))
        };
        self.page.clone().or_else(default)
    }

    fn threads(&self) -> NonZeroUsize {
        let cores = || thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
        self.threads.unwrap_or_else(cores)
    }
}

fn main() -> ExitCode {
    let arguments = Arguments::parse();
    let done = match (&arguments.recordings, &arguments.import_commands) {
        (Some(logs), Some(raw)) => print_import_commands(raw, logs).map(|()| true),
        (Some(logs), None) => write_results(&arguments, logs).map(|()| true),
        (None, _) => print_scores(&arguments),
    };
    match done {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Runs every contender with its documented noise on the logs in `arguments` and prints how they did.
/// Returns whether none failed.
fn print_scores(arguments: &Arguments) -> Result<bool, String> {
    let split = Split::new()?;
    let may_open = |log: &PathBuf| split.check_may_open(log, arguments.score);
    arguments.logs.iter().try_for_each(may_open)?;
    if let Some(track) = &arguments.reference {
        return print_scores_against(track, arguments);
    }
    let mut none_failed = true;
    let with_every_sensor = WITH_EVERY_SENSOR.iter().filter(|_| arguments.all_sensors);
    let contenders: Vec<_> = CONTENDERS.iter().chain(with_every_sensor).collect();
    for log in &arguments.logs {
        println!("{}", log.display());
        if arguments.all_sensors {
            println!("  {}", sensors(log));
        }
        if arguments.every_fix {
            none_failed &= print_forecasts(&contenders, log, arguments);
            continue;
        }
        println!(
            "  {:<14}{:>8}{:>10}{:>10}{:>10}{:>10}{:>9}{:>12}",
            "", "fixes", "median m", "rms m", "p95 m", "max m", "NIS/DOF", "not valid"
        );
        for contender in &contenders {
            let scored = score(contender, &arguments.tuning(contender), log, arguments.withhold());
            none_failed &= scored.is_ok();
            let result = scored.map_or_else(|error| format!("  failed: {error}"), |score| row(&score));
            println!("  {:<14}{result}", contender.name);
        }
    }
    Ok(none_failed)
}

/// Prints how well each of `contenders` knew the next fix of `log`. Returns whether none failed.
fn print_forecasts(contenders: &[&Contender], log: &Path, arguments: &Arguments) -> bool {
    println!("  {:<14}{:^38}{:^20}{:^20}", "", "", "position", "velocity");
    println!(
        "  {:<14}{:>8}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}",
        "", "fixes", "median m", "rms m", "p95 m", "NIS", "log", "NIS", "log"
    );
    let mut none_failed = true;
    for contender in contenders {
        let scored = score_forecasts(contender, &arguments.tuning(contender), log);
        none_failed &= scored.is_ok();
        let row = |score: ForecastScore| {
            let (errors, position, velocity) = (score.errors, score.position, score.velocity);
            format!(
                "{:>8}{:>10.3}{:>10.3}{:>10.3}{:>10.3}{:>10.3}{:>10.3}{:>10.3}",
                errors.count,
                errors.median,
                errors.rms,
                errors.p95,
                position.nis,
                position.log_score,
                velocity.nis,
                velocity.log_score
            )
        };
        let result = scored.map_or_else(|error| format!("  failed: {error}"), row);
        println!("  {:<14}{result}", contender.name);
    }
    none_failed
}

/// Runs the contenders on the logs in `arguments` and prints how far they were from the track in the file at `track`.
/// Returns whether none failed.
fn print_scores_against(track: &Path, arguments: &Arguments) -> Result<bool, String> {
    let lever_arm = match arguments.lever_arm.as_deref() {
        Some(&[forward, right, down]) => Vec3::forward_right_down::<length::meter>(forward, right, down),
        _ => Vec3::zeros(),
    };
    let reference = Reference::read(track, lever_arm)?;
    let mut none_failed = true;
    for log in &arguments.logs {
        println!("{}", log.display());
        println!("  {:<14}{:^30}{:^50}", "", "with fixes", "without fixes for over 1 s");
        println!(
            "  {:<14}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}",
            "", "points", "median m", "p95 m", "points", "median m", "rms m", "p95 m", "max m"
        );
        let with_every_sensor = WITH_EVERY_SENSOR.iter().filter(|_| arguments.all_sensors);
        for contender in CONTENDERS.iter().chain(with_every_sensor) {
            let scored = score_against(
                contender,
                &arguments.tuning(contender),
                log,
                arguments.withhold(),
                &reference,
            );
            none_failed &= scored.is_ok();
            let row = |score: ReferenceScore| {
                let (with, without) = (score.with_fixes, score.without_fixes);
                format!(
                    "{:>10}{:>10.2}{:>10.2}{:>10}{:>10.2}{:>10.2}{:>10.2}{:>10.2}",
                    with.count,
                    with.median,
                    with.p95,
                    without.count,
                    without.median,
                    without.rms,
                    without.p95,
                    without.max
                )
            };
            println!(
                "  {:<14}{}",
                contender.name,
                scored.map_or_else(|error| format!("  failed: {error}"), row)
            );
        }
    }
    Ok(none_failed)
}

/// Which sensors besides the IMU and GNSS are in `log`, in words.
fn sensors(log: &Path) -> String {
    let words = |(sensor, rate): (&str, f64)| {
        if rate == 0.0 {
            format!("no {sensor}")
        } else {
            format!("{sensor} at {rate:.1} Hz")
        }
    };
    sensor_rates(log).map_or_else(|error| format!("failed: {error}"), |rates| rates.map(words).join(", "))
}

/// Prints how to make each log in `logs` from the recordings in `raw`.
fn print_import_commands(raw: &Path, logs: &Path) -> Result<(), String> {
    for recording in Split::new()?.recordings {
        if recording.purpose == Use::LeaveOut {
            let reason = recording.reason.as_deref().unwrap_or("no reason given");
            println!("# {} is left out: {reason}", recording.name);
        } else {
            println!("{}", recording.import_command(raw, logs));
        }
    }
    Ok(())
}

/// Tunes the contenders on the recordings for that in `folder`, compares them, and writes or prints the tables.
fn write_results(arguments: &Arguments, folder: &Path) -> Result<(), String> {
    let began = Instant::now();
    let progress = |what: &str| eprintln!("{:>5.0} s  {what}", began.elapsed().as_secs_f64());
    let threads = arguments.threads();
    // A page that can't be written is better found now than after everything has run.
    let path = arguments.page();
    let old_page = path.as_deref().map(read_page).transpose()?;
    page::insert(old_page.as_ref().and_then(Option::as_deref), "")?;

    let split = Split::new()?;
    let logs = Logs::new(split.clone(), folder.to_owned(), arguments.score);
    // The same goes for a log that is missing.
    let to_score = if arguments.score {
        logs.of(Use::Score)?
    } else {
        Vec::new()
    };
    progress("counting the fixes of the recordings to tune on");
    let to_tune_on = tuning_drives(&logs)?;
    let mut searches = Vec::new();
    let sets = factors(SEED);
    for contender in &CONTENDERS {
        progress(&format!("tuning {}", contender.name));
        let search = tune(contender, &to_tune_on, &sets, threads)?;
        println!("{}", search.report());
        searches.push(search);
    }

    let settings = [
        Settings::documented(&CONTENDERS),
        Settings {
            noise: Noise::Tuned,
            tunings: searches.iter().map(|search| search.chosen().tuning).collect(),
        },
    ];
    let (compared_on, to_compare_on) = if arguments.score {
        progress("counting the fixes of the recordings to score");
        let drives = to_score
            .into_iter()
            .map(|(recording, log)| Drive::new(&recording.name, log));
        (Use::Score, drives.collect::<Result<_, String>>()?)
    } else {
        (Use::Tune, to_tune_on.clone())
    };
    progress(&format!("comparing on {} recordings", to_compare_on.len()));
    let fields = compare(&CONTENDERS, &settings, &to_compare_on, threads)?;
    progress(&format!("comparing on {DRIVES} simulated drives"));
    let target = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
    let simulated = simulate(&CONTENDERS, &settings, (DRIVES, SECONDS), &target, threads)?;

    let counted = to_tune_on.iter().chain(&to_compare_on);
    let withheld: Vec<(String, [usize; 2])> = counted.map(|drive| (drive.name.clone(), drive.withheld)).collect();
    let results = Results {
        contenders: &CONTENDERS,
        split: &split,
        withheld: &withheld,
        compared_on,
        searches: &searches,
        fields: &fields,
        simulated: &simulated,
    };
    let tables = results.tables();
    if let (Some(path), Some(old_page)) = (path, old_page) {
        let page = page::insert(old_page.as_deref(), &tables)?;
        if let Err(error) = fs::write(&path, page) {
            // The run was long, so nothing of it should be lost.
            println!("{tables}");
            return Err(format!("{}: {error}", path.display()));
        }
        progress(&format!("wrote {}", path.display()));
    } else {
        println!("{tables}");
        progress("done");
    }
    Ok(())
}

/// What the page at `path` says now, or `None` if there is none in that folder.
fn read_page(path: &Path) -> Result<Option<String>, String> {
    // The parent of a bare name is empty, and stands for the present folder.
    if let Some(folder) = path.parent().filter(|folder| !folder.as_os_str().is_empty())
        && !folder.is_dir()
    {
        return Err(format!("{}: there is no such folder", folder.display()));
    }
    match fs::read_to_string(path) {
        Ok(page) => Ok(Some(page)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(format!("{}: {error}", path.display())),
    }
}

/// The numbers of `score`, under the headings that [`print_scores`] prints.
fn row(score: &Score) -> String {
    let errors = &score.errors;
    if errors.count == 0 {
        let settling = SETTLING.as_seconds();
        return format!("  nothing was scored: no fix was withheld after the first {settling} s of a run");
    }
    format!(
        "{:>8}{:>10.2}{:>10.2}{:>10.2}{:>10.2}{:>9.3}{:>10.1} %",
        errors.count,
        errors.median,
        errors.rms,
        errors.p95,
        errors.max,
        score.nis_per_degree,
        100.0 * score.share_not_valid()
    )
}

#[cfg(test)]
mod tests {
    use strapdown::uom::si::f64::Length;
    use strapdown::uom::si::length;
    use strapdown_cli::score::ErrorSummary;

    use super::*;

    #[test]
    fn the_page_is_beside_the_manifest_unless_another_is_named() {
        let page = |options: &[&str]| {
            let program = ["program", "--recordings", "logs"];
            let arguments = Arguments::parse_from(program.iter().chain(options));
            arguments.page()
        };
        let beside_the_manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("RESULTS.md");
        assert!(beside_the_manifest.is_absolute());
        assert_eq!(page(&["--score"]), Some(beside_the_manifest));
        assert_eq!(page(&[]), None);
        assert_eq!(page(&["--score", "--page", "mine.md"]), Some(PathBuf::from("mine.md")));
    }

    fn score_of(errors_in_metres: &[f64], solutions: usize) -> Score {
        let errors = errors_in_metres
            .iter()
            .map(|error| Length::new::<length::meter>(*error));
        Score {
            errors: ErrorSummary::new(errors.collect()).into(),
            nis_per_degree: 1.0,
            solutions,
            not_valid: solutions / 4,
        }
    }

    #[test]
    fn a_row_has_the_errors_and_how_often_the_filter_said_not_to_use_it() {
        let row = row(&score_of(&[1.0, 2.0, 3.0], 200));
        let numbers: Vec<&str> = row.split_whitespace().collect();
        assert_eq!(numbers, ["3", "2.00", "2.16", "2.90", "3.00", "1.000", "25.0", "%"]);
    }

    /// A run can be shorter than the settling time, and a schedule can withhold nothing of a longer one.
    #[test]
    fn a_row_without_errors_says_that_nothing_was_scored() {
        for solutions in [0, 200] {
            let row = row(&score_of(&[], solutions));
            assert!(row.contains("nothing was scored") && !row.contains("NaN"), "{row}");
        }
    }
}
