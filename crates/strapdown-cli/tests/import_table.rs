//! Tables of the kind that v1 replayed, made up and simulated, and imported.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{Matrix3, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Frequency, Length, MagneticFluxDensity, Time, Velocity,
};
use strapdown::uom::si::{acceleration, angle, angular_velocity, frequency, length, time, velocity};
use strapdown::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, Body, Estimator, FixVelocity, Geodetic, GnssFix, GyroBiasWalk, GyroNoise,
    ImuIncrement, Ins, InsConfig, InsNoise, LatitudeLongitude, MagBiasWalk, MeasurementKind, MeasurementReport, Micros,
    NavState15, Ned, RollPitchHeading, Rot, SensorEvent, SensorSample, SensorSource, StartSigmas, StartState, Vec3,
    WindWalk,
};
use strapdown_cli::import::{self, ImportError, ImportSummary, Stamps, TableOptions};
use strapdown_cli::log::{LogItem, LogReader, LogWriter};
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Weave};

/// The columns of v1's tables, without those of the magnetometer, the barometer and gravity.
const COLUMNS: [&str; 23] = [
    "time",
    "bearingAccuracy",
    "speedAccuracy",
    "verticalAccuracy",
    "horizontalAccuracy",
    "speed",
    "bearing",
    "altitude",
    "longitude",
    "latitude",
    "qz",
    "qy",
    "qx",
    "qw",
    "roll",
    "pitch",
    "yaw",
    "acc_z",
    "acc_y",
    "acc_x",
    "gyro_z",
    "gyro_y",
    "gyro_x",
];
/// The cells that say where a row's fix is.
const PLACE: [&str; 3] = ["latitude", "longitude", "altitude"];

/// `microseconds` after the start of 2025, less than a day, as the tables write a time: without a
/// fraction when it is a whole second.
fn time_cell(microseconds: u64) -> String {
    let (seconds, fraction) = (microseconds / 1_000_000, microseconds % 1_000_000);
    let fraction = if fraction == 0 {
        String::new()
    } else {
        format!(".{fraction:06}")
    };
    let (hours, minutes) = (seconds / 3600, seconds / 60 % 60);
    format!("2025-01-01 {hours:02}:{minutes:02}:{:02}{fraction}+00:00", seconds % 60)
}

/// A table: for each row, the cells in the order of [`COLUMNS`].
#[derive(Clone, Debug)]
struct Table {
    rows: Vec<Vec<String>>,
}

impl Table {
    /// `count` rows that are `spacing` microseconds apart, each with a fix, from a phone that lies
    /// flat with its y axis to the north and does not move.
    fn still(count: u64, spacing: u64) -> Self {
        let mut table = Self { rows: Vec::new() };
        for index in 0..count {
            table.rows.push(vec!["0".to_owned(); COLUMNS.len()]);
            let row = table.rows.len().saturating_sub(1);
            table.set(row, "time", &time_cell(index.saturating_mul(spacing)));
            for (column, value) in [
                ("speedAccuracy", "0.5"),
                ("verticalAccuracy", "3"),
                ("horizontalAccuracy", "4"),
                ("latitude", "45"),
                ("longitude", "10"),
                ("altitude", "100"),
                ("qw", "1"),
                ("acc_z", "9.8"),
                // Nothing may read these, which use another convention.
                ("roll", "nonsense"),
                ("pitch", "nonsense"),
                ("yaw", "nonsense"),
            ] {
                table.set(row, column, value);
            }
        }
        table
    }

    fn column(name: &str) -> usize {
        COLUMNS.iter().position(|column| *column == name).unwrap()
    }

    fn set(&mut self, row: usize, column: &str, value: &(impl ToString + ?Sized)) {
        self.rows[row][Self::column(column)] = value.to_string();
    }

    /// Gives each row a rate about z that tells it apart: 0.01, 0.02, ... rad/s.
    fn numbered(mut self) -> Self {
        for row in 0..self.rows.len() {
            self.set(row, "gyro_z", &rate_of(row));
        }
        self
    }

    /// The table without the rows `from..to`.
    fn without(&self, from: usize, to: usize) -> Self {
        let mut table = self.clone();
        table.rows.drain(from..to);
        table
    }

    fn text(&self) -> String {
        let mut text = COLUMNS.join(",");
        text.push('\n');
        for row in &self.rows {
            writeln!(text, "{}", row.join(",")).unwrap();
        }
        text
    }
}

/// The rate about z of row `row` of a [`Table::numbered`].
fn rate_of(row: usize) -> f64 {
    0.01 * (row as f64 + 1.0)
}

/// A folder for one test, emptied of what an earlier run of the test left.
fn empty_folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("import_table").join(name);
    if folder.exists() {
        fs::remove_dir_all(&folder).unwrap();
    }
    fs::create_dir_all(&folder).unwrap();
    folder
}

fn write_table(name: &str, table: &Table) -> PathBuf {
    let path = empty_folder(name).join("table.csv");
    fs::write(&path, table.text()).unwrap();
    path
}

/// For a table that is stamped at the start of its rows, with fixes `offset_seconds` after their stamps.
fn start_stamps(offset_seconds: f64) -> TableOptions {
    TableOptions {
        stamps: Stamps::Start,
        fix_offset: Time::new::<time::second>(offset_seconds),
    }
}

/// The same for one that is stamped at their ends.
fn end_stamps(offset_seconds: f64) -> TableOptions {
    TableOptions {
        stamps: Stamps::End,
        fix_offset: Time::new::<time::second>(offset_seconds),
    }
}

/// Imports the table at `path` into a log beside it.
fn import_file(path: &Path, options: TableOptions) -> Result<ImportSummary, ImportError> {
    let mut writer = LogWriter::create(&path.with_extension("mcap")).unwrap();
    let summary = import::table(path, options, &mut writer);
    writer.finish().unwrap();
    summary
}

/// A run read back from a log.
struct Run {
    start: StartState,
    events: Vec<SensorEvent>,
}

impl Run {
    /// Each increment with the microsecond that it ends at.
    fn increments(&self) -> Vec<(u64, ImuIncrement)> {
        let increment = |event: &SensorEvent| match event.sample {
            SensorSample::Imu(increment) => Some((event.measured_at.0, increment)),
            _ => None,
        };
        self.events.iter().filter_map(increment).collect()
    }

    fn fixes(&self) -> Vec<(u64, GnssFix)> {
        let fix = |event: &SensorEvent| match event.sample {
            SensorSample::Gnss(fix) => Some((event.measured_at.0, fix)),
            _ => None,
        };
        self.events.iter().filter_map(fix).collect()
    }

    fn fix_times(&self) -> Vec<u64> {
        self.fixes().iter().map(|(time, _)| *time).collect()
    }

    /// The start and the end of each gap.
    fn gaps(&self) -> Vec<(u64, u64)> {
        let gap = |event: &SensorEvent| match event.sample {
            SensorSample::ImuGap { until } => Some((event.measured_at.0, until.0)),
            _ => None,
        };
        self.events.iter().filter_map(gap).collect()
    }
}

fn read_runs(log: &Path) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for record in LogReader::open(log).unwrap() {
        match record.unwrap().item {
            LogItem::Start(start) => runs.push(Run {
                start,
                events: Vec::new(),
            }),
            LogItem::Event(event) => runs.last_mut().unwrap().events.push(event),
            other => panic!("an import writes no {other:?}"),
        }
    }
    runs
}

type EkfIns = Ins<Ekf<NavState15<f64>>, f64, 0, 15>;

/// Runs an EKF over a run, and gives each report to `report` with the solution just after its event.
/// Every event must be taken without an error.
fn replay(run: &Run, mut report: impl FnMut(&MeasurementReport, &EkfIns)) -> EkfIns {
    let start = &run.start;
    let noise = InsNoise {
        accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.05),
        gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-3),
        accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
        gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-5),
        baro_bias: BaroBiasWalk::from_si(0.0),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::LIGHT_TURBULENCE,
        blocks: strapdown::BlockNoise::DEFAULT,
    };
    let filter: Ekf<NavState15<f64>> = Ekf::new(start.mean(), Dense::new(start.covariance().unwrap()).unwrap())
        .unwrap()
        .with_covariance_reset(true);
    let mut ins = Ins::new(filter, start.time, InsConfig::new(noise)).unwrap();
    for event in &run.events {
        let mut reports = Vec::new();
        ins.handle(event, &mut |made| reports.push(made)).unwrap();
        for made in &reports {
            report(made, &ins);
        }
    }
    ins
}

/// Imports a table that can be imported, and reads back its log.
fn import(name: &str, table: &Table, options: TableOptions) -> (ImportSummary, Vec<Run>) {
    let path = write_table(name, table);
    let summary = import_file(&path, options).unwrap();
    let runs = read_runs(&path.with_extension("mcap"));
    // Every run must be one that an INS takes from its start to its end.
    for run in &runs {
        replay(run, |_, _| ());
    }
    assert_eq!(summary.segments, runs.len());
    let count = |of: fn(&Run) -> usize| runs.iter().map(of).sum::<usize>();
    assert_eq!(summary.imu_samples, count(|run| run.increments().len()));
    assert_eq!(summary.fixes, count(|run| run.fixes().len()));
    assert_eq!(summary.gaps, count(|run| run.gaps().len()));
    (summary, runs)
}

/// The message of a table that cannot be imported.
fn import_error(name: &str, table: &Table) -> String {
    import_file(&write_table(name, table), start_stamps(0.0))
        .unwrap_err()
        .to_string()
}

/// Checks that each increment of `run` is that of the row of a [`Table::numbered`] with `spacing`
/// whose interval ends when the increment does, if the first row's interval starts at zero.
fn check_increments(run: &Run, spacing: u64) {
    for (end, increment) in run.increments() {
        let row = usize::try_from(end.div_euclid(spacing).saturating_sub(1)).unwrap();
        let seconds = spacing as f64 / 1e6;
        assert_eq!(increment.interval, Micros(spacing), "row {row}");
        let error = increment.angle - Vec3::imu_axes::<angle::radian>(0.0, 0.0, rate_of(row) * seconds);
        assert!(error.norm().get::<angle::radian>() < 1e-15, "row {row}");
        let error = increment.velocity - Vec3::imu_axes::<velocity::meter_per_second>(0.0, 0.0, 9.8 * seconds);
        assert!(error.norm().get::<velocity::meter_per_second>() < 1e-14, "row {row}");
    }
}

/// Time zero is the start of the first row's interval, so the increments of both conventions lie at
/// the same times. What differs is where a row's fix, at its stamp, falls among them.
#[test]
fn start_and_end_stamps_shift_the_imu_by_one_row() {
    let table = Table::still(5, 1_000_000).numbered();

    let (summary, runs) = import("stamps_start", &table, start_stamps(0.0));
    let expected = ImportSummary {
        imu_samples: 5,
        fixes: 4,
        segments: 1,
        ..ImportSummary::default()
    };
    assert_eq!(summary, expected);
    // Row 0's fix is at the start of its interval, so the run has every row.
    assert_eq!(runs[0].start.time, Micros(0));
    assert_eq!(runs[0].fix_times(), [1_000_000, 2_000_000, 3_000_000, 4_000_000]);
    check_increments(&runs[0], 1_000_000);

    let (summary, runs) = import("stamps_end", &table, end_stamps(0.0));
    let expected = ImportSummary {
        imu_samples: 4,
        fixes: 4,
        segments: 1,
        ..ImportSummary::default()
    };
    assert_eq!(summary, expected);
    // Row 0's fix is at the end of its interval, so the run starts with row 1.
    assert_eq!(runs[0].start.time, Micros(1_000_000));
    assert_eq!(runs[0].fix_times(), [2_000_000, 3_000_000, 4_000_000, 5_000_000]);
    check_increments(&runs[0], 1_000_000);
}

#[test]
fn the_fix_offset_moves_only_fixes() {
    let table = Table::still(6, 1_000_000).numbered();
    let (_, plain) = import("offset_none", &table, start_stamps(0.0));

    let (summary, late) = import("offset_late", &table, start_stamps(0.25));
    assert_eq!((summary.fixes, summary.dropped_fixes), (5, 0));
    // The run starts at the first stamp after its first fix.
    assert_eq!(late[0].start.time, Micros(1_000_000));
    assert_eq!(
        late[0].fix_times(),
        [1_250_000, 2_250_000, 3_250_000, 4_250_000, 5_250_000]
    );
    assert_eq!(late[0].increments(), plain[0].increments()[1..]);

    // Row 0's fix is now before the first IMU data, so no run can use it.
    let (summary, early) = import("offset_early", &table, start_stamps(-0.25));
    assert_eq!((summary.fixes, summary.dropped_fixes), (4, 1));
    assert_eq!(early[0].start.time, Micros(1_000_000));
    assert_eq!(early[0].fix_times(), [1_750_000, 2_750_000, 3_750_000, 4_750_000]);
    assert_eq!(early[0].increments(), plain[0].increments()[1..]);
}

#[test]
fn an_offset_that_is_not_finite_is_an_error() {
    let path = write_table("offset_bad", &Table::still(3, 1_000_000));
    for offset in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let message = import_file(&path, start_stamps(offset)).unwrap_err().to_string();
        assert!(message.contains("offset"), "{message}");
    }
}

/// One over 10 s either way is taken for a mistake, such as milliseconds that were called seconds.
#[test]
fn an_offset_of_more_than_ten_seconds_is_an_error() {
    let path = write_table("offset_limit", &Table::still(30, 1_000_000));
    for offset in [10.0, -10.0] {
        import_file(&path, start_stamps(offset)).unwrap();
    }
    for offset in [10.000_001, -10.000_001, 11.0, 805.0, -805.0] {
        let message = import_file(&path, start_stamps(offset)).unwrap_err().to_string();
        let expected = format!(
            "{}: a fix offset of {offset} s cannot be used: it is in seconds, and at most 10 either way",
            path.display()
        );
        assert_eq!(message, expected);
    }
}

/// A row without a place has no fix, so nothing is dropped. One whose fix is marked invalid has a fix
/// that no run can use.
#[test]
fn blank_gnss_cells_give_no_fix() {
    let mut table = Table::still(12, 1_000_000);
    for (row, column, value) in [(2, "latitude", ""), (4, "longitude", "NaN"), (6, "altitude", "")] {
        table.set(row, column, value);
    }
    for column in PLACE {
        table.set(8, column, "");
    }
    let (summary, runs) = import("blank_gnss", &table, start_stamps(0.0));
    assert_eq!((summary.fixes, summary.dropped_fixes), (7, 0));
    assert_eq!(
        runs[0].fix_times(),
        [1, 3, 5, 7, 9, 10, 11].map(|second| second * 1_000_000)
    );

    table.set(10, "horizontalAccuracy", "-1");
    let (summary, _) = import("invalid_gnss", &table, start_stamps(0.0));
    assert_eq!((summary.fixes, summary.dropped_fixes), (6, 1));

    // A latitude beyond the pole is no position, but the row has a fix.
    table.set(11, "latitude", "95");
    let (summary, _) = import("beyond_the_pole", &table, start_stamps(0.0));
    assert_eq!((summary.fixes, summary.dropped_fixes), (5, 2));
}

/// A blank speed leaves a fix without a velocity, which cannot start a run.
#[test]
fn a_fix_has_what_the_row_says() {
    let mut table = Table::still(4, 1_000_000);
    table.set(0, "speed", "");
    for row in 1..4 {
        table.set(row, "speed", "2");
        table.set(row, "bearing", "90");
    }
    table.set(2, "speed", "NaN");
    let (summary, runs) = import("what_the_row_says", &table, start_stamps(0.0));
    assert_eq!((summary.fixes, summary.dropped_fixes), (2, 1));
    assert_eq!(runs[0].start.time, Micros(1_000_000));
    let fixes = runs[0].fixes();
    assert_eq!(fixes[0].1.velocity, FixVelocity::None);
    let FixVelocity::Ground {
        north,
        east,
        covariance,
    } = fixes[1].1.velocity
    else {
        panic!("row 3 has a velocity");
    };
    let [north, east] = [north, east].map(|speed| speed.get::<velocity::meter_per_second>());
    assert!((east - 2.0).abs() < 1e-12 && north.abs() < 1e-12);
    assert!((covariance.si()[(0, 0)] - 0.25).abs() < 1e-12);
    let expected = Matrix3::from_diagonal(&Vector3::new(16.0, 16.0, 9.0));
    assert!((fixes[1].1.position_covariance.si() - expected).amax() < 1e-12);
}

/// A receiver without a height states a vertical accuracy of -1.
#[test]
fn a_negative_vertical_accuracy_makes_a_fix_without_a_height() {
    let mut table = Table::still(4, 1_000_000);
    table.set(2, "verticalAccuracy", "-1");
    let (summary, runs) = import("no_height", &table, start_stamps(0.0));
    // The first row makes the start.
    assert_eq!((summary.fixes, summary.dropped_fixes), (3, 0));
    let has_height: Vec<_> = runs[0].fixes().iter().map(|(_, fix)| fix.has_height).collect();
    assert_eq!(has_height, [true, false, true]);
}

/// The heading is far less certain than the tilt, which gravity shows.
#[test]
fn a_start_states_its_uncertainty() {
    let (_, runs) = import("uncertainty", &Table::still(2, 1_000_000), start_stamps(0.0));
    let expected = StartSigmas {
        position: Length::new::<length::meter>(4.0),
        velocity: Velocity::new::<velocity::meter_per_second>(1.0),
        tilt: Angle::new::<angle::radian>(0.3),
        heading: Angle::new::<angle::radian>(1.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.1),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(3.2e-3),
        baro_bias: Length::default(),
        mag_bias: MagneticFluxDensity::default(),
    };
    assert_eq!(runs[0].start.sigmas, expected);
}

/// At 10 Hz, rows 21 to 25 leave a hole of 0.5 s, and rows 21 to 70 one of 5 s. In the log, both
/// conventions have the same hole, since each row's interval moves with the time zero. Their fixes
/// are one row apart.
#[test]
fn a_short_hole_is_a_gap_and_a_long_one_a_new_segment() {
    let table = Table::still(100, 100_000).numbered();
    for (name, options, shift) in [("start", start_stamps(0.0), 0), ("end", end_stamps(0.0), 100_000)] {
        let (summary, runs) = import(&format!("gap_{name}"), &table.without(21, 26), options);
        assert_eq!((summary.gaps, summary.segments, summary.dropped_fixes), (1, 1, 0));
        assert_eq!(runs[0].gaps(), [(2_100_000, 2_600_000)]);
        // The row before the hole covers one row spacing, as every other row does.
        check_increments_around_a_hole(&runs[0], 2_100_000, 2_600_000);
        assert!(runs[0].fix_times().contains(&(2_000_000 + shift)));
        assert!(runs[0].fix_times().contains(&(2_600_000 + shift)));

        let (summary, runs) = import(&format!("restart_{name}"), &table.without(21, 71), options);
        assert_eq!((summary.gaps, summary.segments, summary.dropped_fixes), (0, 2, 0));
        assert_eq!(summary.fixes, 100 - 50 - 2);
        assert_eq!(runs[0].increments().last().unwrap().0, 2_100_000);
        assert_eq!(runs[1].start.time, Micros(7_100_000 + shift));
        assert_eq!(runs[1].increments()[0].0, 7_200_000 + shift);
        assert_eq!(runs[1].increments().last().unwrap().0, 10_000_000);
    }
}

/// Every increment of `run`, whose hole lasts from `from` to `to`, spans one row of 0.1 s, on either
/// side of the hole.
fn check_increments_around_a_hole(run: &Run, from: u64, to: u64) {
    let increments = run.increments();
    assert!(
        increments
            .iter()
            .all(|(_, increment)| increment.interval == Micros(100_000))
    );
    let ends: Vec<u64> = increments.iter().map(|(end, _)| *end).collect();
    assert!(ends.contains(&from) && ends.contains(&to.saturating_add(100_000)));
    assert!(ends.iter().all(|end| *end <= from || *end > to));
}

/// A spacing of three times the median is no hole, and a hole of exactly 1 s is still a gap.
#[test]
fn the_limits_of_a_hole_are_exact() {
    let table = Table::still(100, 100_000);
    let counts = |name: &str, missing: usize| {
        let (summary, runs) = import(name, &table.without(21, 21 + missing), start_stamps(0.0));
        (summary.gaps, summary.segments, runs)
    };
    let (gaps, segments, runs) = counts("limit_stretched", 2);
    assert_eq!((gaps, segments), (0, 1));
    assert!(runs[0].increments().iter().any(|(end, increment)| {
        // The row before the missing ones covers up to the next.
        *end == 2_300_000 && increment.interval == Micros(300_000)
    }));
    let (gaps, segments, runs) = counts("limit_hole", 3);
    assert_eq!((gaps, segments), (1, 1));
    assert_eq!(runs[0].gaps(), [(2_100_000, 2_400_000)]);
    let (gaps, segments, _) = counts("limit_gap", 10);
    assert_eq!((gaps, segments), (1, 1));
    let (gaps, segments, _) = counts("limit_restart", 11);
    assert_eq!((gaps, segments), (0, 2));
}

/// Both forms of a time can be in one file.
#[test]
fn times_with_and_without_a_fraction_mix() {
    let table = Table::still(6, 500_000).numbered();
    let text = table.text();
    assert!(text.contains("00:00:01+00:00") && text.contains("00:00:01.500000+00:00"));
    let (summary, runs) = import("mixed_times", &table, start_stamps(0.0));
    assert_eq!(summary.imu_samples, 6);
    check_increments(&runs[0], 500_000);
}

/// A few rows out of order cost only themselves.
#[test]
fn a_row_out_of_order_is_skipped() {
    let table = Table::still(300, 1_000_000).numbered();
    let (reference, expected) = import("order_reference", &table, start_stamps(0.0));
    let mut shuffled = table.clone();
    // A row that repeats a stamp, and one from the past, each with numbers that would show.
    for (after, copied) in [(3, 3), (5, 2)] {
        let mut row = table.rows[copied].clone();
        row[Table::column("gyro_x")] = "1000".to_owned();
        row[Table::column("latitude")] = "46".to_owned();
        shuffled.rows.insert(after + 1, row);
    }
    let (summary, runs) = import("out_of_order", &shuffled, start_stamps(0.0));
    let skipped = ImportSummary {
        skipped_samples: 2,
        ..reference
    };
    assert_eq!(summary, skipped);
    assert_eq!(runs[0].events, expected[0].events);
}

/// One stamp that is too far ahead would cost every row up to its time.
#[test]
fn a_stamp_far_ahead_is_refused() {
    const HOUR: u64 = 3600;
    // Rows 1 s apart. The header is line 1, so row 0 is on line 2.
    let with_ahead = |rows: std::ops::Range<u64>| {
        let mut table = Table::still(300, 1_000_000);
        for row in rows {
            table.set(
                usize::try_from(row).unwrap(),
                "time",
                &time_cell((row + HOUR) * 1_000_000),
            );
        }
        table
    };
    let mut also_out_of_order = with_ahead(150..151);
    also_out_of_order.rows.swap(20, 21);
    for (name, table, line, lost) in [
        ("ahead_in_the_middle", with_ahead(150..151), 152, 149),
        ("ahead_at_the_start", with_ahead(0..1), 2, 299),
        ("several_ahead", with_ahead(150..155), 152, 145),
        ("ahead_after_a_swap", also_out_of_order, 152, 150),
    ] {
        let message = import_error(name, &table);
        let expected = [
            format!("table.csv: line {line}: time jumps ahead"),
            format!("{lost} of its 300 rows"),
            "correct".to_owned(),
        ];
        for part in expected {
            assert!(message.contains(&part), "{name}: no `{part}` in: {message}");
        }
    }
}

/// Where no stamp is ahead, the first row that would be skipped shows what is wrong.
#[test]
fn rows_that_go_back_or_share_a_stamp_are_refused() {
    let mut set_back = Table::still(300, 1_000_000);
    for row in 100..300_u64 {
        let time = time_cell((row - 90) * 1_000_000);
        set_back.set(usize::try_from(row).unwrap(), "time", &time);
    }
    // Ten rows a second, whose stamps leave the fraction out.
    let mut whole_seconds = Table::still(300, 100_000);
    for row in 0..300_u64 {
        let time = time_cell(row / 10 * 1_000_000);
        whole_seconds.set(usize::try_from(row).unwrap(), "time", &time);
    }
    for (name, table, line, lost) in [
        // Rows 100 to 189 are at 10 to 99 s, which have been.
        ("set_back", set_back, 102, 90),
        ("whole_seconds", whole_seconds, 3, 270),
    ] {
        let message = import_error(name, &table);
        let expected = [
            format!("table.csv: line {line}: this row is not later"),
            format!("{lost} of its 300 rows"),
        ];
        for part in expected {
            assert!(message.contains(&part), "{name}: no `{part}` in: {message}");
        }
    }
}

/// The limit is 1 % of the rows, those that are skipped included.
#[test]
fn up_to_one_row_in_a_hundred_may_be_skipped() {
    let with_repeated = |repeated: usize| {
        let mut table = Table::still(200 - u64::try_from(repeated).unwrap(), 1_000_000);
        for row in 1..=repeated {
            table.rows.insert(row * 20, table.rows[row * 20 - 1].clone());
        }
        assert_eq!(table.rows.len(), 200);
        table
    };
    let (summary, _) = import("one_percent", &with_repeated(2), start_stamps(0.0));
    assert_eq!((summary.skipped_samples, summary.imu_samples), (2, 198));
    let message = import_error("over_one_percent", &with_repeated(3));
    assert!(
        message.contains("line 22") && message.contains("3 of its 200 rows"),
        "{message}"
    );
}

/// A row's orientation is an average over its interval, so it counts as measured at its middle. The
/// rows are uneven here, so that the start or the end of an interval would pick another row.
#[test]
fn an_orientation_belongs_to_the_middle_of_its_row() {
    let heading = RollPitchHeading {
        heading: Angle::new::<angle::radian>(1.0),
        ..RollPitchHeading::default()
    };
    let turned = *Rot::<Body, Ned>::from_roll_pitch_heading(heading).raw();
    for (name, stamps, offset, start, expected) in [
        // Rows from 0 to 1 s and from 1 to 3 s: the middle of the first is nearer to 1 s.
        ("middle_first", [0, 1, 3, 4], 0.2, 1_000_000, 0),
        // Rows from 0 to 2 s and from 2 to 3 s: the middle of the second is nearer to 2 s.
        ("middle_second", [0, 2, 3, 4], 1.2, 2_000_000, 1),
    ] {
        let mut table = Table::still(4, 1_000_000);
        for (row, stamp) in stamps.into_iter().enumerate() {
            table.set(row, "time", &time_cell(stamp * 1_000_000));
        }
        for (column, value) in [("qw", turned.w), ("qz", turned.k)] {
            table.set(1, column, &value);
        }
        let (_, runs) = import(name, &table, start_stamps(offset));
        assert_eq!(runs[0].start.time, Micros(start));
        let (_, plain) = import(
            &format!("{name}_plain"),
            &Table::still(4, 1_000_000),
            start_stamps(offset),
        );
        let turn = runs[0].start.attitude.raw().angle_to(plain[0].start.attitude.raw());
        assert!((turn - f64::from(expected)).abs() < 1e-4, "{name}: {turn}");
    }
}

#[test]
fn upside_down_gravity_is_corrected() {
    let mut table = Table::still(5, 1_000_000);
    for row in 0..5 {
        table.set(row, "acc_z", "-9.8");
    }
    let (summary, runs) = import("upside_down", &table, start_stamps(0.0));
    assert!(summary.force_sign_flipped);
    assert!(
        runs[0]
            .increments()
            .iter()
            .all(|(_, sample)| sample.velocity.get::<velocity::meter_per_second>().z > 9.0)
    );
}

#[test]
fn a_bad_cell_is_an_error_that_names_the_line() {
    for (column, value) in [
        ("gyro_y", ""),
        ("acc_x", "NaN"),
        ("acc_z", "inf"),
        ("time", ""),
        ("time", "yesterday"),
        ("time", "2025-01-01 00:00:03"),
    ] {
        let mut table = Table::still(10, 1_000_000);
        table.set(3, column, value);
        let message = import_error("bad_cell", &table);
        // The header is line 1.
        assert!(
            message.contains("table.csv") && message.contains("line 5") && message.contains(column),
            "{column} `{value}`: {message}"
        );
    }
}

/// The turn about the vertical of row `row` of a [`Table::turning`], in radians.
fn turn_of(row: usize) -> f64 {
    0.1 * row as f64
}

/// What can be wrong with a row's orientation, so that the row has none.
#[derive(Clone, Copy, Debug)]
enum Bad {
    /// Quaternions of both signs averaged out, to all but zero.
    Cancelled,
    Zero,
    /// Of length 0.4.
    Short,
    Blank,
    NotFinite,
}

const BAD: [Bad; 5] = [Bad::Cancelled, Bad::Zero, Bad::Short, Bad::Blank, Bad::NotFinite];

impl Table {
    /// Gives each row another orientation, so that the start of a run shows which row it is from.
    fn turning(mut self) -> Self {
        for row in 0..self.rows.len() {
            self.orient(row, 1.0);
        }
        self
    }

    /// Gives row `row` of a [`Table::turning`] its orientation, as a quaternion of `length`.
    fn orient(&mut self, row: usize, length: f64) {
        let half = turn_of(row) / 2.0;
        self.set(row, "qw", &(length * half.cos()));
        self.set(row, "qz", &(length * half.sin()));
    }

    fn spoil(&mut self, row: usize, bad: Bad) {
        match bad {
            Bad::Cancelled => {
                for (column, value) in [("qw", "2e-4"), ("qx", "2e-4"), ("qy", "-2e-4"), ("qz", "2e-4")] {
                    self.set(row, column, value);
                }
            }
            Bad::Zero => {
                self.set(row, "qw", "0");
                self.set(row, "qz", "0");
            }
            Bad::Short => self.orient(row, 0.4),
            Bad::Blank => {
                for column in ["qw", "qx", "qy", "qz"] {
                    self.set(row, column, "");
                }
            }
            Bad::NotFinite => self.set(row, "qy", "inf"),
        }
    }
}

/// How far the start of `run` is turned from that of `reference`, in radians.
fn turn_between(run: &Run, reference: &Run) -> f64 {
    run.start.attitude.raw().angle_to(reference.start.attitude.raw())
}

/// A run of a table at 10 Hz that starts without any turn.
fn unturned(name: &str) -> Run {
    let (_, mut runs) = import(name, &Table::still(30, 100_000), start_stamps(0.0));
    runs.remove(0)
}

/// A row without an orientation is used for everything else.
#[test]
fn a_bad_orientation_in_the_middle_changes_nothing() {
    let table = Table::still(30, 100_000).numbered().turning();
    let (reference, expected) = import("middle_reference", &table, start_stamps(0.0));
    for bad in BAD {
        let mut spoiled = table.clone();
        spoiled.spoil(15, bad);
        let (summary, runs) = import(&format!("middle_{bad:?}"), &spoiled, start_stamps(0.0));
        assert_eq!(summary, reference, "{bad:?}");
        assert_eq!(runs[0].start, expected[0].start, "{bad:?}");
        assert_eq!(runs[0].events, expected[0].events, "{bad:?}");
    }
}

/// The run still starts at its first fix, with the orientation of the nearest row that has one.
#[test]
fn a_run_starts_with_the_nearest_good_orientation() {
    let reference = unturned("nearest_reference");
    let table = Table::still(30, 100_000).turning();
    for bad in BAD {
        let mut spoiled = table.clone();
        spoiled.spoil(0, bad);
        let (_, runs) = import(&format!("first_{bad:?}"), &spoiled, start_stamps(0.0));
        assert_eq!(runs[0].start.time, Micros(0), "{bad:?}");
        let turn = turn_between(&runs[0], &reference);
        assert!((turn - turn_of(1)).abs() < 1e-6, "{bad:?}: {turn}");

        // A second run, after a hole, whose first row has none.
        let mut spoiled = table.without(5, 20);
        spoiled.spoil(5, bad);
        let (_, runs) = import(&format!("second_{bad:?}"), &spoiled, start_stamps(0.0));
        assert_eq!(runs[1].start.time, Micros(2_000_000), "{bad:?}");
        let turn = turn_between(&runs[1], &reference);
        assert!((turn - turn_of(21)).abs() < 1e-3, "{bad:?}: {turn}");
    }
}

/// A quaternion of length 0.6 is still an orientation.
#[test]
fn a_quaternion_that_is_not_too_short_is_used() {
    let reference = unturned("short_reference");
    let mut table = Table::still(30, 100_000);
    // Rows 0 and 1 are turned by 1 rad and by nothing, and row 0 is shortened.
    for (column, value) in [("qw", 0.6 * 0.5_f64.cos()), ("qz", 0.6 * 0.5_f64.sin())] {
        table.set(0, column, &value);
    }
    let (_, runs) = import("short_enough", &table, start_stamps(0.0));
    let turn = turn_between(&runs[0], &reference);
    assert!((turn - 1.0).abs() < 1e-6, "{turn}");
}

/// The sign of the force comes from the first 400 rows that have an orientation.
#[test]
fn the_sign_check_passes_over_rows_without_an_orientation() {
    let mut table = Table::still(900, 100_000);
    for row in 0..900 {
        if row < 450 {
            table.spoil(row, Bad::Blank);
        } else {
            table.set(row, "acc_z", "-9.8");
        }
    }
    let (summary, _) = import("sign_oriented", &table, start_stamps(0.0));
    assert!(summary.force_sign_flipped);
}

#[test]
fn a_table_without_any_orientation_is_an_error() {
    let mut table = Table::still(10, 1_000_000);
    for row in 0..10 {
        table.spoil(row, BAD[row % BAD.len()]);
    }
    let message = import_error("no_orientation", &table);
    assert!(
        message.contains("table.csv") && message.contains("no row has an orientation"),
        "{message}"
    );
    assert!(!message.contains("gravity") && !message.contains("NaN"), "{message}");
}

#[test]
fn a_table_needs_two_rows_and_its_columns() {
    for count in [0, 1] {
        let message = import_error("too_few_rows", &Table::still(count, 1_000_000));
        assert!(
            message.contains("table.csv") && message.contains("two rows"),
            "{message}"
        );
    }
    let path = write_table("no_column", &Table::still(3, 1_000_000));
    let text = fs::read_to_string(&path).unwrap().replace("gyro_y", "gyro_w");
    fs::write(&path, text).unwrap();
    let message = import_file(&path, start_stamps(0.0)).unwrap_err().to_string();
    assert!(
        message.contains("table.csv") && message.contains("`gyro_y`"),
        "{message}"
    );
}

/// A file of a raw recording is easily taken for a table.
#[test]
fn a_raw_sensor_file_is_answered_with_a_hint() {
    let path = empty_folder("raw_file").join("Gyroscope.csv");
    fs::write(&path, "time,seconds_elapsed,z,y,x\n1,0,0,0,0\n").unwrap();
    let message = import_file(&path, start_stamps(0.0)).unwrap_err().to_string();
    assert!(
        message.contains("`gyro_x`") && message.contains("--from sensor-logger"),
        "{message}"
    );
}

/// Runs `strapdown import` with `arguments`, then the recording and the output.
fn run_command(arguments: &[&str], recording: &Path, output: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_strapdown"))
        .arg("import")
        .args(arguments)
        .arg(recording)
        .arg("-o")
        .arg(output)
        .output()
        .unwrap()
}

/// What a command that fails says, without having written anything.
fn refusal(name: &str, arguments: &[&str]) -> String {
    let path = write_table(name, &Table::still(3, 1_000_000));
    let output = path.with_extension("mcap");
    let done = run_command(arguments, &path, &output);
    assert!(!done.status.success(), "{arguments:?}");
    assert!(!output.exists());
    String::from_utf8(done.stderr).unwrap()
}

#[test]
fn stamps_must_be_stated() {
    let message = refusal("no_stamps", &["--from", "table"]);
    assert!(message.contains("--stamps"), "{message}");
}

#[test]
fn options_that_cannot_be_used_are_refused() {
    let message = refusal("folder_option", &["--from", "sensor-logger", "--stamps", "start"]);
    assert!(
        message.contains("--stamps") && message.contains("sensor-logger"),
        "{message}"
    );
    let message = refusal("bad_stamps", &["--from", "table", "--stamps", "middle"]);
    assert!(message.contains("middle"), "{message}");
    let message = refusal(
        "nan_offset",
        &["--from", "table", "--stamps", "start", "--fix-offset-s", "NaN"],
    );
    assert!(message.contains("a fix offset of NaN s"), "{message}");
}

/// The option used to have no unit. Clap answers with the one that has it.
#[test]
fn the_offset_option_needs_its_unit() {
    let message = refusal(
        "offset_without_unit",
        &["--from", "table", "--stamps", "start", "--fix-offset", "0.8"],
    );
    for part in ["unexpected argument '--fix-offset'", "'--fix-offset-s'"] {
        assert!(message.contains(part), "no {part} in: {message}");
    }

    let path = write_table("offset_with_unit", &Table::still(5, 1_000_000));
    let output = path.with_extension("mcap");
    let arguments = ["--from", "table", "--stamps", "start", "--fix-offset-s", "0.8"];
    let done = run_command(&arguments, &path, &output);
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
    assert_eq!(read_runs(&output)[0].fix_times()[0], 1_800_000);
}

#[test]
fn the_command_imports_a_table_and_prints_the_counts() {
    let path = write_table("command", &Table::still(5, 1_000_000));
    let output = path.with_extension("mcap");
    let arguments = ["--from", "table", "--stamps", "end", "--fix-offset-s", "-0.5"];
    let done = run_command(&arguments, &path, &output);
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
    let printed = String::from_utf8(done.stdout).unwrap();
    assert!(
        printed.contains("IMU samples: 4") && printed.contains("GNSS fixes: 4"),
        "{printed}"
    );
    assert_eq!(read_runs(&output)[0].fix_times()[0], 1_500_000);

    // The table is never written over.
    let before = fs::read(&path).unwrap();
    let done = run_command(&arguments, &path, &path);
    assert!(!done.status.success());
    assert_eq!(fs::read(&path).unwrap(), before);
}

/// How long the simulated table is, in rows of 1 s.
const SIMULATED_ROWS: u64 = 300;
/// How far into its row each simulated fix is measured, in microseconds.
const INTO_THE_ROW: u64 = 300_000;
/// The standard deviations of the simulated fixes' position along north, east and down, in metres.
const POSITION_NOISE: [f64; 3] = [1.5, 1.5, 3.0];

/// 15 m/s north, weaving east and west every 20 s with up to 4 m/s^2, so that the motion changes
/// noticeably from one second to the next. It does not roll, since a table that averages over a
/// second cannot follow a fast motion.
fn motion() -> PrescribedMotion<Weave> {
    let weave = Weave::new(
        Velocity::new::<velocity::meter_per_second>(15.0),
        Acceleration::new::<acceleration::meter_per_second_squared>(4.0),
        Time::new::<time::second>(20.0),
        AngularVelocity::new::<angular_velocity::radian_per_second>(0.0),
        // As in the default, though without a roll rate it changes nothing.
        Frequency::new::<frequency::hertz>(2.0),
    )
    .unwrap();
    PrescribedMotion::new(
        Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(45.0),
                longitude: Angle::new::<angle::degree>(10.0),
            },
            Length::new::<length::meter>(100.0),
        )
        .unwrap(),
        weave,
    )
}

/// What a 100 Hz IMU and a receiver report, as a table of the kind that v1 replayed: each row holds
/// the mean rate and force over the second from its stamp on, the orientation at its middle and the
/// fix that was measured [`INTO_THE_ROW`].
fn simulated_table() -> Table {
    let receiver = GnssErrors {
        sky: None,
        position_ned: POSITION_NOISE.map(Length::new::<length::meter>),
        velocity_ned: [0.1, 0.1, 0.1].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(1_000_000),
        first_at: Micros(INTO_THE_ROW),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    };
    let duration = Micros(SIMULATED_ROWS * 1_000_000);
    let mut sensors = SimulatedSensors::new(
        motion(),
        ImuErrors::bmi088(),
        Micros(10_000),
        Some(receiver),
        duration,
        Seed::single(5),
    )
    .unwrap();
    let ned_to_enu = UnitQuaternion::from_matrix(&Matrix3::new(0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0));

    let mut table = Table::still(SIMULATED_ROWS, 1_000_000);
    let (mut angle, mut velocity) = (Vector3::zeros(), Vector3::zeros());
    while let Ok(Some(event)) = sensors.next() {
        let time = event.measured_at.0;
        match event.sample {
            SensorSample::Imu(increment) => {
                angle += increment.angle.get::<angle::radian>();
                velocity += increment.velocity.get::<velocity::meter_per_second>();
                if time % 1_000_000 != 0 {
                    continue;
                }
                let row = usize::try_from((time / 1_000_000).saturating_sub(1)).unwrap();
                let truth = motion().truth(Micros(time.saturating_sub(500_000)));
                let ned_to_ecef = Geodetic::from_ecef(&truth.position).unwrap().ned_to_ecef();
                let orientation = ned_to_enu * ned_to_ecef.raw().inverse() * truth.attitude.raw();
                for (column, value) in [
                    ("qw", orientation.w),
                    ("qx", orientation.i),
                    ("qy", orientation.j),
                    ("qz", orientation.k),
                    ("gyro_x", angle.x),
                    ("gyro_y", angle.y),
                    ("gyro_z", angle.z),
                    ("acc_x", velocity.x),
                    ("acc_y", velocity.y),
                    ("acc_z", velocity.z),
                ] {
                    table.set(row, column, &value);
                }
                (angle, velocity) = (Vector3::zeros(), Vector3::zeros());
            }
            SensorSample::Gnss(fix) => {
                let row = usize::try_from(time / 1_000_000).unwrap();
                let place = Geodetic::from_ecef(&fix.position).unwrap();
                let FixVelocity::Full { velocity, .. } = fix.velocity else {
                    panic!("the simulated receiver reports every component of the velocity");
                };
                let along_ned = (place.ned_to_ecef().inverse() * velocity).get::<velocity::meter_per_second>();
                let (north, east) = (along_ned.x, along_ned.y);
                for (column, value) in [
                    ("latitude", place.latitude().get::<angle::degree>()),
                    ("longitude", place.longitude().get::<angle::degree>()),
                    ("altitude", place.height().get::<length::meter>()),
                    ("horizontalAccuracy", POSITION_NOISE[0]),
                    ("verticalAccuracy", POSITION_NOISE[2]),
                    ("speed", north.hypot(east)),
                    ("bearing", east.atan2(north).to_degrees().rem_euclid(360.0)),
                    ("speedAccuracy", 0.1),
                ] {
                    table.set(row, column, &value);
                }
            }
            _ => panic!("the simulated sensors have no gaps"),
        }
    }
    table
}

/// How an EKF did over a run.
#[derive(Debug)]
struct Score {
    /// The mean normalised innovation squared of the fixes' positions, which have 3 numbers each.
    position_nis: f64,
    /// That of their velocities over the ground, which have 2.
    velocity_nis: f64,
    /// The RMS distance from the truth just after each position, in metres.
    position_error: f64,
    /// The RMS difference from the true velocity at the same times, in m/s.
    velocity_error: f64,
}

/// Replays the simulated run, whose log's time zero is `shift` microseconds before the simulation's.
fn score(run: &Run, shift: u64) -> Score {
    let (mut position_nis, mut velocity_nis) = (0.0, 0.0);
    let (mut position_squares, mut velocity_squares) = (0.0, 0.0);
    let (mut positions, mut velocities) = (0, 0);
    replay(run, |report, ins| {
        if report.kind == MeasurementKind::GnssPosition {
            let solution = ins.solution();
            let truth = motion().truth(Micros(solution.time.0.saturating_sub(shift)));
            position_nis += report.nis.unwrap();
            let position_error = (solution.position - truth.position).norm();
            position_squares += position_error.get::<length::meter>().powi(2);
            let velocity_error = (solution.velocity - truth.velocity).norm();
            velocity_squares += velocity_error.get::<velocity::meter_per_second>().powi(2);
            positions = u32::saturating_add(positions, 1);
        } else {
            velocity_nis += report.nis.unwrap();
            velocities = u32::saturating_add(velocities, 1);
        }
    });
    Score {
        position_nis: position_nis / f64::from(positions),
        velocity_nis: velocity_nis / f64::from(velocities),
        position_error: (position_squares / f64::from(positions)).sqrt(),
        velocity_error: (velocity_squares / f64::from(positions)).sqrt(),
    }
}

/// The table is stamped at the start of its rows. Read so, the replay must do better than the fixes
/// alone; read as stamped at the end, the IMU data are a row ahead of the fixes, which must show.
#[test]
fn a_simulated_table_replays_and_the_wrong_stamps_show() {
    let table = simulated_table();
    let offset = INTO_THE_ROW as f64 / 1e6;
    let (summary, runs) = import("simulated_start", &table, start_stamps(offset));
    assert_eq!((summary.segments, summary.gaps, summary.dropped_fixes), (1, 0, 0));
    let right = score(&runs[0], 0);
    let (_, runs) = import("simulated_end", &table, end_stamps(offset));
    let wrong = score(&runs[0], 1_000_000);
    println!("stamps read as start: {right:?}\nstamps read as end: {wrong:?}");

    // The RMS error of one fix's position is the root of the sum of the three variances, 3.7 m. A
    // filter that has its IMU data at the right times averages many fixes, so it must be well inside
    // that: half. A fix's velocity is noisy by 0.1 m/s along each axis, 0.17 m/s in all. Just after
    // the position, before that velocity is fused, the error is that of a second's prediction, which
    // must stay below two fixes' worth.
    let one_fix = POSITION_NOISE.iter().map(|sigma| sigma * sigma).sum::<f64>().sqrt();
    assert!(right.position_error < one_fix / 2.0, "{right:?}");
    assert!(right.velocity_error < 0.35, "{right:?}");
    // A consistent filter's NIS averages the count of numbers: 3 for a position and 2 for a ground
    // velocity. Over 300 fixes those averages have standard deviations of sqrt(2 * 3 / 300) = 0.14
    // and sqrt(2 * 2 / 300) = 0.12, and averaging the IMU data over 1 s adds a little error on top.
    assert!(right.position_nis < 4.0 && right.velocity_nis < 3.0, "{right:?}");
    // The wrong stamps put the IMU data a second ahead of the fixes. The fixes still hold the
    // position, so it is the velocity, which the IMU data carry from one fix to the next, that shows
    // it: the acceleration changes by up to 1.3 m/s^2 in that second.
    assert!(wrong.velocity_nis > 3.0 * right.velocity_nis, "{wrong:?}");
}

/// Moving a bin's label from its start to its end must preserve its IMU interval and its fix's
/// actual measurement time. Changing the convention without the fix offset would move the fixes.
#[test]
fn restamping_a_turning_table_preserves_the_measurements() {
    let mut table = simulated_table();
    let (_, start) = import("turning_start", &table, start_stamps(0.3));
    for row in 0..table.rows.len() {
        table.set(row, "time", &time_cell((row as u64 + 1) * 1_000_000));
    }
    let (_, end) = import("turning_end", &table, end_stamps(-0.7));
    assert_eq!(start.len(), 1);
    assert_eq!(end.len(), 1);
    assert_eq!(start[0].start, end[0].start);
    assert_eq!(start[0].events, end[0].events);
}

/// The two commands, one after the other, as a user runs them on a recording.
#[test]
fn a_simulated_drive_is_imported_and_replayed_by_the_commands() {
    let path = write_table("drive", &simulated_table());
    let log = path.with_extension("mcap");
    let offset = (INTO_THE_ROW as f64 / 1e6).to_string();
    let arguments = ["--from", "table", "--stamps", "start", "--fix-offset-s", &offset];
    let done = run_command(&arguments, &path, &log);
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));

    let output = path.with_file_name("replay");
    let config = path.with_file_name("replay.toml");
    let text = format!(
        "source = {{ kind = \"recording\", path = {log:?} }}\n\
         estimator = [{{ kind = \"ekf\" }}, {{ kind = \"ukf\" }}]\n\
         output = {{ folder = {output:?} }}\n"
    );
    fs::write(&config, text).unwrap();
    let done = Command::new(env!("CARGO_BIN_EXE_strapdown"))
        .arg("replay")
        .arg(&config)
        .output()
        .unwrap();
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
    let printed = String::from_utf8(done.stdout).unwrap();
    // Every fix but the first, which starts the run, has a position and a velocity. None is an outlier.
    let measurements = SIMULATED_ROWS.saturating_sub(1).saturating_mul(2).to_string();
    for name in ["ekf", "ukf"] {
        let row = printed.lines().find(|line| line.starts_with(name)).unwrap();
        let cells: Vec<&str> = row.split_whitespace().collect();
        assert_eq!(cells[1..6], ["1", &measurements, "0", "0", "0"], "{printed}");
    }
    assert!(output.join("replay.mcap").exists() && output.join("track.svg").exists());
}
