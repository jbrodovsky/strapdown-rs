# strapdown-cli

The command-line tool of [strapdown](https://github.com/jbrodovsky/strapdown-rs). The binary is `strapdown`. It has five commands: `setup` prints a config file for a replay, `import` turns a recording into a log,
`replay` runs a log through any number of estimators, `simulate` makes many simulated runs, whose truth is known, and
`noise` finds the noise of an IMU that lay still.

## Measuring the noise of an IMU

```bash
cargo run --release -p strapdown-cli -- noise <folder or log>
```

This reads a recording in which the sensor lay still, and prints the white noise, the bias instability and the random walk
of the bias of each axis, with how sure it is. Then come the lines for a config file. A number that the recording is too short to
show is printed as a limit. If the sensor moved, a warning says so. A folder of the Sensor Logger app needs no GNSS fix
for this. [How to record, and what the numbers mean](https://github.com/jbrodovsky/strapdown-rs/blob/main/docs/tool/noise.md), is in the guide.

## Sensors by their name

```bash
cargo run --release -p strapdown-cli -- parts examples/parts.toml --json target/parts.json
```

This lists the sensors that a config can name, with their output rates, bandwidths, ranges, noise and prices, and where the numbers are
from. A dash stands for what the datasheet doesn't state. With a file, it lists the parts in that, too.

[`examples/parts.toml`](https://github.com/jbrodovsky/strapdown-rs/blob/main/examples/parts.toml) shows how to describe an IMU, a GNSS receiver, a
barometer and a magnetometer of your own, in the units of a datasheet. A config names the file with `parts = "my-parts.toml"` above its first
section, and then the part: `imu = "my-imu"`. The rules are in the documentation of `strapdown_cli::parts`.

## What a filter estimates

```bash
cargo run --release -p strapdown-cli -- states examples/replay.toml --json target/states.json
```

This lists the states of each estimator's filter in the order of its covariance, with their units and the sensor that each is there for, and which
of them each measurement shows. It takes a config for `replay` or a scenario for `simulate`, and reads no recording. [What it
says](https://github.com/jbrodovsky/strapdown-rs/blob/main/docs/tool/states.md) is in the guide.

## Importing a recording

A recording of the Sensor Logger phone app:

```bash
cargo run --release -p strapdown-cli -- import --from sensor-logger <folder> -o drive.mcap
```

This turns a folder of CSV files from the Sensor Logger phone app into a log, and prints how many
samples, fixes, gaps and segments it wrote. It also prints how many fixes it dropped, and how many
gyroscope and accelerometer rows it skipped because they were out of order. It doesn't count the
other samples that it leaves out, such as those before the first usable fix. It reads the files of
Android phones and of iPhones.

- The recording is only read. An output inside its folder is refused, and so is one that a link in
  that folder leads to.
- The log appears under its name once it is complete, and only then replaces an older one. Until then
  it is `<output>.partial`, or `<output>.partial-1` and so on if that name is taken. A failed import
  removes its own unfinished file and no other. One that is killed leaves it behind.
- A hole of up to 1 s in the IMU data becomes a gap. After a longer one, a new segment starts at the
  first fix with a position, a speed and bearing, and an orientation.
- A row of the gyroscope or the accelerometer that is not later than the one before it is skipped. If
  that would cost more than 1 % of a file's rows, the import is refused and names the line: one stamp
  that is an hour ahead would otherwise cost an hour of the recording. The same goes for a table.
- If the accelerometer reads gravity upside down, every force is negated, and the summary says so.
- An iPhone in a car can get its fixes from the car's receiver. Those have no altitude, and the phone writes 0 for it as if
  it were good to 10 m. The import writes such a fix without a height, so that a replay uses only its place.
- The barometer and the magnetometer are written at their own rates if the phone has them. The replay uses them only if
  its config says so. **Use the barometer, but not a magnetometer in a car**: see
  [the guide](https://github.com/jbrodovsky/strapdown-rs/blob/main/docs/navigation/barometer-magnetometer.md#a-phone-in-a-car).
- `--fix-offset-s <seconds>` corrects fixes that the receiver stamped late or early. See below.

What it doesn't do yet:

- From a folder, it reads only the gyroscope, accelerometer, orientation, GNSS, barometer, magnetometer and metadata files.
- From a table, it reads no barometer and no magnetometer.
- It takes the phone's orientation as it is. In a vehicle, the heading can be far off, and nothing
  in the import checks it. The log states it with a standard deviation of 1 rad, so a replay
  searches for the right one (`heading_search` below).
- It refuses an iPhone recording from version 1.51 of the app or later if "Standardise Units &
  Frames" was on, because the app then changes the orientation and doesn't say how. It also refuses
  one that may be such a recording, because its version or that setting can't be read.
- The log's body axes are the phone's own, not the vehicle's.

### Fixes that are stamped late

`--fix-offset-s <seconds>` works with both sources. It is added to each fix's stamp, so it is negative
if the fix was measured before its stamp, as in `--fix-offset-s -0.65`. It is 0 if not given and at most
10 either way, and it moves nothing but the fixes. A recording needs a negative one if its GNSS course
turns later than its gyroscope does. The log notes the offset, in its metadata record `import`.

### Tables, as version 1 replayed them

```bash
cargo run --release -p strapdown-cli -- import --from table --stamps start <file.csv> -o drive.mcap
```

This reads a recording that was resampled into one CSV file with a fixed spacing between its rows.

- `--stamps` says which end of its row each stamp is at, because the file doesn't. The tables that
  came with v1 are stamped at the `start`, and so are those that the `memsnav` package made before
  2026-12-22; those that it made since are stamped at the `end`. The wrong one shifts the IMU data by a row against the fixes.
- `--fix-offset-s` here counts from the fix's row stamp (see above). v1's 1 Hz test recording needs 0.805.
- **A table made from an iPhone recording must not be imported this way.** A table doesn't say which
  phone made it, and the orientation is read as Android reports it. Import the raw recording instead.
- A row whose quaternion is blank, not finite or shorter than 0.5 has no orientation. Its IMU data and
  fix are still used. A run starts with the orientation of the nearest row that has one, if that row's
  middle is within 1 s of the start, and otherwise at a later fix. So a table whose rows are more than
  2 s apart can't start a run. v1's
  preprocessing averaged the quaternions of each row, which shortens them where their sign changes. A
  longer one is taken as it is, although it can be off.
- A blank cell of the gyroscope or the accelerometer is an error.

The rules in full are in the documentation of `strapdown_cli::import`.

## Replaying a log

```bash
cargo run --release -p strapdown-cli -- replay examples/replay.toml
```

This runs a log through the estimators that a config file names, and prints a row for each.
[`examples/replay.toml`](https://github.com/jbrodovsky/strapdown-rs/blob/main/examples/replay.toml) replays the recording
of a real drive with an EKF and a UKF, and says how to import it first. Both are in the repository, and not in the
package on crates.io.

```toml
[source]
kind = "recording"
path = "drive.mcap"

[[estimator]]               # one section for each estimator
kind = "ekf"

[[estimator]]
name = "ukf, cautious"
kind = "ukf"
gnss_scale = 2.0

[output]
folder = "drive"
```

`strapdown setup --output replay.toml` writes such a file with every option in it, commented out, with its default and what it
does.

**Paths are relative to the folder in which the command runs**, not to that of the config. An unknown
key or part is an error, and nothing runs.

| Section | Key | What it is | Default |
|---|---|---|---|
| `[source]` | `kind` | `"recording"` | required |
| | `path` | the log, of a recording or of a simulated flight | required |
| | `date` | the day of the recording, without quotes: `date = 2026-06-21`. Only `mag` needs it, for the Earth's magnetic field; it must be in 2020 to 2029 | none |
| | `align` | whether to find the start of each run [at rest](#a-recording-that-begins-at-rest) | `false` |
| `[withhold]` | `kind` | which fixes no estimator gets: `"keep_every"` or `"outages"`. [More below](#with-fewer-and-worse-fixes) | without the section, all are given |
| | `every_s` | with `"keep_every"`: the time from one fix that is given to the next, s | required |
| | `on_s`, `off_s` | with `"outages"`: how long the fixes are given, and then how long they are not, s | required |
| `[corrupt]` | `seed` | what the added errors are drawn from; the same seed gives the same errors | 0 |
| | `position_ned_m` | standard deviations of noise that is added to the position, m along north, east and down | `[0, 0, 0]` |
| | `velocity_ned_m_s` | the same for the velocity, m/s | `[0, 0, 0]` |
| `[corrupt.lasting]` | `position_ned_m`, `position_time_constant_s` | standard deviations of an added error of the position that lasts, m, and for how long, s | `[3.5, 3.5, 5.25]`, 100 |
| | `velocity_ned_m_s`, `velocity_time_constant_s` | the same for the velocity, m/s and s | `[0, 0, 0]`, 10 |
| `[[corrupt.offset]]` | `offset_ned_m` | how far all positions are off for some time, m along north, east and down | required |
| | `from_s`, `until_s` | when that begins and ends, s after the start of the run: a fix at `from_s` itself isn't off, and one at `until_s` is | required, the end of the run |
| `parts` | | a file of [parts of your own](#sensors-by-their-name), whose names `imu` can then have. It goes above the first section | none |
| `[[estimator]]` | `kind` | `"ekf"`, `"ukf"` or `"full_state_ekf"` | required |
| | `name` | what the output calls it; no two may be the same | its kind |
| | `scheme` | `"single"`: one INS. `"federated"`: an INS for each of three GNSS receivers, which leaves out one that contradicts the others. `"cascaded"`: an INS with the first receiver, whose solution goes to another with the other receivers. The receivers after the first come as positions and velocities of the sources 1 and 2 | `"single"` |
| | `imu` | which IMU it is, for its noise: a part such as `"bmi088"`, or a grade such as `"tactical"`. [`[sensors]`](#simulating-many-runs) has all | none |
| | `imu_noise_scale` | factor on the noise of that IMU, because the vehicle shakes it; only with `imu` | 1.0 |
| | `accel_noise_m_s2_per_sqrt_hz` | accelerometer noise, m/s²/√Hz | that of `imu`, or 0.05 |
| | `gyro_noise_rad_s_per_sqrt_hz` | gyroscope noise, rad/s/√Hz | that of `imu`, or 1e-3 |
| | `accel_bias_walk_m_s2_per_sqrt_s` | random walk of the accelerometer bias, m/s²/√s | that of `imu` if it is known, or 1e-3 |
| | `gyro_bias_walk_rad_s_per_sqrt_s` | random walk of the gyroscope bias, rad/s/√s | that of `imu` if it is known, or 1e-5 |
| | `gnss_scale` | factor on the standard deviations that each receiver states, for position and velocity. The sources 1 and 2 are receivers, as under `scheme`, and other sources stay as they are | 1.0 |
| | `gnss_lasting_error_ned_m` | how far off the receiver is for longer than one fix, m along north, east and down. It is added to the stated uncertainty of the position, and changes nothing else. `[0, 0, 0]` is right for a simulated receiver without `lasting` or `sky` | what the receiver states of its fixes |
| | `gnss_timing_error_s` | how far the time of a fix may be off without the receiver saying so, s. It makes the position less sure along the way of a fast vehicle. 0.03 is a good start for an aircraft | 0 |
| | `gnss_unmodeled_velocity_m_s` | how far the velocity of a fix is off for reasons that the receiver doesn't state, m/s along each axis. 0.3 is a good start for an aircraft | 0 |
| | `unaided_acceleration_m_s2` | for a vehicle that flies: how much it accelerates on average over a second, m/s². With it, the estimator levels itself on gravity while it has no fixes. 0.3 is a good start | not used |
| | `moves_nose_first` | whether the vehicle only moves along its nose, as a rover and most boats do, and nothing that flies. The estimator then learns how much it accelerates, and starts with `unaided_acceleration_m_s2`, which this needs | `false` |
| | `gnss_lever_arm_m` | from the point that is navigated to the antenna, m along the axes of the log's IMU data: `[x, y, z]`. For a phone recording these are the phone's own, not the vehicle's | `[0, 0, 0]` |
| | `gate` | whether measurements that look wrong are rejected | `true` |
| | `gate_probability` | probability that a good measurement is accepted, between 0 and 1; not with `gate = false` | 0.999 |
| | `gate_inflation` | factor on the variance of what was measured after each rejection, 1 or more; not with `gate = false` | 4.0 |
| | `gate_forced_after` | which failure in a row is fused all the same, a whole number: with 5, four are rejected and the fifth is fused; 0 never forces one; not with `gate = false` | 5 |
| | `baro` | whether a barometer corrects the height | `false` |
| | `baro_bias_walk_m_per_sqrt_h` | random walk of the barometer's bias, m/√h; only with `baro = true` | 6.0 |
| | `mag` | whether a magnetometer corrects the heading | `false` |
| | `mag_bias_walk_ut_per_sqrt_h` | random walk of the magnetometer's bias, µT/√h; only with `mag = true` | 0.0 |
| | `unmodeled_magnetic_field_ut` | how far the field may be from the one that the estimator expects, for all reasons but noise, µT; only with `mag = true` | 5.0 |
| | `airspeed` | whether an airspeed sensor is used, and the wind estimated | `false` |
| | `least_airspeed_m_s` | the airspeed from which on it is used, m/s; only with `airspeed = true` | 8.0 |
| | `wind_walk_m_s_per_sqrt_s` | random walk of the wind along north and east, m/s/√s; only with `airspeed = true` | 0.4 |
| | `sideslip_deg` | for an aircraft that flies on its wings, not for a multirotor: how far its nose is off from where it flies to through the air, as a standard deviation, °; only with `airspeed = true`. PX4 takes 17 | none: it isn't used |
| | `imu_calibration` | whether to learn the scale errors and the misalignment of the IMU too, from how the vehicle moves while it has fixes. It starts from those that are usual for `imu`, or for a cheap IMU. Each step of the filter takes about nine times as long | `false` |
| | `standstill` | for a vehicle on the road: whether to make use of its stops, which keeps the errors small without GNSS. A drive that is perfectly smooth can pass for a stop, so not for boats and aircraft | `false` |
| | `standstill_accel_noise_m_s2_per_sqrt_hz` | accelerometer noise while the vehicle stands with its engine running, m/s²/√Hz; only with `standstill = true`. With too much, a car that creeps passes for one that stands | 0.006 |
| | `standstill_gyro_noise_rad_s_per_sqrt_hz` | gyroscope noise at the same time, rad/s/√Hz; only with `standstill = true` | 2e-4 |
| | `late_measurements` | what becomes of a measurement that the log has after newer IMU data: `"unused"`, `"rollback"` (goes back up to 64 filter steps and calculates them anew) or `"delayed_horizon"` (the filter stays 40 steps behind). A step is 10 ms or less, and each measurement splits one | `"unused"` |
| | `heading_search` | whether to try eight headings at once if the start states its own to no better than 22.5°, until one fits. Only with the scheme `single` | `true` |
| `[estimator.blocks]` | a table for each block, such as `gnss_error = { deviation_m = 3.0 }` | which blocks of states an EKF has, if not those that its sensors need. `role` is `"estimated"`, `"considered"` (its uncertainty counts, and it is never corrected) or `"left_out"`; the other keys are how uncertain it is at the start and how it changes. `strapdown setup` prints all of them, and [the guide](https://jbrodovsky.github.io/strapdown-rs/tool/states/) says more | none |
| `[output]` | `folder` | where the results go; it is made if needed | required |
| | `solution_interval_s` | least time between two solutions in the log, s; 0 writes one after every IMU sample | 0.1 |

The gate has two ways back for an estimator that is itself wrong. By default, each rejection makes it
less sure of what was measured, and the fifth failure in a row is forced: fused whatever it says. So a
receiver that is wrong for five fixes in a row has the fifth fused. With `gate_inflation = 1`, an
estimator that is sure of itself hardly moves when that happens. Growing less sure isn't enough by
itself, because the gates of positions and of velocities share one filter: while one of them rejects,
what the other accepts can throw the estimate far off, for good.

With `baro = true` or `mag = true`, the log's start must state the standard deviation of that sensor's bias:
`baro_bias_m` or `mag_bias_t`. The import of a phone's folder writes 100 m and 100 µT if it has these sensors. A table's
import doesn't write them. An estimator that needs one that is missing stops at the start and names it.

The folder gets two files:

- **`replay.mcap`**, a log with the events that the estimators were given, their solutions and what
  they did with each measurement. **It contains the positions of the recording**, so treat it like the
  recording itself. It can be replayed again.
- **`track.svg`**, a plot of the tracks and the fixes in metres north and east of the first start. It
  has no latitude or longitude, but it does show the shape of the route.

Both appear only when the whole log has been read without an error. Until then they are called
`<name>.partial`. A failed replay removes those and leaves older results as they were. A `folder` in
which `replay.mcap` is the log being replayed is refused.

In the table on the terminal, a fix counts as one measurement of the position and, if it has a
velocity, one of that. The samples of other sensors aren't counted. `forced` counts those that looked
wrong and were fused all the same, which `accepted` leaves out; `replay.mcap` marks each one. `unused`
includes fixes that were still waiting for IMU data when their run ended. The NIS per degree of freedom averages 1 if the uncertainty that the filter states is right.
It covers rejected measurements too, because a gate would otherwise make any filter look consistent.
Each segment of the log starts new estimators from its own start state, unless `align` finds a better one.

**Don't trust the stated uncertainty of the heading after the vehicle has stood still.** It is too small
then: at rest nothing shows the heading, but the filter becomes sure of it all the same. A heading that isn't known, as
from a phone in a vehicle, is searched for, and the search says that it doesn't know yet. It runs eight estimators until
the vehicle moves, though. So let a recording start when the vehicle moves, or set `align = true`. The
documentation of `strapdown::Ins` says more.

A warning follows the table for each estimator of which more than a quarter of the measurements were
rejected, or whose NIS per degree of freedom is above 10 for the positions or the velocities. Then check
the recording: its units (rad/s, m/s², degrees and m/s), its axes and the time of its fixes.

The same replay can be made in code, with `strapdown_cli::config` and `strapdown_cli::replay`, and
gives the same bits. `strapdown_cli::score` keeps back some of the fixes and measures how far an
estimator is from them. The fixes are the same receiver's as those that are used, so this shows
agreement with GNSS, not the distance from the truth.

A replay writes more than it reads: a six-hour log of 670 MB gave 1.2 GB with two estimators, in 21 s
on a desktop computer and with 14 MB of memory.

### With fewer and worse fixes

A `[withhold]` or `[corrupt]` section changes the fixes before the estimators get them, to see what they do in a tunnel or
with a worse receiver. [`examples/replay-outages.toml`](https://github.com/jbrodovsky/strapdown-rs/blob/main/examples/replay-outages.toml)
has both.

- **All estimators get the same fixes**, and each run of the log begins with the schedule and with errors anew.
- **A corrupted fix states its noise and what lasts**: their variances are added to its own. It doesn't state an offset.
- **Withholding doesn't change the errors** of the fixes that are given.
- **A second table** says how far each estimator was from the fixes as they were recorded, in the plane of north and east:
  from all of them if they are corrupted, and otherwise from those that are withheld. The recorded fixes have the errors of
  their receiver, so this isn't the distance from the truth.
- **`replay.mcap` has the fixes that the estimators got.** The recorded positions of the others are in
  `/extra/recorded_fix`, with `withheld` true or false.
- With `align = true`, the starts are found from the changed fixes, too.
- The track of a run is then held in memory: 10 to 20 MB for each estimator and hour at 100 Hz.

### A recording that begins at rest

With `align = true` in `[source]`, the estimators don't run while the vehicle stands. Instead, the replay finds out how
it stands, as an autopilot does before it arms: the tilt, the position and the biases of the gyroscope and the
barometer. The estimators start with that, 3 s before the vehicle moves, and get nothing from before then.

- **The heading** is from the magnetometer if the first `[[estimator]]` has `mag = true`. Otherwise it is that of the
  log's start, with its deviation. After 2 minutes at rest in a simulation, with a start that was 50° off and said so, an
  EKF without a search stated 28° at the departure and was 71° off. With `align` it stated 57° and was 49° off.
- The noise, the lever arm and `gnss_scale` are those of the first `[[estimator]]`, for all of them. How large the biases
  can be is from the log's start.
- **A run has to begin at rest,** for some 12 s and with a fix at least every 5 s. A phone that is still in somebody's hand
  doesn't count. Any other run starts as the log says, and a warning counts these.
- The log is read twice, so a replay takes longer.

### Estimators of one's own

A replay and a score take anything that implements `strapdown::Estimator`, made in your own program that
depends on `strapdown` and `strapdown-cli`. Give it a name and a function that makes one at the start of
each segment. This one takes the vehicle to move on as it did at the start, and jumps to each fix. It is
replayed beside the default EKF:

```rust,no_run
use std::path::{Path, PathBuf};

use strapdown::uom::si::{angle, length, velocity};
use strapdown::{
    Covariance, Estimator, MeasurementKind, MeasurementReport, Micros, NavError, NavSolution, Outcome, SensorEvent,
    SensorSample, StartState, Vec3,
};
use strapdown_cli::config::{EstimatorConfig, EstimatorKind, Output};
use strapdown_cli::replay::{AnyIns, NamedEstimator, ReplayError, replay_estimators, summary_table};
use strapdown_cli::score::{Withhold, score_estimator};

struct Jumper {
    solution: NavSolution,
}

impl Jumper {
    fn new(start: &StartState) -> Self {
        Self {
            solution: NavSolution {
                time: start.time,
                position: start.position,
                velocity: start.velocity,
                attitude: start.attitude,
                accel_bias: Vec3::zeros(),
                gyro_bias: Vec3::zeros(),
                // It doesn't know how good its solution is, so these are far too large to be of use.
                position_covariance: Covariance::from_standard_deviations::<length::kilometer>([1.0; 3]),
                velocity_covariance: Covariance::from_standard_deviations::<velocity::kilometer_per_second>([1.0; 3]),
                attitude_covariance: Covariance::from_standard_deviations::<angle::revolution>([1.0; 3]),
            },
        }
    }
}

impl Estimator for Jumper {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        match event.sample {
            SensorSample::Imu(increment) => {
                let moved = self.solution.velocity * increment.interval.as_time();
                self.solution.position = self.solution.position + moved;
                self.solution.time = event.measured_at;
            }
            SensorSample::Gnss(fix) => {
                self.solution.position = fix.position;
                report(MeasurementReport {
                    measured_at: event.measured_at,
                    kind: MeasurementKind::GnssPosition,
                    nis: None,
                    degrees_of_freedom: 3,
                    outcome: Outcome::Accepted,
                });
            }
            // A gap in the IMU data, after which the next sample starts at its end, or a sensor
            // that this estimator doesn't use.
            _ => {}
        }
        Ok(())
    }

    fn solution(&self) -> NavSolution {
        self.solution
    }
}

fn main() -> Result<(), ReplayError> {
    let log = Path::new("drive.mcap");
    let settings = EstimatorConfig::new(EstimatorKind::Ekf);
    let estimators = vec![
        NamedEstimator::new("ekf", |start| Ok(Box::new(AnyIns::new(&settings, start, None)?))),
        NamedEstimator::new("jumper", |start| Ok(Box::new(Jumper::new(start)))),
    ];
    // Writes replay.mcap and track.svg to the folder, as the command does.
    let summaries = replay_estimators(log, estimators, &Output::new(PathBuf::from("drive")))?;
    print!("{}", summary_table(&summaries));

    // How far it is from the fixes that it isn't given, with one in 5 s.
    let withhold = Withhold::KeepEvery(Micros(5_000_000));
    let score = score_estimator("jumper", log, withhold, Micros(0), Vec3::zeros(), |start| {
        Ok(Box::new(Jumper::new(start)))
    })?;
    let rms = score.errors.rms.get::<length::meter>();
    println!("{rms:.1} m RMS over {} fixes", score.errors.count);
    Ok(())
}
```

To keep the INS and change only its filter, make an `Ins` around your own instead. For the settings of a
config, `EstimatorConfig::ins_config` gives those of the INS. The documentation of `replay_estimators` has
an example.

## Simulating many runs

```bash
cargo run --release -p strapdown-cli -- simulate examples/simulate.toml
cargo run --release -p strapdown-cli -- simulate examples/simulate.toml --seed 17 --log target/run-17.mcap
```

The first makes every run of a scenario, on all cores or on as many `--threads` as you say, and prints how large the errors
were and whether the estimators knew: of their states, and of what each sensor measured. `--json FILE.json` writes that to a file,
too. The second makes one of them again, bit for bit, and writes its log.
[The guide](../../docs/tool/simulate.md) explains the output.

```bash
cargo run --release -p strapdown-cli -- budget examples/simulate.toml
```

This says how large the errors will be and which source causes how much of them, from one run without errors. Beside the real
error is what the estimator states, which differs if the config tells it wrong numbers. `--sweep estimator.imu_noise_scale=1,2,5` tries several
values of one number. [The guide](../../docs/tool/budget.md) says when to believe it. `--json FILE.json` works here, too.

```bash
cargo run --release -p strapdown-cli -- observe examples/observe.toml
```

This says which states of an estimator the measurements show, how well, and which part of the way does it, such as a turn.
It also takes the config of a replay, for what the way in a log shows. [The guide](../../docs/tool/observe.md) has an example. `--json FILE.json` writes it over time.

An unknown key is an error. These are all of them, and what they are if they are left out:

| Key | Default | |
|---|---|---|
| **`[runs]`** | | |
| `count` | needed | how many runs, up to 1 000 000 |
| `duration_s` | needed | how long each is |
| `first_seed` | 1 | the others have the numbers after it |
| `scored_from_s` | 0 | errors before this don't count |
| `scored_every_s` | 1 | from one look at the errors to the next |
| `moments` | 10 | how often in a run the estimators are asked how wrong they may be |
| **`[vehicle]`** | | |
| `kind` | needed | `still`, `weave`, `legs`, or, for a program that commands it, `x500` or `own` |
| `heading_deg` | 0 | of `still` and `x500`, and that at the start of `legs` |
| `speed_m_s`, `acceleration_m_s2`, `period_s`, `roll_rate_rad_s`, `roll_frequency_hz` | 25, 6, 12, 0.6, 2 | of `weave` |
| `speed_m_s`, `banks` | 0, false | of `legs`: the speed at the start, and whether it leans into its turns as an aircraft does |
| `legs` | needed | of `legs`: a list such as `[{ for_s = 20 }, { for_s = 10, turn_deg = 90, faster_m_s = -5 }]`. A leg without a turn goes straight on, and one that isn't `faster_m_s` keeps its speed |
| **`[place]`** | | |
| `latitude_deg`, `longitude_deg`, `height_m` | 45, 10, 100 | where the vehicle starts |
| `date` | none | the day, which a magnetometer needs |
| **`[weather]`** | calm | only for a vehicle that flies |
| `wind_ned_m_s` | needed | towards the north, the east and down |
| `gusts` | none | `speed_at_20_feet_m_s`, `height_above_ground_m` and `airspeed_m_s` |
| **`parts`** | none | a file of [parts of your own](#sensors-by-their-name). It goes above the first section |
| **`[sensors]`** | | |
| `imu` | needed | a part: `lsm6dso`, `icm20602`, `icm20649`, `icm20689`, `icm42688p`, `bmi055`, `bmi088`, `adis16448`, `adis16470` or `adis16495`. Or a typical one of a grade: `consumer`, `industrial`, `tactical`, `navigation` or `strategic`. Or one of your own, from the file `parts` |
| `imu_noise_scale` | 1 | what the noise is multiplied by, because the vehicle shakes |
| `imu_interval_s` | 0.01 | no other sensor can be faster |
| `accel_bias_walk_m_s2_per_sqrt_s`, `gyro_bias_walk_rad_s_per_sqrt_s` | that of the grade, or 0 for a part | |
| **`[sensors.gnss]`** | no receiver | |
| `receivers` | 1 | up to 3, each with noise of its own. The first sends fixes, and the others positions and velocities of the sources 1 and 2. Only one can have a sky |
| `model` | none | `zedf9p-rtk`, or one of your own. It sets the noise and the interval, and can't be had with a sky |
| `position_ned_m`, `velocity_ned_m_s` | those of the `model`, or 1.5, 1.5, 3 and 0.1, 0.1, 0.2, or 0 with a sky | standard deviations |
| `interval_s`, `delay_s` | that of the `model` or 1, 0 | |
| `lever_arm_m` | 0, 0, 0 | forward, right and down |
| **`[sensors.gnss.sky]`** | none | the satellites, and the errors of the ranges to them |
| `systems` | `gps_and_galileo` | or `gps` or `all` |
| `mask_deg` | 10 | no lower satellite is used |
| `multipath`, `multipath_time_constant_s` | 2 and 60 | errors from reflected signals, in those of an airliner, and how long they last |
| `ionosphere_m` | 1 | what a correction leaves of the delay straight up. 0 for a receiver with two frequencies |
| `starts_at_h` | another one in every run | when the run begins in the days of the satellites |
| **`[sensors.gnss.sky.street]`** | none | `direction_deg`, `width_m` and `height_m` of the houses, all needed |
| **`[sensors.gnss.lasting]`** | none | the errors that last from one fix to the next |
| `position_ned_m`, `position_time_constant_s` | 3.5, 3.5, 5.25 and 100 | standard deviations, and how long until 1/e is left |
| `velocity_ned_m_s`, `velocity_time_constant_s` | 0, 0, 0 and 10 | |
| **`[sensors.gnss.gaps]`** | none | times without a fix, in every run the same |
| `first_at_s`, `lasts_s`, `every_s` | needed | when the first begins, how long each is, and from one to the next |
| **`[sensors.baro]`** | no barometer | `model` is `bmp388`, or one of your own. `noise_pa` and `interval_s` are those of the model: 1.3 and 0.02 |
| **`[sensors.mag]`** | no magnetometer | `model` is `rm3100`, or one of your own. `noise_ut` and `interval_s` are those of the model: 0.015 and 0.01 |
| **`[start]`** | | standard deviations of the errors at the start, which the estimators are told |
| `position_m`, `velocity_m_s`, `tilt_deg`, `heading_deg` | 2, 0.2, 1, 2 | |
| `accel_bias_m_s2`, `gyro_bias_rad_s`, `baro_bias_m`, `mag_bias_ut` | 0.03, 0.001, 4, 0.5 | the sensors have them too. The first two are those of the grade, if `imu` is one, and the third is the accuracy of the barometer's `model`, if it has one |
| **`[[fault]]`** | none | lasts from `from_s` to `until_s`, or to the end |
| `kind = "outage"` | | silences the `sensor`: `gnss`, `baro` or `mag` |
| `kind = "gnss_offset"` | | moves the fixes of the first receiver by `offset_ned_m` |
| `kind = "gnss_drift"` | | moves the positions of the `receiver`, 0 to 2, by `drift_ned_m_s` more each second |
| `kind = "imu_bias"` | | adds `accel_m_s2` and `gyro_rad_s` |
| **`[[estimator]]`** | needed | [as for a replay](#replaying-a-log). The first one is what a commander knows |

A program can bring a vehicle and what commands it: see `strapdown_cli::simulation`.

## Logs

The library half also has the log format, in `strapdown_cli::log`. A log is an
[MCAP](https://mcap.dev) file that holds a recording's start states and sensor events, and the
solutions and reports of a replay, as JSON messages. `LogWriter` writes one and `LogReader` reads
it back a piece at a time, so a long recording is never in memory whole.

- Every message says which vehicle it is about, by a number that is 0 in what `import` writes. A log can hold
  several vehicles, and `LogReader` gives each record with its vehicle, but `replay` refuses a log of more than one.
- This is format 2. A log of format 1, which had no vehicles, is refused: import the recording again.
- Every number reads back bit for bit. NaN and infinity are refused when written.
- A log that was cut short, or whose writer was killed, gives the messages of every complete
  chunk and then an error. At most one chunk is lost: 65 KiB, under 3 s of 100 Hz IMU data.
  `strapdown repair cut.mcap --output whole.mcap` makes a whole log of what is left, which can be replayed.
  If the log is damaged in the middle too, more can be missing from it without an error.
- A damaged log gives an error. It can come at the end of the file, after items around a lost chunk,
  so trust what a log gave only once all of it has been read.
- So does a file that goes on after the end of its log, such as two logs joined with `cat`. Replay each by
  itself.
- Besides IMU data and fixes, a log can hold samples of a barometer, a magnetometer, an airspeed sensor and
  a range finder. `replay` copies those into its own log. An estimator uses the first two if its config says so,
  and otherwise the log says `unused` for each of their samples. `replay` uses neither of the other two.
- A start can have the `biases` that an estimator learned while it aligned itself at rest. A log leaves them out if
  all are zero, as in a recording.
- A log leaves out the standard deviation of a barometer's or a magnetometer's bias if the start's `StartSigmas`
  have zero for it. A reader gives zero for one that isn't there.
- The log of a simulated flight can have the truth. Programs can add records of their own on channels that begin with
  `/extra/`, such as what an autopilot set the actuators to. `replay` passes over all of these.
- A log takes about 300 bytes per message, so an hour of 100 Hz IMU data is about 100 MB. Logs are
  not compressed, because the compressors that MCAP names need a C compiler.

## License

Licensed under either the Apache License, Version 2.0 or the MIT license, at your option.
