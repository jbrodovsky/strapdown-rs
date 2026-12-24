# strapdown-cli

The command-line tool of [strapdown](https://github.com/jbrodovsky/strapdown-rs/tree/v2), in
development. The binary is `strapdown`. It has four commands: `import` turns a recording into a log,
`replay` runs a log through any number of estimators, `fly` flies a multirotor or a fixed-wing
aircraft in a simulator, and `plan` finds a route for one of them around forbidden areas and hills.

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
- `--fix-offset-s <seconds>` corrects fixes that the receiver stamped late or early. See below.

What it doesn't do yet:

- From a folder, it reads only the gyroscope, accelerometer, orientation, GNSS and metadata files.
- It takes the phone's orientation as it is. In a vehicle, the heading can be far off, and nothing
  checks it. The log states it with a standard deviation of 1 rad.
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
[`examples/replay.toml`](../../examples/replay.toml) replays the shipped recording with an EKF and a
UKF, and says how to import it first.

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

**Paths are relative to the folder in which the command runs**, not to that of the config. An unknown
key or part is an error, and nothing runs.

| Section | Key | What it is | Default |
|---|---|---|---|
| `[source]` | `kind` | `"recording"`; one with `"simulator"` is for [`fly`](#flying-in-the-simulator) | required |
| | `path` | the log, of a recording or of a flight | required |
| | `date` | the day of the recording, without quotes: `date = 2026-06-21`. Only `mag` needs it, for the Earth's magnetic field; it must be in 2020 to 2029 | none |
| | `align` | whether to find the start of each run [at rest](#a-recording-that-begins-at-rest) | `false` |
| `[[estimator]]` | `kind` | `"ekf"` or `"ukf"` | required |
| | `name` | what the output calls it; no two may be the same | its kind |
| | `accel_noise_m_s2_per_sqrt_hz` | accelerometer noise, m/s²/√Hz | 0.05 |
| | `gyro_noise_rad_s_per_sqrt_hz` | gyroscope noise, rad/s/√Hz | 1e-3 |
| | `accel_bias_walk_m_s2_per_sqrt_s` | random walk of the accelerometer bias, m/s²/√s | 1e-3 |
| | `gyro_bias_walk_rad_s_per_sqrt_s` | random walk of the gyroscope bias, rad/s/√s | 1e-5 |
| | `gnss_scale` | factor on the standard deviations that the receiver states, for position and velocity | 1.0 |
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
| `[output]` | `folder` | where the results go; it is made if needed | required |
| | `solution_interval_s` | least time between two solutions in the log, s; 0 writes one after every IMU sample | 0.1 |

The gate has two ways back for an estimator that is itself wrong. By default, each rejection makes it
less sure of what was measured, and the fifth failure in a row is forced: fused whatever it says. So a
receiver that is wrong for five fixes in a row has the fifth fused. With `gate_inflation = 1`, an
estimator that is sure of itself hardly moves when that happens. Growing less sure isn't enough by
itself, because the gates of positions and of velocities share one filter: while one of them rejects,
what the other accepts can throw the estimate far off, for good.

With `baro = true` or `mag = true`, the log's start must state the standard deviation of that sensor's bias:
`baro_bias_m` or `mag_bias_t`. The importers don't write these, because a recording doesn't say how good its
sensors are. An estimator that needs one that is missing stops at the start and names it.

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
then, and far too small if the log starts at rest with a heading that isn't known, as from a phone in a
vehicle: at rest nothing shows the heading, but the filter becomes sure of it all the same. So let a
recording start when the vehicle moves, set `align = true`, or give the start state a heading that is known. The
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

### A recording that begins at rest

With `align = true` in `[source]`, the estimators don't run while the vehicle stands. Instead, the replay finds out how
it stands, as an autopilot does before it arms: the tilt, the position and the biases of the gyroscope and the
barometer. The estimators start with that, 3 s before the vehicle moves, and get nothing from before then.

- **The heading** is from the magnetometer if the first `[[estimator]]` has `mag = true`. Otherwise it is that of the
  log's start, with its deviation. After 2 minutes at rest in a simulation, with a start that was 50° off and said so, an
  EKF stated 28° at the departure and was 71° off. With `align` it stated 57° and was 49° off.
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

## Flying in the simulator

```bash
cargo run --release -p strapdown-cli -- fly examples/multirotor.toml
cargo run --release -p strapdown-cli -- fly examples/fixed-wing.toml
```

This flies a vehicle along the legs that a config file names, or through [a whole mission](#flying-a-mission). The
autopilot gets only what the simulated sensors
measure, and it flies on what its estimator makes of that. The first example is PX4's x500, a quadrotor, in
gusts. The second is the Aerosonde, a small aircraft, in a steady wind. Each takes a few seconds and prints a
summary like this one:

```text
The flight took 127.3 s.

leg  until (s)  off the leg, RMS (m)  largest (m)  off its height, RMS (m)  largest (m)
1         30.6                  0.46         1.24                     0.57         1.73
2         51.4                  0.89         3.43                     0.38         0.78
3         98.8                  0.44         1.16                     0.45         1.01
4        127.3                  0.59         2.22                     0.28         0.78

navigation error      RMS  largest  RMS in standard deviations
position (m)        0.831    3.368                        0.98
velocity (m/s)      0.120    0.422                        0.93
attitude (degrees)  0.814    2.460                        1.24

measurements   accepted  forced  rejected  unused
barometer          3178       0         5       0
magnetometer       1274       0         0       0
GNSS position       127       0         0       0
GNSS velocity       127       0         0       0

No part of the autopilot failed.
```

- **How far off a leg** the vehicle was is measured from its true place, not from the one that it believed. The way to
  an orbit belongs to that orbit's leg, so from far away it counts as off the leg, and off its height too if that is
  another one.
- **The errors of the navigation** are lengths in all three directions together. The last column is about 1 if the
  estimator knows how wrong it is, and larger if it is too sure of itself.
- If measurements of a kind were unused, a sentence says how many. If a part of the autopilot failed on the way, the
  last lines say which one, when and why.

A line ends when no way is left on it, and an orbit when the vehicle has gone round as often as the file says,
both by where the estimator believes the vehicle to be. The flight ends with its last leg. If it ends badly before
that, the command prints the summary up to there and then the reason. A flight of more than an hour of simulated time
says first how long it will be and how large its log gets.

### Flying a mission

```bash
cargo run --release -p strapdown-cli -- fly examples/demo/multirotor.toml
cargo run --release -p strapdown-cli -- fly examples/demo/fixed-wing.toml
```

With a `[mission]` in place of legs, the vehicle starts at rest on the ground and ends there. The section names a
[mission file](#planning-a-mission), such as one that `strapdown plan` wrote. Both vehicles of the demo fly the same one.

Two programs take part, as on a real vehicle. One is the autopilot with its `Commander`, which aligns itself, arms, flies
the mission and watches for failures. The other stands for the computer beside it: it uploads the mission, asks to arm
and to begin, and then sends a sign of life every second. They only talk in the messages of
[`strapdown-msgs`](../strapdown-msgs/), as bytes. The fences are part of the autopilot's settings, because there is no
message for them.

The aircraft stands on a launcher, which points along `course_deg` and throws it at `speed_m_s`, 1 s after the take-off
began. The range finder of either vehicle sees the ground from 40 m on. Without
one it lands by the height of its navigation, which can be metres off, and so it can touch down harder.

The summary has a line for each part of the mission:

```text
The flight took 511.4 s.

item         part  until (s)  off the way, RMS (m)  largest (m)  off its height, RMS (m)  largest (m)
1           waits       15.0                     -            -                        -            -
1       takes off       55.0                     -            -                        -            -
2     flies there      232.3                  0.31         0.89                     0.59         1.26
3         loiters      292.3                  0.43         0.86                     0.36         0.66
2      flies back      463.5                  0.37         0.88                     0.55         1.17
1           lands      523.4                     -            -                        -            -

It touched the ground at 522.8 s, 0.7 m from its place (0.1 m along its way and 0.6 m across), at 0.46 m/s down and with a bank of 2 degrees.

navigation error      RMS  largest  RMS in standard deviations
position (m)        3.287   32.260                        0.92
velocity (m/s)      0.345    2.690                        1.07
attitude (degrees)  0.919    2.325                        1.67

measurements   accepted  forced  rejected  unused
barometer         12773       0        11       0
magnetometer       5113       0         0       0
GNSS position       481       0         0       0
GNSS velocity       480       0         1       0

Without GNSS from 100.0 s to 130.0 s, the position was up to 32.2 m off, or 2.8 standard deviations.
No part of the autopilot failed.
```

- The times are those of the simulation, which begins before the vehicle has aligned itself. The flight takes from
  arming to disarming.
- `item` counts the items of the mission file. On the way back, the numbers go down again.
- **How far off the way** the vehicle was counts from when it has first reached its line, within 5 m and 5° of its
  course, or its circle for the time of the loiter. How it gets there isn't an error: an aircraft that turns at a
  corner swings out. Without GNSS nothing counts, and afterwards only from when the vehicle is back on the line. A dash
  says that nothing counted, as on the aircraft's way there in the demo, most of which it flies without GNSS.
- Where it touched the ground is measured from where it should: the start.
- If a failsafe acted, a line says which one and when.

The flight ends badly if the vehicle doesn't get ready, if it refuses the mission, if it never disarms, if it flies
into the ground, or if the simulation fails.

### The config of a flight

The two examples have every section, with comments. Paths, unknown keys and unknown parts are treated as in the
config of a replay. A number that can't be used stops the command before the first step, with a message that names
the section and the key.

So does **what the vehicle can't fly**: a speed that is too low or too high, a leg that climbs or descends too
steeply, and an orbit that is too tight. The message says what is possible. The limits are those of the vehicle at
the highest point of the leg and in the mean wind, without its gusts. For the speed, the wind counts as against the
vehicle, whatever the course of the leg. In still air at 250 m, the multirotor flies at up to 20 m/s, and goes up and
down at up to 3 m/s and by no more than 3 m for each metre along the leg. The aircraft flies at 21.3 to 31.6 m/s,
and at 25 m/s it climbs at up to 5.1 m/s and descends at up to 7.3 m/s. **The least radius of an orbit doesn't count
the wind**, so give an orbit more room there: in a wind of a quarter of its airspeed, the aircraft needs 1.6 times the
radius.

**The aircraft flies an orbit of the least radius metres off, and the summary shows that only as its distance from
the leg**, not as a failure. So give an orbit more room. For one turn at 25 m/s, at sea level in still air and after a
line that leads onto the circle, it was up to 11 m RMS with the least radius of 45 m, and up to 3 m with twice that,
whatever the path law and the attitude controller. The turns after the first are closer. Faster, it needs more room:
at 31.5 m/s, it was up to 24 m with the least radius.

A wind from ahead that leaves the aircraft less than about 10 m/s over the ground isn't refused, but the aircraft can
then be more than 3 m off its leg, and tens of metres with `"pure-pursuit"`. On an orbit at another height, a vehicle
climbs or descends as fast as it can from the start, and not evenly over the turns, and near the limit it can still
lack some metres at the end. The turns count from the start of the leg, by the bearing from the centre. So from far
outside the circle, a part of a turn can be over before the vehicle has reached the circle or the height.

**With legs, the vehicle starts in the air**, in steady flight on its course. With a mission, it starts on level ground at
`height_m`. Places are in metres north and east of the
start. Heights are above the ellipsoid. A `speed_m_s` is that over the ground for the multirotor, and that
through the air for the aircraft.

| Section | Key | What it is | Default |
|---|---|---|---|
| `[mission]` | `file` | the mission file, in place of every `[[leg]]` | no mission |
| `[source]` | `kind` | `"simulator"` | required |
| | `seed` | a whole number, which sets the errors of the sensors and the gusts | required |
| | `date` | the day of the flight, without quotes, for the Earth's magnetic field; it must be in 2020 to 2029 | required |
| `[source.start]` | `latitude_deg`, `longitude_deg` | where the flight starts | required |
| | `height_m` | the height there, from -900 to 19900 | required |
| | `course_deg` | the course over the ground, clockwise from north; with a mission, where the nose or the launcher points | required |
| | `speed_m_s` | the speed; with a mission, that at which the launcher throws the aircraft, over the ground | 0 for the multirotor, 25 for the aircraft |
| `[source.wind]` | `kind` | `"none"`, `"steady"` or `"gusts"` | `"none"` |
| | `to_north_m_s`, `to_east_m_s` | how fast the air moves to the north and to the east; not with `"none"` | required |
| | `speed_at_20_feet_m_s` | only with `"gusts"`: the wind speed at 20 feet above the ground, which sets how strong they are; 7.7 is light, 15.4 moderate and 23.2 severe | required |
| | `height_above_ground_m` | only with `"gusts"`: the vehicle's height above the ground, up to 304.8. It is one for the whole flight, because the flight knows only its height above the ellipsoid | required |
| | `airspeed_m_s` | only with `"gusts"`: how fast the vehicle flies through the air, one for the whole flight. For a multirotor that hovers, that is the speed of the wind | required |
| `[source.sensors]` | `imu_vibration` | factor on the noise of the IMU, a Bosch BMI088; 1 is one on a table | 5.0 |
| | `gnss`, `baro`, `mag` | whether there is such a sensor | `true` |
| | `airspeed` | whether there is an airspeed sensor. The aircraft flies without one too, but not on a tight orbit, and the summary says that it is missing | `true` for the aircraft |
| | `range` | whether there is a range finder that looks down, for a landing | `true` with a mission |
| | `gnss_outage` | a time without fixes, such as `{ begin_s = 100, duration_s = 30 }`, from when the simulation begins | none |
| | `gnss_interval_s` | time from one fix to the next, from 0.001 to 1000000 | 1.0 |
| | `gnss_position_m` | standard deviations of a fix's position to the north, to the east and down | `[1.5, 1.5, 3.0]` |
| | `gnss_velocity_m_s` | the same for its velocity | `[0.1, 0.1, 0.2]` |
| | `gnss_lever_arm_m` | from the centre of mass to the antenna, forward, to the right and down | `[0, 0, -0.1]` |
| `[vehicle]` | `kind` | `"multirotor"` or `"fixed-wing"` | required |
| `[estimator]` | | the keys of [`[[estimator]]`](#replaying-a-log) in a replay, with the same defaults. Those of the noise are for a phone, so state the noise of the simulated IMU, as the examples do | |
| `[guidance]` | `kind` | the law that steers along a leg: `"vector-field"`, `"line-of-sight"`, `"integral-line-of-sight"` or `"pure-pursuit"` | required |
| | `lookahead_m` | not with `"vector-field"`: how far ahead it aims | the way of 1.25 s, or 3 s with `"pure-pursuit"`; for the aircraft always that of 3 s |
| | `integral_gain_m_s` | only with `"integral-line-of-sight"`: how quickly its integral grows | 0.15 times the speed; for the aircraft half of it |
| | `approach_angle_deg` | only with `"vector-field"`: the angle to the leg from far away, up to 90 | 60, or 45 for the aircraft |
| | `gain_per_m` | only with `"vector-field"`: how soon that angle gets smaller | 1 over the way of 1.25 s, or of 1.5 s for the aircraft |
| `[controller]` | `kind` | what holds the attitude: `"geometric"` or `"pid"` | required |
| `[[leg]]` | `kind` | `"line"` or `"orbit"`; one section for each leg, in their order | required without a mission |
| | `north_m`, `east_m` | the end of a line, which begins where the last leg ended; the centre of an orbit | required |
| | `height_m` | the height at the end of a line, or that of the whole orbit, from -900 to 19900 | required |
| | `speed_m_s` | the speed | required |
| | `radius_m` | only with `"orbit"`: the distance from the centre | required |
| | `direction` | only with `"orbit"`: `"right"`, clockwise from above, or `"left"` | required |
| | `turns` | only with `"orbit"`: how often to go round, such as 1.5 | required |
| `[output]` | | the keys of a replay | |

Every measurement is available at once: a sensor with a delay has to wait until an estimator can use late measurements
([issue #450](https://github.com/jbrodovsky/strapdown-rs/issues/450)).

The defaults of `[guidance]` are for the speed of the fastest leg. An aircraft can't turn on the spot, so let each
of its legs lead straight into the next one, as the example does. After a right angle at 25 m/s, it was up to 80 m
off and needed 270 to 610 m to get back to 2 m, depending on the path law.

### What a flight leaves

The folder gets three files:

- **`flight.mcap`**, a log. It has everything that the estimator was given, its solutions and what it did with each
  measurement. Beside them it has the truth, the actuators and what the path asked for. The estimator never sees
  these.
- **`track.svg`**, a plot of the path, the true track, the estimated one and the fixes from above.
- **`height-airspeed.svg`**, a plot of the height and the airspeed over time.

They appear when the flight has come to its end, as those of a replay do. A flight that ends badly leaves older ones
as they were, and **its log is kept as `failed-flight.mcap`**. That happens if the vehicle doesn't get to the end of
its way in 30 s more than twice the time that this should take, or if the simulation fails.

**The same config gives the same files, bit for bit, on the same machine.** On another platform, the last bits may
differ. A replay of `flight.mcap` with the estimator of the flight gives the same solutions and reports, also bit for
bit. So other estimators can be compared on the flight, with this config for `replay`:

```toml
[source]
kind = "recording"
path = "target/multirotor/flight.mcap"
date = 2026-06-21           # the day of the flight

[[estimator]]               # the keys of the flight's [estimator], or others
kind = "ukf"
baro = true
mag = true

[output]
folder = "target/multirotor-replay"
```

Give the replay a folder of its own: in that of the flight, its `track.svg` would replace the flight's.

A flight can also be made in code, with `strapdown_cli::config::FlightConfig` and `strapdown_cli::fly`. To fly with a
part of one's own, put an autopilot together from the parts of
[`strapdown-autopilot`](../strapdown-autopilot/) instead.

## Planning a mission

```bash
cargo run --release -p strapdown-cli -- plan examples/route.toml -o target/mission.toml
```

This plans a flight to a goal and back: take off, fly around forbidden areas and hills, loiter at the goal, return the
same way and land. The route file names the vehicle, the goal, the wind to expect, the hills and the fences. If there is
no way, the error says what is in it. The [example](../../examples/route.toml) explains each key.

The mission file has the items of the mission and the fences, in metres from the start:

```toml
[[item]]
kind = "take-off"
height_m = 60

[[item]]
kind = "waypoint"
north_m = 800
east_m = 300
height_m = 100

[[item]]
kind = "loiter"
seconds = 60
radius_m = 200      # a fixed-wing circles, and a multirotor hovers

[[item]]
kind = "return"

[[item]]
kind = "land"

[[fence]]
kind = "keep-in"    # or "keep-out"
corners_m = [[-1500, -1500], [2500, -1500], [2500, 1500], [-1500, 1500]]
```

To fly it, name it under `[mission]` in the config of a [flight](#flying-a-mission). In code, `strapdown_cli::plan::plan_mission` does the same, and `plan_route` finds
only the way from one place to another.

One rule says whether a leg can be flown: it stays far enough from every fence and from the ground, it isn't too steep,
and it is long enough for the vehicle to settle on it. All of that comes from what the vehicle's autopilot says that it
can do. A vehicle turns only when it has passed a corner and then swings out, further with the wind from behind, so the
distance from the fences is two radii of its turn, 1.5 s of flight and the clearance that is asked for.

A fixed-wing also needs room for its circle round the goal, and level ground around the start. Its landing begins on a
circle and goes against the wind, whichever way that blows, so nothing may be within 770 m of the start, plus the room to
turn. The way back follows the same route, but higher: if a vehicle is told to return, it first climbs where it is. The
plan doesn't leave a fixed-wing room to circle there.

## Logs

The library half also has the log format, in `strapdown_cli::log`. A log is an
[MCAP](https://mcap.dev) file that holds a recording's start states and sensor events, and the
solutions and reports of a replay or a flight, as JSON messages. `LogWriter` writes one and `LogReader` reads
it back a piece at a time, so a long recording is never in memory whole.

- Every message says which vehicle it is about, by a number that is 0 in what `import` and `fly` write. A log can hold
  several vehicles, and `LogReader` gives each record with its vehicle, but `replay` refuses a log of more than one.
- This is format 2. A log of format 1, which had no vehicles, is refused: import the recording again.
- Every number reads back bit for bit. NaN and infinity are refused when written.
- A log that was cut short, or whose writer was killed, gives the messages of every complete
  chunk and then an error. At most one chunk is lost: 65 KiB, under 3 s of 100 Hz IMU data.
- A damaged log gives an error. It can come at the end of the file, after items around a lost chunk,
  so trust what a log gave only once all of it has been read.
- So does a file that goes on after the end of its log, such as two logs joined with `cat`. Replay each by
  itself.
- Besides IMU data and fixes, a log can hold samples of a barometer, a magnetometer, an airspeed sensor and
  a range finder. `replay` copies those into its own log. An estimator uses the first two if its config says so,
  and otherwise the log says `unused` for each of their samples. Nothing uses the other two yet.
- The start of a mission's log has the `biases` that the estimator learned while it aligned itself on the ground. A log
  leaves them out if all are zero, as in a recording.
- A log leaves out the standard deviation of a barometer's or a magnetometer's bias if the start's `StartSigmas`
  have zero for it. A reader gives zero for one that isn't there.
- The log of a flight also has the truth. Programs can add records of their own on channels that begin with `/extra/`,
  as `fly` does for the actuators and what the path asked for. `replay` passes over all of these.
- A log takes about 300 bytes per message, so an hour of 100 Hz IMU data is about 100 MB. Logs are
  not compressed, because the compressors that MCAP names need a C compiler.

## License

Licensed under either the Apache License, Version 2.0 or the MIT license, at your option.
