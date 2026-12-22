# strapdown-cli

The command-line tool of [strapdown](https://github.com/jbrodovsky/strapdown-rs/tree/v2), in
development. The binary is `strapdown`. It has two commands: `import` turns a recording into a log,
and `replay` runs a log through any number of estimators.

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
- `--fix-offset <seconds>` corrects fixes that the receiver stamped late or early. See below.

What it doesn't do yet:

- From a folder, it reads only the gyroscope, accelerometer, orientation, GNSS and metadata files.
- It takes the phone's orientation as it is. In a vehicle, the heading can be far off, and nothing
  checks it. The log states it with a standard deviation of 1 rad.
- It refuses an iPhone recording from version 1.51 of the app or later if "Standardise Units &
  Frames" was on, because the app then changes the orientation and doesn't say how. It also refuses
  one that may be such a recording, because its version or that setting can't be read.
- The log's body axes are the phone's own, not the vehicle's.

### Fixes that are stamped late

`--fix-offset <seconds>` works with both sources. It is added to each fix's stamp, so it is negative
if the fix was measured before its stamp, as in `--fix-offset -0.65`. It is 0 if not given and at most
10 either way, and it moves nothing but the fixes. A recording needs a negative one if its GNSS course
turns later than its gyroscope does.

### Tables, as version 1 replayed them

```bash
cargo run --release -p strapdown-cli -- import --from table --stamps start <file.csv> -o drive.mcap
```

This reads a recording that was resampled into one CSV file with a fixed spacing between its rows.

- `--stamps` says which end of its row each stamp is at, because the file doesn't. The tables that
  came with v1 are stamped at the `start`, and so are those that the `memsnav` package made before
  2026-12-22; those that it made since are stamped at the `end`. The wrong one shifts the IMU data by a row against the fixes.
- `--fix-offset` here counts from the fix's row stamp (see above). v1's 1 Hz test recording needs 0.805.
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
| `[source]` | `kind` | `"recording"`, the only one so far | required |
| | `path` | the log | required |
| `[[estimator]]` | `kind` | `"ekf"` or `"ukf"` | required |
| | `name` | what the output calls it; no two may be the same | its kind |
| | `accel_noise` | accelerometer noise, m/s²/√Hz | 0.05 |
| | `gyro_noise` | gyroscope noise, rad/s/√Hz | 1e-3 |
| | `accel_bias_walk` | random walk of the accelerometer bias, m/s²/√s | 1e-3 |
| | `gyro_bias_walk` | random walk of the gyroscope bias, rad/s/√s | 1e-5 |
| | `gnss_scale` | factor on the standard deviations that the receiver states, for position and velocity | 1.0 |
| | `gnss_lever_arm_m` | from the point that is navigated to the antenna, m along the body axes: `[x, y, z]` | `[0, 0, 0]` |
| | `gate` | whether measurements that look wrong are rejected | `true` |
| | `gate_probability` | probability that a good measurement is accepted, between 0 and 1; not with `gate = false` | 0.999 |
| | `gate_inflation` | factor on the variance of what was measured after each rejection, 1 or more; not with `gate = false` | 4.0 |
| | `gate_forced_after` | which failure in a row is fused all the same, a whole number: with 5, four are rejected and the fifth is fused; 0 never forces one; not with `gate = false` | 5 |
| `[output]` | `folder` | where the results go; it is made if needed | required |
| | `solution_interval_s` | least time between two solutions in the log, s; 0 writes one after every IMU sample | 0.1 |

The gate has two ways back for an estimator that is itself wrong. By default, each rejection makes it
less sure of what was measured, and the fifth failure in a row is forced: fused whatever it says. So a
receiver that is wrong for five fixes in a row has the fifth fused. With `gate_inflation = 1`, an
estimator that is sure of itself hardly moves when that happens. Growing less sure isn't enough by
itself, because the gates of positions and of velocities share one filter: while one of them rejects,
what the other accepts can throw the estimate far off, for good.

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
velocity, one of that. `forced` counts those that looked wrong and were fused all the same, which
`accepted` leaves out; `replay.mcap` marks each one. `unused` includes fixes that were still waiting for IMU data when their run
ended. The NIS per degree of freedom averages 1 if the uncertainty that the filter states is right.
It covers rejected measurements too, because a gate would otherwise make any filter look consistent.
Each segment of the log starts new estimators from its own start state.

The same replay can be made in code, with `strapdown_cli::config` and `strapdown_cli::replay`, and
gives the same bits. `strapdown_cli::score` keeps back some of the fixes and measures how far an
estimator is from them. It takes the estimators that a config can name, and any other that implements
`Estimator`. The fixes are the same receiver's as those that are used, so this shows agreement with
GNSS, not the distance from the truth.

A replay writes more than it reads: a six-hour log of 670 MB gave 1.2 GB with two estimators, in 21 s
on a desktop computer and with 14 MB of memory.

## Logs

The library half also has the log format, in `strapdown_cli::log`. A log is an
[MCAP](https://mcap.dev) file that holds a recording's start states and sensor events, and the
solutions and reports of a replay, as JSON messages. `LogWriter` writes one and `LogReader` reads
it back a piece at a time, so a long recording is never in memory whole.

- Every number reads back bit for bit. NaN and infinity are refused when written.
- A log that was cut short, or whose writer was killed, gives the messages of every complete
  chunk and then an error. At most one chunk is lost: 65 KiB, under 3 s of 100 Hz IMU data.
- A damaged log gives an error. It can come at the end of the file, after items around a lost chunk,
  so trust what a log gave only once all of it has been read.
- A log takes about 300 bytes per message, so an hour of 100 Hz IMU data is about 100 MB. Logs are
  not compressed, because the compressors that MCAP names need a C compiler.

## License

Licensed under either the Apache License, Version 2.0 or the MIT license, at your option.
