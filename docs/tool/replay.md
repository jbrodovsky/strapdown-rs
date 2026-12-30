# Import and replay

A replay runs recorded sensor data through the same `Ins` that flies. It shows how a filter does with real sensors.

## Try it with the recording that is here

```bash
cargo run --release -p strapdown-cli -- import --from table --stamps start --fix-offset-s 0.805 \
  crates/strapdown-cli/tests/fixtures/test_data.csv -o target/test_data.mcap
cargo run --release -p strapdown-cli -- replay examples/replay.toml
```

```text
estimator  segments  accepted  forced  rejected  unused  position NIS/DOF  velocity NIS/DOF
ekf               1      8220       0       110       0             1.135             1.304
ukf               1      8220       0       110       0             1.135             1.304
```

The recording is a drive of 70 minutes with a phone. Ten minutes at each end are cut off, because they would show where it
began and ended.

The plot of the tracks is `target/replay/track.svg`. To see more of it, [open the log](view.md) in a viewer.

**The NIS per degree of freedom** compares how far the fixes are from where the filter expected them with how far off it
said that they may be. It is about 1 if the filter is right about its uncertainty, and larger if it is too sure of itself.

## Import a recording of your own

From the phone app Sensor Logger:

```bash
cargo run --release -p strapdown-cli -- import --from sensor-logger <folder> -o drive.mcap
```

A barometer in the phone [makes the height better](../navigation/barometer-magnetometer.md#a-phone-in-a-car) while there are no
fixes. For one in a car, set `baro = true` and `baro_bias_walk_m_per_sqrt_h = 30.0`.

Then look at these four things, because they go wrong most often:

| What | How to see it |
|---|---|
| **The heading at the start.** A phone's heading in a car can be far off | A replay [searches for the right one](../navigation/unknown-heading.md) as soon as the vehicle moves. Set `align = true` for a recording that begins at rest |
| **The time of the fixes.** Some phones stamp them late | The course from GNSS turns later than the gyroscope. Correct it with `--fix-offset-s`, which is then negative |
| **The noise.** The defaults are for a phone. [Measure that of yours](noise.md) | NIS far from 1 |
| **Rejected fixes** | More than a quarter gives a warning |

## Import a resampled table

For a CSV table, state whether each timestamp labels the start or the end of its IMU averaging
interval. There is no default:

```bash
cargo run --release -p strapdown-cli -- import --from table --stamps end \
  --fix-offset-s -0.7 table.csv -o drive.mcap
```

A row stamped `t` with `--stamps end` contains the mean rate and specific force over the interval
ending at `t`. With `--stamps start`, it contains the interval starting at `t`. Both become IMU
increments stamped at their interval ends in the log. The orientation is treated as an interval
average at its midpoint. A fix is measured at the row's stamp plus `--fix-offset-s`, independently
of the IMU convention. In the example, each fix was taken 0.7 s before its row's end stamp.

The v1 tables, including the shipped fixture above, label bin starts. If a 1 s bin's label moves
from its start to its end, a fix offset of `0.3` s becomes `-0.7` s to keep the same measurement time.
Changing `--stamps` alone does not recover the time at which each fix was taken. A single offset
can only approximate fixes whose positions within their bins vary; prefer the raw Sensor Logger
import, which keeps each fix's own timestamp.

The preprocessing work from [issue #426](https://github.com/jbrodovsky/strapdown-rs/issues/426)
belongs in `mems-nav-dataset`: label IMU bins at their ends and place fixes using their actual
measurement times. Import support here does not rewrite or repair those processed datasets. The
v2 simulator already produces interval-end IMU events and instantaneous GNSS fixes; v1's generator
in `attic/` remains historical code.

## The config

`setup` makes a config file for you:

```bash
cargo run --release -p strapdown-cli -- setup --output replay.toml
```

Name your log in it, and it works. Every other option is in it too, commented out, with its default and a line on what it does.
A file that is there already is never replaced. Without `--output`, the text goes to the terminal.

Only a few lines are needed:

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

[All keys and their defaults](https://github.com/jbrodovsky/strapdown-rs/blob/v2/crates/strapdown-cli/README.md#replaying-a-log) are in the README of the tool.

## With fewer and worse fixes

A drive under an open sky says little about a tunnel. A replay can withhold some of the fixes, and add errors to the others:

```toml
[withhold]
kind = "outages"            # or "keep_every", with `every_s`
on_s = 60.0
off_s = 30.0

[corrupt]
seed = 1
position_ned_m = [3.0, 3.0, 5.0]

[corrupt.lasting]           # errors that last for some 100 s
position_ned_m = [5.0, 5.0, 8.0]
```

All estimators get the same fixes. A second table says how far each was from the fixes **as they were recorded**, also from
those that it didn't get:

```bash
cargo run --release -p strapdown-cli -- replay examples/replay-outages.toml
```

```text
estimator  segments  accepted  forced  rejected  unused  position NIS/DOF  velocity NIS/DOF
ekf               1      5515       0        55       0             0.553             1.286
ukf               1      5515       0        55       0             0.553             1.286

distance from the recorded fixes  fixes  RMS m  median m  95% m  max m
ekf                                4165   21.0       7.7   37.2  310.1
ukf                                4165   21.0       7.7   37.5  310.0
```

The recorded fixes have errors of their own, so this is not the distance from the truth. For that, [simulate](simulate.md).

The large errors are from the outages: with the `[corrupt]` section alone, none is above 27 m. The IMU data of this recording
are averages over a second, so an IMU that reports more often does better.

A corrupted fix also states the noise and what lasts. To see what an estimator does with an error that nobody states, add a
`[[corrupt.offset]]`.

## Replay a flight

The log of a simulated flight can be replayed, too, whichever program wrote it. The same estimator gives the same solutions, bit for bit, and
another one can be compared on the same sensor data:

```toml
[source]
kind = "recording"
path = "target/multirotor/flight.mcap"
date = 2026-06-21           # the day of the flight

[[estimator]]
kind = "ukf"
baro = true
mag = true

[output]
folder = "target/multirotor-replay"
```

## A log that was cut short

If the computer loses its power while it writes a log, the log has no end, and its name is still `drive.mcap.partial`. A replay
refuses it, because it can't tell whether something is missing. This makes a whole log of what is left:

```bash
strapdown repair drive.mcap.partial --output drive.mcap
```

If the log was only cut short, at most the last 65 KiB are lost, which is under 3 s of IMU data at 100 Hz. The command prints when
the last sensor event was. The old file stays as it is.

!!! warning "A log that is damaged in the middle too"
    The new log has only what could still be read. Damage inside a chunk is an error, and nothing is written. But damage between
    two chunks can hide a whole one, and what would show that is at the end that was cut off. So if the disk itself may be faulty,
    look for gaps in the new log before you trust it.
