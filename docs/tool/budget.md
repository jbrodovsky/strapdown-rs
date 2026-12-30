# Where the errors come from

[`strapdown simulate`](simulate.md) says how large the errors are, and needs a thousand runs for it. It doesn't say what causes them. Would a better
gyroscope help, or a better receiver? `strapdown budget` answers that from one run:

```bash
cargo run --release -p strapdown-cli -- budget examples/simulate.toml
```

```text
ekf: one standard deviation of each error

time s  horizontal m  height m  velocity m/s  tilt deg  heading deg
12.0            0.65      0.88         0.143     0.414        0.530
24.0            0.55      0.77         0.124     0.293        0.378
36.0            0.54      0.75         0.116     0.272        0.327
48.0            0.53      0.75         0.111     0.260        0.301
60.0            0.53      0.74         0.109     0.251        0.287
72.0            0.53      0.73         0.107     0.245        0.278
84.0            0.53      0.73         0.106     0.240        0.272
96.0            1.38      0.96         0.365     0.354        0.341
108.0           9.27      1.71         1.135     0.537        0.468
120.0          28.37      2.76         2.244     0.697        0.585

Where the variance at 120 s comes from, in percent

source                           horizontal  height  velocity  tilt  heading
gyroscope noise                        85.4    24.4      90.1  92.4     82.2
GNSS velocity noise                    13.1    36.0       8.4   5.6     15.9
accelerometer noise                     0.8    20.7       0.7   0.3      0.5
GNSS position noise                     0.2    15.5       0.2   0.1      0.3
accelerometer bias walk                   -     2.7         -     -        -
gyroscope bias at the start             0.4       -       0.5   0.6      0.9
accelerometer bias at the start           -       -         -   0.9        -
velocity at the start                     -     0.3         -     -        -
position at the start                     -     0.2         -     -        -
heading at the start                      -       -         -     -      0.1
```

The scenario has no fixes in its last 30 s. The first table has one standard deviation of each error at some moments of the run. The second one
says how much of the variance, which is the square of that, each source has caused by the end. A dash is less than 0.1 %.

So here the noise of the gyroscope matters most, and the receiver's velocity is next. Two changes to the scenario confirm it:

| In both `[sensors]` and `[[estimator]]` | Horizontal error after 30 s without fixes |
|---|---|
| as it is | 28.4 m |
| velocity from GNSS with 0.03 m/s of noise in place of 0.1 m/s | 25.0 m |
| half the noise of the IMU | 16.0 m |

`--json FILE.json` writes the shares at every moment to a file.

## How it works

One vehicle flies the scenario with perfect sensors. They still state the noise that they would have, so the estimator's covariance is that of a real
flight. It is carried along in parts, one for each source: what was uncertain at the start, each noise of the IMU, the walk of each bias, and
the noise of each sensor. What the filter does to its covariance it does to each part, and so they always add up to it.
`estimate::budget` has the mathematics.

That agrees with the thousand runs of the same scenario. This is the root mean square of their errors beside the budget, for the first estimator:

| At, s | Position, m: budget | runs | Velocity, m/s: budget | runs | Attitude, deg: budget | runs |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 1.09 | 1.11 | 0.143 | 0.145 | 0.673 | 0.671 |
| 84 | 0.90 | 0.90 | 0.106 | 0.106 | 0.363 | 0.360 |
| 96 | 1.68 | 1.68 | 0.365 | 0.363 | 0.492 | 0.482 |
| 108 | 9.43 | 9.47 | 1.135 | 1.143 | 0.712 | 0.710 |
| 120 | 28.50 | 28.70 | 2.244 | 2.249 | 0.910 | 0.900 |

## What it doesn't show

- **It believes the estimator.** The budget is about the noise that the config tells each estimator, not about the noise that is simulated. The second
  estimator of the example is told a fifth of the real noise of its IMU. Its budget ends at 8 m, and its real errors are larger than those of the
  first. Only `simulate` finds that.
- **It is linear.** Large errors, such as those of a heading that isn't known, do more than their share.
- **With a magnetometer the budget is cautious.** The filter leaves out what its own tilt does to the reading, and
  `unmodeled_magnetic_field_ut` covers that with a margin. In a simulated weave, the real errors of the velocity were 0.8 times the budget.
- A bias or an offset from a `[[fault]]` is the same in every run, so it has no variance, and the command refuses it. An `outage` works.
- Only an estimator of the kind `ekf` can do it, and only on a vehicle that needs no commands.
- While an estimator still [searches for its heading](../navigation/unknown-heading.md), the shares are those of the one that fits best, and
  `other headings that may be right` is what the search adds because it could be another.
- What the filter adds of its own accord, as after a rejected measurement, is a source too, if it happens. With perfect sensors it seldom does.
