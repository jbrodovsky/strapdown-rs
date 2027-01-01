# Where the errors come from

[`strapdown simulate`](simulate.md) says how large the errors are, and needs a thousand runs for it. It doesn't say what causes them. Would a better
gyroscope help, or a better receiver? `strapdown budget` answers that from one run:

```bash
cargo run --release -p strapdown-cli -- budget examples/simulate.toml
```

```text
ekf: one standard deviation of each error, and in brackets what it says itself

time s   horizontal m     height m   velocity m/s       tilt deg    heading deg
12.0      0.65 (0.65)  0.88 (0.88)  0.143 (0.143)  0.414 (0.414)  0.530 (0.530)
24.0      0.55 (0.55)  0.77 (0.77)  0.124 (0.124)  0.293 (0.293)  0.378 (0.378)
36.0      0.54 (0.54)  0.75 (0.75)  0.116 (0.116)  0.272 (0.272)  0.327 (0.327)
48.0      0.53 (0.53)  0.75 (0.75)  0.111 (0.111)  0.260 (0.260)  0.301 (0.301)
60.0      0.53 (0.53)  0.74 (0.74)  0.109 (0.109)  0.251 (0.251)  0.287 (0.287)
72.0      0.53 (0.53)  0.73 (0.73)  0.107 (0.107)  0.245 (0.245)  0.278 (0.278)
84.0      0.53 (0.53)  0.73 (0.73)  0.106 (0.106)  0.240 (0.240)  0.272 (0.272)
96.0      1.38 (1.38)  0.96 (0.96)  0.365 (0.365)  0.354 (0.354)  0.341 (0.341)
108.0     9.27 (9.27)  1.71 (1.71)  1.135 (1.135)  0.537 (0.537)  0.468 (0.468)
120.0   28.37 (28.37)  2.76 (2.76)  2.244 (2.244)  0.697 (0.697)  0.585 (0.585)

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

The scenario has no fixes in its last 30 s. The first table has one standard deviation of each error at some moments of the run, and in brackets the
one that the estimator states. This estimator is told the truth about its sensors, so the two are the same. The second table
says how much of the variance, which is the square of that, each source has caused by the end. A dash is less than 0.1 %.

So here the noise of the gyroscope matters most, and the receiver's velocity is next. Two changes to the scenario confirm it:

| In both `[sensors]` and `[[estimator]]` | Horizontal error after 30 s without fixes |
|---|---|
| as it is | 28.4 m |
| velocity from GNSS with 0.03 m/s of noise in place of 0.1 m/s | 25.0 m |
| half the noise of the IMU | 16.0 m |

`--json FILE.json` writes the shares at every moment to a file.

## An estimator that is told wrong numbers

The second estimator of the example believes the datasheet of its IMU, and has a fifth of the real noise:

```text
ekf, datasheet: one standard deviation of each error, and in brackets what it says itself

time s  horizontal m     height m   velocity m/s       tilt deg    heading deg
12.0     0.65 (0.65)  0.88 (0.88)  0.143 (0.141)  0.416 (0.384)  0.530 (0.494)
24.0     0.55 (0.55)  0.77 (0.77)  0.130 (0.116)  0.310 (0.204)  0.391 (0.269)
36.0     0.54 (0.54)  0.75 (0.75)  0.144 (0.100)  0.317 (0.174)  0.346 (0.227)
48.0     0.53 (0.53)  0.75 (0.74)  0.161 (0.091)  0.316 (0.159)  0.316 (0.201)
60.0     0.54 (0.53)  0.74 (0.74)  0.168 (0.085)  0.308 (0.148)  0.299 (0.182)
72.0     0.54 (0.53)  0.74 (0.72)  0.170 (0.081)  0.300 (0.140)  0.293 (0.169)
84.0     0.54 (0.53)  0.75 (0.71)  0.172 (0.079)  0.294 (0.134)  0.292 (0.158)
96.0     1.91 (0.90)  1.03 (0.88)  0.478 (0.139)  0.399 (0.142)  0.361 (0.173)
108.0   11.74 (3.19)  1.85 (1.32)  1.333 (0.320)  0.577 (0.167)  0.486 (0.211)
120.0   33.69 (8.15)  2.98 (1.91)  2.524 (0.572)  0.738 (0.192)  0.603 (0.249)
```

At the end it says 8 m, and it is wrong by 34 m. That is also worse than the 28 m of the estimator that knows. The same goes for an estimator without a
state for something that is there, such as the scale errors of a cheap IMU or an error of the receiver that lasts: the budget has what that does to
the solution, and lists it as a source.

Which value is best for a number that nobody knows well? `--sweep` tries several of them:

```bash
cargo run --release -p strapdown-cli -- budget examples/simulate.toml --sweep estimator.imu_noise_scale=1,2,5,10,20
```

```text
ekf: one standard deviation of each error at 120 s, and in brackets what it says itself

estimator.imu_noise_scale   horizontal m     height m   velocity m/s       tilt deg    heading deg
1                           33.69 (8.15)  2.98 (1.91)  2.524 (0.572)  0.738 (0.192)  0.603 (0.249)
2                          30.06 (13.42)  2.90 (2.07)  2.336 (1.002)  0.711 (0.312)  0.594 (0.315)
5                          28.37 (28.37)  2.76 (2.76)  2.244 (2.244)  0.697 (0.697)  0.585 (0.585)
10                         30.11 (52.21)  2.91 (4.04)  2.362 (4.235)  0.723 (1.335)  0.606 (1.077)
20                         40.24 (96.53)  3.37 (6.66)  3.141 (7.960)  0.942 (2.550)  0.799 (2.025)
```

The errors are smallest where the number is right, at 5. Twice as much or half as much costs only 6 %, but what the filter says of itself is wrong
by a factor of about 2. The key is that of a section and a number in the scenario, and `estimator` stands for all of them, so the second one's
table is the same here. `sensors.imu_noise_scale` would change the IMU instead.

`[estimator.blocks]` chooses the [blocks of states](states.md#a-filter-with-a-list-of-blocks) here, too, so the budget says what it costs to leave one
out or only to consider it. For
[`examples/simulate-blocks.toml`](https://github.com/jbrodovsky/strapdown-rs/blob/main/examples/simulate-blocks.toml), these are the horizontal errors
after 300 s:

| Filter | Really | It says |
|---|---:|---:|
| without states for the lasting error of the receiver | 3.74 m | 0.78 m |
| with them | 2.54 m | 2.54 m |

## How it works

One vehicle flies the scenario with perfect sensors, and the estimator makes its solution of that. Beside it goes the covariance of the error that this
estimator really makes: with the real noise of the sensors and all their errors, but with the gains that the estimator works out from what it was told. It is carried along in parts, one
for each source: what was uncertain at the start, each noise of the IMU, the walk of each bias, and the noise of each sensor.
`estimate::budget` has the mathematics.

That agrees with many runs of the same scenario. This is the root mean square of the errors of 500 runs beside the budget, at 120 s, for each value of the sweep:

| `imu_noise_scale` | Position, m: budget | runs | Velocity, m/s: budget | runs | Attitude, deg: budget | runs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 33.8 | 34.5 | 2.52 | 2.58 | 0.95 | 0.96 |
| 2 | 30.2 | 31.0 | 2.34 | 2.38 | 0.93 | 0.92 |
| 5 | 28.5 | 28.8 | 2.24 | 2.25 | 0.91 | 0.89 |
| 10 | 30.3 | 29.9 | 2.36 | 2.32 | 0.94 | 0.92 |
| 20 | 40.4 | 39.1 | 3.14 | 3.05 | 1.24 | 1.20 |

Before the outage, the runs with a scale of 1 were up to 9 % worse than the budget.

## What it doesn't show

- **It rejects nothing.** An estimator that is much too sure of itself takes good measurements for bad ones. With perfect sensors that doesn't
  happen, so for such an estimator the real errors can be quite different.
- **It is linear.** Large errors, such as those of a heading that isn't known, do more than their share.
- **Some errors aren't random enough.** Those from the satellites (`sky`), a lasting error of the velocity, and what a gyroscope feels of acceleration are
  left out or simplified. The command says so below its tables if the scenario has them.
- A bias or an offset from a `[[fault]]` is the same in every run, so it has no variance, and the command refuses it. An `outage` works.
- Only an estimator of the kind `ekf` can do it, and only on a vehicle that needs no commands. For any other vehicle, a program of yours can give its log to
  `error_budget_of_log`.
- A filter with [states of your own](../extending/measurements.md#in-a-program-with-configs) has no budget and is refused. Only you know how large the real
  error behind such a state is, and how its sensor really errs.
- No simulated vehicle has an error in the lever arm, in the delay of the receiver or in the scale of an odometer. The budget of a filter that has
  states for these counts only what the states cost.
- While an estimator still [searches for its heading](../navigation/unknown-heading.md), the shares are those of the one that fits best, and
  `other headings that may be right` is what the search adds because it could be another.
- What the filter adds of its own accord, as after a rejected measurement, is a source too, if it happens. With perfect sensors it seldom does.
