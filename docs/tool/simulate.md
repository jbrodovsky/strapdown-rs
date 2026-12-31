# Many simulated runs

One run says little about a filter. A thousand say how often it fails, how far off it is on a bad day, and whether it knows.
`strapdown simulate` makes them from one file:

```bash
cargo run --release -p strapdown-cli -- simulate examples/simulate.toml
```

```text
1000 runs of 120 s, with seeds 1 to 1000

ekf: no run failed

error over a run        median   90 %   99 %  largest  seed of it
horizontal, RMS, m        6.05   11.1   16.2     23.5         435
horizontal, largest, m    23.5   43.2   62.4     89.8         435
height, RMS, m           0.915   1.73   2.61     3.57         488
height, largest, m        2.03   4.57   7.29     9.29         789
velocity, RMS, m/s       0.584   1.04   1.45     2.08         435
tilt, RMS, deg           0.331  0.474  0.619    0.773         636
heading, RMS, deg        0.315  0.487  0.682    0.882         566

error at, s          position, m          velocity, m/s          attitude, deg
12.0         0.934 / 1.65 / 2.43  0.126 / 0.207 / 0.294   0.540 / 0.999 / 1.56
24.0         0.816 / 1.45 / 2.11  0.112 / 0.180 / 0.240   0.388 / 0.708 / 1.05
36.0         0.762 / 1.38 / 2.04  0.102 / 0.168 / 0.226  0.366 / 0.647 / 0.901
48.0         0.773 / 1.36 / 2.05  0.096 / 0.160 / 0.213  0.335 / 0.589 / 0.784
60.0         0.771 / 1.40 / 1.92  0.095 / 0.158 / 0.213  0.320 / 0.578 / 0.794
72.0         0.750 / 1.35 / 2.04  0.097 / 0.159 / 0.203  0.315 / 0.553 / 0.801
84.0         0.750 / 1.34 / 1.95  0.091 / 0.156 / 0.213  0.307 / 0.532 / 0.735
96.0          1.47 / 2.47 / 3.31  0.294 / 0.555 / 0.808  0.421 / 0.707 / 0.951
108.0         7.90 / 14.3 / 20.4    0.925 / 1.72 / 2.48    0.629 / 1.03 / 1.37
120.0         23.6 / 43.3 / 62.4     1.89 / 3.40 / 4.75    0.800 / 1.30 / 1.73
Each cell has the median, 90 % and 99 % of the runs.

NEES at, s  position    velocity    attitude    accel. bias    gyro bias  
12.0            1.03        1.01        0.98           1.02         1.01  
24.0            1.00        1.01        1.00           1.02         0.96  
36.0            0.99        1.01        1.04           1.00         0.98  
48.0            0.99        0.96        0.99           1.00         0.97  
60.0            0.99        0.99        0.99           1.01         1.02  
72.0            0.98        1.02        1.03           1.02         1.04  
84.0            0.98        1.00        0.99           1.03         1.02  
96.0            0.99        0.99        0.98           1.03         1.02  
108.0           1.00        1.02        1.00           1.02         1.02  
120.0           1.00        1.03        0.98           1.02         1.02  
It is as wrong as it says. Chance explains 0.92 to 1.09.

NIS of         measurements  average    chance explains
gnss_position         61000    1.002     0.993 to 1.007
gnss_velocity         61000    0.999     0.993 to 1.007
```

That is a vehicle which weaves for two minutes and has no fix for the last 30 s. A filter that is told how noisy its sensors
are is off by 23.5 m at most in half of the runs, and by 62.4 m in one of a hundred. The second table has the errors at some moments, each
over all runs. It shows how the filter settles, and how it drifts once the fixes stop.

## Whether the filter knows

The third table compares the errors with the uncertainties that the filter stated: the normalised estimation error
squared (NEES), divided by its degrees of freedom and averaged over the runs. **1 is right.** Above that, the filter is too sure of
itself, and below, more careful than it need be. A sign marks what chance doesn't explain. The biases are compared with those that the
simulated IMU really has.

The last table does the same with each kind of measurement: how far it was from what the filter expected, by the uncertainty that the filter
stated of that (NIS). This needs no truth, and [a replay](replay.md) has it for the fixes. Rejected measurements count, and those before `scored_from_s`
don't. **A filter that is right can have a low number here:** if it knows of [errors that last](#errors-of-a-receiver-that-last), it expects each fix
to be off by them, but one fix is off by the same as the one before. A measurement gets a sentence only if its ratio is off by more than a tenth: with tens of thousands of
measurements, chance explains so little that the sign marks a ratio of 1.02 too.

The same file has a second filter. It believes the datasheet of its IMU, and doesn't know that the vehicle shakes it:

```text
ekf, datasheet: no run failed

[...]

NEES at, s  position    velocity    attitude    accel. bias    gyro bias  
12.0            1.03        1.04        1.18 +         1.05         1.20 +
24.0            1.01        1.29 +      2.24 +         1.21 +       5.86 +
36.0            1.00        2.06 +      3.05 +         1.40 +      11.74 +
48.0            1.05        2.60 +      3.26 +         1.58 +      14.45 +
60.0            1.11 +      2.89 +      3.67 +         1.80 +      16.07 +
72.0            1.12 +      3.23 +      4.02 +         2.02 +      17.18 +
84.0            1.14 +      3.46 +      4.17 +         2.22 +      17.83 +
96.0            2.84 +      8.50 +      6.50 +         2.17 +      17.93 +
108.0           8.88 +     12.72 +      9.62 +         2.07 +      17.74 +
120.0          11.67 +     14.26 +     11.47 +         2.00 +      17.56 +
It is not as wrong as it says. Chance explains 0.92 to 1.09.
- It is too sure of the attitude from 12.0 s on: at 120.0 s, the errors are 3.39 times as large as it says.
- It is too sure of the gyroscope bias from 12.0 s on: at 96.0 s, the errors are 4.23 times as large as it says.
- It is too sure of the velocity from 24.0 s on: at 120.0 s, the errors are 3.78 times as large as it says.
- It is too sure of the accelerometer bias from 24.0 s on: at 84.0 s, the errors are 1.49 times as large as it says.
- It is too sure of the position from 60.0 s on: at 120.0 s, the errors are 3.42 times as large as it says.

NIS of         measurements  average    chance explains
gnss_position         61000    1.007     0.993 to 1.007
gnss_velocity         61000    1.695 +   0.993 to 1.007
- It is too sure of what it expects of gnss_velocity: the measurements are 1.30 times as far off as it says.
```

The findings are in the order in which they begin, and give a ratio of standard deviations: the square root of the number in the table. **With many
runs, chance explains so little that a small ratio is a finding too.** Look at how large it is. No finding doesn't prove that a filter is right,
either, because two mistakes can cancel.

**One finding is expected: `mag_heading`.** With the usual allowance for the field that nobody models, an estimator "is not sure enough of what
it expects of mag_heading", by a wide margin, and without the allowance it is a little too sure. Neither says that the magnetometer is wrong:
[the page on the magnetometer](../navigation/barometer-magnetometer.md#in-strapdown) says why.

Its errors are only a fifth larger, so they alone would not give it away. But what it says about them is worthless after the
outage:

![Two plots. The errors of the two filters over a thousand runs are close to each other. The NEES of the one that is told of the vibration stays at 1, and that of the other grows to 11](../figures/many_runs.svg)

## Make one run again

Each run has a seed, which settles all that is random in it: the noise and the biases of the sensors, the gusts, and how far
off the start is. The last column of the first table has the seed of the worst run. To look at it:

```bash
cargo run --release -p strapdown-cli -- simulate examples/simulate.toml --seed 435 --log target/run-435.mcap
```

The log has the sensor events, the truth, and what each filter made of it. [Look at it](view.md), or [replay](replay.md) it
through another filter.

The runs are spread over all cores. `--threads` sets how many, and changes nothing about the results.

## For a program

`--json batch.json` writes all of this to a file, with an object for each estimator: the `failures` with their seeds, the `errors` of a whole run,
`errors_over_time`, and `consistency` with the `nees`, the `nis` and the `findings`. The percentiles are `p50`, `p90` and `p99`. Where a run failed, an error can be `null`.

## The scenario

```toml
[runs]
count = 1000
duration_s = 120.0
scored_from_s = 30.0

[vehicle]
kind = "weave"

[sensors]
imu = "bmi088"
imu_noise_scale = 5.0
accel_bias_walk_m_s2_per_sqrt_s = 1e-4
gyro_bias_walk_rad_s_per_sqrt_s = 1e-6

[sensors.gnss]
position_ned_m = [1.5, 1.5, 3.0]
velocity_ned_m_s = [0.1, 0.1, 0.2]

[[fault]]
kind = "outage"
sensor = "gnss"
from_s = 90.0

[[estimator]]               # as in the config of a replay
kind = "ekf"
imu = "bmi088"
imu_noise_scale = 5.0
accel_bias_walk_m_s2_per_sqrt_s = 1e-4
gyro_bias_walk_rad_s_per_sqrt_s = 1e-6
gnss_lasting_error_ned_m = [0.0, 0.0, 0.0]   # the simulated errors are new in every fix
```

| Section | What it says |
|---|---|
| `[runs]` | how many runs, how long each is, and when the errors count |
| `[vehicle]` | `still`, `weave`, `legs`, `x500` or `own` |
| `[place]` | where the vehicle starts. The Earth's magnetic field also needs a `date` |
| `[weather]` | the wind and its gusts, for a vehicle that flies |
| `parts` | a file with [sensors of your own](parts.md#your-own) |
| `[sensors]` | the IMU by its [part number](parts.md) or its [grade](../simulator.md#grades-of-imu), GNSS, a barometer and a magnetometer |
| `[start]` | how far off the start is. The filters are told that |
| `[[fault]]` | `outage` silences a sensor, `gnss_offset` moves the fixes, `gnss_drift` moves them ever further, and `imu_bias` adds a bias |
| `[[estimator]]` | the filters, which all get the same events |

The [README of the tool](https://github.com/jbrodovsky/strapdown-rs/blob/main/crates/strapdown-cli/README.md#simulating-many-runs) has every key
and its default.

## Several receivers and several filters

With `receivers = 3` in `[sensors.gnss]`, the vehicle has three such receivers, each with noise of its own. An estimator has a `scheme` that says
what to do with them:

| `scheme` | What it is |
|---|---|
| `single` | one INS with all measurements. This is the default |
| `federated` | [an INS for each receiver](../navigation/federated.md), which leaves out one that contradicts the others |
| `cascaded` | an INS with the first receiver, whose solution goes [to another one](../navigation/cascade.md) with the other two |

`examples/simulate-receivers.toml` has one of each. The third receiver drifts off by 0.14 m/s from the end of the first minute on, and doesn't
know it:

```toml
[[fault]]
kind = "gnss_drift"
receiver = 2                     # the first has the number 0
drift_ned_m_s = [0.1, 0.1, 0.0]
from_s = 60.0
```

These are the errors over the ground in the two minutes after that, as medians of 50 runs:

| | RMS | largest |
|---|---|---|
| `single` | 1.15 m | 2.80 m |
| `federated` | 0.49 m | 1.19 m |
| `cascaded` | 1.17 m | 3.05 m |

Only the federated one finds the fault. The other two follow the receiver until their gates reject it, by which time they have gone two or three metres
with it. A cascade isn't there to find faults, but to go by another navigator without counting anything twice.

`strapdown replay` knows the same schemes. Its log has to have the other receivers as positions and velocities of the sources 1 and 2.

## A path of your own

A vehicle of the kind `legs` follows a level path, one leg after the other. This one flies straight on, turns to the right, brakes, and then goes on at 15 m/s:

```toml
[vehicle]
kind = "legs"
speed_m_s = 25.0
banks = true        # it leans into its turns, as an aircraft does and a car doesn't
legs = [
    { for_s = 30.0 },
    { for_s = 10.0, turn_deg = 90.0 },
    { for_s = 5.0, faster_m_s = -10.0 },
]
```

A turn and a change of speed begin and end gently, and one leg can have both.

## A vehicle that something commands

`still`, `weave` and `legs` move as they are told to, and need no commands. A vehicle that flies by its forces does, and **no autopilot is built in**.
A program of yours brings it, and calls the same simulation:

```rust
let batch = simulate_with(&scenario, threads, |seed| {
    let mut autopilot = MyAutopilot::new();
    let commander = move |event: &SensorEvent, estimator: &dyn Estimator| autopilot.command(event, &estimator.solution());
    Ok((scenario.x500(seed)?, commander))
})?;
println!("{batch}");
```

The commander gets each event after the filters have, and knows the first filter of the scenario. With `kind = "own"`, the
program makes the vehicle too, and it can be anything that is a `SimulatedPlant`. The documentation of
`strapdown_cli::simulation` drives a robot on wheels like that.

## Errors of a receiver that last

With `position_ned_m` alone, every fix has a new error, and a filter averages these away. **The errors of a real receiver last**, from
the ionosphere and from reflected signals. This adds such errors, of the size that a phone has under an open sky, and gaps as under
bridges:

```toml
[sensors.gnss.lasting]      # 3.5 m along north and east and 5.25 m down, over some 100 s

[sensors.gnss.gaps]
first_at_s = 60.0
lasts_s = 5.0
every_s = 45.0
```

No filter here knows that errors last. It takes a hundred fixes with the same error for a hundred opinions. So **an estimator adds what
the receiver states of its fixes** to the uncertainty of the position. The position itself stays the same.

If you know better how large the errors are that last, say so:

```toml
[[estimator]]
kind = "ekf"
gnss_lasting_error_ned_m = [3.5, 3.5, 5.25]
```

**With zeros, it adds nothing.** That is right for a simulated receiver without `lasting` or `sky`, whose errors are new in every fix, as
[above](#the-scenario). With any other, the filter is then far too sure of its position. This is the NEES of the position after three
minutes, in 200 runs each:

| Errors of the fixes | With zeros | As stated by the receiver |
|---|---|---|
| new in every fix | 1.0 | 0.01 |
| these ones, that last | 119 | 0.7 |
| from a sky, as below | 212 | 1.0 |
| from a sky, over a street of 20 m between houses of 20 m | 575 | 3.9 |

In the street, reflected signals are off by more than the receiver knows.

A barometer helps, but its bias and a lasting error of the GNSS height look alike to a filter:

| In the runs of 20 minutes | Median of the height's RMS error |
|---|---|
| without a barometer | 4.5 m |
| with one | 3.8 m |
| with one whose bias the filter takes for constant, `baro_bias_walk_m_per_sqrt_h = 0.0` | 2.1 m |

The last one was told the truth, since the simulated bias hardly changes. The weather changes a real one.

A [sky](../simulator.md#a-receiver-with-satellites) is more realistic than both. Its errors also come from where the satellites are:

```toml
[sensors.gnss.sky]          # GPS and Galileo, over an open field

[sensors.gnss.sky.street]   # and now between houses
direction_deg = 30.0
width_m = 20.0
height_m = 20.0
```

## What it doesn't show

- No estimator corrects errors of fixes that last. It only states them. [The comparison](../comparison.md) has recordings.
- A fault comes at the same time in every run.
- The IMU can't fall silent.
- It doesn't say which sensor causes the errors. [`strapdown budget`](budget.md) does.
