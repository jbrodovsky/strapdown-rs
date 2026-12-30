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

NEES at, s  position    velocity    attitude  
12.0            1.03        1.01        0.98  
24.0            1.00        1.01        1.00  
36.0            0.99        1.01        1.04  
48.0            0.99        0.96        0.99  
60.0            0.99        0.99        0.99  
72.0            0.98        1.02        1.03  
84.0            0.98        1.00        0.99  
96.0            0.99        0.99        0.98  
108.0           1.00        1.02        1.00  
120.0           1.00        1.03        0.98  
It is as wrong as it says. Chance explains 0.92 to 1.08.
```

That is a vehicle which weaves for two minutes and has no fix for the last 30 s. A filter that is told how noisy its sensors
are is off by 23.5 m at most in half of the runs, and by 62.4 m in one of a hundred.

## Whether the filter knows

The second table compares the errors with the uncertainties that the filter stated: the normalised estimation error
squared (NEES), divided by its degrees of freedom and averaged over the runs. **1 is right.** Above that, the filter is too sure of
itself, and below, more careful than it need be. A sign marks what chance doesn't explain.

The same file has a second filter. It believes the datasheet of its IMU, and doesn't know that the vehicle shakes it:

```text
ekf, datasheet: no run failed

[...]

NEES at, s  position    velocity    attitude  
12.0            1.03        1.04        1.18 +
24.0            1.01        1.29 +      2.24 +
36.0            1.00        2.06 +      3.05 +
48.0            1.05        2.60 +      3.26 +
60.0            1.11 +      2.89 +      3.67 +
72.0            1.12 +      3.23 +      4.02 +
84.0            1.14 +      3.46 +      4.17 +
96.0            2.84 +      8.50 +      6.50 +
108.0           8.88 +     12.72 +      9.62 +
120.0          11.67 +     14.26 +     11.47 +
It is not as wrong as it says: + is too sure of itself, and - too careful. Chance explains 0.92 to 1.08.
```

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
| `[vehicle]` | `still`, `weave`, `x500` or `own` |
| `[place]` | where the vehicle starts. The Earth's magnetic field also needs a `date` |
| `[weather]` | the wind and its gusts, for a vehicle that flies |
| `parts` | a file with [sensors of your own](parts.md#your-own) |
| `[sensors]` | the IMU by its [part number](parts.md) or its [grade](../simulator.md#grades-of-imu), GNSS, a barometer and a magnetometer |
| `[start]` | how far off the start is. The filters are told that |
| `[[fault]]` | `outage` silences a sensor, `gnss_offset` moves the fixes, and `imu_bias` adds a bias |
| `[[estimator]]` | the filters, which all get the same events |

The [README of the tool](https://github.com/jbrodovsky/strapdown-rs/blob/v2/crates/strapdown-cli/README.md#simulating-many-runs) has every key
and its default.

## A vehicle that something commands

`still` and `weave` move as they are told to, and need no commands. A vehicle that flies by its forces does, and **no autopilot is built in**.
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
