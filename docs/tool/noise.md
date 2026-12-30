# The noise of an IMU

A filter has to know [how much noise](../navigation/filter.md#the-noise-of-the-sensors) its IMU makes. `strapdown noise`
measures it, from a recording in which the IMU lay still:

```bash
cargo run --release -p strapdown-cli -- noise <recording>
```

The recording is a folder of the phone app Sensor Logger, or a [log](index.md#logs). A folder needs only the files of the
gyroscope and the accelerometer, and no GNSS fix.

## Record it

1. Put the sensor on something heavy that doesn't shake, away from people, fans and the sun.
2. Let it run for half an hour first, so that it is warm.
3. Record without a gap: **ten minutes for the white noise, some hours or a night for the bias**. The command uses the longest
   stretch without a gap, and says how long that is.

## What it prints

This is a simulated IMU after ten minutes:

```text
The longest stretch without a gap: 600 s at 10.0 Hz

m/s^2 and rad/s  noise, 1/sqrt(Hz)  bias instability  bias walk, 1/sqrt(s)
accelerometer x    8.43e-3 ± 7.9 %         < 2.37e-3             < 3.19e-4
accelerometer y    8.74e-3 ± 7.6 %         < 2.22e-3             < 3.31e-4
accelerometer z    8.79e-3 ± 7.1 %         < 1.56e-3             < 2.15e-4
gyroscope x        1.22e-3 ± 7.2 %         < 2.12e-4             < 3.61e-5
gyroscope y        1.23e-3 ± 7.1 %         < 2.42e-4             < 3.09e-5
gyroscope z        1.24e-3 ± 7.1 %         < 2.09e-4             < 2.99e-5

# For an estimator in a config file: the largest of the three axes.
accel_noise_m_s2_per_sqrt_hz = 8.79e-3
gyro_noise_rad_s_per_sqrt_hz = 1.24e-3
# accel_bias_walk_m_s2_per_sqrt_s: under 3.31e-4, too little for a recording of this length to show
# gyro_bias_walk_rad_s_per_sqrt_s: under 3.61e-5, too little for a recording of this length to show
```

and after a day:

```text
The longest stretch without a gap: 86400 s at 10.0 Hz

m/s^2 and rad/s  noise, 1/sqrt(Hz)  bias instability  bias walk, 1/sqrt(s)
accelerometer x    8.48e-3 ± 0.5 %         < 4.37e-4       1.05e-4 ± 4.7 %
accelerometer y    8.55e-3 ± 0.5 %         < 5.67e-4       9.54e-5 ± 5.0 %
accelerometer z    8.64e-3 ± 0.5 %         < 3.85e-4       1.00e-4 ± 4.8 %
gyroscope x        1.22e-3 ± 0.5 %         < 8.34e-5       1.94e-5 ± 4.2 %
gyroscope y        1.22e-3 ± 0.5 %         < 4.42e-5       2.04e-5 ± 4.1 %
gyroscope z        1.22e-3 ± 0.5 %         < 9.28e-5       1.89e-5 ± 4.3 %

# For an estimator in a config file: the largest of the three axes.
accel_noise_m_s2_per_sqrt_hz = 8.64e-3
gyro_noise_rad_s_per_sqrt_hz = 1.22e-3
accel_bias_walk_m_s2_per_sqrt_s = 1.05e-4
gyro_bias_walk_rad_s_per_sqrt_s = 2.04e-5
```

- **`±` is one standard deviation.** What was put in is 8.58e-3 and 1.22e-3 for the noise, and 1e-4 and 2e-5 for the walk of
  the bias. There was no instability.
- **`<` means that the recording is too short to show it.** If there were more than this, it would have shown, in 95 % of
  the cases. The line for the config is then a comment, and the default applies.
- **The last lines go into an `[[estimator]]` section** of the config of a [replay](replay.md#the-config).

If the sensor moved, vibrated or warmed up, a warning says so, and there are no lines for a config. A slow drift can still
pass for a walk of the bias, so look at a day's recording twice before you believe a large one.

!!! warning "These are the least that a filter should believe"

    A vehicle shakes its sensors, and that makes the noise several times as large. A filter that believes in too little
    is too sure of itself. Start with these numbers for a vehicle that stands, and with five times the noise for one that
    moves. Then see in a [replay](replay.md) whether the NIS is about 1.

## From the plot in a datasheet

Before you buy a sensor, there is no recording. But many datasheets show the Allan deviation as a plot. Read some points off it,
at least four, into a CSV file:

```text
# deg/h
time_s,deviation,uncertainty
1,6.05,
10,2.06,0.05
100,1.0,
1000,0.82,
3000,0.81,
```

`strapdown noise --points points.csv` then finds the same three numbers, **in the unit of the points**:

```text
in the unit of the points           amount                                           where
noise, 1/sqrt(Hz)           6.00e0 ± 8.3 %                                    read at 10 s
bias instability           1.20e0 ± 18.3 %                                  read at 3000 s
bias walk, 1/sqrt(s)             < 2.52e-2                    needs longer averaging times
floor of the curve                 7.98e-1  0.664 of the instability: a datasheet's number
```

**The floor is the number to copy.** "Bias instability" in the table is the $B$ of IEEE Std 952, whose curve ends in a
floor of $0.664 B$. A datasheet's bias instability, or in-run bias stability, is that floor, and so is the
`bias_instability` of a simulated IMU. Here the plot ends at about 0.8 deg/h, and that is the
floor of the last row.

With `--unit`, the tool also writes the numbers as a config and a [parts file](parts.md) take them. The units are `deg/h`,
`deg/s` and `rad/s` for a gyroscope, and `ug`, `mg` and `m/s^2` for an accelerometer:

```bash
strapdown noise --points points.csv --unit deg/h
```

```text
# For an estimator in a config file, in SI units.
gyro_noise_rad_s_per_sqrt_hz = 2.91e-5
# gyro_bias_walk_rad_s_per_sqrt_s: the points don't show it. It is below 1.22e-7

# For `[imu.gyro]` of an `[[imu]]` in a parts file, as a datasheet states them.
angular_random_walk_deg_per_sqrt_h = 1.00e-1
bias_instability_deg_h = 7.98e-1
# bias_walk_deg_h_per_sqrt_s: the points don't show it. It is below 2.52e-2
```

So the 6.00 (deg/h)/√Hz of the table are an angular random walk of 0.1 deg/√h, which is how a datasheet states it. The
bias instability of the part is the floor. Where the points don't show a number, the line says below what it is, in
the unit of its key, which is an upper bound to start an estimator from. With `--json`, the file then has the `unit`.

`uncertainty` says how well you could read a point, as a share of it: 0.05 for 5 %. Without one, it is 0.1. The result can't know how
typical the maker's own sensor was.

"Read at" is the point that says the most about a number. If a number isn't found, the last column says what the plot lacks.

## The curve as data

`--json noise.json` also writes the curve and the fit, for a plot or a program of your own. It works for a recording and for points. Each axis of a
recording has:

| Key | What it is |
|---|---|
| `sensor`, `axis`, `unit` | `accelerometer` in m/s^2 or `gyroscope` in rad/s, along `x`, `y` or `z` |
| `points` | the curve: `time_s`, `deviation`, its `uncertainty` as a share of it, and the deviation of the `fit` |
| `white_noise`, `bias_instability`, `bias_walk` | `value`, `uncertainty` and `read_at_s` if it was found |
| | or else `below`, and what it `lacks`: `longer_times`, `shorter_times` or `certainty` |
| `floor` | 0.664 times the `value` of `bias_instability`, if that was found: what a datasheet calls the bias instability |
| `misfit` | where the fit is the farthest from the curve, if that is more than chance |

`certainty` means that the instability is hidden between the white noise and the walk, or that the points are too uncertain to show any of the three. A longer recording tells them apart only slowly.

In a Rust program, [`ImuAllan`](https://github.com/jbrodovsky/strapdown-rs/blob/main/crates/strapdown-cli/src/noise.rs) has the same.

## How it works

It takes averages over a time $\tau$, and compares each with the next one. Half of their mean squared difference is the
**Allan variance**. Each kind of noise shows at another $\tau$:

$$
\sigma^2(\tau) = \frac{N^2}{\tau} + \frac{2 \ln 2}{\pi} B^2 + \frac{K^2 \tau}{3}
$$

White noise $N$ averages out, the walk of the bias $K$ grows with time, and the bias instability $B$ is a floor between the two.

![The Allan deviation of a simulated gyroscope against the averaging time, with the lines of the white noise and of the bias walk](../figures/sensor_noise.svg)

The command finds the $N$, $B$ and $K$ with which the measured curve is the most likely. It leaves out averages of fewer than
32 samples, because there the curve shows the low-pass filter of the sensor.

A simulated IMU takes the height of the floor, which is $0.66\,B$, as datasheets do. A config has no key for $B$. The filter knows a bias that walks, and none that flickers. If $B$ is found and $K$ isn't, the bias still
moves: a walk of about $B^2 / N$ covers it, with the two numbers of the table. Such a bias has walked by $B$ after
$(N / B)^2$ seconds, which is about when the white noise has averaged out as far as $B$.

The program that made the output and the figure is
[`sensor_noise.rs`](https://github.com/jbrodovsky/strapdown-rs/blob/main/crates/strapdown-examples/examples/sensor_noise.rs).
