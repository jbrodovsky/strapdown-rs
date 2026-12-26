# Scale errors and misalignment of the IMU

A cheap gyroscope reads a turn of 90° as 89.6° or 90.5°, because its scale is off. Its axes are also not quite at right angles to
each other, so that a turn about one axis shows a little on the others. The accelerometers have the same two errors.

A bias is there all the time. **These errors show only when the vehicle turns or accelerates**, and they grow with how much. A filter that
knows only biases takes them for noise, or for a bias that changes. Then it is too sure of its attitude.

## Theory

Three scale errors on the diagonal and six misalignments beside it make a matrix for each sensor. What the sensor measures, less its
bias, is

$$
\tilde f = (I + M_a)\, f, \qquad \tilde \omega = (I + M_g)\, \omega .
$$

The filter can estimate $M_a$ and $M_g$, which makes 18 states more. They are constant. The fixes show them as they show a
bias: a turn that was measured wrongly tilts the state, a tilt makes a wrong acceleration, and that makes a wrong velocity.

## What it is worth

A simulated vehicle makes long turns to the left and to the right. It has GNSS for three minutes and then none for one. This is
the median of 300 runs, with two [grades of IMU](../simulator.md#grades-of-imu):

| IMU | States for these errors | Largest error over the ground | NEES of the attitude, 180 s |
|---|---|---|---|
| industrial | without | 44.7 m | 26.4 |
| industrial | with | 22.3 m | 1.5 |
| consumer | without | 139.8 m | 155.2 |
| consumer | with | 94.5 m | 10.9 |

![Two plots. With the states, the errors over the ground are smaller with both IMUs. The NEES of the attitude is close to right with the industrial IMU, and still ten times too high with the consumer one](../figures/imu_calibration.svg)

**The attitude is about as wrong as the filter says with the industrial IMU, and not with the consumer one.** The rest there comes from the
gyroscopes, which feel the acceleration in a long turn. No state here is for that.

!!! warning "Telling the filter of more noise is not the same"

    That makes the attitude as wrong as stated, too. But a filter that trusts its IMU less also learns less about it: after the
    same outage, the position was two to three times as far off.

## What it costs

A step of the filter with 33 states takes about ten times as long as one with 15, and the filter needs six times the memory. On a desktop
computer that is 20 µs, which matters little. **On a microcontroller, measure it first.**

It is worth nothing where these errors don't show: on a vehicle that hardly turns, or with an IMU whose maker has calibrated it well. If
your vehicle swings to and fro quickly, the errors cancel, and the position gains little, although the attitude is as wrong
as the filter says.

## In strapdown

Take a state that has the calibration, and give the filter an idea of how large the errors are:

```rust
let sigmas = CalibrationSigmas::default();
let covariance = Dense::new(start.covariance_with(&sigmas)?)?;
let filter: Ekf<NavState33<f64>> = Ekf::new(start.mean(), covariance)?;
```

- `CalibrationSigmas::default()` is a cheap IMU that nobody has calibrated. `ImuErrors::filter_noise()` has those of an IMU of the
  [catalogue](../simulator.md#sensors-that-can-be-bought) or of a grade.
- `NavState::imu_calibration` says what the filter has learned.
- `NavState37` also has the biases of a [barometer and a magnetometer](barometer-magnetometer.md), and `NavState39` the
  [wind](airspeed.md) as well.

In the config of a [replay](../tool/replay.md) or of [many runs](../tool/simulate.md), it is one key. The sizes are those that are usual for `imu`:

```toml
[[estimator]]
kind = "ekf"
imu = "industrial"
imu_calibration = true
```

## Example

[`simulate-calibration.toml`](https://github.com/jbrodovsky/strapdown-rs/blob/v2/examples/simulate-calibration.toml) has the runs with
the industrial IMU:

```toml
--8<-- "examples/simulate-calibration.toml"
```

## Next

- [Alignment at rest](alignment.md): how all of this starts.
