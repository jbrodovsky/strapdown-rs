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

**The numbers beside the diagonal are more than axes that aren't at right angles.** Three of the six of each sensor say how the whole sensor is
turned in the vehicle. If both are turned by the same angle, that looks just like another attitude, and no fix can tell the two apart. The filter
then keeps to what it was told at the start: that these numbers are around zero, and by how much.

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

    A filter without these states knows its attitude just as well if it is told ten times the noise, with `imu_noise_scale = 10.0`. Its NEES
    is 1.5 then. But a filter that trusts its IMU less also learns less about it: with the industrial IMU, it was off by 47 m
    after the same outage, and not by 22 m.

## What it costs

A prediction with 33 states takes about nine times as long as one with 15: 15 µs instead of 1.7 µs, measured with an EKF in `f64` on a
desktop computer, where it matters little. The filter needs 9 kB instead of 2 kB. **On a microcontroller, measure it first.**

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

## Only a part of it

Eighteen states are a lot for a filter on a microcontroller, and a flight doesn't show them all. A state can have the calibration in
parts: the scale errors (three states) and the misalignment (six), of the accelerometer and of the gyroscope, each on its own.
They are four [blocks](index.md#which-state-to-choose) of a state that lists its blocks:

```rust
use strapdown::{NavState, blocks};

/// Both biases of the IMU, and the scale errors of the gyroscope: 9 + 3 + 3 + 3 states.
type State = NavState<f64, 3, 18, { blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::GYRO_SCALE }>;
```

`NavState::imu_calibration` then has zeros for the parts that are no states, and `CalibrationSigmas` is used for those that are. In a
simulated flight that turns about all three axes, a gyroscope with scale errors of 1.0 %, -0.8 % and 1.2 % and no other error,
such a filter finds 0.98 %, -0.81 % and 1.19 % in two minutes. The configs of the tool know the whole calibration only.

## Example

[`simulate-calibration.toml`](https://github.com/jbrodovsky/strapdown-rs/blob/main/examples/simulate-calibration.toml) has the runs with
the industrial IMU:

```toml
--8<-- "examples/simulate-calibration.toml"
```

## Next

- [Alignment at rest](alignment.md): how all of this starts.
