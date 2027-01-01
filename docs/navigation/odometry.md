# Wheels and other odometry

Wheel encoders, a Doppler log that sees the sea floor or a camera that looks at the ground measure how fast the vehicle moves along its own axes:

$$
z_\text{forward} = \mathbf{e}_x \cdot C_b^{e\,\mathsf{T}} v + \text{noise}, \qquad
z_\text{right} = \mathbf{e}_y \cdot C_b^{e\,\mathsf{T}} v + \text{noise}.
$$

Such a speed has no direction on the map, so the heading of the filter decides where it leads. But the error of the position
then grows with the way, and no longer with the second and third power of the time.

**Wheels that can't slide sideways** give one speed more, without any sensor: the one to the right is zero, give or take what the
tyres slip.

## Example

```bash
cargo run --release -p strapdown-examples --example odometry
```

A vehicle has GNSS for a minute and then none for two. Its wheels are read five times a second:

```rust
--8<-- "crates/strapdown-examples/examples/odometry.rs:sample"
```

The error of the position over the ground as the RMS of 20 simulated drives, and in brackets what the filter states:

```text
off (stated), m                    after 30 s              60 s             120 s
IMU alone                         35.1 (31.9)     191.4 (166.7)   1100.2 (1003.5)
and the speed of the wheels         4.8 (4.4)       14.4 (12.5)       47.3 (39.2)
and no sliding sideways             4.0 (4.0)       12.4 (11.6)       40.8 (37.4)
```

![With the speed of the wheels, the error after two minutes without GNSS is about 45 m in place of 1100 m](../figures/odometry.svg)

The IMU is a small one that shakes, as in the other examples. The simulated wheels have noise and no other error.

## Wheels of another size

Real wheels have a scale error, too: with tyres that are 1 % smaller than stated, the vehicle is 10 m off after a kilometre, and the
filter doesn't expect that. A filter with one state more learns the error while there is GNSS:

```rust
--8<-- "crates/strapdown-examples/examples/odometer_scale.rs:filter"
```

```bash
cargo run --release -p strapdown-examples --example odometer_scale
```

The same drives again, with wheels that are off by 2 % (one standard deviation, another in each of the 20 drives). This is after the two
minutes without GNSS:

```text
after 120 s              off (m)  stated (m)  scale off by (%)
15 states                   71.5        42.4              1.52
and the wheels' scale       40.7        37.4              0.03
```

Without the state, the filter is farther off than it says. With it, a minute of GNSS is enough to find the scale, and the result is as
good as with exact wheels. The state holds for all odometry that the filter gets, so give it that of one sensor.

## A boat in a current

A paddle wheel or a Doppler log that looks at the water measures how the boat moves through the water, and the water moves, too. That is
what an [airspeed](airspeed.md) is to the wind, and the filter solves it in the same way: with two states for the current, along north
and east. While there is GNSS, the speed through the water shows the current, and after that the current turns it into a speed over
the ground.

```rust
--8<-- "crates/strapdown-examples/examples/water_current.rs:filter"
```

```bash
cargo run --release -p strapdown-examples --example water_current
```

A simulated boat goes north with 3 m/s, swinging to both sides. It has GNSS for two minutes and then none for five. The RMS of 20
runs, each with another current of about 0.5 m/s along north and along east:

```text
after 5 minutes     off (m)  stated (m)  current off by (m/s)
15 states             10363        9351                  0.60
and the current          42          57                  0.06
```

The filter takes the current for one that wanders about zero, `BlockNoise::water_current`: 0.5 m/s that last an hour. The simulated current
stays as it is, so the filter is a little less sure than it could be. Where the tide runs with 2 m/s, say so there and in
`BlockSigmas::water_current`.

The sample is a `SensorSample::WaterSpeed`. A filter without the states reports it as `Unused`, because a speed through the water that is
taken for one over the ground is wrong by the current. A sensor that only reads ahead shows the
current along the boat, and that across it once the boat has turned.

## In strapdown

Give the `Ins` a `SensorSample::Odometry`, or [in a room](room.md) the `LocalNavigator`. It needs no setting, and no states of its own but for the scale. Each speed that isn't `None` is fused by
itself, with a gate and a report of its own, so a wheel that spins is rejected while the other speed still counts.

- **The speeds are over the ground**, and those of the point that the state describes, which is usually the IMU. A wheel that is
  a metre to the side of it is faster or slower in a turn. For two wheels, `DifferentialDrive` takes the mean.
- **The noise is taken for new in each sample.** With a hundred samples a second of an encoder whose errors last, state a larger
  deviation.
- **The turn rate isn't used**: the gyroscope already measures it. A sample with a turn rate alone is reported as `Unused`.
- **Not in the air**, unless the sensor measures against the ground. A sensor that measures through the water has [a sample of its
  own](#a-boat-in-a-current).

For a robot on a flat floor there is [a navigator of its own](flat-ground.md) that does without GNSS and uses the turn rate as well.

## Next

- [Scale errors and misalignment](imu-calibration.md): the errors of the IMU that show when the vehicle turns.
