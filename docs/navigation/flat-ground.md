# Flat ground, with any sensor of motion

A robot in a room has no GNSS, and may have no IMU. It has *something* that shows how it moves: wheel encoders, a camera, an
IMU, or two of them. `PlanarNavigator` finds out from that where the robot is, whatever it is.

## No sensor is special

An `Ins` is built around an IMU, which carries the state on. A `PlanarNavigator` carries it on by itself, because a vehicle
goes on moving about as it did. **Every sensor only corrects that**, each with what it measures:

| It measures | For example | Event |
|---|---|---|
| speed ahead, speed sideways or turn rate, or some of them | wheel encoders, visual odometry, a Doppler log | `Odometry` |
| turn rate and acceleration | an IMU | `Imu` |
| position | motion capture, a tag of known place, GNSS | `Position`, `Gnss` |
| heading | motion capture, a tag of known place | `Heading` |
| velocity over the ground | GNSS, radar | `Velocity`, `Gnss` |

You need one of the first two rows. All else is up to you. Each sensor has its own pace, and if one of several fails, the
others go on.

## How to use it

```rust
--8<-- "crates/strapdown-examples/examples/flat_ground.rs:navigator"
```

The plane is the floor, with the origin where you want it. Without GNSS, any place on the Earth will do. `PlanarConfig::new`
is for a small robot indoors. For a car, change `acceleration` and `turn_rate_change`.

```rust
--8<-- "crates/strapdown-examples/examples/flat_ground.rs:loop"
```

`PlanarNavigator` is an `Estimator`, as an `Ins` is, so whatever takes a `NavSolution` takes its solution too.

A robot with two driven wheels has a `DifferentialDrive`. It makes an `OdometrySample` from the speeds of the wheels, and the
speeds of the wheels from a speed and a turn rate. For anything else, fill in the `OdometrySample` yourself, and leave what
your sensor doesn't measure as `None`.

## Theory

The state has eleven numbers: the position $p$ on the plane, the heading $\psi$, the velocity $u$ ahead and to the right, the
turn rate $r$, how fast $u$ changes, $a$, and the biases of a gyroscope and two accelerometers. With $R(\psi)$ from the axes
of the vehicle to north and east:

$$
\dot{p} = R(\psi)\,u, \qquad \dot{\psi} = r, \qquad \dot{u} = a, \qquad
\dot{a} = -a/\tau + w_a, \qquad \dot{r} = w_r .
$$

Nobody knows what the robot will do next, so $w_a$ and $w_r$ are white noise. `acceleration`, `acceleration_time` and
`turn_rate_change` say how strong. An EKF does the rest. Accelerometers feel the turn too, $f = a + r \times u$, and so an IMU
shows a little of the speed in a curve.

## Example

```bash
cargo run --release -p strapdown-examples --example flat_ground
```

One robot drives the same 36 m five times, each time with other sensors. The wheels are off by about 0.5% in size and distance, and
nobody has measured the biases of the IMU:

```text
Error of the position in centimetres:
time (s)       wheels       camera   wheels+IMU  wheels+tags    IMU+mocap
      20          7.6          1.8          1.8          3.6          0.1
      40         16.1          7.1          3.6          2.4          0.1
      60         22.5          7.9          5.9          2.7          0.1
      80         22.1         13.0          4.0          4.6          0.2
     100         20.6         13.1          0.9          1.4          0.2
     120         23.0         17.2          1.1          2.8          0.1
```

![With wheels or a camera alone, the error grows to about 20 cm. With tags or motion capture it stays bounded](../figures/flat_ground.svg)

This is one run, and simulated. The simulated wheels don't slip but for that 0.5%, so expect more drift from real ones. Over 60 runs of
each set, the errors fit the uncertainty that the navigator states, or are smaller.

## What to look out for

- **Without fixes, the position drifts**, whatever the sensors. An IMU alone loses it within seconds.
- **State the noise of odometry with the slip in it.** `position_drift` and `heading_drift` are for errors that don't average
  out, such as a wheel that is a little too small.
- **A fix may come up to half a second late.** It is compared with where the vehicle was then. An older one is reported as
  `Unused`.
- **A source that is wrong for five fixes in a row is believed.** Somebody may have carried the robot away, and then its
  wheels are what is wrong. So decide which source goes first, and give the navigator only that one.
- **The ground has to be level.** On a slope of one degree, an accelerometer is 0.17 m/s² off.
- **Call `advance` before you use the solution.** It moves the solution to the present, and fails once nothing has shown the
  motion for a quarter of a second. A robot that doesn't know how fast it goes should stop.
