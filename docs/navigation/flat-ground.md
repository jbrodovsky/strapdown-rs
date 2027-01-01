# Flat ground, with any sensor of motion

A robot in a room has no GNSS, and may have no IMU. It has *something* that shows how it moves: wheel encoders, visual
odometry, an IMU, motion capture, or some of them. `PlanarNavigator` finds out from that where the robot is, whatever it is.

For a vehicle that flies in a room, there is a [navigator in three dimensions](room.md). It needs an IMU.

## No sensor is special

An `Ins` is built around an IMU, which carries the state on. A `PlanarNavigator` carries it on by itself, because a vehicle
goes on moving about as it did. **Every sensor only corrects that**, each with what it measures:

| It measures | For example | Event |
|---|---|---|
| speed ahead, speed sideways or turn rate, or some of them | wheel encoders, visual odometry, a Doppler log | `Odometry` |
| turn rate and acceleration | an IMU | `Imu` |
| position | motion capture, a tag of known place, GNSS | `Position`, `Gnss` |
| heading | motion capture, a tag of known place | `Heading` |
| the magnetic field | a [magnetometer](#a-magnetometer-for-the-heading) | `Mag` |
| velocity over the ground | GNSS, radar | `Velocity`, `Gnss` |

You need one of the first two rows, or positions and headings that both come often, as from motion capture. All else is up to
you. Each sensor has its own pace, and if one of several fails, the others go on.

## How to use it

```rust
--8<-- "crates/strapdown-examples/examples/flat_ground.rs:navigator"
```

The plane is the floor, with the origin where you want it. This one is at a place on the Earth, which GNSS needs. A robot that
does without GNSS needs no such place: `TangentPlane::local()` is [a plane that is nowhere on the
Earth](../concepts/frames-and-units.md#nowhere-on-the-earth).

`PlanarConfig::new` is for a small robot indoors. For a car, change `acceleration` and `turn_rate_change`.

```rust
--8<-- "crates/strapdown-examples/examples/flat_ground.rs:loop"
```

`PlanarNavigator` is an `Estimator`, as an `Ins` is, so whatever takes a `NavSolution` takes its solution too.

A robot with two driven wheels has a `DifferentialDrive`. It makes an `OdometrySample` from the speeds of the wheels, and the
speeds of the wheels from a speed and a turn rate. If its encoders count ticks, `WheelEncoders` makes the sample from those, and
finds out how unsure it is. For anything else, fill in the `OdometrySample` yourself, and leave what
your sensor doesn't measure as `None`.

## Theory

The state has fifteen numbers: the position $p$ on the plane, the heading $\psi$, the velocity $u$ ahead and to the right, the
turn rate $r$, how fast $u$ changes, $a$, the biases of a gyroscope and two accelerometers, those of a magnetometer ahead and to the right,
and the lasting error of a GNSS receiver to the north and to the east. With $R(\psi)$ from the axes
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

One robot drives the same 36 m six times, each time with other sensors. The wheels are off by about 0.5% in size and distance, and
nobody has measured the biases of the IMU. Of the visual odometry, only the result is simulated: speeds and a turn rate with
noise, 20 times a second. No images are involved.

```text
Error of the position in centimetres:
time (s)       wheels  visual odo.   wheels+IMU  wheels+tags    IMU+mocap        mocap
      20          7.6          1.8          1.8          3.6          0.1          0.3
      40         16.1          7.1          3.6          2.4          0.1          0.1
      60         22.5          7.9          5.9          2.7          0.1          0.2
      80         22.1         13.0          4.0          4.6          0.2          0.3
     100         20.6         13.1          0.9          1.4          0.2          0.3
     120         23.0         17.2          1.1          2.8          0.1          0.3
```

![With wheels or visual odometry alone, the error grows to about 20 cm. With tags or motion capture it stays bounded](../figures/flat_ground.svg)

This is one run, and simulated. The simulated wheels don't slip but for that 0.5%, so expect more drift from real ones, as [below](#wheels-that-slip). Over 60 runs of
each set, the errors fit the uncertainty that the navigator states, or are smaller.

## How it was checked

```bash
cargo run --release -p strapdown-examples --example flat_ground_checks
```

This drives 60 simulated robots for a minute, each with other errors and other commands. The errors below are the root of
their mean square.

**Does it know how wrong it is?** Over all runs together, about, and it is rather too careful. With tags, the true error is
larger than the stated one at 2 of 601 moments, by 1%, and with the other two sets at none. In a single run, it can be larger at
any time. With wheels alone, the navigator states three times too much, mostly because the default `turn_rate_change` of 3 rad/s
allows for a robot that turns more abruptly than this one. The last row has 0.5 rad/s instead:

```text
Error of the position after 60 s, true and stated, in centimetres:
                  wheels   27.71   84.46
         wheels and tags    2.35    2.82
  IMU and motion capture    0.18    0.29
  wheels, turning calmly   27.67   40.46
```

![In each of three panels, the true error stays below the stated one but for two moments with tags](../figures/flat_ground_uncertainty.svg)

**Does it matter when a fix was measured?** The robot moves on while a fix is on its way. Here, a fix is a position and a
heading. If both are taken for new, motion capture that is 30 ms late makes the error five times as large:

```text
Error of the position after 60 s in centimetres, by the time that a fix has:
           tags, 200 ms late: measured  2.35, arrived  5.22
  motion capture, 30 ms late: measured  0.17, arrived  0.89
```

![Fixes that are taken for new make the error two to five times as large](../figures/flat_ground_late.svg)

**Does it find itself again?** After 20 s, somebody carries the robot 2 m away, and its wheels don't notice. The navigator first
rejects the fixes and then believes them. That takes five fixes:

```text
Carried 2 m away, wheels and tags: within 10 cm again after 4.2 s
Carried 2 m away, wheels and motion capture: within 10 cm again after 0.2 s
```

![The error jumps to 2 m and then falls back at once](../figures/flat_ground_carried.svg)

**How often do poses have to come?** With motion capture and nothing else, the speed is only what the positions make of it. So
it gets worse the less often they come, and the less exact they are. These poses are 30 ms late, and the robot changes its
speed abruptly every two seconds:

```text
Error of the speed in cm/s with poses alone, by the time between them:
                          ms     10     20     50    100    200
    good to 2 mm and 0.5 deg    3.3    3.9    4.6    6.2    7.8
      good to 3 cm and 2 deg    9.3   10.8   12.8   15.7   18.9
```

![The error of the speed grows with the time between poses, and is about three times as large with poses that are good to 3 cm](../figures/flat_ground_poses.svg)

## A magnetometer for the heading

Without fixes, the heading of a robot drifts, and that is what costs it its position. Outdoors, a magnetometer holds the
heading. Say what the Earth's field is at that place, which the World Magnetic Model knows:

```rust
let field = Vec3::north_east_down::<microtesla>(20.0, 2.0, 45.0);
let config = PlanarConfig {
    magnetometer: Some(PlanarMagnetometer::new(field)),
    ..PlanarConfig::new(plane)
};
```

The navigator estimates the bias of the magnetometer, too. It can tell the bias from the heading once the robot has turned. Over
60 simulated runs of a minute each, with wheels that are typically off by 0.5% and a magnetometer that is off by 1 uT, the
typical error at the end was:

| Sensors | position (cm) | heading (deg) |
|---|---|---|
| wheels | 28.9 | 2.58 |
| wheels and a magnetometer | 7.1 | 0.60 |

The test `a_magnetometer_holds_the_heading` in `strapdown-physics` runs this. These errors fit what the navigator states.

- **It is for the outdoors.** Steel in a building or under the road turns the field by any angle, and the simulation has none
  of that. The navigator rejects a sample that is far off, however often it comes, and believes one that is only a little off.
- **On a slope of 3 degrees, the heading can be off by 7.** The navigator takes the ground to be level, and the field mostly
  points down.
- **The start has to be right within about 60 degrees**, and `heading_sigma` has to say how far off it may be.

## A GNSS receiver whose error lasts

What the ionosphere and reflected signals do to a position stays about the same for minutes. A navigator that takes it for noise
averages fix after fix, believes its position to be good to centimetres, and follows the error of the receiver. So say how large
that error is and how long it lasts:

```rust
let config = PlanarConfig {
    gnss_error: Some(GaussMarkov {
        deviation: Length::new::<meter>(1.5),
        time_constant: Time::new::<second>(300.0),
    }),
    ..PlanarConfig::new(plane)
};
```

This is from 60 simulated runs of a minute with wheels and such a receiver. They start at a place that is known to 1 cm. The last
column is the mean of the squared error over its stated variance, which should be 1:

| The navigator | position (cm) | error against what is stated |
|---|---|---|
| isn't told of the lasting error | 120 | 62 |
| is told | 16 | 0.67 |

The test `a_receiver_with_a_lasting_error_is_as_wrong_as_the_navigator_says` in `strapdown-physics` runs this.

- **Fixes alone can't tell the error from the position.** The navigator then states about the deviation of the lasting error, however
  many fixes come. A tag, motion capture or a well-known start can, and the position is then as good as that.
- **The deviation has to be less than what the receiver states of a fix**, because a receiver states all of its error.

## Wheels that slip

A wheel that slips says that the robot moved. So the simulated `DifferentialRover` can have wheels that slip, and encoders that
count whole ticks. What the robot takes for its wheels and what they truly are can differ:

```rust
--8<-- "crates/strapdown-examples/examples/wheel_slip.rs:encoders"
```

`slip` and `turn` in the `EncoderConfig` are what the robot allows for. They become the uncertainty of each sample: the further
a wheel goes, and the more the robot turns, the less sure it is. A robot that turns on the spot goes nowhere, but its wheels do.

```bash
cargo run --release -p strapdown-examples --example wheel_slip
```

This drives 60 robots with encoders alone, with an IMU alone and with both. Each slips in its own way, and has wheels that are
typically off by 0.5% in their size and by 1% in their distance. They first stand still for five seconds. After a minute, the left
wheel comes onto a wet patch and slips by 30% for one second:

```text
Error over 60 runs, and what the navigator states for it:
               s      position (m)     heading (deg)
  encoders    30     0.25     0.40     6.28     9.45
  encoders    59     0.71     1.16     7.58    13.65
  encoders    89     2.40     2.21    29.59    16.93
       IMU    30     0.92     8.95    19.36    29.92
       IMU    59     2.92    13.14    37.91    57.99
       IMU    89     5.99    17.94    57.01    86.23
      both    30     0.02     0.16     0.32     3.17
      both    59     0.06     0.42     0.55     4.58
      both    89     0.19     0.77     1.62     5.87
```

![With encoders alone, one second on a wet patch turns the heading by 30 degrees. With an IMU too, it hardly shows](../figures/wheel_slip.svg)

- **Together they are ten times as good as either.** While the robot stands still, the encoders show the bias of the gyroscope.
  From then on, the gyroscope holds the heading and the encoders the distance.
- **The wet patch isn't in what the encoders state.** Nothing tells them of it. The gyroscope feels the turn, so with both the
  error stays well within what is stated.
- **With both, the navigator is too careful:** it states three to ten times the true error.
- **A robot that always turns the same way is further off than stated.** An error in the distance of the wheels then adds up, and
  the navigator takes it to average out.

## What to look out for

- **Without fixes, the position drifts**, whatever the sensors. An IMU alone loses it within seconds.
- **State the noise of odometry with the slip in it.** `WheelEncoders` does that. `position_drift` and `heading_drift` are for errors that don't average
  out, such as a wheel that is a little too small.
- **A fix may come up to half a second late.** It is compared with where the vehicle was then. An older one is reported as
  `Unused`.
- **Odometry and velocities may come as late.** They are compared with how fast the vehicle was then. So visual odometry
  that takes 40 ms beside an IMU is as good as without the delay. Only the readings of the IMU itself should be on time.
- **A source that is wrong for five fixes in a row is believed.** Somebody may have carried the robot away, and then its
  wheels are what is wrong. So decide which source goes first, and give the navigator only that one.
- **Poses alone show the motion only while they come often.** Positions and headings count once both have come for an eighth
  of a second without a gap of a quarter. A tag now and then doesn't count, nor do positions without headings.
- **The ground has to be level.** On a slope of one degree, an accelerometer is 0.17 m/s² off.
- **Call `advance` before you use the solution.** It moves the solution to the present, and fails once nothing has shown the
  motion for a quarter of a second, which `longest_silence` sets. A robot that doesn't know how fast it goes should stop.
