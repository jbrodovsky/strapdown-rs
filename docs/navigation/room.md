# In a room, in three dimensions

An `Ins` works out gravity and the turning of the Earth from where it is. A quadrotor in a hall has motion capture, or a lidar and a
map, and nobody knows its latitude. `LocalNavigator` is for that: it takes the IMU as an `Ins` does, but on a plane that is
[nowhere on the Earth](../concepts/frames-and-units.md#nowhere-on-the-earth). North is where you want it, and down is where
things fall.

It estimates the position, the velocity, the attitude, and the biases of the accelerometers, the gyroscopes and a barometer.

## What it goes by

| It measures | For example | Event |
|---|---|---|
| position | motion capture, tags of known place, a lidar with a map | `Position` |
| heading | the same | `Heading` |
| velocity along the axes of the room | motion capture | `Velocity` |
| speed forward and to the right | visual odometry, a camera that looks at the floor | `Odometry` |
| distance to the floor | a range finder that looks down | `Range` |
| changes of the height | a barometer | `Baro` |

It needs the IMU, something that shows the position, and something that shows the height. In a hover, only headings show the
heading.

- **A GNSS fix is refused**, because nobody has said where the room is. A magnetometer and an airspeed sensor are
  reported as `Unused`.
- **[Odometry](odometry.md) carries it on without a position.** The error then grows with the way and the turns instead of with the
  time. Its turn rate isn't used, as the gyroscope measures that already.
- **The first reading of a barometer sets its zero.** The pressure doesn't tell how high the floor is, so only changes count.
  No gate judges that reading, so let the barometer settle first.
- **The floor is level.** Its height is `LocalConfig::floor`, and `None` leaves the range finder unused. Above a table, the gate
  rejects the range.

## How to use it

It starts from a `StartState`, whose numbers are along the axes of the room:

```rust
--8<-- "crates/strapdown-examples/examples/room.rs:navigator"
```

It is an `Estimator`, so whatever takes a `NavSolution` takes its solution too:

```rust
--8<-- "crates/strapdown-examples/examples/room.rs:loop"
```

Here an x500 stands in a [simulated room](../simulator.md#nowhere-on-the-earth), and motion capture sees it for 20 seconds:

```bash
cargo run --release -p strapdown-examples --example room
```

```text
 1 s:   1.5 mm off, and states   1.2 mm
20 s:   1.7 mm off, and states   1.1 mm
21 s:  21.4 mm off, and states  17.0 mm
22 s:  68.1 mm off, and states  54.3 mm
25 s: 401.6 mm off, and states 345.7 mm
```

Once the cameras lose it, the error grows, and so does what the navigator states. This is one run with a cheap IMU.

## A position without a height

A lidar that scans level finds where on the map it is, and not how high. **Give such a fix an infinite standard deviation along
down:** `[0.03, 0.03, f64::INFINITY]`. `PositionFix::has_height` then says no. The fix is judged and reported as two numbers, and a
[`NavHealth`](index.md#can-the-solution-be-trusted) doesn't take it for a height. The range finder or the barometer has to hold that.

## Late and wrong fixes

A camera or a lidar needs time to find the vehicle. Stamp the fix with when it was measured. **For one that is up to half a second
late, the navigator goes back**, fuses it where it belongs, and repeats all that came after it. The result is nearly
that of a fix on time, also across a gap in the IMU data. An older one is reported as `Unused`.

This takes memory and time. A navigator has 103 kB, so mind the stack of a microcontroller. The later a fix, the more there is to
repeat: on a desktop computer, one that was 60 ms late took 15 µs more than one on time, and one that was 500 ms late 80 µs. There is room for
256 measurements and 256 steps of the filter, so with more than 450 a second of both together it remembers less than half a second.

Every measurement passes a [gate](gates.md). A position that says that it `is_reference`, and every heading, has a way back when
it was rejected five times in a row. All others are only rejected. So say `is_reference` of the source that you trust most.

## How it was checked

A simulated x500 flew circles of 1 m on what this navigator said, for 40 s, 60 times with each set of sensors and with other errors each
time. The errors are the root of their mean square, from 5 s after the start:

| | Along the floor | Height | Heading |
|---|---|---|---|
| motion capture, 100 a second, good to 2 mm and 0.6° | 1.1 mm | 0.6 mm | 0.07° |
| the same, 60 ms late | 1.3 mm | 0.8 mm | 0.07° |
| lidar without a height, 10 a second, good to 3 cm and 40 ms late, with a range finder and a barometer | 22 mm | 2.7 mm | 0.13° |

After 5 s without fixes, it was off by 0.33 m with motion capture before, and by 0.52 m with the lidar. In all of these flights, the
errors were as large as the navigator stated. They also were in simulated flights with fixes that were 200, 400 and 500 ms late, and no more than
stated after a gap of 200 ms that hid how the vehicle slowed down. The filter was told the noise of the simulated sensors exactly. With real ones, nobody can.

## What to look out for

- **The Earth still turns and pulls.** The navigator takes gravity for 9.80665 m/s² and the room for still. Both are a little
  wrong, by up to 0.03 m/s² and 0.004°/s, and end up in the biases. So let the start allow for biases of that size.
- **With an IMU that is good enough to feel the Earth turn, use an `Ins`.** It needs a latitude.
- **Without fixes, the position drifts** by decimetres in five seconds, and faster and faster after that.
