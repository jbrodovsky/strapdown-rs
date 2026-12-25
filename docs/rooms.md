# Rooms and a lidar

A robot that makes a map or avoids things needs something to see. `strapdown-world` has rooms, seen from above, and a 2D
lidar that looks at their walls.

```rust
--8<-- "crates/strapdown-examples/examples/rooms.rs:scene"
```

Three floor plans come with it:

| Plan | What it is good for |
|---|---|
| `FloorPlan::office()` | six rooms with furniture along a corridor, 16 by 11 m |
| `FloorPlan::corridor()` | 40 m with smooth walls. In the middle, nothing that the lidar sees tells how far the robot has come |
| `FloorPlan::ring()` | a corridor of 44 m that ends where it begins |

`FloorPlan::load` reads your own, from one of two kinds of file:

- **A TOML file with the corners of the walls**, in metres north and east of a point of your choice:

    ```toml
    --8<-- "crates/strapdown-world/plans/corridor.toml"
    ```

- **A map that ROS tools saved**, which is a YAML file with a PGM image beside it. Its y axis becomes north. The taken cells
  are walls, and the unknown ones aren't.

## The lidar

```rust
--8<-- "crates/strapdown-examples/examples/rooms.rs:lidar"
```

`LidarConfig::small()` is the kind that small robots have: 360 beams ten times a second, up to 12 m. Its numbers are round
ones, and not those of one datasheet. You can change each: the noise, how many returns are missing, the smallest and the
largest range, where it sits on the robot, which way it turns, and how late a scan comes.

```rust
--8<-- "crates/strapdown-examples/examples/rooms.rs:loop"
```

Call `observe` after each step of the simulation. **Each beam goes out from where the robot is at that moment**, so the scan of
a robot that moves is smeared, as a real one is. A `LaserScan` has the time of each beam, which is what one needs to straighten
it.

`is_touched_by` says whether the outline of the robot touches a wall. It only tells: a simulated rover drives on through the
wall unless you stop it.

## Example

```bash
cargo run --release -p strapdown-examples --example rooms
```

![An office with the way of a robot through it, and two scans. The one at the start lies on the walls, and the one during a turn is turned away from them](figures/rooms.svg)

The points of each scan are drawn as if the robot had stood still during it. At the start it did, and they lie on the walls. Later
it turns at 1.5 rad/s, and the end of the scan is 9 degrees off.

**The same seed gives the same scans, bit for bit**, and one more wall changes only the beams that meet it.

## What is left out

- Height. A real lidar looks over a low box and under a table.
- Glass, mirrors, and walls that a beam only grazes. Instead, a set part of all returns is missing at random.
- Beams with a width. A real one that meets an edge gives a range between the two sides.
