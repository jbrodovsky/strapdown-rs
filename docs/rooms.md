# Rooms, and what a robot sees there

A robot that makes a map or avoids things needs something to see. `strapdown-world` has rooms, seen from above, and a 2D
lidar that looks at their walls. [Motion capture and tags](#motion-capture-and-tags) show it where it is.

```rust
--8<-- "crates/strapdown-examples/examples/rooms.rs:scene"
```

Three floor plans come with it:

| Plan | What it is good for |
|---|---|
| `FloorPlan::office()` | six rooms with furniture along a corridor, 16 by 11 m, with ten tags in the corridor |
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

## People

To avoid a wall is easy. To avoid somebody who walks into the way is what makes navigation hard. A scenario file says who
walks through a plan:

```toml
--8<-- "examples/busy-office.toml"
```

```rust
--8<-- "crates/strapdown-examples/examples/people.rs:scenario"
```

Everybody walks from one place to the next, and back at the end. Who has `gives_way` walks around the robot, the others and the
walls. Who hasn't walks straight on, and it is for the robot to get out of the way. **Call `step` in each step of the
simulation**, with where the robot is:

```rust
--8<-- "crates/strapdown-examples/examples/people.rs:step"
```

The lidar sees people as it sees walls, and they hide tags from a camera. `person_touched_by` says whom the robot touches. The same
seed gives the same run: each person walks at a pace that is typically a tenth above or below the stated one.

```bash
cargo run --release -p strapdown-examples --example people
```

![An office with a robot in the corridor, the ways of four people, and a scan that shows those who are near](figures/people.svg)

## Motion capture and tags

There is no GNSS in a room. Most labs have one of two other things, and each fails in its own way.

**Motion capture** is exact, frequent and a little late. It sees only its volume, and loses the robot whenever somebody stands
in the way. Then nothing comes, and no message says so:

```rust
--8<-- "crates/strapdown-examples/examples/without_gnss.rs:ceiling"
```

**A camera that looks at tags** knows where each tag hangs. `TagCamera` puts the four corners of a tag into a picture, adds noise to
them, and works out from the corners where the camera is, as a real detector does. So the fix gets worse with the distance and
with a steep angle, and a tag that is too far away, edge on or behind a wall isn't found:

```rust
--8<-- "crates/strapdown-examples/examples/without_gnss.rs:tags"
```

A plan can have tags too, in `tags` of its TOML file. Both give `Position` and `Heading` events for a `PlanarNavigator`.

**A flat tag has two possible orientations.** From far away, it looks the same whether its left or its right edge is the nearer
one, and now and then the wrong one is taken. The ambiguity, from 0 to 1, says how little the picture tells them apart. Many who use
tags drop those above 0.2, and so does `TagCameraConfig::small()`.

A robot that doesn't know where it is can begin with the first position and heading that it gets:

```rust
--8<-- "crates/strapdown-examples/examples/without_gnss.rs:start"
```

```bash
cargo run --release -p strapdown-examples --example without_gnss
```

The robot drives along the corridor of the office and back, by where it takes itself to be. It has wheel encoders and no IMU. With
tags, it first has to turn until it sees one:

```text
                  knows at ends at   fixes  rejected  error (cm)  worst (cm)
  motion capture    0.02 s    66 s    6818         0        23.4        61.8
      clear tags    2.56 s    69 s     806         6         1.8         6.2
        all tags    2.56 s    70 s    1092        58         8.5        61.0
```

![With motion capture the error is about a millimetre until the robot leaves the volume, and then grows to 60 cm. With tags it stays below 7 cm, but jumps by up to 60 cm if ambiguous ones are used](figures/without_gnss.svg)

- **Motion capture** covers only the western 9 m here. Beyond that, the encoders are all there is.
- **Clear tags** keep the robot within a few centimetres all along the corridor.
- **All tags**, however ambiguous, make it jump by half a metre. The navigator rejects some of the wrong ones, but believes
  five in a row.

This is one run of each, and simulated.

## What is left out

- Height. A real lidar looks over a low box and under a table.
- Glass, mirrors, and walls that a beam only grazes. Instead, a set part of all returns is missing at random.
- People as they are. Each is a disc for the lidar, and not two legs. They choose the next step and plan no way, so put each
  of their places where one can see it from the last.
- Pictures. Only the corners of the tags are simulated: there is no blur, and no tag is taken for another. The camera is level,
  and as high as the tags.
- Beams with a width. A real one that meets an edge gives a range between the two sides.
