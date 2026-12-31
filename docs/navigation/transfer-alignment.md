# Alignment from a carrier

## Theory

A drone hangs under the wing of an aircraft, a glider lies on a ship, a robot stands on a truck. The carrier knows where it is, how fast it goes and
how it lies. The vehicle takes that over. This is a *transfer alignment*, and it has two steps:

1. **At once,** the vehicle lies as the carrier does, turned by how it is mounted. That is only as good as somebody measured the mount.
2. **On the way,** both feel the same movement. The IMU of the vehicle adds up a change of velocity, and the carrier says what it really was.
   If the vehicle sits crooked, the two point different ways, and the angle between them is the error of the mount. This is *velocity matching*.

Gravity shows within seconds how far the vehicle leans, as well as its accelerometer allows. **The heading takes a manoeuvre:** the carrier has to speed up,
brake or turn.

## In strapdown

Say how the vehicle sits, and how sure you are of it:

```rust
--8<-- "crates/strapdown-examples/examples/from_a_carrier.rs:alignment"
```

`attitude` turns the axes of the vehicle into those of the carrier. `position` is where the vehicle sits, seen from the point that the carrier's navigation
describes. `flutter` is for a wing that swings.

The alignment then gets the events of the vehicle's own IMU, and once a second or more often the `NavSolution` of the carrier:

```rust
--8<-- "crates/strapdown-examples/examples/from_a_carrier.rs:start"
```

- **The first solution is enough for a start.** So it can be let go at any time, and the start says how good it is.
- A solution may come up to 0.64 s late, but its time has to be on the clock of the vehicle.
- If the vehicle doesn't sit as the mount says, there is no start: "a velocity from the carrier is 0.3 m/s off what the IMU and
  the others say".
- The start's position and velocity are no better than those of the carrier.

A carrier that doesn't run strapdown works too: fill in a `NavSolution`. Its biases don't matter.

## Example

```bash
cargo run --release -p strapdown-examples --example from_a_carrier
```

An aircraft with a tactical IMU slaloms at 50 m/s. 40 vehicles with a small IMU sit 2° crooked about each axis, on average:

```text
heading of 40 vehicles on an aircraft (RMS, in degrees):
switched on for     off  stated
            1 s    2.00    2.01
            5 s    1.62    1.73
           10 s    1.28    1.24
           20 s    0.85    0.78
           40 s    0.64    0.71
```

![The heading of the start gets better from 2 degrees at first to about 0.6 after 40 s, and what it states goes along with it](../figures/from_a_carrier.svg)

## What it can't see

- **What the carrier has wrong.** The vehicle takes over a wrong position, too.
- **A mount that is off about the vertical** stays hidden as long as the carrier goes straight on at a steady speed.
- **Scale errors of a cheap IMU** show against a carrier that is so exact. Then state some `flutter`, even for a stiff mount.

## Next

- [A start without a heading](unknown-heading.md): what to do with a heading that nobody knows.
