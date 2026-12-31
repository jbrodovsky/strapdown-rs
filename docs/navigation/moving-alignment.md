# Alignment on the way

## Theory

A boat at sea never stands still. A drone may be thrown, and a filter may have to start again in the air. None of them can wait for an
[alignment at rest](alignment.md).

They have something better: a movement that two sensors see. The IMU adds up how the velocity changes along the axes of the body. The
receiver shows the same change along north, east and down. **The attitude is the rotation that brings the two together**, and
there is a formula for it. So it needs no first guess, and it can't get lost.

Gravity is always in there, and shows the roll and the pitch. The heading takes a push along the ground: the vehicle has to speed
up, brake or turn. The harder it does, the better. With 0.1 m/s of noise in the velocities, a change of 5 m/s shows the heading to about 2°.

It doesn't matter which way the vehicle goes. It may drift, or fly sideways.

## In strapdown

A `MovingAlignment` gets the same events as an `Ins`:

```rust
--8<-- "crates/strapdown-examples/examples/start_moving.rs:alignment"
```

```rust
--8<-- "crates/strapdown-examples/examples/start_moving.rs:start"
```

The `StartState` has the attitude, the velocity, the position and the biases of the IMU, each with how uncertain it is. Until there is one, `start` says
why, such as "no heading: it is uncertain by 44 deg until the vehicle speeds up, brakes or turns more".

- It looks at the last 32 fixes that are at least a second apart, and needs 5 s of them.
- A fix may come up to 0.64 s late.
- The fixes need a velocity and a height. Another source than GNSS has to give a `PositionFix` and a `VelocityFix`.
- The heading is good to 10° or better. A larger limit isn't allowed, because the noise of a vehicle at rest can look like a heading
  that is known to 15°.

## At rest or on the way

If you don't know which, take a `SelfAlignment`. It is an `Alignment` and a `MovingAlignment` in one, with the settings of the first:

```rust
let alignment: SelfAlignment = SelfAlignment::new(ins, AlignmentConfig::new(&ins.noise, biases))?;
```

At rest, it finds the heading from the magnetometer, from another source or from [the rotation of the Earth](alignment.md#from-the-rotation-of-the-earth).
If none of them shows it, the vehicle just sets off, and has its start a few seconds later.

## Example

```bash
cargo run --release -p strapdown-examples --example start_moving
```

40 simulated vehicles slalom at 10 m/s, with a push of at most 1 m/s² to the side. They are told nothing but how large the biases of
their IMU can be. Each starts a filter as soon as it can:

```text
40 vehicles on the way, all with a start after 8 s
heading (RMS, in degrees):   off  stated
  start after  8 s          5.01    5.81
  start after 15 s          2.11    1.86
  start after 40 s          1.40    1.26
  filter after 2 minutes    0.83
largest error of the position from 30 s on: 2.0 m
```

![The heading of the start gets better from 5 degrees after 8 s to about 1 after 40 s, and what it states goes along with
it](../figures/start_moving.svg)

## What it can't see

- **An error of the receiver that lasts** for seconds makes the velocity of the start worse than it says, by about half in
  simulation. The attitude hardly suffers.
- **Scale errors of a cheap IMU** in hard turns look like a bias of the gyroscope. That bias then is further off than the start says.
- **One wrong velocity** holds the start back until it is 31 s old.

## Next

- [Alignment from a carrier](transfer-alignment.md): for a vehicle that another one takes along.
- [A start without a heading](unknown-heading.md): a search that gives a solution from the first moment on.
