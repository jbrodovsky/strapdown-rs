# Flight

An autopilot turns "fly along this line" into settings for motors and surfaces, several times a second. strapdown does
it in steps, each with a part of its own:

```text
leg --path law--> setpoint --vehicle--> attitude and thrust --attitude law--> torque --vehicle--> actuators
        ^                       ^                                 ^
        '---------------- the navigation's solution --------------'
```

| Step | Part | Page |
|---|---|---|
| Where to go: a course, a speed and a height | `PathFollower` with a `CourseLaw` | [Path following](paths.md) |
| How to lean for that, and with how much thrust | `Vehicle` | [Multirotor](multirotor.md), [Fixed-wing](fixed-wing.md) |
| Which torque turns it there | `AttitudeLaw` | below |
| Which actuators give that torque | `Vehicle` | [Multirotor](multirotor.md), [Fixed-wing](fixed-wing.md) |
| Which leg comes next, and what to do when something fails | `Commander` | [Missions and failsafes](missions.md) |

Two attitude laws are there. `AttitudeController`, from `regulate`, works on the rotation itself and knows the inertia.
`PidAttitude` has a PID for each axis, and cancels a steady torque over time. Both turn the shortest way. If the actuators
can't give the whole torque, the law hears about it, so that its integral doesn't run on.

## Example

```bash
cargo run --release -p strapdown-examples --example autopilot
```

An autopilot for the simulated x500, a quadrotor of 2 kg, from its parts:

```rust
--8<-- "crates/strapdown-examples/examples/autopilot.rs:parts"
```

The program gives it a line and then an orbit, in a wind of 5 m/s:

```rust
--8<-- "crates/strapdown-examples/examples/autopilot.rs:loop"
```

```text
20.6 s: at the end of the line, 100.4 m north, -0.1 m east, 160.5 m high
58.3 s: at the end of the orbit, 100.3 m north, -0.0 m east, 159.5 m high
```

![A line to the north and a circle to the right. The flown track stays within about a metre of both.](../figures/autopilot.svg)

The autopilot never sees the true state. It flies on what its own `Ins` makes of simulated sensors with noise.

!!! warning "Call `step` from a clock"
    Not only when an IMU sample comes. If the IMU falls silent and nothing calls `step`, nobody notices, and an x500 turns
    over within a tenth of a second.

## Settings

A part needs settings that fit the vehicle, and they depend on each other: the attitude has to be faster than the
position. The modules `x500` and `aerosonde` have settings of every part that were flown together.

## Next

- [Path following](paths.md).
- [Fly](../tool/fly.md) does the same from a config file, without a program.
