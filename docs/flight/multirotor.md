# Multirotor

## Theory

A multirotor can push only along its own up axis, so it moves by tilting.

1. **Position error to force.** Which force brings it to its point, carries its weight and holds against the wind?
2. **Force to attitude.** The up axis goes along the force, and the nose along the wanted heading. The thrust is the part
   of the force along the up axis.
3. **Attitude to torque.** That is the attitude law.
4. **Torque to motors.** Each rotor gives thrust $k\,w^2$ at its speed $w$. The two on one side tilt the vehicle, and the drag
   of the two that turn the same way turns it. Four equations give the four speeds.

If the motors can't give all that is asked for, something has to give. The heading is given up first, because a multirotor flies well with its nose in
any direction, but not upside down.

## In strapdown

`Multirotor` is the `Vehicle`. Its command is a `TrajectoryPoint`: a position, a velocity, an acceleration and a
heading. `MultirotorProperties` is what the vehicle is, and `MultirotorResponse` how fast it should react:

```rust
let vehicle = Multirotor::new(&x500::properties(), &x500::response())?;
```

The control of the position and the attitude is from [regulate](https://jbrodovsky.github.io/regulate/), and so is the
weighted least squares that share the torque out among the motors. The vehicle learns the force of a steady wind.

It has four rotors in an X, numbered as in PX4: front right, back left, front left, back right.

### Landing

It sinks quickly while the ground is far away and slowly near it, by the range finder or the navigation, whichever says
that the ground is closer. When it stops sinking, it carries only a fifth of its weight. In the air it would now fall. If
it stays where it is for half a second, it stands on the ground, and the motors go to idle.

## Example

```bash
cargo run --release -p strapdown-cli -- fly examples/multirotor.toml
```

An x500 flies three lines and an orbit in gusts:

```text
leg  until (s)  off the leg, RMS (m)  largest (m)  off its height, RMS (m)  largest (m)
1         30.4                  0.48         1.26                     0.57         1.69
2         51.2                  0.87         3.33                     0.37         0.77
3         98.6                  0.44         1.17                     0.45         1.00
4        127.1                  0.60         2.28                     0.27         0.70
```

![The track of the four legs from above, with the fixes scattered around it](../figures/fly_multirotor.svg)

The navigation itself is off by 0.8 m RMS in this flight, height included, so the control can't be much better than that. The largest
distances are at the corners, where it has to brake.

## Next

- [Fixed-wing](fixed-wing.md).
- [Missions and failsafes](missions.md).
