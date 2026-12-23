# Mechanization

## Theory

Mechanization is the step from one state to the next. In the frame of the Earth, with the interval $h$:

1. **Attitude.** The body turns by $\Delta\theta$, and the Earth turns underneath it:
   $q_+ = \operatorname{Exp}(-\omega_{ie} h)\; q\; \operatorname{Exp}(\Delta\theta)$.
2. **Velocity.** The measured change is turned into the frame of the Earth. Gravity is added, and the Coriolis
   acceleration, which comes from working in a frame that turns:
   $v_+ = v + C\,\Delta v + \left(g(r) - 2\,\omega_{ie} \times v\right) h$.
3. **Position.** It moves with the mean of the old and the new velocity:
   $r_+ = r + \tfrac{1}{2}(v + v_+)\,h$.

Gravity is that of the WGS84 ellipsoid with its flattening ($J_2$), and has the pull of the turning Earth in it (Groves,
eq. 2.142).

### How errors grow

A small error in an IMU becomes a large one in position, because it is summed up twice. For a vehicle that moves little,
after the time $t$:

| Error | In the position |
|---|---|
| an accelerometer bias $b$ | $\tfrac{1}{2}\, b\, t^2$ |
| a tilt $\theta$ at the start, which takes a part of gravity for motion | $\tfrac{1}{2}\, g\, \theta\, t^2$ |
| a gyroscope bias $\beta$, which tilts it more and more | $\tfrac{1}{6}\, g\, \beta\, t^3$ |

The last one is why good gyroscopes matter most. All three hold for some minutes. After that, gravity itself begins to
bound the error along the ground.

## In strapdown

`mechanize(&state, &motion)` is the whole step, and a plain function. Gravity and the Coriolis acceleration are taken in
the middle of the interval. In a simulated manoeuvre of 10 minutes, that and the
[corrections of the increments](increments.md) cut the largest position error from 4.4 m to 0.11 m.

It removes the biases that the state holds from the motion first. The filter finds those biases.

## Example

```bash
cargo run --release -p strapdown-examples --example coasting
```

A vehicle stands still. Its INS has no fixes, and one thing wrong with it at a time:

```rust
--8<-- "crates/strapdown-examples/examples/coasting.rs:coast"
```

```text
                                  off after 60 s (m)    expected (m)
accelerometer bias, 0.03 m/s²                   54.0            54.0
tilt at the start, 0.1°                         30.8            30.8
gyroscope bias, 100°/h                         171.1           171.1
```

![Three curves that bend upwards. The one of the gyroscope bias is the steepest.](../figures/coasting.svg)

The three errors are of usual size for a small, cheap IMU that nobody has calibrated.

## Next

- [The error state and the filter](filter.md): how these errors are found and removed.
