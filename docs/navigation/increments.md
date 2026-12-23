# IMU increments

## Theory

An IMU sums up what it measures over a sample: the angle $a = \int \omega\,dt$ and the change of the velocity
$v = \int f\,dt$. If the vehicle turns meanwhile, these sums aren't quite what happened, because the axes along which the
force was measured have moved. The velocity along the axes at the *start* of the sample is

$$
\Delta v = v + \tfrac{1}{2}\, a \times v + \tfrac{1}{6}\, a \times (a \times v).
$$

This takes the turn and the force as steady during the sample. In vibration and in quick rolls they aren't, and two
errors remain that always go the same way:

- **Coning**: an axis that moves around a cone turns the vehicle, although no gyroscope sees a steady rate.
- **Sculling**: a rocking motion in step with a force looks like a steady push.

The sample before shows how both change. With the intervals $h_p$ and $h$ of the last sample and this one,

$$
\begin{aligned}
\Delta\theta &= a + w\,(a_p \times a), \\
\Delta v &\mathrel{+}= w\,(a_p \times v + v_p \times a),
\end{aligned}
\qquad
w = \frac{h^2}{6\,h_p\,(h + h_p)} .
$$

For samples of equal length, $w = 1/12$.

## In strapdown

`Motion::corrected(previous, current)` does all of it. Without a sample before, or after a gap, it does the first part
alone. An `Ins` calls it for you.

## Example

```bash
cargo run --release -p strapdown-examples --example increments
```

A perfect IMU at 100 Hz flies along a weave with quick rolls. Its samples are made into a motion in three ways, and
nothing else is wrong:

```rust
--8<-- "crates/strapdown-examples/examples/increments.rs:corrections"
```

```text
                                off after 60 s (m)
raw increments                              6.1704
rotation within the sample                  0.0266
coning and sculling too                     0.0002
```

![The raw increments are 6 m off after a minute. The other two lie on zero.](../figures/increments.svg)

So the first correction matters on every vehicle that turns. The second is small here. It matters for good sensors, for
long samples and in strong vibration.

## Next

- [Mechanization](mechanization.md): what is done with the corrected motion.
