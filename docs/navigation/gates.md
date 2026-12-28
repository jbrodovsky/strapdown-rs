# Gates and wrong fixes

## Theory

A fix between tall buildings can be 40 m off, while the receiver says 1.5 m. A filter that believes it is pulled away. But
the filter knows how far off a fix may be: the covariance of the difference $y$ between the fix and what it expected is
$S = H P H^\top + R$. The normalised innovation squared,

$$
\mathrm{NIS} = y^\top S^{-1} y ,
$$

follows a $\chi^2$ distribution if both the filter and the receiver are right. A gate rejects a measurement whose NIS is
larger than chance allows. For three axes and a probability of 0.999, the limit is 16.3.

**The filter can also be the one that is wrong.** Then a gate would keep out the only sensor that can help. So there must
be a way back.

## In strapdown

`InsConfig::new` has a gate, with these settings in `GateConfig`:

| Setting | Default | What it does |
|---|---|---|
| `probability` | 0.999 | how many good measurements get in |
| `inflation` | 4 | each rejected fix multiplies the variance of what it measured, so the next one gets in more easily |
| `forced_after` | 5 | the fifth failure in a row is fused all the same |

- Position and velocity have a gate each. If the position of a fix is rejected, its velocity is still tried.
- **In an `Ins`, only a reference has a way back.** That is GNSS, and a position from
  [another source](../extending/measurements.md) if it says that it is one. All else that is rejected is dropped: what a
  barometer or a magnetometer measures, other fixes, and measurements of your own.
- **A `LocalNavigator` also gives every heading a way back**, because [in a room](room.md) nothing else could bring it back.
- **A receiver that is wrong for five fixes in a row has the fifth fused.** Set `forced_after` to `None` if you would
  rather have a filter that never gives in. It may then never find its way back.

## Example

```bash
cargo run --release -p strapdown-examples --example outlier
```

Three fixes in a row are 40 m off to the east, once for an INS with the default gate and once for one with `gate: None`:

```rust
--8<-- "crates/strapdown-examples/examples/outlier.rs:reports"
```

```text
With the default gate:
60 s: Rejected, with a NIS of 638
61 s: Rejected, with a NIS of 577
62 s: Rejected, with a NIS of 422
largest error from 60 s on: 1.1 m
Without a gate:
60 s: Accepted, with a NIS of 638
61 s: Accepted, with a NIS of 589
62 s: Accepted, with a NIS of 508
largest error from 60 s on: 7.7 m
```

![Without a gate the error jumps to 7.7 m and needs half a minute to go down. With the gate it stays below 1.2 m.](../figures/outlier.svg)

The NIS goes down while the gate rejects, because each rejection makes the filter less sure.

A gate finds jumps. **It doesn't find a receiver that is led astray slowly**, by less than the filter's own uncertainty
each time.

## Next

- [Barometer and magnetometer](barometer-magnetometer.md).
