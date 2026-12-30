# One INS after another

## Theory

Some vehicles have two navigators, where one goes by what the other has found: a module with GNSS and an INS of its own sends its
solution to the computer that flies, and that has an INS, too.

The solution looks like [a fix](../extending/measurements.md), but isn't one. The filter takes the errors of two fixes to be independent.
Those of two solutions, a second apart, are nearly the same. And if both navigators go by the same IMU, or have the same receiver, the
filter already knows part of what it is told. It counts all that twice and becomes too sure of itself.

A **cascade** needs another way to fuse. *Covariance intersection* gives each side a share:

$$
P^{-1} = (1 - \omega)\,P_\text{own}^{-1} + \omega\,P_\text{other}^{-1}
$$

For any $\omega$ from 0 to 1, the result is no surer than the truth allows, whatever the two have in common. strapdown takes
the $\omega$ that makes the uncertainty of all states together smallest.

## Example

The first INS has GNSS. The second has only the IMU, and gets the solution of the first once a second:

```rust
--8<-- "crates/strapdown-examples/examples/cascade.rs:cascade"
```

A `CascadedIns` is an `Estimator` as an `Ins` is, and its solution is that of the second INS.

```bash
cargo run --release -p strapdown-examples --example cascade
```

Over 20 simulated flights of two minutes, compared with a second INS that takes the same solutions for a `PositionFix` and a
`VelocityFix`:

```text
error over the ground, rms                  real    stated
first INS, with GNSS                      0.64 m    0.69 m
second, takes its solution for a fix      0.74 m    0.36 m
second, in a cascade                      0.68 m    0.83 m
```

![As fixes, the solutions make the second INS state less than half of its real error. In a cascade it states about 0.7 m, and is mostly a little better than that](../figures/cascade.svg)

## If the other navigator isn't in the same program

A `KnownSolution` is the measurement itself. `KnownSolution::of` makes one of any `Estimator`, and its fields can be filled with
what comes over a cable. An `Ins` made by `Ins::with_custom` takes it with `handle_custom`.

It needs the joint covariance of position, velocity and attitude. If the other navigator only sends variances, enter these and zeros
beside them, but larger than sent: what they leave out can make them too small in some direction.

## In a config

`scheme = "cascaded"` makes an estimator of `strapdown simulate` or `strapdown replay` one of these: see
[several receivers](../tool/simulate.md#several-receivers-and-several-filters).

## What to look out for

- **A cascade knows no more than the better of the two.** If both are equally good, the second takes nothing from the first, even
  if they were independent and could have helped each other. To gain from both, give one INS all the sensors, or take
  [a filter for each sensor](federated.md).
- **The first one can take the second along.** If it goes wrong slowly, no gate finds that. It takes
  [three](federated.md#how-a-fault-is-found) to say which one is wrong.
- **Not too often.** Each time, the second INS gives up part of what it knows of its own biases, which the solution doesn't tell it. Once
  a second is enough.
- **Lasting errors of GNSS count once.** The solution of the first already states [them](filter.md). So if the second has no
  receiver of its own, set its `lasting_gnss_error` to `LastingGnssError::NONE`.
