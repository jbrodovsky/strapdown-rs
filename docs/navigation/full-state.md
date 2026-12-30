# A filter on the full state

## Theory

[The filters here](filter.md) estimate the error of the state and put it right with a product. The other textbook form
keeps the attitude as three angles among the other numbers of the state, roll $\phi$, pitch $\theta$ and heading $\psi$,
and adds a correction to all of them alike:

$$
\begin{pmatrix} \phi \\ \theta \\ \psi \end{pmatrix}_+ =
\begin{pmatrix} \phi \\ \theta \\ \psi \end{pmatrix} + K_{\text{angles}}\,(z - H \hat{x}) .
$$

**Between fixes the two are the same**: how a covariance moves along doesn't depend on the coordinates it is written in.
They differ in an update, in two ways:

- A small correction is the same turn in both. A large one is not: three angles that are each changed by 10° are another
  attitude than one that is turned by 10° about three axes, and the more so the further the nose is from level.
- With the nose straight up or down, roll and heading turn about the same axis, and the angles lose their meaning. Near
  there, a small turn is a large change of roll and heading. A filter that takes a change for linear is then wrong.

## In strapdown

`FullStateEkf` is that form. It runs an `Ins` as the `Ekf` of `estimate` does:

```rust
--8<-- "crates/strapdown-examples/examples/full_state.rs:filters"
```

In a config for `strapdown replay` or `strapdown simulate`, it is a kind of estimator:

```toml
[[estimator]]
kind = "full_state_ekf"
```

- **The error-state form is the default, and the right one for a vehicle that may point anywhere.** The full-state form
  is there to compare with, and for those who have to match a filter of that form.
- **It stops near the vertical.** An update is refused with `FilterError::Degenerate` when the nose is within 0.06° of
  straight up or down, and before that when the covariance of the angles can no longer be worked out. The INS then
  returns the error, and nothing here goes on without it.
- The belief is kept as the other filters keep it, with the covariance of the error state. So the solution, the reports
  and [the list of states](../tool/states.md) are the same. Only an update writes it as angles, and back.
- It costs two changes of coordinates more for each update than the `Ekf`. On the Cortex-M7 it wasn't measured.

## Example

```bash
cargo run --release -p strapdown-examples --example full_state
```

A simulated vehicle weaves northwards with its nose held up by a pitch. At the start, its roll, pitch and heading are each
wrong by 20°, and it says so. Each pitch is flown 20 times, with both filters on the same sensors. This is how far the
attitude is off after ten fixes and at the end, in the median:

```text
attitude off, median of 20 flights (deg)    error state           full state
pitch (deg)                              10 s    60 s      10 s    60 s  gave up
   0                                       0.96    0.35      7.00    0.49        0
  20                                       0.93    0.33      8.89    0.79        0
  40                                       0.87    0.35     10.73    1.08        0
  60                                       0.85    0.33     12.47    1.53        0
  70                                       0.86    0.35     13.42    1.79        0
  75                                       0.86    0.35     13.02    1.71        0
  80                                       0.86    0.35     12.82    1.53        0
  84                                       0.84    0.33      7.19    1.16        1
  87                                       0.82    0.33      2.68    1.15        6
  89                                       0.80    0.32      0.75    0.54       13
```

![The attitude of the full-state filter is off by 7 degrees after ten seconds in level flight and by 13 degrees at a pitch
of 70 degrees. That of the error-state filter is off by less than 1 degree at every pitch](../figures/full_state.svg)

- **The error-state filter doesn't care where the nose points.** The full-state filter needs longer to find a large
  error, and the longer the steeper the vehicle.
- **From 84° on, the full-state filter gave up in some flights**, and in most of them at 89°. The medians of those rows
  are of the flights that were left, so the figure leaves them out.
- **With a start that is wrong by 10° or less, the two were the same** to within 0.03° at the pitches of 0°, 60° and 80°
  that were tried. So are
  the [scenarios of the tool](../tool/simulate.md), which start within 2°: the full-state form changes their numbers in
  the third digit.

This is simulated, with 20 seeds for each pitch, and one kind of motion.

## Next

- [A start without a heading](unknown-heading.md): what to do about a heading that is far off, in either form.
- [The error state and the filter](filter.md)
