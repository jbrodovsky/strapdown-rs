# Estimators of your own

Whatever takes sensor events and always has a solution is an `Estimator`. If only a sensor is missing,
a [measurement of your own](measurements.md) is less work. There are three ways to an estimator, from the least work
to the most freedom:

1. **Change what an `Ins` gives out.** Wrap it, and pass the events on.
2. **Bring a filter of your own.** The `Ins` goes on with the gates, the gaps and the split at a fix.
3. **Implement `Estimator`.** It has two functions, `handle` and `solution`.

The documentation of `Estimator` has the rules that each must keep. `cargo doc --workspace --no-deps --open` shows it.

## Wrap an `Ins`

The position of an `Ins` jumps with each fix. This one lets the change in over a second:

```rust
--8<-- "crates/strapdown-examples/examples/own_estimators.rs:smooth"
```

## Bring a filter

This filter trusts its gyroscope less while the vehicle turns. It has a process model of its own, and passes everything else
on to an `Ekf` of [estimate](https://jbrodovsky.github.io/estimate/). If all that you need is more states for a sensor, there is [less to
write](measurements.md#a-state-for-an-error-of-the-sensor):

```rust
--8<-- "crates/strapdown-examples/examples/own_estimators.rs:filter"
```

An `Ins` runs it like any other:

```rust
--8<-- "crates/strapdown-examples/examples/own_estimators.rs:use"
```

```bash
cargo run --release -p strapdown-examples --example own_estimators
```

```text
Ins          jumps by up to 2.72 m, is 0.70 m off at the end, and sure of its heading to 0.29 degrees
Smooth       jumps by up to 0.03 m, is 0.82 m off at the end, and sure of its heading to 0.29 degrees
NoisyInTurns jumps by up to 2.72 m, is 0.70 m off at the end, and sure of its heading to 0.35 degrees
```

The largest jump is that of the first fix, because the start is off by 3.5 m.

## Start from scratch

[`strapdown-cli`'s README](https://github.com/jbrodovsky/strapdown-rs/blob/main/crates/strapdown-cli/README.md#estimators-of-ones-own) has a complete one that is replayed beside the EKF.
