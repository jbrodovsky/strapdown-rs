# Getting started

This page flies the demo, which needs no code, and then builds an inertial navigation system in a program.

## Get the source

Rust is the only requirement. The repository chooses its version of Rust, which the first `cargo` command installs.

```bash
git clone --branch v2 https://github.com/jbrodovsky/strapdown-rs
cd strapdown-rs
```

## Fly the demo

```bash
cargo run --release -p strapdown-cli -- fly examples/demo/multirotor.toml
```

A simulated quadrotor takes off, flies to a waypoint, stays there for 60 s, returns and lands. A wind of 6 m/s blows,
and for 30 s there is no GNSS. The flight takes some seconds to simulate. The command prints how it went. In short:

```text
The flight took 511.4 s.
...
It touched the ground at 522.8 s, 0.7 m from its place (0.1 m along its way and 0.7 m across), at 0.46 m/s down and with a bank of 2 degrees.
...
Without GNSS from 100.0 s to 130.0 s, the position was up to 32.2 m off, or 2.8 standard deviations.
No part of the autopilot failed.
```

The plots and a log are in `target/demo/multirotor`. To see that parts can be swapped, open
`examples/demo/multirotor.toml`, change `kind = "ekf"` to `"ukf"`, and fly again. The aircraft has a config of its own:
`examples/demo/fixed-wing.toml`. [The command-line tool](tool/index.md) has the rest.

## Write a program

v2 isn't on crates.io yet, so a program depends on the repository:

```toml
[dependencies]
strapdown = { git = "https://github.com/jbrodovsky/strapdown-rs", branch = "v2" }
strapdown-physics = { git = "https://github.com/jbrodovsky/strapdown-rs", branch = "v2" }
```

??? warning "With Rust 1.99 or later, add a compiler flag"
    These versions of Rust compile some comparisons of enums wrongly in release builds. The repository turns off the
    optimisation that does it in its `.cargo/config.toml`. A program of your own needs the same lines in its own:

    ```toml
    [build]
    rustflags = ["-C", "llvm-args=-enable-dfa-jump-thread=false"]
    ```

This program navigates a simulated vehicle that weaves northwards at 25 m/s:

```rust
--8<-- "crates/strapdown-examples/examples/navigate.rs:program"
```

In the repository, it is one of the examples:

```bash
cargo run --release -p strapdown-examples --example navigate
```

```text
  15 s: 0.73 m off, and sure to 0.43 m north, 0.43 m east, 0.83 m down
  30 s: 0.56 m off, and sure to 0.38 m north, 0.38 m east, 0.76 m down
  45 s: 0.33 m off, and sure to 0.38 m north, 0.38 m east, 0.75 m down
  60 s: 0.69 m off, and sure to 0.38 m north, 0.38 m east, 0.74 m down
```

Each fix of the receiver is off by 1.5 m to the north and to the east and by 3 m in height (one standard deviation). The
solution is better than that, because the IMU ties the fixes together.

What the program does:

1. **It makes a source of sensor events.** Here that is a simulation. On a vehicle it is your drivers.
2. **It says where the navigation starts,** and how sure it is of that. Too sure is worse than not sure enough. On a
   vehicle that stands still, an [alignment](navigation/alignment.md) finds the start.
3. **It chooses a filter** from `estimate` and gives the [noise](navigation/filter.md#the-noise-of-the-sensors) of the
   sensors.
4. **It passes in each event** and reads the solution.

## Read the reference

The documentation of every type, with more examples, comes with the source:

```bash
cargo doc --workspace --no-deps --open
```

## Next

- [How the parts fit](concepts/parts.md): the five crates and what is between them.
- [Navigation](navigation/index.md): what happens inside the `Ins`.
- [Flight](flight/index.md): an autopilot around it.
