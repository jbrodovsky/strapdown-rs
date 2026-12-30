# Getting started

This page builds an inertial navigation system in a program.

## Get the source

Rust is the only requirement. The repository chooses its version of Rust, which the first `cargo` command installs.

```bash
git clone --branch v2 https://github.com/jbrodovsky/strapdown-rs
cd strapdown-rs
```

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
  15 s: 0.73 m off, and sure to 1.52 m north, 1.52 m east, 2.81 m down
  30 s: 0.56 m off, and sure to 1.54 m north, 1.53 m east, 2.99 m down
  45 s: 0.33 m off, and sure to 1.54 m north, 1.54 m east, 3.05 m down
  60 s: 0.69 m off, and sure to 1.54 m north, 1.54 m east, 3.07 m down
```

Each fix of the receiver is off by 1.5 m to the north and to the east and by 3 m in height (one standard deviation). The
solution is better than that, because the IMU ties the fixes together. **But it doesn't claim to be**: the errors of a real receiver
last from one fix to the next, and no filter averages those away. Here they are new in every fix.
[More on that](navigation/filter.md#in-strapdown).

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

- [How the parts fit](concepts/parts.md): the three crates and what is between them.
- [Navigation](navigation/index.md): what happens inside the `Ins`.
- [The simulator](simulator.md): a vehicle that moves by forces, and a controller around the `Ins`.
