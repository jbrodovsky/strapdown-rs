<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/banner-dark.svg">
    <img alt="strapdown: Inertial navigation in Rust. Written the way the math is written." src="docs/assets/brand/banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/jbrodovsky/strapdown-rs/actions/workflows/ci.yml?query=branch%3Av2"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/jbrodovsky/strapdown-rs/ci.yml?branch=v2&style=flat-square&logo=github&label=CI"></a>
  <a href="#what-works-today"><img alt="status: v2 in development" src="https://img.shields.io/badge/status-v2%20in%20development-orange?style=flat-square"></a>
  <a href="#which-crate-does-what"><img alt="no_std, allocation-free" src="https://img.shields.io/badge/no__std-allocation--free-6D3BB0?style=flat-square"></a>
  <a href="rust-toolchain.toml"><img alt="MSRV 1.100" src="https://img.shields.io/badge/MSRV-1.100-6D3BB0?style=flat-square&logo=rust"></a>
  <a href="#license"><img alt="license: MIT or Apache-2.0" src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue?style=flat-square"></a>
</p>

# strapdown

Inertial navigation in Rust.

> **This is the `v2` branch. v2 is in development and is not usable yet.** v1 (`strapdown-core`,
> `strapdown-sim` and `strapdown-geonav`) lives on the
> [`main` branch](https://github.com/jbrodovsky/strapdown-rs/tree/main). A copy of its code is in
> [`attic/`](attic/), to refer back to.

strapdown v2 is a toolkit for inertial navigation, built on the filters of
[`estimate`](https://github.com/jbrodovsky/estimate), and a simulator of vehicles and their sensors to try it in. It
is a rewrite: v1's design is not kept, and no compatibility with it is offered.

An autopilot that was developed here until December 2026 is now a project of its own, Brant, which uses these crates.

The user guide in [`docs/`](docs/index.md) explains the theory and each part, with examples. It goes online when v2
does. Until then, `uvx --with-requirements docs/requirements.txt mkdocs serve` shows it on your computer.

## Which crate does what

| Crate | What it does | `no_std` |
|---|---|---|
| [`strapdown`](crates/strapdown/) | Navigation: units and frames, the Earth, the state and its mechanization, alignment, and the inertial navigation system | yes |
| [`strapdown-physics`](crates/strapdown-physics/) | The simulated world: sensors, vehicles, wind and ground | yes |
| [`strapdown-cli`](crates/strapdown-cli/) | The `strapdown` command: import, replay and simulate, with logs and plots | no |

The mathematics of filters is in `estimate`, not here.

The plan is written down in the [design](docs/superpowers/specs/2026-12-21-strapdown-v2-design.md).
What the design describes is the goal, not what exists.

## What works today

[`strapdown`](crates/strapdown/) has:

- time in whole microseconds (`Micros`);
- vectors that carry their reference frame and what they measure in the type, such as a
  `Vec3<Ecef, Position>`, with `uom`'s units to write them down in, and covariances that do the same
  (`Covariance`);
- rotations between two frames (`Rot`), the frames `Ecef`, `Ned`, `Ltp` and `Body`, and attitudes from
  roll, pitch and heading (`RollPitchHeading`);
- the WGS84 Earth model (`Geodetic`, `gravity`) and a local tangent plane (`TangentPlane`);
- raw IMU increments and their coning and sculling corrections (`ImuIncrement`, `Motion`);
- the noise of inertial sensors in the units of a datasheet (`AccelNoise`, `GyroNoise`,
  `AccelBiasWalk`, `GyroBiasWalk`);
- the navigation state and its Earth-frame mechanization (`NavState`, `mechanize`);
- an inertial navigation system (`Ins`) that takes the events of an IMU, a GNSS receiver, a barometer,
  a magnetometer and an airspeed sensor and runs any Gaussian filter from `estimate`, such as an EKF or a UKF;
- two navigators for where nobody knows the latitude: `PlanarNavigator` for a robot on flat ground, and `LocalNavigator`
  for a vehicle with an IMU in a room;
- what every estimator, every source of sensor events and every vehicle or simulator that takes commands has
  in common (`Estimator`, `SensorSource`, `Plant`);
- the error type (`NavError`).

[`strapdown-physics`](crates/strapdown-physics/) makes motion that is known exactly, with the IMU increments
a perfect sensor would report along it, and simulates sensors with errors: an IMU, a GNSS receiver, a
barometer, a magnetometer, an airspeed sensor and a range finder. The mechanization is tested against the
first. With the second, the EKF's and UKF's stated uncertainty is checked against their real error over many
runs. It also simulates a vehicle that moves by the forces and torques on it, in wind and over the real
Earth, and compares that with [NASA's reference flights](crates/strapdown-physics/NASA.md). Two vehicles are
there: a multirotor with the numbers of PX4's x500, and the Aerosonde, a small fixed-wing aircraft. Both can
stand on flat ground, land on it and slide over it, and a launcher brings the aircraft up to flying speed.

[`strapdown-cli`](crates/strapdown-cli/) has the log format: MCAP files of start states, sensor
events, solutions and measurement reports, written and read as a stream. Its command-line tool,
`strapdown`, has three commands. `import` turns a recording into a log. It reads a folder of the Sensor
Logger phone app, or a table as v1 replayed it:

```bash
cargo run --release -p strapdown-cli -- import --from sensor-logger <folder> -o drive.mcap
cargo run --release -p strapdown-cli -- import --from table --stamps start <file.csv> -o drive.mcap
```

`--stamps` says whether each row of the table is stamped at its start or its end. Tables made from
iPhone recordings have another orientation frame and must not be imported this way; their raw
recordings can be. See [`strapdown-cli`](crates/strapdown-cli/).

`replay` runs a log through the estimators that a config file names, such as an EKF and a UKF side by
side. It writes a log of their solutions, a plot of their tracks and a summary table. This does it with
the recording that is shipped here:

```bash
cargo run --release -p strapdown-cli -- import --from table --stamps start --fix-offset-s 0.805 \
  crates/strapdown-cli/tests/fixtures/test_data.csv -o target/test_data.mcap
cargo run --release -p strapdown-cli -- replay examples/replay.toml
```

The plot is then in `target/replay/track.svg`.

`simulate` makes many runs of a [scenario](examples/simulate.toml), each with its own seed, and says how large the errors were
and whether the estimators knew. [The guide](docs/tool/simulate.md) shows it.

`noise` finds the noise, the bias instability and the walk of the bias of an IMU, from a recording in which it [lay
still](docs/tool/noise.md).

In a [comparison](benchmarks/RESULTS.md) on 22 phone recordings of drives, none of strapdown's
EKF, `fusion-nav` and PX4's EKF2 was the best throughout. With tuned noise settings, strapdown and
`fusion-nav` had about the same errors. strapdown was closer than EKF2 to the GNSS fixes that were
withheld, but with a fix every 5 s EKF2 stated its own uncertainty better, and on simulated drives,
where the truth is known, EKF2 had lower errors than strapdown through 60 s without fixes. With the
noise settings that each filter's authors document, strapdown had the lowest errors through such
outages on the recordings. But its settings were picked after a prototype had been tried on three of
these recordings, and after a first run, in which it got lost on one other, it was changed because of
that. All errors on the recordings are distances from fixes
of the same receiver, not from the truth. The recordings aren't public yet, so nobody else can repeat
the comparison.

## Building

Rust is the only requirement. `rust-toolchain.toml` fetches Rust 1.100 on the first `cargo`
command.

```bash
cargo install --git https://github.com/jbrodovsky/strapdown-rs strapdown-sim --features geonav
```

```bash
# Reads the gravity map from data_gravity.nc beside the input. The default filter, the ESKF,
# has no geophysical arm, so pick the UKF or the EKF.
strapdown-sim cl -i data.csv -o out.csv --geo --gravity-resolution one-minute --filter ukf
```

## Runnable examples

Seven examples live in [`core/examples/`](core/examples/): `aiding`, `basic_ins`, `eskf`,
`gnss_outage`, `kalman_filters`, `lever_arm` and `score_run`. Start with the two below. Both
generate their own trajectory, so there is no dataset to fetch first.

```bash
# Minimal InsEngine usage: propagate IMU, fuse GNSS, read the solution.
cargo run -p strapdown-core --example basic_ins
```

```bash
# Coasting through a GNSS outage, and recovery when the signal returns.
cargo run -p strapdown-core --example gnss_outage
```

**Read `basic_ins` first.** It is the propagate/update/read loop that every application is
built around, on a trajectory simple enough to check by hand. It also spells out the
specific-force sign convention, the most common way to get a first integration wrong: an
accelerometer at rest reads **−9.81 m/s² on the down axis** in NED, because it senses the
ground pushing up.

**Then `gnss_outage`.** It shows the error staying flat while aided, growing while coasting,
and collapsing on recovery. It then explains why the coasting error is several times
*smaller* than double-integrating the accelerometer bias would predict: the filter absorbed
most of the bias into a fraction of a degree of pitch, which position and velocity aiding
cannot tell apart from bias.

## Running the tests

```bash
# Every Rust test, all features (as CI runs it)
cargo test --workspace --all-features
```

```bash
# The minimal-feature configuration CI also tests
cargo test-min
```

```bash
# The Python analysis package
uv run pytest -q
```

The accuracy regression suite (`core/tests/perf_baseline.rs`) runs every filter over
recorded and synthetic scenarios. It fails if a gated metric moves beyond tolerance. Its
results are published as the
[performance baselines](https://jbrodovsky.github.io/strapdown-rs/development/performance.html)
page. CI runs on Linux, macOS and Windows.

## Contributing and support

- Bugs and feature requests: [open an issue](https://github.com/jbrodovsky/strapdown-rs/issues).
- Questions about using the toolkit: open an issue with the *question* template.
- Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md) for the setup, the lint gate and the
  pull-request checklist.

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).

## Citing

If you use `strapdown-rs` in research, please cite it using [CITATION.cff](CITATION.cff)
(GitHub's "Cite this repository" button). The JOSS paper is under review; its DOI will be
added on acceptance.

## License

Licensed under either the [Apache License, Version 2.0](LICENSE-APACHE) or the
[MIT license](LICENSE-MIT), at your option. Unless you state otherwise, any contribution you
intentionally submit for inclusion in this work is dual licensed in the same way, without any
additional terms or conditions.

The code in `attic/` stays under v1's [MIT license](attic/LICENSE).
