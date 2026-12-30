> **This is v1, kept to refer back to.** It is the code as it stood at commit
> [`2f4b3f8`](https://github.com/jbrodovsky/strapdown-rs/tree/2f4b3f8c84127200909bd85d163fabac209373d7), when
> v2 began. Nothing here is built, tested or published with v2. The only changes since are this note,
> `publish = false` in the three crates and the versions of the last release.
>
> It is a Cargo workspace of its own, so it still builds from this folder: `cd attic && cargo test`. That
> fetches Rust 1.91, and all of it needs a C compiler and CMake. The user guide's address now shows the guide of the new
> version: `mdbook serve attic/book` shows v1's. The paper about it is in
> [`papers/joss/`](papers/joss/). Its last releases on crates.io are `strapdown-core` 0.6.0,
> `strapdown-sim` 1.0.0 and `strapdown-geonav` 0.1.0. Everything below is v1's own README, from before them.

# strapdown-rs

[![JOSS review status](https://joss.theoj.org/papers/5079592cc860d1435482a4a7764edcd4/status.svg)](https://joss.theoj.org/papers/5079592cc860d1435482a4a7764edcd4)
[![CI](https://github.com/jbrodovsky/strapdown-rs/actions/workflows/rust.yml/badge.svg)](https://github.com/jbrodovsky/strapdown-rs/actions/workflows/rust.yml)
[![Crates.io](https://img.shields.io/crates/v/strapdown-core.svg)](https://crates.io/crates/strapdown-core)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Strapdown inertial navigation and GNSS-degradation simulation in Rust.**

`strapdown-rs` is a library and command-line toolkit for research on inertial navigation
systems (INS), particularly when GNSS is unavailable or untrustworthy. It provides:

- local-level strapdown mechanization (Groves, *Principles of GNSS, Inertial, and Multisensor
  Integrated Navigation Systems*, 2nd ed., §5.4);
- four loosely coupled navigation filters behind one trait;
- a simulator that replays recorded or synthetic IMU/GNSS data while removing, thinning or
  corrupting the GNSS stream according to a seeded scenario file.

**📖 [User guide](https://jbrodovsky.github.io/strapdown-rs/)** ·
**📚 [API documentation](https://docs.rs/strapdown-core)** ·
**▶️ [Runnable examples](#runnable-examples)** ·
**🔧 [Example scenarios](examples/configs/)**

## Statement of need

Navigation algorithms are commonly prototyped in MATLAB or Python. There they are fast only
once rewritten in vectorized form, which is especially awkward for particle filters. Real
GNSS-denied data is expensive, regulated and impossible to repeat exactly.

`strapdown-rs` addresses both problems:
- Filters are written plainly and compiled, so the same code serves research scripts,
  experiments and applications.
- Any trajectory can be run under controlled, reproducible GNSS outages and faults, so
  algorithms are compared under identical conditions.

It is aimed at graduate students, researchers and engineers working on INS/GNSS integration
and alternative positioning, navigation and timing (PNT).

## What it does

- **Filters.** All four implement the `NavigationFilter` trait:
  - error-state Kalman filter (ESKF, the default): 15 error states, plus a barometric bias
    state unless `--no-estimate-baro-bias`;
  - extended Kalman filter (EKF);
  - unscented Kalman filter (UKF);
  - Rao-Blackwellized particle filter after Canciani & Raquet (2017).
- **Aiding.** GNSS position and velocity, barometric altitude with bias estimation, and
  magnetometer heading (World Magnetic Model declination). Chi-squared innovation gating with
  recovery.
- **Library API only** (nothing in `strapdown-sim` uses these):
  - ZUPT/ZARU measurement models, and a stationarity detector (`strapdown::stationary`) to
    decide when to apply them; the detector is not wired in automatically;
  - coarse alignment and IMU calibration (the `strapdown::alignment` and
    `strapdown::calibration` modules);
  - lever-arm compensation (`InsEngine::builder().with_lever_arm(...)`).
- **GNSS degradation.**
  - Schedulers: pass-through, fixed interval, duty-cycle outages.
  - Faults: correlated AR(1) noise, slow bias drift, position hijacking, combinations.
  - Configured from TOML, YAML or JSON files, or from CLI flags.
- **Synthetic trajectories** with IMU error models by sensor grade (`strapdown-sim syn`).
- **Metrics.** RMSE, CEP, NEES and NIS.
- **Output.** The CLI writes CSV. The library also writes HDF5, NetCDF and MCAP.
- **Experimental:** gravity and magnetic anomaly map aiding (`strapdown-geonav`).

It is loosely coupled only. There are no pseudorange or carrier-phase models, and no
raw-signal processing.

## Repository layout

The repository is a two-language monorepo. The Rust crates form a Cargo workspace. The
Python package is a [uv](https://docs.astral.sh/uv/) workspace declared by the root
`pyproject.toml`. Neither is a member of the other.

| Path | Language | What it is |
|---|---|---|
| [`core/`](core/) | Rust | `strapdown-core`: mechanization, filters, measurement models, scenario engine |
| [`sim/`](sim/) | Rust | `strapdown-sim`: the command-line simulator |
| [`geonav/`](geonav/) | Rust | `strapdown-geonav`: experimental gravity and magnetic anomaly aiding |
| [`analysis/`](analysis/) | Python | the `analyze` CLI: preprocessing, measurement statistics, result comparison |
| [`examples/`](examples/) | — | scenario configuration files |
| [`conf/`](conf/) | — | the experiment recipes behind the published results |

## Installation

`rust-toolchain.toml` fetches the pinned Rust toolchain (1.91) on the first `cargo` command.
What else you need depends on what you build.

**Library only.** `strapdown-core` with default features needs nothing beyond Rust:

```bash
cargo add strapdown-core --git https://github.com/jbrodovsky/strapdown-rs
```

The library crate is imported as `strapdown`:

```rust
use strapdown::StrapdownState;
```

**Simulator.**

```bash
cargo install --git https://github.com/jbrodovsky/strapdown-rs strapdown-sim
```

The simulator has two features: `plotting` (on by default) and `geonav` (geophysical aiding,
below). Both build C libraries -- FreeType for `plotting`, netCDF (from vendored sources) for
`geonav`'s maps -- so they need a C/C++ compiler, and `geonav` also needs **cmake 3.26 or
newer** with `HDF5_DIR` unset. HDF5, NetCDF and MCAP *output* are `strapdown-core` library
features that the simulator never enables: the CLI writes CSV only. See the
[installation guide](https://jbrodovsky.github.io/strapdown-rs/installation/installation.html).

Version 1.0 is not on crates.io yet. Only `strapdown-core` is there, as a pre-1.0 release
with a different API; `strapdown-sim` and `strapdown-geonav` are not published at all. 1.0.0
is published together with the JOSS paper; until then, install from git as above.

**Developing.** From a clone:

```bash
cargo build --workspace --release
```

```bash
uv sync
```

`just setup` runs `cargo fetch` and `uv sync`: it downloads the Rust dependencies but does not
build them. The `analyze` map-drawing subcommands also need the GMT C library;
every other subcommand runs without it.

## Quick start

```bash
# A 10-minute synthetic trajectory: noisy IMU, GNSS and barometer records (add --no-noise for the truth)
strapdown-sim syn -o synthetic.csv --duration-s 600 --seed 42

# Closed loop (ESKF) with a duty-cycled outage: 50 s denied, then 100 s available, repeating
strapdown-sim cl -i synthetic.csv -o eskf.csv --seed 42 --sched duty --on-s 100 --off-s 50

# Dead reckoning: no aiding at all
strapdown-sim dr -i synthetic.csv -o dr.csv
```

Use `--filter ukf` or `--filter ekf` to select another filter. `strapdown-sim pf` runs the
particle filter. `strapdown-sim <command> --help` lists every option. Logging is controlled
with `--log-level` and `--log-file`; see the
[logging guide](https://jbrodovsky.github.io/strapdown-rs/user-guide/logging.html).

Geophysical aiding is experimental and behind a feature:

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

MIT. See [LICENSE](LICENSE).
