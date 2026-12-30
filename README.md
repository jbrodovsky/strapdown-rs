<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/banner-dark.svg">
    <img alt="strapdown: Inertial navigation in Rust. Written the way the math is written." src="docs/assets/brand/banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/jbrodovsky/strapdown-rs/actions/workflows/ci.yml?query=branch%3Amain"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/jbrodovsky/strapdown-rs/ci.yml?branch=main&style=flat-square&logo=github&label=CI"></a>
  <a href="#what-works-today"><img alt="status: pre-release" src="https://img.shields.io/badge/status-pre--release-orange?style=flat-square"></a>
  <a href="#which-crate-does-what"><img alt="no_std, allocation-free" src="https://img.shields.io/badge/no__std-allocation--free-6D3BB0?style=flat-square"></a>
  <a href="rust-toolchain.toml"><img alt="MSRV 1.100" src="https://img.shields.io/badge/MSRV-1.100-6D3BB0?style=flat-square&logo=rust"></a>
  <a href="#license"><img alt="license: MIT or Apache-2.0" src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue?style=flat-square"></a>
</p>

# strapdown

Inertial navigation in Rust.

> **Not released yet.** The crates aren't on crates.io, their interface can still change, and they have flown in
> simulation only, never on a real vehicle. This is version 2, a rewrite. Version 1 (`strapdown-core`, `strapdown-sim` and
> `strapdown-geonav`) is in [`attic/`](attic/), to refer back to, and gets no more updates.

strapdown is a toolkit for inertial navigation, built on the filters of
[`estimate`](https://github.com/jbrodovsky/estimate), and a simulator of vehicles and their sensors to try it in. Nothing
of version 1's design is kept, and no compatibility with it is offered.

An autopilot that was developed here until December 2026 is now a project of its own, Brant, which uses these crates.

The [user guide](https://jbrodovsky.github.io/strapdown-rs/) explains the theory and each part, with examples. Its source
is in [`docs/`](docs/index.md).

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
git clone https://github.com/jbrodovsky/strapdown-rs
cd strapdown-rs
cargo test --workspace --release
```

## Running the full CI locally

The tools below are optional: building, testing and using strapdown need only
[Rust](https://rustup.rs) and the linker that its installer asks for (on Ubuntu, `sudo apt install
build-essential`). With all of them, `just ci` runs every job of
[`ci.yml`](.github/workflows/ci.yml) on your computer, the embedded ones included, and each recipe
also runs alone. The commands are for Ubuntu, and the recipes need a Linux with bash and coreutils,
for `timeout` around the emulator.

| Tool | Recipes that need it | Install |
|---|---|---|
| [just](https://github.com/casey/just) | all of them | `cargo install --locked just` |
| [cargo-deny](https://github.com/EmbarkStudios/cargo-deny) | `just deny`, `just audit` | `cargo install --locked cargo-deny` |
| [uv](https://docs.astral.sh/uv/) | `just user-guide`, `just viewer`, `just serve`, `just view`, `just fmt-fix` | from its site |
| [QEMU](https://www.qemu.org) | `just same-bits`, `just footprint`: flights on an emulated Cortex-M7 | `sudo apt install --no-install-recommends qemu-system-arm` |
| Python 3 | `just same-bits`, `just footprint`, `just release-check` | `sudo apt install python3` |
| A C++17 compiler and libclang | `just benchmarks`, which compiles PX4's EKF2 | `sudo apt install g++ clang libclang-dev` |

The ARM builds need no cross compiler: [`rust-toolchain.toml`](rust-toolchain.toml) adds the
`thumbv7em-none-eabihf` target with the first `cargo` command, and Rust's own linker links the
firmware, so there is no `arm-none-eabi-gcc` to install. `just bare-metal` builds the `no_std`
crates for that target and needs no emulator. [AGENTS.md](AGENTS.md) says what each recipe checks,
and what to do when the build of `benchmarks/` can't find libclang.

## Contributing

For a security vulnerability, follow [SECURITY.md](SECURITY.md) instead of opening an issue.

See [CONTRIBUTING.md](CONTRIBUTING.md). This project follows the
[Contributor Covenant](CODE_OF_CONDUCT.md).

## License

Licensed under either the [Apache License, Version 2.0](LICENSE-APACHE) or the
[MIT license](LICENSE-MIT), at your option. Unless you state otherwise, any contribution you
intentionally submit for inclusion in this work is dual licensed in the same way, without any
additional terms or conditions.

The code in `attic/` stays under v1's [MIT license](attic/LICENSE).
