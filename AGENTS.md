# Repository guidelines

strapdown is a toolkit for inertial navigation, not released yet. This is version 2, a rewrite of what is in `attic/`. Read the
[design](docs/superpowers/specs/2026-12-21-strapdown-v2-design.md) before changing anything.
Stage 1 is planned in [docs/superpowers/plans](docs/superpowers/plans/).

## Layout

- `crates/`: the Rust workspace. So far `crates/strapdown/` (time, frames, Earth model, IMU
  corrections, mechanization, process models, GNSS measurement models, sensor events, the INS, the
  navigators for flat ground and for a room, the choice between several IMUs, errors), `crates/strapdown-physics/` (exactly known motion, ideal IMU increments and simulated
  IMU and GNSS, with the tests that check the mechanization and the filter against them) and
  `crates/strapdown-cli/` (the `strapdown` binary with its `import`, `replay`, `simulate` and `noise` commands, and
  behind them the MCAP log format, the importers, the replay's config, the scoring, and the many runs of a scenario).
- `crates/strapdown-examples/`: the programs that the user guide quotes. Never published. With `--figure`, each draws
  its figure into `docs/figures`.
- `crates/strapdown-firmware/`: one simulated flight that runs on an emulated Cortex-M7 and on the host, to compare the
  bits. Never published.
- `crates/strapdown-footprint/`: the navigation alone as firmware for a Cortex-M7, with one to three INS, to measure its
  flash, RAM, stack and instructions for each step. Never published. `measure.sh` builds and runs them all, and
  `report.py` writes the report.
- `examples/`: config files for `strapdown replay` and `strapdown simulate`.
- `examples/own-ins/`: a package outside of this workspace, with a lock file of its own, on which the guide shows the
  same-bits check. When a dependency moves, run `cargo check` there, too.
- `benchmarks/`: a separate, unpublished workspace that compares v2 with v1, and v2's EKF with two
  published filters, `fusion-nav` and PX4's EKF2. `src/contenders/` has an adapter for each filter, and
  the program scores them all on the same logs.
- `viewer/`: `strapdown-view`, a Python package that shows logs in Rerun. No crate depends on it. Only its `log.py` reads
  the log, and that knows nothing of Rerun.
- `docs/` and `mkdocs.yml`: the user guide, and in `docs/superpowers/` the design and plans, which aren't part of it. The
  guide quotes the examples between `// --8<-- [start:name]` and `[end:name]`, and their output: if one changes, run it
  again and bring its page up to date. `papers/`: paper sources, written with version 1; their scripts read
  its results.
- `attic/`: v1 as it was, to refer back to, and in `attic/papers/joss/` its paper. Nothing builds, tests or publishes it.

## Commands

[`just`](https://github.com/casey/just) is the task runner: `cargo install just`, or your system's package. The
[`justfile`](justfile) wraps plain cargo, and `rust-toolchain.toml` pins Rust 1.100. Before pushing, run `just ci`,
which runs these CI jobs:

```bash
just fmt          # formatting; `just fmt-fix` applies it
just deny         # licenses, sources, duplicates: `cargo install cargo-deny`
just clippy       # every warning is an error
just test         # in release with overflow checks, then the doctests
just rustdoc
just user-guide   # strict build of the user guide; needs uv
just bare-metal   # the no_std crates for thumbv7em-none-eabihf
just same-bits    # one flight on an emulated Cortex-M7 and here, then `examples/own-ins`; needs qemu-system-arm and python3
just footprint    # what one to three INS cost on an emulated Cortex-M7; needs qemu-system-arm and python3
just no-c         # no dependency may need a C compiler
just package      # the crates as crates.io would get them; uploads nothing
just benchmarks   # format, lint and test benchmarks/
just viewer       # format, lint, licenses and tests of viewer/; needs uv
```

`just view <log>` shows a log, `just serve` shows the user guide, `just examples` runs the programs it quotes, `just figures` redraws their figures,
and `just audit` checks for security advisories. `just footprint` compares with `crates/strapdown-footprint/baseline.json`,
which belongs to one compiler and one lock file: after a change of the toolchain or of a dependency, or one that is meant
to cost or to save, write it anew with `just footprint-baseline` and bring the table in `docs/extending/firmware.md` up to date. `just` alone lists every recipe. If a CI job changes, change its
recipe too.

Building `benchmarks/` compiles PX4's C++ for the `ekf2` crate. That needs a C++17 compiler and
libclang with clang's own headers: `apt install g++ clang libclang-dev` on Debian and Ubuntu. If the
build can't find libclang, set `LIBCLANG_PATH` to the folder that holds `libclang.so`. If it can't find
`stddef.h`, name a folder that has it: `BINDGEN_EXTRA_CLANG_ARGS="-I<folder>"`.

## Code

- Names are descriptive `snake_case` (types `CamelCase`, constants `SCREAMING_SNAKE_CASE`);
  avoid abbreviations and mathematical symbols.
- Keep functions short and focused on one task.
- Every public item has a doc comment, and a fallible function has an `# Errors` section.
- Where an equation comes from Groves, *Principles of GNSS, Inertial, and Multisensor Integrated
  Navigation Systems* (2nd ed.), cite it by number.
- Library code never panics: no `unwrap`, `expect` or `panic!` outside tests. Return `NavError`.
- Lints are denied for the whole workspace. If one is wrong here, relax it once in
  `[workspace.lints]` with a reason, never with an `#[allow]` at the call site.
- No GPL, LGPL or AGPL dependencies, dev-dependencies included. MPL-2.0 is the one copyleft license
  allowed, for crates used unmodified. `cargo deny` checks the licenses. Never add another copyleft license or
  an exception to deny.toml unless James approves it.
- Crates under `crates/` need no C compiler. `strapdown` and `strapdown-physics` are `no_std`.
- General algorithms (filters, gating, consistency statistics) belong in `estimate`, not here.
- Autopilots, missions and failsafes belong in Brant, not here. No crate here depends on it.

## Data

Never write to `data/`. `data/raw` holds the only copy of the recordings, and another process may
be rebuilding the rest of `data/`. Never commit a private recording or anything derived from one
that shows a location.

## Branches and commits

- Work on a branch and bring it into `main` by pull request.
- Commit subjects are short, imperative and plain. Commit messages carry no attribution lines.
- `gh` must be 2.71 or newer. Older versions fail on `gh pr view` and leave the body unchanged on
  `gh pr edit`.
