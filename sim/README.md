# strapdown-sim

Command-line simulator for strapdown inertial navigation systems, built on
[`strapdown-core`](https://crates.io/crates/strapdown-core).

## What it does

- **Dead reckoning** — propagate IMU data with no aiding.
- **Closed loop** — fuse loosely coupled GNSS, barometric altitude, and
  magnetometer heading through an EKF, UKF, or error-state KF.
- **Particle filtering** — a Rao-Blackwellized particle filter (Canciani & Raquet, 2017).
- **GNSS degradation** — scheduled dropouts, reduced update rates, and injected
  measurement faults, all reproducible from a seed.
- **Synthetic data** — generate IMU, GNSS, and barometric measurements from a
  defined initial kinematic state.

## Install

Version 1.0 is not on crates.io yet: `strapdown-sim` is published there together with the
JOSS paper. Until then, install from the GitHub repository:

```sh
cargo install --git https://github.com/jbrodovsky/strapdown-rs strapdown-sim
```

Once 1.0.0 is on crates.io, `cargo install strapdown-sim` does the same.

## Usage

```sh
# Dead reckoning. The subcommand comes first -- `-i` before it is rejected.
# (`ol` is a separate subcommand and is not implemented: it writes no output and exits 1.)
strapdown-sim dr -i input.csv -o output.csv

# Closed loop with a duty-cycled GNSS outage: 50 s without fixes, then 100 s with, repeating.
strapdown-sim cl -i input.csv -o output.csv \
  --seed 42 --sched duty --on-s 100.0 --off-s 50.0

# Generate a synthetic trajectory
strapdown-sim syn -o synthetic.csv --duration-s 600 --seed 42
```

Scenarios can also be described in a TOML/JSON/YAML file and run with
`strapdown-sim --config scenario.toml`. `--config` is a top-level option and goes
before any subcommand (`strapdown-sim cl --config ...` is rejected). It supplies the
whole run, so a subcommand given alongside it is ignored -- set `input` and `output`
inside the file rather than passing `-i`/`-o`. See the
[documentation](https://jbrodovsky.github.io/strapdown-rs/) for the full configuration
schema.

## Experimental features

Geophysical anomaly navigation (gravity and magnetic map aiding) is available
behind the `geonav` feature flag and is considered experimental.

## License

MIT
