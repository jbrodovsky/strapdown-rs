# strapdown

Inertial navigation in Rust.

> **This is the `v2` branch. v2 is in development and is not usable yet.** v1 (`strapdown-core`,
> `strapdown-sim` and `strapdown-geonav`) lives on the
> [`main` branch](https://github.com/jbrodovsky/strapdown-rs/tree/main). A copy of its code is in
> [`attic/`](attic/), to refer back to.

strapdown v2 is a toolkit of navigation and control parts, built on the crates
[`estimate`](https://github.com/jbrodovsky/estimate) for filters and
[`regulate`](https://github.com/jbrodovsky/regulate) for controllers and
[`orientate`](https://github.com/jbrodovsky/orientate) for guidance. A standard autopilot is made of such
parts. So far it flies a multirotor and a fixed-wing aircraft, in simulation. It is a rewrite: v1's design is
not kept, and no compatibility with it is offered.

The plan is written down in the [design](docs/superpowers/specs/2026-12-21-strapdown-v2-design.md).
What the design describes is the goal, not what exists.

## What works today

Four crates. [`strapdown`](crates/strapdown/), [`strapdown-physics`](crates/strapdown-physics/) and
[`strapdown-autopilot`](crates/strapdown-autopilot/) are `no_std`. `strapdown` has:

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
- an inertial navigation system (`Ins`) that takes the events of an IMU, a GNSS receiver, a barometer and
  a magnetometer and runs any Gaussian filter from `estimate`, such as an EKF or a UKF;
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

[`strapdown-autopilot`](crates/strapdown-autopilot/) has the standard autopilot (`Autopilot`): one step from
sensor events to actuator settings. Its parts can be swapped: the estimator, the law that steers along a
line or an orbit (four from `orientate`), the attitude controller (`regulate`'s geometric one, or one made
of its PIDs) and the class of vehicle: a multirotor or a fixed-wing aircraft. In tests, all 32 combinations
of two filters, four path laws, two attitude controllers and two vehicles fly a line, a turn into a climb
and an orbit, on the state that the autopilot estimates, in wind with gusts. In three runs of each, a
simulated x500 stays within 2 m RMS of each leg in 5 m/s of wind, and a simulated Aerosonde within 3 m RMS in
a wind of a quarter of its airspeed. This flies them and prints how far off each was:

```bash
cargo test --release -p strapdown-autopilot --test closed_loop every_combination -- --nocapture
```

A part of your own takes between 10 and 60 lines, and the documentation has
[an example of each](crates/strapdown-autopilot/README.md#parts-of-your-own).

Around it, a `Commander` takes a vehicle through a whole mission, from aligning and arming on the ground to disarming
there. A simulated x500 and a simulated Aerosonde each take off, fly to a waypoint, loiter there, return and land like
that. Without GNSS they fly on for half a minute and more, and come down level once their position is too uncertain.
They turn back at a geofence.

[`strapdown-msgs`](crates/strapdown-msgs/) has the messages between the microcontroller that flies and a Linux computer
that plans: missions and requests one way, answers, status and solution the other. It is `no_std`, too.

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

`fly` puts all four crates together. It flies the x500 or the Aerosonde along the legs that a config file names, in
wind and gusts, on what the estimator makes of simulated sensors:

```bash
cargo run --release -p strapdown-cli -- fly examples/multirotor.toml
cargo run --release -p strapdown-cli -- fly examples/fixed-wing.toml
```

This prints how far the vehicle was from each leg and how far the estimate was from the truth. It leaves two
plots and a log in `target/multirotor` or `target/fixed-wing`, and a replay of that log gives the same
navigation, bit for bit. The config chooses the vehicle, the filter, the path law, the attitude controller,
the wind and the legs.

In a [first comparison](benchmarks/RESULTS.md) on 22 phone recordings of drives, none of strapdown's
EKF, `fusion-nav` and PX4's EKF2 was the best throughout. With tuned noise settings, strapdown and
`fusion-nav` had about the same errors. strapdown was closer than EKF2 to the GNSS fixes that were
withheld, but with a fix every 5 s EKF2 stated its own uncertainty better, and on simulated drives,
where the truth is known, EKF2 had lower errors than strapdown through 60 s without fixes. With the
noise settings that each filter's authors document, strapdown had the lowest errors through such
outages on the recordings. But its settings were picked after a prototype had been tried on three of
these recordings, and on one other it got lost. All errors on the recordings are distances from fixes
of the same receiver, not from the truth. The recordings aren't public yet, so nobody else can repeat
the comparison.

## Building

Rust is the only requirement. `rust-toolchain.toml` fetches Rust 1.100 on the first `cargo`
command.

```bash
git clone --branch v2 https://github.com/jbrodovsky/strapdown-rs
cd strapdown-rs
cargo test --workspace --release
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). This project follows the
[Contributor Covenant](CODE_OF_CONDUCT.md).

## License

Licensed under either the [Apache License, Version 2.0](LICENSE-APACHE) or the
[MIT license](LICENSE-MIT), at your option. Unless you state otherwise, any contribution you
intentionally submit for inclusion in this work is dual licensed in the same way, without any
additional terms or conditions.

The code in `attic/` stays under v1's [MIT license](attic/LICENSE).
