# strapdown-jsbsim

Flies aircraft of [JSBSim](https://github.com/JSBSim-Team/jsbsim) as a plant for strapdown, in lockstep.

This crate is part of strapdown v2, which is in development on the `v2` branch of
[strapdown-rs](https://github.com/jbrodovsky/strapdown-rs). It is an alternative to strapdown's own
simulator, not a replacement for it: use it to fly JSBSim's many kinds of aircraft, or to check one
simulator against the other.

```rust,no_run
use strapdown::{Geodetic, Micros, Plant, Rot, SensorSource, Vec3};
use strapdown_jsbsim::{Config, Controls, JsbSim, Start};

let config = Config::builder(Start {
    position: Geodetic::from_degrees(45.0, 10.0, 300.0),
    attitude: Rot::identity(),
    velocity: Vec3::new(18.0, 0.0, 0.0),
})
.build()?;
let mut aircraft = JsbSim::new(&config)?;
aircraft.command(Micros(0), &Controls { throttle: 0.5, ..Controls::default() })?;
aircraft.advance(Micros(1_000_000))?;
assert!(aircraft.next()?.is_some());
# Ok::<(), strapdown_jsbsim::JsbSimError>(())
```

## Installing JSBSim

JSBSim is a program of its own. Either of these works, and version 1.3.3 of both was tried:

- `pip install jsbsim`, which provides the command `jsbsim`. This is what the crate runs by default.
- The `JSBSim` executable, built from source. Name it with `Config::builder(..).program("JSBSim")`.

Then fly the example, a minute with a turn and a climb:

```bash
cargo run --release -p strapdown-jsbsim --example fly
```

The tests that need JSBSim are ignored by default. `cargo test --release -p strapdown-jsbsim --
--include-ignored` runs them, with `JSBSIM_PROGRAM` naming the program if it isn't `jsbsim`.

## How the two stay in step

JSBSim listens for commands on a TCP port and sends its state in UDP packets, both features of its own.
Told to wait for its input, it reads one message before each step and sends one state after it. The crate
checks JSBSim's clock after every step and returns an error if it isn't where it should be. How fast
either side runs doesn't change the flight.

- A command changes the motion from the second physics step after it on, because JSBSim moves the
  aircraft before it reads its input.
- Time zero is the end of JSBSim's first physics step.
- JSBSim opens its command port on all network interfaces and asks for no password. On a network that you
  don't trust, block the port or run it in a container.

## What it does not do yet

- The only sensor is a perfect IMU at the centre of gravity. GNSS, the other sensors and their errors
  are to come from the sensor models of `strapdown-physics`, once those take any vehicle's true state.
- There is no wind.
- The controls are aileron, elevator, rudder and one throttle, so an aircraft with more engines gets
  thrust from its first one only.

## Licences

This crate is licensed under either Apache-2.0 or MIT, at your option.

JSBSim is under the LGPL 2.1 or later, and the `jsbsim` command of its Python package says GPL 3 or later.
Neither is part of this crate, linked to it or copied into it: the crate starts the program that you
installed.

| Aircraft | Where from | Licence |
|---|---|---|
| `strapdown-trainer` (`Aircraft::Trainer`, the default) | Written for this crate, in [`models/`](models/) | Apache-2.0 or MIT |

No aircraft of JSBSim's is shipped. In version 1.3.3, every aircraft and engine file that names a licence
names the GPL, and the others name none. `Aircraft::Installed` flies them from your own copy. Check the licence
before you pass one on.
