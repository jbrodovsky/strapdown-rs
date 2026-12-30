# strapdown

Inertial navigation in the Earth-centred, Earth-fixed frame. `no_std`.

This crate is part of strapdown v2, which is in development on the `v2` branch of
[strapdown-rs](https://github.com/jbrodovsky/strapdown-rs). So far it has time (`Micros`), vectors
that carry their reference frame and what they measure in the type (`Vec3`), covariances that do the
same (`Covariance`), rotations that carry their frames (`Rot`), attitudes from roll, pitch and heading
(`RollPitchHeading`), the WGS84 Earth model (`Geodetic`, `gravity`), the 1976 standard atmosphere
(`standard_atmosphere`, `pressure_height`), a local tangent plane (`TangentPlane`), raw IMU increments
with their coning and sculling corrections (`ImuIncrement`, `Motion`), the navigation state and its
mechanization (`NavState`, `mechanize`), the noise of inertial sensors in the units of a datasheet and the
random walks of biases (`AccelNoise`, `GyroNoise`, `AccelBiasWalk`, `GyroBiasWalk`, `BaroBiasWalk`,
`MagBiasWalk`), the process model that lets an `estimate`
filter propagate that state (`InsNoise`), GNSS fixes with their measurement models (`GnssFix`,
`PositionModel`, `VelocityModel`, `GroundVelocityModel`), the measurement models of a barometer
(`BaroModel`) and a magnetometer (`MagModel`), time-stamped sensor events (`SensorEvent`), the starting
state (`StartState`), a detector of vehicles that stand still (`Standstill`), the alignment that finds the
starting state of one (`Alignment`), an inertial navigation system that runs any Gaussian filter from
`estimate` on those events (`Ins`), a search for a heading that isn't known at the start (`HeadingSearch`), a choice between several IMUs with a filter each
(`RedundantIns`), a judge of what in its solution can be trusted (`NavHealth`) and the
error type (`NavError`).

Two parts can be your own. Whatever turns events into a solution is an `Estimator`, and its documentation says
how much of an `Ins` you can keep. Whatever gives events is a `SensorSource`, or a `Plant` if it takes commands too,
like the simulator in `strapdown-physics` or a real vehicle.

```rust
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::{length, time, velocity};
use strapdown::{Body, LinearVelocity, Ned, Position, Rot, Vec3};

let attitude: Rot<Body, Ned> = Rot::level_north();
let forward: Vec3<Body, LinearVelocity> =
    Vec3::forward_right_down::<velocity::kilometer_per_hour>(90.0, 0.0, 0.0);
let north: Vec3<Ned, Position> = attitude * forward * Time::new::<time::second>(4.0);
assert_eq!(north, Vec3::north_east_down::<length::meter>(100.0, 0.0, 0.0));
```

It re-exports `estimate`, `nalgebra` and `uom`, whose types appear in its API.

## Coming from `strapdown-core`

`strapdown-core` is version 1 of this project. This crate is a rewrite under a new name, not an update: nothing of the old
API is kept. The particle filter and the navigation by maps of gravity and magnetic anomalies stay in version 1. The
simulated sensors and vehicles are in [`strapdown-physics`](https://crates.io/crates/strapdown-physics), and the
command-line tool is [`strapdown-cli`](https://crates.io/crates/strapdown-cli).

Licensed under either Apache-2.0 or MIT, at your option.
