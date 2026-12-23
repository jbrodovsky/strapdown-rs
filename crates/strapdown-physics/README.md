# strapdown-physics

Exactly known motion and simulated sensors, for testing inertial navigation. `no_std`.

This crate is part of strapdown v2, which is in development on the `v2` branch of
[strapdown-rs](https://github.com/jbrodovsky/strapdown-rs). It has:

- motion prescribed on a local tangent plane (`Trajectory`, with `Stationary` and `Weave`);
- `PrescribedMotion`, which places it on the Earth and returns the true navigation state, the true
  angular rate and the increments a perfect IMU would report;
- `SimulatedSensors`, which adds IMU noise, biases and saturation (`ImuErrors`, with the BMI088's
  datasheet values) and GNSS fixes with noise and a lever arm (`GnssErrors`), and produces sensor
  events from a seed, with the true state behind each.

Fixes are available as soon as they are measured: there is no latency yet. The crate's tests check
the mechanization against the exact motion, and the filter's stated uncertainty against its real
error over 100 simulated runs.

```rust
use strapdown::{Geodetic, Micros};
use strapdown_physics::{PrescribedMotion, Weave};

let flight = PrescribedMotion::new(Geodetic::from_degrees(45.0, 10.0, 100.0), Weave::default());
let sample = flight.increment(Micros(0), Micros(10_000));
assert_eq!(sample.interval, Micros(10_000));
```

Licensed under either Apache-2.0 or MIT, at your option.
