# strapdown-physics

Exactly known motion and ideal IMU increments, for testing inertial navigation. `no_std`.

This crate is part of strapdown v2, which is in development on the `v2` branch of
[strapdown-rs](https://github.com/jbrodovsky/strapdown-rs). So far it has motion prescribed on a
local tangent plane (`Trajectory`, with `Stationary` and `Weave`) and `PrescribedMotion`, which
places it on the Earth and returns the true navigation state, the true angular rate and the
increments a perfect IMU would report. It has no sensor errors or GNSS yet.

```rust
use strapdown::{Geodetic, Micros};
use strapdown_physics::{PrescribedMotion, Weave};

let flight = PrescribedMotion::new(Geodetic::from_degrees(45.0, 10.0, 100.0), Weave::default());
let sample = flight.increment(Micros(0), Micros(10_000));
assert_eq!(sample.interval, Micros(10_000));
```

Licensed under either Apache-2.0 or MIT, at your option.
