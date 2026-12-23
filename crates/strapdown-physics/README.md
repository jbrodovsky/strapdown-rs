# strapdown-physics

Exactly known motion and simulated sensors, for testing inertial navigation. `no_std`.

This crate is part of strapdown v2, which is in development on the `v2` branch of
[strapdown-rs](https://github.com/jbrodovsky/strapdown-rs). It has:

- motion prescribed on a local tangent plane (`Trajectory`, with `Stationary` and `Weave`);
- `PrescribedMotion`, which places it on the Earth and returns the true navigation state, the true
  angular rate and the increments a perfect IMU would report;
- `SimulatedSensors`, which adds IMU noise, biases and saturation (`ImuErrors`, with the BMI088's
  datasheet values) and GNSS fixes with noise and a lever arm (`GnssErrors`), and produces sensor
  events from a seed, with the true state behind each;
- `SensorSuite`, the sensors of a vehicle that a simulator flies: the same IMU and receiver, whose
  fixes can come late here, and a barometer, a magnetometer, an airspeed sensor and a downward range
  finder. Each of those four has noise, a bias that drifts, a limit and a delay (`BaroErrors`,
  `MagErrors`, `AirspeedErrors`, `RangeErrors`). Every sensor has its own random numbers, so adding
  one leaves what the others report unchanged.

`SimulatedSensors` has no delays: a fix is available as soon as it is measured. The crate's tests
check the mechanization against the exact motion, and the filter's stated uncertainty against its
real error over 100 simulated runs.

```rust
use strapdown::uom::si::f64::{Angle, Length};
use strapdown::uom::si::{angle, length};
use strapdown::{Geodetic, Micros};
use strapdown_physics::{PrescribedMotion, Weave};

let start = Geodetic::new(
    Angle::new::<angle::degree>(45.0),
    Angle::new::<angle::degree>(10.0),
    Length::new::<length::meter>(100.0),
)?;
let flight = PrescribedMotion::new(start, Weave::default());
let sample = flight.increment(Micros(0), Micros(10_000));
assert_eq!(sample.interval, Micros(10_000));
# Ok::<(), strapdown::NavError>(())
```

Licensed under either Apache-2.0 or MIT, at your option.
