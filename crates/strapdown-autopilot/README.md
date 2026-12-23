# strapdown-autopilot

From a navigation solution towards actuator settings, with parts that can be swapped. `no_std`.

This crate is part of strapdown v2, which is in development on the `v2` branch of
[strapdown-rs](https://github.com/jbrodovsky/strapdown-rs). It has:

- the state that control works on, relative to a local tangent plane (`FlightState`), made from a
  navigation solution of `strapdown` and a gyroscope's rate;
- the interface of a class of vehicle (`Vehicle`): from its command to an attitude and a thrust, and from
  a torque and a thrust to its actuators;
- attitude control in between, with any controller from
  [`regulate`](https://github.com/jbrodovsky/regulate) that fits (`AttitudeLaw`). There are two:
  `regulate`'s own `AttitudeController`, and `PidAttitude`, which is made of three of its PIDs;
- path following (`PathFollower`): how to get onto a line or an orbit and stay on it, with any law from
  [`orientate`](https://github.com/jbrodovsky/orientate) that steers along a path (`CourseLaw`). There are
  four: `LineOfSight`, `IntegralLineOfSight`, `VectorField` and `PurePursuit`.

No vehicle is in here yet.

Here a multirotor hangs 10 degrees to the right, and both controllers roll it back to the left:

```rust
use strapdown::nalgebra::{Matrix3, Vector3};
use strapdown::uom::si::f64::{Angle, Force, Length, Time};
use strapdown::uom::si::{angle, force, length, time, torque};
use strapdown::{Micros, RollPitchHeading, Rot, Vec3};
use strapdown_autopilot::regulate::geometric::{AttitudeController, AttitudeGains};
use strapdown_autopilot::regulate::pid::Gains;
use strapdown_autopilot::{AttitudeThrust, FlightState, PidAttitude, torque_and_thrust, torque_limits};

let roll = Angle::new::<angle::degree>(10.0);
let now = FlightState {
    time: Micros(0),
    position: Vec3::zeros(),
    velocity: Vec3::zeros(),
    attitude: Rot::from_roll_pitch_heading(RollPitchHeading { roll, ..RollPitchHeading::default() }),
    rate: Vec3::zeros(),
    height: Length::new::<length::meter>(100.0),
    dynamic_pressure: None,
};
let level = AttitudeThrust {
    attitude: Rot::identity(),
    rate: Vec3::zeros(),
    thrust: Force::new::<force::newton>(19.6),
};
let elapsed = Time::new::<time::second>(0.004);
let max_torque = Vec3::forward_right_down::<torque::newton_meter>(2.5, 2.5, 0.23);

// In kg m^2.
let inertia = Matrix3::from_diagonal(&Vector3::new(0.0217, 0.0217, 0.0400));
let gains = AttitudeGains { attitude: 1.0, rate: 0.4 };
let mut geometric = AttitudeController::new(gains, inertia, torque_limits(max_torque)?)?;
let demand = torque_and_thrust(&mut geometric, &level, &now, elapsed)?;
assert!(demand.torque.get::<torque::newton_meter>().x < -0.1);

let gains = Gains::parallel(0.45, 0.45, 0.0)?;
let mut pid = PidAttitude::new(Time::new::<time::second>(0.35), [gains; 3], max_torque)?;
let demand = torque_and_thrust(&mut pid, &level, &now, elapsed)?;
assert!(demand.torque.get::<torque::newton_meter>().x < -0.1);
# Ok::<(), strapdown_autopilot::ControlFault>(())
```

It re-exports `strapdown`, `regulate` and `orientate`, so that a program gets the versions that fit.

Licensed under either Apache-2.0 or MIT, at your option.
