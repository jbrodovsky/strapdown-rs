# strapdown-autopilot

From sensor events to actuator settings, with parts that can be swapped. `no_std`.

This crate is part of strapdown v2, which is in development on the `v2` branch of
[strapdown-rs](https://github.com/jbrodovsky/strapdown-rs). It has:

- the standard autopilot (`Autopilot`): one step from sensor events to actuator settings, made of an
  estimator of `strapdown` and the parts below. It follows a leg, or holds a command such as a place to
  hover at. When a part fails, the vehicle goes on with what it had last, and the step says which part it is
  and since when. When an IMU sample is lost, the motion of the last one stands in for it. There are no flight
  modes, no arming and no failsafes yet;
- the state that control works on, relative to a local tangent plane (`FlightState`), made from a
  navigation solution of `strapdown` and a gyroscope's rate;
- the interface of a class of vehicle (`Vehicle`): from its command to an attitude and a thrust, and from
  a torque and a thrust to its actuators;
- attitude control in between (`AttitudeLaw`), with two controllers from the parts of
  [`regulate`](https://github.com/jbrodovsky/regulate): its own `AttitudeController`, and `PidAttitude`,
  which is made of three of its PIDs. They are told which torque the actuators could not give, so that an
  integral doesn't run on;
- a multirotor with four rotors (`Multirotor`). It follows a `TrajectoryPoint`: a position, a velocity, an
  acceleration and a heading;
- a fixed-wing aircraft with ailerons, an elevator, a rudder and one propeller (`FixedWing`). It follows a
  `CourseSpeedHeight`: a course and how fast it turns, an airspeed, and a height and how fast it climbs. It
  keeps its airspeed before anything else, and flies on if the airspeed sensor fails. In tests, a simulated
  Aerosonde turns at 45 degrees of bank, climbs, and follows lines and orbits in a wind of a quarter of its
  airspeed, on its true state;
- path following (`PathFollower`): how to get onto a line or an orbit and stay on it, with any law from
  [`orientate`](https://github.com/jbrodovsky/orientate) that steers along a path (`CourseLaw`). There are
  four: `LineOfSight`, `IntegralLineOfSight`, `VectorField` and `PurePursuit`. A multirotor holds its leg with
  its position control, so there the choice matters little;
- settings of all these parts for two vehicles, PX4's x500 (`x500`) and the Aerosonde (`aerosonde`).

In [tests](tests/closed_loop/), the same autopilot flies a simulated x500 and a simulated Aerosonde on the state
that it estimates from an IMU, a GNSS receiver, a barometer and a magnetometer with noise:

- The x500 hovers in a wind of 5 m/s, and it follows a climbing line, an orbit and a corner between two lines.
  It stays within 2 m RMS of all of them.
- The Aerosonde has a pitot tube too. In still air and in a wind of a quarter of its airspeed, it follows a
  climbing line, an orbit and a corner between two lines, and stays within 3 m RMS of them. On the line, it
  makes no difference if the pitot tube fails for 40 s.

Here a multirotor hangs 10 degrees to the right, and both controllers roll it back to the left:

```rust
use strapdown::nalgebra::{Matrix3, Vector3};
use strapdown::uom::si::f64::{Angle, Force, Length, Time};
use strapdown::uom::si::{angle, force, length, time, torque};
use strapdown::{Micros, RollPitchHeading, Rot, Vec3};
use strapdown_autopilot::regulate::geometric::{AttitudeController, AttitudeGains};
use strapdown_autopilot::regulate::pid::{Gains, Pid};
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
let limits = torque_limits(Vec3::forward_right_down::<torque::newton_meter>(2.5, 2.5, 0.23))?;

// In kg m^2.
let inertia = Matrix3::from_diagonal(&Vector3::new(0.0217, 0.0217, 0.0400));
let gains = AttitudeGains { attitude: 1.0, rate: 0.4 };
let mut geometric = AttitudeController::new(gains, inertia, limits)?;
let demand = torque_and_thrust(&mut geometric, &level, &now, elapsed)?;
assert!(demand.torque.get::<torque::newton_meter>().x < -0.1);

let gains = Gains::parallel(0.45, 0.45, 0.0)?;
let rate = limits.map(|limit| Pid::new(gains, limit));
let mut pid = PidAttitude::new(Time::new::<time::second>(0.35), rate)?;
let demand = torque_and_thrust(&mut pid, &level, &now, elapsed)?;
assert!(demand.torque.get::<torque::newton_meter>().x < -0.1);
# Ok::<(), strapdown_autopilot::ControlFault>(())
```

It re-exports `strapdown`, `regulate` and `orientate`, so that a program gets the versions that fit.

Licensed under either Apache-2.0 or MIT, at your option.
