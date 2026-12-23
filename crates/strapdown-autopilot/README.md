# strapdown-autopilot

From sensor events to actuator settings, with parts that can be swapped. `no_std`.

This crate is part of strapdown v2, which is in development on the `v2` branch of
[strapdown-rs](https://github.com/jbrodovsky/strapdown-rs). It has:

- a commander (`Commander`), which takes a vehicle through a whole `Mission`: take off, fly to waypoints, loiter,
  return and land. It aligns the navigation on the ground, says all that still keeps the vehicle from being armed,
  and disarms it after the landing. It can be asked to hold, go on, return or land on the way. If a part
  fails, the navigation is lost, it can't hold its height or gets over a `Geofence`, it switches its motors off, comes
  down level or returns, and says why (`Failsafe`);
- the standard autopilot (`Autopilot`): one step from sensor events to actuator settings, made of an
  estimator of `strapdown` and the parts below. It follows a leg, or holds a command such as a place to
  hover at. When a part fails, the vehicle goes on with what it had last, and the step says which part it is
  and since when. It also says when a vehicle has to do without its airspeed. When an IMU sample is lost, it
  tells the estimator, which bridges the gap. If a clock calls the step while no sample comes, the vehicle
  isn't turned in that time, and it keeps its thrust;
- the state that control works on, relative to a local tangent plane (`FlightState`), made from a
  navigation solution of `strapdown` and a gyroscope's rate;
- the interface of a class of vehicle (`Vehicle`): from its command to an attitude and a thrust, from
  a torque and a thrust to its actuators, and how fast a path may turn it;
- attitude control in between (`AttitudeLaw`), with two controllers from the parts of
  [`regulate`](https://github.com/jbrodovsky/regulate): its own `AttitudeController`, and `PidAttitude`,
  which is made of three of its PIDs. They are told which torque the actuators could not give, so that an
  integral doesn't run on;
- a multirotor with four rotors (`Multirotor`). It follows a `TrajectoryPoint`: a position, a velocity, an
  acceleration and a heading;
- a pilot for it (`MultirotorPilot`), which flies whole missions. **To land,** it sinks quickly while the ground is far
  away and slowly near it, by the range finder or the navigation, whichever says that the ground is closer. When it stops
  sinking, it lets go: it stays level and carries a fifth of its weight. In the air it would fall then, so if it stays
  where it is for half a second, it stands on the ground, and the motors go to idle. A bounce or a gust starts that anew;
- a fixed-wing aircraft with ailerons, an elevator, a rudder and one propeller (`FixedWing`). It follows a
  `CourseSpeedHeight`: a course and how fast it turns, an airspeed, and a height and how fast it climbs. It
  keeps its airspeed before anything else, and flies on if the airspeed sensor fails. In tests, a simulated
  Aerosonde turns at 45 degrees of bank, climbs, and follows lines and orbits in a wind of a quarter of its
  airspeed, on its true state;
- a pilot for it (`FixedWingPilot`), which flies whole missions. It waits on its launcher until it is thrown, and climbs
  straight ahead before it turns. **To land,** it circles down beside its place, and then follows a slope against the
  wind, which it knows from its airspeed and its speed over the ground. Just above the ground it switches the motor off
  and flares: the lower it is, the slower it sinks. It touches down on its belly and slides to a stop. Up to the flare,
  a landing can be broken off;
- path following (`PathFollower`): how to get onto a line or an orbit, stay on it, and know how far it is to
  its end, with any law from
  [`orientate`](https://github.com/jbrodovsky/orientate) that steers along a path (`CourseLaw`). There are
  four: `LineOfSight`, `IntegralLineOfSight`, `VectorField` and `PurePursuit`. A multirotor holds its leg with
  its position control, so there the choice matters little;
- areas that a vehicle has to stay inside of, or outside of (`Geofence`): whether a place is allowed, and how
  far a straight leg stays from the border;
- settings of all these parts for two vehicles, PX4's x500 (`x500`) and the Aerosonde (`aerosonde`).

In [tests](tests/closed_loop/), the same autopilot flies a simulated x500 and a simulated Aerosonde on the state
that it estimates from an IMU, a GNSS receiver, a barometer and a magnetometer with noise:

- **Every combination of parts flies:** an EKF or a UKF, four path laws, two attitude controllers and two
  vehicles, which makes 32. Each follows a line, turns into a climb and flies round an orbit, in wind with moderate
  gusts.
- In three runs of each combination, the x500 stays within 2 m RMS of its legs in a wind of 5 m/s, and the Aerosonde
  within 3 m RMS in a wind of a quarter of its airspeed. The
  [design](../../docs/superpowers/specs/2026-12-21-strapdown-v2-design.md#what-flying-both-vehicles-changed) has the
  numbers of 40 runs.
- The x500 also hovers in that wind.
- The Aerosonde has a pitot tube too. On a line, it makes no difference if that fails for 40 s.
- On the ground, a commander aligns the x500 and arms it. It could take off 2 to 3 s later.

**The x500 also flies [whole missions](tests/closed_loop/multirotor_mission/)**, from disarmed to disarmed, in a wind of
6.25 m/s with moderate gusts, on its true state and on the estimated one. In 20 flights of each, it stays within 3 m of
where it loiters, and lands within 3 m of its start at less than 1 m/s. That also holds with a range finder that is
missing, stops or is wrong.

**So does the [Aerosonde](tests/closed_loop/fixed_wing_mission.rs).** In the same winds, it stays within 5 m of its circle of
200 m, and touches down within 60 m along and 10 m across, at less than 1.5 m/s and level. In the gusts, about one landing
in some hundred is harder than that. With a range finder that is missing or wrong by a metre, it is up to 3.3 m/s.

What the commander itself does is [tested](tests/commander/) with a vehicle that only pretends to fly.

This flies the 32 combinations and prints how far each one was from its legs:

```bash
cargo test --release -p strapdown-autopilot --test closed_loop every_combination -- --nocapture
```

To fly one of them without writing code, use [`strapdown fly`](../strapdown-cli/README.md#flying-in-the-simulator).

## Parts of your own

No part knows which others it works with, so you can swap each one alone. The examples are in the documentation,
and the last one is a test. Those of the vehicles are both: the tests fly them, too.

| Part | What to implement | Lines in the example | Where it is |
|---|---|---|---|
| Path law | `orientate`'s `Guidance` | 13 | `CourseLaw` |
| Attitude law | `regulate`'s `Controller`, and `AttitudeLaw` | 21 | `AttitudeLaw` |
| Class of vehicle | `Vehicle`, and `FromPath` for its command | 59 | `Vehicle` |
| Class of vehicle, for whole missions | `Manoeuvres` as well | 40 | `Manoeuvres` |
| Estimator | `strapdown`'s `Estimator`, or a filter that an `Ins` runs | 9 to 43 | [`own_estimators.rs`](tests/closed_loop/own_estimators.rs) |

The settings do depend on each other: an attitude law has to be fast enough for its vehicle, and how far ahead a
path law should aim depends on the vehicle and its speed. The settings that were flown are in `x500` and `aerosonde`.

## Example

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
    attitude: Rot::level_north(),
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
