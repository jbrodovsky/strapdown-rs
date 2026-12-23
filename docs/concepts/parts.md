# How the parts fit

strapdown is five crates. Two of them are for a vehicle, one is for the link to a second computer, and two are for the
desktop.

| Crate | What it has | `no_std` |
|---|---|---|
| `strapdown` | navigation: frames and units, the Earth, the state, alignment, the inertial navigation system | yes |
| `strapdown-autopilot` | flight: path following, control, missions, failsafes | yes |
| `strapdown-msgs` | the messages between a microcontroller that flies and a computer that plans | yes |
| `strapdown-physics` | the simulated world: vehicles, sensors, wind, ground | yes |
| `strapdown-cli` | the `strapdown` command: import, replay, fly, plan | no |

## One loop

Everything is one loop, and it looks the same in the simulator and on a vehicle:

```text
        sensor events            solution              actuators
Plant ----------------> Estimator --------> control ---------------> Plant
```

- A **`SensorSource`** gives `SensorEvent`s, one at a time.
- An **`Estimator`** takes them and always has a `NavSolution`. The standard one is `Ins`.
- An **`Autopilot`** has an estimator, a path follower, an attitude controller and a vehicle in it. Its `step` takes
  events and returns settings for the actuators.
- A **`Plant`** is a `SensorSource` that also takes commands. The simulator is one. A vehicle's drivers can be another.

This is the loop of [a flight in the simulator](../flight/index.md):

```rust
--8<-- "crates/strapdown-examples/examples/autopilot.rs:loop"
```

## What can be swapped

Every part is a type parameter, so a swap is a change of one line, and costs nothing while the program runs.

| Part | Trait | What is there |
|---|---|---|
| Filter in the `Ins` | `InsFilter` | any Gaussian filter of [estimate](https://jbrodovsky.github.io/estimate/), such as `Ekf` and `Ukf` |
| Estimator | `Estimator` | `Ins` |
| Path law | `CourseLaw` | `LineOfSight`, `IntegralLineOfSight`, `VectorField`, `PurePursuit` of [orientate](https://jbrodovsky.github.io/orientate/) |
| Attitude law | `AttitudeLaw` | `AttitudeController` of [regulate](https://jbrodovsky.github.io/regulate/), `PidAttitude` |
| Vehicle | `Vehicle` | `Multirotor`, `FixedWing` |

All 32 combinations of two filters, four path laws, two attitude laws and two vehicles fly in the tests.
[Parts of your own](../extending/parts.md) shows how to add one.

## Errors

No function in the library panics. What can fail returns a `NavError` or a `ControlFault`. An autopilot in the air can't
just stop with an error, so `Autopilot::step` always returns settings for the actuators. If a part fails, the vehicle goes on
with what it had last, and the `Status` says which part it was and since when.
