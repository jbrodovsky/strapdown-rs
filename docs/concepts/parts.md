# How the parts fit

strapdown is three crates. Two of them are for a vehicle or a simulation of one, and one is for the desktop.

| Crate | What it has | `no_std` |
|---|---|---|
| `strapdown` | navigation: frames and units, the Earth, the state, alignment, the inertial navigation system | yes |
| `strapdown-physics` | the simulated world: vehicles, sensors, wind, ground | yes |
| `strapdown-cli` | the `strapdown` command: import and replay | no |

## One loop

It looks the same in the simulator and on a vehicle:

```text
        sensor events            solution             actuators
Plant ----------------> Estimator --------> control ---------> Plant
```

- A **`SensorSource`** gives `SensorEvent`s, one at a time.
- An **`Estimator`** takes them and always has a `NavSolution`. The standard one is `Ins`. On flat ground, `PlanarNavigator` needs no IMU. In a room, `LocalNavigator` needs no place on the Earth.
- A **`Plant`** is a `SensorSource` that also takes commands. The simulator is one. A vehicle's drivers can be another.
- **Control isn't here.** An autopilot takes the solution and commands the plant.

[The simulator](../simulator.md#a-closed-loop) has a small example of the whole loop.

## What can be swapped

Every part is a type parameter, so a swap is a change of one line, and costs nothing while the program runs.

| Part | Trait | What is there |
|---|---|---|
| Filter in the `Ins` | `InsFilter` | any Gaussian filter of [estimate](https://jbrodovsky.github.io/estimate/), such as `Ekf` and `Ukf` |
| Estimator | `Estimator` | `Ins`, `RedundantIns` for [several IMUs](../navigation/several-imus.md), `FederatedIns` with [a filter for each sensor](../navigation/federated.md), `CascadedIns` with [one INS after another](../navigation/cascade.md), `PlanarNavigator` for [flat ground](../navigation/flat-ground.md) and `LocalNavigator` for [a room](../navigation/room.md) |
| Simulated vehicle | `Airframe` | `Multirotor`, `Aerosonde` |

[Estimators of your own](../extending/parts.md) shows how to add one.

## Errors

No function in the library panics. What can fail returns a `NavError`.
