# Navigation

An IMU measures 100 times a second or more, never loses its signal, and drifts. A GNSS receiver is off by metres and can
lose its signal, but doesn't drift. An inertial navigation system joins them: the IMU carries the state from one fix to
the next, and each fix takes away the drift.

`Ins` is that system. With each event, one of two things happens:

```text
IMU sample ---> correct the increment ---> mechanize ---> predict the uncertainty
other sample -> what should it have been? -> gate -> correct the state and its biases
```

| Page | What it explains | Types |
|---|---|---|
| [IMU increments](increments.md) | what a vehicle does during one sample | `ImuIncrement`, `Motion` |
| [Mechanization](mechanization.md) | from one state to the next, and how errors grow | `NavState`, `mechanize`, `gravity` |
| [The error state and the filter](filter.md) | how uncertain the state is, and what a fix does to it | `Ins`, `InsNoise`, `Ekf`, `Ukf` |
| [GNSS outages](outages.md) | what is left without fixes | `NavSolution` |
| [Stops](stops.md) | what a car on the road learns when it waits | `InsConfig::standstill`, `Movement` |
| [Late fixes](late-fixes.md) | fixes that come after newer IMU data | `Ins::with_rollback`, `Ins::with_delayed_horizon` |
| [Gates and wrong fixes](gates.md) | what happens to a measurement that can't be right | `GateConfig`, `MeasurementReport` |
| [Barometer and magnetometer](barometer-magnetometer.md) | two sensors with a bias of their own | `NavState16`, `NavState19` |
| [Airspeed and wind](airspeed.md) | a sensor for what flies, and the wind that it needs | `NavState21`, `AirspeedModel`, `SideslipModel` |
| [Wheels and other odometry](odometry.md) | the speed along the vehicle's own axes, over the ground or through the water | `OdometrySample`, `WaterSpeedSample`, `BodySpeedModel` |
| [Alignment at rest](alignment.md) | where the navigation starts | `Alignment`, `Standstill` |
| [Alignment on the way](moving-alignment.md) | a start in the air, at sea or on the road, without a first guess | `MovingAlignment`, `SelfAlignment` |
| [Alignment from a carrier](transfer-alignment.md) | a drone under a wing, a glider on a ship, a robot on a truck | `TransferAlignment`, `Mount` |
| [A start without a heading](unknown-heading.md) | how to find the heading once the vehicle moves | `HeadingSearch` |
| [Several IMUs](several-imus.md) | what to do when one of them fails | `RedundantIns`, `RedundantAlignment` |
| [A filter for each sensor](federated.md) | how to find a receiver that goes wrong slowly | `FederatedIns`, `StartSigmas::shared_among` |
| [One INS after another](cascade.md) | how to go by the solution of another navigator | `CascadedIns`, `KnownSolution` |
| [Flat ground](flat-ground.md) | a robot with wheel encoders, visual odometry, an IMU or motion capture, and no GNSS | `PlanarNavigator`, `OdometrySample` |
| [In a room](room.md) | a vehicle with an IMU that flies where there is no GNSS and no latitude | `LocalNavigator` |

## Which state to choose

| State | Holds | For |
|---|---|---|
| `NavState15` | position, velocity, attitude, the biases of the accelerometers and gyroscopes | GNSS and IMU only |
| `NavState16` | and the bias of a barometer | a steadier height |
| `NavState19` | and the biases of a magnetometer along its three axes | a vehicle that hovers or stands |
| `NavState21` | and the wind along north and east | an airspeed sensor |
| `NavState33`, `NavState37`, `NavState39` | those of `NavState15`, `NavState19` and `NavState21`, and the scale errors and the misalignment of the IMU | [a cheap IMU that turns a lot](imu-calibration.md) |

These are the usual ones. Each group of states can be there without the others, but for the magnetometer, which needs the barometer: `NavState<f64, 2, 17>`
has the wind and nothing else that is extra. The documentation of `NavState` lists them all.

A state can also list its blocks one by one, and then none needs another, nor the biases of the IMU:
`NavState<f64, 3, 15, { blocks::GYRO_BIAS | blocks::MAG_BIAS }>` has the bias of the gyroscope and that of the magnetometer,
and `NavState9` has position, velocity and attitude alone. The mechanization, the process model and the sensor models take
such a state, and so does an `Ins`: start it from `StartState::mean_with_blocks` and `StartState::covariance_with_blocks`. A config of
the `strapdown` tool chooses them under [`[estimator.blocks]`](../tool/states.md#a-filter-with-a-list-of-blocks).

The calibration of the IMU comes in four such blocks too: the scale errors and the misalignment, of the accelerometer and of
the gyroscope. `blocks::GYRO_SCALE` alone is three states, for a gyroscope whose axes are square but whose scale isn't known.

`blocks::outside` makes room for [states that your own crate brings](../extending/measurements.md#a-state-for-an-error-of-the-sensor).

## Can the solution be trusted?

An estimator always gives a solution, however wrong it is. A `NavHealth` takes in the solutions and the reports, and says
for the position, the height, the velocity, the tilt and the heading whether each can be trusted, and if not, why. Wait
until a doubt has lasted for some seconds before you act on it, because a good fix is rejected by chance now and then.
