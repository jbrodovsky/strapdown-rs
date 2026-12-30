# The simulator

The simulator is a vehicle that moves by the forces on it, with sensors on board that measure it badly. To an autopilot
it looks like a real vehicle: sensor events come out, and commands go in.

## Two ways to simulate

| | `SimulatedSensors` | `Simulator` |
|---|---|---|
| The motion | is prescribed, such as a `Weave`, and known exactly | comes from forces and torques |
| Takes commands | no | yes, it is a `Plant` |
| For | navigation | control |

Every run has a seed. The same seed gives the same flight, bit for bit, on the same machine. It has been [the same
on a microcontroller](extending/firmware.md#the-same-bits) too.
[`strapdown simulate`](tool/simulate.md) makes many runs of one vehicle, each with its own seed.
If a run has several vehicles, `Seed` also has the `VehicleId`, so that each has its own sensor errors and gusts.

## Theory

A vehicle is a rigid body with the mass $m$ and the inertia $J$. Along the axes of the turning Earth, with the force $F$ and
the torque $\tau$ along those of the body:

$$
\dot{v} = \tfrac{1}{m}\, C F + g(r) - 2\,\omega_{ie} \times v, \qquad
J\,\dot{\omega} = \tau - \omega \times J \omega .
$$

`FlightDynamics` solves this over the WGS84 Earth, in steps of 1 ms with a fourth-order Runge-Kutta method. What acts on the vehicle
is up to its `Airframe`, which is told the vehicle's motion, the air around it, the ground below it and the water that it floats on. Its mass and inertia can
change as it burns fuel or drops a stage.

| Part | What is there |
|---|---|
| Vehicles | `Multirotor::x500()` with the numbers of PX4's x500, the `Aerosonde` of Beard and McLain, *Small Unmanned Aircraft*, the [`QuadPlane`](#an-aircraft-that-takes-off-vertically), the [`Car`](#a-car) and the [`Boat`](#a-boat) |
| Wind | calm, steady, changing with the height, or with gusts of the Dryden model |
| Ground | flat, with friction, or a slope that you move along with the vehicle (`move_ground`). `Launcher` throws an aircraft |
| Water | salty or fresh, with a current and with waves of a chosen height and period |
| Sensors | IMU, GNSS, barometer, magnetometer, airspeed, range finder, odometry, motion capture. Each has noise and, but for the IMU, a delay. Most have a bias and a limit. The errors of the receiver can come from the satellites over it |

## Sensors that can be bought

So that a simulation can start from a real part and not from made-up numbers:

| | Part | From its datasheet |
|---|---|---|
| `ImuModel::Lsm6dso` | ST LSM6DSO, as in phones | 80 µg/√Hz, 3.8 mdps/√Hz |
| `ImuModel::Icm42688p` | TDK ICM-42688-P, as in autopilots | 70 µg/√Hz, 2.8 mdps/√Hz |
| `ImuModel::Bmi088` | Bosch BMI088, as in autopilots | 175 µg/√Hz, 14 mdps/√Hz |
| `ImuModel::Icm20602`, `Icm20649`, `Icm20689` | TDK, as in autopilots | 100, 285 and 150 µg/√Hz, 4, 17.5 and 6 mdps/√Hz |
| `ImuModel::Bmi055` | Bosch BMI055, as in autopilots | 150 µg/√Hz, 14 mdps/√Hz |
| `ImuModel::Adis16448`, `Adis16470` | Analog Devices, industrial grade | 14.5 and 8 °/h of bias instability |
| `ImuModel::Adis16495` | Analog Devices ADIS16495-2, tactical grade | 17 µg/√Hz, 2.2 mdps/√Hz, 1.6 °/h |
| `GnssErrors::zed_f9p_rtk()` | u-blox ZED-F9P with an RTK fix | 1 cm for half of the fixes, 8 a second |
| `BaroErrors::bmp388()` | Bosch BMP388, set up for a drone | 1.3 Pa of noise, 50 Pa of bias |
| `MagErrors::rm3100()` | PNI RM3100 | 15 nT of noise |

`ImuModel::errors()` has the noise and the range, and `uncalibrated()` also the offsets, scale errors and misalignments that the part has
when it comes from the shop. `filter_noise()` says what a filter should be told.
Each says in its documentation which datasheet its numbers are from, and in which conditions they hold. [`strapdown parts`](tool/parts.md) lists
that too, with the output rates, bandwidths and prices, and a config can name parts from a file of your own.

**What a datasheet leaves out is left out here, too.** Those of cheap parts don't say how the bias moves in a run, so in the simulation
it doesn't. `filter_noise()` then takes the walk of its grade. `unstated_terms()` lists what is missing, by what `states()` says of each datasheet.

`allan_deviation(time)` gives the Allan deviation that an IMU's numbers stand for. Lay it over
[the curve of a recording](tool/noise.md#the-curve-as-data), and you see where the numbers are wrong. `filter_noise()` has the same function, for
the IMU that the filter believes in.

The curves can be laid over each other, but one number can't be copied: `gyro_bias_instability` and `accel_bias_instability`
are the floor of the curve, as on a datasheet. The `bias_instability` that `strapdown noise` fits is the $B$ of IEEE Std 952,
which is 1.5 times the floor. Its report has the [`floor`](tool/noise.md#from-the-plot-in-a-datasheet) too, and that is
the number for here.

## Grades of IMU

Often the question isn't which part to take, but how good it has to be. `ImuGrade` has a typical IMU of each of the five classes that the trade
uses, and its documentation has every number, with its source. In a [scenario](tool/simulate.md#the-scenario), `imu = "tactical"` is one of them.

| | Bias instability | Angular random walk | Off after 1 min | after 10 min | after 1 h |
|---|---|---|---|---|---|
| `Consumer` | 10 °/h | 0.3 °/√h | 1.8 km | 900 km | lost |
| `Industrial` | 5 °/h | 0.2 °/√h | 460 m | 400 km | lost |
| `Tactical` | 0.5 °/h | 0.1 °/√h | 28 m | 4.9 km | 310 km |
| `Navigation` | 0.001 °/h | 0.002 °/√h | 0.75 m | 70 m | 870 m |
| `Strategic` | 0.0001 °/h | 0.0005 °/√h | 0.06 m | 6.3 m | 130 m |

The last three columns are of an INS that starts without any error, lies still and has no other sensor. A barometer holds its height. They are the root
mean square of 40 runs. **A filter that has had GNSS does much better**, because by then it knows most of the bias.

![The Allan deviations of the five gyroscopes. The dots of the simulated ones lie on the lines that their numbers give](figures/imu_grades_allan.svg)

![The horizontal error against time for the five grades, both as powers of ten](figures/imu_grades_drift.svg)

An axis of a simulated IMU has white noise, a bias at the start, a random walk of that bias, a bias instability, a scale error and a
misalignment, and the gyroscope feels the specific force. **The mount doesn't shake**: `with_vibration` is a number of its own, and on
a real vehicle often the largest.

!!! warning "A filter doesn't know of scale errors unless you ask for it"

    In 300 runs of a consumer IMU on a vehicle that rolls from side to side, the squared error of the attitude was up to 47 times what the
    filter stated. With five times the noise it was still 19 times. It was 1 with a tactical IMU. The position was as wrong as stated until the fixes stopped.
    [A filter can learn these errors](navigation/imu-calibration.md), for about nine times the computing time.

## A receiver with satellites

With `sky`, the errors of a fix aren't drawn for north, east and down. Each satellite has errors of its range, and the fix is what a receiver
makes of them:

```rust
--8<-- "crates/strapdown-examples/examples/gnss_sky.rs:receivers"
```

![An hour of fixes. Errors that are new in every fix scatter around zero, those under an open sky wander, and those in a street jump by tens of metres](figures/gnss_sky.svg)

| 50 hours with other satellites each | Across, 50 % | 95 % | Height, 50 % | 95 % |
|---|---|---|---|---|
| new in every fix | 1.2 m | 2.4 m | 1.4 m | 3.9 m |
| open sky | 1.1 m | 2.4 m | 1.3 m | 4.2 m |
| street of 20 m between houses of 20 m | 4.4 m | 11.1 m | 11.6 m | 27.5 m |

The first two are of the same size. But a filter can average the first ones away, and not the second.

- **The satellites** are those of GPS, Galileo, GLONASS and BeiDou, on circular orbits.
- **What is wrong with a range** is the orbit and the clock, what a standard correction leaves of the delays in the ionosphere and the
  troposphere, reflected signals, and noise.
- **A street** hides low satellites, and lets some signals in by a detour off the houses. The receiver doesn't know, and states too small an error.

The GPS standard says that receivers of today are good to 3 m across and to 5 m in height, for 95 % of the time. We chose one of the numbers,
the slope of the ionosphere's error, to be near that. The street wasn't compared with recordings.

## Raw GNSS signals

`strapdown_physics::sensors::raw_gnss::RawGnss` produces one raw epoch at a time. Call
`receiver.epoch(simulator.time(), &simulator.true_state(), &faults)` beside the simulator's
sensor loop, after advancing it. Supply the antenna state if it is offset from the vehicle's
centre of mass. The raw receiver has its own schedule: call it only at the epochs you want,
with strictly increasing times. It allocates nothing and works on the microcontroller too.

Each `GnssEpoch` holds the visible satellites in stable slot order, their reception-time
Earth-fixed positions and velocities, and pseudorange, Doppler and accumulated carrier phase.
Phase is a typed angle: read `angle::revolution` for cycles. Positive Doppler means approach,
and is minus the derivative of phase in cycles per second. Satellite IDs are stable simulated
slots, rather than broadcast PRNs.

- `SimpleSignalModel::new(SignalErrors::default(), seed)` adds a receiver clock offset and
  drift, independent satellite clock offsets and drifts, residual ionosphere and troposphere
  delays, tracking noise, and integer carrier ambiguities. The defaults use the GPS L1 wavelength
  for every constellation. Ionosphere delays code and advances carrier; troposphere delays both.
- `GnssSignalModel` is the replaceable propagation and tracking interface. It receives geometry
  for one visible satellite and returns its observables and deviations, or no signal. A model
  from another crate can replace the simple one without changing the sky or the simulator.
- `SignalFault` adds a receiver-wide or satellite-specific outage, extra noise, or an unreported
  bias over `[start, end)`. Added noise increases reported variances. Overlapping noises add
  in variance, biases add directly, and outages win. The model still advances during an outage.
- `epoch.least_squares(approximate_position)` solves position and clock from code, then velocity
  and clock drift from Doppler. It uses the observations and known orbits, without truth or
  the simulated error components. Fewer than four satellites, unusable geometry or failure to
  converge return an error. Zero-noise signals are supported; the fix solver needs positive
  code and Doppler deviations. Velocity covariance includes a conservative first-order bound
  for uncertainty in the code-derived geometry and its correlation with Doppler errors.
  Carrier ambiguities are not resolved or used in this fix.

The same seeds and call sequence give the same bytes in the same build, including faults.
Streams 25 and 26 belong to the signal model and faults; existing sensors are unaffected.
As with the other sensors, changes to dependencies or their floating-point features can change
normal draws. Compare explicit fields when serialising, because native Rust structs have padding.

The uncertainty describes a single epoch. Satellite clocks and atmosphere residuals persist
between epochs and are independent between satellites; tracking noise is new in each epoch.
Clock and atmosphere errors correlate the three channels. Tests over 2,000 independent seeds
check position and velocity errors against the least-squares covariances at the start and after
600 seconds, including accumulated clock drift. Unreported bias faults can make a fix overconfident.

This reuses the circular sky and atmosphere mappings of the fix-level receiver, without another
dependency. It evaluates orbits at reception time and differentiates them over one second.
It omits signal transit time, Sagnac, relativity, multipath, acquisition, cycle slips and ambiguity
resolution. Ambiguities persist through outages and satellite rising/setting. It is a simple
signal simulator, not a broadcast-ephemeris or RF simulator. Raw epochs stay beside the simulator's
normal events; tightly coupled and ultratight INS fusion are separate work.

## A robot on wheels

`DifferentialRover` is a robot with two driven wheels. It has the same sensors and is a `Plant` too, but no forces: it goes
where its wheels roll. It can do without an IMU, and with a magnetometer it needs a
`magnetic_field`. Its ground can be [nowhere on the Earth](concepts/frames-and-units.md#nowhere-on-the-earth).
[Flat ground](navigation/flat-ground.md) has an example.

## A car

`Car` steers its front wheels, and each of its four tyres holds on to the ground only as well as the friction and the load on
it allow. It is an `Airframe` like the aircraft, so a `Simulator` gives it the same sensors. `Car::f1tenth()` has the numbers of
the small racing cars of F1TENTH:

```rust
--8<-- "crates/strapdown-examples/examples/car.rs:car"
```

It is told how far to steer, and how hard to push and to brake:

```rust
--8<-- "crates/strapdown-examples/examples/car.rs:step"
```

Here it steers by 10° at three speeds:

```bash
cargo run --release -p strapdown-examples --example car
```

```text
Its wheels point round a circle of 1.87 m.
speed           radius        across
1 m/s           1.90 m        0.05 g
3 m/s           2.06 m        0.43 g
6 m/s           4.30 m        0.82 g
```

![Three paths that turn to the right. At 1 and 3 m/s they are nearly the same circle. At 6 m/s the car goes much wider.](figures/car.svg)

At 6 m/s, the circle that its wheels point round would take 2 g. The tyres hold 1.05 g, so the front of the car slides and it
goes wide. The motor uses up some of the grip too, because it tries to keep the speed.

## An aircraft that takes off vertically

`QuadPlane` has the wing, the tail and the propeller of the Aerosonde, and four rotors that lift it. It starts and lands on the
rotors and flies on its wing in between. The hard part is the change from one to the other, where the wing is stalled, so its forces hold for air
from every direction.

```rust
--8<-- "crates/strapdown-examples/src/quad_plane.rs:world"
```

Here a small controller, which knows the true state, takes it up to 40 m, flies away at 25 m/s, and comes back to a hover:

```bash
cargo run --release -p strapdown-examples --example quad_plane
```

```text
 time   height   airspeed  nose up    on rotors
 19 s   39.9 m    0.0 m/s     0.0°        100 %
 23 s   40.2 m   14.1 m/s     0.6°         77 %
 26 s   36.9 m   23.9 m/s     5.8°          0 %
 30 s   40.9 m   26.2 m/s     3.9°          0 %
 55 s   40.0 m   24.9 m/s     4.6°          0 %
 62 s   42.1 m   20.5 m/s     2.4°         57 %
 66 s   40.5 m   16.0 m/s     0.3°         76 %
 72 s   39.7 m   11.2 m/s     1.7°         88 %
 85 s   39.7 m   -0.3 m/s    -1.6°        101 %
105 s   10.2 m    0.2 m/s    -0.0°         98 %
134 s    0.0 m    0.0 m/s    -0.0°          0 %
in the air, a step of 1 ms never changed the force by more than 0.0058 g
```

![The height stays near 40 m, while the airspeed goes up to 25 m/s and back. Meanwhile the weight goes over from the rotors to the wing and back.](figures/quad_plane.svg)

**In a descent, its rotors lift as in a hover.** The propeller has no numbers for air that comes from below, so the model takes it for
still. A real rotor changes its lift there and can sink into its own wash. The landing above is slow, at half a metre per second, but don't use this
model to find out how fast an aircraft can come down.

The wing, the motors and the propellers have published numbers. **Where the rotors are and what they weigh is our choice**, and no real
aircraft was measured for it.

## A closed loop

This x500 is in the air in a wind of 5 m/s:

```rust
--8<-- "crates/strapdown-examples/src/hover.rs:world"
```

An `Ins` estimates where it is, and a small controller holds it there:

```rust
--8<-- "crates/strapdown-examples/src/hover.rs:loop"
```

```bash
cargo run --release -p strapdown-examples --example hover
```

```text
15 s: 1.46 m from its place
30 s: 0.55 m from its place
45 s: 0.30 m from its place
60 s: 0.52 m from its place
```

The controller never sees the true state. Its fixes are off by 1.5 m to the north and to the east. It is as simple as one can
be that holds a quadrotor in the wind, and there to show the loop.

## Nowhere on the Earth

A vehicle can also be simulated in a room, which has a floor but no latitude. `Earth::local()` says so: gravity is 9.80665 m/s²
everywhere, and nothing turns. The place to start from is then so far north and east of the origin of the room:

```rust
--8<-- "crates/strapdown-examples/examples/room.rs:world"
```

`FlightDynamics::afloat` does the same for a boat, such as in a pool, and `Waves::on_plane` makes waves there. A GNSS receiver has
nothing to receive in a room, so the simulator refuses it. [In a room](navigation/room.md) has a navigator to go with it.

## A boat

`Boat` has two hulls, and steers with its two propellers. It is an `Airframe` too, and carries the same sensors.
`Boat::otter()` is the Otter of Maritime Robotics, 2 m long, with the model and the numbers of T. I. Fossen's
[Python Vehicle Simulator](https://github.com/cybergalactic/PythonVehicleSimulator), which has an MIT licence. It floats on `Water`:

```rust
--8<-- "crates/strapdown-examples/examples/boat.rs:boat"
```

It is told how fast to turn its propellers:

```rust
--8<-- "crates/strapdown-examples/examples/boat.rs:step"
```

Here the left one is the faster one, once in still water and once in a current:

```bash
cargo run --release -p strapdown-examples --example boat
```

```text
in 40 s, it was never more than 0.7 cm from the published model
a current of 0.5 m/s to the east took it 19.6 m along
```

![The boat goes round a circle of 16 m in still water, on the dots of the published model. In the current, the circle becomes a row of loops to the east.](figures/boat.svg)

To start a program that has to align its navigation first, hold the boat still with `.moored()`. `launch` lets go of it.

- **One thing is not as published.** The published model counts the 25 kg of load twice, and because of that sails off at 8 cm/s with its
  propellers stopped. Ours lies still, and is compared with the published model without the second count.
- **It doesn't hold its course by itself.** With both propellers at the same speed, it ends up in a circle. The published one does too.
- **The model was checked against another model**, not against a real boat.

`Waves::new` makes a sea of 12 waves that all go the same way. The boat goes up and down with them, leans with their slope, and is
pushed to and fro. That part isn't in the published model, so there was nothing to check it against.

## How it was checked

NASA has published what six flight simulators compute for ten simple flights of a ball or a brick. strapdown's flies all
ten, and stays within 1.4 mm of one of the six, called simulator 04.

**Read that with care.** The six differ from each other by much more, and NASA doesn't say which one is right. We chose 04
before the simulator was written, because a prototype came closest to it. And the ten cases have no vehicle in them that
is controlled. [The full comparison](https://github.com/jbrodovsky/strapdown-rs/blob/main/crates/strapdown-physics/NASA.md) has every number.

## What is left out

- The multirotor: the drag of its body, the density of the air, gyroscopic torques of the rotors.
- The aircraft: the air that the propeller blows over the tail.
- The aircraft with rotors: the air that they blow over the wing, and the drag of rotors that stand still.
- The car: the drag of the air, what it takes to roll, and wheels that spin up.
- The boat: the wind on what is above the water, capsizing, and waves that are short compared to it.
- The ground: anything smaller than the vehicle, such as a kerb or a stone. It is one plane below the vehicle at a time. A
  hard landing breaks nothing.
- A battery, and motors that fail.
- The IMU: temperature, and a bias from vibration.
- The fix-level receiver: its own filter, which smooths the fixes of real ones, loss of lock, carrier phase, and jamming.
  The optional raw-signal receiver above supplies carrier phase, but does not model tracking loops or jamming.

A controller that flies here hasn't flown. It has only passed the first test.
