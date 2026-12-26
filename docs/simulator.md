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
| Ground | flat, with friction. `Launcher` throws an aircraft |
| Water | salty or fresh, with a current and with waves of a chosen height and period |
| Sensors | IMU, GNSS, barometer, magnetometer, airspeed, range finder, odometry, motion capture. Each has noise and, but for the IMU, a delay. Most have a bias and a limit. The errors of the receiver can last, and it can have gaps |

## Sensors that can be bought

So that a simulation can start from a real part and not from made-up numbers:

| | Part | From its datasheet |
|---|---|---|
| `ImuModel::Lsm6dso` | ST LSM6DSO, as in phones | 80 µg/√Hz, 3.8 mdps/√Hz |
| `ImuModel::Icm42688p` | TDK ICM-42688-P, as in autopilots | 70 µg/√Hz, 2.8 mdps/√Hz |
| `ImuModel::Bmi088` | Bosch BMI088, as in autopilots | 175 µg/√Hz, 14 mdps/√Hz |
| `ImuModel::Adis16495` | Analog Devices ADIS16495-2, tactical grade | 17 µg/√Hz, 2.2 mdps/√Hz |
| `GnssErrors::zed_f9p_rtk()` | u-blox ZED-F9P with an RTK fix | 1 cm for half of the fixes, 8 a second |
| `BaroErrors::bmp388()` | Bosch BMP388, set up for a drone | 1.3 Pa of noise, 50 Pa of bias |
| `MagErrors::rm3100()` | PNI RM3100 | 15 nT of noise |

`ImuModel::errors()` has the noise and the range, and `uncalibrated()` also the offsets that the part has when it comes from the shop.
Each says in its documentation which datasheet its numbers are from, and in which conditions they hold.

**What a datasheet leaves out is left out here, too.** No walk of the bias is set, because the datasheets don't give one.

## A robot on wheels

`DifferentialRover` is a robot with two driven wheels. It has the same sensors and is a `Plant` too, but no forces: it goes
where its wheels roll. It can do without an IMU, and with a magnetometer it needs a
`magnetic_field`. [Flat ground](navigation/flat-ground.md) has an example.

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
is controlled. [The full comparison](https://github.com/jbrodovsky/strapdown-rs/blob/v2/crates/strapdown-physics/NASA.md) has every number.

## What is left out

- The multirotor: the drag of its body, the density of the air, gyroscopic torques of the rotors.
- The aircraft: the air that the propeller blows over the tail.
- The aircraft with rotors: the air that they blow over the wing, and the drag of rotors that stand still.
- The car: the drag of the air, what it takes to roll, and wheels that spin up.
- The boat: the wind on what is above the water, capsizing, and waves that are short compared to it.
- The ground: anything that isn't flat. A hard landing breaks nothing.
- A battery, and motors that fail.

A controller that flies here hasn't flown. It has only passed the first test.
