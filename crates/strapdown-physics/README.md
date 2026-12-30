# strapdown-physics

Exactly known motion, simulated sensors and simulated vehicles, for testing navigation and control. `no_std`.

This crate is part of strapdown v2, which is in development on the `v2` branch of
[strapdown-rs](https://github.com/jbrodovsky/strapdown-rs). It has:

- motion prescribed on a local tangent plane (`Trajectory`, with `Stationary`, `StopAndGo` and `Weave`);
- `PrescribedMotion`, which places it on the Earth and returns the true navigation state, the true
  angular rate and the increments a perfect IMU would report;
- `SimulatedSensors`, which adds IMU noise, biases and saturation (`ImuErrors`, with the BMI088's
  datasheet values) and GNSS fixes with noise, errors that last, gaps and a lever arm (`GnssErrors`), and produces sensor
  events from a seed, with the true state behind each;
- `SensorSuite`, the sensors of a vehicle that a simulator flies: the same IMU and receiver, whose
  fixes can come late here, and a barometer, a magnetometer, an airspeed sensor and a downward range
  finder. Each of those four has noise, a bias that drifts, a limit and a delay (`BaroErrors`,
  `MagErrors`, `AirspeedErrors`, `RangeErrors`). Every sensor has its own random numbers, so adding
  one leaves what the others report unchanged.
- `FlightDynamics`, a rigid body with six degrees of freedom that moves by the forces and torques of an
  `Airframe`. Its true state is a `BodyState`, and it returns the increments of a perfect IMU. There are five
  airframes, and any other you write yourself:
  - `Multirotor`, with four rotors that lag, push and drag, and the numbers of PX4's x500;
  - `Aerosonde`, a fixed-wing aircraft of 11 kg that stalls, with a propeller and its motor, from published
    numbers;
  - `QuadPlane`, which is the Aerosonde with four rotors to take off and land vertically. It has forces for air from
    every direction, though its rotors take a descent for a hover;
  - `Car`, which steers its front wheels, and whose tyres slide when they are asked for more than their grip;
  - `Boat`, which floats and steers with two propellers. Its model and the numbers of the Otter are from T. I. Fossen's
    [Python Vehicle Simulator](https://github.com/cybergalactic/PythonVehicleSimulator), Copyright (c) 2018 The Python
    Packaging Authority, [MIT licence](LICENSE-PythonVehicleSimulator);

  An `Airframe` states its mass, forces and torques for its present `Conditions`: how the body moves, the air around it and
  the ground below it. It can have states of its own, such as the fuel on board, and its mass can change with them. Its
  contact points stay where they are relative to the centre of mass;
- `Ground`, flat and with friction, on which such a body can stand, land and slide. It touches the ground with the
  `ContactPoint`s of its `Airframe`. It can start at rest there, and says when it touched down, and how;
- `Water`, salty or fresh, with a current and with `Waves`, for an airframe that floats;
- `Launcher`, a rail that brings a fixed-wing aircraft up to flying speed. The aircraft lies still on it until it is
  launched;
- `Environment`, with what is around that body: gravity and air (`Earth`), wind that is steady, changes with
  the height or has gusts (`Wind`), and the magnetic field. `Earth::local` is for a room, a hall or a pool that is nowhere on the Earth;
- `Simulator`, which joins `FlightDynamics` and `SensorSuite` into one vehicle that flies. It implements
  `strapdown::Plant`: it gives sensor events and takes commands, so an autopilot can fly it. The `hover` program
  in `strapdown-examples` has the smallest one that does. It is also a `SimulatedPlant`, which tells a test or a
  world of several vehicles the true state;
- `Seed`, the number of a run and the `VehicleId` of a vehicle in it. Vehicles of the same run have sensor errors and
  gusts that don't depend on each other. For a single vehicle, use `Seed::single`. All true states are in the same
  Earth-fixed frame, so the distance between two vehicles is the difference of their positions.

NASA has compared six flight simulators on the same simple flights. In ten of these, each 30 s long,
`FlightDynamics` stays within 1.4 mm of the simulator that it agrees with best. [NASA.md](NASA.md) has the results,
also against the other five, and how to repeat them.

`SimulatedSensors` has no delays: a fix is available as soon as it is measured. The crate's tests
check the mechanization against the exact motion, and the filter's stated uncertainty against its
real error over 100 simulated runs.

```rust
use strapdown::uom::si::f64::{Angle, Length};
use strapdown::uom::si::{angle, length};
use strapdown::{Geodetic, LatitudeLongitude, Micros};
use strapdown_physics::{PrescribedMotion, Weave};

fn main() -> Result<(), strapdown::NavError> {
    let start = Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(45.0),
            longitude: Angle::new::<angle::degree>(10.0),
        },
        Length::new::<length::meter>(100.0),
    )?;
    let flight = PrescribedMotion::new(start, Weave::default());
    let sample = flight.increment(Micros(0), Micros(10_000));
    assert_eq!(sample.interval, Micros(10_000));
    Ok(())
}
```

Licensed under either Apache-2.0 or MIT, at your option.
