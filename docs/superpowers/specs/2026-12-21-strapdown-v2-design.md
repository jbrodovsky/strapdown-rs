# strapdown v2.0: design

Status: approved by James on 2026-12-21.

> **Changed on 2026-12-24:** James split the autopilot off. `strapdown-autopilot`, `strapdown-msgs`, and the `fly` and
> `plan` commands of `strapdown-cli` are now in a repository of their own, Brant. strapdown keeps the navigation, the
> simulator, `import` and `replay`. What this document says about flight, missions, failsafes and the demo is
> Brant's, and the tests that it names for them are there. The text below is as it was, to keep the reasons.

Choices James made are listed under [Decisions](#decisions). Everything marked **(my call)** was filled in while writing and can be overruled. Numbers called "prototype" come from throwaway experiments run for this plan; they show that something is feasible and are not promises.

## What v2.0 is

strapdown v2.0 is a toolkit of navigation and autopilot parts, plus one demo: a single validated choice of parts and settings. In simulation, a multirotor and a fixed-wing aircraft each fly the same complete mission: **take off, go to a waypoint, loiter, return and land**. The same navigation code also replays recorded inertial and GNSS data.

The general algorithms stay in James's other crates. `estimate` does state estimation, `regulate` does control and `orientate` does guidance. The third-party `pathfinding` crate does graph search. strapdown supplies what those crates deliberately leave out: Earth and frame models, inertial navigation, sensor and vehicle models, and the wiring.

**Why build it.** It shows that independent, published crates can be assembled into a working autopilot. PX4 and Lapwing keep their estimators and controllers inside the autopilot itself. Lapwing's core is well separated from its runtime, and its navigation filter is already its own crate (`fusion-nav`), but about 21,000 lines of its control, guidance, estimation and mixing code are written around its own types. The fair claim is: "our algorithms are independent, published crates; theirs belong to one autopilot."

## Goals

v2.0 sets out to beat Lapwing and PX4 on four things:

1. **Swappable parts.** This is the main one. You can change the estimator, controller, guidance law, vehicle or sensor source without touching the others.
2. **No general algorithms in strapdown.** A missing algorithm is added to `estimate`, `regulate` or `orientate`. Applications, such as building an INS from a filter, belong in strapdown.
3. **Head-to-head navigation.** The same recordings run through strapdown, `fusion-nav` and PX4's EKF2, with accuracy and consistency published whoever wins.
4. **A proven simulator.** It passes the NASA reference cases for six-degree-of-freedom simulation.



### Not in v2.0

- VTOL, autotuning, a ground station, and joystick or radio-control flying.
- v1's GNSS fault scenarios on recordings. Outages in closed-loop simulation are included because the failsafes need them.
- Barometer, magnetometer and map aiding on recordings. The event stream leaves room for them.
- Swapping parts in flight.
- Running on a real board **(my call; see [Microcontroller](#microcontroller-and-linux))**.
- Runway take-off and wheeled landing. The fixed-wing uses a launcher and lands on its belly **(my call)**.

### What would make it a failure

- A part that compiles in a slot is presented as working when nobody has flown it. In the prototype, a basic particle filter compiled and then drifted 369 m.
- The framework becomes the thing people see, and the three crates disappear behind it.
- An estimator, controller or path law gets written in strapdown because that was quicker.

## Decisions

| Topic | James's decision |
|---|---|
| Compatibility | v1's design can be dropped. Breaking changes are intended, with no compatibility shims |
| Vehicles | Vehicle-agnostic, proven with a multirotor and a fixed-wing |
| Navigation frame | Native ECEF, with conversions to the local-level and local tangent frames |
| Target | Desktop first, then split between a microcontroller and Linux |
| Physics | Our own Rust 6DOF simulator, replaceable |
| Recordings | Replay recorded IMU data and fuse the GNSS. The interface may change |
| Boundary | Applications in strapdown; filter variants, NIS/NEES and health checks in `estimate` |
| Swapping | In code and from a config file |
| Demo mission | "We'll validate and demo this with a take-off, go to waypoint, loiter, return, and land mission." Take-off and landing are required, for both vehicles |
| Architecture | "We build a toolkit of options and the demo is one validated selection and configuration" |
| Microcontroller | "Could use something like Copper-rs": a suggestion, assessed below |

## Approaches considered

| | A. One autopilot with slots | B. Modules passing messages | C. Toolkit with one loop per vehicle |
|---|---|---|---|
| Swap EKF for UKF | Change a constructor | Change config | Edit each loop |
| Add a vehicle | Write its control part | Write modules and wire them up | Write a whole loop |
| Replay runs the flight code | Yes | Yes, if message order is preserved | Yes, per vehicle |
| Likely failure | Slots drawn in the wrong place | Timing and ordering bugs | Loops drift apart |

**Picked: a combination.** Every part works on its own (from C). One standard autopilot assembles them (from A). Messages exist only on the link between the microcontroller and Linux (from B). Swapping in flight is the only need that would have required B throughout, and James didn't ask for it.

## Design

### Crates

| Crate | Contents | `no_std` |
|---|---|---|
| `strapdown` | Frames, units, Earth model, ECEF mechanization, measurement models, INS, sensor events | Yes |
| `strapdown-autopilot` | Vehicles, guidance-to-control conversions, modes, failsafes, `Autopilot` | Yes |
| `strapdown-msgs` | Messages for the microcontroller/Linux link, with a protocol version | Yes |
| `strapdown-physics` | 6DOF simulator, sensor models, environment | Yes |
| `strapdown-cli` | The `strapdown` program: replay, fly, import, config files, logs, route planning | No |

The split is **my call**. It lets someone use the INS without pulling in any control code. `strapdown` re-exports `estimate`, `nalgebra` and `uom`, and `strapdown-autopilot` also re-exports `regulate` and `orientate`, so users get matching versions.

All five start on nalgebra 0.35, Rust 1.100, edition 2024 and `rand_core` 0.10, matching the three sibling crates.

### Frames and numbers

| Frame | Origin and axes | Used for |
|---|---|---|
| `Ecef` | Earth's centre, Earth-fixed | Mechanization and filter state |
| `Ned` | The vehicle, moving; geodetic north, east, down | Velocity output, wind, heading, tilt |
| `Ltp` | A fixed point set at arming; north, east, down there | Guidance and control positions |
| `Body` | The vehicle; forward, right, down. In a log from an IMU whose mounting isn't known, such as a phone's, the IMU's own axes | IMU, lever arms, control |

- Vectors carry their frame and what they measure in the type, as in `Vec3<Ecef, Position>`, and rotations carry both of their frames, through a small in-house wrapper over nalgebra. Only the products that navigation uses exist, such as velocity times time. What `estimate` calculates with stays untyped: the filter's covariance, the tangent vectors of a state, and each model's noise, Jacobian and predicted velocity. These are in SI units.
- **Every public number says its unit.** v1 mixed up degrees and radians more than once, so James set this rule on 2026-12-22. A public argument, field or result that has a unit has a type that says so: `uom` for a number, `Vec3<Frame, Quantity>` for a vector, `Covariance<Frame, Quantity, D>` for a covariance, the types in `strapdown::noise` for a density. A bare number is for ratios and counts, or where the name says the unit, as in `si` and `as_seconds`. In a config file, a log or a flag, the unit is in the name. Inside a function the maths may use plain SI numbers. Import modules of units, not units: a unit is a value too, and gets in the way of a variable of its name.
- **What a type can't say has a name, and is checked.** A vector is made by a constructor that names the axes of its numbers: `Vec3::north_east_down`, `forward_right_down`, `imu_axes` or `earth_fixed`. Roll, pitch and heading are the fields of a `RollPitchHeading`, and latitude and longitude those of a `LatitudeLongitude`, so they can't be swapped. A `Geodetic` is checked when it is made, since many functions take one. Settings with named fields are checked by the one constructor that reads them, such as an `InsConfig` by `Ins::new`, and a GNSS fix by `Ins::handle`.
- **Height always comes from the ellipsoid**, never from `Ltp` down. The flat plane is 7.8 m off at 10 km and 785 m off at 100 km.
- Position, velocity and attitude are stored in `f64`. The error state and the filter's covariance are generic over `f32` and `f64`. An `f32` ECEF position has 0.5 m spacing, and the prototype filter failed with it.
- `sin`, `cos` and similar go through `libm` everywhere, so desktop and microcontroller builds can be compared.

### Time and sensor events

Time is a `Micros(u64)` counted from the start of the run, and it is always passed in. A length of time in the maths is `uom`'s `Time`, which `Micros::as_time` gives. No crate except `strapdown-cli` reads a clock.

Every sensor source produces the same time-stamped events:

```rust
pub struct SensorEvent {
    pub measured_at: Micros,    // when the measurement was valid
    pub available_at: Micros,   // when the navigator could first use it
    pub sample: SensorSample,
}

pub enum SensorSample {
    Imu(ImuIncrement),          // delta angle, delta velocity, interval
    ImuGap { until: Micros },   // an explicit gap, never one long interval
    Gnss(GnssFix),              // position and velocity, with covariance
    Baro(BaroSample),           // these four are the reading and the sigma of its noise
    Mag(MagSample),
    Airspeed(AirspeedSample),   // a dynamic pressure, for the fixed-wing's control and not for the filter
    Range(RangeSample),         // for the fixed-wing's landing flare, not for the filter either
}
```

This is the main swap point. Recordings, the simulator and later real hardware differ only in who produces events.

### The five parts

| Part | What it does | In the code | Choices tested for 2.0 |
|---|---|---|---|
| Sensor source | Produces events | `SensorSource`, and `Plant` if it takes commands | Simulator, recording |
| Estimator | Turns events into a navigation solution | `Estimator` | EKF, UKF |
| Path law | Turns a place beside a path into a course | `CourseLaw`: any `orientate` law with these types | `VectorField`, `LineOfSight`, `IntegralLineOfSight`, `PurePursuit` |
| Attitude law | Turns a wanted attitude into torque | `AttitudeLaw`: any `regulate` controller with these types | Geometric, PID |
| Vehicle | Turns a command into wanted attitude and thrust, then torque and thrust into actuator settings | `Vehicle`, and `FromPath` for its command | Multirotor, fixed-wing |

These are the interfaces between them, after both vehicles have flown (stage 2). The two for laws are shortened: the numbers are `f64`, and both also have a `reset`.

```rust
pub trait SensorSource {
    type Error;
    fn next(&mut self) -> Result<Option<SensorEvent>, Self::Error>;
}

/// A simulator is a source that also accepts commands. A recording is not,
/// so closing a control loop around a recording does not compile.
pub trait Plant: SensorSource {
    type Actuators;
    /// From the present time on. To allow for computing time, advance first.
    fn command(&mut self, actuators: &Self::Actuators) -> Result<(), Self::Error>;
    fn advance(&mut self, until: Micros) -> Result<(), Self::Error>;
}

pub trait Estimator {
    /// `report` is called once per measurement when the filter has finished with it, with its NIS
    /// and whether it was gated. For a late measurement that can be during a later call.
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport))
        -> Result<(), NavError>;
    fn solution(&self) -> NavSolution;   // the state and its uncertainty
}

/// Every law with these three types has this trait already. There is nothing to implement.
pub trait CourseLaw: Guidance<State = PathState, Setpoint = CourseSetpoint> {}

pub trait AttitudeLaw: Controller<Setpoint = AttitudeReference, Measurement = AttitudeState, Output = Vector3> {
    /// Stops the integrals that would ask for still more of the torque that the actuators can't give.
    fn hold_integrals(&mut self, missing: &Vec3<Body, TorqueVector>) {}   // for a law without integrals
}

pub trait Vehicle {
    type Command;      // what this class of vehicle can follow
    type Actuators: Copy;
    fn attitude_and_thrust(&mut self, command: &Self::Command, now: &FlightState, elapsed: Time)
        -> Result<AttitudeThrust, ControlFault>;
    fn allocate(&mut self, demand: &TorqueThrust, now: &FlightState)
        -> Result<Allocated<Self::Actuators>, ControlFault>;   // also reports the torque that is missing
    fn max_course_rate(&self, speed: Velocity, height: Length)
        -> Result<AngularVelocity, ControlFault>;   // how fast a path may turn it
    fn check_airspeed(&self, now: &FlightState) -> Result<(), ControlFault> { Ok(()) }   // for the status
}

/// Makes a vehicle's command from what the path asks for.
pub trait FromPath {
    fn from_path(setpoint: &PathSetpoint, now: &FlightState) -> Self;
}
```

`Ins<F>` is the standard estimator. It holds any `estimate` filter that accepts our process and measurement models, so EKF to UKF is one constructor:

```rust
let ins = Ins::new(Ukf::new(start, covariance)?, start_time, config)?;   // was Ekf::new(...)
```

**Guidance and control meet at a command type each vehicle declares.** A multirotor follows position, velocity and acceleration. A fixed-wing follows course, airspeed and height. One path follower wraps any path law, and `FromPath` makes either command from its setpoint; a vehicle whose command has no `FromPath` can't be put into the autopilot. Below that, both vehicles share one type, attitude plus thrust. That level works for both because a fixed-wing gets its lift from attitude and airspeed, not from an actuator.

#### What flying both vehicles changed

This was the riskiest interface in the design, because the prototype was wired for a multirotor. **All 32 combinations now fly** a line, a turn into a climb and an orbit, in wind with moderate gusts, on the estimated state. Over 40 seeds, 1276 of the 1280 flights stayed within 2 m RMS (multirotor) or 2.9 m (fixed-wing) of every leg. The other four are one seed on the orbit, 3.05 m off. The test in CI flies three seeds of each.

| RMS distance from the leg: median over 40 seeds, for the best and the worst combination; largest of all | Line | Turn into a climb | Orbit |
|---|---|---|---|
| x500 at 5 m/s, in 5 m/s of wind | 0.48 m; 1.06 m | 0.61 to 0.62 m; 1.18 m | 0.36 m; 0.57 m |
| Aerosonde at 25 m/s, in 6.25 m/s of wind | 0.61 to 0.75 m; 1.37 m | 0.60 to 1.09 m; 1.70 m | 1.16 to 2.04 m; 3.05 m |

What the first sketches had wrong:

- **A path setpoint needs two courses:** the one that the law steers, and that of the leg itself. A multirotor that takes the law's course for its velocity swings across the leg with `PurePursuit`, whose course is the vehicle's own.
- **Following a leg isn't all that a vehicle does.** It can also be given a command directly, which is how a multirotor hovers.
- **How fast a path may turn is up to the vehicle, at the speed and the height of the leg.** One number for the whole flight made a slow, tight orbit impossible because of a fast line after it. In thin air a wing turns less tightly: at 28 m/s, the least radius for an Aerosonde is 42.4 m at sea level and 71.9 m in 4 km. Of a leg that climbs or descends, the highest point counts.
- **An orbit ends after a number of turns**, or goes on for ever. The path follower counts them. Before that, each program had to count for itself.
- **An airspeed that is missing or not believed is no failure of a part**, since a fixed-wing flies on without it. So it needs a place of its own in the status, which only the vehicle can fill. Not believed is what no steady flight has: less than 60 % of the stall speed, and more than in the steepest dive with full throttle, which is less in thin air. The second is how a pitot tube reads that has frozen shut in a climb. A wrong reading in between isn't noticed yet.
- **Only missing torque is reported.** Missing thrust concerns the vehicle's own integrals and nobody else.

The parts can be swapped alone, **but their settings depend on each other**: an attitude law has to be fast enough for the vehicle, and how far ahead a path law aims depends on the vehicle and its speed. The settings that were flown are in the modules `x500` and `aerosonde`.

#### Parts of one's own

| Part | Lines of code | Example |
|---|---|---|
| Path law | 13 | docs of `CourseLaw` |
| Attitude law | 21 | docs of `AttitudeLaw` |
| Vehicle | 59 | docs of `Vehicle`, flown in the closed-loop tests |
| Estimator from scratch: passes on what someone else knows | 9 | `own_estimators.rs`, in the closed-loop tests |
| Estimator that wraps an `Ins` | 22 | the same |
| Filter with a process model of its own, run by an `Ins` | 38 | the same |
| Measurement with a model of its own, fused by an `Ins` | 42 | `BeaconRange` in `strapdown-examples` |

**`Ins` has no type parameter for the process model.** A filter of one's own can do all that such a parameter could: it does what it likes in its prediction, and hands everything else to the filter inside. The `Ins` doesn't notice, and goes on with the gates, the gaps and the split at a fix. A parameter would show up in every type that names an `Ins`, for something that few need. Other states take an `Estimator` of one's own either way, because a measurement model depends on them too. The 38 lines are mostly the three traits that hand things on.

#### Measurements from outside

A source that this library doesn't know, such as a map, a camera or a beacon, has two ways in **(my call)**:

- **As a fix with a label.** `SensorSample::Position` and `SensorSample::Velocity` carry a `SourceId`, a covariance and a lever arm of their own. They are plain events, so every `Estimator` can take them and a log holds them. They are not passed off as GNSS: a report names the source, and they have gates apart from those of GNSS that only reject. With GNSS's way back, a wrong map could force out a good receiver. A position that the caller marks as a reference does have that way back, because a vehicle may have no GNSS, or a source that deserves more trust.
- **As a `CustomMeasurement`**, for what is no position or velocity. Another crate writes the model, and gives `Ins::handle_custom` the measurement. The `Ins` evaluates the model at the time of the measurement, so that it can wait, and can be replayed once late measurements are in ([#450](https://github.com/jbrodovsky/strapdown-rs/issues/450)). It has the same gates and reports.

**This is a type parameter of `Ins`, unlike the process model.** A filter of one's own can't do it: the measurement has to wait in the `Ins` until the IMU data cover it, and so its type has to be known there. A function that fuses at once would need neither, but couldn't split an IMU interval or replay. The parameter has a default, `NoCustom`, so that `Ins<F, T, E, N>` and `Ins::new` stay as they were.

What it costs who doesn't use it: an `Ins` with 15 states in `f64` grew from 5.2 to 7.9 kB, nearly all of it for the four positions and four velocities that can wait, and `Ins::new` works out six more limits. An IMU sample looks through 25 places for measurements that wait, instead of 13.

What it leaves out: the state has no copy of an earlier one, so how far a camera moved between two images goes in only as a mean velocity. A custom measurement has no states for a bias of its own.

#### Flat ground

Added on 2026-12-24, when James asked for vehicles on a plane that presume no sensor but one that shows motion.

- **`PlanarNavigator` is an estimator of its own, not a mode of `Ins` (my call).** An `Ins` needs an IMU to go on at all. A robot with wheel encoders has none, and one whose IMU fails should go on with its wheels. So the filter goes on by itself with a model of constant acceleration that dies away, and an IMU is one more measurement. Its price is a little accuracy where the IMU is good, and a setting that says how briskly the vehicle moves.
- **The seam is `Estimator`.** An autopilot takes either. The trait has two new methods with a default, so that nothing changes for `Ins`: `advance(now)`, which moves the solution to the present and fails once nothing shows the motion, and `rate()`, for estimators that know the turn rate without a gyroscope.
- **Eleven states, `f64`, and always an EKF (my call).** A state in the plane has no attitude that needs a manifold, and the heading is a plain number that counts whole turns.
- **Late fixes cost the same as others.** The navigator remembers its way over the last half second. A position from then is one of a point beside the vehicle now, and a speed from then is one of now less what the vehicle has gained since. What late readings and fixes corrected doesn't count as gained. So it needs no replay, unlike [#450](https://github.com/jbrodovsky/strapdown-rs/issues/450) for the `Ins`.
- **Every position, heading and velocity has a way back through its gate, not only GNSS.** Odometry is no reference. When the wheels have slipped or somebody has carried the robot away, a source other than GNSS is usually all that says so. A rejection makes the filter less sure of the position and the heading, without their correlations with the rest: with these, a robot that was carried 5 m seemed to have turned by up to 100 degrees, and took 10 s to get over it.
- **The rover rolls and never slips (my call).** A simulator with tyres is for vehicles at speeds where they matter ([#510](https://github.com/jbrodovsky/strapdown-rs/issues/510)).

What it leaves out: slopes, bumps, a bias of the odometry's scale as a state, and maps.

#### A room in three dimensions

Added on 2026-12-28.

- **`LocalNavigator` is an estimator of its own, not a setting of `Ins`.** An `Ins` needs a latitude for its solution, its covariance along north, east and down, and for its barometer, its stops and its start. All of these would have to ask where they are. The two share what is the same: the mechanization and its Jacobian, the noise, the gates and the way across a gap. The first two are written once for any surroundings, and on the Earth they give the same bits as before.
- **Sixteen states, `f64`, and always an EKF.** The barometer is always there, and its first reading sets its zero.
- **For a late fix, the filter goes back,** unlike on flat ground. To compare the fix with where the vehicle was then, without going back, leaves out the noise of the IMU since then and what has been learned of its biases. The filter was then far too sure of itself after a gap in the IMU data (a NEES of 91 instead of 6), and rejected 64 % of good fixes that were 400 ms late while the biases were unknown. `estimate`'s `Rollback` would store the filter for each of its steps, and so take several times the memory. This one stores it every 50 ms and repeats a little more. The filter goes through the very steps that are stored, with the same stops, so that a repetition without a new measurement gives the same filter to the last bit. When the two were cut differently, vibration changed the speed by up to 0.6 m/s. It costs 103 kB.
- **A source without a height says so with an infinite deviation along down,** so that no event had to change. An `Ins` still refuses it.
- **The simulator has a local Earth** that doesn't turn, with standard gravity. A start says which of the two it is on, and it is an error if that isn't the one of the environment.

What it leaves out: magnetometers, odometry and floors that aren't level.

### The standard autopilot

```rust
let mut autopilot = Autopilot::new(ins, PathFollower::new(path_law), attitude_law, vehicle, config)?;
autopilot.follow(leg, speed)?;            // or autopilot.command(command), which needs no leg
let output = autopilot.step(now, &events, &mut |report| { /* one measurement */ });
```

`step` is an ordinary synchronous function: no threads, `async`, allocation, clock or I/O. It runs once per IMU sample, and a clock goes on calling it while no sample comes. Its order is always this:

1. Handle sensor events, oldest first. A lost IMU sample goes to the estimator as a gap, and the estimator bridges it.
2. Follow the path and produce the vehicle's command, unless one was given.
3. Vehicle: command to attitude and thrust.
4. Attitude law: attitude to torque.
5. Vehicle: torque and thrust to actuators. The attitude law hears what torque is missing.

- Arming, mode and failsafes come with stage 3, in a commander around the autopilot. It decides before each step, from the state and the status of the last one, what the autopilot follows or holds next.
- Steps 2 and 3 are slower than the others: they run with every few IMU samples.
- `step` always returns actuator settings and a status, never an error **(my call)**. A fault in a part becomes a status the failsafe logic acts on, because an autopilot can't stop producing outputs.
- Anyone who wants a different loop can call the parts directly.

### Navigation

- **Mechanization:** ECEF, with coning and sculling corrections and gravity evaluated at the interval midpoint. In a simulated 10-minute manoeuvre at 100 Hz, that cut peak position error from 4.4 m to 0.11 m.
- **Gravity:** J2 plus the centrifugal term.
- **State:** position, velocity, attitude, accelerometer bias and gyro bias (15 error states), plus a compile-time choice of extra ones: none, one for the bias of the barometer, or that and three for the bias of the magnetometer. Flight uses all four. The public interface has them by name and with units.
- **Attitude error:** in ECEF axes, `So3<_, Left>` in `estimate` **(my call)**. It matches Groves' published matrices, so the Jacobians can be checked line by line. The prototype used body axes, so its Jacobians don't carry over.
- **Rates:** the mechanization runs on every IMU sample. The filter is predicted on increments combined over about 10 ms, and the full-rate output is the mechanization run forward from the last filter state **(my call)**. This needs no change in `estimate`.
- **Gaps in the IMU data:** filled with samples made up from the two around the gap. They are trusted less, the longer the gap, the faster the vehicle turned and accelerated, and the noisier those two samples. If the tilt is uncertain by more than 5° after a gap, as after about 0.1 s in a hard turn, the application has to start afresh. No filter can know of a motion that begins and ends inside the gap.
- **Late measurements:** recordings don't say when a fix arrived, so stage 1 treats each fix as arriving on time and uses a plain filter. A fix that falls between two IMU samples splits the IMU step at its own time; assuming constant speed over even 4 ms biased the filter in a test. An `Ins` can also be made to fuse late ones, with `estimate`'s `Rollback` on the desktop (`Ins::with_rollback`) and its `DelayedHorizon` where memory is tight (`Ins::with_delayed_horizon`). This is one more type parameter with a default, so that nobody pays for the storage who doesn't need it. The simulated receiver has no delay of its own: the tests hold its fixes back ([#450](https://github.com/jbrodovsky/strapdown-rs/issues/450)).
- **Gating:** the gate and recovery logic comes from `estimate` ([#106](https://github.com/jbrodovsky/estimate/issues/106)). strapdown chooses the limits. By default a rejected position or velocity grows the covariance, and the fifth failure in a row is fused whatever it says. Inflation alone isn't enough, because the gates of positions and velocities share one filter and can take turns until it is lost. Only a reference can force its way in: GNSS, or a position that is marked as one. A barometer or magnetometer that is wrong for a second must not outvote it, so their rejected samples are dropped.
- **Aiding in flight:** GNSS, barometer and magnetometer, with airspeed going to the fixed-wing controller. The magnetometer is required for the multirotor, because yaw can't be observed in a steady hover from GNSS and IMU alone.

### Vehicles and control

- **Multirotor:** PX4's x500 parameters. `regulate`'s `TranslationController` turns the command into a force, `PointingFrame` turns that into attitude and thrust, and `regulate`'s weighted allocation sets the motors.
- **Fixed-wing:** the published Aerosonde parameters. Total energy control (TECS) handles height and airspeed; course error becomes a bank angle with a coordinated-turn correction. Control surfaces scale with dynamic pressure. Bank and minimum airspeed respect the stall limit.
- TECS, coordinated turn and airspeed scaling live in `strapdown-autopilot`. `regulate`'s own rules exclude vehicle-specific loops.
- A path is a flat path from `orientate` plus a height profile along its length.

### Modes, arming and failsafes

Three separate pieces, each a pure function of its inputs so it can be tested exhaustively:

- **Arming:** disarmed or armed. Arming requires that the alignment has found where the vehicle is and how it stands, and a mission that it can fly, the way back included. All that is missing is said at once. Both vehicles arm at rest on the ground, the fixed-wing on its launcher. The alignment takes the position from GNSS or from one other source that knows the height, so a vehicle can arm without GNSS.
- **After arming,** the mission begins by itself. The vehicle waits with its motors idle until the navigation can be trusted for a take-off, which takes 2 to 3 s. If something that a take-off needs is doubted for 5 s before the vehicle has left the ground, it gives up, disarms and says why. That also holds for an aircraft that is ready on its launcher, so whoever launches it looks at its stage and its doubts first. After the landing it disarms and aligns again.
- **Mode:** Take-off, Mission, Hold, Return, Land, Descend. Both vehicles have all six, and each does them its own way:

| Mode | Multirotor | Fixed-wing |
|---|---|---|
| Take-off | Climbs straight up | Waits on the launcher, starts its motor when it feels the launch, then climbs out with wings level |
| Hold, and loitering in a mission | Hovers | Circles, using `orientate`'s `Loiter` |
| Land | Descends slowly until it detects touchdown | Lines up into the wind, descends, flares and touches down on its belly |
| Descend | Level, at a set sink rate | Level glide |

- **Requests:** hold, continue, return and land, in the air only. What was held goes on where it was, except a landing: that begins anew, because the vehicle has to line up again. Disarming in the air is refused, and so is a new mission while the vehicle is armed. While a vehicle does something that it can't break off, such as a flare, it refuses every request.
- **Layers:** a request leads to a mode, a mode to one manoeuvre after another, and the vehicle turns each manoeuvre into a leg, a command or actuator settings. Modes and manoeuvres are the same for both vehicles.

A real Aerosonde has no landing gear: it launches from a mount on a car roof and [lands on its belly](https://airbornescience.nasa.gov/aircraft/Mk_44_Aerosonde). PX4's fixed-wing take-off also defaults to a [catapult or hand launch](https://docs.px4.io/main/en/flight_modes_fw/takeoff). Following them avoids inventing landing gear and a steered ground roll.

- **Failsafe:** may override the mode, and keeps what the user asked for so it can be restored.

| Problem | Multirotor | Fixed-wing |
|---|---|---|
| Linux side stops responding | Finish the stored mission, landing included | Finish the stored mission, landing included |
| GNSS lost, position still good enough | Carry on with inertial navigation | Carry on with inertial navigation |
| Position lost: horizontal uncertainty over 50 m (1σ) | Level descent | Level glide |
| It can't follow its path, or stays far below it | Level descent, for good | Level glide, for good |
| Geofence crossed | Return | Return |
| Attitude lost, or a part keeps failing for 140 ms | Motors off | Motor off, control surfaces centred |
| Navigation unhealthy at arming | Refuse to arm, or give up before the take-off | Refuse to arm, or give up before the launch |

If several go wrong at once, the most serious one counts. The actions and thresholds are **my call**. Of the 140 ms, an x500 without IMU data just after a corner survived every one of 300 simulated flights, so the 100 ms that stood here before were too strict.

While the path, or the vehicle in `attitude_and_thrust`, has been failing for less than 140 ms, the last wanted attitude and thrust are held. The last good actuator settings are held only while the attitude controller or the allocation fails. While there is no present state, the last thrust goes on without a torque. That is much better than the last settings: with 100 ms of IMU data lost just after a corner, none of 1,000 simulated x500s turned over, and with the last settings all of them did. But only a clock can tell the autopilot that no sample came. **So a program must call the step from a clock, and not only when a sample comes.** Without one, a failsafe that waits for 140 ms comes too late.

- **When the position is back,** the vehicle climbs on the spot to the height that it needs, flies straight to where it was in its mission, and goes on. Nobody has checked that way, but the fences hold.
- **The filter isn't started again in the air,** since the alignment needs a vehicle that stands still. If the tilt is more uncertain than 5° for 5 s, the vehicle comes down until it can be trusted again.
- **The height is watched too:** more than 20 m below the leg, and no metre closer for 10 s. A fixed-wing then does without its airspeed sensor first, since one that sticks looks just like that. If that doesn't help, its motor may be dead, and it glides down.
- **While a vehicle comes down by itself, it refuses requests.** Outside a fence it can be asked to return or to land, and to nothing else.

- **Return** climbs to a set height and flies the mission's legs backwards to the start. Both vehicles then land. This needs nothing from Linux, and it avoids the geofences because those legs were checked before upload **(my call)**.
- **Geofences** are polygons, either keep-in or keep-out.
- One table lists which estimates each mode needs. The wait before a take-off and the failsafes both read it.
- Battery failsafes wait for hardware **(my call)**.

### Simulator

- ECEF rigid body in `f64`, fixed-step fourth-order Runge–Kutta, 1 ms by default.
- J2 gravitation, standard atmosphere, steady wind and gusts, World Magnetic Model.
- Flat ground with contact, using spring-damper points and sliding friction on each vehicle, plus a launcher that accelerates the fixed-wing to flying speed. Contact is stiff, so check that the 1 ms step is still short enough.
- Either vehicle can also start in steady flight, so basic control can be tested before take-off and landing exist.
- Per-rotor lag and drag for the multirotor. Linear aerodynamics with a stall blend for the fixed-wing, written from the published equations because the textbook's companion code is GPL.
- IMU output comes from integrating the true motion or from inverting the navigation equations, never from sampling instantaneous rates. Sampling at 200 Hz gave 89 m of error in 60 s of strong coning motion, with no sensor noise.
- A prescribed-motion mode with no vehicle: the user gives a trajectory, and the simulator produces its exact truth and sensor events. Stage 1 needs this before any vehicle exists.
- Sensor models for IMU, GNSS, barometer, magnetometer, airspeed and downward range, with noise, drifting bias, latency and saturation.
- A named random generator (ChaCha) with a separate stream per vehicle and sensor, so adding either doesn't change the others.
- An `Airframe` gets the present motion, air and ground (`Conditions`) for its forces and for its own states, and its mass may depend on those states.
- Simulators implement `SimulatedPlant`, a `Plant` whose true state can be read. A real vehicle can't.
- Other simulators can be added later by implementing `Plant`.

### Command-line tool

```text
strapdown replay drive.toml       # recording: navigation only
strapdown fly multirotor.toml     # simulator: closed loop
strapdown import --from sensor-logger data/raw/<recording> -o drive.mcap
```

```toml
[source]
kind = "recording"          # or "simulator"
path = "drive.mcap"

[[estimator]]               # list several to compare them on the same data; a flight has one `[estimator]`
kind = "ekf"

[[estimator]]
kind = "ukf"
```

- The config file offers a fixed list of parts. CI flies all 32 combinations of the tested parts, so every pairing on the list works. Unknown keys and incompatible parts stop with a clear error before the run starts. To use your own part, you write a short program against the library.
- Desktop code picks parts with an `enum`; flight code uses generics. Both run the same `step`.
- **Recordings:** import reads the raw Sensor Logger streams and keeps their native rates. It pairs accelerometer and gyro samples, checks the sign of gravity (one of 28 recordings has it reversed), marks holes of up to 1 s in the IMU data as gaps, ends the run at a longer one and starts afresh after it (a filter that bridges a longer hole while the vehicle turns is badly overconfident afterwards), and treats negative speed or bearing as missing, because some phones report invalid values that way (three recordings here). A second reader takes v1's resampled tables. Recorded ones stamp the *start* of each averaging interval today, and that may change ([strapdown-rs #426](https://github.com/jbrodovsky/strapdown-rs/issues/426)), so the config must say which convention a file uses. Neither ever writes to `data/raw`.
- **Logs:** MCAP, uncompressed so that no C compiler is needed, holding exactly the events the navigator consumed plus its outputs. A log from `fly` can be replayed. With `align = true`, `replay` finds out by itself how the vehicle stood, if a run begins at rest, and doesn't start from the attitude in the recording. Rerun viewing is optional and kept out of the library crates.
- **Planning:** `pathfinding`'s A* searches a height grid and the geofences. In 2.0 the grid is made up, and the simulator checks clearance against the same grid. Real elevation data waits, because it also needs a sea-level-to-ellipsoid height model **(my call)**. The result is smoothed, checked against the vehicle's turn radius and climb limits, and saved as a mission file.

### Microcontroller and Linux

| Microcontroller | Linux |
|---|---|
| Navigation, control, following the stored mission, arming, failsafes | Route planning, mission upload, map matching, logging |

Linux sends missions and measurements, never actuator commands, and the vehicle must stay safe if Linux stops. In 2.0 both sides run in one desktop process, and a test passes every message through its serial encoding (`postcard` with a checksum).

**Every change must build for `thumbv7em-none-eabihf`.** After stage 2, the full step of both autopilots measures, with 19 error states, `LineOfSight` and the geometric controller:

| | x500, EKF | x500, UKF | Aerosonde, EKF | Aerosonde, UKF |
|---|---|---|---|---|
| Code, built for speed / for size | 206 / 121 kB | 223 / 136 kB | 194 / 117 kB | 211 / 132 kB |
| `Autopilot` in memory | 8.5 kB | 8.5 kB | 7.9 kB | 8.0 kB |
| Stack at most, built for speed / for size | 63 / 77 kB | 65 / 68 kB | 61 / 76 kB | 63 / 66 kB |

With the commander of stage 3 around it, which takes the vehicle through a whole mission, that is:

| | x500, EKF | x500, UKF | Aerosonde, EKF | Aerosonde, UKF |
|---|---|---|---|---|
| Code, built for speed / for size | 300 / 180 kB | 313 / 194 kB | 296 / 183 kB | 310 / 196 kB |
| `Commander` in memory | 22.8 kB | 22.8 kB | 22.8 kB | 22.8 kB |
| Stack at most, built for speed / for size | 63 / 84 kB | 65 / 75 kB | 63 / 84 kB | 65 / 75 kB |

The commander also has the alignment (7.1 kB), the mission (1 kB) and the fences (2.1 kB). The messages aren't in the code. The deepest calls are still those of the filter.

The stack is the deepest chain of calls in the machine code, with the frames of all functions on it. The code contains the arithmetic for `f64`, which a Cortex-M4F doesn't have. All of this was compiled, never run.

#### Copper as the runner

Copper is a good fit for running the autopilot on the board, and it goes first when hardware work starts. A Copper task has one synchronous `process(input, output)` function, and `step` fits inside it unchanged.

| | Copper | RTIC 2 with `embassy-stm32` |
|---|---|---|
| Gives us | Logging, replay, and drivers for one IMU, barometer, magnetometer and GNSS, plus radio and motor output | Interrupt priorities checked by the compiler; mature STM32 support |
| Costs | About 49 KB of flash before our code; needs a heap at start-up | We write the logging and most sensor drivers |
| Evidence | Its own flight-controller example targets an STM32H743 | Lapwing uses this pair |

In a test for this plan, the prototype autopilot built as one Copper task for a Cortex-M4F: 102 KB in total, of which 52 KB was the autopilot. The task wrapper was 22 lines and everything shared one nalgebra. It was compiled, not run.

Three rules keep Copper replaceable:

- It lives in its own adapter crate, `strapdown-copper`, and nothing else depends on it.
- The whole autopilot is **one** task. Making each part a Copper task would add a second way to wire parts together, and Copper's graph would become the architecture people see.
- Its configuration is compiled in. Left to parse it at start-up, the same firmware needed about 630 KB.

The trial on a real board decides between the two on IMU-to-motor delay and jitter, memory use, and the link to Linux, which Copper's own flight-controller example hasn't implemented on the microcontroller yet.

## The demo

Both vehicles take off, go to a waypoint, loiter, return and land. The demo is one set of parts and settings that does this, checked into the repository as two config files (one per vehicle) and one shared mission file:

```toml
[[item]]
kind = "take-off"
height_m = 60

[[item]]
kind = "waypoint"
north_m = 800
east_m = 300
height_m = 100

[[item]]
kind = "loiter"
seconds = 60
radius_m = 200        # the fixed-wing circles; the multirotor hovers

[[item]]
kind = "return"

[[item]]
kind = "land"
```

The mission says what to do, and each vehicle decides how. Speeds, launch and landing settings live in the vehicle's config. The circle has to be wide enough for the fixed-wing in the wind; the autopilot refuses 120 m there, at a quarter of its airspeed. The files are in `examples/demo`.

| Part | Choice |
|---|---|
| Estimator | EKF, 15 states plus barometer bias, with gating and recovery |
| Guidance law | `VectorField` with a course-rate limit |
| Controller | `regulate`'s geometric attitude controller |
| Vehicles | x500 multirotor, Aerosonde fixed-wing |
| Mission | Take-off, waypoint, loiter, return, land, from one file |
| Conditions | Steady wind at 25% of the fixed-wing's airspeed, from the north-west; one 30 s GNSS outage on the way to the waypoint, flown through on inertial navigation; fixed seed |
| Simulated IMU | BMI088 datasheet noise, times five for vibration **(my call)** |

"Validated" means it passes every check below in CI. A recording replay ships beside it with the same estimator settings except noise values. It uses v1's `core/tests/test_data.csv`, the one recording already public in this repository. That is a 1 Hz table, so it can't show native-rate import until the recordings are published.

`git clone`, then one `cargo run`, must produce a plot with no C toolchain and no data download.

## How we'll know it works

Each limit has a test, named beside it. The folders are those of `crates/`, without the `strapdown-` in front.

| Goal | Check | Limit | Test |
|---|---|---|---|
| Swappable | The demo mission with all 32 combinations: 2 estimators, 4 guidance laws, 2 controllers, 2 vehicles | Every run finishes within the mission limits below | `cli/tests/demo.rs`: `all_32_combinations_fly_the_demo_within_the_limits` |
| Mission | Every item completed in order, from armed on the ground to disarmed on the ground | Both vehicles, no failsafe triggered | `cli/tests/demo.rs`: `both_vehicles_fly_the_demo_within_the_limits` |
| Mission | Cross-track error once the line or the circle is reached (within 5 m and 5° of its course), outside the GNSS outage | Multirotor under 2 m RMS; fixed-wing under 3 m RMS | the same, and `the_aircraft_reaches_its_line_on_the_way_there_too` |
| Mission | Loiter for the full time | Multirotor within 3 m of the point; fixed-wing within 5 m of the circle | the same as for the first line of the mission |
| Mission | Landing | Multirotor within 3 m of home and under 1 m/s down. Fixed-wing within 60 m along and 10 m across the aim point, under 1.5 m/s down, wings within 10° of level | the same |
| Mission | Navigation error during the 30 s outage | Within the filter's own 3σ | the same |
| Swappable | Same run chosen in code and from config | Identical output | `cli/tests/demo.rs`: `code_and_file_give_the_same_bytes_and_so_does_a_replay` |
| No algorithms in strapdown | Review item on every pull request | None added | none: a person has to look |
| Navigation maths | Stationary for 1 h, including at the poles | Under 5 mm | `physics/tests/mechanization.rs`: `standing_still_for_an_hour_…` |
| Navigation maths | 600 s hard manoeuvre at 100 Hz | Under 0.2 m | the same file: `hard_manoeuvre_for_ten_minutes` |
| Navigation maths | Same increments through v1 and v2, away from the poles | Agreement improves with sample rate | `benchmarks/tests/against_v1.rs`: `v2_and_v1_agree_better_as_the_sample_rate_rises` |
| Consistency | NEES over at least 100 runs, on prescribed motion in stage 1 and on flights from stage 2 | Inside the 95% chi-squared band | `physics/tests/consistency.rs`; `autopilot/tests/closed_loop/consistency.rs` |
| Simulator | NASA cases 1–10, against their simulator 04 | 0.01 ft, 0.001 ft/s, 0.005° | `physics/tests/nasa.rs` |
| Multirotor | 2 m circle at 4 m/s, true state | Under 0.10 m RMS | `autopilot/tests/multirotor.rs`: `a_circle_of_2_m_at_4_m_per_second_is_met_to_10_cm` |
| Fixed-wing | Line and orbit in 25% wind | Mean cross-track under one wingspan | `autopilot/tests/fixed_wing.rs`: `a_line_and_an_orbit_are_met_within_a_wingspan_in_wind` |
| Fixed-wing | 45° bank turn; 50 m climb | Height loss under 5 m; speed within 10% | the same file: `a_turn_at_45_degrees_loses_less_than_5_m`, `a_climb_of_50_m_keeps_the_airspeed_within_a_tenth` |
| Planning | The same mission with a keep-out area between home and the waypoint, which is farther away here because an aircraft needs about 1 km of room to land | The planned route goes round it, and both vehicles stay clear | `cli/tests/demo.rs`: `both_vehicles_fly_a_planned_mission_round_a_forbidden_area` |
| Failsafes | Linux side cut mid-mission; geofence crossed; GNSS lost for good | Listed action taken. After permanent GNSS loss, the vehicle stays level and descends to the ground at its set sink rate | Linux: `msgs/tests/flight`: `the_demo_mission_is_loaded_and_flown_over_the_line`. The others: `autopilot/tests/closed_loop`: `a_gust_takes_it_over_a_fence_and_it_turns_back`, `a_circle_takes_it_over_a_fence_and_it_turns_back`, and `when_its_position_is_lost_it_comes_down_level` for each vehicle |
| Replay | Replay a log from `fly` on the same machine | Identical navigation output | `cli/tests/demo.rs`, as above; `cli/tests/fly/replays.rs` for every estimator |

- Both vehicles must act on the commanded turn rate and not just hold a heading. `PurePursuit` steers through turn rate alone, and `orientate` documents that a heading-hold loop can't fly it in wind.
- NEES needs realistic starting uncertainty. The prototype scored 1.24 times the ideal with loose starting values and 0.99 with tight ones.
- NASA publishes no pass limits and its simulators disagree with each other, so we compare against simulator 04, and say so. Our own prototype came closer to it than to the only other one it was compared with, and NASA's report counts it among the three that agree closely.

### Head-to-head

strapdown, `fusion-nav` and PX4's EKF2 (through the `ekf2-rs` wrapper) get the same IMU and GNSS data with some fixes withheld, and are scored on the withheld fixes. The rules below are **my call**; the result will be published under James's name, so they are worth checking.

- **Withheld two ways:** keep one fix every 5 s, and 120 s on followed by 60 s off.
- **Run twice each:** once with documented defaults, once tuned. Tuning may change only the IMU noise values and one scale on the reported GNSS accuracy, with the same search budget for all three.
- **Separate data:** recordings used for tuning are not scored.
- **NIS is compared on the tuned runs only.** The phones' reported accuracies are pessimistic, so untuned NIS mostly measures the phone.
- **"Beat" means** a lower median horizontal error on most recordings, and NIS closer to its expected value.

The recordings have no independent position reference, so this measures agreement with GNSS and not true accuracy. Runs with exact truth are reported beside them: prescribed motion in stage 1, simulated flights from stage 2. The comparison lives in an unpublished `benchmarks/` folder.

## Order of work

Each stage ends with something usable.

1. **Navigation and replay.** Frames, mechanization, INS, events, prescribed motion with sensor models, `replay` and `import`, then the head-to-head. *Done when* the navigation checks pass, recordings replay with an EKF and a UKF, and the first comparison is written up.
2. **Simulator and basic control.** Physics with the NASA cases, both vehicles, `fly`. Flights start in the air. *Done when* both vehicles hold height, follow a line and turn, and the part interfaces have been revised to fit both.
3. **Missions.** Ground contact and the launcher, take-off, loiter and landing for both vehicles, then failsafes, planning and messages. *Done when* the demo mission passes every check. **This is v2.0.**
4. **Real board, after 2.0.** The Copper trial, then timing, drivers and hardware in the loop.

v2 is built at the repository root on a base branch named `v2`. Every feature is merged there first, and the whole branch goes into `main` as one bulk change. v1's code moves to `attic/` at the start of that branch, where nothing builds or publishes it. The comparison with v1's mechanization fetches v1 from a fixed commit on `main`. The comparison feeds both the same IMU increments directly, not through v1's table reader, so it doesn't depend on how v1's rows are stamped ([#426](https://github.com/jbrodovsky/strapdown-rs/issues/426)).

### What happens to v1's code

| Action | Code |
|---|---|
| Move to `estimate` | Gating, NEES/NIS statistics, general health checks, the shared-covariance particle filter |
| Port into v2 | Earth model, calibration, alignment, stationary detection, lever-arm maths, the baseline test that fails on unrecorded gains as well as losses |
| Rewrite | Mechanization, measurement models, events, errors, command-line tool |
| Leave behind with v1 (in `attic/`, and on `main` until the bulk merge, then on `release/1.x`) | GNSS fault scenarios, HDF5 and NetCDF output, `conf/`, the book, `analysis/`, `geonav` until map aiding returns |

### Needed from the other crates

This is separate work, done in each crate's own repository through its own issues. James settles the open design choices in those issues. The v2 branch may use Git dependencies until each release; a published strapdown may not.

| Crate | Need | Needed by |
|---|---|---|
| `estimate` | Consistency statistics [#105](https://github.com/jbrodovsky/estimate/issues/105) and gating [#106](https://github.com/jbrodovsky/estimate/issues/106) | End of stage 1 |
| `estimate` | `Rollback` and `DelayedHorizon`: pass on each measurement's report, skip a gated measurement during a replay instead of failing, and accept fixes stamped between IMU steps (only the gating part is filed, in #106) | Stage 2 |
| `estimate` | Health checks [#107](https://github.com/jbrodovsky/estimate/issues/107) | Stage 3 |
| `estimate` | Covariance access shared by all filters; a helper for composite states (not filed) | Not blocking |
| `estimate` | Shared-covariance particle filter (not filed). The current per-particle version took 31 times as long | Map aiding, after 2.0 |
| `orientate` | Publish 0.4.0 | Publishing strapdown |
| `orientate` | Third axis on a path [#63](https://github.com/jbrodovsky/orientate/issues/63), waypoint speed [#60](https://github.com/jbrodovsky/orientate/issues/60), zero-length legs [#62](https://github.com/jbrodovsky/orientate/issues/62), retargeting while moving [#61](https://github.com/jbrodovsky/orientate/issues/61) | Not blocking; the prototype worked around the first two |
| `regulate` | Thrust and tilt limits (not filed) | Not blocking; limited in strapdown meanwhile |

## Release

- "v2.0" is the project milestone. The crates start at **0.7.0** under the new name `strapdown`, which is free on crates.io, because `strapdown-core` ended at 0.6.0. They expose three pre-1.0 crates in their API, so a 2.0.0 would promise more stability than they have.
- v2 stays on the `v2` branch until the JOSS review closes, because the review looks at `main`. Then: tag v1.0.0, publish v1, cut `release/1.x`, merge `v2` into `main` in bulk, and rename the repository last.
- Licence: MIT OR Apache-2.0, matching the sibling crates. The only outside human contribution in the history is a one-line URL change to `core/Cargo.toml`, which v2 doesn't carry over. `attic/` still has it and stays under v1's MIT licence.
- PX4 and Lapwing code may be adapted with attribution. ArduPilot, Paparazzi, KF-GINS and the fixed-wing textbook's code are GPL and are used for comparison only.

## Risks

| Risk | Response |
|---|---|
| The part interfaces suit a multirotor and not a fixed-wing | Fly both in stage 2 before fixing them. Done: [what it changed](#what-flying-both-vehicles-changed) |
| The three crates change often and all share nalgebra | Pin exact versions, and test against their main branches every night |
| Lapwing moves quickly and has a head start | Lead with navigation and independent crates, not architecture |
| Fixed-wing landing takes longer than expected, because flaring needs good height, speed and ground contact all at once | Build it as its own step in stage 3, first on true state and then on the estimated state |
| v2 loses the head-to-head | Publish it and fix the cause |
| Others can't reproduce the head-to-head until the recordings are public | Publish code and results first, and link the data when its Zenodo record exists |

## Left to the builder

Module layout inside each crate, exact trait names and bounds, error types, gains and filter tuning, log schema, CI layout, plot style, and the choice of ECEF-to-geodetic method, provided it works at the poles.

## Sources

Research notes, with links to every source, are in `research_notes/Strapdown v2 autopilot architecture/`:

| Topic | File |
|---|---|
| PX4, Lapwing, Copper and other autopilots | `autopilot_landscape.md` |
| ECEF equations, precision, measurement models | `ecef_navigation.md` |
| Simulator, NASA cases, vehicle parameters | `physics_backend.md` |
| Control levels, TECS, modes, planning | `guidance_control_planning.md` |
| Microcontroller, link, time, logging | `embedded_split.md` |
| Crate layout, releases, testing | `structure_and_verification.md` |
| v1 module by module, and all prototype results | `codebase_gap_analysis.md` |
