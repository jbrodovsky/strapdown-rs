# strapdown v2 stage 2: simulator and basic control Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A six-degree-of-freedom simulator that passes NASA's reference cases, and a multirotor and a fixed-wing that both hold height, follow a line and turn in it, on parts that can be swapped in code or in a config file.

**Architecture:** `strapdown-physics` gains a rigid body in ECEF, an environment, two airframes and more sensors. A new crate, `strapdown-autopilot`, turns a navigation solution into actuator commands: a path follower around any `orientate` law, a `Vehicle` per class and either attitude controller, assembled by `Autopilot::step`. `strapdown fly` runs simulator and autopilot against each other.

**Tech Stack:** Rust 1.100, nalgebra 0.35, `estimate` 0.4.1, `regulate` 0.7.0, `orientate` 0.4.1, `uom` 0.38, `world_magnetic_model` (in the program only), ChaCha random numbers.

**Spec:** `docs/superpowers/specs/2026-12-21-strapdown-v2-design.md`, stage 2 under "Order of work".

## Global Constraints

Those of the [stage 1 plan](2026-12-21-strapdown-v2-stage-1-navigation-and-replay.md) and the units rule of the [typed-units plan](2026-12-22-strapdown-v2-typed-units.md) stay in force. Added or changed:

- **The code is easy to follow.** That comes before the last bit of accuracy: PX4 is the example of what this must not become. One idea per file, and a reader understands a part without knowing the others. A setting exists only if something uses it, and a trait only if two things implement it.
- **No general algorithm is written here.** A path law, PID, attitude law, allocation or filter comes from the three crates. Energy control, the coordinated turn, airspeed scaling, limits of thrust and tilt and the height along a path depend on the vehicle and belong in `strapdown-autopilot`.
- `strapdown-autopilot` is `no_std`, allocates nothing, never panics and builds for `thumbv7em-none-eabihf`, like `strapdown` and `strapdown-physics`. There, `orientate` needs `default-features = false`, and `regulate` needs `default-features = false, features = ["libm"]`.
- The three crates come from crates.io. `cargo tree -d` lists none of `estimate`, `nalgebra`, `regulate`, `orientate` and `uom`.
- Everything is `f64`, control and guidance too.
- The simulator is deterministic: the same config and seed give the same bytes. No clock, `libm` for every transcendental function, one ChaCha stream per sensor.
- Nothing is ported from GPL code (ArduPilot, Paparazzi, the textbook's companion code). PX4 is BSD-3: a port names its source file and keeps the notice.
- Limits in tests come from the design's table or from a stated calculation, never from the first result.
- What stage 1 computes stays the same bit for bit, unless a task says otherwise.

## Order and branches

Tasks in one row touch different files and are built at the same time, each in a worktree of its own.

| Round | Tasks |
|---|---|
| 1 | 1 |
| 2 | 2, 3, 4 |
| 3 | 5, 6, 7, 8, 9 |
| 4 | 10, 11 |
| 5 | 12 |
| 6 | 13 |
| 7 | 14 |

One pull request per feature, stacked on the last one:

| Feature branch | Tasks | Issues | Delivers |
|---|---|---|---|
| `v2-physics` | 1, 2, 5 | #443 | Rigid body, environment, NASA cases 1 to 10 |
| `v2-aiding` | 3, 6 | #444 | Barometer, magnetometer, airspeed and range |
| `v2-multirotor` | 4, 7 | #445 | `strapdown-autopilot`, both attitude controllers, the x500 |
| `v2-fixed-wing` | 8, 10 | #446 | The Aerosonde, energy control and coordinated turns |
| `v2-fly` | 9, 12, 13 | #447, #448, #449 | Path following, `Autopilot::step`, `strapdown fly` |
| `v2-late-fixes` | 11 | #450 | Late measurements at their own time |
| `v2-stage-2-check` | 14 | #451, #452 | Interfaces revised, all combinations, consistency on flights |

## Review Focus

1. A vehicle asked for a point far below it. `regulate`'s `TranslationController` then wants a downward force, and `PointingFrame` turns the vehicle upside down with all motors at zero. It must stay upright and descend at its limit (Task 7).
2. Steady wind on the multirotor. `TranslationController` has no integral, so the vehicle must not settle metres off its path (Task 7).
3. A fixed-wing asked to climb faster than its motor allows, or to turn so tightly that it stalls. Its airspeed must stay above the stall speed (Task 10).
4. A pitot tube that reads zero. The controller must not divide by dynamic pressure (Task 10).
5. A part that returns an error in the middle of a flight, or two sensor events with the same time. `step` still returns actuator settings (Task 12).

---

### Task 1: Groundwork

**Files:** `Cargo.toml`, `Cargo.lock`, `benchmarks/Cargo.{toml,lock}`, `crates/strapdown/src/{quantity.rs,lib.rs}`; create `crates/strapdown/src/atmosphere.rs`, `crates/strapdown-physics/src/body.rs`.

- [ ] `estimate = "=0.4.1"` from crates.io in place of the Git revision, in both workspaces. It is the same source, so every baseline stays. Commit `"Take estimate from crates.io"`.
- [ ] Three more quantities for `Vec3`: `ForceVector` (N), `TorqueVector` (N m), `MagneticField` (T), with the cross product `Position x ForceVector = TorqueVector`. The table in the module's docs lists them. Tests as for the others. Commit `"Give forces, torques and magnetic fields a type"`.
- [ ] The 1976 standard atmosphere from -1 to 20 km, for the simulator and for the barometer:

```rust
pub struct Air { pub temperature: ThermodynamicTemperature, pub pressure: Pressure, pub density: MassDensity }
pub fn standard_atmosphere(height: Length) -> Result<Air, NavError>;   // Err outside -1 to 20 km
pub fn pressure_height(pressure: Pressure) -> Result<Length, NavError>; // the inverse
```

  The docs say that height is taken above the ellipsoid, not above the sea, and that this is up to 100 m off. **Tests:** temperature, pressure and density match the published tables at 0, 5, 11 and 15 km to 1e-4, relative; `pressure_height` inverts it to 1 mm; NaN and heights outside are errors. Commit `"Add the 1976 standard atmosphere"`.
- [ ] The two types that the simulator and its sensors share, in `body.rs`. Commit `"Say what a simulated body's state is"`.

```rust
pub struct BodyState {
    pub position: Vec3<Ecef, Position>,
    pub velocity: Vec3<Ecef, LinearVelocity>,     // relative to the Earth
    pub attitude: Rot<Body, Ecef>,
    pub rate: Vec3<Body, AngularRate>,            // relative to inertial space
}
/// How a body moves through the air around it.
pub struct AirRelative { pub velocity: Vec3<Body, LinearVelocity>, pub air: Air }
```

### Task 2: Rigid body and environment

**Files:** create `crates/strapdown-physics/src/{dynamics.rs,environment.rs}`, `crates/strapdown-physics/tests/dynamics.rs`; modify `crates/strapdown-physics/src/lib.rs`.

**Consumes:** `strapdown::{gravity, earth_rate, standard_atmosphere, ForceVector, TorqueVector, ImuIncrement}`, Task 1's `BodyState` and `AirRelative`.

**Produces:**

```rust
pub struct MassProperties { .. }                  // new(Mass, inertia in kg m^2: Matrix3<f64>) -> Result: symmetric, positive definite
pub struct Loads { pub force: Vec3<Body, ForceVector>, pub torque: Vec3<Body, TorqueVector> } // everything but gravity
/// A vehicle's shape. `A` states lag behind the actuators: rotor speeds, or motor and surfaces.
pub trait Airframe<const A: usize> {
    type Actuators: Copy;
    fn mass(&self) -> &MassProperties;
    fn lag_rate(&self, lag: &SVector<f64, A>, actuators: &Self::Actuators) -> SVector<f64, A>;
    fn loads(&self, rate: &Vec3<Body, AngularRate>, lag: &SVector<f64, A>, air: &AirRelative) -> Loads;
}
pub struct FlightDynamics<F, const A: usize> { .. }
impl<F: Airframe<A>, const A: usize> FlightDynamics<F, A> {
    pub fn new(airframe: F, environment: Environment, start: BodyState, lag: SVector<f64, A>, time: Micros) -> Self;
    pub fn step(&mut self, actuators: &F::Actuators, duration: Micros) -> Result<(), NavError>;
    pub fn take_increment(&mut self) -> Option<ImuIncrement>;   // since the last call
    pub fn state(&self) -> &BodyState;
}
pub struct Environment { pub earth: Earth, pub wind: Wind, pub magnetic_field: Vec3<Ned, MagneticField> }
/// `gravity` holds the centrifugal acceleration of `rate`.
pub struct Earth {                                             // Earth::wgs84()
    pub rate: AngularVelocity,
    pub gravity: fn(&Vec3<Ecef, Position>) -> Vec3<Ecef, LinearAcceleration>,
    pub height: fn(&Vec3<Ecef, Position>) -> Result<Length, NavError>,   // where the air is taken
}
pub enum Wind { Calm, Steady(Vec3<Ned, LinearVelocity>), Shear { .. }, Gusts { .. } }
```

Equations: `ṗ = v`; `v̇ = C f/m + g(p) − 2ω×v`; `q̇ = ½ q ⊗ (ω_ib − Cᵀω_ie)`; `ω̇ = I⁻¹(M − ω×Iω)`. Fourth-order Runge–Kutta: one call of `step` is one step of the given duration, 1 ms in a flight, with the actuators held over it and the quaternion normalised after it. The increment is the integral of specific force and rate since the last call, with the same Runge–Kutta weights.

Gusts are the Dryden model for low altitude, driven by Gaussian samples and discretised exactly, so that their variance doesn't depend on the step.

- [ ] **Tests first:** energy and angular momentum of a free body hold to 1e-10, relative, over 60 s; a body at rest under a force equal and opposite to gravity stays within 1 mm for 60 s; halving the step cuts the error by 12 to 20 times; the mechanization of stage 1, fed with the increments, follows the truth to under 1 mm over 60 s of coning; the gusts' standard deviation is within 3 % of its setting at steps of 1, 5 and 20 ms.
- [ ] Implement, pass, commit `"Add a rigid body in ECEF with wind"`.

### Task 3: More sensors

**Files:** modify `crates/strapdown/src/events.rs`, `crates/strapdown/src/ins.rs` (it passes over the new samples), `crates/strapdown-cli/src/log.rs`, `crates/strapdown-cli/src/log/records.rs`; split `crates/strapdown-physics/src/sensors.rs` into `sensors/{mod,imu,gnss,baro,mag,airspeed,range}.rs`.

**Produces:**

```rust
pub enum SensorSample { .., Baro(BaroSample), Mag(MagSample), Airspeed(AirspeedSample), Range(RangeSample) }
pub struct BaroSample { pub pressure: Pressure, pub sigma: Pressure }
pub struct MagSample { pub field: Vec3<Body, MagneticField>, pub sigma: MagneticFluxDensity }  // sigma of each axis
pub struct AirspeedSample { pub dynamic_pressure: Pressure, pub sigma: Pressure }
pub struct RangeSample { pub distance: Length, pub sigma: Length }                             // along the body's down axis
/// What the sensors of a flight see at one time.
pub struct Truth { pub state: BodyState, pub air: AirRelative, pub magnetic_field: Vec3<Ned, MagneticField>, pub height_above_ground: Length }
pub struct SensorSuite { .. }   // new(SensorErrors, seed) -> Result; sample(&mut self, time, &Truth, Option<ImuIncrement>); next() -> Option<SensorEvent>
```

- Each of the four new sensors has an interval, a first time, noise, a drifting bias, a delay and a saturation limit. The IMU and the receiver keep the errors that stage 1 gave them, and fixes can come late. `available_at = measured_at + delay`, and events come out in the order of `available_at`.
- `SimulatedSensors` of stage 1 stays, and its output keeps its bits. Both use the same models of the IMU and the receiver.
- The log stays at version "1": the reader already refuses a channel that it doesn't know, by name.
- [ ] **Tests first:** adding a sensor leaves every other sensor's numbers unchanged; the noise of each has its stated size; a delayed fix keeps its `measured_at`; wind changes the airspeed and not the GNSS velocity; a log with every kind of sample is read back equal; a log without the new samples replays to the same bytes as before.
- [ ] Commit `"Simulate barometer, magnetometer, airspeed and range"`.

### Task 4: The autopilot crate and its controllers

**Files:** create `crates/strapdown-autopilot/{Cargo.toml,README.md,src/{lib,state,attitude,vehicle,fault}.rs,tests/attitude.rs}`; modify `Cargo.toml`, `.github/workflows/ci.yml`, `README.md`.

**Produces:**

```rust
/// What control and guidance need to know, in the local tangent frame.
pub struct FlightState {
    pub time: Micros,
    pub position: Vec3<Ltp, Position>,
    pub velocity: Vec3<Ltp, LinearVelocity>,
    pub attitude: Rot<Body, Ltp>,
    pub rate: Vec3<Body, AngularRate>,        // relative to `Ltp`: gyroscope minus bias minus the Earth's rate
    pub height: Length,                       // above the ellipsoid, never from `Ltp` down
    pub dynamic_pressure: Option<Pressure>,   // from the airspeed sensor
}
impl FlightState {   // `gyro_rate` is the last IMU sample's angle over its interval
    pub fn new(solution: &NavSolution, gyro_rate: Vec3<Body, AngularRate>, plane: &TangentPlane, dynamic_pressure: Option<Pressure>)
        -> Result<Self, NavError>;
}
pub struct AttitudeThrust { pub attitude: Rot<Body, Ltp>, pub rate: Vec3<Body, AngularRate>, pub thrust: Force }
pub struct TorqueThrust { pub torque: Vec3<Body, TorqueVector>, pub thrust: Force }
pub struct Allocated<A> { pub actuators: A, pub missing_torque: Vec3<Body, TorqueVector> }   // asked for minus achieved
pub trait Vehicle {
    type Command;
    type Actuators: Copy;
    fn attitude_and_thrust(&mut self, command: &Self::Command, now: &FlightState, elapsed: Time) -> Result<AttitudeThrust, ControlFault>;
    fn allocate(&mut self, demand: &TorqueThrust, now: &FlightState) -> Result<Allocated<Self::Actuators>, ControlFault>;
    fn max_course_rate(&self, speed: Velocity, height: Length) -> Result<AngularVelocity, ControlFault>;   // how fast a path may turn it
    fn check_airspeed(&self, now: &FlightState) -> Result<(), ControlFault> { Ok(()) }   // for the status
}
/// Any `regulate` controller from an attitude to a torque.
pub trait AttitudeLaw: Controller<Scalar = f64, Setpoint = AttitudeReference<f64>, Measurement = AttitudeState<f64>, Output = Vector3<f64>> {
    /// Stops an integral from growing towards a torque that the actuators can't give.
    fn hold_integrals(&mut self, missing: &Vec3<Body, TorqueVector>) {}
}
pub enum ControlFault { Control(ControlError), Guidance(GuidanceError), Navigation(NavError), .. }
```

- `regulate`'s `AttitudeController` is one `AttitudeLaw`. `PidAttitude` is the other: it wires `regulate`'s `attitude_error` to three of its `Pid`s and has no law of its own.
- The crate re-exports `regulate`, `orientate` and `strapdown`, and has the workspace's lints. The copies of the licences come with #463.
- [ ] **Tests first:** both controllers turn a free rigid body (integrated in the test) through 60° about each axis in under 2 s with less than 10 % overshoot; `FlightState` 10 km from the origin has the right height; at rest its rate is zero to 1e-12; a CI step fails if `cargo tree -d` lists one of the shared crates twice, and CI builds the crate for the board.
- [ ] Commit `"Add the autopilot crate with two attitude controllers"`.

### Task 5: NASA reference cases

**Files:** create `crates/strapdown-physics/tests/{nasa.rs,nasa_cases/mod.rs}`, `crates/strapdown-physics/tests/fixtures/nasa/*.csv`, `crates/strapdown-physics/NASA.md`.

- Cases 1 to 10 of the NESC atmospheric check cases against simulator 04, with the design's limits: 0.01 ft, 0.001 ft/s, 0.005°.
- The fixtures hold only simulator 04's rows at whole seconds and the columns that are compared. `NASA.md` says where they come from, that NASA's report is cleared for public use, how the rows were picked, why simulator 04, and that NASA publishes no pass limits. The definitions come from NASA's documents, not from the code of `simupy-flight` (NOSA 1.3).
- Cases 4 and 5 use a round Earth, and 4 one that doesn't turn. The test gives them their own `Earth`.
- [ ] **Tests first,** one per case, each reporting its largest difference per quantity. **If a case misses its limit, find out why before touching the limit.** The prototype ran 1, 2, 3, 6, 9 and 10 only.
- [ ] `NASA.md` gets a table of the results. Commit `"Check the simulator against NASA's reference cases"`.

### Task 6: Fuse barometer and magnetometer

**Files:** create `crates/strapdown/src/{baro.rs,mag.rs}`; modify `crates/strapdown/src/{ins.rs,ins/gates.rs,estimator.rs,lib.rs}`; create `crates/strapdown-physics/tests/aiding.rs`.

**Produces:** `BaroModel` (the height from `pressure_height`; an extra state is its bias, `NavState::baro_bias`); `MagModel` (heading only: the direction of the horizontal field, so that a disturbance can't tilt the vehicle; three more extra states are the magnetometer's bias along the vehicle's axes, `NavState::mag_bias`, so `E = 4`; no other `E` than 0, 1 and 4 builds); `MeasurementKind::{BaroHeight, MagHeading}`; `InsConfig::magnetic_field: Option<Vec3<Ned, MagneticField>>`; `InsConfig::unmodeled_magnetic_field: MagneticFluxDensity` (5 uT by default), what the filter allows for besides the noise and the bias of the magnetometer. Only GNSS can force its way past a gate.

- An `Ins` without the bias state reports a barometer event as `Unused`, and so does one without a magnetic field in its config for a magnetometer event. Airspeed and range samples get no report, since nothing fuses them.
- An `Ins` refuses a magnetic field for a filter without the states of the magnetometer's bias. The docs say how large their deviation at the start should be, and that an error of the Earth's field itself isn't covered.
- [ ] **Tests first:** Jacobians against differences, as in stage 1; in a hover of 10 min with IMU, GNSS, barometer and magnetometer the heading stays within its 3σ and under 5°, and without the magnetometer its stated uncertainty grows; NEES over 100 runs with `E = 4` is inside the 95 % band; stage 1's results are unchanged, bit for bit.
- [ ] Commit `"Fuse barometer and magnetometer in the INS"`.

### Task 7: Multirotor

**Files:** create `crates/strapdown-physics/src/multirotor.rs`, `crates/strapdown-autopilot/src/multirotor.rs`, `crates/strapdown-autopilot/tests/multirotor.rs`.

- **Airframe:** PX4's x500 (BSD-3 model files; name them). Per rotor a first-order lag of the speed, 12.5 ms up and 25 ms down, thrust and torque with the speed squared, linear rotor drag. Mass 2.0 kg, inertia 0.0217, 0.0217, 0.0400 kg m², 8.549e-6 N/(rad/s)², 0.016 m, 1000 rad/s.
- **Vehicle:** `Command = TrajectoryPoint { position, velocity, acceleration, heading }`. `TranslationController` to a force, limits, `PointingFrame`, then weighted allocation.
- **Limits:** thrust between 10 % and 90 % of the maximum and tilt under 45°, vertical force first. (The circle below needs 39.2°.) The commanded force never points down.
- **Wind:** a slow integral of the velocity error with `regulate`'s `Pid` per axis, held while anything is saturated.
- [ ] **Tests first,** on the true state: a circle of 2 m at 4 m/s under 0.10 m RMS; a point 30 m below is reached without tilting past the limit; in 5 m/s of steady wind the hover error is under 0.2 m after 20 s; with one motor saturated it keeps roll and pitch and gives up yaw.
- [ ] Commit `"Fly a multirotor on its true state"`.

### Task 8: Fixed-wing airframe

**Files:** create `crates/strapdown-physics/src/fixed_wing.rs`, `crates/strapdown-physics/tests/fixed_wing.rs`, `crates/strapdown-physics/tests/trim/mod.rs`.

- The Aerosonde with Beard and McLain's structure: linear coefficients, a sigmoid stall blend, a propeller with quadratic thrust and torque. Written from the published equations; the table of parameters cites the book. Motor and surfaces lag.
- `trim(airspeed: Velocity, climb_angle: Angle, turn_radius: Option<Length>)` by a damped Newton iteration is **test support**, not in the library: it is a general algorithm. The autopilot gets the numbers as constants, with the test that produces them.
- [ ] **Tests first:** at trim, accelerations are below 1e-6 and the aircraft holds its height within 1 m for 60 s without control; lift falls past the stall angle; coefficients match values calculated by hand at three conditions; the short-period mode is stable.
- [ ] Commit `"Add the Aerosonde airframe"`.

### Task 9: Path following

**Files:** create `crates/strapdown-autopilot/src/path.rs`, `crates/strapdown-autopilot/tests/path.rs`.

**Produces:**

```rust
pub enum Leg { Line { from: PathPoint, to: PathPoint },
    Orbit { center: PathPoint, radius: Length, direction: Turn, turns: Option<f64> } }   // `None` is for ever
pub struct PathPoint { pub north: Length, pub east: Length, pub height: Length }
/// What a path asks for at one moment, before a vehicle makes it a command of its own.
pub struct PathSetpoint { pub closest: PathPoint, pub cross_track: Length, pub remaining: Option<Length>,
    pub leg_course: Angle, pub course: Angle, pub course_rate: AngularVelocity, pub speed: Velocity, pub climb_rate: Velocity }
pub struct PathFollower<L> { .. }   // new(law); start(leg, speed, max_course_rate) -> Result; update(&FlightState, Time) -> Result<PathSetpoint, _>
pub trait FromPath { fn from_path(setpoint: &PathSetpoint, now: &FlightState) -> Self; }   // for each vehicle's `Command`
```

- `L` is any `orientate` law from `PathState<f64>` to `CourseSetpoint<f64>`. The follower resets it with each leg and limits the course rate with `CourseRateLimiter`.
- Along-track distance and the end of a leg are here, since `orientate` doesn't report them.
- [ ] **Tests first,** with a point that moves as it is told: all four laws bring it onto a line and an orbit from 50 m off, turning either way; in wind of a quarter of its speed the mean cross-track error is under 1 m; the height follows the line's slope; a leg of zero length is an error with a message; a type that isn't a course law doesn't compile (`compile_fail`).
- [ ] Commit `"Follow lines and orbits with any orientate law"`.

### Task 10: Fixed-wing control

**Files:** create `crates/strapdown-autopilot/src/fixed_wing/{mod,energy,turn,surfaces}.rs`, `crates/strapdown-autopilot/tests/fixed_wing.rs`.

- **Vehicle:** `Command = CourseSpeedHeight { course, course_rate, airspeed, height, climb_rate }`.
- **Energy control (TECS)** from the published equations and PX4's `TECS.cpp` (BSD-3): height and speed loops, total energy to throttle, balance to pitch, protection from flying too slowly, and a way to fly without the airspeed sensor. `regulate`'s `Pid` where it is one.
- **Turn:** lateral acceleration `V(χ̇ + k·wrap(χ_d − χ))` to a bank angle, corrected for the angle between heading and course; the rates of a coordinated turn; bank limited so that the load factor stays under `(V/V_stall)²`.
- **Surfaces** through `weighted_least_squares` with an effectiveness that scales with dynamic pressure, no lower than that at 60 % of the stall speed.
- It follows `course_rate` and not only a course, because `PurePursuit` steers through the rate alone.
- [ ] **Tests first,** on the true state: a turn at 45° of bank loses under 5 m; a climb of 50 m keeps the speed within 10 %; a climb beyond the motor's power and a turn beyond the stall limit both keep the airspeed above 1.1 times the stall speed; a pitot tube stuck at zero leaves it level and flying.
- [ ] Commit `"Fly a fixed-wing on its true state"`.

### Task 11: Late measurements

**Waits for** a release of `estimate` with [#112](https://github.com/jbrodovsky/estimate/issues/112): each measurement's report reaches the caller once and final, and a measurement stamped between two steps is accepted. The other tasks don't wait for this one.

**Files:** create `crates/strapdown/src/late.rs`; modify `crates/strapdown/src/ins.rs`, `crates/strapdown-cli/src/config.rs`; create `crates/strapdown-physics/tests/late.rs`.

- `Rollback` or `DelayedHorizon` is chosen by a type in code and by a key in the config. A measurement later than the buffer is reported as `Unused`.
- [ ] **Tests first:** with GNSS 200 ms late, both give a position error within 10 % of the on-time run, and ignoring the delay is measurably worse; every measurement is reported exactly once; a fix between two IMU samples counts at its own time; NEES stays in its band; the sizes for the board are in the report.
- [ ] Commit `"Fuse late measurements at their own time"`.

### Task 12: The standard autopilot

**Files:** create `crates/strapdown-autopilot/src/autopilot.rs`, `crates/strapdown-physics/src/plant.rs`, `crates/strapdown-autopilot/tests/closed_loop/`; modify `crates/strapdown/src/events.rs` for the `Plant` trait.

**Produces:** `Autopilot::new(estimator, follower, attitude_law, vehicle, config) -> Result`, `follow(leg, speed) -> Result`, `command(command)` and `step(&mut self, now: Micros, events: &[SensorEvent], report) -> Output { actuators, status }`, in the design's order: events, path, vehicle, controller, allocation. Guidance and the vehicle's outer loop run at 50 Hz, attitude and allocation with every IMU sample, by counting samples. `Simulator` joins `FlightDynamics` and `SensorSuite` and implements `Plant`.

- `step` never fails. While the path or the vehicle's command returns errors, the last wanted attitude and thrust are held. The last good actuators are held only while there is no state for the present time, or while the attitude controller or the allocation returns errors. The status says which part, why and since when. Modes and failsafes come in stage 3.
- [ ] **Tests first:** both vehicles hold height, follow a line and turn on the **estimated** state with BMI088 noise times five; the estimator is swapped by changing one constructor; two runs give the same bytes; a part that fails for 50 ms doesn't disturb the outputs; `Plant` can't be implemented by a recording (`compile_fail`); `step` builds for the board, and its size is in the report.
- [ ] Commit `"Assemble the parts into one autopilot step"`.

### Task 13: `strapdown fly`

**Files:** modify `crates/strapdown-cli/src/{config,main,replay,plot}.rs`; create `crates/strapdown-cli/src/fly.rs`, `crates/strapdown-cli/tests/fly.rs`, `examples/{multirotor,fixed-wing}.toml`.

- `[source] kind = "simulator"` with vehicle, start, wind, seed and sensors; `[guidance] kind`, `[controller] kind`, `[[leg]]`. Every key names its unit. Unknown keys and parts stop before the run. The magnetic field comes from `world_magnetic_model` at the start's place and date.
- The log holds the events that the navigator consumed, its solutions, the commands and the truth. `replay` of that log gives the same navigation output, bit for bit.
- A second plot of height and airspeed.
- [ ] **Tests first:** the same flight built in code and from config is identical; the log replays identically; each example finishes in under 60 s.
- [ ] Commit `"Fly either vehicle from a config file"`.

### Task 14: Revise the interfaces and check the stage

- [ ] Fly the line, turn and climb with all 32 combinations: 2 estimators, 4 laws, 2 controllers, 2 vehicles. In wind of 25 % of its airspeed the fixed-wing's mean cross-track error is under one wingspan, 2.9 m, on the line and the orbit; the multirotor stays under 2 m RMS.
- [ ] NEES over 100 flights of each vehicle inside the 95 % band. Look at the UKF after a gap of 1 s in the IMU data, where it is slightly too sure of itself now.
- [ ] Review `Vehicle`, `Plant`, `FlightState`, `PathSetpoint` and the commands against what both vehicles needed. Remove what only one uses. Decide whether a user's own process model needs a type parameter on `Ins`, or whether implementing `Estimator` is enough, and write down which. List what changed and why in the pull request.
- [ ] `KeepEvery` gives the first fix that comes at least 5 s after the last one given (#452). Its test is a log with a fix every 5.2 s.
- [ ] Add simulated flights with exact truth to the comparison in `benchmarks/`, and run it again once. The page says that the 22 recordings have been seen before.
- [ ] Update the design where the build proved it wrong, and the READMEs. Commit `"Settle the part interfaces after flying both vehicles"`.

## Decisions taken

Each is open to the owner in the review.

1. **`f64` in control and guidance.** The draft had `f32` for the board's sake: the prototype's step took 52 KB of code and 24 KB of stack that way, against 66 KB and 47 KB. Both fit. (After this stage, the whole step has 117 to 223 kB of code and at most 77 kB of stack. The design has the table.) One number type means no second set of vectors and quantities and no conversions. If the trial on a board needs `f32`, this is a change of types, not of structure.
2. **The magnetic field is one vector for a flight,** not a model inside the simulator. Over a few kilometres it changes by less than the sensor's noise. The program asks the World Magnetic Model once.
3. **The standard atmosphere is in `strapdown`,** because the barometer needs its inverse and the simulator needs both.
4. **A path produces one neutral setpoint,** and each vehicle turns it into its own command. So the follower knows nothing of vehicles.
5. **A process model of one's own needs no type parameter on `Ins`.** A filter of one's own that an `Ins` runs does it: it predicts as it likes, and hands the rest on to a filter of `estimate`. A test flies one of 43 lines. For other states, one implements `Estimator`. A type parameter would be in the name of every `Ins`, for something that few need.
6. **The vehicle says how fast a path may turn it,** at the speed of each leg. The autopilot asks, so nobody has to find one number for a whole flight.
7. **Two loose ends of stage 1 wait:** a fix without a height is still dropped at import, and the start's velocity deviation is still 1 m/s. The second belongs to alignment (#453).

## Changed while building

The tasks above say what was built. These differ from the plan as it was first written:

| Task | Change | Why |
|---|---|---|
| 2 | `Earth` has a `height` | NASA's cases 4 and 5 have a round Earth, and the air is taken at the height above it |
| 2 | One call of `step` is one Runge–Kutta step | Simplest, and the test of the order needs steps of other sizes |
| 3 | The log stays at version "1" | Old readers refuse an unknown channel by name, and a new version would change every log |
| 4 | `FlightState::new` takes the rate of the gyroscope | A navigation solution has none |
| 4 | `AttitudeLaw` is a trait with a method of its own | An integral has to stop when the actuators can't follow |
| 5 | The published crate leaves out the test and NASA's results | NASA's page names no licence for them |
| 7 | 45° of tilt instead of 35° | A circle of 2 m at 4 m/s needs 39.2° |
| 7 | A speed limit on the way to a point, and at most 30° of turn at a time | Without them, the vehicle went 18 m past the point below and 0.76 m off its place when it turned round in wind |
| 8 | Steady flight is checked at 25 and 30 m/s | The published motor and battery end level flight at 32 m/s |
| 9 | `PathSetpoint` has no distance along the path | Nothing uses it: `remaining` says when a leg ends |
| 9 | `PathSetpoint` has the course of the leg beside that of the law | A multirotor took the law's course for its velocity, and swung across the leg with `PurePursuit`, whose course is the vehicle's own |
| 12 | `command` beside `follow` | The autopilot couldn't be told to hover |
| 12 | A hole of up to 14 ms in the IMU data is filled with the last motion | Coasting over one lost sample costs the filter most of what it knew of its velocity |
| 14 | An orbit has a number of turns, and the path follower counts them | Nothing said when an orbit was over, and `strapdown fly` kept a second count beside the follower |
| 14 | `Vehicle::max_course_rate` at a speed and a height, and `PathFollower::start` takes a course rate for each leg | One for the whole flight made a slow, tight orbit impossible because of a fast line after it. In thin air, a wing turns less tightly |
| 14 | `Vehicle::check_airspeed` and `Status::airspeed` | With the pitot tube blocked, every part was healthy, and nobody could see that the aircraft flew without its airspeed |
| 14 | An airspeed that is too high for any steady flight isn't believed | With a pitot tube that froze shut in a climb, the aircraft got more than 160 m too low. The limit falls with the density of the air, because the motor gets weaker: with that of sea level, it was 464 m in 2.5 km |
| 14 | `Allocated` has the missing torque only | Nothing used the missing thrust |
| 14 | `AttitudeLaw::hold` is now `hold_integrals` | It read like the mode in which an autopilot holds an attitude |
| 14 | The Aerosonde's path laws aim 3 s ahead instead of 4, and its integral line of sight has three times the gain | With the old settings, flights with every path law went over the limits in gusts |

## Left for stage 3

Ground contact, launcher, take-off, landing, loitering for a set time, modes, arming, failsafes, geofences, missions, planning, messages, alignment and stationary detection.
