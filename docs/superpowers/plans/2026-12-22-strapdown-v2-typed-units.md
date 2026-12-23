# strapdown v2: typed units in the public API Implementation Plan

> **What the final review changed.** The tasks below are as they were carried out. Where they differ from this
> note, the note is right:
>
> - **There is no `Vec3::new`.** It let north-east-down numbers in as an Earth-fixed velocity, because the
>   compiler worked out the frame and the caller never had to say it. A vector is made by a constructor that
>   names its axes: `north_east_down`, `forward_right_down`, `earth_fixed`, or `imu_axes` for data along the
>   axes of an IMU that may be mounted any way, such as a phone's.
> - **`Geodetic::new` takes a `LatitudeLongitude { latitude, longitude }` and a height.** Two angles in a row
>   could be swapped, and most places are still valid ones then.
> - **A density is multiplied with `*`**, not with `.times()`, as a `Vec3` is.
> - **New:** `Covariance::new::<U>(matrix)` for a whole matrix in the square of a unit, and the units
>   `milli_standard_gravity` and `micro_standard_gravity`. A `Covariance` of more than three components doesn't
>   compile.
> - **Errors name the bad part:** "gnss position", "gnss velocity covariance", "start accelerometer bias sigma"
>   and so on.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Nobody can pass degrees for radians, a velocity for a position, or a rate for a noise density to any public function, field or config key of strapdown v2. Every number that the programs put out stays the same, bit for bit.

**Architecture:** Single numbers become `uom` quantities. `Vec3<Frame>` becomes `Vec3<Frame, Quantity>`, with markers of our own and a short table of the products that navigation uses. Noise densities, covariances and attitude angles get types of their own. Inside a function the maths may take the SI numbers out with `.si()` or `.value`.

**Tech Stack:** Rust 1.100, nalgebra 0.35, `uom` 0.38 (`default-features = false, features = ["f64", "si"]`).

**Spec:** `docs/superpowers/specs/2026-12-21-strapdown-v2-design.md`, "Frames and numbers". The owner's rule from 2026-12-22, after degrees and radians had been mixed up several times in v1: a public API is very explicit about types and units, and protected where that is possible. Internals may stay untyped.

**Why this way:** three ways to type a vector were tried on the frames, the mechanization, the GNSS models and their callers. With `uom`'s own dimensions, the compiler answers a mistake with exponents ("expected `Z0`, found `NInt<UInt<UTerm, B1>>`"). With markers of our own and no products between them, the mechanization falls back to bare vectors and loses the frame check that it has now. Markers with a short table of products catch the same mistakes as the first way, answer in our own words ("expected `Vec3<Ecef, Position>`, found `Vec3<Ecef, LinearVelocity>`"), and leave the maths as readable as it was. None changed a number or the speed. The commits that some tasks name are on a local branch, `spike-typed-units`, that isn't published.

## Global Constraints

Those of the stage 1 plan and of `AGENTS.md` stay in force. Added:

- No compatibility layer: old names go.
- **No output changes.** `same_bytes.sh` (below) gives the same 464 hashes after every task.
- Where a new type wraps a calculation, the calculation keeps its form and order. `a * b / c` and `a * (b / c)` differ in the last bit.
- Import modules of units, not units: `use uom::si::{length, time};`, then `length::meter`, `time::second`. The unit `second` is a value, so once it is imported by name, `let (second, rest) = …` no longer compiles.
- `uom`'s `new::<unit>()` isn't `const`. A constant of a `uom` type becomes a function. `Vec3`, `Covariance` and the densities have a `const fn from_si`.
- `from_si` and `si` are for constants and maths. Wherever a person writes a number down, the unit is named.
- A `compile_fail` doc test stands next to a twin that compiles and differs only in the mistake, and names its error code.

## Checks at the end of every task

```bash
cargo fmt-check && cargo lint && cargo docs
cargo test --workspace --release
RUSTC_BOOTSTRAP=1 cargo test --doc --workspace      # the only way to have the codes of compile_fail checked
cargo build -p strapdown -p strapdown-physics --target thumbv7em-none-eabihf
cargo tree --workspace -e normal,build --prefix none | grep -E '^(cc|cmake|bindgen) ' && echo "C code!"
(cd benchmarks && cargo fmt --check && cargo clippy --locked --all-targets -- -D warnings && cargo test --locked --release)
target/same_bytes/same_bytes.sh target/release/strapdown benchmarks/target/release/strapdown-benchmarks \
  target/same_bytes/inputs <folder of the logs> target/same_bytes/now.txt
diff target/same_bytes/base.txt target/same_bytes/now.txt && echo same
```

`benchmarks/` may fail to find `stddef.h`; `AGENTS.md` says what to set.

### Before Task 1: the baseline

- [ ] Start from the branch that has the comparison, `v2-comparison-results`.
- [ ] Save the script below as `target/same_bytes/same_bytes.sh` (Git ignores `target/`).
- [ ] Run all tests once, in both workspaces, then `mkdir -p target/same_bytes/inputs && cp -r target/tmp/sensor_logger target/tmp/import_table target/same_bytes/inputs/`. These are 121 made-up phone recordings and 66 tables, good and broken ones, that the import tests leave behind. **Never copy them again:** later tests may write others.
- [ ] Copy both programs to `target/same_bytes/`, run the script on them twice, and check that both runs agree and have 464 lines. Keep the result as `target/same_bytes/base.txt`.

The script hashes what each import prints and writes, also if it is refused, so both importers and their messages are covered. It replays five recordings at two output intervals with an EKF, a UKF and an EKF with every setting changed, and hashes `replay.mcap`, `track.svg` and what is printed. Last it hashes the table that `strapdown-benchmarks` prints. All five recordings are for tuning, so none that the filters are scored on is opened. It takes 90 s. Who has no recordings still has the made-up ones and `replay_baseline.rs`.

```bash
#!/usr/bin/env bash
# same_bytes.sh <strapdown> <strapdown-benchmarks> <inputs> <logs> <hashes>
set -euo pipefail
strapdown=$(realpath "$1") benchmarks=$(realpath "$2") inputs=$(realpath "$3") logs=$(realpath "$4") hashes=$(realpath -m "$5")
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
names=(2023-08-09_16-37-41 2025-03-01_16-46-39 2025-06-18_15-09-25 2025-07-05_20-59-22 2025-09-27_18-10-16)
recordings=()
# The names before and after Task 8.
offset=--fix-offset accel_noise=accel_noise gyro_noise=gyro_noise accel_walk=accel_bias_walk gyro_walk=gyro_bias_walk
help=$("$strapdown" import --help)
if [[ $help == *--fix-offset-s* ]]; then
  offset=--fix-offset-s accel_noise=accel_noise_m_s2_per_sqrt_hz gyro_noise=gyro_noise_rad_s_per_sqrt_hz
  accel_walk=accel_bias_walk_m_s2_per_sqrt_s gyro_walk=gyro_bias_walk_rad_s_per_sqrt_s
fi
note() { printf '%s  %s\n' "$(sha256sum | cut -c1-64)" "$1" >> "$hashes"; }
import() { # <name> <recording> <arguments>...: the log and what is printed, also if the import is refused
  local name=$1 recording=$2; shift 2
  rm -f "$work/out.mcap"
  "$strapdown" import "$@" "$recording" -o "$work/out.mcap" > "$work/printed" 2>&1 || true
  sed "s|$inputs||g; s|$work||g" "$work/printed" | note "$name printed"
  if [ -e "$work/out.mcap" ]; then note "$name log" < "$work/out.mcap"; fi
}
: > "$hashes"
for folder in "$inputs"/sensor_logger/*/recording; do
  import "${folder#"$inputs"/}" "$folder" --from sensor-logger "$offset=-0.6"
done
for table in "$inputs"/import_table/*/table.csv; do
  for stamps in start end; do
    import "${table#"$inputs"/} $stamps" "$table" --from table --stamps $stamps "$offset=0.805"
  done
done
for name in "${names[@]}"; do
  for interval in 0 0.1; do
    cat > "$work/config.toml" <<TOML
[source]
kind = "recording"
path = "$logs/$name.mcap"
[[estimator]]
kind = "ekf"
[[estimator]]
kind = "ukf"
[[estimator]]
name = "all settings"
kind = "ekf"
$accel_noise = 0.12
$gyro_noise = 2e-3
$accel_walk = 3e-3
$gyro_walk = 2e-5
gnss_lever_arm_m = [0.7, -0.3, -1.1]
gnss_scale = 1.7
gate_probability = 0.99
gate_inflation = 2.0
gate_forced_after = 3
[output]
folder = "$work/out"
solution_interval_s = $interval
TOML
    "$strapdown" replay "$work/config.toml" > "$work/printed" 2>&1
    note "$name every $interval s printed" < "$work/printed"
    for file in replay.mcap track.svg; do note "$name every $interval s $file" < "$work/out/$file"; done
    rm -rf "$work/out"
  done
done
for name in "${names[@]}"; do recordings+=("$logs/$name.mcap"); done
"$benchmarks" "${recordings[@]}" 2>&1 | sed "s|$logs||g" | note benchmarks
```

## Two ways to protect a value

1. **A type that many functions take without a check** gets private fields and a constructor that checks: `Geodetic`, `Weave`.
2. **A struct with named fields that exactly one constructor reads** keeps public, typed fields, and that constructor checks them: `InsConfig` in `Ins::new`, `ImuErrors` and `GnssErrors` in `SimulatedSensors::new`, `StartSigmas` in `StartState::covariance`. Named fields already say what each number is, and `..InsConfig::new(noise)` stays possible.

Densities and covariances carry a unit but aren't checked where they are made. Checking there would make `ImuErrors::bmi088()` fallible although its numbers are fixed. A `GnssFix` stays open too: it comes from a receiver at run time, and `Ins::handle` must refuse a bad one with an error and go on.

## Everything that is bare today

`Position`, `LinearVelocity`, `LinearAcceleration`, `RotationVector` and `AngularRate` are the markers of Task 2. `Length`, `Velocity`, `Acceleration`, `Angle`, `AngularVelocity`, `Time` and `Frequency` are `uom::si::f64`'s.

### `strapdown`

| Item | Now | Then | Fields | Task |
|---|---|---|---|---|
| `Vec3::new`, `from_raw`, `raw`, `norm`, `dot` | `f64`, `Vector3<f64>` | `new::<unit>`, `get::<unit>`, `from_si`, `si`, `norm() -> Scalar<Q>`; `dot` goes | private | 2 |
| `ImuIncrement::{angle, velocity}` | `Vec3<Body>` | `Vec3<Body, RotationVector>`, `Vec3<Body, LinearVelocity>` | public | 2 |
| `Motion::{rotation, velocity, seconds}` | `Vec3<Body>`, `f64` | as above; `duration: Time` | public | 2 |
| `Motion::split(fraction)` | `f64` | `pub(crate)`; only `Ins` uses it | | 2 |
| `TangentPlane::{to_local, to_ecef}` | `Vec3<Ecef>`, `Vec3<Ltp>` | with `Position` | private | 2 |
| `earth_rate()` | `Vec3<Ecef>` | `Vec3<Ecef, AngularRate>` | | 2 |
| `gravity(position)` | `Vec3<Ecef>` both | `Position` in, `LinearAcceleration` out | | 2 |
| `gravity_gradient` | `Matrix3<f64>` | `pub(crate)`; only the filter's Jacobian uses it | | 2 |
| `Geodetic::{latitude, longitude, height}` | `f64` | `Angle`, `Angle`, `Length` | **private** | 3 |
| `Geodetic::from_degrees` | 3 × `f64` | goes; `Geodetic::new(Angle, Angle, Length) -> Result` | | 3 |
| `InsNoise::{accel, gyro, accel_bias, gyro_bias, baro_bias, mag_bias}` | `f64` | `AccelNoise`, `GyroNoise`, `AccelBiasWalk`, `GyroBiasWalk`, `BaroBiasWalk`, `MagBiasWalk` | public, checked by `Ins::new` | 5 |
| `Coast::{acceleration, rotation}`, its input | `f64` | `AccelNoise`, `GyroNoise`; input `Micros` | public, checked by `Ins::new` | 5 |
| `InsConfig::gnss_lever_arm` | `Vec3<Body>` | `Vec3<Body, Position>` | public, checked by `Ins::new` | 2 |
| `GnssFix::{position, position_covariance}` | `Vec3<Ecef>`, `Matrix3<f64>` | `Vec3<Ecef, Position>`, `Covariance<Ned, Position>` | public, checked by `Ins::handle` | 2, 6 |
| `FixVelocity::Ground::{north_east, covariance}` | `Vector2<f64>`, `Matrix2<f64>` | `north: Velocity, east: Velocity`, `Covariance<Ned, LinearVelocity, 2>` | public | 6 |
| `FixVelocity::Full::{velocity, covariance}` | `Vec3<Ecef>`, `Matrix3<f64>` | `Vec3<Ecef, LinearVelocity>`, `Covariance<Ned, LinearVelocity>` | public | 2, 6 |
| `PositionModel`, `VelocityModel`, `GroundVelocityModel` | public fields, `Matrix3<T>` | made only by `new`, with typed arguments | **private** | 2, 6 |
| `EcefPoint::position` | `Vec3<Ecef>` | `Vec3<Ecef, Position>` | public | 2 |
| `NavState::{position, velocity}` | `Vec3<Ecef>` | with `Position`, `LinearVelocity` | public | 2 |
| `NavState::{accel_bias, gyro_bias}` | `Vector3<T>` | getters and `with_biases`, with `Vec3<Body, LinearAcceleration>`, `Vec3<Body, AngularRate>` | **private** | 6 |
| `StartState::{position, velocity}` | `Vec3<Ecef>` | with `Position`, `LinearVelocity` | public | 2 |
| `StartSigmas::{position, velocity, tilt, heading, accel_bias, gyro_bias, baro_bias, mag_bias}` | `f64` | `Length`, `Velocity`, `Angle`, `Angle`, `Acceleration`, `AngularVelocity`, `Length`, `MagneticFluxDensity` | public, checked by `StartState::covariance` | 6 |
| `NavSolution::{position, velocity, accel_bias, gyro_bias}` | `Vec3<_>` | with their quantity | public | 2 |
| `NavSolution::*_covariance` | `Matrix3<f64>` | `Covariance<Ned, Position>`, `<Ned, LinearVelocity>`, `<Ned, RotationVector>` | public | 6 |

### `strapdown-physics`

| Item | Now | Then | Fields | Task |
|---|---|---|---|---|
| `LocalMotion::{position, velocity, acceleration}` | `Vec3<Ltp>` | with their quantity | public | 2 |
| `LocalMotion::{euler, euler_rate}` | `Vector3<f64>` | `attitude: RollPitchHeading`, `attitude_rate: RollPitchHeadingRate` | public | 4 |
| `Stationary::euler` | `Vector3<f64>` | `attitude: RollPitchHeading` | public | 4 |
| `Trajectory::at(seconds)` | `f64` | `at(&self, time: Time)` | | 7 |
| `Weave::{speed, acceleration, period, roll_rate, roll_frequency}` | `f64` | `Velocity`, `Acceleration`, `Time`, `AngularVelocity`, `Frequency` | **private** | 7 |
| `PrescribedMotion::angular_rate` | `Vec3<Body>` | `Vec3<Body, AngularRate>` | | 2 |
| `ImuErrors::{accel_noise, gyro_noise, accel_bias_walk, gyro_bias_walk}` | `f64` | the four densities | public, checked by `SimulatedSensors::new` | 5 |
| `ImuErrors::{accel_turn_on, accel_limit}`, `{gyro_turn_on, gyro_limit}` | `f64` | `Acceleration`, `AngularVelocity` | same | 5 |
| `ImuErrors::bias_time_constant` | `Option<f64>` | `Option<Time>` | same | 5 |
| `GnssErrors::{position_ned, velocity_ned}` | `[f64; 3]` | `[Length; 3]`, `[Velocity; 3]` | same | 7 |
| `GnssErrors::lever_arm` | `Vec3<Body>` | `Vec3<Body, Position>` | same | 2 |

### `strapdown-cli`

| Item | Now | Then | Task |
|---|---|---|---|
| `Track::push`, `score_estimator(lever_arm)` | `Vec3<_>` | with `Position` | 2 |
| `horizontal_distances`, `ErrorSummary::new` and `{rms, median, p95, max}` | `f64` | `Vec<Length>`, `Length` | 8 |
| `Summary::{position_nis, velocity_nis}`, `WithheldScore::position_nis` | `f64` | `position_nis_per_degree_of_freedom`, `velocity_nis_per_degree_of_freedom`; still `f64`, a ratio | 8 |
| `TableOptions::fix_offset`, `SensorLoggerOptions::fix_offset` | `f64` | `Time` | 8 |
| `ImportError::FixOffset::seconds`, `NoGravity::up`, `ReplayError::SolutionInterval::seconds` | `f64` | `fix_offset: Time`, `up: Acceleration`, `interval: Time`; the messages stay | 8 |
| `--fix-offset <SECONDS>` | `f64` | `--fix-offset-s <SECONDS>` | 8 |
| `EstimatorConfig::{accel_noise, gyro_noise, accel_bias_walk, gyro_bias_walk}` | `f64` | `f64`, renamed: see Task 8 | 8 |

Stage 2 added the biases of the barometer and of the magnetometer to `InsNoise` and `StartSigmas`. They take the place of `InsNoise::extra` and of the `extra` argument of `StartState::covariance`, which the tasks below still have.

### Stays bare, and why

| Item | Reason |
|---|---|
| `MeasurementReport::nis`, `GateConfig::{probability, inflation}`, `gnss_scale`, `ImuErrors::with_vibration(factor)`, `Vec3 * f64` | Ratios. They have no unit to mix up. |
| `Ins::covariance`, the result of `StartState::covariance` | Rows of up to seven quantities in one matrix, which is what `estimate` takes. The docs give the order and SI units. |
| `MeasurementModel::Z` (`Vector3<T>`, `Vector2<T>`) | `estimate` asks for a type that it can calculate with. |
| `EstimatorConfig` and `Output` | Their fields are the keys of the config file. The unit is in the name, and `EstimatorConfig` turns into types in one function. |
| `Micros(u64)`, `as_seconds`, `from_seconds` | The name says the unit. |
| `Rot::{from_raw, raw}` | A unit quaternion has no unit. The frames are in the type. |
| `Vec3`, `Covariance` and densities: `from_si`, `si` | The way in and out for constants and maths. The name says the unit. |
| `measurement_noise` and `observation_jacobian` of the three GNSS models, `process_noise` and `transition_jacobian` of `InsNoise` and `Coast`, the tangent vectors of `boxplus` and `boxminus`, `mean` and `covariance` of `InsFilter` | The traits of `estimate` fix their types. They are in SI units, and the docs of `NavState` give the order of the error state. |
| `UnitOf::{to_si, from_si}` and the conversions of the units in `strapdown::units` | They are what turns a bare number into a typed one and back. |
| Counts, seeds, `degrees_of_freedom` | Whole numbers of things. |
| `benchmarks/`: `Tuning`, `largest_difference`, the page's numbers | Not published, and `Tuning` is multiplied by factors. It changes only where the compiler asks. |

## No second type for a length of time

`Micros` stays for stamps and for intervals between stamps. A length of time in the maths is `uom`'s `Time`, by way of `Micros::as_time()`. A separate `Interval` would add little:

- The unit can't be mixed up: both are whole microseconds.
- An interval that doesn't fit its stamps is refused already. `Ins` compares each IMU sample's interval with the time since the last one and returns `TimeMismatch`.
- The mistake that remains is to swap two intervals, for example those of the IMU and the receiver. Two arguments of a type `Interval` would allow that as well.
- `core::time::Duration` counts nanoseconds, which logs and filters here don't have, so it would have to be rounded somewhere.

## Review Focus

1. **Order of arithmetic.** The spike kept every bit. A tidy-up on the way ("divide by two at the end") doesn't (all tasks).
2. **A microsecond as a `uom` unit.** `Time::new::<microsecond>(m)` differs from `m / 1e6` in 30 % of cases. Only `as_time` may convert (Task 2).
3. **A `compile_fail` test that fails for the wrong reason.** It passes without `RUSTC_BOOTSTRAP=1` (Task 2).
4. **Behaviour that does change, on purpose:** a fix with a latitude beyond 90° has no position (Task 3), a negative noise is an error (Task 5), a start with a negative deviation or without a latitude is an error where it was a NaN (Task 6).

---

### Task 1: Four leftovers

The two fixes in the importers were tried in `80f321f`: all tests pass and all hashes stay. The other two only change comments.

**Files:** `crates/strapdown-cli/src/import/{order.rs, csv_file.rs, error.rs}`, `crates/strapdown/src/gnss.rs`, `crates/strapdown-cli/tests/log.rs`. Four commits.

**`order.rs` names the wrong line if a harmless swap or jump comes before the real fault.** Today `NotInOrder` names the first row that was skipped at all, and any jump, even one that cost a single row, wins over a clock that was set back. Count per fault instead: a fault is a run of skipped rows, with the line to look at (that of the jump ahead, or else the first row of the run), whether time jumped ahead, and the number of rows. When the file is refused, name **the first fault that cost at least a tenth of what the worst one did**. "The worst fault" alone is not enough: a file with stamps in milliseconds has hundreds of faults of similar size, and there `stamps_in_milliseconds_are_refused` rightly expects line 3. In `error.rs`, `NotInOrder::line` becomes "The line at which the fault begins that is named, counted from 1".

- [ ] Unit test `the_fault_that_costs_the_most_is_named`, with stamps from line 2 on:

| Stamps | Names |
|---|---|
| 0 to 299, then 200 to 399 | `NotInOrder`, line 302 |
| the same with rows 10 and 11 swapped | `NotInOrder`, line 302 |
| the same with row 10 stamped 11, so that one row is lost | `NotInOrder`, line 302 |
| 0 to 299, rows 10 and 11 swapped, row 50 stamped 150 | `TimeJumpsAhead`, line 52 |

- [ ] Commit: `Name the fault that costs the most rows`

**`csv_file.rs` names a line too low with Windows line ends.** `csv` gives the place where it stopped before the row. With `\r\n` that is the `\n` that is left over; the same goes for blank lines. The line is `position.line()` plus the number of `\n` among the `\r` and `\n` that follow `position.byte()`. For that the reader needs the bytes: `fs::read` the file and give `csv` a `Cursor`. An import holds all rows in memory anyway.

- [ ] Unit test `a_row_is_on_the_line_that_an_editor_shows`, on what `rows::<f64, 1>(path, ["x"])` gives as `line`:

| File | Lines | Today |
|---|---|---|
| `time,x\n1,1\n2,2\n` | 2, 3 | right |
| `time,x\r\n1,1\r\n2,2\r\n` | 2, 3 | 1, 2 |
| `time,x\r\n1,1\r\n\r\n2,2\r\n` | 2, 4 | 1, 2 |
| `time,x\n1,1\n\n2,2\n` | 2, 4 | 2, 3 |
| `time,x\r\n1,1\n2,2\r\n3,3\n` | 2, 3, 4 | 1, 3, 3 |
| `time,x,note\r\n1,1,"a\r\nb"\r\n2,2,c\r\n` | 2, 4 | 1, 3 |
| `time,x,note\n1,1,"a\nb"\n2,2,c\n` | 2, 4 | right |

- [ ] Commit: `Name the right line in a file with Windows line ends`

**`GnssFix`'s docs** add: "A covariance that was calculated in `f32` can be further from symmetric than rounding in `f64` allows. Average it with its transpose first." With a doc example that does so and asserts `matrix == matrix.transpose()`.

- [ ] Commit: `Say how to make a covariance from f32 symmetric`

**`tests/log.rs:491`:** "The same bound as for a killed writer, at cuts all through a log of many chunks." belongs to `a_cut_loses_at_most_one_chunk`, the next test. Move it there.

- [ ] Commit: `Put a comment back on its test`

---

### Task 2: Vectors with a quantity

The largest task, and mostly mechanical. Commit `43335cf` of the spike has all of it for the three crates. Leave out `si3`, which was only for the spike. `benchmarks/` is still to do.

**Files:** create `crates/strapdown/src/quantity.rs`. Change `Cargo.toml`, both `Cargo.lock`s, `clippy.toml`, `.github/workflows/ci.yml`, `crates/strapdown/{Cargo.toml, README.md}`, every file with a `Vec3` in the three crates, and in `benchmarks/`: `src/{v1, simulation, route, harness}.rs`, `src/contenders/*.rs`, `tests/contenders.rs`.

**Produces:**

```rust
// lib.rs
pub use quantity::{AngularRate, Cross, LinearAcceleration, LinearVelocity, Position, Quantity, RotationVector, Scalar, UnitOf};
pub use uom;

// quantity.rs; all three traits are sealed
pub trait Quantity { type Dimension: uom::si::Dimension + ?Sized; }
pub type Scalar<Q> = uom::si::Quantity<<Q as Quantity>::Dimension, uom::si::SI<f64>, f64>;
pub trait UnitOf<Q: Quantity> { fn to_si(number: f64) -> f64; fn from_si(number: f64) -> f64; }
pub trait Cross<R: Quantity>: Quantity { type Output: Quantity; }

// frames.rs
pub struct Vec3<F: Frame, Q: Quantity> { .. }
impl<F: Frame, Q: Quantity> Vec3<F, Q> {
    pub fn new<U: UnitOf<Q>>(x: f64, y: f64, z: f64) -> Self;
    pub fn get<U: UnitOf<Q>>(self) -> Vector3<f64>;
    pub fn zeros() -> Self;
    pub const fn from_si(components: Vector3<f64>) -> Self;
    pub const fn si(&self) -> &Vector3<f64>;
    pub fn norm(self) -> Scalar<Q>;
    pub fn cross<R: Quantity>(self, other: Vec3<F, R>) -> Vec3<F, Q::Output> where Q: Cross<R>;
}
// Add, Sub, Neg, Mul<f64>, Div<f64> within one quantity; Rot<A, B> * Vec3<A, Q> -> Vec3<B, Q>

// time.rs
impl Micros { pub fn as_time(self) -> Time; }   // Time::new::<time::second>(self.as_seconds())

// imu.rs
pub struct Motion { pub rotation: Vec3<Body, RotationVector>, pub velocity: Vec3<Body, LinearVelocity>, pub duration: Time }
```

| Marker | Units from `uom::si::` |
|---|---|
| `Position` | `length` |
| `LinearVelocity` | `velocity` |
| `LinearAcceleration`: also specific force and accelerometer bias | `acceleration` |
| `RotationVector` | `angle` |
| `AngularRate`: also gyroscope bias | `angular_velocity` |

| Products | |
|---|---|
| `LinearVelocity * Time = Position` | `AngularRate x Position = LinearVelocity` |
| `LinearAcceleration * Time = LinearVelocity` | `AngularRate x LinearVelocity = LinearAcceleration` |
| `AngularRate * Time = RotationVector` | `RotationVector x RotationVector = RotationVector` |
| each also as a division by `Time` | `RotationVector x LinearVelocity = LinearVelocity`, and the other way round |

Two macros declare them, `rates!` and `cross_products!`; a third, `quantities!`, declares the markers. The unit alone settles the quantity: `Vec3::<Ned, _>::new::<length::meter>(..)` is a `Position`.

Smaller changes:

- `clippy.toml`: allow `"uom::si::Quantity"` and `"strapdown::uom::si::Quantity"`, with the reason that `uom` is only used with floats here.
- CI, job Test: a step `RUSTC_BOOTSTRAP=1 cargo test --doc --workspace` with the comment "Stable Rust doesn't check the error codes of `compile_fail` tests." The pull request proposes the same line for `AGENTS.md`.
- `benchmarks/`: build once without `--locked`, so that its lock file gets `uom`.
- Log records: each conversion names its unit next to the field that has it, for example `position_ecef_m: components::<length::meter, _, _>(start.position)`.

- [ ] **Tests, `quantity.rs` and `frames.rs`:**
  - `Vec3::<Body, Position>::new::<length::centimeter>(50.0, -25.0, -100.0).get::<length::meter>() == Vector3::new(0.5, -0.25, -1.0)`.
  - For 10,000 random numbers `x`: the bits of `new::<angle::degree>(x, ..).si().x` are those of `x.to_radians()`; of `new::<length::meter>` those of `x`, also for `-0.0`, NaN and infinity.
  - `(rate * duration) / duration == rate` for `Vec3<Body, AngularRate>` with a duration of 2 s, and `(rate * duration).si() == &(rate.si() * 2.0)`.
  - `cross` gives the same bits as nalgebra's for each of the five products.
- [ ] **Test, `time.rs`:** for 10,000 random `m` below 1e12, the bits of `Micros(m).as_time().value` are those of `Micros(m).as_seconds()`.
- [ ] **Doc tests on `Vec3`:** `position + velocity * Time::new::<time::second>(60.0)` compiles; `position + velocity` is `compile_fail,E0308`. A lever arm given in degrees is `compile_fail,E0308`. The tests for `Rot` and `NavState` that exist still fail with the code they name.
- [ ] Commit: `Give vectors a quantity`

---

### Task 3: A place on the Earth that is checked

**Files:** `crates/strapdown/src/earth.rs`, and the 27 files that call `from_degrees` (58 calls), with `benchmarks/`.

**Produces:**

```rust
impl Geodetic {
    /// # Errors
    /// `NonFinite { what: "geodetic position" }`; `Invalid { what: "latitude" }` beyond 90 degrees either way.
    pub fn new(latitude: Angle, longitude: Angle, height: Length) -> Result<Self, NavError>;
    pub const fn latitude(&self) -> Angle;
    pub const fn longitude(&self) -> Angle;
    pub const fn height(&self) -> Length;
}
```

- `from_degrees` goes: it took a height in metres next to two angles, and nothing checked them. A test file that needs places gets a small function of its own, `fn place(latitude_degrees: f64, longitude_degrees: f64, height_meters: f64) -> Geodetic`. `const fn origin()` becomes a plain function.
- A longitude may be anything finite. 190° east is 170° west, and `to_ecef` handles it.
- `from_ecef` builds its result inside the module. Its latitude comes from an arctangent and can't be out of range.
- The importers take a fix whose latitude is out of range as one without a position. Until now it became a place beyond the pole.
- `ekf2.rs` asks for degrees by name: `place.latitude().get::<angle::degree>()`.

- [ ] **Tests, `earth.rs`:** exactly 90° and −90° are accepted; 90.000001° is `Invalid { what: "latitude" }`; a NaN or infinity in each of the three places is `NonFinite`; `Geodetic::new` with 45°, 10°, 100 m has the bits of `45_f64.to_radians()` as its latitude; `from_ecef(to_ecef(..))` at a pole gives a latitude that `new` accepts.
- [ ] **Test, `import_sensor_logger.rs`:** a recording in which one fix has the latitude 95 is imported, and `dropped_fixes` is one more than without that change.
- [ ] **Doc tests on `new`:** `Geodetic::new(Angle::new::<angle::degree>(45.0), ..)` compiles; `Geodetic::new(45.0, ..)` is `compile_fail,E0308`.
- [ ] Commit: `Check a geodetic position where it is made`

---

### Task 4: An attitude from roll, pitch and heading

Tried in `dcb9ff1`. Today 11 files build or read such an attitude by hand, with `UnitQuaternion::from_euler_angles` and three bare numbers.

**Files:** `crates/strapdown/src/frames.rs`, `crates/strapdown-physics/src/trajectory.rs`, all callers of `from_euler_angles` and `euler_angles`, `benchmarks/src/{route, simulation}.rs`, `benchmarks/src/contenders/ekf2.rs`, `benchmarks/tests/contenders.rs`.

**Produces:**

```rust
// strapdown
pub trait NorthEastDown: Frame {}            // Ned and Ltp
pub struct RollPitchHeading { pub roll: Angle, pub pitch: Angle, pub heading: Angle }   // Default: level, heading north
impl<Local: NorthEastDown> Rot<Body, Local> {
    pub fn from_roll_pitch_heading(angles: RollPitchHeading) -> Self;
    pub fn roll_pitch_heading(self) -> RollPitchHeading;
}
// strapdown-physics
pub struct RollPitchHeadingRate { pub roll: AngularVelocity, pub pitch: AngularVelocity, pub heading: AngularVelocity }  // Default: zero
pub struct LocalMotion { .., pub attitude: RollPitchHeading, pub attitude_rate: RollPitchHeadingRate }
pub struct Stationary { pub attitude: RollPitchHeading }
```

The struct has named fields because three `Angle`s in a row could be swapped. `place.ned_to_ecef() * Rot::<Body, Ned>::from_roll_pitch_heading(angles)` has the bits of today's product of quaternions.

- [ ] **Tests, `frames.rs`:** with a heading of 90° the x axis points east to 1e-15; with a pitch of 90° it points up; with a roll of 90° the y axis points down. Angles of 10°, −20° and 130° come back to 1e-15 rad. The bits of the quaternion are those of `UnitQuaternion::from_euler_angles(roll, pitch, heading)` for 1,000 random attitudes.
- [ ] **Doc tests:** `RollPitchHeading { heading: Angle::new::<angle::degree>(90.0), ..RollPitchHeading::default() }` compiles; `heading: 90.0` is `compile_fail,E0308`.
- [ ] `grep -rn "euler" crates benchmarks/src benchmarks/tests` finds nothing but `frames.rs`.
- [ ] Commit: `Make an attitude from named angles`

---

### Task 5: Noise that knows its unit

`noise.rs` was tried in `dcb9ff1`.

**Files:** create `crates/strapdown/src/noise.rs`. Change `process.rs`, `ins.rs`, `crates/strapdown-physics/src/{sensors.rs, lib.rs}`, `crates/strapdown-cli/src/config.rs`, `benchmarks/src/{simulation, page}.rs`, `benchmarks/src/contenders/strapdown.rs`, and every test with an `InsNoise`, `Coast` or `ImuErrors`.

**Produces:**

```rust
pub struct AccelNoise(f64);     // m/s^2 per root hertz, which is m/s per root second
pub struct GyroNoise(f64);      // rad/s per root hertz, which is rad per root second
pub struct AccelBiasWalk(f64);  // m/s^2 per root second
pub struct GyroBiasWalk(f64);   // rad/s per root second
```

| Constructor, `<U>(number: f64) -> Self` | `AccelNoise` | `GyroNoise` | `AccelBiasWalk` | `GyroBiasWalk` |
|---|---|---|---|---|
| `per_root_hertz` | `UnitOf<LinearAcceleration>` | `UnitOf<AngularRate>` | | |
| `per_root_second` | | | `UnitOf<LinearAcceleration>` | `UnitOf<AngularRate>` |
| `per_root_hour`, divides by 60 | `UnitOf<LinearVelocity>` | `UnitOf<RotationVector>` | `UnitOf<LinearAcceleration>` | `UnitOf<AngularRate>` |

All four also have `const fn from_si(number: f64)`, `const fn si(self) -> f64` and `const fn times(self, factor: f64)`.

```rust
pub struct InsNoise<const E: usize> { pub accel: AccelNoise, pub gyro: GyroNoise, pub accel_bias: AccelBiasWalk, pub gyro_bias: GyroBiasWalk, pub extra: [f64; E] }
pub struct Coast { pub acceleration: AccelNoise, pub rotation: GyroNoise }   // ProcessModel::Input = Micros
impl ImuErrors { pub fn perfect() -> Self; pub fn bmi088() -> Self; }        // were constants
```

- A line of a datasheet can be typed in as it stands: `GyroNoise::per_root_hertz::<degree_per_second>(0.014)`, `GyroNoise::per_root_hour::<angle::degree>(0.3)`, `AccelNoise::per_root_hertz::<standard_gravity>(175e-6)`.
- `Coast` takes `Micros`, which can't be negative. `Ins` has one at hand and turns it into seconds today.
- `InsConfig::check`, which `Ins::new` calls, also refuses negative values, and says which one: `NonFinite` or `Invalid` with `what` one of `"accelerometer noise"`, `"gyroscope noise"`, `"accelerometer bias walk"`, `"gyroscope bias walk"`, `"extra state noise"`, `"coasting acceleration"`, `"coasting rotation"`; and `NonFinite { what: "gnss lever arm" }`. They replace `"ins config"`. Zero is allowed.
- `SimulatedSensors::new` checks as before. `f64::MAX` stays the limit of a perfect sensor and is given in SI units, since in g it would overflow.

- [ ] **Tests, `noise.rs`:** `GyroNoise::per_root_hertz::<degree_per_second>(0.014).si() == 0.014_f64.to_radians()`; `per_root_hour::<angle::degree>(0.3).si() == 0.3_f64.to_radians() / 60.0`; `AccelNoise::per_root_hertz::<standard_gravity>(175e-6).si() == 175e-6 * 9.80665`; `AccelNoise::per_root_hour::<meter_per_second>(0.06).si() == 1e-3`; `from_si(x).times(5.0).si() == x * 5.0`.
- [ ] **Test, `ins.rs`:** for each of the four densities, an extra state and both fields of `Coast`: NaN gives `NonFinite`, −1 gives `Invalid`, both with the right `what`; 0 is accepted.
- [ ] **Test, `sensors.rs`:** the nine numbers of `bmi088()` have the bits of the old constant, written out in the test.
- [ ] **Doc tests:** `let noise: GyroNoise = AngularVelocity::new::<degree_per_second>(0.014);` is `compile_fail,E0308`, next to the constructor that compiles.
- [ ] Commit: `Give noise densities types of their own`

---

### Task 6: Covariances, fixes and the start

`covariance.rs` was tried in `dcb9ff1`.

**Files:** create `crates/strapdown/src/covariance.rs`. Change `gnss.rs`, `start.rs`, `state.rs`, `estimator.rs`, `ins.rs`, `ins/gates.rs`, `crates/strapdown-physics/src/{sensors, trajectory}.rs`, `crates/strapdown-cli/src/{import/mod, log/records, replay, score}.rs`, `benchmarks/src/{harness, simulation}.rs`, `benchmarks/src/contenders/*.rs`, and their tests.

**Produces:**

```rust
/// Of the first `D` components of a `Vec3<F, Q>`; with `D = 2` and `Ned`, north and east.
pub struct Covariance<F: Frame, Q: Quantity, const D: usize = 3> { .. }
impl<F: Frame, Q: Quantity, const D: usize> Covariance<F, Q, D> {
    pub fn from_standard_deviations<U: UnitOf<Q>>(deviations: [f64; D]) -> Self;
    pub const fn from_si(matrix: SMatrix<f64, D, D>) -> Self;
    pub const fn si(&self) -> &SMatrix<f64, D, D>;
}
impl<A: Frame, B: Frame, Q: Quantity> Mul<Covariance<A, Q>> for Rot<A, B> { type Output = Covariance<B, Q>; }

pub enum FixVelocity {
    None,
    Ground { north: Velocity, east: Velocity, covariance: Covariance<Ned, LinearVelocity, 2> },
    Full { velocity: Vec3<Ecef, LinearVelocity>, covariance: Covariance<Ned, LinearVelocity> },
}
impl<T: RealField + Copy> PositionModel<T> { pub fn new(fix: &GnssFix, lever_arm: Vec3<Body, Position>) -> Result<Self, NavError>; }
impl<T: RealField + Copy> VelocityModel<T> {
    pub fn new(fix_position: &Vec3<Ecef, Position>, covariance: &Covariance<Ned, LinearVelocity>,
               lever_arm: Vec3<Body, Position>, rate: Vec3<Body, AngularRate>) -> Result<Self, NavError>;
}
impl<T: RealField + Copy> GroundVelocityModel<T> {
    pub fn new(covariance: &Covariance<Ned, LinearVelocity, 2>, lever_arm: Vec3<Body, Position>, rate: Vec3<Body, AngularRate>) -> Self;
}
impl<T: RealField + Copy, const E: usize, const N: usize> NavState<T, E, N> {
    pub fn new(position: Vec3<Ecef, Position>, velocity: Vec3<Ecef, LinearVelocity>, attitude: Rot<Body, Ecef>) -> Self;  // no biases, extra states zero
    pub fn with_biases(self, accel_bias: Vec3<Body, LinearAcceleration>, gyro_bias: Vec3<Body, AngularRate>) -> Self;
    pub fn accel_bias(&self) -> Vec3<Body, LinearAcceleration>;
    pub fn gyro_bias(&self) -> Vec3<Body, AngularRate>;
}
impl StartState { pub fn covariance<T, const E: usize, const N: usize>(&self, extra: [f64; E]) -> Result<SMatrix<T, N, N>, NavError>; }
```

- `from_si` doesn't check a covariance, and its docs say so. `from_standard_deviations` gives a negative deviation a negative variance: squared, a receiver's −1 for "no accuracy" would look like a good one. `Ins::handle` goes on refusing a fix whose covariance isn't symmetric and positive definite.
- A covariance turns by the expression that `ned_covariance_in_ecef` and `Ins::solution` have now: `rotation * covariance * rotation.transpose()`, from left to right.
- `StartState::covariance` refuses a deviation, also an extra one, that isn't finite (`NonFinite`) or is negative (`Invalid`), and says which one: `what` is one of `"start position sigma"`, `"start velocity sigma"`, `"start tilt sigma"`, `"start heading sigma"`, `"start accel bias sigma"`, `"start gyro bias sigma"`, `"start extra sigma"`. It passes on the error of a position without a latitude. Until now that gave NaNs, which the filter then refused without saying why. Zero is allowed; `benchmarks/` uses it. Callers write `Dense::new(start.covariance([])?)?`.
- `Ins::solution` can't fail. Its covariances stay NaN if there is no latitude, as documented.
- The biases in `NavState` stay `Vector3<T>` inside, because `Vec3` has no scalar type yet. Stage 2 adds one; see the end.

- [ ] **Tests, `covariance.rs`:** deviations of 50 cm, 50 cm and 100 cm give 0.25, 0.25 and 1.0 on the diagonal and 0 elsewhere; `rotation * covariance` has the bits of `r * c * r.transpose()`; turning there and back is the same to 1e-12.
- [ ] **Tests, `start.rs`:** each of the six deviations and an extra one: NaN is `NonFinite`, −1 is `Invalid`, 0 is accepted. A start at the Earth's centre is `NearEarthCentre`.
- [ ] **Tests, `state.rs`:** `with_biases(a, g)` followed by the getters gives `a` and `g` for `f64`, bit for bit, and to 1e-6 of their size for `f32`.
- [ ] **Doc tests:** a `Covariance<Ned, Position>` for one of `<Ecef, Position>` is `compile_fail,E0308`. So is a bare `tilt: 0.3` in `StartSigmas`.
- [ ] Commit: `Give covariances a frame and a quantity`

---

### Task 7: Simulated motion and receiver

**Files:** `crates/strapdown-physics/src/{trajectory, sensors}.rs`, its README and tests, `crates/strapdown-cli/tests/import_table.rs`, `benchmarks/src/{route, simulation}.rs`, `benchmarks/tests/contenders.rs`.

**Produces:**

```rust
pub trait Trajectory { fn at(&self, time: Time) -> LocalMotion; }
impl Weave {
    /// # Errors
    /// `NonFinite { what: "weave" }`; `Invalid` with `what` "weave speed", "weave period" or "weave roll frequency" if that isn't more than zero.
    pub fn new(speed: Velocity, acceleration: Acceleration, period: Time, roll_rate: AngularVelocity, roll_frequency: Frequency) -> Result<Self, NavError>;
}
pub struct GnssErrors { pub position_ned: [Length; 3], pub velocity_ned: [Velocity; 3], .. }
```

- The five arguments of `Weave::new` have five types, so none can be swapped. The paragraph in the docs on what a zero breaks goes. `Weave::default()` stays. The constant `DRIVE` in `gate_recovery.rs` becomes a function.
- `[4.0, 4.0, 8.0].map(Length::new::<length::meter>)` keeps three deviations on one line.

- [ ] **Tests, `trajectory.rs`:** zero and −1 for speed, period and roll frequency are `Invalid` with the right `what`; NaN in each of the five is `NonFinite`; an acceleration and a roll rate of zero are accepted. `Weave::new` with the numbers of the default equals `Weave::default()`.
- [ ] **Doc test:** `weave.at(Time::new::<time::second>(1.0))` compiles; `weave.at(1.0)` is `compile_fail,E0308`.
- [ ] Commit: `Give simulated motion and receivers units`

---

### Task 8: Names and types in the program

**Files:** `crates/strapdown-cli/src/{main, config, replay, score}.rs`, `src/replay/{error, warning}.rs`, `src/import/{mod, error, table, sensor_logger}.rs`, its README and tests, `README.md`, `examples/replay.toml`, `benchmarks/{RESULTS.md, recordings.toml}`, `benchmarks/src/{recordings, harness, page}.rs`, `benchmarks/tests/{program, tuning}.rs`.

**Config keys.** SI units and radians, as in the logs. The numbers in existing files stay valid; only the names change.

| Now | Then |
|---|---|
| `accel_noise` | `accel_noise_m_s2_per_sqrt_hz` |
| `gyro_noise` | `gyro_noise_rad_s_per_sqrt_hz` |
| `accel_bias_walk` | `accel_bias_walk_m_s2_per_sqrt_s` |
| `gyro_bias_walk` | `gyro_bias_walk_rad_s_per_sqrt_s` |
| `gnss_lever_arm_m`, `solution_interval_s` | stay |
| `gnss_scale`, `gate`, `gate_probability`, `gate_inflation`, `gate_forced_after` | stay: a switch, a count and ratios |

- `EstimatorConfig`'s fields have the names of the keys. The checks name the new keys, for example `"gyro_noise_rad_s_per_sqrt_hz: it must be zero or more"`.
- The flag becomes `--fix-offset-s <SECONDS>`, like `fix_offset_s` in `recordings.toml`. In `RESULTS.md` the command below the tables is changed by hand; the tables stay.
- `Summary::{position_nis_per_degree_of_freedom, velocity_nis_per_degree_of_freedom}` and `WithheldScore::position_nis_per_degree_of_freedom`. `MeasurementReport::nis` isn't divided, so the same name for both was a trap. The printed headings stay, and so do the names in the fixture of `replay_baseline.rs`.
- `ErrorSummary` has `Length`s, and `horizontal_distances` returns them. `benchmarks/` takes metres out where it makes its score.
- `TableOptions::fix_offset` and `SensorLoggerOptions::fix_offset` are a `Time`.

- [ ] **Tests, `replay.rs`:** a config with each old key fails before anything is written, and the message has the old key and the new one. It does so without any code for it: serde says ``unknown field `accel_noise`, expected one of …`` and lists the valid keys. −1 under each new key is refused with that key's name.
- [ ] **Test, `config.rs`:** a config with all four keys gives an `InsConfig` whose `noise.gyro.si()` and so on have the bits of the numbers in the file. The defaults are 0.05, 1e-3, 1e-3 and 1e-5.
- [ ] **Test, `import_table.rs`:** `--fix-offset 0.8` is refused by clap; `--fix-offset-s 0.8` works. The library refuses `Time::new::<time::second>(11.0)` with the message that it has now.
- [ ] `same_bytes.sh` finds the new names by itself. Tried: renaming the keys and the flag alone changes none of the 464 hashes.
- [ ] Commits: `Name the unit in every config key`, `Name the unit of the fix offset`, `Say that a NIS is per degree of freedom`, `Give the errors of a track a unit`

---

### Task 9: The rule in writing, and a last look

**Files:** `docs/superpowers/specs/2026-12-21-strapdown-v2-design.md`, the READMEs.

- [ ] For `AGENTS.md`, which its owner changes, the pull request proposes this under Code: "A public argument, field or result that has a unit has a type that says so: `uom` for a number, `Vec3<Frame, Quantity>` for a vector, `Covariance` for a covariance, the types in `strapdown::noise` for a density. A bare number is for ratios and counts. In a config file, a log or a flag, the unit is in the name. Import modules of units, not units."
- [ ] The design gets the same rule under "Frames and numbers", with the reason: v1 mixed up degrees and radians. The sentence there about "a small in-house wrapper" names the quantity too.
- [ ] Look through every hit of the command below, which leaves out the tests. A hit that can be reached from outside the crate is in the table "Stays bare", or it is a fault. It also lists private fields and arguments, which may stay bare; it can't tell them apart where an argument has a line of its own.

```bash
for file in $(find crates/*/src -name '*.rs'); do
  awk -v file="$file" '/#\[cfg\(test\)\]/{exit} {print file ":" NR ": " $0}' "$file"
done | grep -E ':[0-9]+: +(pub (const )?fn .*|fn at.*|(pub )?[a-z_0-9]+: .*)(f64|Matrix|Vector)'
```

- [ ] All checks from the top, on a fresh clone with its own `target/`.
- [ ] Commit: `Write down the rule for units`

---

## What stage 2 has to change

`plan-draft.md` was written before this. No task here depends on it.

- Its Task 5 adds a scalar type as `Vec3<F, T = f64>`. It becomes `Vec3<F, Q, T = f64>`, and `NavState`'s biases can then be `Vec3<Body, _, T>` with public fields.
- `force`, `moment` and `torque` need two more lines in `quantities!` (`Force` and `Torque`; both names exist in `uom` too, so pick others) and `Position x force = torque` in `cross_products!`.
- `mass`, `height`, `thrust` and airspeed are `uom` quantities. For `f32`, `uom` needs its feature `f32`.
- `Wind::Steady(Vec3<Ned>)` becomes `Vec3<Ned, LinearVelocity>`.
- `trim(airspeed, climb_angle, turn_radius)` takes a `Velocity`, an `Angle` and a `Length`.

## Decisions taken

The tasks follow these. The owner of the repository can overrule each in the review.

1. **Config keys** are in SI units and radians, as the logs are. `gyro_noise_rad_s_per_sqrt_hz` is long but can't be misread, and the numbers in configs stay as they are.
2. **The flag** `--fix-offset` becomes `--fix-offset-s`.
3. **`Geodetic::from_degrees` goes.** The price is `Geodetic::new(Angle::new::<angle::degree>(45.0), …)?` everywhere.
4. **Some input that the library took silently becomes an error:** a negative noise density, a negative deviation of the start, a latitude beyond 90°.
5. **A density is checked by `Ins::new` and `SimulatedSensors::new`, not where it is made.** So a variable of type `GyroNoise` can hold −1, but no filter runs with it. The other way, every `GyroNoise::per_root_hertz(..)` needs a `?`, and so does `ImuErrors::bmi088()`.
6. **`LinearVelocity` and `LinearAcceleration`** are the names. Plain `Velocity` and `Acceleration` clash with `uom`'s, which callers import as well.
7. **`RUSTC_BOOTSTRAP=1` in CI**, for one step. It switches on unstable features of a stable compiler. Without it, nothing notices when a "must not compile" test fails for the wrong reason.
