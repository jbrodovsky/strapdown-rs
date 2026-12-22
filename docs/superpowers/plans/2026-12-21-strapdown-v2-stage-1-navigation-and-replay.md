# strapdown v2 stage 1: navigation and replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an ECEF inertial navigation system on `estimate`, check it against exact truth, replay recorded IMU and GNSS data through it with an EKF and a UKF, and compare it with `fusion-nav` and PX4's EKF2.

**Architecture:** `strapdown` holds frames, Earth model, mechanization, filter models, events and `Ins<F>`, which works with any Gaussian filter from `estimate`. `strapdown-physics` produces exact motion and simulated sensors. `strapdown-cli` imports, logs and replays recordings. A separate, unpublished `benchmarks` workspace compares v2 with v1 and with the other filters.

**Tech Stack:** Rust 1.100, nalgebra 0.35, `estimate` 0.4, ChaCha random numbers, MCAP logs with JSON messages, TOML config, SVG plots.

**Spec:** `docs/superpowers/specs/2026-12-21-strapdown-v2-design.md`

## Global Constraints

- v2 replaces v1 at the repository root, on a base branch named `v2`. Every feature is merged into `v2` by pull request, and `v2` goes into `main` as one bulk change at release. Nothing here targets `main`. See Branches and pull requests.
- Run every command from the repository root unless the step says otherwise.
- nalgebra 0.35 with `default-features = false, features = ["libm-force"]`; Rust 1.100; edition 2024; `rand_core` 0.10; `estimate = "=0.4.0"`.
- `strapdown` and `strapdown-physics` are `no_std`, allocate nothing, and build for `thumbv7em-none-eabihf`. Call `libm::` directly for `sin`, `cos`, `sqrt` and similar.
- Nothing under `crates/` may need a C compiler. `benchmarks/` may.
- Library code never panics: no `unwrap`, `expect` or `panic!` outside tests. Every public item is documented.
- Crates start at version 0.1.0 with licence `MIT OR Apache-2.0`.
- No general algorithm is written here. Filters, gating and consistency statistics belong in `estimate`.
- SI units and radians everywhere inside the code. Degrees only in config files and `Geodetic::from_degrees`.
- Never write to `data/raw` or `data/`: they hold the only copies of the recordings, and another process may be rebuilding `data/`. Never commit a private recording or anything derived from one that shows a location.
- `.gitignore` ignores any folder named `data` and all `*.mcap` files. Put test files in `tests/fixtures/`.
- Commit messages carry no attribution lines.

## Branches and pull requests

`v2` starts from `main` at `2f4b3f8`. Its first commit adds the design and this plan. The research notes stay uncommitted until James says otherwise.

| Feature branch | Tasks | Delivers |
|---|---|---|
| `v2-foundation` | 1, 2 | v1 removed, new workspace and CI, frames, Earth model |
| `v2-mechanization` | 3, 4 | Mechanization, checked against exact motion |
| `v2-ins` | 5 to 8 | The INS, simulated sensors, consistency checks |
| `v2-recordings` | 9 to 11 | Logs and both importers |
| `v2-replay` | 12 | Replay from a config file |
| `v2-v1-comparison` | 13 | The check against v1 |
| `v2-gating` | 14 | Gating and consistency from `estimate` |
| `v2-head-to-head` | 15, 16 | The comparison with `fusion-nav` and EKF2 |

- Feature names use a hyphen because Git can't hold both a `v2` branch and a `v2/...` branch.
- Each feature becomes one pull request into `v2` once its tasks pass and every CI job is green. James merges it.
- If the previous feature isn't merged yet, branch from it and use it as the pull request's base. GitHub changes the base to `v2` when the earlier one merges.
- Paper scripts in `papers/` that use `analysis/` or `conf/` stop working on `v2`. Run them from `main`, and from `release/1.x` after the bulk merge.
- When `main` changes, merge it into `v2` through a pull request before starting the next feature. Where `main` edited a v1 file that `v2` removed, keep it removed. This keeps the final bulk merge free of surprises.

## Review Focus

1. **A NaN or infinite IMU or GNSS value:** an error that names the sensor, the estimate left as it was, and the next good sample still accepted (Task 7).
2. **A fix older than the filter's current time:** reported as unused, never fused as if it were fresh (Task 7).
3. **A log cut short by a crash:** every complete message is returned, then an error, never a panic (Task 9).
4. **A recording folder that is empty, lacks a sensor, or whose GNSS outlives its IMU:** the message names the missing file, or replay ends normally and counts the unused fixes. All three exist in `data/raw` (Task 10).
5. **Replay output that would overwrite its input:** refused before anything is written (Task 12).

## What was tried first

The equations below were compiled and run in a throwaway program for this plan. Later tasks assert these results with some margin.

| Check | Result |
|---|---|
| Standing still for 1 h, equator, 45° and both poles, 100 Hz | At most 0.28 mm |
| 600 s hard manoeuvre, 100 Hz; the same across the pole | 19.4 mm; 19.4 mm |
| Transition and measurement Jacobians against central differences | Worst entry off by 4.4e-6 and 3.0e-6 |
| NEES (15 expected), EKF, 1,000 runs | 15.17; allowed band 14.66 to 15.34 |
| NEES, 100 runs: EKF and UKF, `f32` and `f64` | 15.72 to 15.73; allowed band 13.95 to 16.09 |
| The same with a 10 s hole in the IMU data | EKF 15.00, UKF 15.05, but only for the one hole tried: see the next section |
| v1 against v2, same increments, 60 s, 25 to 1,000 Hz | 0.54 m falling to 0.090 m |

Two findings changed the design slightly, and the design document now says the same:

- **The IMU step is split at each fix.** Assuming constant speed across the 4 ms between the last IMU sample and a fix pushed NEES to 16.9 over 400 runs, because it looks like accelerometer bias.
- **A hole in the IMU data is never crossed silently.** Up to 1 s it becomes an explicit gap, bridged at constant velocity with large noise. The limit was 5 s until Task 8's review moved the hole around: when the vehicle turned during a hole of 3 s or more, the NEES reached hundreds. A longer hole ends the run, and a fresh one starts after it from the recording's own fix and attitude. Two recordings have holes of 15 and 27 minutes.

## File structure

```text
strapdown-rs/   (on the v2 branch)
  Cargo.toml  Cargo.lock  rust-toolchain.toml  clippy.toml  rustfmt.toml  katex-header.html
  crates/strapdown/src/
    lib.rs      re-exports, crate docs         process.rs  noise, Jacobian, gap bridging
    error.rs    NavError                       gnss.rs     fixes and measurement models
    time.rs     Micros                         start.rs    starting state and its uncertainty
    frames.rs   Vec3, Rot, TangentPlane        events.rs   SensorEvent, SensorSource
    earth.rs    Geodetic, gravity              ins.rs      Estimator, Ins, NavSolution
    imu.rs      increments, corrections
    state.rs    NavState, mechanize
  crates/strapdown-physics/src/
    trajectory.rs  exact prescribed motion     sensors.rs  IMU and GNSS errors, event source
  crates/strapdown-physics/tests/   mechanization.rs, consistency.rs
  crates/strapdown-cli/src/
    main.rs     arguments only                 replay.rs   build estimators, run, summarise
    config.rs   TOML                           score.rs    withheld fixes and errors
    log.rs      MCAP read and write            plot.rs     SVG ground track
    import/     sensor_logger.rs, table.rs
  examples/replay.toml
  benchmarks/   its own workspace: src/v1.rs, src/contenders/, src/tune.rs, src/main.rs, RESULTS.md
  .github/workflows/ci.yml
  papers/  docs/   kept as they are
```

---

### Task 1: Workspace, time and typed frames

**Files:**
- Remove: `core/`, `sim/`, `geonav/`, `analysis/`, `book/`, `conf/`, `examples/`, `justfile`, `pyproject.toml`, `uv.lock`, and the workflows `rust.yml`, `python.yml`, `deploy-book.yml`, `publish.yml` and `copilot-setup-steps.yml`
- Replace: `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `clippy.toml`, `rustfmt.toml`, `.cargo/config.toml`, `README.md`, `AGENTS.md`, `CLAUDE.md`, `CONTRIBUTING.md`, `.github/copilot-instructions.md`
- Create: `crates/strapdown/{Cargo.toml,README.md,src/lib.rs,src/error.rs,src/time.rs,src/frames.rs}`, `.github/workflows/ci.yml`, `LICENSE-MIT` (today's `LICENSE`, renamed), `LICENSE-APACHE`

**Interfaces:**
- Produces:
  - `Micros(pub u64)`: `as_seconds(self) -> f64`, `since(self, earlier: Self) -> Option<Self>`, `from_seconds(f64) -> Option<Self>`; ordered, `Copy`.
  - Zero-size frame tags `Ecef`, `Ned`, `Ltp`, `Body`, each implementing marker trait `Frame`.
  - `Vec3<F>` (`f64`, `Copy`): `new(x, y, z)`, `zeros()`, `from_raw(Vector3<f64>)`, `raw(&self) -> &Vector3<f64>`, `norm`, `dot`, `cross`, and `+`, `-`, negation, `* f64`, `/ f64` within one frame.
  - `Rot<From, To>` around `UnitQuaternion<f64>`: `identity`, `from_raw`, `raw`, `inverse() -> Rot<To, From>`, `Rot<B, C> * Rot<A, B> -> Rot<A, C>`, `Rot<A, B> * Vec3<A> -> Vec3<B>`.
  - `NavError` (`#[non_exhaustive]`): `Filter(FilterError)`, `NonFinite { what: &'static str }`, `TimeMismatch { expected: Micros, found: Micros }`, `NearEarthCentre`, `Invalid { what: &'static str }`. It implements `core::error::Error` and `Display`.

- [ ] **Step 1: Remove v1 in a commit of its own,** `"Remove v1 from the v2 branch"`, so the new code can be reviewed without the deletions. Everything stays in `main`'s history. Use `git rm`, which leaves untracked files such as `data/` alone.
- [ ] **Step 2: Create the workspace.** Members `crates/*`, `exclude = ["benchmarks"]`, resolver 3. Copy the `[workspace.lints.*]` tables, `clippy.toml` and `rustfmt.toml` from `estimate` at commit `97f909a`, and allow `as_conversions` with the reason "`u64` microseconds to `f64` seconds has no `From`". The toolchain file is `estimate`'s: channel 1.100, target `thumbv7em-none-eabihf`. In `.cargo/config.toml` keep only `RUST_BACKTRACE`, the `katex-header.html` rustdoc flag and the aliases `lint`, `fmt-check` and `docs`. The README, `AGENTS.md` and the other guides become short v2 versions that point to the design. `lib.rs` re-exports `estimate` and `nalgebra`.
- [ ] **Step 3: Write the failing tests** in `time.rs` and `frames.rs`, plus a `compile_fail` doctest on `Vec3` that adds a `Vec3<Ned>` to a `Vec3<Ecef>`.

```rust
#[test]
fn time_never_runs_backwards_silently() {
    assert_eq!(Micros(5).since(Micros(2)), Some(Micros(3)));
    assert_eq!(Micros(2).since(Micros(5)), None);
    assert_eq!(Micros::from_seconds(-1.0), None);
    assert_eq!(Micros::from_seconds(f64::NAN), None);
}
#[test]
fn rotations_compose_and_invert() {
    let a: Rot<Body, Ned> = Rot::from_raw(UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3));
    let b: Rot<Ned, Ecef> = Rot::from_raw(UnitQuaternion::from_euler_angles(-1.0, 0.4, 2.0));
    let v = Vec3::<Body>::new(1.0, 2.0, 3.0);
    assert!(((b * a) * v - b * (a * v)).norm() < 1e-14);
    assert!(((b * a).inverse() * ((b * a) * v) - v).norm() < 1e-14);
}
```

- [ ] **Step 4: Run** `cargo test -p strapdown`. Expected: it fails to compile because the types don't exist.
- [ ] **Step 5: Implement** the three modules to the interfaces above.
- [ ] **Step 6: Run** `cargo test -p strapdown`. Expected: all pass, including the doctest.
- [ ] **Step 7: Write `.github/workflows/ci.yml`,** triggered by pushes to `v2` and `main` and by every pull request. Leave pull requests unfiltered by base branch, or one that builds on another feature gets no CI. Jobs: `cargo fmt --all --check`; `cargo clippy --workspace --all-targets -- -D warnings`; `cargo test --workspace --release`; `cargo doc --workspace --no-deps`; `cargo build -p strapdown --target thumbv7em-none-eabihf` (Task 4 adds `strapdown-physics`); and a job that fails if `cargo tree --workspace -e normal,build --prefix none` lists `cc`, `cmake` or `bindgen`. Run each locally. Expected: all exit 0 and the last lists none.
- [ ] **Step 8: Commit** `"Start the v2 workspace with typed frames and time"`

---

### Task 2: Earth model

**Files:**
- Create: `crates/strapdown/src/earth.rs`
- Modify: `crates/strapdown/src/frames.rs`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `Geodetic { latitude: f64, longitude: f64, height: f64 }` (radians, metres above the ellipsoid): `from_degrees(lat, lon, height)`, `to_ecef(&self) -> Vec3<Ecef>`, `from_ecef(&Vec3<Ecef>) -> Result<Self, NavError>`, `ned_to_ecef(&self) -> Rot<Ned, Ecef>`.
  - `earth_rate() -> Vec3<Ecef>`; `gravity(&Vec3<Ecef>) -> Vec3<Ecef>`; `gravity_gradient(&Vec3<Ecef>) -> Matrix3<f64>`.
  - `TangentPlane::new(Geodetic)`, `to_local(&Vec3<Ecef>) -> Vec3<Ltp>`, `to_ecef(&Vec3<Ltp>) -> Vec3<Ecef>`, `axes() -> Rot<Ltp, Ecef>`.

- [ ] **Step 1: Write the failing tests.** The two ECEF points were computed separately with 30-digit arithmetic, because a round trip alone can hide a shared mistake.

```rust
#[test]
fn matches_independent_ecef_points() {
    let near = |g: Geodetic, x, y, z| assert!((g.to_ecef() - Vec3::new(x, y, z)).norm() < 1e-6);
    near(Geodetic::from_degrees(40.0, -75.0, 100.0), 1266345.73570579, -4726066.62560219, 4078049.85096134);
    near(Geodetic::from_degrees(-33.5, 151.25, 2500.0), -4669581.97208284, 2561820.39557785, -3501714.13048564);
}
#[test]
fn round_trip_is_exact_everywhere_including_the_poles() {
    for lat in [-90.0, -89.99999, -45.0, 0.0, 1e-9, 60.0, 89.99999, 90.0] {
        for lon in [-180.0, -75.0, 0.0, 180.0] {
            for height in [-10e3, 0.0, 30e3, 1e6] {
                let r = Geodetic::from_degrees(lat, lon, height).to_ecef();
                let g = Geodetic::from_ecef(&r).unwrap();
                assert!((g.to_ecef() - r).norm() < 1e-8 && (g.height - height).abs() < 1e-8);
            }
        }
    }
    assert!(Geodetic::from_ecef(&Vec3::zeros()).is_err());
}
#[test]
fn gravity_is_right_at_the_equator_and_pole() {
    let g = |lat| gravity(&Geodetic::from_degrees(lat, 0.0, 0.0).to_ecef()).norm();
    assert!((g(0.0) - 9.7803253).abs() < 1.5e-4); // published normal gravity; J2 is up to 12 micro-g off
    assert!((g(90.0) - 9.8321849).abs() < 1.5e-4);
}
```

  Also add `plane_round_trip` (under 1e-8 m at 100 km) and `ned_down_points_against_height` (moving 1 m along `Ned` −z raises `height` by 1 m to 1e-6).
- [ ] **Step 2: Run** `cargo test -p strapdown earth`. Expected: compile failure.
- [ ] **Step 3: Implement.** Constants: a = 6378137.0, 1/f = 298.257223563, μ = 3.986004418e14, J2 = 1.082627e-3, ω = 7.292115e-5. The rest:
  - ECEF to geodetic: Bowring's formula with `atan2`, three passes, then `height = p·cosφ + z·sinφ − a·√(1 − e²·sin²φ)`. That height formula works at the poles. Return `NearEarthCentre` within 1 km of the centre.
  - Gravity: with n = |r| and s = z/n, `−μ/n³ · [x(1 + k(1 − 5s²)), y(1 + k(1 − 5s²)), z(1 + k(3 − 5s²))] + ω²[x, y, 0]`, where `k = 1.5·J2·(a/n)²`. The last term is the centrifugal part; add it once, here only.
  - Gradient: `μ/n³ · (3·r̂·r̂ᵀ − I)`.
- [ ] **Step 4: Run** `cargo test -p strapdown`. Expected: PASS.
- [ ] **Step 5: Commit** `"Add the WGS84 Earth model"`

---

### Task 3: IMU increments, state and mechanization

**Files:**
- Create: `crates/strapdown/src/imu.rs`, `crates/strapdown/src/state.rs`

**Interfaces:**
- Consumes: Tasks 1 and 2.
- Produces:
  - `ImuIncrement { angle: Vec3<Body>, velocity: Vec3<Body>, interval: Micros }`: raw sensor output.
  - `Motion { rotation: Vec3<Body>, velocity: Vec3<Body>, seconds: f64 }`: corrected for coning and sculling, in the body axes at the start of the interval. `Motion::corrected(previous: Option<&ImuIncrement>, current: &ImuIncrement) -> Motion`, `then(&self, next: &Motion) -> Motion`, `split(&self, fraction: f64) -> (Motion, Motion)`.
  - `NavState<T, const E: usize, const N: usize>` with `position: Vec3<Ecef>`, `velocity: Vec3<Ecef>`, `attitude: Rot<Body, Ecef>`, `accel_bias: Vector3<T>`, `gyro_bias: Vector3<T>`, `extra: SVector<T, E>`. `T: RealField + Copy`, and `N` must equal `15 + E`. Aliases `NavState15<T> = NavState<T, 0, 15>` and `NavState16<T> = NavState<T, 1, 16>`.
  - `NavState::cast::<U>() -> NavState<U, E, N>`, to compare an `f32` filter with `f64` truth.
  - `mechanize(&NavState<T, E, N>, &Motion) -> NavState<T, E, N>`, and crate-private `wide`/`narrow` conversions between `T` and `f64`.

- [ ] **Step 1: Write the failing tests.**

```rust
#[test]
fn split_then_join_gives_back_the_same_motion() {
    let m = Motion { rotation: Vec3::new(0.02, -0.05, 0.01), velocity: Vec3::new(0.1, 0.3, -0.98), seconds: 0.01 };
    let (a, b) = m.split(0.37);
    let joined = a.then(&b);
    assert!((joined.rotation - m.rotation).norm() < 1e-15 && (joined.velocity - m.velocity).norm() < 1e-15);
}
#[test]
fn corrections_hold_for_unequal_intervals() {
    // rate a + b t, force c + d t; the reference integrates 20,000 small steps
    for (h, previous) in [(0.01, 0.01), (0.01, 0.02), (0.004, 0.01)] {
        let (motion, reference) = linear_signal_case(h, previous);
        assert!((motion.rotation - reference.rotation).norm() < 5e-9);
        assert!((motion.velocity - reference.velocity).norm() < 5e-7);
    }
}
```

  `linear_signal_case` uses a = (0.5, −1.0, 0.7), b = (20, 5, −30), c = (1, 2, −9.8), d = (50, −80, 30). Its reference uses the midpoint rule for both the rotation and the rotated force. A fixed factor of 1/12 fails the second case by 7.5e-6 rad.
- [ ] **Step 2: Run** `cargo test -p strapdown`. Expected: compile failure.
- [ ] **Step 3: Implement** the corrections. With current increments Δθ, Δv over h, and previous ones Δθ′, Δv′ over h′:

```text
k  = h² / (6 h′ (h + h′))            // 1/12 when the intervals are equal; 0 with no previous sample
φ  = Δθ + k Δθ′×Δθ
u  = Δv + ½ Δθ×Δv + ⅙ Δθ×(Δθ×Δv) + k (Δθ′×Δv + Δv′×Δθ)
```

  Keep all three velocity terms: the ⅙ term and the k term only work together. `then` composes the rotations and adds `first.velocity + Exp(first.rotation)·next.velocity`. `split(f)` returns `(f·φ, f·u)` and `((1−f)·φ, Exp(−f·φ)·(1−f)·u)`.
- [ ] **Step 4: Implement** `mechanize`, with everything in `f64`, dt from `Motion`, and biases b_a and b_g widened from `T`:

```text
φ  = rotation − b_g dt
u  = velocity − b_a dt − ½ (b_g dt)×velocity
uₑ = (I − ½[ω×]dt) q u
g  = gravity(r + ½ v dt)
vₘ = v + ½ (uₑ + (g − 2 ω×v) dt)
v⁺ = v + uₑ + (g − 2 ω×vₘ) dt
r⁺ = r + ½ (v + v⁺) dt
q⁺ = normalise( Exp(−ω dt) q Exp(φ) )
```

  Check `N == 15 + E` with a `const` assertion.
- [ ] **Step 5: Run** `cargo test -p strapdown` and `cargo build -p strapdown --target thumbv7em-none-eabihf`. Expected: both pass.
- [ ] **Step 6: Commit** `"Add IMU corrections and the ECEF mechanization"`

---

### Task 4: Exact prescribed motion, and proof of the mechanization

**Files:**
- Create: `crates/strapdown-physics/{Cargo.toml,README.md,src/lib.rs,src/trajectory.rs,tests/mechanization.rs}`

**Interfaces:**
- Consumes: Tasks 1 to 3.
- Produces:
  - `LocalMotion { position, velocity, acceleration: Vec3<Ltp>, euler: Vector3<f64>, euler_rate: Vector3<f64> }`: roll, pitch, yaw relative to the tangent plane.
  - `trait Trajectory { fn at(&self, seconds: f64) -> LocalMotion; }`, implemented by `Stationary { euler }` and `Weave { speed, acceleration, period, roll_rate, roll_frequency }`. `Weave::default()` is 25 m/s, 6 m/s², 12 s, 0.6 rad/s, 2 Hz.
  - `PrescribedMotion<M: Trajectory>::new(origin: Geodetic, motion: M)`, `truth(Micros) -> NavState15<f64>` (zero biases), `increment(from: Micros, to: Micros) -> ImuIncrement`, `angular_rate(Micros) -> Vec3<Body>` (relative to inertial space).

- [ ] **Step 1: Write the failing tests** in `tests/mechanization.rs`, using a helper `peak_error(&PrescribedMotion<M>, interval: Micros, duration: Micros) -> f64` that starts at truth, mechanizes every increment, and returns the largest position error.

```rust
#[test] fn standing_still_for_an_hour() {
    for lat in [0.0, 45.0, 90.0, -90.0] {
        let p = PrescribedMotion::new(Geodetic::from_degrees(lat, 10.0, 100.0), Stationary { euler: Vector3::new(0.1, -0.2, 1.0) });
        assert!(peak_error(&p, Micros(10_000), Micros(3_600_000_000)) < 5e-3);
    }
}
#[test] fn hard_manoeuvre_for_ten_minutes() {
    let at = |lat| PrescribedMotion::new(Geodetic::from_degrees(lat, 10.0, 100.0), Weave::default());
    let (slow, fast) = (peak_error(&at(45.0), Micros(10_000), MINUTES_10), peak_error(&at(45.0), Micros(5_000), MINUTES_10));
    assert!(slow < 0.2);          // the design's limit
    assert!(slow < 0.03);         // what the trial run achieved (0.0194), with margin
    assert!(fast < slow / 8.0);   // third-order convergence or better; the trial gave 14 times
    assert!(peak_error(&at(89.95), Micros(10_000), MINUTES_10) < 0.03); // passes the pole
}
```

- [ ] **Step 2: Run** `cargo test --release -p strapdown-physics`. Expected: compile failure.
- [ ] **Step 3: Implement.** `Weave` moves north at `speed`, with east position `A·sin(wt)`, `w = 2π/period`, `A = acceleration/w²`. Yaw follows the direction of travel, pitch is zero, and roll is `(roll_rate/r)·sin(rt)` with `r = 2π·roll_frequency`. All derivatives are analytic. The ideal signals are:

```text
force = qᵀ (a − gravity(r) + 2 ω×v)
rate  = E(euler)·euler_rate + qᵀ ω     // E: Euler rates to body rates, roll-pitch-yaw order
```

  `increment` integrates both with five-point Gauss–Legendre quadrature on pieces of at most 10 ms. Never sample them at an instant.
- [ ] **Step 4: Run** `cargo test --release -p strapdown-physics`. Expected: PASS. If the manoeuvre test lands between 1 m and 10 m, a correction term in Task 3 is missing or has the wrong sign.
- [ ] **Step 5: Add** `strapdown-physics` to the CI `thumbv7em` build and run it locally. Expected: exit 0.
- [ ] **Step 6: Commit** `"Add exact prescribed motion and check the mechanization against it"`

---

### Task 5: Error state and process model

**Files:**
- Modify: `crates/strapdown/src/state.rs`
- Create: `crates/strapdown/src/process.rs`

**Interfaces:**
- Consumes: Task 3; `estimate`'s `Manifold`, `So3<f64, Left>`, `GaussianProcess`, `LinearizeProcess`.
- Produces:
  - `impl Manifold for NavState<T, E, N>` with `Scalar = T`, `Dim = Const<N>`, in the order position, velocity, attitude, accelerometer bias, gyro bias, extra.
  - `InsNoise<const E: usize> { accel, gyro, accel_bias, gyro_bias: f64, extra: [f64; E] }`: densities per √s, process input `Motion`.
  - `Coast { acceleration: f64, rotation: f64 }`: bridges gaps, process input `f64` seconds. `Coast::default()` is 5.0 m/s²·√s and 0.2 rad/√s.

- [ ] **Step 1: Write the failing tests:** `estimate`'s `axioms::check` on `NavState15<f64>` and `NavState16<f64>`; and `transition_jacobian_matches_differences`, which compares the analytic Jacobian of `InsNoise<1>` with central differences of `mechanize` through `boxplus` and `boxminus`. Steps are 10 m, 0.01 m/s and 1e-4 for the rest. Use latitude 0.7, longitude −1.3, velocity (40, −25, 13), biases (0.05, 0.02, −0.1) and (0.01, 0.002, −0.01), motion rotation (0.01, −0.03, 0.02), velocity (0.03, 0.05, −0.12), 10 ms.

```rust
assert!((analytic - differences).amax() < 2e-5);
```

- [ ] **Step 2: Run** `cargo test -p strapdown`. Expected: compile failure.
- [ ] **Step 3: Implement `Manifold`.** Position and velocity add. Attitude goes through `So3::<f64, Left>`, so the error is in ECEF axes: `q⁺ = Exp(ψ)·q`. Widen the tangent vector to `f64` first, and narrow it after subtracting.
- [ ] **Step 4: Implement the Jacobian** analytically: identity plus these blocks. C is the attitude matrix, u = velocity − b_a dt, G the gravity gradient, h = dt/2.

| Row | position | velocity | attitude ψ | accel bias | gyro bias |
|---|---|---|---|---|---|
| velocity | G dt | I − 2[ω×]dt | −[(Cu)×] | −C dt | ½ C [velocity×] dt |
| position | I + h·(velocity row) | h·(I + velocity row) | h·(velocity row) | h·(velocity row) | h·(velocity row) |
| attitude ψ | 0 | 0 | I − [ω×]dt | 0 | −C (I + ½[φ×]) dt |

- [ ] **Step 5: Implement the noise.** With `a = accel²`, each axis gets position variance `a·dt³/3`, position–velocity covariance `a·dt²/2` and velocity variance `a·dt`. Attitude, biases and extra states get `density²·dt`. `Coast` moves position by `velocity·dt`, leaves the rest alone, and uses the same noise form with its own two densities.
- [ ] **Step 6: Run** `cargo test -p strapdown`. Expected: PASS.
- [ ] **Step 7: Commit** `"Add the error state, process noise and gap bridging"`

---

### Task 6: GNSS measurement models

**Files:**
- Create: `crates/strapdown/src/gnss.rs`

**Interfaces:**
- Consumes: Tasks 1 to 3 and 5.
- Produces:
  - `GnssFix { position: Vec3<Ecef>, position_covariance: Matrix3<f64>, velocity: FixVelocity }`. Covariances are in north, east, down axes at the fix.
  - `enum FixVelocity { None, Ground { north_east: Vector2<f64>, covariance: Matrix2<f64> }, Full { velocity: Vec3<Ecef>, covariance: Matrix3<f64> } }`
  - Models `PositionModel<T>`, `VelocityModel<T>` and `GroundVelocityModel<T>`, with 3, 3 and 2 rows. All have `lever_arm: Vec3<Body>`; the velocity models also have `rate: Vec3<Body>`, the raw gyro rate.
  - `EcefPoint<T>`: a position measurement stored in `f64` with a tangent in `T`.

Phones report speed and bearing but no vertical speed. Separate models keep each NIS at the right number of degrees of freedom.

- [ ] **Step 1: Write the failing test** `measurement_jacobians_match_differences` for all three models at Task 5's state, with lever arm (0.4, −0.2, −0.9) and rate (0.5, −1.0, 0.7). Assert `amax() < 1e-5`. Add `f32_position_measurement_keeps_millimetres`: `EcefPoint<f32>` values 1 mm apart give an innovation of 1 mm to within 1e-6 m.
- [ ] **Step 2: Run** `cargo test -p strapdown gnss`. Expected: compile failure.
- [ ] **Step 3: Implement.** With lever arm l, C the attitude matrix, w = rate − b_g:

| Model | Predicted value | Non-zero Jacobian blocks |
|---|---|---|
| Position | r + C l | position: I; attitude: −[(C l)×] |
| Velocity | v + C((w − Cᵀω)×l) | velocity: I; attitude: −[(C(w×l))×] + [ω×][(C l)×]; gyro bias: C[l×] |
| Ground velocity | First two rows of the NED rotation times velocity | The same rows times the velocity blocks |

  Rotate receiver covariances into ECEF for the first two models.
- [ ] **Step 4: Run** `cargo test -p strapdown`. Expected: PASS.
- [ ] **Step 5: Commit** `"Add GNSS position and velocity models"`

---

### Task 7: Sensor events and the INS

**Files:**
- Create: `crates/strapdown/src/{start.rs,events.rs,ins.rs}`

**Interfaces:**
- Consumes: Tasks 1 to 6.
- Produces:
  - `SensorEvent { measured_at: Micros, available_at: Micros, sample: SensorSample }` and `#[non_exhaustive] enum SensorSample { Imu(ImuIncrement), ImuGap { until: Micros }, Gnss(GnssFix) }`. An IMU event is stamped at the end of its interval, a gap at its start. Stage 2 adds the other sensors.
  - `trait SensorSource { type Error; fn next(&mut self) -> Result<Option<SensorEvent>, Self::Error>; }`
  - `StartState { time, position, velocity, attitude, sigmas: StartSigmas }` and `StartSigmas { position, velocity, tilt, heading, accel_bias, gyro_bias: f64 }`, with `mean::<T, E, N>() -> NavState<T, E, N>` and `covariance::<T, E, N>(extra: [f64; E]) -> SMatrix<T, N, N>`. Tilt and heading are set in NED axes and rotated to ECEF.
  - `trait Estimator` as in the design: `handle(&mut self, &SensorEvent, &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError>` and `solution(&self) -> NavSolution`.
  - `MeasurementReport { measured_at: Micros, kind: MeasurementKind, nis: Option<f64>, degrees_of_freedom: u8, outcome: Outcome }`, `MeasurementKind { GnssPosition, GnssVelocity }`, `Outcome { Accepted, Forced, Rejected, Unused }`.
  - `NavSolution` (plain public fields, because Task 9 builds one when it reads a log): time, position, velocity, attitude, both biases, and 3×3 NED covariances of position, velocity and attitude. Health per quantity joins in stage 3 with estimate #107.
  - `InsConfig<const E: usize> { noise: InsNoise<E>, coast: Coast, gnss_lever_arm: Vec3<Body>, filter_interval: Micros }`; the interval defaults to 10 ms.
  - `Ins<F, T, E, N>::new(filter: F, start: Micros, config: InsConfig<E>) -> Result<Self, NavError>`, plus `state() -> NavState<T, E, N>`, `covariance() -> SMatrix<T, N, N>` and `filter_time() -> Micros` for consistency checks. Those three describe the filter itself, which can lag the newest IMU sample by up to `filter_interval`.

`F` is bounded by `Filter<State = NavState<T, E, N>, Belief = Gaussian<NavState<T, E, N>, C>>` with `C: Covariance<T, Const<N>>`, `Predict<InsNoise<E>>`, `Predict<Coast>`, and `Update` for the three models with `GaussianReport` reports. `Ekf` and `Ukf` both meet it. No line in `ins.rs` may name either one.

- [ ] **Step 1: Write the failing tests** with hand-made events from a vehicle at rest at 45° N.

```rust
#[test] fn ekf_and_ukf_differ_by_one_constructor()      // same events; positions agree within 1 cm after 60 s
#[test] fn a_fix_between_samples_waits_for_the_next()   // no report until the IMU event that covers it, then exactly one per measurement
#[test] fn a_fix_older_than_the_filter_is_unused()      // Outcome::Unused, nis None, state() unchanged bit for bit
#[test] fn bad_numbers_are_refused_and_forgotten()      // NaN gyro -> NonFinite { what: "imu" }; NaN fix -> "gnss"; state unchanged; next good sample accepted
#[test] fn a_silent_hole_is_an_error()                  // an IMU event that doesn't start at the current time -> TimeMismatch
#[test] fn an_explicit_gap_is_bridged()                 // ImuGap of 10 s, then IMU resumes: Ok, position sigma has grown, and a fix inside the gap is fused
#[test] fn the_solution_runs_at_the_imu_rate()          // filter_interval 50 ms, IMU 10 ms: solution().time advances every sample
```

- [ ] **Step 2: Run** `cargo test -p strapdown ins`. Expected: compile failure.
- [ ] **Step 3: Implement `Ins::handle`** with these rules:
  1. Check every number first, and change nothing on an error.
  2. **IMU:** the interval must start at the current time, or at the end of an open gap. Correct the increment using the previous raw one, or none after a gap. Fuse any waiting fixes inside the interval, oldest first: split the motion at the fix's time, predict to it, update, and carry on with the remainder. Join motions until `filter_interval` is reached, then predict once.
  3. **GNSS:** a fix stamped later than the current time waits in one of four slots; if all are full, drop the one with the latest stamp as `Unused`, so that a receiver whose clock jumps ahead cannot block the good fixes. One stamped now is fused at once, after predicting any motion still pending. One older than the current time is `Unused`.
  4. **Gap:** predict any pending motion and remember the gap's end. A fix inside the gap, including one already waiting, is fused straight away: coast to it and use a zero gyro rate. Coast to the end when the IMU resumes.
  5. Fuse position first, then velocity, with one report each.

  `solution()` mechanizes the filter's state through the motion that hasn't been predicted yet.
- [ ] **Step 4: Run** `cargo test -p strapdown` and the `thumbv7em` build. Expected: PASS.
- [ ] **Step 5: Commit** `"Add sensor events and an INS that takes any Gaussian filter"`

---

### Task 8: Simulated sensors, and proof of the filter

**Files:**
- Create: `crates/strapdown-physics/src/sensors.rs`, `crates/strapdown-physics/tests/consistency.rs`

**Interfaces:**
- Consumes: Tasks 4 and 7.
- Produces:
  - `ImuErrors { accel_noise, gyro_noise, accel_bias_walk, gyro_bias_walk, accel_turn_on, gyro_turn_on: f64, bias_time_constant: Option<f64>, accel_limit, gyro_limit: f64 }`, with `ImuErrors::PERFECT`, `ImuErrors::BMI088` and `with_vibration(self, factor: f64)`, which scales the two noise densities.
  - `GnssErrors { position_ned: [f64; 3], velocity_ned: [f64; 3], interval: Micros, first_at: Micros, lever_arm: Vec3<Body> }`: standard deviations.
  - `SimulatedSensors<M>::new(motion: PrescribedMotion<M>, imu: ImuErrors, imu_interval: Micros, gnss: Option<GnssErrors>, duration: Micros, seed: u64)`, implementing `SensorSource`, with `truth() -> NavState15<f64>` at the last event, true biases included.

BMI088 datasheet noise is 175 µg/√Hz and 14 mdps/√Hz: 1.716e-3 m/s²/√Hz and 2.443e-4 rad/s/√Hz. Limits are ±24 g and ±2000°/s. Latency arrives in stage 2, with the delayed-measurement filters.

- [ ] **Step 1: Write the failing unit tests:** `same_seed_same_events`; `adding_gnss_leaves_the_imu_unchanged` (IMU events are bit-identical with and without GNSS); `noise_has_the_stated_density` (standing still for 1,000 s, the standard deviation of each axis's angle increment is within 2% of `gyro_noise·√dt`); `readings_saturate`.
- [ ] **Step 2: Write the failing consistency test.** 100 runs with seeds 0 to 99, each 120 s of `Weave::default()` at 45° N, 100 Hz IMU, and 1 Hz GNSS first at 1.004 s, so fixes fall between samples.

```rust
const NEES_BAND: (f64, f64) = (13.946, 16.092); // 95% chi-squared band for the mean of 100 runs, 15 states
const NIS_POSITION: core::ops::Range<f64> = 2.85..3.15; // 3 degrees of freedom, about 12,000 fixes
```

  | Setting | Value |
  |---|---|
  | IMU | BMI088 with vibration 5; walks 1e-4 and 1e-6; turn-on bias 0.03 m/s² and 1e-3 rad/s; no time constant |
  | GNSS, standard deviation | 1.5, 1.5, 3.0 m; 0.1, 0.1, 0.2 m/s; lever arm (0.3, 0.1, −0.2) m |
  | Starting errors, drawn from | 2 m, 0.2 m/s, tilt 1°, heading 2°, and the turn-on biases |

  Compute NEES at the end of each run as `eᵀP⁻¹e`, with `e = truth.boxminus(&ins.state().cast())`, through nalgebra's Cholesky. First assert that `ins.filter_time()` equals the time of the truth. Task 14 swaps in `estimate`'s function. Test EKF `f64`, EKF `f32`, UKF `f64`, and EKF and UKF with a 1 s `ImuGap` that starts 0.12 s later with each seed, from 54 s, so that the runs cover one whole period of the weave (drop the events inside it). For the EKF, also check the NEES 2, 5 and 10 s after the gap against the top of the band. The gap cases turn on `estimate`'s covariance reset. Run seeds on several threads.
- [ ] **Step 3: Run** `cargo test --release -p strapdown-physics`. Expected: compile failure.
- [ ] **Step 4: Implement.** `ChaCha12Rng` with stream 1 for the IMU and 2 for GNSS; normal draws from `rand_distr` 0.6 without default features. Noise on an increment is `density·√dt`. The bias steps once per sample: a random walk, or an exact first-order Gauss–Markov step when `bias_time_constant` is set. Events come out in `available_at` order, IMU first on a tie.
- [ ] **Step 5: Run it again.** Expected: PASS in under 10 s. One seed set can miss a 95% band by chance. If one does, run 1,000 seeds against 14.662 to 15.341 before suspecting the code, and never widen the band.
- [ ] **Step 6: Commit** `"Add simulated IMU and GNSS, and check filter consistency"`

---

### Task 9: Logs

**Files:**
- Create: `crates/strapdown-cli/{Cargo.toml,README.md,src/main.rs,src/lib.rs,src/log.rs,tests/log.rs}`

**Interfaces:**
- Consumes: Task 7.
- Produces:
  - `enum LogItem { Start(StartState), Event(SensorEvent), Solution { name: String, solution: NavSolution }, Report { name: String, report: MeasurementReport } }`
  - `LogWriter::create(path: &Path) -> Result<Self, LogError>`, `write(&mut self, &LogItem)`, `finish(self)`.
  - `LogReader::open(path: &Path) -> Result<Self, LogError>`, an iterator of `Result<LogItem, LogError>`; `next_segment(&mut self) -> Result<Option<(StartState, Segment<'_>)>, LogError>`. `Segment` implements `SensorSource` and ends at the next `Start`.

The binary is `strapdown`; `main.rs` only parses arguments. Dependencies: `mcap` 0.26 without default features, `serde`, `serde_json` with `float_roundtrip`, `toml` 1, `clap` 4, `csv` 1, `jiff` 0.2, `thiserror` 2, and `plotters` 0.3 with only `svg_backend` and `line_series`. This set built in the trial without a C compiler.

- [ ] **Step 1: Write the failing tests:** `every_number_survives_the_round_trip` (60 s of `SimulatedSensors` events and a `StartState` compare equal bit for bit); `a_cut_file_gives_its_messages_then_an_error` (truncate at 60% of its length: at least one item, then `Err`, no panic); `segments_split_at_each_start`.
- [ ] **Step 2: Run** `cargo test -p strapdown-cli`. Expected: compile failure.
- [ ] **Step 3: Implement.** Channels `/start`, `/imu`, `/imu_gap`, `/gnss`, `/solution/<name>` and `/report/<name>`; message encoding `json`; `log_time` from `available_at` and `publish_time` from `measured_at`, in nanoseconds; no compression; a metadata record `strapdown` with `format = "1"`. Any other format number is an error that names both. The JSON records are plain structs in `log.rs`, so the file layout doesn't follow the library's types. Read through `mcap::sans_io::LinearReader`, so a six-hour recording never sits in memory whole.
- [ ] **Step 4: Run** `cargo test -p strapdown-cli` and the no-C-compiler CI check. Expected: PASS.
- [ ] **Step 5: Commit** `"Add MCAP logs of sensor events and solutions"`

---

### Task 10: Import raw Sensor Logger recordings

**Files:**
- Create: `crates/strapdown-cli/src/import/{mod.rs,sensor_logger.rs}`, `crates/strapdown-cli/tests/import_sensor_logger.rs`
- Modify: `crates/strapdown-cli/src/main.rs`

**Interfaces:**
- Consumes: Task 9; `SimulatedSensors` in tests.
- Produces: `import::sensor_logger(folder: &Path, options: SensorLoggerOptions, out: &mut LogWriter) -> Result<ImportSummary, ImportError>` with `SensorLoggerOptions { fix_offset: f64 }`; `ImportSummary { imu_samples, fixes, gaps, segments, dropped_fixes: usize, force_sign_flipped: bool }`; command `strapdown import --from sensor-logger <folder> -o <file.mcap>`.

- [ ] **Step 1: Write the failing tests.** A helper writes a Sensor Logger folder in a temporary directory from 120 s of `SimulatedSensors`: one CSV per sensor with columns `time,seconds_elapsed,z,y,x` in nanoseconds, plus `Orientation.csv` and `Location.csv`. Each test changes one thing.

```rust
#[test] fn an_android_folder_imports()            // TotalAcceleration present; replayed EKF ends within 5 m of truth
#[test] fn an_iphone_folder_imports()             // no TotalAcceleration: Accelerometer + Gravity gives the same increments within 1e-9
#[test] fn reversed_gravity_is_corrected()        // force negated in the files: force_sign_flipped is true, same increments
#[test] fn negative_speed_or_bearing_is_missing() // that fix has FixVelocity::None and keeps its position
#[test] fn the_gps_only_file_is_preferred()       // LocationGps.csv is used over Location.csv when both exist
#[test] fn holes_become_gaps_and_long_ones_restart() // 0.8 s hole: one gap, one segment. 1.2 s and 20 s holes: no gap, a new segment, fixes inside them dropped
#[test] fn a_missing_or_empty_folder_names_the_file() // the error text contains "Gyroscope.csv"
#[test] fn fixes_after_the_imu_stops_are_counted()    // the import succeeds and dropped_fixes equals their number
```

- [ ] **Step 2: Run** `cargo test -p strapdown-cli --test import_sensor_logger`. Expected: compile failure.
- [ ] **Step 3: Implement** with these rules:
  - Find columns by name. Time starts at the first gyro stamp and is rounded to microseconds.
  - Gyro stamps set the IMU times; interpolate the accelerometer linearly to them. An increment is the average of the two end readings times the interval **(my call: it avoids the half-sample lag of using the last reading alone)**.
  - A gyro spacing over 0.1 s is a hole. Up to 1 s, write an `ImuGap`. Beyond that, end the segment, drop the fixes inside the hole and start a new segment after it.
  - Orientation quaternions turn body axes into east, north, up on Android and into north, west, up on an iPhone; `platform` in `Metadata.csv` says which. From app version 1.51 on, an iPhone recording with `standardisation` on is refused, because the app changes its quaternions in a way it doesn't document. Convert to NED before anything else.
  - Over the first 400 samples, average the vertical force. Near +g up is normal, near −g means negate all force, and under 0.5 g in size is an error.
  - Speed and bearing become `FixVelocity::Ground`. Missing accuracies default to 15 m horizontal, 1000 m vertical and 100 m/s; floors are 1e-3 m and 0.1 m/s. A negative accuracy isn't a missing one: iOS uses it to mark the value itself as invalid. So a negative horizontal accuracy drops the fix, a negative speed accuracy drops its velocity, and a negative vertical accuracy counts as 1000 m.
  - A segment starts at the first IMU stamp at or after its first usable fix, with that fix's position and velocity and the nearest orientation. That fix isn't written again as an event. Starting uncertainty: the larger of the fix's horizontal and vertical accuracy, 1 m/s, 0.3 rad for tilt, 1.0 rad for heading, 0.1 m/s², 3.2e-3 rad/s. (Against GNSS, the phones' own headings were off by about 1.1 rad RMS on Android and 0.7 rad on the iPhones. Over 28 recordings a start with 0.6, 1.0 or 1.5 rad was no better than one with 0.3 rad. So 1.0 rad is the honest number, but this still needs a way to find the heading.)
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Try the real recordings, read only.** Import every folder in `/home/james/Code/strapdown-rs/data/raw` into `target/recordings/`. Expected: 28 succeed; `2025-06-13_14-55-15` fails and names `Gyroscope.csv`; `2025-06-25_10-24-35` reports a flipped sign; `2025-06-11_20-34-24` and `2025-11-09_17-34-01` give 3 segments each. The second also has a hole of 1.18 s, but the 1.9 s of data before it have no orientation, so no segment can start there. Then check that `git status` is clean and that nothing in `data/raw` has a new modification time.
- [ ] **Step 6: Commit** `"Import raw Sensor Logger recordings"`

---

### Task 11: Import v1's resampled tables

**Files:**
- Create: `crates/strapdown-cli/src/import/table.rs`, `crates/strapdown-cli/tests/import_table.rs`, `crates/strapdown-cli/tests/fixtures/test_data.csv` (v1's file, from `git show 2f4b3f8c84127200909bd85d163fabac209373d7:core/tests/test_data.csv`)
- Modify: `crates/strapdown-cli/src/main.rs`

**Interfaces:**
- Consumes: Tasks 9 and 10 (velocity, accuracy, sign and start rules).
- Produces: `import::table(csv: &Path, options: TableOptions, out: &mut LogWriter) -> Result<ImportSummary, ImportError>`; `TableOptions { stamps: Stamps, fix_offset: f64 }`; `enum Stamps { Start, End }`; command `strapdown import --from table --stamps start|end [--fix-offset <seconds>] <file.csv> -o <file.mcap>`. `--stamps` has no default.

A row stamped `start` holds the averages over the second that follows. In this file the real fixes were taken 0.805 s into their row (median of 5,387 raw stamps), so it needs `--stamps start --fix-offset 0.805`.

- [ ] **Step 1: Write the failing tests:** `start_and_end_stamps_shift_the_imu_by_one_row`; `the_fix_offset_moves_only_fixes`; `blank_gnss_cells_give_no_fix`; `stamps_must_be_stated` (the command exits non-zero and names `--stamps`); `the_shipped_recording_imports` (5,366 rows, one segment, no gaps).
- [ ] **Step 2: Run** `cargo test -p strapdown-cli --test import_table`. Expected: compile failure.
- [ ] **Step 3: Implement.** A row's increment is its mean rate and force times the row spacing. A hole is a spacing over three times the median. Read attitude from `qw..qz`, never from the roll, pitch and yaw columns, which use another convention.
- [ ] **Step 4: Run it again.** Expected: PASS.
- [ ] **Step 5: Commit** `"Import v1's resampled tables with a stated time convention"`

---

### Task 12: Replay

**Files:**
- Create: `crates/strapdown-cli/src/{config.rs,replay.rs,score.rs,plot.rs}`, `crates/strapdown-cli/tests/{replay.rs,replay_baseline.rs}`, `crates/strapdown-cli/tests/fixtures/replay_baseline.json`, `examples/replay.toml`
- Modify: `crates/strapdown-cli/src/main.rs`

**Interfaces:**
- Consumes: Tasks 7, 9 and 11.
- Produces:
  - `ReplayConfig { source: Source, estimator: Vec<EstimatorConfig>, output: Output }`. `Source` is an enum tagged by `kind`, with only `recording` for now. `EstimatorConfig { name: Option<String>, kind: EstimatorKind, accel_noise, gyro_noise, accel_bias_walk, gyro_bias_walk, gnss_scale: f64, gnss_lever_arm_m: [f64; 3] }`.
  - `AnyIns::new(&EstimatorConfig, &StartState) -> Result<AnyIns, NavError>`, an enum over the EKF and UKF, both with the covariance reset on, that implements `Estimator`.
  - `run(&ReplayConfig) -> Result<Vec<Summary>, ReplayError>`; `Summary { name, segments, accepted, rejected, unused, position_nis, velocity_nis }`, with NIS per degree of freedom.
  - `Withhold { None, KeepEvery(Micros), Outage { on: Micros, off: Micros } }` with `keeps(&self, since_start: Micros) -> bool`; `score_withheld(&EstimatorConfig, log: &Path, Withhold) -> Result<WithheldScore, ReplayError>` with `WithheldScore { errors: ErrorSummary, position_nis: f64 }`; `Track::push(Micros, Vec3<Ecef>)`; `horizontal_errors(&Track, &[(Micros, GnssFix)]) -> ErrorSummary { count, rms, median, p95, max }`.

```toml
[source]
kind = "recording"
path = "target/test_data.mcap"

[[estimator]]
kind = "ekf"

[[estimator]]
kind = "ukf"

[output]
folder = "target/replay"
```

Default noise: 0.05 m/s²/√Hz, 1e-3 rad/s/√Hz, walks 1e-3 and 1e-5, `gnss_scale` 1.0.

- [ ] **Step 1: Write the failing tests.**

```rust
#[test] fn code_and_config_give_identical_output()   // the same EKF built both ways: every solution equal bit for bit; likewise the UKF
#[test] fn replaying_twice_gives_the_same_file()     // the two output logs are byte-identical
#[test] fn unknown_keys_and_parts_stop_before_running() // errors name `acel_noise`, `kind = "simulator"` and `kind = "akf"`
#[test] fn output_never_overwrites_the_input()       // a clear error, and the input file is unchanged
#[test] fn withholding_follows_the_schedule()        // KeepEvery(5 s) on 1 Hz keeps 1 in 5; Outage 120/60 keeps 120, drops 60
#[test] fn errors_are_measured_at_the_fix_time()     // a straight track at 20 m/s and a fix halfway between two points: error under 1e-6 m
```

- [ ] **Step 2: Run** `cargo test --release -p strapdown-cli --test replay`. Expected: compile failure.
- [ ] **Step 3: Implement.** Use `deny_unknown_fields` everywhere. Read the config and open the log before creating any output. Each segment builds fresh estimators from its `StartState`. A replay writes `<folder>/replay.mcap` (consumed events, solutions and reports), `<folder>/track.svg` (north against east, fixes as dots, one line per estimator) and a summary table on the terminal. Fixes still waiting when a segment ends count as unused. `horizontal_errors` interpolates the track linearly to each withheld fix's time.
- [ ] **Step 4: Run it again.** Expected: PASS.
- [ ] **Step 5: Add the baseline test.** Replay the shipped recording with an EKF and a UKF. Record the mean NIS with every fix used, and the horizontal errors on withheld fixes for `KeepEvery(5 s)` and `Outage { 120 s, 60 s }`. Compare them with `replay_baseline.json`. As in v1's `perf_baseline.rs`, more than 10% worse **or** 25% better fails, with a message giving the update command: `UPDATE_REPLAY_BASELINE=1 cargo test --release -p strapdown-cli --test replay_baseline`.
- [ ] **Step 6: Create the baseline and check it is sane.** The prototype scored every fix after its update: 5.8 m RMS keeping one in five, and 73 m with outages. Withheld fixes score somewhat higher. If the first is above 12 m, stop and find out why before committing the file.
- [ ] **Step 7: Run the example:**

```bash
cargo run --release -p strapdown-cli -- import --from table --stamps start --fix-offset 0.805 crates/strapdown-cli/tests/fixtures/test_data.csv -o target/test_data.mcap
```

```bash
cargo run --release -p strapdown-cli -- replay examples/replay.toml
```

  Expected: a two-row summary and a plot whose two lines follow the dots.
- [ ] **Step 8: Commit** `"Replay recordings through any configured estimator"`

---

### Task 13: Compare with v1

**Files:**
- Create: `benchmarks/{Cargo.toml,src/lib.rs,src/v1.rs,tests/against_v1.rs}`

**Interfaces:**
- Consumes: Tasks 3 and 4; v1's `StrapdownState`, `ImuSample::new(delta_v, delta_theta, dt)` and `mechanize`.
- Produces: `v1::largest_difference(interval: Micros, duration: Micros) -> f64`.

v1 is no longer in the tree, so Cargo fetches it from a fixed commit on `main`. Both libraries are named `strapdown`, so rename v1:

```toml
[dependencies]
strapdown-v1 = { package = "strapdown-core", git = "https://github.com/jbrodovsky/strapdown-rs", rev = "2f4b3f8c84127200909bd85d163fabac209373d7" }
```

v1 uses nalgebra 0.34; pass numbers across, not vectors. Set `doctest = false` under `[lib]`, because the rustdoc flag in `.cargo/config.toml` doesn't find its file from this folder. This setup was built and run in the trial and gave the numbers above.

- [ ] **Step 1: Write the test:** `Weave::default()` at 45° N for 60 s, the same increments into both, comparing ECEF positions.

```rust
let d: Vec<f64> = [40_000, 20_000, 10_000, 5_000, 2_500].map(|us| largest_difference(Micros(us), Micros(60_000_000))).to_vec();
assert!(d.windows(2).all(|pair| pair[1] < pair[0]));  // agreement improves with sample rate
let floor = largest_difference(Micros(1_000), Micros(60_000_000));
assert!((0.08..0.10).contains(&floor));
```

  The remaining 0.09 m is the difference between the two gravity models, about 5 µg at this latitude. Say so in a comment.
- [ ] **Step 2: Run** `cargo test --release` in `benchmarks/`. Expected: compile failure, then PASS once `largest_difference` exists.
- [ ] **Step 3: Add** a CI job for this folder's tests, and **commit** `"Check the new mechanization against v1"`

---

### Task 14: Gating and consistency from `estimate`

**Waits for:** [estimate #105](https://github.com/jbrodovsky/estimate/issues/105) and [#106](https://github.com/jbrodovsky/estimate/issues/106), done separately in that repository. Tasks 1 to 13 don't need them. If they aren't merged when this task comes up, do Task 15 first and come back; Task 16 needs both.

**Files:**
- Modify: `Cargo.toml`, `crates/strapdown/src/ins.rs`, `crates/strapdown-physics/tests/consistency.rs`, `crates/strapdown-cli/src/config.rs`, `replay_baseline.json`

**Interfaces:**
- Consumes: from the issues, `Gate<T, M>::new(probability, recovery)`, `Gate::update(&mut self, filter, model, measurement) -> Result<GateOutcome<GaussianReport<T, M>>, FilterError>`, `nees(...)` and `chi_squared_bounds(...)`. **First check the merged signatures:** the issues leave several choices open, so match what was released and don't add an adapter that copies its logic.
- Produces: `InsConfig::gate: Option<GateConfig>` with `GateConfig { probability: f64, inflation: f64 }`, and matching `gate_probability` and `gate_inflation` config keys. Defaults: 0.999 and 4.0, because 2.0, which recovered best in the trial recorded in #106, was too slow for phone recordings.

- [ ] **Step 1: Point the workspace at the merged commit** (`git` plus `rev`) until `estimate` releases it.
- [ ] **Step 2: Write the failing tests:** `an_outlier_is_rejected_and_reported` (one fix 500 m off: `Rejected` with its NIS, position moves under 1 m); `a_real_jump_is_recovered` (every fix moves 200 m for good: position is within 10 m after 30 fixes); `gates_are_independent` (rejecting positions doesn't change velocity decisions); `with_no_gate_nothing_changes` (bit-identical to before).
- [ ] **Step 3: Run** `cargo test -p strapdown ins`. Expected: the new tests fail.
- [ ] **Step 4: Implement:** one gate per measurement kind inside `Ins`, with outcomes mapped to `Accepted`, `Forced` or `Rejected`. Replace the NEES arithmetic and the band constant in `consistency.rs` with `estimate`'s functions. Repeat the consistency test with the gate on: same band.
- [ ] **Step 5: Run all tests,** update the replay baseline, and review each changed number in the commit message.
- [ ] **Step 6: Commit** `"Use estimate's gating and consistency statistics"`

---

### Task 15: Head-to-head harness

**Files:**
- Create: `benchmarks/src/{main.rs,harness.rs}`, `benchmarks/src/contenders/{mod.rs,strapdown.rs,fusion_nav.rs,ekf2.rs}`, `benchmarks/tests/contenders.rs`

**Interfaces:**
- Consumes: Tasks 7, 8, 9 and 12.
- Produces:

```rust
pub struct Tuning { pub accel_noise: f64, pub gyro_noise: f64, pub accel_bias_walk: f64, pub gyro_bias_walk: f64, pub gnss_scale: f64 }
pub struct Contender {
    pub name: &'static str,
    pub documented_defaults: Tuning,
    pub start: fn(&StartState, &Tuning) -> Result<Box<dyn Estimator>, NavError>,
}
pub fn score(contender: &Contender, tuning: &Tuning, log: &Path, withhold: Withhold) -> Result<Score, String>;
pub struct Score { pub errors: ErrorSummary, pub nis_per_degree: f64 }
```

The adapters of both rivals implement strapdown's own `Estimator`, so `score_estimator` from Task 12 scores all three. It gains a settling time, whose errors and NIS are left out.

- [ ] **Step 1: Check that `ekf2` 0.2 builds here** in an empty test crate. It compiles PX4's C++ and needs a C++ compiler and `libclang`. **It hasn't been built on this machine yet.** If it can't be, finish the other two and report exactly what is missing. Don't replace it with published numbers.
- [ ] **Step 2: Write the failing test** `each_contender_tracks_a_clean_simulated_run`: 300 s of the weave with BMI088 noise and every fix used. Each contender's median horizontal error over the last 60 s is under 3 m.
- [ ] **Step 3: Run it.** Expected: compile failure.
- [ ] **Step 4: Implement the adapters.** All three get the same increments, the same fixes and the same body axes, rotated once per recording by a fixed rotation that makes the vehicle level at the start.

| | `fusion-nav` 0.1 | PX4 EKF2 through `ekf2` 0.2 |
|---|---|---|
| Start | `Eskf::initialize_from` with our starting state and covariance | It levels itself; give it our heading with `reset_heading_to_external_observation` |
| Fixes | `fuse_gnss_geodetic`, `fuse_gnss_velocity` | One `GnssSample` holding both |
| Settings | Its `Config` noise fields | GNSS as height reference, no magnetometer, zero GNSS delay, `set_in_air_status(true)` |
| Noise units | Densities | Per-step values at its 10 ms step; convert with √dt |

  strapdown enters with its EKF, the closest match to the other two. Its NIS can arrive one IMU sample after the fix, which is why NIS is drained separately.

  EKF2 and `fusion-nav` need a vertical velocity. When a fix has none, pass zero with 100 m/s standard deviation to `fusion-nav`; EKF2 has a single speed accuracy, so pass zero and note it as a limitation in the results. Start every contender again at each segment. Leave the first 120 s of each segment out of every score, because EKF2 needs that time to align.
- [ ] **Step 5: Run it again.** Expected: PASS.
- [ ] **Step 6: Commit** `"Add a like-for-like harness for fusion-nav and PX4 EKF2"`

---

### Task 16: Run and write up the first comparison

**Files:**
- Create: `benchmarks/{recordings.toml,src/tune.rs,RESULTS.md}`
- Modify: `README.md`

**Interfaces:**
- Consumes: Tasks 10, 14 and 15.
- Produces: `tune(contender, recordings, seed) -> Tuning`; the command `cargo run --release -- --recordings ../target/recordings`, which rewrites the tables in `RESULTS.md` between two marker comments.

- [ ] **Step 1: Fix the split before any scoring,** and commit `recordings.toml` alone. Tune on five, one from each phone that made more than one usable recording: `2023-08-09_16-37-41`, `2025-03-01_16-46-39`, `2025-06-18_15-09-25`, `2025-07-05_20-59-22`, `2025-09-27_18-10-16`. The second is the source of the shipped `test_data.csv`, which strapdown's default noise values were chosen on, so scoring it would favour us. [Correction, 2026-12-22: they weren't chosen on this recording alone. A prototype was run on four recordings, this one among them, with two settings of the noise, and one of the two became the default after all four had been seen.] Score the other 22 usable ones. Leave out `2025-06-08_20-39-13`, whose IMU stops after 2.5 minutes, and `2025-06-13_14-55-15`, which is empty. The file also states each recording's `--fix-offset`, by a rule that involves no filter: where the GNSS course lags the gyroscope's turn rate by at least 0.3 s, with a correlation of at least 0.94, the fixes are moved earlier by that lag. That is so in the five recordings of 2023 and 2024 (0.60 to 0.75 s). All three filters get the same logs.
- [ ] **Step 2: Test the tuner:** the same seed gives the same result, and it never opens a recording outside the tuning list.
- [ ] **Step 3: Implement the tuner:** 64 random samples, the same for all three. Each of the five `Tuning` values is that contender's documented default times a log-uniform factor from 0.1 to 10. Pick the lowest median horizontal error over the tuning recordings, averaged over both ways of withholding fixes.
- [ ] **Step 4: Run everything:** documented defaults and tuned, `KeepEvery(5 s)` and `Outage { 120 s, 60 s }`, 22 recordings, three contenders. Add a second table from `SimulatedSensors` with exact truth and the same two schedules.
- [ ] **Step 5: Write `RESULTS.md`.** Per recording and overall: median, RMS and 95th-percentile horizontal error. Give NIS per degree of freedom for tuned runs only. State whether strapdown "beat" each rival in the design's sense: lower median error on most recordings, and NIS closer to 1. Report losses as plainly as wins. State the limits: errors are agreement with withheld GNSS fixes, not true accuracy, and nobody else can rerun it until the recordings are public. Use recording dates only, with no maps or coordinates.
- [ ] **Step 6: Check the stage is finished** against the design: navigation checks pass (Tasks 4, 8 and 13), recordings replay with an EKF and a UKF (Task 12), and the comparison is written up. Run every CI job locally.
- [ ] **Step 7: Commit** `"Publish the first head-to-head comparison"`. Show James the results before pushing this commit: they go out under James's name, and the repository is public.

---

## Left for later stages

| Item from the design | Stage |
|---|---|
| Late fixes through `Rollback` and `DelayedHorizon`; barometer, magnetometer, airspeed and range events and models; `fly` | 2 |
| Porting v1's alignment, stationary detection and calibration, needed for arming at rest; health per quantity | 3 |
| Merging `v2` into `main` as one bulk change, after v1.0.0 is tagged and `release/1.x` is cut; a new publish workflow | Release |
