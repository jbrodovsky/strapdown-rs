# Stage 3, Task 2: alignment, standstill and health

Issue #453. Branch `v2-alignment`. The part for `strapdown replay` comes later, as a step of its own, because `strapdown fly` changes the same files at this moment. **This brief is the library part only: no file under `crates/strapdown-cli` changes, except where a new field forces it.**

## Why

Both vehicles arm at rest on the ground. So far, every simulated flight starts from a state that somebody wrote down. A real one has to find it out: which way is up, which way is north, where it is, and how large the sensors' constant errors are. And whoever arms it has to know whether that can be trusted.

Two findings of stage 2 shape this:

1. **At rest, a filter without a magnetometer grows sure of a heading that nothing measures.** `Ins` has the numbers under "Standing still". So the filter doesn't run at rest. An alignment does, and hands its result over when the vehicle arms.
2. **A heading's stated deviation can't be trusted alone.** 5 uT that come on board in a hover turn the heading by 13 degrees, and the filter states 1.75 and rejects nothing (`InsConfig::unmodeled_magnetic_field`).

## What to build

All in `crates/strapdown/src/`, `no_std`, without allocation, f64 only. Names are proposals.

### 1. `standstill.rs`: is the vehicle still?

From IMU increments alone. The rule is that of v1, `attic/core/src/stationary.rs` in the main folder, which says why it needs four conditions: spread and mean, of the specific force and of the rate. Port the idea, not the code: v1 stored a window of samples and had thresholds from a phone.

- Memory is small and doesn't depend on the sample rate. A 500 Hz IMU over a second would be 24 kB of samples, too much for a microcontroller. Sums over a few blocks are enough.
- The limits are settings with units. Their defaults follow from the noise and biases that the filter is told (`InsNoise`, `StartSigmas`), with the false-alarm rate as the reason, not from trial. Someone whose motors idle and shake must be able to raise them.
- It is slow to say "still" and quick to say "moving".
- What it can't see goes into the docs: a smooth straight flight at constant speed looks the same.

### 2. `align.rs`: the start state of a vehicle at rest

`Alignment` takes `SensorEvent`s, as an `Estimator` does, and gives a `StartState` when asked, or the list of what is still missing, each with its reason. Any movement starts it over.

| Part | From | Its deviation |
|---|---|---|
| Tilt | mean specific force | the accelerometer's bias over gravity: at rest the two can't be told apart |
| Gyro bias | mean rate, less the Earth's | what averaging leaves of the noise, and the walk since |
| Heading | mean magnetic field, levelled with the tilt | the magnetometer's bias, `unmodeled_magnetic_field` and the tilt's error, over the horizontal field |
| Position | mean of the fixes | that of **one** fix: the errors of real fixes stay the same for minutes, so averaging doesn't earn what the square root of n promises |
| Velocity | zero | small, and not zero, since a UKF can't start from zero |
| Barometer's bias | its height less that of the fixes | that of a fix's height, with the barometer's noise |
| Accelerometer's and magnetometer's bias | can't be seen at rest | as told |

- `StartState` needs the biases for that. Today it says that all are zero. Give it one field, `biases`, with a default of zero, and let `mean()` pass on those that the filter has states for. The errors of tilt and accelerometer bias are correlated in truth, and so are those of heading and magnetometer bias. Leave them uncorrelated, and check that a filter started this way is not too sure of itself (see the tests).
- **The magnetometer is checked before it is believed.** Heading takes one of the three numbers that a field sample has. The other two, the horizontal and the vertical strength, are known from the model and must fit within their deviations. If they don't, there is no heading, and the reason says that something nearby disturbs it. This finds steel under a vehicle, though not a field that happens to lie across the Earth's.
- **Without a magnetometer there is no heading,** and the result says so. Offer the way out that a recording needs: a caller may state a heading and its deviation.
- No heading near a magnetic pole either, where its deviation gets too large. A UKF needs one known to 40 degrees; say what the limit is and why.
- Which sensors are needed is up to who asks: a vehicle without a barometer aligns too.

### 3. `health.rs`: what in a solution can be trusted

`NavHealth` is fed the solution and the reports, so it works with any `Estimator`, and doesn't change the trait. For position, velocity, tilt, heading and height it says "trusted", or why not:

- **too uncertain:** the stated deviation is over a limit;
- **not measured:** nothing that shows it was fused for too long;
- **rejected:** too many of the last measurements of it were.

Rules:

- One table in one place says which `MeasurementKind`s show which quantity.
- **The heading needs more than a small deviation** (finding 2). It is trusted while the magnetometer's samples are fused, or the vehicle has accelerated along the ground enough for the fixes to show it. Say in the docs what this can't find: a field that came on board in a hover. Find out with the flights of `crates/strapdown-physics/tests/aiding.rs` whether anything in reports or solution shows that case after all. If nothing does, write that down and leave it. Don't build a guess.
- Use `estimate::health` where it fits: `UncertaintyLimits` for the deviations, `FailureCounter` or `NisMonitor` if one says what is needed. If one almost fits, say in the report what is missing. General algorithms belong there and not here.
- The limits are settings with units. The defaults are for the missions of the design: 3 m in a hover, 3 m from home at landing.
- It takes the time as an argument, so that silence is noticed.

## How the next task uses it

The commander feeds the alignment until the vehicle arms. Arming makes the estimator from the `StartState`, with a function that the commander was given, and the autopilot around it. While it flies, the commander asks `NavHealth`. So after arming, the filter stands on the ground for the seconds that the motors need, and no longer.

If you see a simpler way to put the three parts together, say so in the report.

## Tests first

In `crates/strapdown-physics/tests/alignment.rs`, with the simulator, both vehicles and the sensor errors of `tests/aiding.rs`. Unit tests beside the code for the rules.

1. At rest on level and on leaning ground poses (the Aerosonde rests at 8.5 degrees of bank), and on a launcher at 15 degrees, for 100 seeds: each part's error is inside the stated deviation as often as the statistics allow. Both ways: not too small, and not needlessly large. If a deviation is larger on purpose (position), say so beside it.
2. An EKF and a UKF started from the alignment are consistent over the first minute of flight (NEES over 100 flights, as in `tests/aiding.rs`), and not worse than from the hand-written start.
3. A vehicle that is pushed, turned slowly (0.5 degrees per second), lifted or launched in the middle starts over, and says so.
4. The motors spool up while the vehicle stands: with the default limits, and what a user has to do.
5. Ten minutes at rest without a magnetometer: the stated heading deviation doesn't shrink, because there is none.
6. A field of 5, 10, 20 and 50 uT nearby, in eight directions: how often it is found, as numbers in the docs. The heading's error where it isn't.
7. Near a magnetic pole: no heading, and the reason.
8. `NavHealth`: each quantity with each reason, by hand-made reports; then a flight with GNSS withheld for 30 s (which quantities go when, and that they come back); a magnetometer that is rejected; the hover with 5 uT, whatever comes out.
9. Wrong inputs: NaN, times that go backwards, no events at all, a fix without a velocity.

The hashes of the existing replays must not change.

## Commits

"Tell when a vehicle stands still", "Align the INS at rest", "Say what in a solution can be trusted".

Also update the README of `strapdown` and the section "Standing still" of `Ins`, which now has an answer to point to. Not `AGENTS.md`: propose a line in the report if it needs one.
