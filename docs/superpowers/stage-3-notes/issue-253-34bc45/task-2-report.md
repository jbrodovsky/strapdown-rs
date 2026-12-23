# Stage 3, Task 2: alignment, standstill and health

Worktree `v2-alignment`, branch `v2-alignment`, on `60a0c93`:

- `e4b1129` Tell when a vehicle stands still
- `c836cb4` Align the INS at rest
- `4ca3b5b` Say what in a solution can be trusted

**[Fix round 1](#fix-round-1) changed much of this.** Statements above that section that were wrong or no longer hold are
corrected in place and marked "(fix round 1)". **[Fix round 2](#fix-round-2)** renamed four reasons and changed how long a
sensor has to be heard. What it made wrong is marked "(fix round 2)". **[Last touches](#last-touches)** changed the names of
the reasons once more: that section has the ones that count.

Library part only. Under `crates/strapdown-cli` and `benchmarks`, only what the new field `StartState::biases` forces has
changed: an import and `biases: StartBiases::default()`.

## What is there now

**`Standstill`** (`standstill.rs`). `Movement` holds the four numbers (spread and offset of the specific force, spread and
mean of the rate). It is both the limits and what was measured, so one can be held against the other.
`Movement::limits(noise, biases)` makes the defaults: each number goes over by chance once in a million looks, at 5 looks a
second. Memory is ten blocks of 0.2 s, whatever the sample rate.

**`Alignment`** (`align.rs`, `align/averages.rs`, `align/missing.rs`). `new(InsConfig, AlignmentConfig)`, `handle(event)`,
`start(now) -> Result<StartState, NotAligned>` (fix round 1: with the time). `NotAligned::reasons()` gives every `Missing` thing with its reason and its
numbers, and both print as sentences. It takes 2 s to be found to stand, and 10 s of standing after that.

**`NavHealth`** (`health.rs`). `new(limits, &solution)`, `add_report`, `add_solution`,
`check(quantity, now) -> Result<(), Doubt>`. `NavQuantity` is position, height, velocity, tilt or heading. `Doubt` is
`Stopped { since }` (fix round 1), `Rejected`, `NotMeasured { since }` or `TooUncertain`. The table of what shows what is `NavQuantity::shown_by`.

**How the commander uses the three:** feed `Alignment` until arming; at arming, `start(now)?` gives the start or the list of
reasons; make the estimator from it and a `NavHealth` from the estimator's first solution. In flight, a mode's list of
`NavQuantity`s through `check` gives all reasons at once. `Standstill` is inside `Alignment`, so the commander doesn't need
one of its own before arming.

## Findings, with numbers

All from the simulator with the sensors of `aiding.rs`. Where more than 100 runs are named, a temporary test made them,
which isn't in the repository. The tests that are repeat each finding with 20 to 100 seeds.

1. **At rest, the deviations are right both ways.** Mean squared error over stated variance, 100 seeds, three poses: tilt
   0.9 to 1.1, gyro bias 0.98 to 1.12 (95 % bounds hold in the tests). Larger on purpose: position 0.004 to 0.07,
   barometer's bias 0.1, heading 0.04. The heading is stated to 14 degrees and is 2.9 off, because 5 uT are allowed for;
   with 0 uT its test passes at 1.
2. **Filters started from it are consistent, and better than from the hand-written start.** NEES of 16 states in 1,600 EKF
   flights: 13.1 at the end of the rest, 16.2 / 16.4 / 16.4 / 16.1 after 5, 10, 20 and 60 s of flight. **That is up to 2.3 %
   above 16, just outside the 95 % bounds for 1,600 flights (15.72 to 16.28).** The hand-written start gives 15.6 to 15.8,
   just outside on the other side. With the 100 flights that the brief asks for, both filters are inside. I measured the
   1,600 before I made the magnetometer's check stricter, which refuses one of 100 of them. Heading after 5 s: 0.42 degrees against 0.62; tilt 0.36
   against 0.53; position the same.
3. **A disturbed field** (1,000 alignments each, table in `align.rs`). 5 uT along, against, up or down: 98 % found. **(Fix round 1) I
   wrote "20 uT and more: 99 to 100 % from every direction". That is wrong:** it holds for the directions that I tried.
   Between them, a field along the ground that only turns the Earth's stays hidden: 20 uT at 118 degrees to it is found in
   1 %, and the heading is 57 degrees off otherwise. **10 uT across the Earth's field: 28 % found, and 26 degrees off otherwise,
   with 14 stated.** The strength hardly changes there, so no check of the strength can find it.
4. **Slow turns about the vertical stay hidden** under 0.42 degrees per second, the limit that a gyro bias of 1e-3 rad/s
   needs. 0.5 degrees per second is found after 1.6 s (median), 10 s at worst; 0.3 often not within a minute.
5. **The motors.** Simulated ones don't shake the vehicle, so spooling up isn't noticed until lift-off. With 4 times the
   noise that the filter is told, a vehicle is never found to stand until its user makes the limits from the real noise
   (`Movement::limits`) and sets `AlignmentConfig::limits`.
6. **Nothing shows the 5 uT that come on board in a hover, so nothing is built for it.** The solution doesn't change. In
   the reports, the mean NIS of the headings over a second jumps from 0.05 to 1.4 at most, but:
   - the filter is told of 5 uT, so it expects 1;
   - if the field builds up over a minute, it is 0.3;
   - a vehicle that turns with a magnetometer calibrated to 3 uT reaches 1.2 with no added field.

   A limit would be a guess about how quiet a vehicle's magnetometer is. The table is in the docs of `health`, and a test
   records that the case goes unnoticed.
7. **30 s without GNSS in a hover.** Position doubted after 6.7 s, velocity after 9.3 s, both back with the second fix.
   Height, tilt and heading stay trusted.
8. **Hover without a magnetometer.** Heading doubted after 60 s. After ten minutes it was up to 59 degrees off with 6
   stated. Once the vehicle accelerated, it was trusted again after 1 to 5 s and was then 2.9 degrees off (RMS), 11 at
   worst in 99 flights.

## For the tasks that follow

- **After arming, position and height are doubted for up to 3 s,** because the alignment states the deviation of one fix.
  Wait for them before take-off, and don't let a failsafe act on them in that time.
- **Task 6 needs a second `NavHealth` with other limits.** The defaults are for 3 m in a hover. The design carries on
  without GNSS until 50 m, so its `position` and `silence` have to be larger. It is a small `Copy` struct, fed the same way.
- (Fix round 1) I wrote that `NavHealth` takes 10 s to notice an IMU that stopped. For tilt and heading it was a minute.
  Now it takes 0.5 s for everything.
- (Fix round 1) I wrote that `start()` can be wrong for 0.2 s after a movement began. That holds from 0.5 m/s^2 on. Gentler
  pushes take up to 0.5 s (0.2 m/s^2), 3 s (0.1) or 5 s (0.05), and are off by 0.3 m/s at most then.
- **A log doesn't keep `StartState::biases`,** so a replay of an aligned start would begin with zero biases. That is for the
  replay part of this task.

## Where I left the brief, and why

- `AlignmentConfig` takes a new `BiasSigmas` (four numbers) instead of `StartSigmas`: the other four are what the alignment
  finds out.
- **GNSS velocity also starts the alignment over** (`HiddenMovement::Speed`, fix round 2). Otherwise an aircraft in smooth, straight
  flight would align in the air.
- **The magnetometer's check leaves out the 5 uT that aren't modeled,** though the brief says "within their deviations". With
  them, 10 uT were never found from any direction, and 20 uT not across the field or against it at an angle. Without them,
  the limit is 3 uT for a bias of 1 uT. The price: one good vehicle in 100 is refused, and so is one on ground that
  disturbs the field by more than that. **Please decide whether that is right**; it is one term in `heading_of`.
- `needs_barometer` is a setting, because "which sensors are needed is up to who asks".
- How many of the last ten measurements may look wrong (4) is a constant, not a setting: chance does it once in 4e12 times.
- `NavHealth` keeps two silences: 10 s, and 60 s for tilt and heading, which a gyroscope holds.
- **`estimate::health` isn't used.** What each part lacks:
  - `UncertaintyLimits` names only the component that is furthest over. Here every quantity needs its own answer, so it
    would take five of them, without units.
  - `FailureCounter` counts `Result`s of the filter in a row. Here it is rejections among the last ten.
  - `NisMonitor` only takes a `GaussianReport`, and an `Estimator` reports a bare NIS.

  Small additions there would do: all components over their limit, `FailureCounter::record(bool)` and
  `NisMonitor::add_nis`.

## Tests

`cargo test --workspace --release`: 837 passed. Before this task: 743.

- **Commit 1:** with a stub, 8 of the 10 unit tests of `standstill` failed; then 10 passed.
- **Commit 2:** with a stub, 17 of the 18 of `align` failed ("not yet implemented"); then 18 passed.
- **Commit 3:** with a stub that trusts everything,
  `cargo test -p strapdown --lib health::` gave "2 passed; 14 failed", such as
  `left: [] right: [(Position, TooUncertain)]`; then "16 passed; 0 failed".
- `crates/strapdown-physics/tests/alignment.rs`: 19 tests, about 40 s in the dev profile. **I wrote most of these after
  exploring with the finished code,** so they were not seen to fail first. The unit tests are the ones that were.
- **Expectations that I corrected, not the code:** after an outage, a good fix rejected by chance (1 in 1,000) can put
  position and height over their limits again until the next fix, so that test checks the first three changes and the end.
  My first upper bound for the NIS in the 5 uT test (1.3) was a guess; it is now the 99 % point of ten samples (2.32).
- I halved the windows of `chance_goes_over_a_limit_as_often_as_promised` to 2,500, with the same three deviations of room.

Where the brief's list is covered: 1, 2, 3, 5, 6 and 8 in `tests/alignment.rs`; 4 there too, for `Standstill`; 7 and 9 as
unit tests in `align/tests.rs` (fix round 2) and `health.rs`.

## Gate

`gate.sh` on `4ca3b5b`: exit 0, every step ok.

| Step | Result |
|---|---|
| fmt, lint, docs | ok |
| test | 837 passed, 0 failed |
| doc-codes | 117 passed, 0 failed |
| uom-f32, thumb, no-c, one-copy | ok |
| bench-fmt, bench-lint | ok |
| bench-test | 122 passed, 0 failed |
| build, bytes, same-bytes | ok: the hashes of the existing replays are the same |

`cargo deny --locked check`: exit 0. The licenses check for `benchmarks`: exit 0.

## Files

New: `crates/strapdown/src/{standstill,align,health}.rs`, `crates/strapdown/src/align/{averages,missing}.rs`,
`crates/strapdown-physics/tests/alignment.rs`.

Changed: `crates/strapdown/src/{start,lib,ins,ins/waiting,imu,events,baro,estimator,mag}.rs`, `crates/strapdown/README.md`;
for the new field, `crates/strapdown-cli/src/{import/mod,log,log/records,replay}.rs`,
`crates/strapdown-cli/tests/{log,replay}.rs`, `crates/strapdown-physics/tests/{aiding,consistency,gate_recovery}.rs`,
`benchmarks/src/{harness,simulation}.rs`, `benchmarks/tests/contenders.rs`.

`AGENTS.md`: in the layout, the list for `crates/strapdown/` could go on with "standstill, alignment, health of the
solution". I didn't edit it.

## Fix round 1

On top of the merge of `v2-ground` (`03952f6`, with f29156c):

- `8e3a554` Align from the newest ten seconds and notice slow movements
- `446392d` Trust no solution that has stopped, and no movement a receiver made up

I could reproduce every finding of the review, and changed all but M3. Rulings 69, 70 and 71 are followed, with three
differences that you should know:

1. **The newest 5 s are compared with the first 5 s, not 10 with 10.** After 10 s, two windows of 10 s are the same one, so
   the first start would go out unchecked. The start itself is made from the newest 10 s.
2. **The deviation of the velocity in the start is 0.1 m/s now, not 0.05.** A drift of 0.2 m/s can hide for some seconds, and
   that was 4 deviations.
3. **A sensor that begins late** is compared with its own first second or more. My first version never compared it at all; I
   found that myself, and a test covers it.

### Each finding

| Finding | What was done |
|---|---|
| C1 | One new file, `align/rest.rs`: the newest ten seconds, the first five, and one comparison for tilt, field and position. It starts over and says what moved: `HiddenMovement::{Tilt, FieldChange, Distance}` (names of fix round 2). A fix far off the others gives `Fixes(Disagrees(..))` (name of the last touches) until it is out of the window |
| I1 | Docs and test by strength and direction, with the hidden directions |
| I2 | `HeadingTooUncertain` is now `FieldTooWeak` or `MagBiasTooLarge`. Which one: would a perfect magnetometer give a heading here? The docs say what a larger `mag_bias` does at a disturbed place |
| I3 | `start(now)`. The IMU has to be heard within 0.5 s (`ImuSilent { since }`), all others within the newest 5 to 6 s (fix round 2; it was 10 s) |
| I4 | `Doubt::Stopped { since }`, for all quantities, once the solution is over 0.5 s old |
| I5 | A fix that is rejected or forced doesn't count, and the usual velocity begins anew after it. See below for what is left |
| I6 | Docs of the module and of `NavHealth`, with your three cases. I ran them again on the new code: the same numbers |
| M1, M2, M5, M7 | Docs. The numbers of M1, M2 and M7 are measured anew and differ a little |
| M3 | Left, as you said. A bad first fix is out of the window after 10 s now, so what is left of it is small |
| M4 | The reason names something nearby and the calibration |
| M6 | All three terms can matter, and each has a test with an accelerometer or gyroscope for which it does |
| M8 | Early return: while the vehicle doesn't stand, that is the only reason in the list |
| Size | `estimate::consistency::nees` is used (it works without `std`), the second `MOST_OF_THREE` is gone, `change_of_velocity` is a constant. The 199 lines of test code that `aiding.rs` and `alignment.rs` both had are in `tests/common/mod.rs` once |

### C1 before and after

40 vehicles, one look a second. "Starts" is in how many looks there was a start, and "worst" the largest error of one in
its own standard deviations. By chance alone, a vehicle that rests comes to 3.7 here, and to 4.6 in 24,000 looks.

| | Starts before | Worst before | Starts now | Worst now |
|---|---|---|---|---|
| Rests | 4360 | 3.2 | 4360 | 3.7 |
| Tilt of 0.1 deg/s from the start | 2760 | 17.6 | 360, all after it ended | 3.0 |
| Tilt of 0.2 deg/s | 2659 | 33.2 | 367, all after it ended | 3.0 |
| Drift of 0.2 m/s | 4338 | 4.0 | 230 | 3.2 |
| Climb of 0.6 m/s | 3774 | 12 | 0 | |
| 20 uT after a minute | 4148 | not noted | 2000, none after it came | 3.7 |
| A fix 1 km off | 1960 | 34 | 1760 | 3.7 |
| 20 m/s without velocities | 4360 | 400 | 0 | |
| **Turn of 0.3 deg/s about the vertical** | 2790 | 48 | 139 | **16.5** |
| **1 m/s without velocities** | not measured | | 1724 | **10** |
| **Tilt of 0.2 deg/s that begins after a minute** | 4350 | 20.9 | 3147 | **5.2** |

**Your list is met, if the vehicle moved from the start on. The bold rows are what is left,** and I see no way to close
them. A movement has to go on for a moment before it is larger than the noise. Until then the start is wrong:

- a tilt of 0.05 deg/s is found after 6.5 s (8 at most) and is 0.3 degrees off by then; 0.2 deg/s after 3.4 s, and 0.6;
- a turn about the vertical of 0.1 deg/s after 18 s (24 at most), and 0.3 deg/s after 7 s (10 at most). The gyroscope's bias is
  wrong by the turn meanwhile;
- without velocities from GNSS, 1 m/s is found after about 17 s and 0.5 m/s after half a minute.

These numbers are in the docs of `align`. Good vehicles lose nothing: after 13 s, 989, 990 and 990 of 1,000 have a start, as
before. In 67 simulated hours at rest, chance alone started it over three times, which costs 12 s each.

NEES of the 16 states in 1,600 EKF flights that start from it: 13.7 at the end of the rest, 16.2 / 16.3 / 16.1 after 5, 20
and 60 s.

### What is still hidden

- **A field that comes near in a hidden direction** is noticed once, as a change. 12 s later it is believed: 57 degrees off for
  20 uT at 118 degrees to the Earth's field along the ground.
- **I5: a receiver that is pulled away smoothly.** Hover without a magnetometer, 99 flights, trusted headings:

  | The receiver is off by | Trusted before | Now |
  |---|---|---|
  | 3 m/s at once for 20 s, position too | 99, and 61 with more than 15 degrees off | **0** |
  | 5 or 10 m/s at once | 99 | **0** |
  | 3 m/s, built up at 0.5, 1 or 2 m/s^2 | 67, 98, 99 | **0** |
  | 5 m/s, built up at 0.3 m/s^2, over 60 s | not measured | **96, and 67 with more than 15 degrees off** |
  | The same at 0.5 m/s^2 | not measured | **39, and 27** |

  The last two are what a spoofer would do; an error of a receiver hardly looks like that. The filter follows without
  rejecting. I also tried the reviewer's way on top, which counts only the change of velocity between fixes: 75 and 14
  instead of 96 and 39. The filter leans to follow the receiver, so its own acceleration is wrong too. That isn't worth the
  extra code, so I left it out, and the docs have the numbers.
- **The same rule also helps in real pushes.** After a hover of ten minutes without a magnetometer, a push to 5 m/s in 4 s made
  every heading trusted before, 13 degrees off (RMS) and 56 at worst. Now half are trusted, 4 degrees off and 8 at worst.
  The other half are still doubted, and rightly: they were 18 degrees off 20 s later. **A slow push still deceives it:** to
  10 m/s in 20 s, 19 of 100 flights trusted a heading that was more than 15 degrees off, 40 at worst (before: 47).

### Tests

- **C1 and I3, seen to fail:** with the old behaviour and only the new signature and reasons, 10 of 26 unit tests of `align`
  failed, each for its reason. The three simulator tests for C1 failed on the old `align.rs` too: "20 uT after a minute: 4148
  starts", "a tilt of 0.05 degrees per second: 4360 starts", "it wasn't found". Now 29 unit tests pass.
- **I4 and I5, seen to fail:** `a_solution_that_has_stopped_is_trusted_in_nothing` (`left: []`) and
  `a_movement_that_only_the_receiver_sees_shows_no_heading` (`left: Ok(())`), 2 of 18. The two simulator tests fail when the
  fix is taken out.
- **Mutations:** 23 on the alignment, of which 7 survived at first, and 9 on the health, of which 1 did. All eight have a
  test now that fails with them.
- **One limit is wider than I first wrote it:** "no more than chance" was 4.5 deviations and is 5, because a good vehicle comes
  to 4.6 in 24,000 looks, with the bias of its gyroscope.
- `tests/alignment.rs` has 26 tests and takes about 70 s in release on the busy machine.

### For the tasks that follow

- `start(now)` needs the present time on the clock of the events.
- **A doubt has to last before the commander acts** (Ruling 71). The numbers are in the docs of `health`. How long it has to
  last isn't settled there; that is up to Tasks 3 and 6.
- `NavHealth` doubts everything if it isn't given solutions. Give it one after every event, or ten times a second.
- Position and height are doubted for the first 3 s. Where the Earth's field along the ground is under about 19.5 uT, the
  alignment states more than 15 degrees, so the heading is doubted at first too.
- After a hover without a magnetometer, only a brisk acceleration shows the heading (2 m/s within a few seconds).
- **To watch with real recordings:** a sensor that warms up looks like a slow movement and starts the alignment over. If that
  happens, the walk of its bias in `InsNoise` is too small.

### Gate

`gate.sh` on `446392d`: exit 0, every step ok. test 858 passed, doc-codes 117, bench-test 122, none failed. `same-bytes` ok: the
hashes of the existing replays are the same. `cargo deny --locked check` and the licenses check for `benchmarks`: exit 0.

It took two runs. In the first,

- the doc example of `NavHealth` failed, because it never gave a newer solution. That was my mistake, and I amended the health
  commit;
- `bytes` stopped at the third recording with "Disk quota exceeded" in `/tmp`. The 445 hashes until then were the same. **The
  scratchpad holds 33 GB, which is all that `/tmp` allows,** mostly folders of earlier tasks (`task-13-review` 6.8 GB,
  `task-14a-review` 3.9 GB, `task6review` 2.5 GB). They aren't mine, so I left them. For the second run I set
  `TMPDIR` to `target/tmp` in this worktree. Other gates will fail the same way until somebody clears some of it.

## Fix round 2

- `3aaf367` Move the tests of the alignment into a file of their own
- `6ce44e4` Ask every sensor for five seconds before a start

I ran the reviewer's own studies again, on the new code, and every number that I checked was right.

### Please look at these two

1. **The rule for N1 is "measured in both halves of the last 10 s", not "reaches over at least 5 s".** With a fix every
   second it is the same: the start comes 5 to 6 s after the first fix. But the literal rule costs good vehicles whose
   receiver is slower. Share of the time with a start:

   | A fix every | 1 to 3 s | 3.5 s | 4 s | 4.5 s | 4.9 s | 5 s | 5.5 s | 6 s | 10 s |
   |---|---|---|---|---|---|---|---|---|---|
   | Reaches over 5 s (worked out) | 100 % | 96 % | 62 % | 34 % | 14 % | 100 % | 91 % | 75 % | |
   | Both halves (simulated) | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 88 % | 74 % | 4 % |

   Both halves is also what the comparison needs: the older half is what the newer one is held against.
2. **Four reasons have new names.** `Missing::{MovingByGnss, Tilted, Displaced, FieldChanged}` are now
   `Missing::HiddenMovement(HiddenMovement::{Speed, Tilt, Distance, FieldChange})`, because N5 has to carry one of just these
   four on. `Missing::{Fix, BaroSample, MagSample}` are now `Fixes`, `BaroSamples` and `MagSamples`, each `{ heard }` (last touches: each with a `SensorProblem`), and
   `Time { since }` is `Time { since, after }` (last touches: `Time { stood, after }`). Nothing outside `align` and its tests used them on this branch.

### Each finding

| Finding | What was done |
|---|---|
| N1 | `Rest::mean_of` gives the mean of a sensor only if it has measured in both halves. Fixes, field and barometer all go through it, and nothing else gives their mean to a start. The reason: "GNSS has been heard for only 2 s, and has to be for 5 s" (last touches: "..., at least once every 5 s"). A barometer that isn't needed is left out for as long. The doc example has a fix a second |
| N2 | Docs: a turn that goes on, a swing, and a stated heading, with the numbers, and what a filter makes of it. "Nothing is too slow to be found" is gone. One sentence at `AlignmentConfig::heading` |
| N3 | Docs: a table by the deviation of the receiver's velocities |
| N4 | Docs: half a microtesla shows, and what that costs |
| N5 | It was a small change: `Time { since, after }` says "the vehicle stands only since 72.0 s, after it seemed to move: ..." (last touches: "has stood for only 3 s, and has to for 10 s, after ...") until ten seconds are over |
| N6 | `a_bias_that_walks_fast_is_less_certain` has a barometer whose bias walks by 5 m/√s. Mutation A3 fails there now |

### N1 before and after

100 vehicles each, GNSS from 60 s on, and the first start that a caller gets:

| | Wrong before (your table) | Now |
|---|---|---|
| The first fix is 1 km off | 100 | 0. All have a good start 11 s after it |
| 20 m/s without velocities | 100 | 0 |
| 5 m/s without velocities | 100 | 0 |
| A drift of 0.5 m/s | 61 | 0 |
| Stands | good, at once | good, 6 s after the first fix |

- **What is left:** without velocities, slower drifts than 5 m/s still get a start if GNSS begins late: 40 of 200 at 4 m/s for
  0.1 s, 182 of 200 at 3 m/s for 0.8 s, and all at 1 m/s for 9 s. That is in the docs.
- **While a sensor is silent,** the start lasts for 5 to 6 s more, not 10. A vehicle that sets off at 1 m/s in that time isn't
  noticed until then.
- Over 40 simulated hours each, vehicles at rest with a fix every second and every 5 s had a start for 100.0 % of the time.
  Chance started them over two and three times.
- Measurements may come up to 4 s late. At 5 s there is no start any more; before, it was 9 s.
- "Heard for" counts full seconds, and leaves out the one that goes on. So it says up to 1 s less than the clock.

### Tests

- **N1, seen to fail,** with the new names and texts but the old rule: `every_sensor_has_to_be_heard_for_five_seconds`
  (`left: [] right: [Fixes { heard: Micros(0) }]`), `a_barometer_that_nobody_needs_has_to_be_heard_as_long`,
  `a_sensor_that_stops_is_named` and `what_is_missing_prints_as_sentences`. In the simulator,
  `a_receiver_that_begins_late_gives_no_wrong_start`: "the first fix is far off: 2040 starts", and in its other rows 24
  starts for the drift, 156 for 5 m/s and 40 for 20 m/s.
- **N5, seen to fail:** `it_says_why_it_started_over_until_ten_seconds_are_over` (`after: None`).
- `a_fix_every_few_seconds_is_enough` passed before too. It guards that good vehicles keep their start.
- **Mutations:** 12 on the new code, A3 among them, and all are caught.
- `align` has 32 unit tests now, and `tests/alignment.rs` 28.

### For the tasks that follow

- After a cold start of GNSS, arming has to wait for 5 to 6 s after the first fix. The list says so.
- **With a stated heading, nothing finds a slow turn.** Whoever offers that setting to an operator should say so.
- A vehicle that swings, like one on a boat, can get a start whose gyroscope bias is wrong by up to 0.26 degrees per second. The
  alignment can't tell. With a magnetometer, the heading in a hover is 4 to 5 degrees off after a minute instead of 3.

### Gate

`gate.sh` on `6ce44e4`: exit 0 in the first run, every step ok. test 863 passed, doc-codes 117, bench-test 122, none failed.
`bytes` and `same-bytes` ok: the hashes of the existing replays are the same. `cargo deny --locked check` and the licenses
check for `benchmarks`: exit 0.

## Last touches

- `b60e00f` Hold the barometer's samples against each other before a start

### Each finding

| Finding | What was done |
|---|---|
| N7 | Each second of the barometer is held against all the others, with the same code as the fixes (`Rest::stray_second`). A second that is 22 m off or more holds the start back until it is out of the window. The reason: "the barometer disagrees with itself: for a moment it was 150 m off the rest of the last 10 s". If nobody needs the barometer, the start comes without it. The docs have a new section, "A measurement that is far off" |
| N8 | "nothing from GNSS in the last 5 s", "GNSS has been heard for only 2 s, and has to be for 5 s, at least once every 5 s", and "the vehicle has stood for only 3 s, and has to for 10 s" |
| N9 | "A fix every 5 s is enough if none is lost", with 100, 95 and 82 % for a fix every 1, 3 and 5 s if one in ten is lost |

### N7 in numbers

- **The reviewer's cases,** run again: with one sample that is 1, 3, 6 or 11 km off at 25 Hz, or 30, 50, 100 or 1,000 m at 1 Hz, there is no
  start until it is gone. 200 and 400 m at 25 Hz aren't noticed, and put the bias 0.5 and 0.8 of its deviation off, instead of
  the usual 0.4.
- **Why 22 m, which are 270 Pa:** a second that is just below that puts the mean of eleven off by 2 m, and the start states 3.
  It is all the pressure of a wind of 21 m/s. I simulated gusts of the Dryden model that press onto the sensor with all their
  strength, for 20 hours each and with 1 and 25 samples per second. A wind of 5 or 10 m/s never held a start back, 15 m/s for up to 0.03 % of the time, 20 m/s for 3 to
  8 % and 25 m/s for 27 to 52 %.
- **Good vehicles** have their start as often as before: the studies of 40 h, of gusts on an x500 and an Aerosonde, of rocking,
  of late data and of sensors that begin late give the same numbers.
- **What it can't notice:** a second that is less than 22 m off, and a pressure that changes for good by less than 40 m (480 Pa). The
  bias lags behind such a step for 10 s, and a start can have it wrong by up to 20 m, where 3 are stated. Measured with steps from
  8 to 60 m: 39 m and more hold the start back all that time. It was so before too, for steps of any size. Both are in the docs.

### Names, once more

N7 and N8 gave each sensor three things that can be wrong with it, so they are one type now:
`SensorProblem::{Silent, HeardFor(Micros), Disagrees(Length)}`, in `Missing::{Fixes, BaroSamples, MagSamples}(SensorProblem)`.
`Missing::FixesDisagree` is gone: it is `Fixes(Disagrees(..))`. `Missing::Time` has `stood` instead of `since`.

Two things changed with it:

- In the first 5 s of a rest, "has stood for only ..." is the only reason. The sensors haven't had the time to be heard, and "nothing
  in the last 5 s" would be wrong.
- "Heard for only 0 s" still exists, for a sensor whose first measurement has just come.

`Missing::ImuSilent` ("no IMU data since 72.0 s") and two texts of `NavHealth` also give a time of the clock. I left them, because you
named only the other one.

### Tests

- **N7, seen to fail:** `a_pressure_that_is_far_off_gives_no_wrong_start` on the unchanged code: "after 7 s: 14.29 m, good before:
  false". In the simulator, the new row of `a_measurement_that_is_far_off_gives_no_wrong_start` (renamed) has 4360 starts without the
  check.
- `a_pressure_that_is_far_off_is_named` has 24 m, and `a_pressure_that_changes_with_the_wind_and_with_doors_is_good` 21 m for a
  second and then a step of 8 m. So the limit can't move by 10 % either way. `a_noisy_barometer_may_vary_more` is new too.
- `it_names_the_sensors_once_they_had_the_time_to_be_heard` is new, and the texts are in `what_is_missing_prints_as_sentences`.
- **Mutations:** ten, on the limit, the noise, each reason, the first 5 s and the barometer that isn't needed. Nine were caught at
  once. The tenth, a comparison without the barometer's own noise, survived, and `a_noisy_barometer_may_vary_more` catches it now.
- `align` has 37 unit tests now.

### Gate

On `b60e00f`, the whole script: exit 0. `test` 868 passed, `doc-codes` 117, `bench-test` 122, `bytes` and `same-bytes` ok.
`cargo deny --locked check` and the license check of `benchmarks/`: both exit 0.
