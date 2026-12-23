# Review of stage 3, task 2: alignment, standstill and health (`60a0c93..4ca3b5b`)

**Spec: not met yet. Quality: needs fixes.** The parts are well separated, easy to read and right for a vehicle that
really rests. But the alignment says "good" for several vehicles that move or have a bad fix, with errors of up to 200 of
its own standard deviations (C1). That is what the task calls the worst case.

My experiments ran on a copy of `4ca3b5b` in `/tmp/claude-1000/s/702030468107/scratchpad/s3-task-2-review/`:
`src/crates/strapdown-physics/tests/review.rs`, `review_health.rs`, `review_limits.rs`, and `mutate.py`. They use the
sensors of `tests/alignment.rs`. The worktree is untouched.

### Spec Compliance

- ❌ "Every stated deviation is honest": not for a slow tilt, a slow drift, a field that comes later, or one bad fix (C1).
- ❌ "How often it is found, as numbers in the docs": the eight directions miss the blind ones, and the conclusion drawn
  from them is wrong (I1).
- ❌ Ruling 68 wants the docs to say that a larger `mag_bias` widens the check and the heading's deviation. The code does
  it, the docs don't say it (I2).
- ✅ Standstill: ten blocks, limits from noise and biases, slow to say "still", quick to say "moving" for a real push.
- ✅ Alignment: every part of the table, `StartState::biases`, a stated heading, no heading near a magnetic pole, reasons
  as a list. Sensors are optional where the brief wants it.
- ✅ `NavHealth`: works with any `Estimator`, one table, limits with units, takes the time.
- ✅ CLI and benchmarks change only where the new field forces it.
- ⚠️ Not verified: the gate and the equal hashes (the author's log only), the NEES of the 1,600 flights that the docs of
  `align` quote, and the NIS table in the docs of `health`. The tests that made the last two aren't in the repository.
- ⚠️ Not simulated: a vehicle held by hand, apart from slow sinusoids.

### Strengths

- **The derivation of `Movement::limits` is right.** In 40 million independent looks, the four numbers were over their
  limits 41, 0, 39 and 30 times, where 40, at most 40, 40 and at most 40 were promised. At 100 Hz and at 1000 Hz, with
  biases of up to 0.5 m/s^2 and 0.05 rad/s, the spreads agree too (376 and 413 of 400 expected, 73 and 62 of 80).
- For a vehicle at rest, tilt and gyroscope bias are right both ways, in every attitude: on its back, nose straight up,
  nose down, at the date line, on the equator, at 89.9999 degrees north.
- Measurements that come up to 3 s late and in the wrong order do no harm, also around a movement.
- Sixteen of nineteen mutations were caught, most by a unit test that names the rule.
- The report is open about what was written after the code and about its own corrected expectations.

### Issues

#### Critical (Must Fix)

**C1. Everything is averaged since the vehicle stands, and nothing checks that the newest data still fit the average.**
`align.rs:338` (`handle_imu`), `align.rs:371` (`handle_fix`), `align/averages.rs:68`. Partly plan-mandated: the brief asks
for plain means.

`Standstill` compares 2 s with each other. What is too slow for that goes into an average that can be minutes old by the
time the vehicle arms. All of these say "good":

| What happens | Says good | Off (RMS) | Stated |
|---|---|---|---|
| Tilts at 0.1 deg/s for a minute | 40 of 40 | tilt 2.9 deg, gyro 0.10 deg/s | 0.18 deg, 0.009 deg/s |
| Tilts at 0.2 deg/s for a minute | 39 of 40 | tilt 5.4 deg, gyro 0.20 deg/s | 0.18 deg, 0.010 deg/s |
| Rests 60 s, sinks by 4 deg in 20 s, rests 40 s | 40 of 40 | tilt 2.2 deg | 0.18 deg |
| Boat that rolls by 1 deg in 20 s | 24 of 40 | tilt 1.0 deg | 0.18 deg |
| Drifts at 0.2 m/s for 5 min | 40 of 40 | 29 m | 3 m |
| Rises at 0.6 m/s for a minute | 34 of 40 | 15 m | 3 m |
| Flies at 20 m/s for a minute, fixes without a velocity | 1 of 1 | 590 m, 20 m/s | 3 m, 0.05 m/s |
| One fix of ten is 1 km off to the north and down | 1 of 1 | 128 m, barometer 91 m | 3 m, 3 m |
| 20 uT across come after 60 s; asked at 120 s | 1 of 1 | heading 29 deg | 14 deg |
| 50 uT across come after 60 s; asked at 70 s | 1 of 1 | heading 22 deg | 14 deg |
| Gyroscope told 1e-2 rad/s, turns at 1 deg/s for a minute | 39 of 40 | heading 29 deg, gyro 1.0 deg/s | 14 deg, 0.009 deg/s |

It reaches the flight: an EKF started right after 4 degrees of slow tilt had a NEES of 151 after 30 s (16 is right, 18
without the tilt) and a tilt error of 3.6 degrees at its worst moment (mean of 40 flights).

Two sentences in the docs hide this. `standstill.rs:19`: "A turn about another axis shows much sooner." At 0.2 deg/s, a
tilt stayed hidden for a minute in 86 of 100, a turn about the vertical in 92. `standstill.rs:14`: GNSS velocities can tell
flight from standing. Not if the fixes have none, and `a_receiver_that_gives_no_velocity_is_enough` (`align.rs:920`)
blesses that case.

*Fix, not tried:* one check covers nearly all rows. Keep two `Averages`: the first few seconds since the vehicle stands,
and the newest. Start over if force, rate, field or position differ by more than the noise of two such means explains. With
5 s each, the wait stays at 10 s, and the mean force is good to 0.03 degrees, so a tilt of 0.1 deg/s (0.5 degrees between
the two) shows at once. Take the start from the newest data, not from all of it. A single outlier among the fixes needs a
check against the others, and slow drifts need longer to show. The memory stays fixed. The tests have to include a slow
tilt, a drift, an outlier and a field that comes later.

#### Important (Should Fix)

**I1. The docs promise that strong fields are found. From two directions they never are.** `align.rs:49-59`,
`tests/alignment.rs:801`. The blind directions are not "across the Earth's field". They are where the sum is as strong as
before: to either side, at 90 degrees plus asin(added / 2 / Earth's), which moves with the strength. The table looks every 45 degrees and
steps over them. The report's "20 uT and more: 99 to 100 % from every direction" is wrong. In 400 alignments each:

| Added | At | Found | Else off (RMS) |
|---|---|---|---|
| 20 uT | 120 deg | 0 % | 58 deg |
| 30 uT | 125 deg | 83 % | 81 deg |
| 40 uT | 157 deg | 5 % | 135 deg |
| 42 uT | 180 deg | 0.5 % | 178 deg |

Over all directions along the ground, 20 uT stay hidden in 10 %, 30 uT in 9 % and 40 uT in 14 %. Over all directions in
space it is 1.2, 0.6 and 0.4 %. No check of the strength can do better, so the code can stay. *Fix:* state this in the docs
in place of the table by compass point, and let the test look at a blind direction.

**I2. The way out for a disturbed site isn't in the docs, and its limit gives the wrong reason.** `align.rs:61`,
`align/missing.rs:84`. The behaviour is as ruled: told 1, 2, 3, 5 and 8 uT, the check refuses a vertical field from 2.9,
6.0, 9.0, 15.1 and 24.2 uT on, and states 13.9, 14.7, 15.9, 19.2 and 25.7 degrees. The docs only say that a magnetometer is
"worse than `BiasSigmas::mag` says", not that one may state more, nor what that costs. From 9.8 uT on (at 45 degrees
north) there is no heading at all, and the sentence blames the Earth's field for being weak. *Fix:* say both in the docs,
and let the sentence name the stated bias too.

**I3. An IMU that has stopped still gives a good start.** `align.rs:314`. With IMU data until 13 s and the other sensors
going on, `start()` was `Ok` at 600 s, with a time of 12.99 s. The alignment sees the time of every other event, but
doesn't compare. Likewise one fix, one field sample or one pressure is enough for good: sensors that died at 3.5 s were
still used at 600 s, although `LEAST_TIME` is explained with "ten fixes". *Fix:* start over with `Missing::ImuData` when an
event is much later than the newest IMU data, and ask for data from the newest window (this comes for free with C1).

**I4. `NavHealth` trusts a dead estimator for up to a minute.** `health.rs:282`. IMU stopped at 60 s, everything else goes
on: position and velocity are trusted until 69 s, height until 70, **tilt until 119 and heading until 120 s**. The report
says 10 s. The docs admit it in general words. It isn't only a dead IMU: `Ins` refuses every IMU sample after a gap that
nobody announced. I left out 50 ms of IMU data at 30 s: the solution stayed at 29.99 s for good, and at 80 s tilt and
heading were still trusted. The solution has its time and `check` has `now`, so this is one
comparison. *Fix:* a doubt of its own if the solution is older than, say, 0.5 s.

**I5. A receiver's error counts as the vehicle's own acceleration.** `health.rs:407`. "Shown by motion" looks at the
solution's velocity, which the fixes themselves move. In a hover without a magnetometer whose fixes were 3 m/s off for 20 s,
velocity and position alike, the heading was trusted in 100 of 100 flights, for 69 s on average, and in 63 of them while
more than 15 degrees off (54 at most). The vehicle never moved. *Fix:* count the change of velocity between fixes, which
comes from the accelerometer alone. Its size is right whatever the heading is. If that is too much, write it under "What it
can't see".

**I6. It flickers, and nobody is told.** In good flights hardly: 40 hovers of 10 minutes had one doubt about the position
and two about the height, the shortest for 1 s. That is one false doubt in about two hours. In flights with trouble a lot: with a fix every 5 s, the position changed its answer up to 91 times in 4 minutes;
in the gentle weave with -20 uT, position up to 30 times and height up to 50 times in 7 minutes. The shortest answers held
for 0.05 s. A failsafe that acts at the first doubt acts for nothing. *Fix:* say in the docs of `NavHealth` that a doubt has
to last before anything acts on it, with these numbers, and put the time into the briefs of Tasks 3 and 6.

#### Minor (Nice to Have)

- **M1.** `align.rs:163`, "began less than 0.2 s ago": true from 0.5 m/s^2 on. 0.2 m/s^2 hid for up to 0.39 s, 0.1 m/s^2
  for 7 s (0.7 m/s by then), 0.05 for 10 s. See the answer on the newest block below.
- **M2.** `align.rs:410`. A stated heading is worth nothing when the nose points up: stated to 1 degree, it was off by 1.1
  at 80 degrees of pitch, 2.3 at 85, 11 at 89 and 97 at 90 (RMS), because roll and heading are the same turn there. Add
  tilt times tan(pitch) to its deviation, or refuse.
- **M3.** `align/averages.rs:68`. Fixes aren't weighted. A first fix that honestly states 1000 m keeps the position at 131 m
  stated after a minute, and 58 m after five. Weigh by the variances; the newest window of C1 mends it as well.
- **M4.** `align/missing.rs:90`. One good vehicle in 100 is refused (11, 10 and 10 of 1,000 in the three poses, and as many
  after a minute), and is told that something nearby disturbs the field. It should also name the magnetometer's calibration.
- **M5.** In the dash after a hover with a field on board, the velocities do show it: at least one of the first ten was
  rejected in 72 of 100 flights with 5 uT and in all with 10 uT, against 1 of 100 without a field. The heading stays
  trusted meanwhile, up to 34 degrees off. The brief asked whether anything in those flights shows the case; the report
  looked at the hover only. Worth a sentence in the docs of `health`, and a decision.
- **M6.** Three mutations lived, all in small terms: the tilt's part of the heading's deviation (`align.rs:539`), its part
  of the vertical check (`align.rs:540`), and the heading's part of the gyroscope's bias (`align.rs:460`). With 0.03 m/s^2
  of accelerometer bias, they are under the tolerance of the test. Test the first two with a bias of 0.5 m/s^2.
- **M7.** `health.rs:131`, "3 degrees off (RMS) when the fixes had shown them", holds for the weave. After gentler pushes it
  was 2 to 7 degrees, 24 at most, and in 1 of 100 flights a heading more than 15 degrees off was trusted for
  57 s.
- **M8.** `align.rs:315`: `start()` runs on empty averages, so a tilt of NaN goes through `heading`. It works, but one has to
  prove it. Return early while the vehicle doesn't stand; the list can still name the others.

**Size.** Without tests it is about 910 lines of code and 530 of docs, which is fair for three parts. What could go:

- the heading's part of the gyroscope's bias (`align.rs:458-461`): under 3 % of the deviation here, even after ten minutes,
  and no test notices;
- `speed_and_squares` (`align.rs:577`): it is `estimate::consistency::nees` of the velocity against zero;
- the second `MOST_OF_THREE` (`align.rs:99` and `standstill.rs:48`);
- `HealthLimits::change_of_velocity` as a setting: nobody sets it, so a constant will do, as for `MOST_WRONG`;
- `NotAligned` with two `Option`s and two `bool`s: an array of `Option<Missing>` says the same;
- about 200 lines of `tests/alignment.rs` that repeat `tests/aiding.rs` (sensors, noise, filters, `every_seed`, the start
  with errors): a shared module.

### Answers to the questions

- **Should `start()` hold back its newest block?** No. With a launch at 50 m/s^2, the start is 9.5 m/s and 3.6 degrees
  off after 0.19 s. Holding back would mend the 3.6 degrees and not the 9.5 m/s. For an ordinary bump (2 m/s^2) it is
  0.4 m/s. Arm before anything pushes, and correct the sentence (M1).
- **A start that never comes:** only M4. After 13 s, 989, 990 and 990 of 1,000 good vehicles had one in the three poses, and
  the field was the reason for all others.
- **`mag_bias`:** true in the code, missing in the docs (I2).
- **For Task 3:** where the Earth's field along the ground is under about 19.5 uT, as in northern Europe, the alignment
  states more than 15 degrees. So `NavHealth` also doubts the heading of the first solution, not only position and height.
  Don't ask it before the first measurements are fused.

### Mutations

Nineteen, against the unit tests and then `tests/alignment.rs`. **Caught by a unit test:** late samples counted, walk not
divided by 3, lever arm turned round, rejected velocity ignored, uncertain velocity counted as motion, forced counted as
good, no room for gravity, none for the Earth's rate, clock kept over a gap, usual speed over 3 s, twice the limit for a
moving fix, 5 s instead of 10, no vertical check, clock kept after a bad sample, height by barometer only. **By a
simulation only:** spread divided by 30 (`chance_goes_over_a_limit_as_often_as_promised`). **Not caught:** see M6.

### Assessment

**Task quality:** Needs fixes

**Reasoning:** The structure can stay, and the limits are derived soundly. But arming and failsafes will rely on "good" and
"trusted", and C1, I3 and I4 show both given where they must not be. One comparison with the newest data in each of the two
parts mends most of it. I1 and I2 are corrections of the docs.

---

# Re-review 1 (fix round 1: 8e3a554, 446392d on 03952f6)

My old experiments ran again on a copy of 446392d, but for the two about how `Standstill`'s limits are derived, and about 25 new
ones. 40 vehicles (100 where it says so), one look
a second. "Wrong" is a start with an error of more than 5 of its own deviations; a vehicle at rest comes to 4.6 in 40 hours.

**Verdict: needs a small fix round.** Every finding is addressed. Two new Important ones are left, both near C1: a first
start from a single fix (code, a few lines), and movements that the docs say are found but aren't (docs).

## The old findings

| Finding | Status | What I saw on the new code |
|---|---|---|
| C1 | ADDRESSED | Tilts of 0.1 to 0.5 deg/s from the start: 0 starts (were 40/40, up to 5.4 deg off). Rest, 4 deg in 20 s, rest: 0/40 during it, right afterwards. 20 uT after a minute: `FieldChanged` within 2 s, no wrong heading. Drift of 0.3 m/s and climb of 0.6 m/s: 0. Boats of 0.5 deg in 12 s up to 3 deg in 100 s: 0. A gyroscope told 1e-2, turned at 1 deg/s: 0 (was 39/40, 29 deg off). The 5th fix 1 km off: held back. What is left is in N1 and N2 |
| I1 | ADDRESSED | The table is right: 20 uT at 120 deg found in 0 %, else 58 deg off; along the ground 10.7 % hidden for 20 uT, in space 1.3 % |
| I2 | ADDRESSED | Told 1, 3, 5, 8 uT: checks of 3.0, 9.0, 15.1, 24.2 uT and headings to 13.9, 15.9, 19.2, 25.7 deg, as the docs say. Told 10 uT: `MagBiasTooLarge` |
| I3 | ADDRESSED | IMU dead at 13 s: `ImuSilent` at 14, 60 and 600 s. GNSS, magnetometer or barometer dead at 3.5 s: named at 14 s |
| I4 | ADDRESSED | All five quantities `Stopped` 0.5 s after the IMU stops, and after an unannounced gap of 50 ms |
| I5 | ADDRESSED | Jumps of 2.5, 3 and 5 m/s for 10 to 20 s: trusted in 0 of 100 (was 100, 64 deg off). What stays hidden is in the docs. I also find 68 of 100 over 15 deg off, 70 at most, for 0.5 m/s^2 up to 10 m/s |
| I6 | ADDRESSED | Docs, with numbers that I get again (1 and 2 doubts in 40 hovers, 91 changes, 30 and 50) |
| M1 | ADDRESSED | Docs match: 0.39 s for 0.2 m/s^2, 2 s for 0.1, 9.5 m/s and 5.4 deg in the launch |
| M2 | ADDRESSED | Docs match: 1.1 deg at 80, 11 at 89, 97 at 90 |
| M3 | Stays, as ruled | But see N1: when GNSS begins late, the first fix isn't one of ten, it is all there is |
| M4 | ADDRESSED | 989, 990, 990 of 1,000, all others `Disturbed`, and the sentence names the calibration |
| M5 | ADDRESSED | Docs match: 72, 100 and 1 of 100 |
| M6 | ADDRESSED | All three mutations are caught now |
| M7 | ADDRESSED | Docs match: from 43 deg off, 1.8 to 4.9 RMS after a brisk push; 40 at most after a slow one |
| M8 | ADDRESSED | While it doesn't stand, that is the only reason, and nothing is averaged |
| Size | ADDRESSED | See the end |

## New findings

### Important

**N1. One fix is enough for a start, so when GNSS begins after the IMU, the first start is never checked.**
`align/rest.rs:99` (`doubt`), `align.rs:369` (`start`). The ten seconds are counted from the IMU data only. A cold receiver
finds its place long after the other sensors run, so this is the usual order on a vehicle. Whoever takes the first start that
is given then gets one from exactly 1 fix, in 100 of 100. With GNSS from 60 s on:

| | GNSS from the start | GNSS from 60 s on |
|---|---|---|
| The first fix is 1 km off, and says 3 m | right (one run) | **1,000 m off, 100/100** |
| Flight at 20 m/s, no velocities | 0/100 | **20 m/s off, 100/100** |
| 5 m/s, no velocities | 0/100 | **5 m/s off, 100/100** |
| Drift of 0.5 m/s, velocities good to 0.1 | 0/100 | 61/100 |

The wrong start is offered until the next fix for the first two, and for about 5 s at 3 m/s. The same happens when GNSS
comes back after an outage: a first fix that is 1 km off gives a start for up to 1 s, although `first.antenna` is known,
because `moved` only runs at the end of a second. The docs say "3 m/s at once" and "from the first start on".
*Fix:* ask for fixes that span some of the ten seconds before the start (two fixes catch the first two rows, five seconds
the third), with a reason of its own or `Fix`. That needs one look over `seconds`. The example in the docs of `Alignment` has a single fix and needs more then.

**N2. The docs say that "in the end nothing is too slow to be found". That is wrong in three cases, all of them turns about
the vertical.** `align.rs`, module docs, "A vehicle that moves slowly". In each the gyroscope's bias is wrong by the turn,
with 0.022 deg/s stated.

- *A turn that goes on* is found, and 12 s later there is a wrong start again. Over ten minutes there was a start in 44, 30,
  18 and 3 % of all looks at 0.1, 0.15, 0.2 and 0.3 deg/s, and from 0.15 on nearly all of them were wrong (up to 12 and 17
  deviations). For drifts the docs give this share, for turns only the time until the first find.
- *A swing to and fro* never comes far enough. 0.5 deg in 20 s: a start in 99 % of the looks, 9 % wrong, up to 7.8
  deviations. 1 deg in 20 s: 59 %, 36 % wrong, up to 0.26 deg/s. A boat at its anchor does that.
- *With a stated heading* no turn is found at all, because the magnetometer isn't asked (`align.rs:351`). After 5 minutes at
  0.1 and 0.2 deg/s, 40 and 39 of 40 have a start whose heading is 30 and 60 deg off, with 2 stated.

What it costs in a hover: with a magnetometer, 3.8 to 5.2 deg of heading after a minute instead of 3.1, and a NEES of 36 to
94 after 10 s instead of 17. If the magnetometer fails after the start, 29 to 52 deg after four minutes instead of 14 (7 stated).
*Fix:* three sentences with these numbers, and one at `AlignmentConfig::heading`. No code is needed. Tilts and drifts to and
fro are harmless: tilts of 0.2 to 3 deg in 5 to 400 s gave no start that was wrong by more than 6.6 deviations.

### Minor

- **N3. "No slower drift than about 0.2 m/s" holds for a receiver that is good to 0.1 m/s** (`align.rs`, "The velocity isn't
  exactly zero"). With one that says 0.3, a drift of 0.3 m/s has a start in 76 % of the looks; with 0.5, one of 0.5 m/s in
  64 % and one of 1 m/s in 4 %. The start states 0.1 m/s each time. Name the receiver in the docs, or let the deviation follow
  that of the mean velocity.
- **N4. The docs don't say how small a change of the field starts it over: about half a microtesla.** Something of 1 uT that
  goes on and off every 20 s leaves a start in 40 % of the time, and a magnetometer that warms up by 5 uT in 59 %. Either is
  within the 14 degrees that the heading states. The limit is needed to find turns, so only the number is missing.
- **N5. The reason why it started over is shown for 2 s.** For a vehicle that goes on turning at 0.2 deg/s, `FieldChanged` is
  the answer in 14 % of the time and "stands only since ..." in 68 %. Whoever looks now and then doesn't learn why.
- **N6. No test sees the walk of the barometer's bias** (`align.rs:491`, mutation A3 survives). It only matters with a fix that
  is good to centimetres.

## What I looked for and didn't find

- **Good vehicles:** 40 h with fixes at 1 Hz and 40 h at 10 Hz: started over twice each, as the docs say. A barometer that
  drifts by 10 Pa a minute: no effect, and its bias follows. A gyroscope that warms by 0.1 deg/s: 99.8 % of the time a start,
  by 0.3: 82 %, never wrong. An accelerometer that warms by 0.05 m/s^2: 97 %. Fixes that wander as much as they say, over 20
  or 120 s: never started over. An x500 in gusts of 15 m/s wind: 100 %.
- **An Aerosonde on its belly in gusts** has a start in 86 % (wind of 5 m/s) and 6 % (10 m/s) of the time, and none at 15.
  That is right: it really tips from one wing tip to the other, by 15 deg. On its launcher it doesn't.
- **Sensors around the borders of the windows:** each of the three beginning at 13 times from 1.5 to 23 s, out for 4, 6, 9, 11
  and 30 s, and all events late by 0 to 9 s: no start lost that should be there, none wrong. 11 s late: `Fix`, `MagSample` and
  `BaroSample`, as documented.
- **Movements that begin at 12, 60 or 600 s, that stop and go, and several at once:** as in the docs, or in N2.
- **`Doubt::Stopped`:** never false with bunches up to 0.5 s or a solution at 2 Hz or more. With 1 s of either it is there half
  of the time, which the docs exclude (ten times a second). A start may be 0.5 s old, and is then doubted at the next look; that
  is honest.
- **A receiver that is worse than it says, without a magnetometer:** twice as bad, the heading stays trusted. Three times, in
  a gentle weave, it is doubted in 9 % of the time although it is right. Position and velocity are doubted as much.

**Mutations:** 24, of which 22 were caught, all by unit tests. A3 survives (N6). R6 survives too, but it only changes which
second a late sample counts for in the first moment of a second; the two stronger forms of it (X1, X2) are caught.

## Size

`align.rs` has 1,555 lines, but the code in it grew from 329 to 334 only. Docs went from 220 to 273 and tests from 652 to 917.
The new idea is in `rest.rs` (131 lines of code), one short function for each thing that is compared, and it reads well from top
to bottom. With `averages.rs` and `missing.rs` it is 715 lines of code, up from 497. I would keep all of it. What could go, if
the file is to be shorter: the tests into `align/tests.rs`, which more than halves it, and three of the six rows of the table of hidden
fields.

**Not verified:** the gate and the equal hashes, the 1,600 flights with their NEES, real recordings of a vehicle at rest, and a
vehicle that somebody holds in their hands.

# Re-review 2

Of 3aaf367 and 6ce44e4 only. **Verdict: approved.** N1 to N6 are ADDRESSED. Three new findings, all Minor (N7 to N9).

**3aaf367 only moves the tests.** The code of `align.rs` before them is the same byte for byte. `align/tests.rs` has a new first
line (`//! The tests of the alignment.`), and one `use` is wrapped differently because it is no longer indented. Nothing else.

## The findings of re-review 1

| | | What I ran on 6ce44e4 |
|---|---|---|
| N1 | ADDRESSED | The first start that a caller gets with GNSS from 60 s on, 100 vehicles each. First fix 1 km off: 0 wrong (100 before), and a good start 11 s after it. 20 and 5 m/s without velocities, and drifts of 0.4 and 0.5 m/s with them: no start in 90 s (100, 100, 90 and 61 wrong before). Standing: good, 6.0 s after the first fix. Back from an outage of 30 s with a fix that is 1 km off: no start until a good one 13 s after it. Mutations of the rule (either half is enough; each of the three sensors past it; halves of 4 and 7 s): all caught |
| N2 | ADDRESSED | The docs have the turn that goes on, the swing and the stated heading. Again 44, 30, 18 and 3 % at 0.1, 0.15, 0.2 and 0.3 deg/s, and 30 and 60 degrees off after 5 min in 40 and 39 of 40 |
| N3 | ADDRESSED | All 12 cells of the table are what I get. "1, 9 or 21 s" fits too: at 1 m/s there was a start in all of the seconds 5 to 10 after the first fix and in 39 % of 10 to 20; at 3 m/s in 14 % and none |
| N4 | ADDRESSED | 40 % and 59 % again, and no heading was further off than its deviation allows |
| N5 | ADDRESSED | The reason stays until the ten seconds are over. In a run with a turn of 0.3 deg/s, every message after the first 12 s named the change of the field. Both mutations that drop it are caught |
| N6 | ADDRESSED | A3 fails in `a_bias_that_walks_fast_is_less_certain` |

12 mutations, all caught.

## Does a sensor that comes and goes, or whose first measurement is far off, still get a good start?

Looked at ten times a second, 20 vehicles for each row, with the sensor beginning late and out for 4, 7, 12 and 30 s:

- **GNSS, one fix far off** (1 km with a fix every 1, 3 or 5 s, 30 m at 1 Hz): never wrong. Three in a row at 1 Hz: never wrong. Three in a row with a
  fix every 5 s, which is ten seconds of the same error: wrong for up to 9 s, and with one every 3 s for 3 s in one case of six. Two that agree are all that such a receiver gives, so
  nothing can tell.
- **Magnetometer, one or three samples far off** (30 uT at 10 and 1 Hz, 5 uT at 1 Hz): never wrong.
- **Barometer: yes, see N7.**
- **On and off in nine patterns, on for 1 to 12 s and off for 3 to 12:** at rest never wrong. At 1 m/s without velocities a start in 0 to 41 %, with GNSS always
  on in 38 %. At 3 m/s in 0 to 11 % instead of never: each time that GNSS is back, it hides the drift as at its first start,
  which is the case that is documented and stays. A magnetometer that is on for 1 s of 5 finds a turn of 0.2 deg/s as late as one
  with a fifth of the samples (50 % for both, 19 % at 10 Hz).

## Does a good vehicle ever wait for good?

No, if its fixes come at least every 5 s. 40 h each with a fix every 0.1, 1 and 5 s: 100.0 %, started over two, two and three times. Ten
minutes each with fixes that are lost (20 vehicles; share of the time with a start, and the longest wait):

| A fix every | none lost | every 10th | every 4th | 10 % by chance | 30 % by chance | 0.3 s of jitter |
|---|---|---|---|---|---|---|
| 1 s | 100 % | 100 % | 100 % | 100 % | 99.6 %, 3 s | 100 % |
| 3 s | 100 % | 95 %, 1 s | 87 %, 1 s | 94 %, 12 s | 73 %, 34 s | 100 % |
| 4 s | 100 % | 86 %, 3 s | 65 %, 3 s | 86 %, 27 s | 56 %, 54 s | 100 % |
| 5 s | 100 % | 82 %, 10 s | 53 %, 10 s | 82 %, 34 s | 49 %, 70 s | 98 %, 1 s |

With a fix every 5 s, one that is lost costs the start twice for 5 s, with half a second between. See N9. Measurements that are 4 s late do no
harm; at 5 s there is no start at all, as the docs say ("its delay included").

## New findings

- **N7 (Minor, not new, and I missed it before). One far-off sample of the barometer gives a start that is stated as good**
  (`align.rs:550`, `baro_height`). A stray fix is found by `stray_fix` and a stray field by the comparison with the first 5 s.
  Nothing looks at the barometer, whether the sample is its first or comes in the middle of a rest:

  | One sample | Its bias is off by | Stated | After it |
  |---|---|---|---|
  | 1 km off at 25 Hz | 4 to 7 m | 3.0 m | hardly any harm |
  | 6 km off at 25 Hz | 36 to 58 m | 3.0 m | all its samples are rejected for the next 2 min |
  | 100 m off at 1 Hz | 9 to 15 m | 3.0 m | up to 78 % rejected |
  | 1 km off at 1 Hz | 96 to 151 m | 3.0 m | all rejected |

  Three deviations are reached at about 2 km for 25 Hz and at 90 m for 1 Hz. While GNSS works, the filter's height stays right (3.6 m at
  most). If GNSS is lost right after the start, it is 89 and 170 m off (RMS) after a minute in the second and the last row,
  instead of 2. `NavHealth` has nothing to say in the minute after the start. The new sentence "One measurement alone may be wrong, and nothing would
  show it. So a start needs some of every sensor from both halves" (`align.rs:32`) reads as if this were found. Either hold each
  second of the barometer against the others, as for the fixes, or say there that a wrong sample of the barometer isn't found.
- **N8 (Minor). "GNSS has been heard for only 0 s, and has to be for 5 s" is wrong for a sensor that stopped**
  (`missing.rs`, `write_heard`). It reads as if GNSS had just begun, and it is also what comes 5 s after a receiver failed that had
  worked for an hour, or if its fixes come 5 s late. The old text ("no GNSS fix in the last 10 s") said it. With a fix every 10 s it counts 1, 2, 3, 4 and begins
  again, for ever, and never says that they are too rare. For zero, "nothing from GNSS in the last 5 s" would be right each time.
- **N9 (Minor, docs). "A fix every 5 s is enough"** (`align.rs:37`) holds only if none is lost. One sentence with the 82 % would do.

## The names and texts

`HiddenMovement::{Speed, Tilt, Distance, FieldChange}`, `Fixes`, `BaroSamples`, `MagSamples` and `after` are clear, and "seems to move" is right,
because a stray fix or a magnet can cause it too. Besides N8, two small things for someone who reads only the message:

- "the vehicle stands only since 72.0 s" can be read as "for 72 s", and it doesn't say how long it has to. "for only 3 s, and has to for 10 s"
  would match the texts of the sensors.
- In the first moment of a new rest, for under half a second, it also lists all three sensors as heard for 0 s.

**Not verified:** the gate and the equal hashes, and real recordings.
