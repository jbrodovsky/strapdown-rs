# Review of stage 3, task 1: ground and launcher (`9c5224c..22acf39`)

**Spec: met, with one gap that the brief itself causes (I1). Quality: needs fixes, all small.** The physics and the
simulator's promises held in everything I tried. What has to change is one test and two statements in the public docs.
No equation has to change.

My experiments ran on a copy in `/tmp/claude-1000/s/702030468107/scratchpad/task-1-review/new`
(`crates/strapdown-physics/examples/review.rs`, `promises.rs`, `bits.rs`). The worktree is untouched.

### Spec Compliance

- ✅ Ground: flat, optional, points that belong to the airframe, push without pull, friction that holds and then slides.
- ✅ Launcher: at rest, even acceleration, no turning, let go at the end, also inside a step. A call sets it off, which
  the brief left open. It suits "align, arm, launch".
- ✅ Without ground, results are the same bit for bit: six flights of 8 s in gusts (three of each vehicle) have equal
  hashes at `9c5224c` and `22acf39`.
- ✅ Bad numbers are refused by name. Starting below the ground, lying on the back and hitting at 50 m/s are tested and
  documented.
- ❌ Test 1 for the x500 has no wind in it (I1).
- Beyond the brief: `SimulatorConfig::ground_height` was removed. That is justified, see the answers.
- ⚠️ Not verified: the Aerosonde's length of 1.74 m (designation-systems.net answered 429), the hour of standing, and
  the 27 deliberate breakages. The last two are the author's word only.

### Strengths

- `ground.rs` and `launcher.rs` are one idea each, with the equations first and the code in the same words.
- All that can fail in `step` comes before the first change, and this survives the rail, its end and the friction memory.
- The energy test keeps its own account of where the points hold, so it doesn't repeat the code's mistakes.
- The limit for the slide from 20 m/s is calculated from drag, lift and sink rate, not fitted.
- The report is open about its TDD order and about the breakages that no test noticed at first.

### Issues

#### Critical (Must Fix)

None.

#### Important (Should Fix)

**I1. The x500 "stands still in the wind" without any wind force on it. Plan-mandated.**
`tests/ground.rs:211`. The x500's only drag is that of its rotors, and it goes with their speed. With the motors off, the
force of the air is exactly 0 N, so the test can't notice a vehicle that creeps in the wind. The brief asks for "motors
off and 5 m/s of wind", and the report repeats the result for "both vehicles".
The behaviour itself is right: with rotors at 300 and 650 rad/s in 5 m/s of steady wind (up to 14.5 N of thrust and
drag), it moved by 0 in two minutes.
*Fix:* let the rotors turn in that test, at 300 rad/s for example, and say why in its comment. Correct the report.

**I2. Two statements in the public docs are wrong, and later tasks would build on them.**

- `src/dynamics.rs:294`: "both vehicles of this crate lie within 1.5 mm of where shorter steps put them." That comes from
  a few chosen landings. In 60 gentle random ones per vehicle (0.3 to 1.5 m/s down), 1 ms against 0.1 ms:

  | | median | 90 % | worst | over 1.5 mm |
  |---|---|---|---|---|
  | x500, roll up to 10 degrees, 1 m/s | 0.55 mm | 2.4 mm | 5.6 mm, and 0.27 degrees of heading | 10 of 60 |
  | Aerosonde, roll up to 5 degrees, 15 m/s | 0.49 mm | 1.2 mm | 1.8 mm | 2 of 60 |

  `tests/ground.rs:513` calls "what it falls in a step" the limit. It isn't one: bounces enlarge the first error, and 26
  and 17 of the 60 were beyond it, by up to 6.8 times. 1 ms is still a good default.
  *Fix:* say "a few millimetres", and call the test's limit what it is, one for these two landings.

- `src/ground.rs:37`: the springs "throw the vehicle back with less than a third" of its speed. That holds only if the
  mass on a point is the `load` it was made for. Speed of the centre of mass after the bounce, over that before:

  | | 1 m/s | 5 m/s | 50 m/s |
  |---|---|---|---|
  | Level, both vehicles | 0.30 | 0.30 | 0.25 to 0.28 |
  | x500 on one foot, below its centre of mass | 0.51 | 0.47 | 0.23 |
  | Aerosonde, nose down | 0.40 | 0.40 | 0.38 |
  | Aerosonde, tail down | 0.66 | 0.65 | 0.32 |

  Touchdown detection has to expect a bounce of half the speed, not of 30 %.
  *Fix:* "about 30 % if it lands level, and up to two thirds if one point takes it all".

#### Minor (Nice to Have)

- **M1. `src/ground.rs:127`:** "half of what would stop the bounce altogether" is wrong. A ground that never pulls gives
  back 13.5 % at critical damping and 4.8 % at twice that (calculated, without gravity). Write "half of the critical
  damping".
- **M2. `src/multirotor.rs:188-194`:** every `Multirotor` stands on the x500's feet, whatever its size. The struct is
  public and general, and the brief says that the points belong to the airframe. The stated reason against fields is
  that they break tests of `strapdown-autopilot`. It is one line, `tests/multirotor.rs:64`, which needs a `..`. Do it
  now, before more code takes the struct apart.
- **M3. Nothing starts a vehicle standing on the ground.** `on_launcher` builds the whole state. For the ground, the
  caller needs 0.227 m less 5 mm, which is a private constant, and the Earth's rate. The example and the tests write
  `101.227`, `0.222` and `0.115` by hand. Something like
  `FlightDynamics::on_ground(airframe, environment, ground, below, heading, lag, time)` would take the height from the
  contact points. The take-off task needs it.
- **M4. `src/ground.rs:151`:** `check_zero_or_more` does the same as `check_magnitudes` in `src/sensors/mod.rs:224`. Keep
  one.
- **M5. `src/ground.rs:241`:** the comment on `Touch` says that all vectors are along north, east and down. `position` is
  Earth-fixed.
- **M6. `src/dynamics.rs:309-324`:** a reader has to work out why it says `self.rail.is_none() || in_the_air > 0`. It is
  for a free vehicle's step of no length. Take the time on the rail first, zero without one, and both parts of the step
  follow from it.
- **M7. `src/fixed_wing.rs:38-44`:** the lean of 8.5 degrees comes from the 22 cm between belly and wing tips, for which
  there is no source. The docs name the published length and wingspan, which don't fix it. Say that 15 to 30 cm would
  give 6 to 12 degrees.
- **M8. `src/ground.rs:101-105`:** the 0.45 is *kinetic* friction. The model also uses it as the limit of holding still.
  Say so.
- **M9. Contact can't be seen from outside.** The design checks sink rate and bank *at touchdown*, and nothing tells a
  test when that was. Not asked for here, but the landing task needs it.

### Answers

**Friction with memory.** The reason is right: two of the four stages are guesses, and a failed step has nothing to undo.
It costs almost nothing. A plate that was shaken, pushed around in a circle, or pushed beyond the limit in pulses ended
within 0.3 mm of the same place with steps of 1 ms and 0.1 ms.

- *Lifting off and landing again:* the place is forgotten and taken anew. It is where the point is at the end of its
  first step on the ground, so up to one step's way late. This is part of the step error in I2.
- *Turning direction:* 1.5 times the limit, turning at 1 Hz for 10 s: 0.22 m of way, 16 mm off ideal friction, which has
  no springs.
- *Spinning on the spot:* an x500 at 20 rad/s slows down with 40.110 rad/s^2. Expected: 40.11. It stops within 4 um of
  where it stood.
- *Short slides:* no creep from the memory. The springs do have a frequency of their own of about 7 Hz. A force that
  swings at 5 Hz and peaks at 0.95 of the limit is enlarged by it and slides, 27 mm in 10 s. The step has no part in
  that, and it matters only for shaking near that frequency.

**Energy** doesn't grow. 1000 random landings per vehicle with any attitude, up to 30 m/s along each horizontal axis,
20 m/s down and 20 rad/s about each axis, without air: at most 9e-7 J (x500) and 5e-6 J (Aerosonde) in a step, which is
2e-8 of the energy and rounding. No error, no NaN. After 12 s, 23 and 6 of them still moved. The fastest x500, which
rolled over the ground, lay still by 16 s.
With wind up to 10 m/s, turning motors and deflected surfaces, 300 per vehicle, I subtracted the work of motor and air.
The x500 keeps 3e-4 J unexplained over a whole landing. The Aerosonde has 0.13 J, but just as much without any ground, and
19 times less with a quarter of the step: that is the error of my sum, not of the contact.

**Older promises.** All hold. A flight from the rail (launched in the middle of an IMU interval, a rail that ends inside
a step, gusts, all sensors) to a landing and a slide:

- twice the same config: the same 5759 events and the same simulator to the last digit;
- cut into random pieces with about 500 failed steps per flight, 40 times: the same events and the same simulator, all 40.
  Also with the events taken late;
- a perfect IMU gave 3000 samples for 12 s. Their sum is within 7e-13 m/s and 2e-15 rad of the bare dynamics.

**IMU at rest.** Gravity's reaction and the Earth's rate, at eight latitudes from pole to pole. On the ground, with the
x500 level and the Aerosonde leaning, within 6e-11 m/s^2 and 2e-13 rad/s. On the rail at 0, 15, 60 and 90 degrees, within
2e-11 m/s^2 and 1e-16 rad/s.

**`with_ground` instead of `ground_height`.** Better: the range finder and the feet can't have two grounds. `Ground` and
`Launcher` are plain structs with units, easy to fill from a config file. Aligning on the launcher and launching is
simple. Standing on the ground and taking off isn't yet (M3). `Launcher::place` is a height above the ellipsoid, so a
config that means "1.5 m above the ground" has to add the two.

**Resting pose.** Plausible for a wingspan of 2.9 m, a length of 1.7 m and a belly landing, but uncertain by some 3
degrees (M7). Level, the wing tip touches before the belly from 8.6 degrees of bank on, which is inside the 10 that the
design allows. Landings at 20 m/s and 1 m/s down with up to 15 degrees of bank all ended upright on a wing tip, after 42
to 45 m, with up to 15 degrees of new heading and 5 to 8 g at the IMU. For the next tasks:

- Detecting touchdown can't ask for level wings, and shouldn't have 8.5 degrees built in.
- "Within 10 degrees of level" has to be measured at first contact. At rest, 1.5 degrees are left.
- It leans over up to 2 s after touchdown while it slides, so the attitude changes on the ground.
- In gusts around 8 m/s, a parked Aerosonde is blown about by a metre. In steady wind up to 12 m/s it stays.

**Sources.** Both right.

- PX4's `x500_base/model.sdf`: the bars are 0.25 x 0.015 x 0.015 m at y = +-0.132 and z = -0.2195. That gives 125, 132 and
  227 mm.
- Linthorne and Cooper, table I (the authors' manuscript at Brunel University): natural grass rugby pitch, 0.45 +- 0.01,
  kinetic. The sled had 3.3 kg, up to 55 kg with weights, on two tubes of bare steel.

### Assessment

**Task quality:** Needs fixes

**Reasoning:** The contact, the friction memory, the rail and the error handling are right and easy to read. I1 and I2
are a test that doesn't test the wind and two wrong promises in the docs, and both take minutes to correct.

---

# Re-review 1 (`22acf39..62cae8c`)

**Verdict: all my findings are fixed. The new code is right for both of our vehicles, but needs two small fixes: I3 and I4.
Ruling 63 is right in its reason; its number should be 1.4e-10 rad.**

My experiments: `/tmp/claude-1000/s/702030468107/scratchpad/task-1-review/fix1`, there
`crates/strapdown-physics/examples/review2.rs`. The worktree is untouched.

## 1. My findings

| | | Evidence |
|---|---|---|
| I1 | Addressed | The rotors turn at 300 rad/s, and the test first asserts that the wind pushes with 0.48 N. |
| I2 | Addressed | "Less than 4 mm apart in 99 of 100" holds in 600 landings of my own per vehicle: 99 % within 1.8 mm (x500) and 3.8 mm (Aerosonde), worst 5.1 and 4.6 mm. "Up to two thirds" is calculated and tested on every point that can take a landing alone. The test's 7 mm is now called measured, which it is. |
| M1, M5, M7, M8 | Addressed | Read in the diff. |
| M2 | Addressed | `Feet` is a field, with one `..` in the autopilot's test. |
| M3, M9 | Addressed | By the new code, see part 2. |
| M4 | Addressed | One check is left. |
| M6 | Addressed | Easier to follow. The hashes of my six flights without ground are still those of `9c5224c`. |

The simulator's promises still hold with the new state: the 40 flights with about 500 failed steps each end in the same
simulator, `last_touchdown` included.

## 2. The new code

### Important

**I3. `on_ground` accepts a vehicle that can't stand, and starts it upside down below the ground.** `src/resting.rs:100`.
The search follows the fall to its end. If the feet aren't around the centre of mass, that end is a vehicle that hangs from
its points, with its centre of mass below the ground. The caller gets `Ok`.

- Three feet that are all in front: `Ok`, roll 180 degrees, height -0.23 m.
- A belly with two points and no wing tips: `Ok`, roll 180 degrees, height -0.13 m.
- 300 random sets of 3 to 8 feet below the centre of mass: 140 hang upside down, none is refused.
- Two feet side by side: `Ok`, standing, but it falls over in the simulation. Only the bank gets a first push, not the
  pitch, so the search stays on a balance that isn't stable.

The docs say that the vehicle "stands on `ground`", and that one that can't stand level "leans to the right". A mistake in
the feet of an own airframe or in a config is then a strange flight and not an error. `a_box_on_one_foot_hangs_from_it`
even asserts it.
*Fix:* return `Invalid` ("contact points: the vehicle falls over on them") if the centre of mass ends at or below the
ground, start with a little pitch too, and turn that test into a refusal. I tried it, in four lines: all of the cases above
are refused, the poses of our two vehicles stay, and the other seven tests in `standing.rs` pass.

**I4. `last_touchdown` is easy to misuse, and its own advice is wrong in one case.** `src/dynamics.rs:437`.

- *Read once at the end,* it gives the last bounce, which is always the softest. Of 200 landings per vehicle that came down
  faster than the design's 1.5 m/s, it hid that in 90 (x500) and 30 (Aerosonde). A check of the landing would pass. The bank
  differed by up to 15 degrees.
- *Read after every sample, keeping the first,* as the docs advise, it gives a hop at take-off if there was one. With rotors
  that take 3 s to get up to speed, an x500 had one in 6 of 50 take-offs in 5 m/s of gusty wind, and in 38 of 50 in 8 m/s.

*Fix:* see the third answer below.

### Minor

- **M10. `src/ground.rs:76`:** `expect` in an example of the docs, the only one in the crates. The project's rule is no
  `expect` outside of tests, and users copy examples. `if let Some(touchdown)` does it.

### Your questions

**Is the search the simplest way that is right?** Yes, keep it. I tried letting the simulator settle:

| | Search | Settling in the simulator |
|---|---|---|
| Aerosonde | 0.7 ms | 14 ms, 1300 steps |
| Pose | exact | the same to 0.001 degrees |
| Code | one function of 45 lines | an airframe without air and motors around the real one, a loop, a rule for "at rest", and then the start built anew, because it has moved and turned a little |

Without friction, settling never ends: nothing stops the sliding and turning, and it was still going after 60 s. So it isn't
less code, and it has more to explain. The search is walking downhill on the energy of weight and springs, with steps that
are short enough for any set of points. One sentence that says so would help its reader.

- *Does it always end?* Yes, after a million rounds at the latest, about 50 ms. In 600 random sets it always found an end.
  The number of rounds grows as the points get stiffer: the Aerosonde would be refused below a sink of about 0.1 mm, with a
  message that then isn't right. Steps of 1 ms are at their limit there too.
- *Friction:* it plays no part in the pose, and none, 0.45 and 10 give the same.
- *Poles:* right at both, and next to them.

**Seven arguments.** Easy enough. Each has a type of its own, so swapping two doesn't compile, and each is a line of a config
or a known value. The one that needs thought is `lag`, which has to fit the actuators given to `Simulator::new`. That is so
for all three constructors.

**Which touchdown?** I would take **the first one since a reset**, with the reset in the same call, as `take_increment` does
it already:

```rust
/// The first touchdown since the last call of this, or since the start.
pub fn take_touchdown(&mut self) -> Option<Touchdown>
```

A judge calls it when the landing begins and drops the answer, and calls it again when the vehicle is at rest. There is
nothing to look at in between. Whoever wants every touchdown calls it after each sample.

- *Not "since the last take-off":* seen from the ground, a bounce is a take-off. The simulator would need a rule for how long
  or how high counts, and an aircraft that still has lift can float for long after a bounce.
- *What is left to misuse:* forgetting the first call. Then a hop at take-off counts as the landing. For an aircraft from the
  launcher there is none. With `last_touchdown`, the obvious use is the wrong one, and it errs towards passing.

In the code, `follow` sets it only if there is none yet. It is as long as now.

## 3. Ruling 63

**The reason is right.** Each of the four numbers of the attitude is below 1 and rounded by up to 5.6e-17, and the angle is
twice the length of that: 2.2e-16 rad. At rest every step rounds the same way, so it does add up in proportion to the steps
and not to their square root. Put differently, a rate of up to 2.2e-13 rad/s turns the vehicle by less than is ever seen,
and the IMU still sums it up.

**It is needed.** I ran the test's ten minutes for both vehicles at six latitudes and five headings. Of 60 runs, 19 are over
4e-12 rad, at 45 degrees too, with a heading of 77. The largest is 7.4e-11 rad.

**The number is slightly short.** 600,000 times 2.22e-16 is 1.33e-10, and the rounding of the IMU's own additions, which the
old limit was for, adds 2e-12. Take **1.4e-10 rad**. The comment at `tests/ground.rs:188` then has to say that the limit
includes the rounding of the attitude.

## Open findings

- **Critical:** none.
- **Important:** I3, I4.
- **Minor:** M10, and the number and comment of Ruling 63.

**Task quality:** Needs fixes, all small. After I3 and I4 I see nothing that stands in the way of a merge.

# Re-review 2: 62cae8c..b8f1669

Only fix round 2. I read the whole diff, and ran everything in a copy of `b8f1669` of my own. I changed nothing in the
worktree.

**Verdict: approved.** I3, I4, M10 and Ruling 63 are done, and I found nothing that the fixes break. Two Minor findings are
new, M11 and M12. M11 is worth its three lines before the merge.

## 1. The findings of re-review 1

| Finding | State | Checked with |
|---|---|---|
| I3, a vehicle that can't stand | done, but see M11 | 900 random sets of feet, 14 odd ones, both vehicles at 6 latitudes |
| I4 and Ruling 64, `take_touchdown` | done | 200 landings per vehicle and 50 take-offs with hops, with failing steps |
| M10, `expect` in an example | done | read |
| Ruling 63, 1.4e-10 rad | done | 1.33e-10 + 2e-12 is below it, and the comment has both parts. The largest of my 60 runs last time was 7.4e-11 |

**Nothing else changed:** the six hashes of flights without ground are the same. So are the events and the simulator after 40
flights in random pieces with 20,209 failed steps. `standing` passes with 11 tests, `ground` with 21.

### Does `on_ground` refuse the right ones?

I compared it with a slow fall that I wrote separately: at each attitude the height at which the springs carry the weight,
then a small turn. I also let each refused vehicle go, level and with the same nudge, in the simulator.

| 300 sets each | Accepted | Below the ground | Doesn't stay | Refused | Wrongly refused |
|---|---|---|---|---|---|
| Feet below the centre of mass (the sets of last time) | 160 | 0 | 0 | 140 | 4 |
| The same, all feet equally stiff | 155 | 0 | 0 | 145 | 5 |
| Points anywhere | 133 | 0 | 0 | 167 | 1 |

- **All that end upside down below the ground are refused:** yes, none is left.
- **Only those that can't stand:** no, 10 of 900 can. That is M11.
- Of the points anywhere, 3 are accepted lying on their back. They do rest there, on points that they have on top.
- One pair of feet still stays balanced: two feet on a line along 0.3 back and 1 to the right, exactly across the nudge.
  Any single nudge has such a line. Nothing to do.

### Does `take_touchdown` give the hard first touch?

**Yes, in all 400 landings.** I called it once before the landing and once at rest. 98 bounces of the x500 and 34 of the
Aerosonde came in between. All 400 had a touch faster than 1.5 m/s, and it hid none. Last time the last touch hid 90 and 30.

**Also if steps fail.** Some 65,000 steps per vehicle failed in between, 1,792 and 1,411 of them within 1 ms of a touch. The
touchdown and the final state were the same to the last digit. Taking it after every step gave the full list.

**Hops:** of 50 take-offs in gusts of 8 m/s, 38 had one. With the first call, as the docs say, the answer was right in all 50.
In 25 of these it was `None`: without a controller, the x500 had tipped over and didn't come down again. Without the first
call, all 38 gave the hop.

## 2. New findings

### Minor

- **M11. `src/resting.rs:92`: the search starts with the centre of mass on the ground, so it can tip over a vehicle that
  stands.** With `height = 0.0`, every foot starts as deep in the ground as it is long. If the centre of mass isn't in the
  middle of the feet, that push turns the vehicle before it has risen. The result is "falls over on them", which isn't true.
  - *With the feet of the x500:* a centre of mass 89 mm behind the middle, which is 36 mm before the rear feet, is refused.
    In the simulator, that vehicle stands at 1.8 degrees. With feet 0.4 m long, it begins at just over half of the way to the feet.
  - *Rarely, it accepts the vehicle on another side than the one it would come to rest on:* 3 of 900, one of them at 57
    degrees instead of 10.
  - It also contradicts the new module docs: "it ends where the vehicle would end up if it could only fall slowly".
  - *Why Minor:* it is an error and not a wrong state in nearly all cases, and the x500 and the Aerosonde are far from it.
  - *Fix, tried:* let the lowest point just touch at the start.

    ```rust
    // Its lowest point just touches.
    let depths = footing.points().map(|point| point.place.si().dot(&down));
    let mut height = depths.fold(f64::NEG_INFINITY, f64::max);
    ```

    With it, none of the 900 is wrongly refused or on another side, and all that are accepted stay. The poses of both vehicles
    are the same to 0.1 mm and 1e-4 degrees, and `standing` and `ground` pass. A test: the feet of the x500 with the centre
    of mass 90 mm behind the middle.

- **M12. `src/dynamics.rs:244`: "One that can't stand level leans to the right."** Since the nudge has a pitch too, one that can
  only tip forward or back leans onto its tail. Two feet side by side with a point at the nose and one at the tail stand with
  the nose 14 degrees up. Say "leans to the right, or back".

## 3. For later, not in the verdict

- A vehicle whose feet are level with its centre of mass or above it does rest on them, and is refused as falling over. I
  proposed that check. No real vehicle has its feet there, so I would leave it.

## Open findings

- **Critical, Important:** none.
- **Minor:** M11, M12.
