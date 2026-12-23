# Stage 3, Task 1: ground and launcher in the simulator

Worktree `v2-ground`, branch `v2-ground`, on `9c5224c`:

- `bb4969c` Give the simulator ground to stand on
- `22acf39` Launch a fixed-wing from a rail
- `c370f96` Say what the ground can and can't do (fix round 1)
- `62cae8c` Start a vehicle on the ground, and say when it touches (fix round 1)
- `b8f1669` Refuse a vehicle that can't stand, and give the first touch (fix round 2)
- `f29156c` Start the search for rest from the first touch (leftovers, on top of `60a0c93`)

**Corrected in fix round 1:** items 1 and 6 of "What the tests found", the bounce at 50 m/s, and item 2 of "Please look at".
What was wrong is in "Fix round 1" at the end.

Only `strapdown-physics` changed, and the two READMEs where they describe it.

## What is there now

**Ground** (`src/ground.rs`). `Ground { height, friction }` and `ContactPoint { place, stiffness, damping }`. A vehicle gets
it with `FlightDynamics::with_ground(ground)`. Without that call there is none, and it falls as before. An `Airframe` names
its points in `contact_points()`, which has a default of none, so other airframes compile as they are.

- Across the ground: `push = stiffness * depth + damping * sink rate`, never below zero.
- Along it: a spring and a damper to the place where the point touched down, never more than `friction * push`. If the
  spring is stretched further than that, the place is dragged along.
- **The places change between steps, not in the four stages of one.** The Runge-Kutta step looks four times, twice of
  them at guesses of where the vehicle will be, and a guess must not drag anything. It also keeps `step`'s promise: all that
  can fail comes before the first change, so a failed step leaves the friction memory as it was.

**Launcher** (`src/launcher.rs`). `Launcher { place, elevation, course, length, speed }`,
`FlightDynamics::on_launcher(airframe, environment, launcher, lag, time)`, and `launch()` on `FlightDynamics` and
`Simulator`.

- **A call sets it off, not a time in the config.** A mission aligns, arms and then launches, and it knows only while it
  runs when it is ready.
- The rail gives the acceleration, `v^2 / (2 L)`, and takes up everything else. The motor and the surfaces do follow their
  commands on it.
- The end of the rail may lie inside a step. That step has two parts, one on the rail and one in the air.
- It can be combined with ground. The rail doesn't look at the ground, which the docs say.

**Numbers.**

| | |
|---|---|
| x500's feet | PX4's `x500_base/model.sdf`, BSD-3, named in the code: 125 mm to the front and back, 132 mm to the side, 227 mm down. The four rotors are points too, for a vehicle on its back. |
| Aerosonde | Ours, and the docs say so: two points on the belly, the wing tips, the tail. They fit the published 1.74 m of length and the wingspan. It leans 8.5 degrees on one wing. |
| Spring | Each point sinks in by 5 mm under its share of the weight. |
| Damper | Half of the critical damping. A bounce leaves `exp(-2 pi / sqrt(27))`, 30 %, of the speed. |
| Friction of grass | 0.45. Linthorne and Cooper, *Sports Biomechanics* 12(2), 2013, table I: a sled on steel tubes on a natural rugby pitch, 0.45 +- 0.01 for 3 to 55 kg. |

## What the tests found

1. **Standing.** In 5 m/s of wind, both vehicles stay where they are to the last bit. The test in the repository runs ten
   minutes; I ran the hour outside of it. The x500's rotors turn at 300 rad/s, below what lifts it, because only turning
   rotors feel the wind: 0.48 N of drag and 3.1 N of lift. Its column is from `c370f96`, the Aerosonde's from `22acf39`:

   | One hour, 3.6 million steps | x500 | Aerosonde |
   |---|---|---|
   | Position moved | 0 | 0 |
   | Highest speed | 0.48 um/s | 0.40 um/s |
   | IMU's velocity sum off, of 35.3 km/s | 2.1 um/s | 0.4 um/s |
   | IMU's angle sum off, of 0.2625 rad | 1.8e-11 rad | 1.2e-11 rad |

   The speed isn't quite zero because the position is rounded to 0.93 nm: what moves it by less than half of that per step
   is never seen.
2. **Falling from 1 m,** level, tilted and on its back: both come to rest. The most energy that one step added was
   3.5e-7 J, of up to 14 kJ. That is rounding of the position and the change of gravity with height. The limit is 1e-6 J.
3. **Touchdown at 20 m/s and 0.3 m/s down.** Friction alone gives 45.32 m. With the air's drag and lift it is 42.76 m, and
   the harder push while it sinks in takes off up to 0.71 m. So the limit is 42.05 to 42.76 m (2 mm more on each side for
   the springs). Found: 42.14 m.
4. **A push of 0.99 of the friction** moves a plate by what its springs give, 2.2 mm, to 0.1 %, and it doesn't creep by 10 nm
   in a minute. One of 1.01 slides with the acceleration that follows, to 0.1 %.
5. **Launcher.** 3 m, 20 m/s: it takes 0.3 s. The velocity at the end is right within 1e-12 m/s, the way within 0.24 um and
   the IMU's sum within 1 nm/s. With motor and
   wind the state on the rail is the same, bit for bit, as without. With a rail that ends inside a step, 1 ms and 0.05 ms
   agree to 0.09 um after a second.
6. **Steps.** 300 random landings of each kind, up to 10 degrees askew and at 0.3 to 1.5 m/s down, against steps of 0.1 ms.
   How far apart they lie in the end, in mm:

   | | Step | Median | 90 % | 99 % | Worst |
   |---|---|---|---|---|---|
   | x500, straight down | 1 ms | 0.16 | 0.43 | 0.67 | 0.89 |
   | x500, up to 1 m/s sideways | 1 ms | 0.42 | 1.22 | 3.46 | 331 |
   | Aerosonde, 20 m/s | 1 ms | 0.37 | 1.22 | 2.00 | 3.17 |
   | Aerosonde, 20 m/s | 0.25 ms | 0.11 | 0.32 | 0.67 | 0.72 |

   The 331 mm are one x500 that was about to tip over, at 81 degrees: there, any small difference decides to which side it
   falls. Apart from such cases, **1 ms is good enough** for landing. This is a measured spread, not a bound that follows
   from a calculation. The test's limit is 7 mm, twice the 3.5 mm. Steps of 8 ms still come to rest (tested); at 12.5 ms
   the x500 no longer does.
7. **What exists stays.** The hashes of eight flights of both vehicles from before the change are the same after both
   commits. NASA's cases, the flights and `same_bytes` pass.
8. **Refused by name:** friction, stiffness, damping, place, height, more than 8 points; elevation, course, length, speed.
   Launching when nothing waits is an error too.

Also asked:

- **Started below the ground,** a vehicle is thrown out by its springs. An x500 that is 23 cm deep flies up 1.5 m; one that is
  10 m deep would leave at 290 m/s. The docs say to start with the points at the ground.
- **On its back,** the x500 lies on its rotors, and the Aerosonde on its wing tips and nose.
- **At 50 m/s,** it sinks in by half a metre and is thrown back, with 30 % of the speed if it lands level and up to two
  thirds if it lands on a single point. Nothing breaks: whether a
  landing was too hard is for the user to say. All of these come to rest without gaining energy.

After an error in the middle of a slide, the `Simulator` goes on as if there had been none: same events, same state, same
friction memory. The same is tested for `FlightDynamics` before the launch, on the rail, across its end and after it.

## Gate, on `22acf39`

`gate.sh`, where `ok` is an exit status of 0, and the last line is that of the script:

```text
ok   fmt 
ok   lint 
ok   docs 
ok   test 730 passed, 0 failed
ok   doc-codes 108 passed, 0 failed
ok   uom-f32 
ok   thumb 
ok   no-c 
ok   one-copy 
ok   bench-fmt 
ok   bench-lint 
ok   bench-test 122 passed, 0 failed
ok   build 
ok   bytes 
ok   same-bytes 
exit 0
```

`cargo deny --locked check`: exit 0. `bb4969c` alone: Clippy for the workspace and all tests of `strapdown-physics` pass.
`gate.sh` sets 10 build jobs itself; everything else that I ran had `-j 6`.

## TDD evidence

**Ground.** I explored the contact with a draft of `ground.rs` before I wrote its tests, so its RED comes from the finished
tests with the ground's force taken out, not from tests that came first.

- RED: `cargo test -j 6 --release -p strapdown-physics --test ground`, exit 101, 15 of 18 failed, because everything falls
  through or slides on. For example `122.57499048677087 m` (sink at rest), `0.1 m/s, then 0.10000000000000002` (bounce),
  `25.460854637522743 m and not 0.0011250000000000001` (push below the friction). The two tests of refusals passed, as they
  should. `shorter_steps_give_the_same_landing` passed too, which was a fault of the test: it now also checks that the vehicle
  has come to rest.
- GREEN: same command, exit 0. 19 tests now.

**Launcher.** Tests first.

- RED: `cargo test -j 6 --release -p strapdown-physics --test launcher` didn't compile: `no 'Launcher' in the root`,
  `no associated function or constant named 'on_launcher'`, `no method named 'launch'`.
- GREEN: exit 0. 13 tests now.

**Breaking it on purpose.** I made 27 small changes to the code, one at a time, such as a push that pulls, no dragging, no
Coriolis acceleration on the rail, or a rail that ends with the step. No test noticed four of them at first. Three got a new
test: ground that doesn't turn with the Earth, a motor that stands still on the rail, and a rail that is let go before a
step fails. The fourth has no effect on the motion: keeping the used-up rail, which then takes a part of zero of each
step.

## Files

New: `src/ground.rs`, `src/launcher.rs`, `tests/ground.rs`, `tests/launcher.rs`. Changed: `src/dynamics.rs`,
`src/environment.rs`, `src/fixed_wing.rs`, `src/multirotor.rs`, `src/plant.rs`, `src/lib.rs`, `tests/plant.rs`, both READMEs.

## Please look at

1. **`SimulatorConfig::ground_height` is gone.** The range finder now measures down to the ground of the dynamics, or to the
   ellipsoid if there is none. With both, the vehicle could have stood on one ground and measured another. I changed
   `tests/plant.rs` for it: its height comes from `with_ground` now, and the check of a height that isn't finite moved to
   `tests/ground.rs`. No expected value changed. Briefs of later tasks that name `ground_height` need the new form.
2. **The feet are a field of `Multirotor`** since fix round 1. One line of `strapdown-autopilot/tests/multirotor.rs` got a `..`
   for it.
3. **A step costs more with ground,** very roughly a quarter more, measured on this busy machine. I have no fair comparison
   of a step without ground with one before the change.
4. The Aerosonde comes to rest leaning on a wing tip. Touchdown detection and landing should expect a roll of 8.5 degrees.

## Fix round 1

### Corrections, `c370f96`

| Finding | What changed |
|---|---|
| I1 | The x500 stood with its motors off, and then the wind doesn't push it at all. So the first report's "stands in 5 m/s of wind" wasn't shown for it. Now its rotors turn at 300 rad/s, and the test asserts that the wind does push. The Aerosonde's test stays. |
| I2 | Two public statements were wrong. "Within 1.5 mm" is now the measured spread above, with the vehicle that is about to tip over as the exception. "Less than a third" after a bounce is now 30 % for a level landing and up to two thirds on a single point. The second is calculated, and has a test: `a_bounce_on_one_point_leaves_up_to_two_thirds_of_the_speed`. The limit of the test of the steps **changed from the fall in one step to 7 mm**: the old argument didn't hold, and 7 mm is twice the measured 99 %. |
| M2 | `Multirotor` has `feet: Feet { front, side, below }`, and one line in `strapdown-autopilot/tests/multirotor.rs` has a `..`. |
| M4 | One check instead of two. |
| M1, M5, M6, M7, M8 | As the review proposes. M6 needed care: a step of no length still renormalises the attitude as before, or one hash changes. |

### M3 and M9, `62cae8c`

**Replaced in fix round 2:** `last_touchdown`, the vehicle on one foot that hangs from it, and the angle's limit of 4e-12.

**`FlightDynamics::on_ground(airframe, environment, ground, below, heading, lag, time)`.** The resting pose is worked out, not
simulated (`src/resting.rs`): height and attitude move a little way to where the weight and the springs push them, until
they no longer do.

- Cost: 429 rounds and 0.02 ms for the x500, 19 522 rounds and 0.7 ms for the Aerosonde. 0.1 s of flight took 0.9 ms. The
  machine was busy, so take these as rough.
- The search starts with 1 degree of bank to the right, so an Aerosonde always leans to the right, by 8.5 degrees.
- It counts the weight only. Wind and turning motors push from the first step on. In calm air with the motors off, the x500
  moves by up to 65 nm. The cause is gravity, which isn't quite square to the ellipsoid (1.5e-5 m/s^2 along the ground at 45
  degrees).
- It has 7 arguments, the most that Clippy allows.
- No points, or none with a stiffness, is refused by name; so is a heading that isn't finite. A vehicle with a single point
  hangs from it upside down, since only points touch the ground. A test shows that.

**`is_on_ground()` and `last_touchdown() -> Option<&Touchdown>`,** on `FlightDynamics` and `Simulator`.
`Touchdown { time, state }` is the last state in the air, so the ground has not changed its speed or bank yet. It is less than
one step early.

- It is the **latest** touchdown, and a vehicle that bounces has several. For the first one, look after every IMU sample and
  keep the first.
- `None` for a vehicle that started on the ground. On the rail a vehicle isn't on the ground.
- `with_ground` now takes hold at once, so it can also return the errors of `step` for the vehicle's place.

### Limits that I moved, and one that I put back

- **Put back:** `an_x500_stands_still_in_the_wind` failed while I worked on M3, with 4.7e-12 rad against its limit of
  4e-12. I raised the limit to 1.3e-10 and amended the first commit with it. That breaks the rule never to loosen a limit to
  make a test pass, so I took it out again: `c370f96` is as it was, and the limit is 4e-12. The test passes since it starts
  with `on_ground`, but **only just: 3.91e-12**.
- **For you to decide:** that limit counts the rounding of the IMU's additions only. The rounding of the attitude can add up
  to 1.3e-10 rad (2.2e-16 in each of 600 000 steps). So a harmless change can make this test fail. I would use 1.3e-10, and
  the test's comment has the calculation, but the limit is unchanged until you say so.
- **My own new test:** `check_that_it_starts_at_rest` first allowed 3 nm, and the x500 moved 3.4 nm. I had left out that
  gravity isn't square to the ellipsoid. With it, the springs give 29 nm and swing by up to twice that, so the limits are now
  0.1 um and 0.3 urad for the pose, and 4 um/s and 0.3 urad for the IMU.

### Tests

**RED:** `cargo test -j 6 --release -p strapdown-physics --test standing` didn't compile: `unresolved import
strapdown_physics::Touchdown`, `no associated function or constant named on_ground`, `no method named is_on_ground`, `no method
named last_touchdown`. With the code, 7 of 8 passed; the eighth is the 3 nm above.

**GREEN:** same command, 8 passed. The whole crate passes (`tests/ground.rs` 21, `tests/launcher.rs` 13, `tests/plant.rs` 14).
The eight hashes from before Task 1 are still the same.

**Breaking it on purpose:** 17 changes to the code of M3 and M9, one at a time. The tests in `standing.rs` notice all of them.

**Files:** new `src/resting.rs`, `tests/standing.rs`. Changed: `src/dynamics.rs`, `src/ground.rs`, `src/plant.rs`, `src/lib.rs`,
`src/fixed_wing.rs`, `src/multirotor.rs`, `src/sensors/mod.rs`, `tests/ground.rs`, the crate's README, and
`strapdown-autopilot/tests/multirotor.rs`.

### Gate, on `62cae8c`

`gate.sh`, on the committed tree, which nothing touched meanwhile:

```text
ok   fmt 
ok   lint 
ok   docs 
ok   test 740 passed, 0 failed
ok   doc-codes 108 passed, 0 failed
ok   uom-f32 
ok   thumb 
ok   no-c 
ok   one-copy 
ok   bench-fmt 
ok   bench-lint 
ok   bench-test 122 passed, 0 failed
ok   build 
ok   bytes 
ok   same-bytes 
gate exit 0
```

`cargo deny --locked check`: `advisories ok, bans ok, licenses ok, sources ok`, exit 0.

## Fix round 2

One commit, `b8f1669`. Only `strapdown-physics` changed.

| Finding | What changed |
|---|---|
| I3 | `on_ground` refuses a vehicle whose centre of mass ends at or below the ground: "contact points: the vehicle falls over on them". The search starts with 0.3 degrees of pitch besides the 1 degree of bank. They differ on purpose: with the same angle, two feet on a diagonal stay balanced (tested). |
| I4, Ruling 64 | `take_touchdown(&mut self) -> Option<Touchdown>` replaces `last_touchdown`, on `FlightDynamics` and `Simulator`. It gives the first touch since the last call and forgets it. The docs say when to call it, with the hop at take-off as the reason. |
| M10 | The example has `if let` instead of `expect`. |
| Ruling 63 | The angle's limit is 1.4e-10 rad, and the comment above it has both parts: 1.33e-10 for the attitude and 2e-12 for the additions. |

- **Our two vehicles keep their poses:** height to 0.1 nm, roll and pitch to 1e-9 degrees, at latitudes 0, 45 and -80.
- **Not asked for, but wrong in what I had written:** when the search ran out of rounds, it said "no rest on them". The review
  notes that the cause is then the stiffness, and that is so: the Aerosonde's points pass with a sink of 0.1 mm and fail with
  0.08 mm. The message is now "too stiff to find out how the vehicle stands", with a test.
- **What `take_touchdown` can't prevent:** whoever forgets the first call gets the hop. The docs say so.

### Tests

**RED,** `cargo test -j 6 --release -p strapdown-physics --test standing`:

- First it didn't compile: `no method named take_touchdown found`, for `FlightDynamics` and `Simulator`.
- Then with a stand-in that returned the last touchdown, as before: 5 of 11 failed. `a_vehicle_that_falls_over_is_refused` with
  `one foot, left: Ok(())`, and the four that take a touchdown and then expect none.
- `a_hop_at_take_off_is_not_taken_for_the_landing` passed with that stand-in, which was a fault of the test. It now also checks
  the time of the landing, and fails if the last touch is given.

**GREEN:** same command, 11 passed. The eight hashes from before Task 1 are still the same.

**A step that fails** leaves the touchdown as it was, both the one that waits to be taken and the one that the step would have
found: `a_step_that_fails_leaves_the_touchdown_as_it_was`.

**Breaking it on purpose:** 10 changes, among them no pitch at the start, a pitch like the bank, no refusal, the last touch
instead of the first, and one that isn't forgotten. The tests notice all of them.

### Gate, on `b8f1669`

`gate.sh`, on the committed tree, which nothing touched meanwhile:

```text
ok   fmt 
ok   lint 
ok   docs 
ok   test 743 passed, 0 failed
ok   doc-codes 108 passed, 0 failed
ok   uom-f32 
ok   thumb 
ok   no-c 
ok   one-copy 
ok   bench-fmt 
ok   bench-lint 
ok   bench-test 122 passed, 0 failed
ok   build 
ok   bytes 
ok   same-bytes 
gate exit 0
```

`cargo deny --locked check`: `advisories ok, bans ok, licenses ok, sources ok`, exit 0.

## Leftovers

One commit, `f29156c`, on top of `60a0c93`.

- **M11:** the search starts with the lowest point just touching, with the reviewer's lines.
- **M12:** "leans to the right, or back".
- The poses of the x500 and the Aerosonde are the same as before, to 0.1 nm and 1e-9 degrees, at latitudes 0, 45 and -80.

**Test first:** `a_vehicle_with_its_weight_far_back_can_stand`, an x500 with its centre of mass 90 mm behind the middle of its
feet. It starts at 1.8 degrees, nose up, and one that is let go just above the grass comes to rest within 1 mm and 0.2 degrees
of that. The Aerosonde's test had the same check already, so both now share a helper; its limits are unchanged.

- RED: `0.06643892731517553 m, 0.21908833924680948 m`. The x500 wasn't refused, but accepted **lying on its back**, because its
  rotors are contact points too. So M11 could give a wrong state for our own vehicle's shape, not only an error.
- GREEN: 12 of 12 in `standing`.

**Not changed, for you to know:** an x500 that really can't stand on its feet is still accepted if its rotors catch it. With the
centre of mass 120 mm behind the middle, 5 mm before the rear feet, it starts on its rear feet and rotors, at 81 degrees. It
does rest like that, and its centre of mass is above the ground, so the check of I3 lets it through. A mistake in the feet of a
multirotor is then not an error. A mission could check the attitude at the start, or `on_ground` could refuse a lean above some
angle, but I have no number for that which I could justify.

**Checks,** all exit 0: `cargo fmt-check`, `cargo lint` (from an empty target folder), `cargo docs`, and
`cargo test -j 6 --release -p strapdown-physics` with 214 passed, 0 failed. The hashes of the flights without ground are the same
on `60a0c93`, on `f29156c` and before Task 1. As you said, I didn't run the whole gate. I didn't repeat the reviewer's 900 random
sets of feet.
