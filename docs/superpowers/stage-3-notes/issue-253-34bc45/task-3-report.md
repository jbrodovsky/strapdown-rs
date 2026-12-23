# Stage 3, Task 3: commander, arming, modes and missions

Worktree and branch `v2-missions`, on `2cbf3c8`:

- `60a7ba3` Check and store a mission
- `c88db1c` Decide the mode from requests
- `989aaff` Find the next manoeuvre of a flight
- `02d4ad9` Merge v2-alignment into v2-missions (f62959f, as asked; no conflicts)
- `f098235` Set actuators directly, and stop turning without a state
- `bedecd9` Command an autopilot through a mission
- the last one, "Point to the module for a lost IMU sample", changes one line of a doc comment

`c88db1c` and `989aaff` alone have dead-code warnings (`answer`, `Route::check`), because the commander that uses them comes
last. The branch as a whole is clean.

## What is there now

A `Commander` takes a vehicle through whole flights, from disarmed to disarmed. The layers are those of the brief, one file
each, and none of the new ones is longer than 355 lines with its tests:

| File | What it decides | Lines |
|---|---|---|
| `mission.rs` | whether a mission is right | 345 |
| `mode.rs` | what a request does: one `match`, which is the table below | 298 |
| `route.rs` | which manoeuvre comes after which: one `match` | 355 |
| `manoeuvre.rs` | nothing: the interface to the vehicle | 144 |
| `arming.rs` | all that keeps a vehicle from being armed | 100 |
| `doubts.rs` | what isn't trusted, and since when | 124 |
| `flight.rs` (private) | an armed vehicle: calls the layers in order | 333 |
| `commander.rs` | disarmed or armed, and what a program calls | 286 |

### Where I built something simpler than the brief, or something else

1. **`mode.rs` has no function for "done".** What comes after a manoeuvre follows from the present stage alone, so
   `Route::next(stage)` is the only place for it. `None` ends the flight.
2. **"A take-off that is done holds, unless a mission is running" has no case.** Arming needs a mission and starts it, so one
   is always running.
3. **The answers depend on three things only:** disarmed, on the ground, or in the air in a mode. The vehicle says whether it is
   on the ground (`Progress::OnTheGround`).
4. **No vehicle's `Command` got a second form.** Idle and off go through `Instruction::Actuators`, so this task uses none. Tasks
   4 and 5 add theirs where they use them.
5. **`route.rs` is a file of its own**, not a part of `mission.rs`. The mission is what the user wrote, and the route is what
   follows from it at a certain start.
6. **The torque goes to zero at the first step without a state**, not after some time. That was measured (below).

Nothing was needed from `align`, `health`, `fixed_wing/` or `fly`. In `path.rs` there are three small `pub(crate)` functions of
`PathPoint`: `start`, `of` and `is_beside` (which `Leg::check` now uses too). `Vehicle` is as it was.

## The tables

**What a request does** (`mode::answer`, and the test compares it with this table as text):

| | Arm | Disarm | Hold | Continue | Return | Land |
|---|---|---|---|---|---|---|
| Disarmed | **Arms**, if it is ready | no | no | no | no | no |
| Armed, still or again on the ground | no | **Disarms** | no | no | no | no |
| In the air: `TakeOff`, `Mission` | no | no | **Holds** | no | **Returns** | **Lands** |
| In the air: `Hold` | no | no | no | **Goes on** | **Returns** | **Lands** |
| In the air: `Return` | no | no | **Holds** | no | no | **Lands** |
| In the air: `Land` | no | no | **Holds** | no | **Returns** | no |
| In the air: `Descend` | no | no | no | no | no | no |

**What a mode needs** (`Mode::needs`): all five `NavQuantity`s, but `Descend` only `Height` and `Tilt`.

**What comes after what** (`Route::next`), for a mission to one waypoint, with a loiter, a return and a landing:

| Mode | Item | Manoeuvre |
|---|---|---|
| `TakeOff` | 1 | `Wait` |
| `TakeOff` | 1 | `TakeOff` to the place above the start |
| `Mission` | 2 | `Line` from there to the waypoint |
| `Mission` | 3 | `Loiter` at the waypoint |
| `Return` | 3 | `Climb`, only if it is below the return height |
| `Return` | 2 | `Line` from the waypoint to the place above the start |
| `Land` | 1 | `Land` at the start |

The way back flies each line that led to a passed waypoint from its end to its start, with both ends at the return height at
least. In the middle of a line, that is the present line backwards. Before the first waypoint, a return lands at once.

## Public items

**`mission`**: `MissionItem` is one part of a mission, from the start. `Mission` is up to 32 of them, checked once by
`Mission::new`; `items()` gives them back. `MissionError` says which item is wrong and why ("item 3: a mission ends with a
landing"). `MOST_ITEMS` is the 32.

**`mode`**: `Mode` is what an armed vehicle does, and `needs()` what it has to know for that. `Request` is what it can be asked.
`Refusal` is why it doesn't.

**`route`**: `Stage` is how far a flight is: mode, item and manoeuvre.

**`manoeuvre`**: `Manoeuvre` is one part of a flight, the same for all vehicles. `Manoeuvres` is what a vehicle implements beside
`Vehicle`: `fly`, `check` and its `Memory`. `Situation` is all that it can go by. `Instruction` is what it tells the autopilot:
a leg, a command or actuators. `Progress` is how far it has got: on the ground, in the air or done.

**`arming`**: `Obstacle` is one thing that keeps a vehicle from being armed. `NotReady` is all of them.

**`doubts`**: `Doubted` is a quantity that isn't trusted, why, and since when. `Doubts` is all of them at one moment (`iter`,
`concern(quantities)`). `LASTING_DOUBT` is how long a doubt has to last before anyone acts on it, 5 s.

**`commander`**: `Commander` has `new`, `load(mission)`, `request(request)`, `step(now, events, report)` and `estimator()`.
`CommanderConfig` has its four settings: the actuators when off, the samples per command, the health limits and the return
height. `CommanderOutput` is the actuators and the status. `CommanderStatus` is `Disarmed(Disarmed)` or `Armed(Armed)`.
`Disarmed` says whether it is ready or why not, which event was refused, and what it gave up its last take-off for. `Armed` has
the stage, whether it is on the ground, the state, the doubts, a leg that couldn't be followed, and the autopilot's status.

**`autopilot`** (changed): `Output::state` is the `FlightState` that the step worked out. `Autopilot::set_actuators` sets the
actuators directly, until the next `follow` or `command`.

## Measurements

All in simulation, with throwaway tests that aren't in the repository.

**Without a state, the thrust goes on without a torque.** x500 at 250 Hz, distance from the same flight without the loss in the
next 10 s, IMU data lost from 20 or 60 ms after a 90 degree corner on. Each cell is the worse of the two:

| Lost | Actuators stay as they are: median / worst / turned over, of 100 | No torque at once: median / worst / turned over, of 300 |
|---|---|---|
| 12 ms | 0.45 / 0.94 m / none | 0.30 / 0.95 m / none |
| 40 ms | 1.6 / 5.9 m / none | 1.7 / 7.7 m / none |
| 60 ms | 6.6 / 15 m / none | 5.2 / 15 m / none |
| 80 ms | 12 / 222 m / 1 | 9.0 / 39 m / none |
| 100 ms | 48 / 324 m / 100 | 11 / 167 m / 5 |

- **The gain is large at 80 ms and more, and near nothing below.** At 60 ms after the corner, 100 ms turned over 2 of 100 before
  and 5 of 300 now, which is the same. All of the gain is at 20 ms after it.
- With 140 ms (100 flights), 7 turned over. So the brief's rule helps, but doesn't replace Task 6's motor cut.
- Waiting 14 ms before the torque goes was clearly worse from 20 ms after the corner on (100 ms lost: a median of 8.8 m against
  2.1 m), and about the same from 60 ms after it. So there is no waiting time.
- On a straight line, nothing changes. With every second sample lost for 50 s, the RMS distance from the leg is 0.37 m against
  0.35 m (medians of 48).
- An Aerosonde gains more: a second lost just after a corner costs 18 m at most instead of 193 m, in 6 flights each.

**`LASTING_DOUBT` = 5 s.** 398 simulated x500s that were armed as soon as they were ready: all trusted 2.01 s later, which is the
third fix. Armed between two fixes, it is 3 s at most. So two more fixes can be lost before it gives up. In 2 minutes at rest
each, there were 2 false doubts, both 1.0 s long.

**2 of 400 were never ready.** Both said for a minute that the magnetic field is disturbed: it was off by 3.1 uT along the ground
in one, and by 2.0 uT along the ground and 2.6 uT vertically in the other. The simulated bias is drawn with 1 uT (1 sigma) per
axis, so these are rare large draws, and the alignment refuses them on purpose. Whoever flies many seeds has to expect it.

**Size** on the board (thumbv7em, `opt-level = "s"`, fat LTO, with an EKF of 19 states in f64 and a vehicle around `Multirotor`):

| | Memory | Code and constants |
|---|---|---|
| `Autopilot` alone | 8.6 kB | 122 kB |
| `Commander` | 19.4 kB | 153 kB |

- The memory is the autopilot (8.6), the alignment (5.9), the mission twice (2 × 1.0: the loaded one and the flown one) and 2.9 kB
  for the parts that each flight begins with, the health and the last status.
- The code that is added includes `Alignment` and `NavHealth`, which nothing else had used there.
- `request` has a stack frame of 23 kB, and the making of the estimator 15 kB below it. One EKF update has a frame of 28 kB, so
  a board that can fly can probably also arm. I didn't measure the deepest stack.
- The alignment lies idle in flight. An `enum` of alignment or flight would save 5.9 kB, but moves both around at each arming. I
  kept the simple shape.

## Tests

Tests came first for the mission, the mode and the route:

- RED: `cargo test -p strapdown-autopilot --release --lib` failed with ``error[E0432]: unresolved imports `super::MOST_ITEMS`,
  `super::Mission`, `super::MissionItem` ``, then the same for `super::{Activity, Decision, Mode, Refusal, Request, answer}` and
  for `super::{Route, Stage}`.
- GREEN: the same command, now 138 passed.
- **Not test-first:** the commander's 16 tests were written along with it, and `on_the_ground.rs` after it. The first run of
  `on_the_ground.rs` found no fault in the commander. To make up for that I broke the code in 18 places, one at a time, on the final
  code. A test found each one. An earlier round of 16 had shown an early return in `Autopilot::control` that did nothing, and
  I removed it.

Of the brief's list:

1. Modes: `mode.rs`, the whole table. "Done": `route.rs`.
2. Missions: `mission.rs` and `route.rs`.
3. Arming: `tests/commander/arming.rs`.
4. A flight with a stand-in: `tests/commander/flights.rs`, with a second flight, and a hold in each manoeuvre in the air.
5. Requests at the wrong time: `tests/commander/requests.rs`. Two commanders get the same events, one is also asked for what it
   has to refuse, and every output is equal.
6. Real parts: `tests/closed_loop/on_the_ground.rs`, 4 seeds. It could take off 2.0 to 2.7 s after it was armed, and moved by 0.22 mm
   (limit 1 mm).
7. Board: builds in the gate, sizes above.

## The gate

`gate.sh` on `bedecd9`: exit 0.

| Step | Result |
|---|---|
| fmt, lint, docs | ok |
| test (workspace, release) | 1111 passed, 0 failed |
| doc-codes | 128 passed, 0 failed |
| uom-f32, thumb, no-c, one-copy | ok |
| bench-fmt, bench-lint | ok |
| bench-test | 122 passed, 0 failed |
| build, bytes, same-bytes | ok |

`cargo deny --locked check`: exit 0 (advisories, bans, licenses and sources ok).

After the last commit, which changes one doc comment, I ran only `cargo fmt-check`, `cargo lint`, `cargo docs`, the tests of
`strapdown-autopilot` and the board build again: all exit 0.

## Files changed

- New in `crates/strapdown-autopilot`: `src/{arming,commander,doubts,flight,manoeuvre,mission,mode,route,testing}.rs`,
  `tests/commander/`, `tests/closed_loop/on_the_ground.rs`.
- Changed there: `src/{autopilot,lib,path}.rs`, `tests/closed_loop/{main,sensing}.rs` (`ins_config` is a function of its own now),
  `README.md`.
- Elsewhere: `README.md`, `clippy.toml`, and the design's section "Modes, arming and failsafes".

## What Tasks 4, 5 and 6 have to know

**Tasks 4 and 5: implement `Manoeuvres` for the vehicle.** `tests/commander/stand_in.rs` is a whole example, and is in the docs of
the trait.

- **`fly` is called with every IMU sample**, with the state of the step before. It isn't called while there is no state.
- **Give the same leg each time.** The commander starts it once: when it differs from the last one, or when a manoeuvre begins. A leg
  worked out anew from the present state differs each time and never gets on. Keep it in `Memory`.
- **`Memory` is new at each beginning, also after a hold.** `elapsed` goes on after a hold, less the time held.
- **`setpoint` is `None`** until the leg that was given has been worked out, and during a command.
- **`Wait` ends when the navigation is trusted**, whatever the vehicle reports. `Progress` isn't used there.
- **`TakeOff` can begin in the air**, after a hold. So the vehicle must not wait for a launch or idle its motors then.
- **`Line` can begin anywhere**, after a hold or when it turns back.
- **`Loiter::center` is where the vehicle was at the request**, however fast it flew. `radius: None` means that the vehicle chooses.
  An orbit with `turns: None`, and `elapsed` against `duration`, does a timed loiter.
- **`Land::place::height` is the height of the start.** Anywhere else it is a guess. `height_above_ground` comes from the range
  finder, corrected for the tilt, and is `None` after 0.3 s without a reading.
- **A hold is possible until the vehicle says `OnTheGround`**, so also in a flare. For Task 5 to decide: a fixed-wing has to be able
  to climb out of that, or the table needs a "no".
- **`check` is asked in every step on the ground**, for each manoeuvre of the mission and of the way back, so keep it quick. It
  has to refuse too tight circles and too steep lines. Only the first fault is named.
- **A launch that comes during `Wait` isn't seen by the vehicle's take-off.** Whoever launches must first see that the stage is
  `TakeOff` and not `Wait`.
- A failed airspeed sensor neither hinders arming nor ends a take-off. It shows in `Armed::autopilot.airspeed`.

**Task 6:**

- `Flight::stage` and `held` are what the user asked for. An override can stand beside them. Nothing is built for it.
- `Mode::needs`, `Doubts::concern`, `Doubted::since` and `LASTING_DOUBT` are there to be read. "Good enough to carry on" needs a
  second `NavHealth` with looser limits.
- `begin_mode` already begins `Descend`. No request leads there.
- **The torque cut needs a clock.** If the IMU's samples are what calls `step`, nothing happens while they are missing. The time after
  which the motors stop is still to be set, and `Status::without_imu_data` only says it when the data are back.

## Concerns

- Taking off, flying and landing for real is untested until Tasks 4 and 5. So far, only the stand-in has flown a mission.
- `large-error-threshold = 256` is new in `clippy.toml`: a `Refusal` can carry all reasons, which take 216 bytes.
- After a landing, the vehicle has to stand for more than 10 s before it can be armed again, as at the first time.
