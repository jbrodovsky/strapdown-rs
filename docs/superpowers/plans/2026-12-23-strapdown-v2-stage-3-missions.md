# strapdown v2 stage 3: missions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Both vehicles take off, go to a waypoint, loiter, return and land in simulation, from one mission file, with wind and a GNSS outage of 30 s on the way. This is v2.0.

**Architecture:** What exists flies legs and commands: `Autopilot::step`. On top of it comes a `Commander`, which decides what to fly: it owns the autopilot, the mission, the mode, arming and the failsafes. Each vehicle says in one file of its own how it takes off, loiters and lands. The simulator gets ground and a launcher, `strapdown` aligns itself at rest, and `strapdown-msgs` carries missions and status between Linux and the microcontroller.

**Tech Stack:** as in stage 2, plus `pathfinding` 4.17 (desktop only) and `postcard` with a checksum (`no_std`).

**Spec:** `docs/superpowers/specs/2026-12-21-strapdown-v2-design.md`: "Modes, arming and failsafes", "Microcontroller and Linux", "The demo", and the limits under "How we'll know it works".

## Global Constraints

Those of the [stage 2 plan](2026-12-22-strapdown-v2-stage-2-simulator-and-basic-control.md) and of the plans that it names stay in force. Above all: the code is easy to follow, one idea per file; no general algorithm is written here; every public number says its unit; `strapdown`, `strapdown-physics`, `strapdown-autopilot` and `strapdown-msgs` are `no_std`, allocate nothing, never panic and build for `thumbv7em-none-eabihf`; no C compiler; nothing is ported from GPL code. Added:

- **Arming, mode, failsafe and the mission's progress are pure functions of their inputs,** each in a file of its own and tested over all its states and requests.
- **A decision is made in one place.** The commander says what to do. A vehicle says how. Neither knows the other's rules.
- **Flight logic is tried on the true state first,** then on the estimated one, so that a failure says whether the logic or the navigation is wrong.
- **Linux never sends an actuator setting,** and nothing that Linux does or fails to do may endanger the vehicle.

## Order and branches

Tasks in one row touch different files and are built at the same time, each in a worktree of its own.

| Round | Tasks |
|---|---|
| 1 | 1, 2 |
| 2 | 3, 7 |
| 3 | 4, 5, 8 |
| 4 | 6 |
| 5 | 9 |
| 6 | 10 |

| Feature branch | Task | Issue | Delivers |
|---|---|---|---|
| `v2-ground` | 1 | #454 | Ground contact and a launcher |
| `v2-alignment` | 2 | #453 | Alignment at rest, standstill, health of the solution |
| `v2-missions` | 3 | #455 | Commander, arming, modes, missions |
| `v2-multirotor-mission` | 4 | #456 | The multirotor's take-off, loiter and landing |
| `v2-fixed-wing-mission` | 5 | #457 | The fixed-wing's |
| `v2-failsafes` | 6 | #458 | Failsafes, geofences among them |
| `v2-planning` | 7 | #459 | Geofences as shapes, and `strapdown plan` |
| `v2-messages` | 8 | #460 | `strapdown-msgs` |
| `v2-demo` | 9, 10 | #461 | The demo in one command, all 32 combinations, final check |

## What stage 2 found out

These change what the design says, and the tasks below build on them.

1. **A clock has to call the step, not the IMU.** The design lets a part fail for 100 ms before the motors go off. If the IMU data stop just after a corner, an x500 turned over within that time in all of 1,000 flights, because its motors stayed as they were. Since Task 3, the autopilot lets go of the torque while no data come. With that and a clock, none of 1,000 turned over after 100 ms, and none of 300 after 140 ms. Without a clock there are 80 ms (Task 6).
2. **A heading's stated deviation can't be trusted alone.** A magnetic disturbance of 5 uT in a hover turns the heading by 13 degrees within five minutes, while the filter states 2 (Tasks 2 and 6).
3. **After a hole in the IMU data, the GNSS gates also rejected good fixes.** Stage 2's last task has settled that up to about 100 ms. Above a stated tilt of 5 degrees, the filter has to start afresh (Task 6).
4. **The fixed-wing doesn't notice a dead motor,** and gets slower than its stall speed (Task 6, with the level glide).
5. **A UKF needs a heading that is known to about 40 degrees** (Task 2).
6. **An airspeed sensor that sticks at a believable value isn't noticed.** In a climb the aircraft got up to 354 m too low that way. What notices it is a watch on the height that was asked for (Task 6).
7. **A tight loiter is flown metres off its circle.** At twice the least radius, an Aerosonde was still up to 6 m off on the way in, and the design allows 5 (Task 5).
8. **The Aerosonde rests on one wing tip,** at 8.5 degrees of bank, and the tip touches first from 8.6 degrees on. "Wings within 10 degrees" is measured at the first contact (Task 5).

## Review Focus

1. A request at the wrong time: arming in the air, a mission uploaded in the middle of one, landing while already landing, taking off without a mission. Each is refused with a reason, and the flight goes on (Task 3).
2. A mission that ends anywhere but on the ground, has no items, has two take-offs or a loiter of zero seconds (Task 3).
3. A bounce or a gust that looks like a touchdown while the vehicle still flies, and a touchdown that nobody notices while the motors run on (Tasks 4 and 5).
4. Two failsafes at once, and one that ends: the geofence is crossed during a GNSS outage, or GNSS comes back in the middle of a descent (Task 6).
5. Linux goes silent in the middle of a mission upload, or sends half of one twice (Task 8).

---

### Task 1: Ground and launcher

Built ahead of this plan, since it depends on nothing in it. `FlightDynamics::on_ground`, `with_ground`, `on_launcher`, `launch`, `is_on_ground`, `take_touchdown`. Its brief is kept with the work notes.

### Task 2: Alignment, standstill and health

**Files:** create `crates/strapdown/src/{align,standstill,health}.rs`; modify `start.rs`; test in `crates/strapdown-physics/tests/alignment.rs`.

- **`Standstill`** says from the IMU alone whether a vehicle stands still: the spread and the mean of the specific force and of the rate over a window. The thresholds follow from the noise that the filter is told, not from a phone. v1's `attic/core/src/stationary.rs` has the four conditions and the reason for each.
- **`Alignment`** takes in sensor events while the vehicle stands still, and gives a `StartState` once it has enough: tilt from the mean specific force, the gyro's bias from the mean rate less the Earth's, heading from the magnetometer, position from the fixes, the barometer's bias from the fixes' height. Every deviation is honest: the tilt's is the accelerometer's bias over gravity, since the two can't be told apart at rest. Any movement starts it over.
- **Heading without a magnetometer:** the alignment says that it has none. A recording may then start with the heading of the first fix that moves fast enough, and a flight can't arm.
- **The filter starts when the vehicle arms,** not before. At rest, an INS without a magnetometer grows sure of a heading that nothing measures. So the alignment runs until then and hands over its newest result, and the commander makes the estimator from it (Task 3). This answers the second point of #453 without touching the filter.
- **`NavHealth`** says for position, velocity, tilt, heading and height whether each can be trusted, and if not, why: too uncertain, rejected too often, or not measured for too long. It is a part of its own that is fed the reports and the solution, so it works with any `Estimator`. It uses `estimate::health` where that fits. The heading counts as trusted only while the magnetometer or the motion confirms it (see finding 2 above).
- [ ] **Tests first:** both vehicles at rest on the ground, level and leaning, with sensor errors as in stage 2, 100 seeds: the start state's errors are inside its own deviations at the rate that the statistics allow; a start that is moved, bumped or turned starts over; the stated heading deviation doesn't shrink in ten minutes without a magnetometer; a disturbed magnetometer; a launcher at 15 degrees; near a magnetic pole.
- [ ] **Step 2b, recordings:** `strapdown replay` can align itself, as an option. The hashes of the existing replays stay the same without it. This comes last, once `strapdown fly` is merged, because both change the same files.
- [ ] Commits `"Tell when a vehicle stands still"`, `"Align the INS at rest"`, `"Say what in a solution can be trusted"`.

### Task 3: Commander, modes and missions

**Files:** create `crates/strapdown-autopilot/src/{commander,flight,arming,doubts,mode,route,manoeuvre,mission}.rs`.

**As built:** a request leads to a mode (`mode.rs`, one table), a mode to one manoeuvre after another (`route.rs`, one table), and the vehicle turns each manoeuvre into a leg, a command or actuator settings (`manoeuvre.rs`, one trait). Arming starts the mission, so there is no request to take off. A vehicle can say that it can't break off what it does, as in a flare, and then every request is refused.

- **`Mission`** is a list of at most 32 items, without allocation: `TakeOff { height }`, `Waypoint { north, east, height }`, `Loiter { duration, radius }`, `Return`, `Land`. It is checked once, when it is loaded, and the error names the item. Heights are above the start, as in the design's file.
- **`Mode`:** `TakeOff`, `Mission`, `Hold`, `Return`, `Land`, `Descend`. One function: from the present mode, a request and what the vehicle reports, to the next mode or a refusal with its reason. One table lists which of `NavHealth`'s quantities each mode needs; arming and Task 6 read it too.
- **Arming:** a function of health, mission, mode and standstill to yes, or to the list of all reasons why not.
- **`Commander`** turns the mode into what an `Autopilot` flies. Until the vehicle arms, it only feeds the alignment. Arming makes the estimator from the alignment's result, with a function that the commander was given, and the autopilot around it. Its `step(now, events, requests, report)` runs in the order that the design gives, and returns actuators and one status.
- **How a vehicle does it** is behind one trait that each vehicle implements in Tasks 4 and 5: for a mode and the present state, it returns an instruction (follow this leg at this speed, hold this command, or set the actuators) and whether the manoeuvre is done.
- **Return** climbs to a set height and flies the legs that were flown backwards.
- [ ] **Tests first:** every mode with every request and every state of health, as a table that a person can read; missions that can't be flown; a mission flown to its end by a stand-in vehicle that reports each manoeuvre as done.
- [ ] Commits `"Check and store a mission"`, `"Decide the mode from requests and health"`, `"Command an autopilot through a mission"`.

### Task 4: The multirotor's mission

**Files:** create `crates/strapdown-autopilot/src/multirotor/manoeuvres.rs`; test `tests/multirotor_mission.rs`.

- Take-off: motors to idle, then straight up. Loiter: hover. Land: down at a set speed, slower near the ground, whose height the range finder gives; touchdown is a low thrust without sinking for a set time. Then the motors stop and it disarms.
- [ ] **Tests first,** on the true state and then on the estimated one, with wind and gusts: the design's limits (3 m in the hover, 3 m from home, under 1 m/s down); a bounce isn't a landing; a touchdown is noticed within a second; a landing without a range finder.
- [ ] Commit `"Take off, loiter and land a multirotor"`.

### Task 5: The fixed-wing's mission

**Files:** create `crates/strapdown-autopilot/src/fixed_wing/{manoeuvres,landing}.rs`; test `tests/fixed_wing_mission.rs`.

- Take-off: on the launcher it waits with the motor off, starts the motor when it feels the launch, and climbs out with wings level. Loiter: an orbit. Land: a pattern of legs into the wind, a descent along a slope, a flare by the range finder with the motor off, touchdown on the belly.
- **The landing is built on the true state first,** by itself, because it is the riskiest part of the stage. If it can't meet the design's limits, stop and report with numbers.
- [ ] **Tests first:** the design's limits (5 m from the circle; 60 m along and 10 m across; under 1.5 m/s down; wings within 10 degrees at first contact); wind along, across and none; gusts; a launch that never comes; a range finder that fails on the way down.
- [ ] Commits `"Launch a fixed-wing and climb out"`, `"Land a fixed-wing on its belly"`.

### Task 6: Failsafes and geofences

**Files:** create `crates/strapdown-autopilot/src/failsafe.rs`; modify `flight.rs`, `commander.rs` and both `manoeuvres.rs`. The shapes of the fences come from Task 7.

- The design's table, as one pure function from problems to an action, with the order in which they win. The user's mode is kept and comes back when the problem ends, unless the vehicle is already coming down for good.
- **Missing IMU data** (finding 1): `Commander::step` is called by a clock, not only by data. Set the time after which the motors stop from the 140 ms that were measured, and correct the design's 100 ms. If the data come back earlier and the tilt is stated as uncertain by more than 5 degrees, decide whether the filter can start afresh in the air.
- **Height or airspeed that doesn't get where it should** (finding 6): a watch on how far off the vehicle is, and for how long.
- **Two decisions are open:** what a request does while a failsafe flies, and how the vehicle gets back to its line afterwards without leaving the checked lines.
- **`Descend`** needs no position: level, at a set sink rate; for the fixed-wing a level glide that keeps its airspeed with the motor off (finding 4).
- **Geofences:** crossing one makes the vehicle return.
- [ ] **Tests first:** every pair of problems; the design's four failsafe flights; GNSS that comes back in a descent; a fence that lies across the way home.
- [ ] Commits `"Decide what to do when something fails"`, `"Keep a vehicle inside its fences"`, `"Come down level without GNSS"`.

### Task 7: Route planning

**Files:** create `crates/strapdown-autopilot/src/geofence.rs`, `crates/strapdown-cli/src/plan.rs` and `plan/`; modify `main.rs`.

- **Part 1, built beside Task 3:** geofences as polygons, keep-in or keep-out, with at most 16 corners, and the planner itself. The planner and the failsafes use the same shapes, so both mean the same by "inside".
- **Part 2, after Task 3:** the mission file and the command.
- `strapdown plan route.toml -o mission.toml`: A* from `pathfinding` over a grid of made-up heights, around the fences grown by the vehicle's turn radius; smoothed into legs; checked against turn radius and climb angle. The mission file is the design's, and `fly` reads the same one.
- [ ] **Tests first:** a keep-out area in the way; hills; no route; a start inside a fence; a climb that is too steep. The reason is in the message. The route's distance from fences and ground is checked by a second, simpler program than the planner's.
- [ ] Commits `"Read and write mission files"`, `"Plan a route around fences and hills"`.

### Task 8: Messages

**Files:** create `crates/strapdown-msgs/`.

- Frames with a length, a checksum and a protocol version around `postcard`. To the vehicle: the items of a mission one by one with a count and a checksum over all, requests, a heartbeat, and position measurements for later map matching if a type that exists can carry them. From it: status, solution, answers. Its types are its own and convert to those of the other crates, so a change there can't silently change the link.
- A mission counts only once it is complete and checked. Until then the old one stays.
- [ ] **Tests first:** every message there and back; each bit of a frame flipped; frames cut, doubled and out of order; another version; a mission whose upload stops halfway; random bytes.
- [ ] Commit `"Send missions and status over a serial link"`.

### Task 9: The demo

**Files:** modify `crates/strapdown-cli/src/{config,fly,plot}.rs`; create `examples/demo/{multirotor,fixed-wing,mission}.toml`, `crates/strapdown-cli/tests/demo.rs`; both READMEs.

- `strapdown fly` takes a mission file in place of legs, and can withhold GNSS for a time. Every message between the two sides passes through its serial form.
- **One command after `git clone` makes a plot,** without a C compiler or a download.
- [ ] **Tests first:** the demo of each vehicle within all of the design's mission limits, the outage within the filter's own 3 sigma; all 32 combinations; the replay of `crates/strapdown-cli/tests/fixtures/test_data.csv` with the same estimator settings but for the noise; the same run from code and from config.
- [ ] The README shows the plot, says which crate does what, and how to swap a part.
- [ ] Commit `"Fly the demo mission with both vehicles"`.

### Task 10: Final check of v2.0

- [ ] Every line of the design's table "How we'll know it works" has a test that is named beside it, or a reason why not.
- [ ] The design says what was built. The interfaces that only one vehicle uses are gone.
- [ ] Size and stack of the whole autopilot on the board.
- [ ] A review of the whole of stage 3 by a fresh reviewer, and one round of fixes.
- [ ] Commit `"Settle what the check of stage 3 found"`.

## Not in this stage

Real boards, drivers and Copper; batteries; elevation data; map matching; late measurements, if `estimate` hasn't released [#112](https://github.com/jbrodovsky/estimate/issues/112) by then.
