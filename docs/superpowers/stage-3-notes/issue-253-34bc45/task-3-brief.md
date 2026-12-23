# Stage 3, Task 3: commander, arming, modes and missions

Issue #455. Branch `v2-missions`. All in `crates/strapdown-autopilot`: `no_std`, no allocation, no panic, f64, units in the types.

## Why

`Autopilot::step` flies a leg or holds a command, for ever, with whatever estimator it was given. Nobody decides which leg comes next, when a vehicle may start, or when it is down. This task builds that, without knowing how either vehicle takes off or lands: Tasks 4 and 5 add that, and Task 6 the failsafes.

**The measure is whether a reader can follow it.** James finds PX4 "so convoluted and hard to reason about", and this is the part where autopilots usually get that way. So: every decision in one place, as a function whose whole behaviour fits in a table.

## The layers

```text
Request (arm, hold, continue, return, land, ...)
   │  mode.rs: the present mode and a request, to the next mode or a refusal
Mode (TakeOff, Mission, Hold, Return, Land, Descend)
   │  mission.rs: the mode and how far the mission is, to one manoeuvre
Manoeuvre (take off to a height, fly a line, loiter, change height, land, descend)
   │  the vehicle (Tasks 4 and 5): a manoeuvre and the present state, to an instruction, and "done" or not
Instruction (follow this leg, hold this command, set these actuators)
   │  Autopilot::step, as it is
Actuators
```

Each layer knows only the one below it. A mission's item and a mode that do the same (land, loiter and hold) lead to the same manoeuvre, so each is written once per vehicle.

## The parts

Names and shapes are proposals; the layers and rules are not.

### `mission.rs`

- `MissionItem`: `TakeOff { height }`, `Waypoint { north, east, height }`, `Loiter { duration, radius }`, `Return`, `Land`. Places from the start, heights above the start, as in the design's file.
- `Mission::new(&[MissionItem])`: at most 32 items, held in an array. It is checked once, here. An error names the item by its number and says what is wrong: empty; more than 32; doesn't begin with the only take-off; doesn't end with the only landing; anything but the landing after `Return`; a height that isn't above zero; a loiter without duration or radius; two places closer than a leg needs; numbers that aren't finite.
- What a certain vehicle can't fly (a radius under its smallest, a climb that is too steep) is the vehicle's to say, through the trait below, and is checked in the same moment for the user.
- Progress is one number, the present item. "Next" is a pure function.
- **Return** needs no storage of its own: change height first if it is below the set return height, then the places of the mission from the last one passed back to the start, each at least at the return height.

### `mode.rs`

- One function: `(mode, request) -> Result<Mode, Refusal>`, and one for what the vehicle reports as done (a take-off that is done holds, unless a mission is running; a return that is done lands; a landing that is done disarms).
- One table says which of `NavQuantity`s each mode needs. Arming and Task 6 read it too. `Descend` needs no position.
- A mission that is held goes on where it was.

### `arming.rs`

- One function from what is known to `Ok` or **all** reasons why not, each a sentence that a person can act on: what the alignment misses, no mission, a mission that this vehicle can't fly.
- Disarming in the air is refused. After a landing the vehicle disarms itself.

### `manoeuvre.rs`

- `Manoeuvre`, `Instruction`, and the trait that a vehicle implements beside `Vehicle`: from a manoeuvre, how long it has been going on, and the present situation (the `FlightState`, the range finder's height if there is one, the start's place), to an instruction and whether it is done. Also the check of a mission.
- `Autopilot` needs a third way to be told what to do: actuators set directly, for motors that are off or idle on the ground, while the estimator goes on. Keep it as small as `command` is.

### `commander.rs`

- **On the ground, disarmed:** feeds the sensor events to an `Alignment`. Actuators are off. There is no estimator and no autopilot yet, since at rest an INS grows sure of what nothing measures.
- **`request(Request) -> Result<(), Refusal>`** answers at once.
- **Arming** makes the estimator from the alignment's `StartState`, with a function that the commander was given, a `NavHealth` from its first solution, and the autopilot around it. The plane's origin is the start. The docs of `NavHealth` say that position and height are doubted for up to 3 s after that: a take-off waits for them, with the motors idle. If they don't come within a set time, it disarms and says which. `NavHealth` answers for this moment and flickers by nature (its docs have the numbers), so a doubt has to last for a set time before the commander acts on it. That time is written once and Task 6 uses it too.
- **Armed:** mode, manoeuvre, instruction, `Autopilot::step`, in the order that the design gives under "The standard autopilot".
- **After the landing** it disarms, and begins to align again.
- One `Status`: disarmed with the reasons why it can't arm yet, or armed with mode, item, manoeuvre, the autopilot's status and what `NavHealth` doubts. Everything that a person at a screen or a log wants to know is here, and nothing twice.
- Task 6 will override the mode while a problem lasts, and give it back after. Leave room for that by keeping what the user asked for apart from what is flown, but build nothing for it.
- Same inputs, same outputs, bit for bit. Time comes with the events.

## Tests first

1. **Modes:** every mode with every request, as one table in the test that a person can read. The same for "done".
2. **Missions:** each rule with its message; the design's demo mission is right; the order of items; `Return` from each item, also in the middle of a leg and before the first waypoint.
3. **Arming:** each reason alone, several at once, and none.
4. **A flight with a stand-in vehicle,** a few lines long, that reports each manoeuvre as done after a second: the demo mission from disarmed to disarmed, with every status in order. Hold and go on in the middle of each item. A second flight afterwards with the same commander.
5. **Requests at the wrong time:** arm in the air, arm twice, load a mission in the middle of one, land while landing, take off without a mission, go on without one held. Each is refused with its reason, and the flight goes on as if nothing had been asked.
6. **With the real parts,** x500 on the ground in the simulator, the true sensors and an EKF: align, arm, and wait with idle motors until `NavHealth` trusts all that a take-off needs. It doesn't move. (The take-off itself is Task 4's.)
7. The board builds, and the commander's size in memory and code is in the report.

## Commits

"Check and store a mission", "Decide the mode from requests", "Command an autopilot through a mission".

READMEs of the crate, and the design's section "Modes, arming and failsafes" where the build is clearer than the text. Not `AGENTS.md`.

## Added after stage 2's Task 14a (its report, section "Does it carry stage 3?", has the details)

- **Each vehicle's `Command` gets a second form**, as an `enum`: a descent has no position, and a fixed-wing needs "motor off" and "wings level" for the launcher, the flare and the glide. Add the forms that this task uses; Tasks 4 and 5 add theirs.
- **The commander decides before `Autopilot::step`**, from the state and the status of the step before (one IMU sample, 4 ms, old). The design says so now.
- The commander's manoeuvres need the `FlightState` that the autopilot worked out. Add it to `Output`.
- While there is no state, the actuators go to the last thrust without a torque. `allocate` needs a `FlightState`, so keep the last one.
- `Loiter { duration }` is an orbit with `turns: None` and a clock; `Loiter { turns }` is `Leg::Orbit`'s own.
- The airspeed's failure shows in `Status::airspeed` until a fixed-wing is fast enough on its launcher. That is no reason not to arm or to break off a take-off.
- The check whether a vehicle can fly a leg goes into the trait for manoeuvres, on top of the functions that `v2-fly` has on both vehicles.
- Nobody estimates the wind. Leave that for Task 5's landing, and don't build anything for it here.
From 14a's review, for Task 3: giving Autopilot::follow the same leg again starts it anew, so an orbit given every step never ends. The commander gives a leg once.
