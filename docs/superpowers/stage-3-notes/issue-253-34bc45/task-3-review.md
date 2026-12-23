**Verdict: Needs fixes.** The layers are right and can be followed, and no sequence of requests broke them. But the interface to
the vehicle has four gaps that Tasks 4, 5 and 6 would each run into. All are small, and cheapest now.

Lines are those of `5ab55ab`, in `crates/strapdown-autopilot/`. Everything below that says "tried" was run in a copy, with
throwaway tests that aren't in the repository.

### Spec Compliance

- ❌ Issues found: two of the interface's gaps are requirements of this brief. "A mission that is held goes on where it was" isn't
  true for a vehicle that counts time by itself (Important 2), and `Situation` leaves out what Tasks 4 and 5 are told to go by
  (Important 3).
- ✅ The rest is there: the layers, the tables, the checks of a mission, all reasons at once, the wait with idle motors, one
  status, `Output::state`, `set_actuators`, the lasting doubt written once.
- ✅ The five things that were built differently (report, "Where I built something simpler") are improvements. `Route::next` in
  place of a function for "done" is the best of them: what comes next is in one place.
- ⚠️ "Checked in the same moment for the user": `load` says `Ok` to a mission that this vehicle can't fly, and
  `Disarmed::ready` says so one step later (`commander.rs:186`). It is documented. Task 8 has to answer an upload, so it must know.
- ⚠️ Cannot verify from diff: the sizes on the board, the 398 flights behind `LASTING_DOUBT`, and how long `Manoeuvres::check`
  takes on a board. It is asked for up to about 60 manoeuvres in each step on the ground, 250 times a second, in f64 that a
  Cortex-M4 has to emulate.

### Strengths

- `mode::answer` and `Route::next` are one `match` each, and the tables in their docs say the same. I could check both in one
  reading. The test that compares the code with the table as text is the right one.
- The private `flight.rs` keeps "armed" apart from "disarmed", so nothing in a flight can be left over for the next one.
- The way back needs no memory of its own, and it is right from everywhere (below).

### What was tried

| What | How much | Result |
|---|---|---|
| Random requests, missions, late fixes and late or senseless ranges, on a vehicle that moves | 500 runs, 12 million steps, 10,113 flights | All rules held |
| The same with IMU data that get lost for up to 2 s, also from time zero and up to 1 s before the end of time | 400 runs, 6 million steps, 500 flights | All rules held |
| Return from a random moment, with holds and lost data on the way | 2,500 flights, 1,505 lines back, 352 climbs, 2,185 holds | Each line as worked out separately |
| Numbers and times at the ends of their ranges, NaN, events with absurd times, with overflow checks on | 400 runs, 1.6 million steps, 182 flights | No panic |

The rules: off whenever disarmed; armed only with an alignment and a mission; never disarmed in the air by a request; a second
commander that isn't asked what the first refuses says the same, bit for bit; what was held goes on with its manoeuvre and its time;
every flight ends on the ground; only `Climb`, the lines backwards and the landing at the start on the way back.

**The change to `Autopilot` is right,** for both vehicles and both attitude controllers. This is the median distance from the same
flight without the loss, with the IMU data lost from 20 ms after a corner on (18 seeds for the x500, 6 for the Aerosonde):

| Lost | Actuators stay, geometric / PID | No torque, geometric / PID |
|---|---|---|
| x500, 40 ms | 1.5 / 1.4 m | 0.82 / 0.78 m |
| x500, 100 ms | 50 / 51 m | 2.2 / 2.0 m |
| Aerosonde, 100 ms | 6.2 / 5.9 m | 1.1 / 0.94 m |
| Aerosonde, 1 s | 227 / 224 m | 23 / 24 m |

- **Integrals:** nothing jumps when the state comes back. I also gave each vehicle a steady torque of its own (0.1 N m of pitch for
  the x500, 1 N m of roll and pitch for the Aerosonde), which only the integral or a tilt holds against, and which is let go in the
  hole. On a straight line that costs 0.06 to 0.1 m more for 100 ms (x500), and 0.4 to 0.6 m more for 1 s (Aerosonde). It is
  nothing next to the gain in a corner.
- **For Task 6, when a clock calls `step`:** a sample that comes one tick late makes a step without a torque, too. With every
  second one late, an x500 got 0.44 m (geometric) or 0.19 m (PID) off in a corner, and 0.04 m before the change. With one in 25,
  there is no difference. So it is harmless, but the clock should tick just after the samples are due.

**The way back:** there always is one, it ends at the start, and it follows the lines of the mission, with both ends raised to
the return height. So the route planner can rely on the lines. Two things are not lines: the climb at the start of the way back, which
goes straight up from wherever the vehicle is (for an aircraft, in circles), and a hold. After a hold on the way back, the same line
goes on.

**A state that is missing** in the middle of a manoeuvre only pauses the questions to the vehicle. The time goes on, and the
manoeuvre ends once the state is back. Two flights one after the other share nothing but the mission.

### Issues

#### Critical (Must Fix)

None.

#### Important (Should Fix)

**1. A leg that can't be followed counts as flown** (`flight.rs:217`, `243-244`). If `Autopilot::follow` refuses a leg, `self.leg` is
set all the same, and the autopilot stays on the leg before. Its setpoint then goes into `Situation::setpoint`, with nothing left
of the way, though the docs promise `None` until the new leg has been worked out. A vehicle that looks at `remaining`, as
every one will, says "done" at once. Tried with a mission of three lines whose second and third were refused: both were skipped
after 2 steps each, the status showed the failure for one step, and the vehicle went on to land. On the ground, `check` should
catch such lines. But nothing checks the legs that a vehicle makes for itself in flight, and Task 5's landing pattern is made of
them: it would run through all its legs in as many steps, and begin the flare.
*Fix:* `.filter(|_| self.leg.is_some() && self.instruction.is_none())`. Tried, it works. A test should have it. The vehicle then
flies on along the old leg, past its end, for as long as nobody acts. Say so in `Armed::instruction`, and give that to Task 6.

**2. What a vehicle remembers is lost with a hold** (`manoeuvre.rs:123`, `flight.rs:160-181`). `elapsed` goes on after a hold, but
`Memory` is new. Task 5's loiter counts "from the first moment on the circle". Only `Memory` can hold that moment, so after a
hold the count begins again. Tried with an item of 60 s, held after 50 s on the circle: it circled for 111 s, and for 61 s without a
hold. The brief says that a held mission goes on where it was. In the same way, a take-off that goes on after a hold doesn't know
any more that it was launched, and has to guess it from its height.
*Fix:* keep `Memory` in `Held` and give it back in `go_on`. Tried, about 6 lines: 61 s in both cases, and only
`every_manoeuvre_begins_afresh` fails, which asserts the opposite. A landing pattern may have to start over after a hold, so the
vehicle should be told of one, for instance by `fn resume(&self, memory: &mut Self::Memory) {}` in the trait, which does nothing by
default.

**3. `Situation` lacks two things that the briefs of Tasks 4 and 5 go by** (`manoeuvre.rs:93`):
- **How uncertain the height is.** Task 4 lands without a range finder "from a height that is safe with the height error that the
  filter states". Neither `Situation` nor `FlightState` has a deviation.
- **The heading on the launcher.** Task 5: "without an airspeed sensor or without a wind", an aircraft "lands in the direction of its
  launch". `start` is a place without a heading, and `Memory` from the take-off is gone by then.

*Fix:* add both now. The commander knows them: the covariance of the solution, and the `StartState`. Tasks 4 and 5 are built at the same
time and would otherwise both change this struct.

**4. A vehicle can't say that it must not be interrupted** (`manoeuvre.rs:81`, `mode.rs:122-147`). This is the known question, and it is
wider than the flare:
- `Hold` in a flare gives a `Loiter` whose centre is where the aircraft is: 3 m above the ground, with the motor off, and at
  hardly more than its stall speed.
- `Return` does the same harm. In a landing at the start it isn't refused, but begins the landing anew (`route.rs:150-156`).
- Task 6 needs the answer as well: a doubt or a fence must not start a return in the flare.

If each vehicle solved this in `fly(Loiter)`, the table would say "Holds" and the vehicle would do something else.
*Fix:* one more `Progress`, such as `Committed`: in the air, and past the point where it can stop. It gets one more row in the table
of `mode.rs`, with "no" to everything, and a `Refusal` with its reason. The vehicle decides when, the table decides what follows, and
Task 6 reads the same. A multirotor never says it.

#### Minor (Nice to Have)

5. **A late reading of the range finder replaces a newer one** (`flight.rs:284-291`). It takes the last in the list, not the newest.
   Tried: with 2 m known, a reading of 9 m that was 200 ms old made it 9 m, and one that was 400 ms old made it `None`. No sensor
   here overtakes itself, so it is rare, but this is the height of the flare. `Autopilot::note_airspeed` does it right. Fix it
   the same way, along with number 1.
6. **Nobody looks at the navigation while an aircraft waits on its launcher** (`flight.rs:193-197`). `Wait` is over after 2 to 3 s, and
   the launch may come minutes later. Tried: GNSS was lost there for 3 minutes, all five quantities were doubted, and it stayed
   armed and ready to be launched. The design now says "or give up before the launch". Either give up in `TakeOff` too, for as long as the
   vehicle is on the ground and the doubt has lasted, or name it for Task 6.
7. **`is_on_the_ground` is old while there is no state** (`flight.rs:199-201`, by reading). If the IMU stops as a multirotor lifts off,
   it goes on up with its last thrust, still counts as on the ground, and may be disarmed there. Once Task 6 cuts the motors after less
   than 0.1 s, this hardly matters. Its brief should name it.
8. **The status doesn't say what is held** (`flight.rs:24`). "Hold, item 2" can be the way out or the way back, so nobody at a screen
   knows what `Continue` will do. The landing at the start also shows as item 1, and not as the mission's last (`route.rs:155`).
   `Stage::item`'s docs don't say so.
9. **Wrong health limits are found only when the vehicle is armed**, as a `Refusal::Fault`. `Commander::new` refuses the other settings.
10. **`disarm` makes up a gap in the IMU data** to start the alignment over, and drops the answer (`commander.rs:259-268`). A public
    `Alignment::start_over` would say what is meant.

**Where I had to read twice:**
- `Armed::instruction` and `Flight::instruction` are a *failure*, next to the type `Instruction` and the function `instruct`.
  `refused_leg` would say it.
- In `flight.rs`, the field `status` is the autopilot's, and the function `status()` gives an `Armed`.
- `commander.rs:211`: `(Decision::Disarm, _) | (_, None) => self.disarm()`. The second half can't happen, and reads as if a request
  without a flight disarmed something.
- `route.rs:83`: `begin` takes `TakeOff` and `Mission` too, though nobody calls it with them. `begin`, `begin_item` and `fly_back`
  call each other in a ring, and that arm is one of the reasons why it takes a second look.
- `flight.rs:193-211`: what `Wait` means is spread over three lines of `decide`, and the vehicle's own answer is thrown away there. One
  sentence above it would do.

### Is the trait enough?

- **Task 4:** yes, with 2 and 3. The touchdown needs the vehicle's own thrust. `fly` gets `&self`, and that is the vehicle that the
  autopilot flies (`flight.rs:223`), so it can go by what its `attitude_and_thrust` has kept. The docs of `fly` should say so, because
  `check` is asked of another copy.
- **Task 5:** yes, with 1 to 4. The launch can be felt from the change of the velocity, so no acceleration is missing. What a
  loiter learns about the wind has no place in `Memory` and must live in the vehicle, or the pattern has to find it by itself.
  A `Climb` can be a few millimetres long: when a return is asked for at the return height, the noise decides.
- **Task 6:** there is a place for the override, and nothing has to be turned over. I wrote it: a second `Held` beside `held`, with
  "begin" and "give back", in about 15 lines of `flight.rs` that compile. No vehicle sees it. `begin_mode` can't be used for it, since
  that forgets what is held. Two decisions are left: what a request does during an override, since `request` goes by the mode that is
  flown, and how a vehicle gets back to its line when a return ends far from it. "Go on" would fly straight across, off the lines that
  the planner has checked.

### Assessment

**Task quality:** Needs fixes

**Reasoning:** The decisions are right, in one place each, and can be followed. Four gaps between commander and vehicle should be closed
before two people build on them at the same time: each is a few lines now.

Checks that I ran are in `/tmp/claude-1000/s/702030468107/scratchpad/stage3-task-3-review/tests/`: `fuzz.rs` and `skeletons.rs` go into
`tests/commander/`, `review_gap.rs` into `tests/closed_loop/`, and `flight-trial.patch` has the fixes of 1 and 2 and the override.
They need the lints turned off, and `review_gap.rs` a public switch `KEEP_TORQUE` in `autopilot.rs` that makes `stop_turning` return
at once. I
didn't run the suite or the gate again. With the patch, the tests of the commander pass but for the one named above.
