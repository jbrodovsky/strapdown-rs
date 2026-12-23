# Stage 3, Task 5: the fixed-wing's mission

Issue #457. Branch `v2-fixed-wing-mission`, on `v2-missions`. All in `crates/strapdown-autopilot` (`no_std`, no allocation, no panic, f64, units in the types), in files that belong to the fixed-wing: `src/fixed_wing/{manoeuvres,landing}.rs`, `tests/fixed_wing_mission.rs`. The multirotor's mission is built at the same time by someone else: don't touch its files, and change shared ones only by lines that merge.

## Why

The commander (Task 3) says which manoeuvre is next. This task says how an aircraft does each one, and when it is done. Afterwards an Aerosonde flies the same mission file as the multirotor: launched from a rail, landed on its belly.

**The landing is the riskiest part of the whole stage.** Build it first, on the true state, as a law of its own that a test can fly without the commander. If it can't meet the design's limits, stop and report with numbers and pictures before you build on it.

## What to build

- **Take-off:** on the launcher it waits with the motor off and the surfaces centred. It feels the launch by itself: a forward push that lasts, not a bump. Then motor on, wings level, climb at a set airspeed, until a set height. Then it follows its first leg.
- **A leg, a change of height:** with what the autopilot has. **A loiter:** an orbit around the point, for the item's time. What counts as its beginning is the first moment on the circle.
- **Landing:** a pattern that ends in a straight, final leg into the wind towards the aim point; a descent along a slope at a low airspeed; a flare that begins at a height that the range finder gives, with the motor off and the wings level; touchdown on the belly.
- **The wind** decides the direction. Nobody estimates it yet. Find the simplest way that does the job, for instance from the ground speed and the airspeed around the loiter or the pattern, and say in the report what it can't do. An aircraft without an airspeed sensor or without a wind lands in the direction of its launch.
- **Touchdown** is noticed from what the vehicle knows: it doesn't sink, it slows down, for a set time. Then it is done.
- **Descend:** a level glide with the motor off that keeps its airspeed, without needing a position (Task 6 uses it).

Every number that decides something is a field of one settings struct with a unit in its type, and `aerosonde` has its values with a reason or a source.

## Tests first

On the true state, then on the estimated one (EKF, realistic sensors), at least 20 seeds each, in no wind, wind of 25 % of the airspeed along and across the launch, and moderate gusts:

1. The whole demo mission of the design, from disarmed on the launcher to disarmed on the ground, every item in order.
2. The design's limits: within 5 m of the circle for the whole loiter; touchdown within 60 m along and 10 m across the aim point, at less than 1.5 m/s down, with the wings within 10 degrees of level, all at the first contact (`Simulator::take_touchdown`).
3. The airspeed never falls to the stall speed before the flare.
4. A launch that never comes: it waits. A bump on the rail: it waits. A launch that is too slow: say what happens.
5. A range finder that is missing, that stops in the middle of the flare's beginning, or gives a wrong height: where and how hard it touches down.
6. Hold, go on, return and land asked for in the middle of the climb-out and of the landing.

If a limit of the design can't be met, stop and report with the numbers. Don't loosen it.

## Known facts

- The Aerosonde rests on one wing tip at 8.5 degrees of bank, and the tip touches first from 8.6 degrees on.
- Its stall speed is 17.5 m/s, the least airspeed that is commanded 19.25 m/s, the airspeed that both `min_airspeed` and stage 2's flights use for climbing turns a bit more. In moderate turbulence, a climbing turn at the least airspeed went down to 17.4 m/s.
- The heading falls behind the path by up to 5 degrees at 60 degrees of bank. A loiter near the least radius is flown 5 to 14 m off, so a loiter needs more room than `max_course_rate` alone says, or a correction for that lag. The check of a mission says so to the user.
- With wind from behind, the ground speed counts for the radius.
- Airspeed under 60 % of the stall speed counts as "no sensor": on the launcher that is normal, and no reason to break off.
- The commander decides from a state that is one IMU sample (4 ms) old.
- No law or number may come from the companion repositories of the fixed-wing textbook, from ArduPilot or Paparazzi. PX4 is BSD-3: name the file if you take something.

## Commits

"Land a fixed-wing on its belly", "Launch a fixed-wing and climb out", and the mission. The crate's README says in a few sentences how a landing goes.

## Added after Task 3 (its report, "What Tasks 4, 5 and 6 have to know", has all of it)

- Implement the trait `Manoeuvres` for the vehicle: `fly`, `check` and its `Memory`. `tests/commander/stand_in.rs` is a whole example. `fly` is called with every IMU sample, with the state of the step before, and not while there is no state.
- **Give the same leg each time**, and keep it in `Memory`. The commander starts it once. A leg that is worked out anew in every step never gets on.
- `Memory` is new at each beginning, also after a hold. `elapsed` goes on after a hold, less the time held.
- `setpoint` is `None` until the leg that was given has been worked out, and during a command.
- `Wait` ends when the navigation is trusted, whatever you report. `TakeOff` and `Line` can begin anywhere in the air, after a hold or when the vehicle turns back.
- `Loiter::center` is where the vehicle was at the request. `radius: None` means that you choose.
- `Land::place::height` is that of the start. `height_above_ground` comes from the range finder, corrected for the tilt, and is `None` after 0.3 s without a reading.
- `check` is asked in every step on the ground, for each manoeuvre of the mission and of the way back. Keep it quick. It refuses what the vehicle can't fly, with the limits that the vehicle already has (`max_climb_rate`, `max_course_rate` and so on).
- A vehicle's `Command` may get further forms, as an `enum`, where you use them.
- **The trait is being reviewed while you work.** If it is in your way, say so in the report and work around it in your own files. I'll tell you if it changes.
- The branch below you gets merged into yours later: better filling of gaps in the IMU data, last fixes of `strapdown fly`, and names in the interfaces of paths and vehicles that are the same as now. Keep your work in new files as far as you can.
- **A hold is possible until you report `OnTheGround`,** so also in the flare. Decide what the aircraft does then and how low it still works: full throttle and climb out is the usual answer. If below some height nothing safe is left, say so, with numbers: then the table of requests needs a "no" there, which I'll have changed.
- **A launch that comes during `Wait` isn't seen by your take-off.** Whoever launches waits for the stage `TakeOff` first. Say so where a user reads it.
- `Loiter::center` for a hold is the place where the aircraft is, so it is inside the circle at first. Find the simplest way onto the circle.
- A failed airspeed sensor neither hinders arming nor ends a take-off. It shows in `Armed::autopilot.airspeed`.
