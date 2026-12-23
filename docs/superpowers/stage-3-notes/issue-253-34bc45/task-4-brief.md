# Stage 3, Task 4: the multirotor's mission

Issue #456. Branch `v2-multirotor-mission`, on `v2-missions`. All in `crates/strapdown-autopilot` (`no_std`, no allocation, no panic, f64, units in the types), in files that belong to the multirotor: `src/multirotor/manoeuvres.rs`, `tests/multirotor_mission.rs`. The fixed-wing's mission is built at the same time by someone else: don't touch its files, and change shared ones only by lines that merge.

## Why

The commander (Task 3) says which manoeuvre is next. This task says how a multirotor does each one, and when it is done. Afterwards an x500 flies a whole mission by itself: from standing on the ground, armed, to standing on the ground, disarmed.

## What to build

- **Take-off:** motors to idle until the commander says that position and height are trusted, then straight up over the place where it stood, at a set speed. Done at the height, when it has slowed down.
- **A leg, a loiter (hover), a change of height:** with what the autopilot has. A hover holds the point for the whole time.
- **Landing:** down at a set speed, slower near the ground. The range finder says how high it is. Without one, or if it fails on the way, it comes down slowly all the way from a height that is safe with the height error that the filter states.
- **Touchdown:** noticed from what the vehicle knows, never from the simulator: it asks to go down, its thrust is far below hover, and it doesn't sink, for a set time. Then the motors stop, and the landing is done.
- **Descend:** level, at a set sink rate, without needing a position. (Task 6 uses it. Build it here, because the landing's last part is nearly the same.)

Every number that decides something (speeds, heights, times, the share of thrust) is a field of one settings struct with a unit in its type, and `x500` has its values with a reason or a source.

## Tests first

On the true state, then on the estimated one (EKF, realistic sensors), each with the wind of the design (25 % of the *fixed-wing's* airspeed is 6.25 m/s) and moderate gusts, at least 20 seeds:

1. The whole demo mission of the design, from disarmed to disarmed, every item in order.
2. The design's limits: within 3 m of the point for the whole loiter; the landing within 3 m of the start, under 1 m/s down at the first contact (`Simulator::take_touchdown`: call it once after the take-off, or you get the hop at the start).
3. A bounce isn't a landing. A gust that lifts the unloaded vehicle isn't one either. The motors never stop above 0.3 m.
4. A touchdown is noticed within a second.
5. A landing without a range finder, and one whose range finder stops at 5 m, or gives a wrong height.
6. It doesn't move or tip over while the motors idle, in the design's wind and in gusts.
7. Hold, go on, return and land asked for in the middle of the take-off and of the landing.

If a limit of the design can't be met, stop and report with the numbers. Don't loosen it.

## Known facts

- The commander decides from a state that is one IMU sample (4 ms) old.
- Position and height are doubted by `NavHealth` for up to 3 s after arming. The commander waits, not you.
- An x500 climbs at most at its approach speed, 3 m/s, and tilts at most 45 degrees.
- The attitude controller's integrals must not wind up while the feet carry the vehicle: there is `hold_integrals`.
- The feet and the rotors are contact points in the simulator. A vehicle on its back is possible.

## Commit

"Take off, loiter and land a multirotor". The crate's README says in a few sentences how a landing goes.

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
- **A hold is possible until you report `OnTheGround`,** so also one metre above the ground in a landing: the multirotor then hovers there.
