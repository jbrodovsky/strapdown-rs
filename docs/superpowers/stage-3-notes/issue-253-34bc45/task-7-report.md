# Task 7, part 1: geofences and a route that can be flown

Branch `v2-planning`, from 2cbf3c8. Part 2 isn't begun.

## Status: DONE_WITH_CONCERNS

One decision is yours, see "Concerns", 1: `pathfinding` turns on `num-traits/std` in `strapdown-cli`, and that changes the
last bits of every simulated flight.

## What there is

- `strapdown-autopilot/src/geofence.rs`: `Geofence::keep_in(&[Place])` and `keep_out`, checked once. `allows(place)` and
  `distance_from_border(from, to)` are the two answers. For one place, give it twice. No allocation, no panic, `no_std`.
- `strapdown-cli/src/plan.rs`: `RouteRequest` and `plan_route`, which gives a `Vec<PathPoint>` or a `RouteError`.
  - `plan/ground.rs`: `GroundMap::with_hills`, 100 by 100 cells. Each cell has the height of the highest ground in it, so
    the map is never lower than the ground.
  - `plan/rule.rs`: `FlightRule`, the one rule.
  - `plan/search.rs`: the A* and what leaves out places. `plan/error.rs`: the reasons.
- `strapdown-cli/src/fly/abilities.rs`: `Abilities`, which asks the vehicle's own methods what it can do at one speed and
  height, with the wind from behind. No other file of `fly` had to become visible for it, and no limit is typed in.

## The rule

A leg can be flown if it stays `room` away from every fence, on the right side; if it is `clearance` above the highest
ground within `room`; if it isn't steeper than the vehicle can climb **and** descend with the wind from behind (because
Return flies the legs backwards); and if it is at least two swings long. `room` is the swing and the clearance. The swing is
`2 x turn radius + 1.5 s x ground speed`, with the wind from behind. Any corner is allowed, so the search needs no heading.

The start and the goal are checked as legs of no length, by the same function. A route of one leg has no corner, so only
there the length doesn't matter.

**Where the swing comes from.** Two radii is where a vehicle ends up that has to turn round. The 1.5 s is what it takes to
bank or tilt. I flew the legs in the simulator with the errors of its sensors, a steady wind of a quarter of the airspeed and
all four path laws:

| Flown | Worst distance from the legs | Swing by the formula |
|---|---|---|
| One corner of 30 to 179 degrees, Aerosonde at 22 m/s | 151 m, at 150 degrees | 178 m |
| Zigzags of random corners, 22, 25 and 30 m/s, legs of 1.5 and 2 swings | 157 m = 0.95 swings, at 30 m/s | 166 m |
| Zigzags, x500 at 3 m/s | 4.0 m = 0.59 swings | 6.8 m |
| Zigzags, x500 at 8 m/s | 11.7 m = 0.41 swings | 28.3 m |

On slopes, the aircraft was up to 5 m lower than its lowest leg nearby. The clearance has to cover this.

## How the search works

If the vehicle can fly straight to the goal, that is the route. Otherwise `pathfinding`'s A* goes over a grid that begins at
the start. A step leads in one of eight directions, is as long as the shortest leg or a little longer, and goes to the next
level up, the next one down or stays on its own. The levels are as far apart as the vehicle can climb in a step. From every
place it also tries to go straight to the goal. A metre up costs as much as a metre of way. Then every place is left out that
the vehicle can fly past by the same rule. If there is no way, it searches again above all hills (a way there means that the
climb is the problem), and then without each fence.

Different from the brief's proposal: the search has its own grid, with cells of at least 1/50 of the map, not 1/100. With
1/100 the x500 took 0.5 s of processor time on the large map, with 1/50 it takes 0.1 to 0.2 s.

## Tests

| Group of the brief | Where | Result |
|---|---|---|
| Geofence | `tests/geofence.rs` | 11 tests. 500 random polygons with 100 places each agree with a count of how often the border goes round the place, 200 distances with sampled points, 2000 random shapes with a second test for crossing sides |
| By hand, errors | `tests/plan/by_hand.rs`, `errors.rs` | 8 and 10 tests, nearly all with both vehicles |
| Second checker | `tests/plan/checker.rs`, `random.rs` | 200 random maps: 163 routes, all right at every metre; 27 with a forbidden start or goal; 10 without a way, and the flood fill agrees on each |
| Time | `random.rs` | 5 km by 5 km with a ridge and a U-shaped fence: x500 0.15 s, Aerosonde 0.11 s |
| Ground, abilities | in the modules | 4 and 2 tests |

The flood fill looks for a way that has half a step of the search more room on each side, which is 140 to 170 m. So it says
whether the search missed a wide way, not whether it missed a narrow one.

Beside the suite, I ran the same comparison on 3000 other maps: @@3000@@

**Flown**, with the errors of the sensors and a steady wind of 6.25 m/s, which is 25 % of the Aerosonde's airspeed. The
clearance was 20 m. These are the smallest distances of the true position:

| Flights | From a fence | Above the ground |
|---|---|---|
| Round the end of a wall, x500 at 10 m/s, 4 winds with 4 path laws | 65.7 m | 91.9 m |
| The same, Aerosonde at 25 m/s | 142.8 m | 66.3 m |
| 8 random maps, in the suite | 72.1 m (x500), 173.9 m (Aerosonde) | 30.4 m (x500), 40.7 m (Aerosonde) |
| 80 random maps, once by hand: 38 x500 | 61.6 m | 20.7 m |
| The same: 42 Aerosonde | 100.7 m | 20.5 m |

The tests want 18 m from a fence and 14 m above the ground.

## TDD

- Geofence, RED: `cargo test --release -p strapdown-autopilot --test geofence` failed with `error[E0432]: unresolved imports
  Geofence, GeofenceError, MOST_CORNERS, Place`, as the file was empty. GREEN: 11 passed.
- Planner: I wrote `tests/plan/` before the code, but didn't run it until the code was there, so there is no RED run for it.
  In its first run 3 of 21 tests failed: the time (1.47 s), the hill and the counts of the random maps. To see that the tests
  can fail, I put errors into a copy, below.
- Three expectations changed after I had seen the code run. Please look at them:
  - The hill: I had expected the route to stay at 100 m. It climbs 47 m over the foot of the hill, which is cheaper by the
    rule. The test now allows up to 60 m of climb, where the top needs 220 m.
  - The L: with the finer grid the route was within `2 sqrt(2) x room` of the shortest line. With the coarser one it isn't,
    and the test now has the 5 % that the other tests have. The x500's route is 3 % longer than a string that goes
    round the corner with the room that it needs.
  - The time: one of up to 20 runs has to take less than a second, because the machine had a load of 100 on 24 threads.
- **A mistake in my own test**, found by the flights: it flew routes from the wrong place if the start wasn't at the origin,
  so an aircraft went through a hill. The numbers here are from after that.

**Errors that I put into a copy**, one at a time: 14, and the tests without the flights found 12. They were a shorter delay,
shorter legs, a smaller radius, no growth of the ground, no half piece, the higher end of a piece and not the lower one, the
wrong side of a fence, only the climb and not the descent, no leaving out of places, a climb that costs nothing, no highest
level, and cells that are taken as points. The two that no test found change no route in them: leaving out places without
the shortest leg, and an A* that doesn't know that a climb takes a detour, which only makes it slower.

## Gate

`gate.sh` on the planner's code: exit 0 after 44 minutes on a busy machine.

| Step | | Step | |
|---|---|---|---|
| fmt, lint, docs | ok | bench-fmt, bench-lint | ok |
| test | 1112 passed, 0 failed | bench-test | 122 passed, 0 failed |
| doc-codes | 128 passed, 0 failed | build | ok |
| uom-f32, thumb, no-c, one-copy | ok | bytes, same-bytes | ok |

After it I changed three doc comments (what `north` and `east` of a `Place` are measured from, and the same in
`RouteRequest`), and then ran fmt, Clippy for both crates, the docs and all planner tests again. All passed.

`cargo deny --locked check`: exit 0. `cargo deny ... check licenses` for `benchmarks`: exit 0. It failed at first, because
`benchmarks/Cargo.lock` needed the new crate too. That file is in the commit.

## Files

`crates/strapdown-autopilot/`: `src/geofence.rs`, `src/lib.rs`, `tests/geofence.rs`, `Cargo.toml` (`rand_chacha` and
`rand_core` for the tests), `README.md`. `crates/strapdown-cli/`: `src/plan.rs`, `src/plan/{error,ground,rule,search}.rs`,
`src/fly/abilities.rs`, `src/fly.rs`, `src/lib.rs`, `tests/plan/`, `Cargo.toml`, `README.md`. `Cargo.toml`, `Cargo.lock`,
`benchmarks/Cargo.lock`.

**Picture:** `/tmp/claude-1000/s/702030468107/scratchpad/stage3-task-7-impl/route.svg`: the Aerosonde round the end of a wall.
It is the program's `track.svg`. The plot can't draw fences, so I put the two red shapes in with a script.

## Concerns

1. **`pathfinding` changes the bits of simulated flights.** It depends on `num-traits` with its default features, and that
   turns on `std` for all of `strapdown-cli`. `uom` and `rand_distr` then take `exp`, `sin` and others from the platform and
   not from `libm`. I built the program at 80a86ea with and without the crate: `flight.mcap` differs for both examples, and
   the plots and the printed summaries are the same. All 463 hashes of imports and replays are the same, so the gate doesn't
   show it. A flight still gives the same bytes each time on one machine, but another platform may now give others. The
   comment on `rand_chacha` in `Cargo.toml` warns of just this. I used the crate because the brief says so. The ways out are
   an A* of our own (about 40 lines with `BinaryHeap`, against "no general algorithm of our own"), or a change in
   `pathfinding` itself. Only `search.rs` and two lines of `ground.rs` would change.
2. **The rule is careful.** It keeps room for a turn right round at every corner. The Aerosonde at 25 m/s needs 186 m from a
   fence with a clearance of 20 m, also at the start and the goal, and legs of 333 m. The search misses a gap that is less
   than a cell wider than `2 x room`. That is 100 to 120 m on a map of 5 km.
3. **Climbs can zigzag.** If the vehicle has to make a detour to climb, all detours of the same length cost the same, and the
   search may take one with many corners. Each can be flown, but it isn't pretty. It shows at 29 m/s, where the Aerosonde
   hardly climbs.
4. The limits are those at the greatest height that a route could need, that is above the highest hill of the map, also if the
   route goes round it. A test shows that no vehicle can do more higher up.

## For part 2

- All heights are **above the ellipsoid**, as in every `PathPoint`. A mission's heights are above the start.
- `north` and `east` are from the origin of the local plane. `fly` starts at 0, 0, so its start has to be there.
- The climb limit comes through `SimulatedVehicle::climb_rates`, so your fix changes the planner by itself. I tried it in a copy
  of `v2-missions` at 2a4cfce: `lib.rs` and `Cargo.toml` of the autopilot need both sides kept, and in
  `tests/plan/checker.rs` `max_climb_rate()` needs its new argument, `speed`. Then all planner tests pass, without the flights,
  which I didn't run there.
- The route doesn't know the launcher's course. If the first leg goes another way, the aircraft turns right after the launch.
- A circle to loiter at the goal needs its own room. The rule covers only the swing.
- `strapdown_cli::plan::Obstacle` has the same name as the autopilot's `Obstacle` for arming.

## For Task 6

- `allows` is false on the border itself, for both kinds of fence, and for a place that isn't finite.
- `distance_from_border(place, place)` is never below zero, also on the wrong side. Ask `allows` for the side.
- `Place::from(PathPoint)` exists. There is none from `Vec3<Ltp, Position>`.
- A `Geofence` is `Copy` and has 272 bytes.
