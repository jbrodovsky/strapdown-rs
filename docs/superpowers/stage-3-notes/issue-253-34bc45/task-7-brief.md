# Stage 3, Task 7: route planning

Issue #459. Branch `v2-planning`. The planner runs on a desktop, in `crates/strapdown-cli`. The type for a geofence goes into `crates/strapdown-autopilot`, because the failsafes (Task 6) check it in flight: `no_std`, no allocation, no panic.

## Why

A mission says where to go, and somebody has to find a way there that a vehicle can fly: around forbidden areas, over or around hills, without a climb that is too steep or a corner that is too tight. `pathfinding` does the search (A*). What is left for us is to say which steps are allowed, and to turn the result into legs.

## The task has two parts

**Part 1, now.** The search as a library, with plain input and output. It uses nothing from Task 3, which builds the commander and the mission types at this moment on `v2-missions`.
**Part 2, after I have merged `v2-missions` into your branch.** The route file, the mission file and the command. Don't begin it before I say so; report after part 1.

## Part 1

### `crates/strapdown-autopilot/src/geofence.rs`

- A geofence is a polygon that a vehicle has to stay inside of or outside of. Corners as places north and east of the start, at most 16, held in an array. Checked once, in the constructor: at least three corners, finite, no two the same, no sides that cross.
- What Task 6 and the planner need: whether a place is allowed, and how far a straight leg stays from the border (for a place: a leg of no length). No heights: a fence reaches from the ground to the sky.
- Both read the same functions. There must not be a second "inside" anywhere but in a test that checks this one.

### `crates/strapdown-cli/src/plan/`

- `ground.rs`: heights of the ground on a grid. For 2.0 they are made up: a list of hills, each with a place, a height and a width, on flat ground at zero. The height between grid points must never come out lower than what the checks assume.
- `route.rs`: from a start, a goal, the ground, the fences and what the vehicle can do, to a list of places with heights, or to an error with its reason.

**One rule for a step.** One function says whether a straight leg between two places can be flown: far enough from every fence, high enough above the ground, not too steep. The search asks it for each step to a neighbour. The smoothing asks the same function whether a place in between can go. So whatever comes out has passed it.

A proposal for the search: the nodes are the grid's points at a few height levels, so that going over a hill, going around it and climbing in time are all one search. 100 by 100 points and 20 levels are nothing for a desktop. If something simpler does the same, take it and say why.

**What the vehicle can do** comes from the methods that both vehicles have (`max_climb_rate`, `max_descent_rate`, `max_course_rate`, `min_airspeed`, `max_airspeed`), at the speed that the route is flown at, and with the wind that is expected: with wind from behind, the ground speed is higher and turns are wider. Nothing of this is typed in twice.

**Corners.** `Autopilot` changes to the next leg when the vehicle passes the end of the last one, so it swings out behind a corner. Look at how it does that (`crates/strapdown-autopilot/src/path.rs`, `autopilot.rs`, and `crates/strapdown-cli/src/fly/legs.rs`). Keep the fences and the ground at a distance that covers this swing, and refuse or avoid legs that are too short to settle on before the next corner. Derive the distance from the turn radius, and check it against flights.

**Reasons.** Start or goal in a forbidden place, too low above the ground or outside the grid: say which one, by which fence. If there is no way, say what is in the way, as far as that can be said simply (for instance: there is one if the climb limit is left out).

**Repeatable:** the same input gives the same route, to the bit.

## Tests first

1. **Geofence:** inside, outside, near a corner, on a side; a shape like a U; corners in both orders; each error of the constructor. Checked against a second, plainer way (for instance the winding number, or many random places against triangles) with random polygons.
2. **Route, by hand:** nothing in the way (one leg); a forbidden area in the middle; a wall with a gap; a hill that is cheaper to go around, and a long ridge that has to be crossed; a goal high above a near start, which needs a detour to climb; a permitted area (keep-in) shaped like an L.
3. **Errors:** no route; start or goal inside a fence, below the clearance, outside the grid; a climb that is too steep everywhere. The reason is in the message.
4. **Checked by a second, simpler program than the planner's:** it walks along each route in steps of a metre and measures the distance to every fence and the ground from the hills themselves, not from the grid. Over a hundred random maps. A route that comes out must pass; where none comes out, a coarse flood fill says whether that is right, up to one grid step.
5. **Flown:** both vehicles fly a planned route in the simulator, with sensor errors and wind of 25 % of the aircraft's airspeed. The true position stays outside every forbidden area, and above the ground. Use what `strapdown fly` has, in code and not through a file.
6. **Time:** a map of 5 km by 5 km is planned within a second.

## Limits

- `pathfinding` 4.17 with an exact pin like the other crates, only in `strapdown-cli`. `cargo deny` must stay clean, and no C compiler comes in. No other new dependency without asking.
- No general algorithm of our own: A* is the crate's. If the crate or `orientate` already smooths or fillets paths, use that.
- Speed of the code matters little, being easy to follow matters most.
- Don't touch `commander`, `mission`, `mode`, `arming` or `manoeuvre` in `strapdown-autopilot`: they appear in Task 3 at this moment. In `lib.rs` add your lines only.

## Commits

"Say whether a place is inside a geofence", "Plan a route around fences and hills". (Part 2: "Read and write mission files", "Plan a mission from the command line".)
