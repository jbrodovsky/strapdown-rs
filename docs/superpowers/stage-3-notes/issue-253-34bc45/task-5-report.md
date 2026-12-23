# Task 5, first version: can the landing meet the design's limits?

**Yes, on the true state.** Written before anything is committed. The commander, the estimated state, the take-off and the loiter are still to come.

## Measured

Simulated Aerosonde, true state, no commander, range finder with 0.03 m of noise and 0.02 m of drifting bias. All at the first contact (`Simulator::take_touchdown`). "Whole pattern" starts 80 m above the place in any direction, "final leg only" at the top of the slope.

| Wind | Landings | Outside a limit | Down, m/s (median, worst) | Along, m | Across, m (worst) | Roll (worst) | Slowest before the flare |
|---|---|---|---|---|---|---|---|
| calm, 6.25 m/s along, across; no gusts | 9, whole pattern | 0 | 0.50, 0.52 | -12 to 1 | 1.1 | 0.8° | 24.9 m/s |
| calm + moderate gusts | 60, whole pattern | 0 | 0.71, 1.35 | -34 to 29 | 2.2 | 2.4° | 19.2 m/s |
| along + moderate gusts | 60, whole pattern | 0 | 0.74, 1.32 | -40 to 5 | 2.7 | 1.8° | 19.3 m/s |
| across + moderate gusts | 60, whole pattern | 0 | 0.65, 1.35 | -35 to 20 | 5.6 | 1.7° | 19.2 m/s |
| the same three, gusty | 300, final leg only | 0 | 0.65, 1.42 | -18 to 57 | 5.9 | 2.1° | 18.4 m/s |
| Limit of the design | | | 1.5 | ±60 | ±10 | 10° | 17.5 m/s |

The last gusty row was flown with an aim point 20 m farther along than the others, so it is 20 m longer.

A simplified model of the slope and the flare (2 dimensions, 1,500 landings per setting) says 0.2 % are harder than 1.5 m/s with these settings. So the limit is met, but gusts can still beat it once in some hundred landings.

The simulated gusts don't get weaker towards the ground: 1.5 m/s of vertical gusts right down to the grass, which is harsher than nature.

## What it took

The first settings failed in 6 to 8 of 20 gusty landings: up to 2.9 m/s down, and up to 287 m long. Three changes fixed that:

1. **26 m/s on the slope instead of 23.** Slower, the elevator has nothing left when a gust takes airspeed away. This is 1.5 times the stall speed, and a bit above cruise, so the brief's "low airspeed" isn't what this aircraft wants in gusts.
2. **The flare follows its sink rate closely** (gain 4, integral time 1 s). Its law: sink at 0.4 m/s plus the height over 1.3 s.
3. **The energy control answers a wrong climb rate at once** (gain 2), not only through the height. This is what ended the long landings. It changes normal flight too, so the tests of stage 2 have to pass with it. Not run yet.

## Not shown yet

- Anything on the estimated state.
- A landing direction that comes from the wind. In these runs the aircraft landed to the north each time, across the wind in the "across" rows.
- Range finder missing, stopping or wrong; holds; the take-off; the loiter.
