# Path following

## Theory

A path law answers one question: with the vehicle at a distance $e$ beside the path, which course brings it back? The
simplest one aims at a point on the path, a distance $\Delta$ ahead (line of sight):

$$
\chi = \chi_{\text{path}} - \arctan\frac{e}{\Delta} .
$$

Far away the vehicle flies straight at the path, and close by it turns in gently. If $\Delta$ is short, the vehicle gets there
sooner and may swing across.

The laws are from `orientate`, whose guide explains each one:

| Law | Good to know |
|---|---|
| [`LineOfSight`](https://jbrodovsky.github.io/orientate/guidance/los/) | aims a distance ahead |
| [`IntegralLineOfSight`](https://jbrodovsky.github.io/orientate/guidance/ilos/) | also removes a steady offset, over time |
| [`VectorField`](https://jbrodovsky.github.io/orientate/guidance/vector-field/) | gives a course for each place around the path |
| [`PurePursuit`](https://jbrodovsky.github.io/orientate/guidance/pure-pursuit/) | steers by its turn rate alone, and leaves a steady offset |

## In strapdown

A `PathFollower` holds one `Leg`, a line or an orbit:

```rust
let line = Leg::Line { from: start, to: corner };
let orbit = Leg::Orbit { center, radius, direction: Turn::Right, turns: Some(1.0) };
autopilot.follow(line, speed)?;
```

- A `PathPoint` is north and east on the plane, and a height above the ellipsoid.
- The path law steers seen from above. The follower adds the height along the leg, and how much way is left.
- `follow` refuses a leg that the vehicle can't fly, such as an orbit that is too tight for its speed, and says why.
  It doesn't know the wind. In a wind of a quarter of its airspeed, an aircraft needs 1.6 times the radius.

**The choice matters for an aircraft**, which gets to its leg by its course alone. A multirotor holds its leg with its
position control, and there it matters little.

## Example

The `autopilot` example on [the page before](index.md#example) follows both kinds of leg with `VectorField`. For a path law of your
own, see [Parts of your own](../extending/parts.md).

## Next

- [Multirotor](multirotor.md) and [Fixed-wing](fixed-wing.md): what each makes of a setpoint.
