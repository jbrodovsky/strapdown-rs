The simulator now has ground to stand on, land on and slide over, and a launcher that brings the fixed-wing to flying speed. It does #454 and builds on #PREVIOUS.

**What you can do with it**

- **Start at rest:** `FlightDynamics::on_ground` works out how a vehicle stands, so it doesn't drop or bounce first. A quadcopter stands on its feet. An Aerosonde leans on one wing by 8.5 degrees, because it has no landing gear.
- **Launch:** the fixed-wing waits on a rail until `launch()` is called, and leaves it at the speed you give.
- **Judge a landing:** `take_touchdown()` gives the last state before the first contact, so sink rate and bank are those of the landing and not of the bounce.

**How well it holds**

| Check | Result |
|---|---|
| Both vehicles stand for an hour in 5 m/s of wind | They don't move at all |
| Aerosonde slides in at 20 m/s | It stops after 42.14 m; friction, drag and lift together say 42.05 to 42.76 m |
| Speed at the end of the rail | Right within 1e-12 m/s |
| Landing with steps of 1 ms, against 0.1 ms | At most 3.5 mm apart in 600 landings, but for one quadcopter that was about to tip over |

**What it leaves out**

- The ground is flat, and has the friction of grass (0.45, from a measured sled).
- The Aerosonde's contact points are ours, since nobody publishes them. The docs say so.
- Whether a landing was too hard is for you to say: nothing breaks.

The plan for stage 3 is in this pull request too: [missions](docs/superpowers/plans/2026-12-23-strapdown-v2-stage-3-missions.md).

Results of replays and comparisons are unchanged, bit for bit.
