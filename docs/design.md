# Design decisions

The [design document](https://github.com/jbrodovsky/strapdown-rs/blob/main/docs/superpowers/specs/2026-12-21-strapdown-v2-design.md) has all decisions with their reasons.
These are the ones that you will notice:

| Decision | Why |
|---|---|
| **A rewrite, with no compatibility with v1** | v1 mixed navigation, simulation and research. A toolkit needed other boundaries |
| **Navigation in the frame of the Earth** | No special case at the poles, and simple equations for gravity and the turning Earth |
| **Units and frames in the types** | v1 mixed up degrees and radians more than once |
| **Heights from the ellipsoid, never from the flat plane** | The plane is 785 m off at 100 km |
| **An alignment before the filter** | A filter at rest grows sure of a heading that nothing has measured |
| **Only a reference can force its way through a gate** | That is GNSS, or a position from the source that the caller trusts most. A barometer that is wrong for a second must not outvote it |
| **General mathematics in other crates** | Filters, controllers and guidance laws are of use without a vehicle |

## Not in strapdown

- An autopilot. One was part of it until December 2026, and is now a project of its own, Brant. The design document still
  describes it.
- Tightly coupled GNSS, map matching and gravity or magnetic navigation. v1 has a particle filter for the last two.
- Terrain from real elevation data.
- Drivers for hardware.
