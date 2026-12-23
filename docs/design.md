# Design decisions

The [design document](https://github.com/jbrodovsky/strapdown-rs/blob/v2/docs/superpowers/specs/2026-12-21-strapdown-v2-design.md) has all decisions with their reasons.
These are the ones that you will notice:

| Decision | Why |
|---|---|
| **A rewrite, with no compatibility with v1** | v1 mixed navigation, simulation and research. A toolkit needed other boundaries |
| **Navigation in the frame of the Earth** | No special case at the poles, and simple equations for gravity and the turning Earth |
| **Units and frames in the types** | v1 mixed up degrees and radians more than once |
| **Heights from the ellipsoid, never from the flat plane** | The plane is 785 m off at 100 km |
| **One autopilot with slots for its parts**, not modules that pass messages | A swap changes one line, and a replay runs the very code that flew |
| **Messages only between the two computers** | That is the only place where they are needed |
| **`step` never returns an error** | An autopilot in the air can't stop to give settings. A fault goes to the status, and the failsafes act on it |
| **An alignment before the filter** | A filter at rest grows sure of a heading that nothing has measured |
| **Only GNSS can force its way through a gate** | It is the reference. A barometer that is wrong for a second must not outvote it |
| **A clock calls `step`, not the IMU** | Otherwise nobody notices that the IMU has fallen silent |
| **General mathematics in other crates** | Filters, controllers and guidance laws are of use without a vehicle |

## Not in v2

- Tightly coupled GNSS, map matching and gravity or magnetic navigation. v1 has a particle filter for the last two.
- Terrain from real elevation data.
- Drivers for hardware.
