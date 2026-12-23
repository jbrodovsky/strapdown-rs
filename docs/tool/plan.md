# Plan

```bash
cargo run --release -p strapdown-cli -- plan examples/route.toml -o target/mission.toml
```

```text
target/mission.toml: 3 waypoints, 3.93 km to the goal
```

`plan` finds a way to a goal and back, around forbidden areas and over or around hills, and writes a mission file. The
route file says where everything is, in metres from the start:

```toml
--8<-- "examples/route.toml"
```

## How it works

An A* search goes through a grid of the area, and the result is made straight where it can be. One rule says whether a leg can be
flown:

- it stays far enough from every fence and from the ground,
- it isn't too steep for the vehicle,
- it is long enough for the vehicle to settle on it.

A vehicle turns only when it has passed a corner, and swings out. So the distance from a fence is two radii of its turn, 1.5 s of
flight and the `clearance_m` that you ask for.

If there is no way, the error says what is in it.

## Fly it

Name the file in the config of a [flight](fly.md):

```toml
[mission]
file = "target/mission.toml"
```

The hills are only in the plan. The ground of the simulator is flat.
