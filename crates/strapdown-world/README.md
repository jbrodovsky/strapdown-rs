# strapdown-world

Simulated rooms for ground robots: floor plans, people, a 2D lidar that sees them, motion capture and tags.

This crate is part of strapdown v2, which is in development on the `v2` branch of
[strapdown-rs](https://github.com/jbrodovsky/strapdown-rs). It has:

- `FloorPlan`, the walls of a building. It comes from a TOML file, or from a map that ROS tools saved (a PGM image with its
  YAML file). Three plans are included: an office, a long corridor with nothing to hold on to, and a ring;
- `Scene`, what is around a robot now. It says how far something is, and whether the robot's outline touches anything;
- `Person`, who walks through the room and around the robot, or straight on. A `Scenario` is a TOML file that says who does;
- `Lidar`, which turns while the robot moves, so its scans are smeared as real ones are. It has noise, missing returns, a
  smallest and a largest range, and a delay. The same seed gives the same scans;
- `MotionCapture` and `TagCamera`, which show the robot where it is while they see something. A flat tag is now and then taken
  the wrong way round, as a real one is.

Everything is seen from above: there is no height. The crate allocates and reads files, so it is for simulations on a
desktop computer and not for a microcontroller.

```rust
use strapdown::Micros;
use strapdown_physics::Seed;
use strapdown_world::{FloorPlan, Lidar, LidarConfig, Scene};

let scene = Scene::new(FloorPlan::office()?);
let mut lidar = Lidar::new(LidarConfig::small(), Seed::single(1))?;
let pose = scene.plan().start();
for step in 0..=20 {
    // Where the robot is by now. This one stands still.
    lidar.observe(Micros(step * 10_000), &pose, &scene)?;
    while let Some(scan) = lidar.next_scan() {
        let seen = scan.view().beams().filter(|beam| beam.range.is_some()).count();
        assert!(seen > 300);
    }
}
# Ok::<(), strapdown_world::WorldError>(())
```

[The guide](https://github.com/jbrodovsky/strapdown-rs/blob/v2/docs/rooms.md) has more, with figures.

## License

MIT or Apache-2.0, at your option.
