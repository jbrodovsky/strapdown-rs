# strapdown { .crate-title }

<div class="crate-hero" markdown>

![strapdown: Inertial navigation and autopilots in Rust. Written the way the math is written.](assets/brand/banner-light.svg#only-light)
![strapdown: Inertial navigation and autopilots in Rust. Written the way the math is written.](assets/brand/banner-dark.svg#only-dark)

[Get started](getting-started.md){ .md-button .md-button--primary }
[Navigation](navigation/index.md){ .md-button }
[Flight](flight/index.md){ .md-button }
[Source](https://github.com/jbrodovsky/strapdown-rs/tree/v2){ .md-button }

</div>

Inertial navigation and a standard autopilot in Rust, made of parts that you can swap.

An inertial navigation system adds up what its gyroscopes and accelerometers measure to know where it is, and
corrects itself with GNSS and other sensors. An autopilot steers a vehicle by that. strapdown has both, and a simulator
to try them in. The code that flies in the simulator is the code for the microcontroller: it is `no_std`, never
allocates and never panics.

!!! warning "Status: version 2, in development"
    This guide is for v2, which isn't on crates.io yet, and its interface can still change. It has flown in simulation
    only, never on a real vehicle. Version 1 (`strapdown-core`, `strapdown-sim` and `strapdown-geonav`) is another
    program, with a particle filter and map matching that v2 doesn't have.

## What it does

An inertial measurement unit (IMU) reports how much it has turned and how much its velocity has changed since the last
sample. From these, the state moves on in the frame of the Earth:

$$
\dot{r} = v, \qquad
\dot{v} = C f + g(r) - 2\,\omega_{ie} \times v, \qquad
\dot{C} = C\,[\omega]_\times - [\omega_{ie}]_\times C .
$$

Here $r$ and $v$ are the position and velocity, $C$ turns the axes of the body into those of the Earth, $f$ and $\omega$
are what the IMU measures, $g$ is gravity and $\omega_{ie}$ is the turning of the Earth. Small errors grow without
end, so a filter compares the result with every GNSS fix. For all of that, a program passes events in and reads the
solution:

```rust
while let Some(event) = sensors.next()? {
    ins.handle(&event, &mut |_report| {})?;
    let solution = ins.solution();
}
```

This is what a minute without GNSS does to it, and how far off it says that it may be:

![The error over the ground grows to 178 m through a minute without GNSS, close to the standard deviation that the filter states, and is gone with the next fix](figures/gnss_outage.svg)

An autopilot around this takes a vehicle through a whole mission. This multirotor takes off, flies to a waypoint,
stays there for a minute, comes back and lands. For 30 s on the way there it has no GNSS, which is the kink in its
line:

![Seen from above: a straight line there and back, with a kink of 32 m](figures/demo_multirotor.svg)

## Where to go

| | |
|---|---|
| [**Getting started**](getting-started.md) | fly the demo, then write a first program |
| [**Concepts**](concepts/parts.md) | how the parts fit together, frames and units, sensor events |
| [**Navigation**](navigation/index.md) | from IMU samples to a position that knows how good it is |
| [**Flight**](flight/index.md) | path following, a multirotor, a fixed-wing, missions and failsafes |
| [**The simulator**](simulator.md) | vehicles, sensors, wind and ground, and how it was checked |
| [**The command-line tool**](tool/index.md) | fly, plan and replay without writing code |
| [**Making it yours**](extending/parts.md) | parts of your own, and firmware |

## Principles

- **Parts that can be swapped.** No part knows which others it works with. Each is a trait that you can implement.
- **Frames and units in the types.** A position in the frame of the Earth can't be added to one in that of the body.
- **The code that flies is the code that is simulated.** Desktop programs are a layer on top, never the reverse.
- **It says how good it is.** Every solution has its uncertainty, and the tests compare that with the true error.
- **Limits are written down.** Where something doesn't work, or was only simulated, the documentation says so.

## Scope

strapdown has what depends on inertial navigation and on the kind of vehicle. General mathematics is in its three
sibling crates: filters in [estimate](https://jbrodovsky.github.io/estimate/), controllers in
[regulate](https://jbrodovsky.github.io/regulate/), and guidance laws in
[orientate](https://jbrodovsky.github.io/orientate/). Drivers for hardware aren't here.
