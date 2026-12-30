# strapdown { .crate-title }

<div class="crate-hero" markdown>

![strapdown: Inertial navigation in Rust. Written the way the math is written.](assets/brand/banner-light.svg#only-light)
![strapdown: Inertial navigation in Rust. Written the way the math is written.](assets/brand/banner-dark.svg#only-dark)

[Get started](getting-started.md){ .md-button .md-button--primary }
[Navigation](navigation/index.md){ .md-button }
[The simulator](simulator.md){ .md-button }
[Source](https://github.com/jbrodovsky/strapdown-rs){ .md-button }

</div>

Inertial navigation in Rust, made of parts that you can swap, and a simulator to try it in.

An inertial navigation system adds up what its gyroscopes and accelerometers measure to know where it is, and
corrects itself with GNSS and other sensors. The code that runs in the simulator is the code for the microcontroller: it is
`no_std`, never allocates and never panics.

!!! warning "Status: not released yet"
    The crates aren't on crates.io yet, and their interface can still change. They have flown in simulation
    only, never on a real vehicle. Version 1 (`strapdown-core`, `strapdown-sim` and `strapdown-geonav`) is another
    program, with a particle filter and map matching that this one doesn't have. Its code and its book are in
    [`attic/`](https://github.com/jbrodovsky/strapdown-rs/tree/main/attic).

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

## Where to go

| | |
|---|---|
| [**Getting started**](getting-started.md) | write a first program |
| [**Concepts**](concepts/parts.md) | how the parts fit together, frames and units, sensor events |
| [**Navigation**](navigation/index.md) | from IMU samples to a position that knows how good it is |
| [**The simulator**](simulator.md) | vehicles, sensors, wind and ground, and how it was checked |
| [**The command-line tool**](tool/index.md) | replay recorded data without writing code |
| [**Making it yours**](extending/parts.md) | estimators of your own, and firmware |

## Principles

- **Parts that can be swapped.** No part knows which others it works with. Each is a trait that you can implement.
- **Frames and units in the types.** A position in the frame of the Earth can't be added to one in that of the body.
- **The code that flies is the code that is simulated.** Desktop programs are a layer on top, never the reverse.
- **It says how good it is.** Every solution has its uncertainty, and the tests compare that with the true error.
- **Limits are written down.** Where something doesn't work, or was only simulated, the documentation says so.

## Scope

strapdown has what depends on inertial navigation, and models of vehicles and sensors to test it with. Autopilots aren't here,
and neither are drivers for hardware. General mathematics is in three sibling crates: filters in [estimate](https://jbrodovsky.github.io/estimate/), controllers in
[regulate](https://jbrodovsky.github.io/regulate/), and guidance laws in
[orientate](https://jbrodovsky.github.io/orientate/).
