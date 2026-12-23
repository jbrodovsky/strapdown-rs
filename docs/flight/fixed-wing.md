# Fixed-wing

A fixed-wing gets everything from its airspeed. The wing carries it, and the surfaces turn it, only as long as it is fast
enough. So the airspeed comes before everything else.

## Theory

### Course to bank

An aircraft turns by leaning its lift to the side. With the bank $\phi$ and the speed $V_g$ over the ground, the course
turns at

$$
\dot\chi = \frac{g \tan\phi \, \cos(\chi - \psi)}{V_g} ,
$$

where $\chi - \psi$ is the angle between the course and the nose, which isn't zero in wind. So a turn needs room: in still air
the radius is at least $V^2 / (g \tan\phi)$.

### Height and airspeed to pitch and thrust

What the propeller pulls beyond the drag makes an aircraft climb, or fly faster, or some of both. As a power over the
weight:

$$
\frac{(T - D)\,V}{W} = \dot h + \frac{V \dot V}{g} .
$$

So the thrust sets the sum, and the pitch only shares it out. This is total energy control (TECS). If the motor
doesn't have enough for both, the airspeed gets it first, and the climb what is left.

## In strapdown

`FixedWing` is the `Vehicle`. Its command is a `CourseSpeedHeight`. The torque goes to the ailerons, the elevator and
the rudder, whose effect grows with the dynamic pressure.

**It flies without its airspeed sensor.** If there is no reading, or one that no flight can have, it counts as flying at its cruise
airspeed, banks by at most 30° and goes on. `Status::airspeed` says so.

### Landing

A circle beside the place takes it down, then a straight slope against the wind. Just above the ground it switches the
motor off and flares: the lower it is, the slower it sinks,

$$
\text{sink rate} = \text{touchdown sink rate} + \frac{\text{height above the ground}}{\text{flare time}} .
$$

It knows the wind from its airspeed and its speed over the ground.

## Example

```bash
cargo run --release -p strapdown-cli -- fly examples/demo/fixed-wing.toml
```

The Aerosonde, with a wingspan of 2.9 m, is thrown from a launcher, circles for 60 s around the waypoint, and comes back.
It has no GNSS for 30 s:

![Seen from above: the launch to the north, a circle around the waypoint, the way back, and a circle that leads into the landing](../figures/demo_fixed_wing.svg)

```text
It touched the ground at 247.2 s, 13.0 m from its place (13.0 m along its way and 0.5 m across), at 0.52 m/s down and with a bank of 0 degrees.
```

The aircraft has the wind behind it when it turns onto its lines, so it swings out there.

![The height follows the path closely. The airspeed stays near 25 m/s until the flare.](../figures/demo_fixed_wing_height.svg)

## What it doesn't notice

- **A motor that is gone.** The aircraft tries to hold its height and gets slower than its stall speed. A `Commander`
  notices the lost height after some 20 s and lets it glide down. Lower down, the ground comes first.
- **An airspeed that is wrong but possible.** The `Commander` watches the height for that, too.

## Next

- [Missions and failsafes](missions.md).
