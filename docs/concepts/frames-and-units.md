# Frames and units

A number like `[3.0, 0.0, -1.0]` means nothing until you know its axes and its unit. In strapdown the type says both, and
a mistake doesn't compile.

## Frames

| Frame | Axes | Used for |
|---|---|---|
| `Ecef` | fixed to the Earth, from its centre: x to 0° N 0° E, y to 0° N 90° E, z to the north pole | the state of the navigation |
| `Ned` | north, east and down where the vehicle is | velocities, uncertainties, wind |
| `Ltp` | north, east and down on a flat plane that touches the Earth at one place | paths and control |
| `Body` | forward, right and down on the vehicle | the IMU, forces and torques |

A vector is a `Vec3<Frame, Quantity>`, such as a `Vec3<Ecef, Position>`. A `Rot<Source, Target>` turns a vector from one
frame into another, and two of them can only be joined where their frames match.

**The navigation runs in the frame of the Earth.** It has no special places, such as the poles are for latitude and
longitude, and gravity and the turning of the Earth are easy to write down in it.

**The flat plane is for flying near one place.** The Earth curves away from it, by 7.8 m at 10 km and by 785 m at 100 km.
So a height always comes from the ellipsoid (WGS84), never from the plane.

### Nowhere on the Earth

A robot in a room has a floor, but often no latitude. `TangentPlane::local()` is a plane for it. Its axes are those of the room,
with the third one down, and its origin is where you want it.

The types stay the same there, but `Ecef` then stands for the axes of the room: a `Vec3<Ecef, Position>` holds plain
coordinates. The navigators for [flat ground](../navigation/flat-ground.md) and for [a room](../navigation/room.md) work on such a
plane, and so do [simulated vehicles](../simulator.md#nowhere-on-the-earth), whose IMU then feels the standard gravity and no
turning of the Earth. All of them refuse GNSS, and an `Ins` needs the Earth.

!!! note "Heights are above the ellipsoid"
    That isn't the height above the sea. The two differ by up to about 100 m, depending on the place.

## Units

A number with a unit is a type of [`uom`](https://docs.rs/uom), and a vector is made by a function that names its axes:

```rust
--8<-- "crates/strapdown-examples/examples/frames.rs:imports"

--8<-- "crates/strapdown-examples/examples/frames.rs:units"
```

A rotation turns a vector into another frame. This is the wind as a vehicle that heads east sees it:

```rust
--8<-- "crates/strapdown-examples/examples/frames.rs:turn"
```

Angles with an order that is easy to mix up have named fields: `RollPitchHeading { roll, pitch, heading }` and
`LatitudeLongitude { latitude, longitude }`.

In a config file or a log, the unit is in the name, as in `height_m` and `speed_m_s`.

## Attitude

An attitude is a `Rot<Body, Ecef>`: it turns the axes of the vehicle into those of the Earth. For the roll, pitch and
heading, go through north, east and down where the vehicle is:

```rust
--8<-- "crates/strapdown-examples/examples/frames.rs:attitude"
```

The example prints what these come to:

```bash
cargo run --release -p strapdown-examples --example frames
```

```text
at 100 m, the air moves 10.8 km/h north and -14.4 east
seen from a vehicle that heads east: -4.0 m/s forward and -3.0 to the right
its heading: 90 degrees
```

Heading is clockwise from true north. Pitch is positive with the nose up, and roll with the right wing down.

## Single precision

The state can be `f32` or `f64`. In the frame of the Earth, an `f32` can only tell positions apart that are 0.5 m from
each other, so positions stay in `f64`.
