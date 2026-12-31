# Alignment at rest

## Theory

A filter needs a start. A vehicle that stands still shows much of it: the accelerometers measure gravity, and so the
tilt. The gyroscopes measure their own bias. The fixes average to the position.

**What it doesn't show is the heading,** with a small IMU. The Earth's rate of 15° an hour is hidden in the bias of a small gyroscope, and a fix
shows a heading only when the vehicle accelerates. A good gyroscope [does show it](#from-the-rotation-of-the-earth). Without one and without a
magnetometer, somebody has to say where the nose points.

A filter should then stay unsure of the heading. It doesn't: noise in the fixes looks to it like small motions, and it takes a bit of heading
from each of them. This is a known fault of filters that take their own estimate for the truth when they work out what a fix can show. An EKF and a UKF
both have it.

## In strapdown

Don't start a filter while the vehicle stands. (For the stops on its way, there is [a setting](stops.md).) An `Alignment` takes its place. It averages what the sensors measured in the last
10 s, and makes a `StartState` of it:

| Part | From |
|---|---|
| Tilt | the mean specific force |
| Heading | the magnetometer, or [without one](#without-a-magnetometer) |
| Position, and the bias of the barometer | the mean of the fixes, from GNSS or [another source](#without-gnss) |
| Velocity | zero, to within 0.1 m/s |
| Bias of the gyroscopes | the mean rate, less that of the Earth |

It gets the same events as an `Ins`, and gives a start whenever you ask:

```rust
--8<-- "crates/strapdown-examples/examples/at_rest.rs:feed"
```

```rust
--8<-- "crates/strapdown-examples/examples/at_rest.rs:start"
```

As long as something is missing, `start` returns a `NotAligned` that says all of it, such as a sensor that was silent, a vehicle that moved or
a fix that is far from the others. **It needs a fix at least every 5 s**, and 5 to 6 s of each sensor.

## Without GNSS

Any source of positions will do, such as motion capture or a camera that sees markers. Say which one:

```rust
let config = AlignmentConfig {
    position_from: PositionOrigin::Other(SourceId(1)),
    ..AlignmentConfig::new(&ins.noise, biases)
};
```

The alignment then takes the `SensorSample::Position` events of source 1 and doesn't ask GNSS at all. It uses one source at
a time, and `take_positions_from` changes it. The source also has to know the height.

**If nothing shows the position**, as in a building without cameras or under water, say it yourself:

```rust
let config = AlignmentConfig {
    position_from: PositionOrigin::Stated(StatedPosition {
        place: workshop,
        sigma: Length::new::<length::meter>(2.0),
    }),
    ..AlignmentConfig::new(&ins.noise, biases)
};
```

Nothing checks that place, so state an honest deviation. After a run, call `start_over_after` with its last solution, and the next start is
where that run ended. If the last solution has no usable uncertainty, supply the stated position or heading again.

With `needs_barometer: false` it doesn't wait for a barometer either.

## Without a magnetometer

Indoors, steel and currents make a magnetometer useless. Motion capture, tags of known place or two GNSS antennas show the
heading too. Say where it comes from:

```rust
let config = AlignmentConfig {
    heading_from: HeadingOrigin::Other(SourceId(1)),
    ..AlignmentConfig::new(&ins.noise, biases)
};
```

The alignment then takes the `SensorSample::Heading` events of source 1 and doesn't ask the magnetometer. It holds the start back
and says why if they stop, if one is far from the others, if the vehicle slowly turns, or if they are worse than 30°.
`take_heading_from` changes the source.

`HeadingOrigin::Stated` is for a heading that you know yourself. Nothing checks that one.

### From the rotation of the Earth

A good gyroscope needs nothing else. The Earth turns, and along the ground that rotation points north:

```rust
--8<-- "crates/strapdown-examples/examples/find_north.rs:alignment"
```

At 45° north, 10.6° an hour are along the ground, and a bias of the gyroscope can't be told apart from them. **1° an hour of
bias turns the heading by 5.4°.** The gyroscope of a phone or of a small drone is off by a hundred times as much, so it finds
nothing, and the alignment says so: "the gyroscope is too coarse to find north from the Earth's rotation".

```bash
cargo run --release -p strapdown-examples --example find_north
```

```text
heading of 40 vehicles at rest (RMS, in degrees):
IMU            after     off  stated
industrial         never finds north
tactical        15 s   13.62   14.01
tactical        60 s   10.13   11.58
tactical       300 s    9.76   10.94
navigation      15 s    0.16    0.18
navigation      60 s    0.09    0.09
navigation     300 s    0.04    0.04
```

![A tactical IMU states 14 degrees after 15 s, 12 after a minute and 11 after five, and is off by about as much](../figures/find_north.svg)

The noise averages out, so a longer rest makes the heading better, until the bias is all that is left. A rate of turn that isn't that of the
Earth, as on a boat that swings, holds the start back.

## A noisier IMU than you said

If the IMU is noisier than `ins.noise` says, its noise looks like a movement, and there is never a start: "the IMU is too noisy".
Correct the numbers, or say how much more is all right:

```rust
let config = AlignmentConfig {
    most_noise: 5.0, // times the stated noise
    ..AlignmentConfig::new(&ins.noise, biases)
};
```

The alignment then measures the noise at rest. **Make the filter with `alignment.noise()`** instead of the noise that you stated, or it
will be too sure of itself, and warn whoever flies the vehicle if `excess_noise` returns something. A vehicle that moves is still found, but a
slow movement has to be larger. An IMU above the limit is refused.

## Example

```bash
cargo run --release -p strapdown-examples --example at_rest
```

40 vehicles without a magnetometer stand for two minutes. Their start is 50° off in heading, and says so. Each has a filter
that runs from the start, and an alignment:

```rust
--8<-- "crates/strapdown-examples/examples/at_rest.rs:alignment"
```

```text
40 vehicles after 2 minutes at rest (RMS, in degrees):
                           off  stated
filter, heading           73.4    10.2
alignment, heading        50.0    50.0
alignment, tilt           0.19    0.18
```

![What the filter states falls from 50 to 10 degrees, while its heading gets worse, from 50 to 73 degrees](../figures/at_rest.svg)

The alignment doesn't know the heading either. But it says so, and the filter that starts from it can still find the
heading when the vehicle sets off. If the heading can be off by more than some 20°, start [a search](unknown-heading.md) from it
instead of one filter.

## What it can't see

A slow turn about the vertical looks like a bias of the gyroscope. With a stated heading, no such turn is found at
all. A magnetometer or another source of headings shows one once it is larger than their noise. The documentation of the `align` module has the numbers, from thousands of simulated vehicles.

A vehicle with [several IMUs](several-imus.md#the-start) needs a `RedundantAlignment`.

## Next

- [Alignment on the way](moving-alignment.md): for a vehicle that can't stand still, or whose heading nothing shows at rest.
- [A start without a heading](unknown-heading.md): what to do with a heading that nobody knows.
