# Stops

## Theory

[Without GNSS](outages.md), an error of the velocity goes on into the position, and grows with the errors of the tilt and the
biases. A car has a cure for that which costs nothing: at a traffic light its velocity is zero, exactly.

That does more than stop the drift. The filter knows how the errors of velocity, position, tilt and biases hang together, so the zero
takes away much of the position's error too. And at rest the IMU reads nothing but its biases, the turn of the Earth and what holds the car
against gravity. That shows the bias of the gyroscopes and the tilt.

**What it doesn't show is the heading.**

## In strapdown

An `Ins` doesn't use stops unless you ask, because only a vehicle on the road may. Give it limits for what counts as standing:

```rust
--8<-- "crates/strapdown-examples/examples/traffic_lights.rs:config"
```

It then looks at the IMU data for a standstill, which takes 2 s to find. While it lasts, the INS fuses a velocity of zero and the
means of the IMU five times a second, and holds the state still in between. The reports are called `StandingStill` and `ImuAtRest`.

**The noise has to be that at rest**, with the engine running, and not that on the way. The noise that a filter is told includes how the road
shakes the IMU. With limits from that, a car that creeps along in a queue passes for one that stands.

**The limits are held against what the IMU reads, with its biases.** `Movement::limits` allows for biases around zero. If the start comes
from an `Alignment`, it knows the biases and has small deviations for them. Then add the norms of its biases: that of the gyroscope to
`gyro_mean`, and that of the accelerometer to `accel_offset`. `strapdown replay` does so.

For `strapdown replay`, `standstill = true` [turns it on](../tool/replay.md), with a noise that suits a phone in a car.

## Example

```bash
cargo run --release -p strapdown-examples --example traffic_lights
```

A car waits for 15 s in every minute. After the first minute, it gets no more fixes:

```text
               without the stops          with the stops
time (s)   off (m)    stated (m)   off (m)    stated (m)
      60       0.4           0.6       0.2           0.4
     120     278.7         159.2       7.1          12.9
     180    2072.6         987.4      25.8          23.9
     240    6649.7        3004.1      34.4          35.5
     300   14680.8        6716.9      53.6          49.1
```

![Without the stops the error grows to 15 km. With them it falls to some ten metres at each stop](../figures/traffic_lights.svg)

This is one car. Over 40 others that had no fix for two minutes, the error was 17 m (RMS) with the stops and 678 m without.

On 22 real drives with a phone in a car, the gain is smaller, because a minute without fixes often has no stop in it. The median error after such
minutes fell on 20 of them, by 13% on the typical one. With fixes, the stops change little.

## What can go wrong

**A steady drive on a perfectly smooth road reads the same as a stop.** Two things tell them apart: a road shakes the IMU, and
the filter knows about how fast it is. After some time without fixes, only the first is left. Simulated cars went on at 12 m/s without a fix for three
minutes:

| The road | Taken to stand |
|---|---|
| shakes the IMU to five times its noise at rest | none of 40 |
| doesn't shake it at all | 40 of 40, after 80 to 160 s |
| doesn't shake it, and the IMU is five times as noisy | 40 of 40, after 34 to 77 s |

From then on the position is wrong, and the filter doesn't state it. So leave it off for what glides, floats or flies, and for a simulated vehicle
whose IMU has the same noise on the way as at rest.

**While the car stands, its position stays where it is**, even if the fixes wander, as they do between houses. That is what it should do, but it looks worse if
you compare it with these fixes.

## Next

- [Late fixes](late-fixes.md): when fixes come, but not at once.
