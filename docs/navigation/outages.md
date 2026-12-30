# GNSS outages

## Theory

Under a bridge, in a tunnel or beside a jammer there are no fixes. The state then goes on with the IMU alone, and its
error [grows](mechanization.md#how-errors-grow) with the second and third power of the time. How fast depends on how well the
filter has got to know the tilt and the biases before. The same formulas tell the filter how uncertain it becomes.

That matters more than the error itself. A vehicle that knows that it may be 50 m off can act on it.

## Example

```bash
cargo run --release -p strapdown-examples --example gnss_outage
```

A vehicle weaves for three minutes, and gets no fix for one of them:

```rust
--8<-- "crates/strapdown-examples/examples/gnss_outage.rs:outage"
```

```text
time (s)     off (m)    stated (m)
      75        0.65          0.57
      90        0.25          0.57
     105        5.11          7.12
     120       18.63         30.29
     135       66.52         77.04
     150      177.67        154.05
     165        0.36          0.65
     180        0.06          0.58
```

![The error grows to 178 m in a minute, close to the standard deviation that the filter states](../figures/gnss_outage.svg)

The first fix after the outage takes the error away. It also teaches the filter something about the tilt and the biases, because these
caused it.

The IMU is a small one for drones, on a vehicle that shakes, and its 178 m are those of one flight. Another
seed gives another number. A car that stops on its way [can make use of that](stops.md). Other sensors help: a barometer keeps the height, a magnetometer the heading, and [wheels](odometry.md) the speed.
With [positions from a map or distances to beacons](../extending/measurements.md), the error stops growing.

## Levelling on gravity

Most of the drift of a small IMU comes from the tilt: the bias of a gyroscope turns the state slowly, and a part of gravity then passes
for an acceleration. But an aircraft can't accelerate one way for long. So on average, what the accelerometer reads is what
holds the aircraft against gravity, and shows where down is.

An `Ins` makes use of that if you set `InsConfig::unaided_acceleration` to how much the vehicle accelerates on average over a second.
0.3 m/s² is a good start. Levelling begins a second after the last fix, position, velocity or airspeed, and is reported as `Gravity`.
The speed through the water doesn't hold it off, because the current may be anything.

It allows for turns: a plane keeps flying nose first, so the INS subtracts the force that this takes. A multirotor can turn without
changing its course, so the measurement counts for less, the larger that force is.

**It can harm a vehicle that speeds up or brakes for long**, because the INS takes a part of that for a tilt. Seconds in which the
rest of the force is more than 10% off that of gravity are left out.

### Rovers and boats

A rover gathers speed for several seconds, and brakes for as long. With `InsConfig::moves_nose_first`, an `Ins` learns while it has
fixes how much the vehicle accelerates over ten seconds, and trusts gravity less for it. `unaided_acceleration` is then what it
begins with, and the least that it assumes. Such a vehicle can't turn without changing its course, so the force in a turn also
tells how fast it is.

On simulated drives without GNSS for 60 s at a time, which had no part in choosing how it learns, the RMS error against that of
PX4's EKF2 was:

| | without the setting | with it |
|---|---:|---:|
| 12 rovers | 25 % larger, better in 4 of 12 | 42 % smaller, better in 11 of 12 |
| 12 boats | 8 % smaller, better in 5 of 12 | 57 % smaller, better in all |

The simulated vehicles never slip sideways, which flatters the setting. On five real drives of rovers and a boat it made no clear
difference.

**In a car, keep the defaults.** On 25 real drives with a phone in a car, the setting took only 4 % off the RMS error, and was better on
18 of them. But what it needs, `unaided_acceleration`, didn't pay there. The best settings that were found with it on five of the
drives were better than the defaults on 10 of the 20 others, and worse on 9. With its defaults, strapdown had half the error of EKF2,
and was better on all 25:

![strapdown with its defaults was better than EKF2 on all 25 drives. Its settings for aircraft helped only where the defaults did worst](../figures/phone_outages.svg)

Levelling made the largest errors smaller: those on the seven drives where the defaults were more than 58 m off. On most of the
others it did harm. None of these used the magnetometer, which [does harm in a car](barometer-magnetometer.md#a-phone-in-a-car).

**Leave it out for whatever flies.** A multirotor doesn't move along its nose. In the replay config, the setting is
`moves_nose_first = true`.

## What to do about it

Go on for as long as the uncertainty that the solution states is small enough for what the vehicle does. A `NavHealth`
says when the position, the velocity or the heading [can't be trusted any more](index.md#can-the-solution-be-trusted).

## Next

- [Stops](stops.md): what a car without fixes learns at a traffic light.
