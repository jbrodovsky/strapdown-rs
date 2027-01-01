# A filter for each sensor

## Theory

[The gates](gates.md) reject a fix that is far from where the filter takes the vehicle to be. They can't reject one that goes
wrong slowly: every fix is a little further off, the filter follows, and the next one fits. The filter has nothing left to
compare it with.

A **federated filter** keeps something. Each aiding sensor has an INS of its own, all of them go by the same IMU, and their
solutions are joined into one. A sensor that goes wrong takes only its own INS with it. That one then disagrees with the
others, and is left out.

## Example

Three GNSS receivers. The first sends each `GnssFix`. A fix doesn't say which receiver it is from, so those of the
others come as a `PositionFix` and a `VelocityFix` with a source of their own:

```rust
--8<-- "crates/strapdown-examples/examples/federated.rs:heard_by"
```

```rust
--8<-- "crates/strapdown-examples/examples/federated.rs:federated"
```

A `FederatedIns` is an `Estimator` as an `Ins` is.

```bash
cargo run --release -p strapdown-examples --example federated
```

A vehicle weaves for five minutes, and after one of them, the third receiver fails without knowing it. The numbers are the
largest errors over the ground from then on, and how long after the failure its INS was left out:

```text
the third receiver       one INS   three INS    left out after
nothing fails              0.9 m       0.9 m                 -
stops                      0.9 m       0.9 m             237 s
jumps by 50 m              2.9 m       0.9 m               5 s
drifts by 0.1 m/s          4.4 m       0.9 m              47 s
drifts by 0.5 m/s          2.9 m       1.1 m              19 s
```

![The error of one INS with all three receivers grows to 4 m while one of them drifts. That of the joint solution stays under 1 m](../figures/federated.svg)

An INS whose receiver stops goes on without it, and counts for less and less. After some minutes it can be further off than it
says, and is left out too.

## What all have in common

All of the INS go by one IMU and begin with one start. If each were told how good these are, the joint solution would count them
three times and be too sure of itself. In simulated flights, the squared error was then 1.6 times what was stated. So
`shared_among` tells each of three that the variances are three times as large, and together they are right again: the joint
solution was as close to the truth as one filter with all the sensors, and as honest about it.

Three things can't be shared:

- **A sensor for two INS.** It would count twice. So `HeardBy` has no way to say that. A sensor is for one of them, or
  for `All`, and then each gets its samples with a larger variance. That suits a barometer, which every INS can use. But
  its faults are then in all of them and aren't found.
- **A [standstill](stops.md).** Each INS would find the same one. `InsConfig::shared_among` refuses settings that look for it.
- **Errors that the sensors share.** Two GNSS receivers on one vehicle look through the same ionosphere. The joint solution takes
  their errors to be independent, and is too sure of itself if what they share is large. Such an error isn't found either.

## How a fault is found

Once a second, the positions, velocities and attitudes of all are compared with how uncertain they are. If they are too far
apart and all but one agree, that one is left out. `takes_part` tells which are in, and `left_out_since` since when one isn't. Tell the operator, too. One
that was left out goes on with its sensor, and is back once it has agreed with the others for 10 s. If none is left, all numbers of the
solution are NaN, until two agree with each other for that long.

**This takes three.** Two that contradict each other don't show which one is wrong. Both stay in, `is_split` says so, and the
solution states how far they are apart as part of its uncertainty.

`FederationConfig::false_alarm_rate` says how often one comparison may find a fault where there is none. The default is one in a
million. It is a limit: what the INS have in common makes them agree better than they say, and with a rate of 5 %,
simulated flights had alarms in 0.1 % of the comparisons.

**The solution jumps** when an INS is left out or comes back.

## In a config

`scheme = "federated"` makes an estimator of `strapdown simulate` or `strapdown replay` one of these, for three GNSS receivers.
[A scenario](../tool/simulate.md#several-receivers-and-several-filters) shows it beside a single filter while one receiver drifts.

## What it costs

Each INS takes as much time and memory as one on its own. It also takes three sensors that can each hold a position. An INS that
only has a barometer or a magnetometer soon knows too little to add anything, or to show that another one is wrong.
